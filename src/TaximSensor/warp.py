"""GPU-resident Taxim integration for batched MuJoCo Warp worlds."""

import numpy as np
import torch
import torch.nn.functional as F
import warp as wp
import mujoco

import TaximSensor.Basics.params as pr
from TaximSensor import SHARED_PRESSING_MM_MAX, TaximSensor
from TaximSensor.Basics import sensorParams as psp
from TaximSensor.resolution import (
    rescale_image,
    rescale_polynomial,
    resolution_scale,
    scaled_kernel_size,
)


def _contacts_per_finger(geom, dist, worldid, nacon, peg_geom, pad_geoms, nworld):
    """Reduce Warp's shared contact buffer without reading its count on CPU."""
    indices = torch.arange(geom.shape[0], device=geom.device)
    valid = (indices < nacon.reshape(-1)[0]) & (worldid >= 0) & (worldid < nworld)
    valid = valid & (dist < 0)
    a, b = geom[:, 0], geom[:, 1]
    pads = torch.as_tensor(pad_geoms, device=geom.device)
    matched = ((a[:, None] == peg_geom) & (b[:, None] == pads)) | (
        (b[:, None] == peg_geom) & (a[:, None] == pads)
    )
    counts = torch.zeros(
        (nworld, len(pad_geoms)), dtype=torch.int32, device=geom.device
    )
    counts.scatter_add_(
        0,
        worldid.clamp(0, nworld - 1).long()[:, None].expand_as(matched),
        (matched & valid[:, None]).to(torch.int32),
    )
    return counts > 0


def _relative_transforms(site_pos, site_rot, geom_pos, geom_rot):
    """Return sensor-to-geom transforms with translation in millimetres."""
    sensor_t = site_rot.transpose(-1, -2)
    rotation = sensor_t @ geom_rot[:, None]
    translation = (sensor_t @ (geom_pos[:, None] - site_pos)[..., None])[..., 0] * 1000
    transforms = torch.zeros(
        (*site_pos.shape[:2], 4, 4), device=site_pos.device, dtype=torch.float32
    )
    transforms[..., :3, :3] = rotation
    transforms[..., :3, 3] = translation
    transforms[..., 3, 3] = 1
    return transforms


class WarpTaximSensor:
    """Render a fixed single-geom object at multiple sites in Warp worlds.

    Returns a float32 Torch tensor [world, finger, 3, height, width] on the
    simulation GPU. Existing TaximSensor CPU and CUDA APIs are unchanged.
    """

    def __init__(
        self,
        model,
        data,
        *,
        site_names,
        pad_geom_names,
        object_geom_name,
        device,
        image_size=(64, 64),
        shadow=True,
        batch_size=8,
        render_resolution=(480, 640),
    ):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("WarpTaximSensor requires a CUDA device")
        if len(site_names) != len(pad_geom_names) or not site_names:
            raise ValueError(
                "site_names and pad_geom_names must have the same nonzero length"
            )
        self.device = device
        self.render_resolution, self.render_scale = resolution_scale(render_resolution)
        if not isinstance(batch_size, int) or not 1 <= batch_size <= 65535:
            raise ValueError("batch_size must be an integer between 1 and 65535")
        self.batch_size = int(batch_size)
        self.wp_data = data
        self.nworld = int(data.nworld)
        self.sites = [model.site(name).id for name in site_names]
        self.pads = [model.geom(name).id for name in pad_geom_names]
        self.peg = model.geom(object_geom_name).id
        self.object_geom_name = object_geom_name
        mesh_name = (
            model.mesh(int(model.geom_dataid[self.peg])).name
            if model.geom_type[self.peg] == mujoco.mjtGeom.mjGEOM_MESH
            else ""
        )
        cpu_data = mujoco.MjData(model)
        mujoco.mj_forward(model, cpu_data)
        self.sensor = TaximSensor(
            sensor_type="digit",
            raster_backend="cuda",
            cuda_device=device.index or 0,
            resize=(96, 64),
        )
        if self.sensor.raster_backend != "cuda":
            raise RuntimeError("Warp Taxim requires the CUDA raster backend")
        self.sensor.add_geom_mujoco(
            object_geom_name, model, cpu_data, mesh_name=mesh_name
        )
        self.backend = self.sensor._cuda_raster
        self.backend.stream.synchronize()
        if self.render_scale != 1:
            # Keep the native sensor for calibration and its processed blank;
            # contact frames use a separate, lower-resolution CUDA backend.
            from TaximSensor.cuda import CudaRasterBackend

            native = self.sensor
            scale = self.render_scale
            self.backend = CudaRasterBackend(
                height=self.render_resolution[0],
                width=self.render_resolution[1],
                pixmm=psp.pixmm * scale,
                device=device.index or 0,
            )
            self.backend.configure_frame_pipeline(
                gel_map=rescale_image(
                    native.gel_map, self.render_resolution, height_units=True
                ),
                background=rescale_image(native.bg_proc, self.render_resolution),
                grad_r=rescale_polynomial(native.calib_data.grad_r, scale),
                grad_g=rescale_polynomial(native.calib_data.grad_g, scale),
                grad_b=rescale_polynomial(native.calib_data.grad_b, scale),
                shadow_directions=native.direction,
                shadow_table=native.shadowTable,
                fan_angle=pr.fan_angle,
                fan_precision=pr.fan_precision,
            )
            self.backend.register_object(
                object_geom_name,
                native.obj_raster_vertices_h[object_geom_name],
                native.obj_raster_faces[object_geom_name],
            )
            self.backend.stream.synchronize()
        self.image_size = tuple(image_size)
        self.shadow = shadow
        blank = np.ascontiguousarray(self.sensor.render_blank_taxim(shadow=shadow))
        blank = (
            torch.from_numpy(blank)
            .to(device=device, dtype=torch.float32)
            .permute(2, 0, 1)
            / 255
        )
        self.blank = F.interpolate(
            blank[None], size=self.image_size, mode="bilinear", align_corners=False
        )[0]

    def render(self, world_mask=None):
        """Render contacting sensors, optionally restricted to selected worlds.

        Non-selected and non-contacting sensors contain the blank image. Selecting
        active frames uses a device-to-host synchronization for the compacted
        count, but never copies poses or contacts to the host.
        """
        caller = torch.cuda.current_stream(self.device)
        wp_stream = wp.get_stream(str(self.device))
        stream = torch.cuda.ExternalStream(wp_stream.cuda_stream, device=self.device)
        stream.wait_stream(caller)
        cp = self.backend.cp
        self.backend.stream = cp.cuda.ExternalStream(wp_stream.cuda_stream)
        with torch.cuda.stream(stream):
            d = self.wp_data
            geom = wp.to_torch(d.contact.geom)
            contacts = _contacts_per_finger(
                geom,
                wp.to_torch(d.contact.dist),
                wp.to_torch(d.contact.worldid),
                wp.to_torch(d.nacon),
                self.peg,
                self.pads,
                self.nworld,
            )
            if world_mask is not None:
                world_mask = torch.as_tensor(
                    world_mask, device=self.device, dtype=torch.bool
                )
                if world_mask.shape != (self.nworld,):
                    raise ValueError(f"world_mask must have shape ({self.nworld},)")
                contacts = contacts & world_mask[:, None]
            active = torch.nonzero(contacts.reshape(-1), as_tuple=True)[0]
            transforms = _relative_transforms(
                wp.to_torch(d.site_xpos)[:, self.sites],
                wp.to_torch(d.site_xmat)[:, self.sites],
                wp.to_torch(d.geom_xpos)[:, self.peg],
                wp.to_torch(d.geom_xmat)[:, self.peg],
            )
            count = self.nworld * len(self.sites)
            transforms = transforms.reshape(count, 4, 4)
            outputs = self.blank.expand(count, -1, -1, -1).clone()
            for start in range(0, active.numel(), self.batch_size):
                indices = active[start : start + self.batch_size]
                with self.backend.stream:
                    transform = cp.from_dlpack(transforms.index_select(0, indices))
                img = self.backend.render_frames(
                    self.object_geom_name,
                    transform,
                    bump_scale_mm=self.sensor.texture_bump_scale_mm,
                    pressing_mm_max=SHARED_PRESSING_MM_MAX,
                    flat_contact_curvature_mm=self.sensor.flat_contact_curvature_mm,
                    flat_contact_slope_threshold=self.sensor.flat_contact_slope_threshold,
                    contact_scale=pr.contact_scale,
                    pyramid_kernel_sizes=tuple(
                        scaled_kernel_size(size, self.render_scale)
                        for size in pr.pyramid_kernel_size
                    ),
                    final_kernel_size=scaled_kernel_size(
                        pr.kernel_size, self.render_scale
                    ),
                    shadow=self.shadow,
                    shadow_depth_min=self.sensor.shadow_depth[0],
                    height_precision=pr.height_precision,
                    direction_precision=pr.discritize_precision,
                    shadow_step=pr.shadow_step / self.render_scale,
                    shadow_sigma=pr.sigma / self.render_scale,
                    shadow_boundary_size=scaled_kernel_size(9, self.render_scale),
                )
                image = torch.from_dlpack(img)
                image = torch.rot90(
                    image.clamp(0, 255).round().to(torch.uint8), 1, (1, 2)
                )
                image = image[..., [2, 1, 0]].permute(0, 3, 1, 2).float() / 255
                image = F.interpolate(
                    image, size=(64, 96), mode="bilinear", align_corners=False
                )
                image = F.interpolate(
                    image,
                    size=self.image_size,
                    mode="bilinear",
                    align_corners=False,
                )
                outputs.index_copy_(0, indices, image)
        caller.wait_stream(stream)
        outputs.record_stream(caller)
        return outputs.reshape(self.nworld, len(self.sites), 3, *self.image_size)
