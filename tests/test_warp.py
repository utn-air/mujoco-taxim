import torch
import pytest

from TaximSensor.warp import _contacts_per_finger, _relative_transforms


def test_contacts_filter_worlds_pairs_and_penetration():
    geom = torch.tensor([[3, 7], [8, 3], [3, 7], [3, 8], [3, 7]])
    dist = torch.tensor([-0.01, -0.02, 0.01, -0.01, -0.01])
    world = torch.tensor([0, 1, 0, 8, 1])
    actual = _contacts_per_finger(geom, dist, world, torch.tensor([4]), 3, [7, 8], 2)
    assert torch.equal(actual, torch.tensor([[True, False], [False, True]]))


def test_relative_transforms_are_sensor_local_and_millimetres():
    site_pos = torch.tensor([[[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]]])
    rot = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    site_rot = torch.stack((rot, torch.eye(3)))[None]
    geom_pos = torch.tensor([[1.0, 2.001, 3.0]])
    geom_rot = torch.eye(3)[None]
    transforms = _relative_transforms(site_pos, site_rot, geom_pos, geom_rot)
    assert torch.allclose(
        transforms[0, 0, :3, 3], torch.tensor([1.0, 0.0, 0.0]), atol=1e-3
    )
    assert torch.allclose(transforms[0, 0, :3, :3], rot.T)
    assert torch.equal(
        transforms[..., 3, :],
        torch.tensor([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]]),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_warp_render_matches_single_frame_cuda():
    import mujoco
    import mujoco_warp as mjw
    import numpy as np
    import warp as wp
    import torch.nn.functional as F
    from TaximSensor.warp import WarpTaximSensor

    wp.init()
    model = mujoco.MjModel.from_xml_string("""
      <mujoco><worldbody>
        <body name="pad"><geom name="pad_geom" type="box" size=".02 .02 .005"/>
          <site name="pad_site" pos="0 0 .005" quat="0 1 0 0"/>
        </body>
        <body name="peg" pos="0 0 .013"><freejoint/>
          <geom name="peg_geom" type="sphere" size=".01" mass=".1"/>
        </body>
      </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon > 0
    with wp.ScopedDevice("cuda:0"):
        wm = mjw.put_model(model)
        wd = mjw.put_data(model, data, nworld=1)
        mjw.forward(wm, wd)
        renderer = WarpTaximSensor(
            model,
            wd,
            site_names=["pad_site", "pad_site"],
            pad_geom_names=["pad_geom", "pad_geom"],
            object_geom_name="peg_geom",
            device="cuda:0",
            shadow=False,
        )
        renderer.sensor.add_camera_mujoco("pad_site", model, data)
        renderer.sensor.set_sensor_pad_geom("pad_geom")
        reference, _, _ = renderer.sensor.render_taxim(
            model,
            data,
            shadow=False,
            get_depth=False,
            img_noise_sigma=0,
            visualize=False,
            cycle_bg=False,
        )
        reference = (
            torch.from_numpy(np.ascontiguousarray(reference))
            .permute(2, 0, 1)
            .float()[None]
            / 255
        )
        reference = F.interpolate(
            reference, size=(64, 64), mode="bilinear", align_corners=False
        )
        renderer.batch_size = 1
        serial_chunks = renderer.render().cpu()
        renderer.batch_size = 8
        batched_chunks = renderer.render().cpu()
        torch.testing.assert_close(serial_chunks, batched_chunks, atol=1e-4, rtol=1e-4)
        actual = batched_chunks[0, 0]
        assert torch.mean(torch.abs(actual - reference[0])) < 0.04

        import TaximSensor.Basics.params as pr
        from TaximSensor import SHARED_PRESSING_MM_MAX

        transforms = np.repeat(np.eye(4, dtype=np.float32)[None], 3, axis=0)
        transforms[:, 2, 3] = [-1, -3, -5]
        params = dict(
            bump_scale_mm=renderer.sensor.texture_bump_scale_mm,
            pressing_mm_max=SHARED_PRESSING_MM_MAX,
            flat_contact_curvature_mm=renderer.sensor.flat_contact_curvature_mm,
            flat_contact_slope_threshold=renderer.sensor.flat_contact_slope_threshold,
            contact_scale=pr.contact_scale,
            pyramid_kernel_sizes=tuple(pr.pyramid_kernel_size),
            final_kernel_size=pr.kernel_size,
            shadow_depth_min=renderer.sensor.shadow_depth[0],
            height_precision=pr.height_precision,
            direction_precision=pr.discritize_precision,
            shadow_step=pr.shadow_step,
            shadow_sigma=pr.sigma,
        )
        for shadow in (False, True):
            individual = np.stack(
                [
                    renderer.backend.render_frame(
                        "peg_geom", t, shadow=shadow, **params
                    )[0]
                    for t in transforms
                ]
            )
            with renderer.backend.stream:
                batched = renderer.backend.render_frames(
                    "peg_geom", renderer.backend.cp.asarray(transforms), shadow=shadow, **params
                )
            renderer.backend.stream.synchronize()
            np.testing.assert_allclose(
                renderer.backend.cp.asnumpy(batched), individual, atol=0.05, rtol=1e-4
            )


def test_regular_no_contact_uses_processed_blank():
    import mujoco
    import numpy as np
    from TaximSensor import TaximSensor

    model = mujoco.MjModel.from_xml_string('''
      <mujoco><worldbody>
        <body name="pad"><geom name="pad_geom" type="box" size=".02 .02 .005"/>
          <site name="pad_site" pos="0 0 .005" quat="0 1 0 0"/>
        </body>
        <body name="peg" pos="0 0 .1"><freejoint/>
          <geom name="peg_geom" type="box" size=".008 .007 .01" mass=".1"/>
        </body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    sensor = TaximSensor(sensor_type="digit", raster_backend="cpu", resize=(96, 64))
    sensor.add_camera_mujoco("pad_site", model, data)
    sensor.set_sensor_pad_geom("pad_geom")
    sensor.add_geom_mujoco("peg_geom", model, data, mesh_name="")
    for shadow in (False, True):
        image, _, _ = sensor.render_taxim(
            model, data, shadow=shadow, get_depth=False, img_noise_sigma=0,
            visualize=False, cycle_bg=False,
        )
        np.testing.assert_array_equal(image, sensor.render_blank_taxim(shadow))
    noisy, _, _ = sensor.render_taxim(
        model, data, shadow=True, get_depth=False, img_noise_sigma=5,
        visualize=False, cycle_bg=False,
    )
    assert np.any(noisy != sensor.render_blank_taxim(True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_warp_compacts_contacts_and_selected_worlds():
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    from TaximSensor.warp import WarpTaximSensor

    model = mujoco.MjModel.from_xml_string('''
      <mujoco><worldbody>
        <body name="pad"><geom name="pad_geom" type="box" size=".02 .02 .005"/>
          <site name="pad_site" pos="0 0 .005" quat="0 1 0 0"/>
        </body>
        <body name="pad2" pos=".05 0 0"><geom name="pad_geom2" type="box" size=".02 .02 .005"/>
          <site name="pad_site2" pos="0 0 .005" quat="0 1 0 0"/>
        </body>
        <body name="peg" pos="0 0 .013"><freejoint/>
          <geom name="peg_geom" type="box" size=".008 .007 .01" mass=".1"/>
        </body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    wp.init()
    with wp.ScopedDevice("cuda:0"):
        wm = mjw.put_model(model)
        wd = mjw.put_data(model, data, nworld=4)
        qpos = wp.to_torch(wd.qpos)
        qpos[:, 2] = torch.tensor([.013, .05, .014, .05], device="cuda")
        qpos[2, 0] = .05
        torch.cuda.synchronize()
        mjw.forward(wm, wd)
        sensor = WarpTaximSensor(
            model, wd, site_names=["pad_site", "pad_site2"],
            pad_geom_names=["pad_geom", "pad_geom2"], object_geom_name="peg_geom",
            device="cuda:0", image_size=(64, 96), shadow=False, batch_size=2,
        )
        calls = []
        original = sensor.backend.render_frames

        def count_frames(name, transforms, **kwargs):
            calls.append(len(transforms))
            return original(name, transforms, **kwargs)

        sensor.backend.render_frames = count_frames
        all_images = sensor.render()
        assert calls == [2]
        blank = sensor.blank
        torch.testing.assert_close(all_images[1], blank.expand(2, -1, -1, -1))
        torch.testing.assert_close(all_images[3], blank.expand(2, -1, -1, -1))
        torch.testing.assert_close(all_images[0, 1], blank)
        torch.testing.assert_close(all_images[2, 0], blank)
        assert torch.any(all_images[0, 0] != blank)
        assert torch.any(all_images[2, 1] != blank)

        calls.clear()
        selected = sensor.render(world_mask=torch.tensor([False, True, True, False], device="cuda"))
        assert calls == [1]
        torch.testing.assert_close(selected[2], all_images[2])
        for i in (0, 1, 3):
            torch.testing.assert_close(selected[i], blank.expand(2, -1, -1, -1))

        calls.clear()
        none = sensor.render(world_mask=torch.zeros(4, device="cuda", dtype=torch.bool))
        assert not calls
        torch.testing.assert_close(none, blank.expand(4, 2, -1, -1, -1))
        with pytest.raises(ValueError, match="world_mask"):
            sensor.render(world_mask=torch.ones(3, device="cuda", dtype=torch.bool))
