"""Resolution scaling and reduced-grid Warp sensor regressions."""

import numpy as np
import pytest
import torch

from TaximSensor.resolution import (
    rescale_image,
    rescale_polynomial,
    resolution_scale,
    scaled_kernel_size,
)


def test_polynomial_rescaling_preserves_bilinear_pixel_centers():
    coeff = np.array([0.001, -0.002, 0.003, 0.1, -0.2, 5], dtype=np.float32)

    def evaluate(c, x, y):
        return c[0] * x * x + c[1] * y * y + c[2] * x * y + c[3] * x + c[4] * y + c[5]

    for scale in (2, 4):
        transformed = rescale_polynomial(coeff, scale)
        for x, y in ((0, 0), (10, 20), (80, 100)):
            offset = (scale - 1) / 2
            np.testing.assert_allclose(
                evaluate(transformed, x, y),
                evaluate(coeff, scale * x + offset, scale * y + offset),
                rtol=2e-6,
                atol=1e-5,
            )
    assert resolution_scale((240, 320)) == ((240, 320), 2)
    assert scaled_kernel_size(201, 2) == 101
    with pytest.raises(ValueError, match="render_resolution"):
        resolution_scale((240, 319))
    gel = np.full((480, 640), 4, dtype=np.float32)
    np.testing.assert_array_equal(
        rescale_image(gel, (120, 160), height_units=True),
        np.ones((120, 160), dtype=np.float32),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_reduced_warp_resolution_renders_contact_and_preserves_blank():
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    from TaximSensor.warp import WarpTaximSensor

    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body name="pad"><geom name="pad_geom" type="box" size=".02 .02 .005"/>
      <site name="pad_site" pos="0 0 .005" quat="0 1 0 0"/></body>
      <body name="peg" pos="0 0 .013"><freejoint/>
      <geom name="peg_geom" type="sphere" size=".01" mass=".1"/></body>
      </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    wp.init()
    with wp.ScopedDevice("cuda:0"):
        wm = mjw.put_model(model)
        wd = mjw.put_data(model, data, nworld=3)
        wp.to_torch(wd.qpos)[2, 2] = 0.05
        torch.cuda.synchronize()
        mjw.forward(wm, wd)
        sensors = []
        outputs = []
        for shape in ((480, 640), (240, 320), (120, 160)):
            sensor = WarpTaximSensor(
                model,
                wd,
                site_names=["pad_site"],
                pad_geom_names=["pad_geom"],
                object_geom_name="peg_geom",
                device="cuda:0",
                render_resolution=shape,
                shadow=True,
            )
            assert (sensor.backend.height, sensor.backend.width) == shape
            out = sensor.render().cpu()
            assert out.shape == (3, 1, 3, 64, 64)
            assert torch.isfinite(out).all()
            assert torch.any(out[0, 0] != out[2, 0])
            sensor.batch_size = 1
            single = sensor.render().cpu()
            torch.testing.assert_close(out, single, atol=1e-5, rtol=1e-5)
            selected = sensor.render(
                world_mask=torch.tensor([False, True, False], device="cuda")
            ).cpu()
            torch.testing.assert_close(selected[0], out[2], atol=0, rtol=0)
            torch.testing.assert_close(selected[1], out[1], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(selected[2], out[2], atol=0, rtol=0)
            sensors.append(sensor)
            outputs.append(out)
        for out in outputs[1:]:
            torch.testing.assert_close(out[2], outputs[0][2], atol=0, rtol=0)
            assert (out[0] - outputs[0][0]).abs().mean() < 0.04
