"""Visualize actual native tactile depth at every DIGIT taxel in MuJoCo.

Run in a desktop environment with: python visualize_tactile.py
"""

from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np

SCENE_PATH = Path(__file__).with_name("tactile_inspection_scene.xml")
SENSOR_NAMES = ("left_digit_tactile", "right_digit_tactile")
TAXEL_RADIUS_M = 0.00025
DISPLAY_OFFSET_M = 0.0003  # Offset markers above the sensing plane for visibility.
DEPTH_SATURATION_M = 0.001  # Red/yellow at 1 mm or deeper; not a sensor cutoff.


def add_markers(model, scene):
    """Append markers and return their sensor IDs and positions in the scene."""
    entries = []
    for name in SENSOR_NAMES:
        sensor_id = model.sensor(name).id
        mesh_id = int(model.sensor_objid[sensor_id])
        geom_id = int(model.sensor_refid[sensor_id])
        count = int(model.mesh_vertnum[mesh_id])
        if int(model.sensor_dim[sensor_id]) != 3 * count:
            raise ValueError(f"{name} does not have the expected 3-channel output")
        first_vertex = int(model.mesh_vertadr[mesh_id])
        vertices = model.mesh_vert[first_vertex:first_vertex + count].copy()
        start = scene.ngeom
        if start + count > scene.maxgeom:
            raise ValueError("Visualization scene has too few geometry slots")
        for index in range(count):
            mujoco.mjv_initGeom(
                scene.geoms[start + index], mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([TAXEL_RADIUS_M, 0, 0]), np.zeros(3),
                np.eye(3).reshape(-1), np.array([0.3, 0.6, 0.7, 1.0]),
            )
        scene.ngeom += count
        entries.append((name, sensor_id, geom_id, vertices, start))
    return entries


def update_markers(model, data, scene, entries):
    """Color points from current depth and return peak depth per sensor."""
    peaks = {}
    for name, sensor_id, geom_id, vertices, start in entries:
        count = len(vertices)
        matrix = data.geom_xmat[geom_id].reshape(3, 3)
        positions = vertices @ matrix.T + data.geom_xpos[geom_id]
        # Both sensor surfaces face the finger's local +x direction.
        body_id = int(model.geom_bodyid[geom_id])
        outward = data.xmat[body_id].reshape(3, 3) @ np.array([1.0, 0.0, 0.0])
        positions += DISPLAY_OFFSET_M * outward
        address = int(model.sensor_adr[sensor_id])
        depth = data.sensordata[address:address + count]
        peaks[name] = float(depth.max(initial=0.0))
        for i, value in enumerate(depth):
            marker = scene.geoms[start + i]
            marker.pos[:] = positions[i]
            strength = min(max(float(value) / DEPTH_SATURATION_M, 0.0), 1.0)
            if strength > 0:
                marker.rgba[:] = (1.0, 0.15 + 0.8 * strength, 0.0, 1.0)
            else:
                marker.rgba[:] = (0.15, 0.45, 0.55, 0.9)
    return peaks


def main():
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print("Actual taxels: blue = zero depth; red to yellow = increasing depth (1 mm full scale).")
    print("Probes are hidden in geom group 4; enable group 4 to see or select them.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 0
        viewer.opt.geomgroup[4] = 0
        viewer.opt.sitegroup[:] = 0  # Hide large DIGIT reference-site spheres.
        entries = add_markers(model, viewer.user_scn)
        last_report = 0.0
        while viewer.is_running():
            start = time.monotonic()
            with viewer.lock():
                mujoco.mj_step(model, data)
                peaks = update_markers(model, data, viewer.user_scn, entries)
            viewer.sync()
            if start - last_report >= 1.0:
                print("\r" + "  ".join(f"{name}: {value * 1000:.3f} mm" for name, value in peaks.items()), end="", flush=True)
                last_report = start
            time.sleep(max(0.0, model.opt.timestep - (time.monotonic() - start)))
    print()


if __name__ == "__main__":
    main()
