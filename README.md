# MuJoCo-Taxim: A MuJoCo implementation of the Taxim Sensor

This package implements [Taxim](https://github.com/Robo-Touch/Taxim) inside MuJoCo. 
Currently, only the DIGIT sensor version is implemented.
Changes have been made to the original codebase to minimize the package's size, only keeping the bare minimum for what is necessary to make Taxim work in MuJoCo.

## Installation and Prerequisites
Basic dependencies: numpy, scipy, matplotlib, mujoco, trimesh

To install dependencies: `pip install -r requirements.txt`

The package can also be installed via `pip install .`.

## Usage
MuJoCo-Taxim can be easily dropped into an existing MuJoCo application/scene.
Check `examples/mujoco` for a detailed use case on how to achieve this.
Currently, MuJoCo-Taxim can only simulate the tactile image of one object in a given step, but doing multi-geom simulation is planned.

### Flat-contact curvature

Flat object faces can optionally receive a small gel-centered curvature before
deformation and illumination. This models the dome-shaped response of the
silicone pad while leaving already-curved object surfaces unchanged:

```python
sensor = TaximSensor(
    sensor_type="digit",
    flat_contact_curvature_mm=0.1,
    flat_contact_slope_threshold=0.01,
)
```

The curvature follows the configured gel map, peaks at the center of the
contact, and tapers to zero at its boundary. Set
`flat_contact_curvature_mm=0.0` (the library default) to disable it. The MuJoCo
recorder enables a 0.1 mm cap by default and exposes both values as command-line
options.

## Normal map-based texture support
This branch now supports using normal maps to inject additional texture into the rendered Taxim image, allowing for richer tactile image simulation. 

To aid in this, it is shipped with a blender-based procedural normal map and color texture generation pipeline, along with the corresponding `.blend` file that contains the procedural materials.

For a given mesh in `.obj` format, you can easily generate the corresponding texture with the `examples/blender/bake_procedural_material.py` script with the following script:

```bash
blender --background --python examples/blender/bake_procedural_material.py -- \
  --obj /path/to/mesh.obj \
  --blend examples/blender/proc_materials.blend \
  --material-config examples/blender/rocky.json \
  --output-dir /path/to/output \
  --uv-angle-limit 66 \
  --samples 128 \
  --image-size 2048
```

At the moment, we support 6 different materials:
- `Wood`
- `Rocky`
- `Clay`
- `Fabric`
- `3DPrint`
- `Uniform` (Voronoi texture for debugging purposes)

The script does the following:
- import an `.obj`
- append a procedural material from the `proc_materials.blend` chosen by the JSON file passed to `--material-config`
- apply configurable `Smart UV Project` unwrapping
- bake color and tangent-space normal maps with Cycles
- export the resulting color, normal and UV-baked `.obj` file to the output directory.

The baked outputs are written as:
- `{obj_name}_{material}_color.png`
- `{obj_name}_{material}_normal.png`
- `{obj_name}_{material}_uv.obj`

These can then be used in the MuJoCo program. See the `eamples/mujoco/normal_map_test.py` for a demonstration.

### CUDA backend

The optional CUDA backend accelerates the complete TAXIM contact-frame path:
mesh transformation, triangle rasterization, UV texture resolution,
height-map finalization, soft-body deformation, calibrated illumination, and
optional shadow casting. Intermediate height, mask, and deformation arrays
remain on the GPU; only the rendered image and requested depth/debug outputs
are downloaded. Install the CuPy package matching the system CUDA toolkit. For
CUDA 12, the project extra can be used:

```bash
pip install -e '.[cuda12]'
```

CUDA is selected by default. If CuPy, the CUDA runtime, or the selected device
is unavailable, construction emits a warning and falls back to CPU:

```python
sensor = TaximSensor(
    sensor_type="digit",
    cuda_device=0,
)
```

Use `raster_backend="cpu"` to explicitly select the reference implementation
and skip CUDA probing. The effective selection is available as
`sensor.raster_backend`, while `sensor.requested_raster_backend` retains the
constructor choice. CUDA kernels are
compiled during sensor construction. Static gel, lighting, shadow, and
background calibration is uploaded once, while object geometry is uploaded by
`add_geom_mujoco`. Benchmark several warm-up frames before resetting the timing
counters and collecting results. The timing summary reports `hm_total`,
`deform_total`, and `sim_total` from CUDA events, `cuda_frame_download` for the
final transfers, and `cuda_pipeline_wall` for the complete host-visible call.

The indexed geometry counts used by either backend can be inspected after
object registration:

```python
print(sensor.get_raster_stats("object_geom"))
```

### MuJoCo Warp integration

`TaximSensor.warp.WarpTaximSensor` reads site poses, geom poses and contacts
from batched MuJoCo Warp data and returns a GPU-resident Torch tensor. It
requires PyTorch, Warp, CuPy and a CUDA device. The existing `TaximSensor`
CPU and CUDA interfaces are unchanged.

```python
from TaximSensor.warp import WarpTaximSensor

sensor = WarpTaximSensor(
    model, warp_data,
    site_names=["left_digit_pad", "right_digit_pad"],
    pad_geom_names=["left_digit_pad", "right_digit_pad"],
    object_geom_name="peg_0",
    device="cuda:0",
    batch_size=8,
)
images = sensor.render()  # [nworld, 2, 3, 64, 64], float32 RGB in [0, 1]
```

Geometry and calibration are uploaded once. Each call reads live Warp state
without copying contact or pose arrays through the CPU. Only sensors with
penetrating contact are rendered, in bounded chunks of `batch_size` images;
other sensors receive the processed blank image. The active-frame compaction
synchronizes the GPU with the host to determine how many frames to render.
Pass a boolean `world_mask` to `render(world_mask=...)` to restrict rendering
to selected worlds; unselected worlds receive blank images. Mesh and calibration
data are shared. The Warp adapter supports one fixed object geom and does not
resample mesh assets across worlds. Call MuJoCo Warp forward after changing
simulation state when current derived poses and contacts are needed.

The Warp adapter can render contact frames on a lower internal grid by passing
`render_resolution=(240, 320)` or `(120, 160)` (height, width); the default
is the native `(480, 640)`. The processed blank remains the native blank.
The background and gel map are bilinearly resampled, lighting polynomials are
mapped to the new pixel coordinates, and the pixel size, blur supports, and
shadow distances are adjusted. Calibration is derived in memory; the source
files are unchanged. Rendering at lower resolution is an approximation:
contact edges and shadows can differ, so compare images for the intended task.
This option applies only to `WarpTaximSensor`; the regular CPU and single-frame
CUDA interfaces retain the native grid. The Warp adapter does not expose
normal-map textures or per-sensor calibration.

## Operating System
MuJoCo-Taxim has been tested on Ubuntu 22.04. Chances are, the package will work fine in almost any environment so long as it is capable of installing and running MuJoCo 3.

Configuration for Ubuntu:
python 3.11
numpy 2.4.1,
scipy 1.17.0
opencv-python 4.13
mujoco 3.2.6
trimesh 4.8.3

## License
MuJoCo-Taxim is licensed under [MIT license](LICENSE).

## Citating Taxim
If you use Taxim in your research, please cite:
```BibTeX
@article{si2021taxim,
  title={Taxim: An Example-based Simulation Model for GelSight Tactile Sensors},
  author={Si, Zilin and Yuan, Wenzhen},
  journal={arXiv preprint arXiv:2109.04027},
  year={2021}
}
```
