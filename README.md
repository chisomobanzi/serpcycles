# serpcycles

Python bindings for [Cycles](https://projects.blender.org/blender/cycles), Blender's path tracer, used on its own: no Blender and no `bpy`. You give it triangle meshes as numpy arrays, Principled materials, a camera and a sky. It renders progressively on its own threads while you poll for the newest frame, and edits restart sampling without rebuilding the scene, so a viewport can follow an orbit or a gumball drag as it happens.

It drives the Raytraced display mode of [Serpentine3D](https://github.com/chisomobanzi/Serpentine3D), the open-source NURBS modeller, where that mode is in development. Nothing in it is tied to Serpentine3D: any Python program that can make triangles can use it, such as FreeCAD, CadQuery or build123d.

For FreeCAD there is a ready macro: [`examples/freecad`](examples/freecad) draws a live Cycles view over FreeCAD's own 3D view.

![A ring modelled in Serpentine3D and rendered with serpcycles](docs/ring.jpg)

*A ring modelled in Serpentine3D and rendered with serpcycles: 160 samples, denoised.*

## Status

Early. Every call is tested, but the API may change before 1.0.

| | |
|---|---|
| Platform | Linux x86_64 and Windows x86_64. macOS is next. |
| Python | 3.10 to 3.14 |
| Devices | NVIDIA through OptiX or CUDA, and any x86-64 CPU |
| Cycles | v5.2.0, with Blender's prebuilt libraries |
| Install | [Download](#download) it prebuilt, or build it from source |

## Download

[serpcycles 0.2.0](https://github.com/chisomobanzi/serpcycles/releases/tag/v0.2.0) comes prebuilt for Linux x86_64 (92 MB, 215 MB unpacked) and Windows x86_64 (84 MB, 196 MB unpacked). Each holds the module for Python 3.10 to 3.14, Cycles with its libraries, GPU kernels for NVIDIA cards from the GTX 10 series onwards (driver 570 or newer) and a CC0 studio sky to light scenes with. Without an NVIDIA card, Cycles renders on the CPU. The Linux one runs on glibc 2.28 or newer (Ubuntu 20.04, Debian 10, RHEL 8 and later); the Windows one on Windows 10 and 11, and carries the Visual C++ runtime it needs.

    sha256sum -c --ignore-missing SHA256SUMS  # beside the files from the release
    tar xf serpcycles-0.2.0-linux-x86_64.tar.xz

The folder it unpacks to is the prefix: use `serpcycles-0.2.0-linux-x86_64` where the examples below say `work/install`. Its sky is `sky/studio_small_09_2k.exr` inside it. On Windows, unpack it with 7-Zip or with Python (`python -m tarfile -e serpcycles-0.2.0-windows-x86_64.tar.xz .`); Cycles' DLLs sit beside the module in `serpcycles\`.

## Build

You need git with git-lfs, CMake, a C++20 compiler and Python with its headers (tested with CMake 3.28, GCC 13 and Python 3.12 on Ubuntu 24.04).

    scripts/build.sh                      # CPU only
    scripts/build.sh --gpu                # with NVIDIA kernels; needs the CUDA toolkit (12.8 tested)
    scripts/build.sh --gpu --cuda-arch sm_120   # one GPU generation only (here RTX 50)

The script fetches Cycles v5.2.0 and the parts of Blender's prebuilt libraries that Cycles uses (about 250 MB of the 2.2 GB), builds Cycles with the module and installs both into `work/install`:

    work/install/serpcycles/   the module
    work/install/lib/          Cycles' libraries and GPU kernels
    work/install/license/      their licences

Each CUDA kernel takes a few minutes (2.5 to 4 on GitHub's 4-core machines) and several GB of memory, and they build one at a time; the default builds five (GTX 10, GTX 16 and RTX 20, RTX 30, 40 and 50) plus PTX for newer cards. `scripts/build.sh --help` lists the options. The OptiX headers come from [NVIDIA/optix-dev](https://github.com/NVIDIA/optix-dev) under NVIDIA's licence; they are needed to build, not to run.

On Windows, run it in Git Bash with Visual Studio's C++ tools installed (tested with Visual Studio 2026 and Python 3.10 to 3.14 on GitHub's Windows Server 2025), for the CPU or with `--gpu-host`. The GPU kernels are the same files on every system, so take them from a Linux build. Cycles' DLLs go beside the module, in `work/install/serpcycles`, where Windows looks for them.

## Use

```python
import sys
sys.path.insert(0, "work/install/serpcycles")
import _serpcycles as sc

sc.init("work/install")                    # where Cycles finds its kernels
r = sc.Renderer("OPTIX", 960, 540)         # OPTIX, CUDA or CPU; falls back to the CPU
gold = r.add_material((1.0, 0.77, 0.34), metallic=1.0, roughness=0.25)
ring = r.add_mesh(vertices, triangles, gold)   # numpy (n, 3) float and (m, 3) int
r.set_environment("assets/sky/studio_small_09_2k.exr")   # a CC0 studio sky (Poly Haven)
r.set_camera((0, -6, 3), (0, 0, 0.8), (0, 0, 1), 40.0)
r.start()

# then, every UI tick:
f = r.frame()   # None, or (frame_id, samples, ms_since_camera_change, rgba uint8 (h, w, 4))
```

[`examples/render_sphere.py`](examples/render_sphere.py) renders a still and saves it as a PNG with nothing but numpy. [`tests/smoke_api.py`](tests/smoke_api.py) checks every call:

    python examples/render_sphere.py --prefix work/install --device CPU
    python tests/smoke_api.py --prefix work/install --device CPU

### A live view

- Call it from one Python thread. Every call releases the GIL while it waits for Cycles. Scene edits wait for the scene lock, which Cycles holds through whole scene updates, and a big BVH build takes seconds.
- Every scene change (camera, transform, material, visibility, world, film, denoising, samples) restarts sampling: the next frame is a fresh one-sample image, typically 4 to 10 ms later at 960x540 on an RTX 5070 Laptop GPU.
- For continuous changes such as an orbit or a drag, call `frame()` every UI tick, keep only the latest pending change, and send it when `ready_to_reset()` is true. Without that, a scene whose first sample takes longer than a tick shows nothing at all while it moves.
- Leave adaptive sampling off for a live view (`set_adaptive_sampling(False)`), as Blender's viewport does: with it on, the image refines in coarser steps.

### A finished still

`set_samples(256)`, `set_denoise(True, 256)` (denoise once, at the end), `start()`, poll `is_finished()`, then take `frame()`. Frames before it finishes are noisy progress, and none come after.

## API

Module:

- `init(path)`: the install prefix, where Cycles finds its kernels. `SERPCYCLES_LOG=info`, `debug` or `trace` turns on Cycles' own log on stderr.
- `devices() -> [str]`: one `"TYPE: name"` per device, such as `"OPTIX: NVIDIA GeForce RTX 5070 Laptop GPU"`.
- `__version__`: this module's version.

`Renderer(device="OPTIX", width=960, height=540)` falls back to the CPU when that device is missing.

- `device_name`: the device's description.
- `add_material(color, metallic=0, roughness=0.5, transmission=0, ior=1.5, dispersion=0, coat=0) -> int`: a Principled BSDF; materials are numbered 0, 1, 2, ... `dispersion` is accepted and ignored, as Cycles 5.2 has no dispersion input.
- `set_material(index, color, ...)`: rebuilds that material in place, with the same arguments; every object using it follows.
- `add_mesh(vertices, triangles, material, smooth=True, shadow_catcher=False) -> int`: numpy (n, 3) float and (m, 3) int; objects are numbered 0, 1, 2, ...
- `set_object_transform(index, matrix)`: 4x4 numpy, row-major, world from object. A matrix equal to the current one is skipped.
- `set_object_material(index, material)`: swaps the object's material.
- `set_object_visible(index, visible)`: hides or shows it.
- `set_environment(path, strength=1.0, rotation_deg=0.0)`: an equirectangular sky (EXR, HDR, PNG, ...); +90 turns the sky the way +90 about Z turns an object.
- `set_environment_color(color, strength=1.0)`: a plain-colour world.
- `set_transparent_background(on)`: the world shows as alpha 0, and a shadow-catcher object's shadows come through as black with partial alpha, for compositing over your own background.
- `set_camera(eye, target, up, fov_deg)`: perspective; the field of view spans the shorter side of the image.
- `set_camera_ortho(eye, target, up, height)`: parallel; `height` world units from top to bottom. Rays start on the eye's plane, so keep the eye in front of the model.
- `set_exposure(exposure)` and `set_view_transform("standard" | "agx")`: display only; both convert the last frame again at once, as a new frame.
- `set_denoise(on=True, start_sample=1)`: Cycles' automatic denoiser (OpenImageDenoise on the GPU where it runs). `SERPCYCLES_DENOISER=optix`, `oidn` or `oidn-cpu` overrides the choice, for comparisons.
- `set_adaptive_sampling(on)`: Cycles' adaptive sampling, on by default. Off for a live view, on for finished stills.
- `set_samples(n)`: the most samples a render takes (1024 to begin with). Once started, a change restarts the render.
- `start()`: starts the render from sample 0, or starts it again.
- `frame() -> None | (frame_id, samples, ms_since_camera_change, rgba)`: the latest image, `rgba` uint8 (h, w, 4), sRGB with straight alpha, top row first; `samples` is the count in that image. While navigating a heavy scene the image can be smaller than the renderer.
- `ready_to_reset() -> bool`: true once `frame()` has handed out the image rendered since the last change (and before `start()`). Pace continuous changes with it.
- `samples() -> int`: samples rendered so far; once finished, the total.
- `is_finished() -> bool`: the render is over (n samples, or fewer where adaptive sampling stopped it), its last frame (denoised, when on) is in `frame()`, and the session is idle. Raises if Cycles reported an error.
- `close()`: stops the session; the renderer can't be used afterwards.

## Speed

On an RTX 5070 Laptop GPU with OptiX, a 101,888-triangle sphere at 480x270 (from `tests/smoke_api.py`):

| | |
|---|---|
| a camera move, transform, material change or hide, to the next frame | 4 to 6 ms |
| a gumball drag sending 60 transforms a second | 60 new frames a second |
| an orbit at 1920x1080, paced by `ready_to_reset()` | 59 frames in 2 s |
| a 256-sample still of a glass sphere, denoised | 0.27 s |

On the CPU (Ryzen 9 8940HX) the same edits take 12 to 14 ms and the still 4 s. [`docs/notes.md`](docs/notes.md) has the measurements at larger sizes and the things about Cycles' internals that cost time to find out, for anyone driving Cycles directly.

## Licence

Apache-2.0, the same as Cycles. Cycles is developed by the Blender Foundation and its contributors; this project is not affiliated with them or endorsed by them. The libraries it installs keep their own licences, which are installed into `<prefix>/license`.

The AgX view transform is Troy Sobotka's AgX, in Benjamin Wrensch's minimal approximation.
