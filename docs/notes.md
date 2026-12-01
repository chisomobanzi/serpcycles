# Notes: measurements and findings

Measured on one laptop (RTX 5070 Laptop GPU, Ryzen 9 8940HX, Ubuntu 24.04) between 24 November and 1 December 2026, with `tests/smoke_api.py --full` and a viewer inside Serpentine3D.

## Live edits

OptiX, 960x540, a 101,888-triangle sphere on a floor under an HDRI. Time from the call to the next new frame (median, p90), and the call itself:

| edit | to the next frame | the call |
|---|---|---|
| camera move | 6.6 ms, 10.6 | 0.3 ms |
| object transform | 8.2 ms, 10.5 | 0.6 ms |
| material swap | 9.5 ms, 11.3 | 0.3 ms |
| material edit (`set_material`) | 9.1 ms, 10.6 | 1.7 ms |
| hide or show | 7.4 ms, 8.8 | 0.5 ms |

A gumball drag sending a transform every 16.7 ms gets 60 new frames a second. At 480x270 a transform takes 4 ms to the next frame on OptiX and 9 to 12 ms on the CPU. A transform rebuilds only the top-level BVH: Cycles' debug log shows the OptiX instance list (160 bytes for two objects) rebuilt, and no mesh BVH work or upload.

## Navigation pacing

1920x1080, a camera change every 16.7 ms for 2 s, frames received:

| | change sent every tick | gated by `ready_to_reset()` |
|---|---|---|
| OptiX, the sphere (first sample about 15 ms) | 52 to 66, gaps up to 165 ms | 58 to 61, longest gap 35 to 48 ms |
| OptiX, nine glass spheres (31 to 34 ms) | 0 | 51, longest gap 49 to 52 ms |
| CPU, the sphere | 0 | 39 to 56 at 480x270 or less, longest gap 52 to 82 ms |

Cycles lowers the resolution only when an update would take more than about 47 ms (1/30 s with 40% slack), so the GPU frames stayed full size.

## Holding still

A ring of 109,000 triangles at 960x540, denoiser off, adaptive sampling on (Cycles' default). OptiX: 64 samples at 0.34 s, 256 at 0.82 s, 1024 at 3.1 s. The CPU: 16 samples at 0.9 s, 64 at 2.8 s, about 96 at 4 s.

Adaptive sampling against none, same scene: the frame shown 200 ms after a move has 1 sample against 49; the first refined frame (16 samples or more) comes at 347 ms against 75 ms; 256 samples at 0.83 s against 1.10 s; 1024 at 3.1 s against 3.9 s. So it converges sooner but refines in coarser steps, which is why a live view wants it off.

## Denoising

Final stills, a glass sphere at 1280x720, 256 samples, from `start()` to `is_finished()` with the kernels warm:

| denoising | time | floor noise* |
|---|---|---|
| off | 1.15 s | 14.5 |
| OpenImageDenoise on the GPU, once at the end (the default) | 1.30 s | 0.12 |
| OptiX, once at the end (`SERPCYCLES_DENOISER=optix`) | 1.27 s | 0.03, dark bottom row |
| OpenImageDenoise on the CPU (`SERPCYCLES_DENOISER=oidn-cpu`) | 2.62 s | 0.12 |

*The mean difference between neighbouring pixels in a flat patch of floor, 8-bit. One denoise at 1280x720 takes 10 to 30 ms with OptiX, 80 ms with OpenImageDenoise on the GPU and 1.3 to 1.5 s with it on the CPU.

Denoising every frame of a live view, from sample 1 (the ring, 960x540):

| | off | OpenImageDenoise on the GPU | OptiX |
|---|---|---|---|
| first frame after a camera move | 8 ms (worst 10) | 120 ms (worst 163) | 14 ms (worst 50) |
| holding still | 64 samples at 0.34 s, 256 at 0.82 s, 1024 at 3.1 s | 64 at 1.1 s, 256 at 2.5 s, 416 at 4 s | 64 at 0.74 s, 256 at 2.7 s, 432 at 4 s |

Display conversion per update (32 threads): 1.8 ms with the standard view transform and 2.4 ms with AgX at 1280x720; 3.8 and 5.2 ms at 1920x1080.

## Findings that cost time

Things about driving Cycles 5.2 directly that took a while to find, for anyone doing the same:

1. Cycles 5.2 keeps mesh positions as an attribute: `resize_mesh()`, then `get_position_for_write()`; triangles, shader and smooth flags are filled in place, then `tag_*_modified()`. There is no `set_verts`.
2. Blender's libraries find their own dependencies only beside themselves (`$ORIGIN`), so they must be installed together: `cmake --install` puts them in `<prefix>/lib`, and the module sits in `<prefix>/serpcycles` with RUNPATH `$ORIGIN/../lib`.
3. Blender's Embree is built with Intel GPU (SYCL) support, so `libembree4.so` needs `libsycl.so.8` and `libur_loader` from `dpcpp/lib` (about 26 MB) even with no Intel GPU.
4. The display buffer arrives bottom row first.
5. Building one NVIDIA kernel (a single nvcc job) took the laptop below 2 GB of free memory with other large programs open. Build GPU kernels one at a time, with plenty of memory free.
6. `SessionParams::denoise_device` defaults to the CPU. Left there, asking for the OptiX denoiser silently gives OpenImageDenoise on the CPU. Set it to the render device.
7. The OptiX denoiser darkens the bottom row of the image by 7 to 12 levels (8-bit) on driver 615.71, and Blender 5.3's own Cycles does the same; OpenImageDenoise does not. Cycles flips the image around the OptiX call, so it is the image's bottom. The binding takes Cycles' automatic choice, OpenImageDenoise on the GPU.
8. The display buffer is premultiplied. Un-premultiply before the view transform, then write straight alpha; opaque pixels are unchanged.
9. Adaptive sampling (on by default in standalone Cycles, off in Blender's viewport) holds display updates back: after the one-sample frame, the next one comes 200 to 350 ms later. Cycles' `Progress` runs ahead of the image, so `frame()` reports the samples in the image itself.
10. Every reset cancels the samples in flight, so resetting faster than a first sample takes gives no frames at all. Blender resets only when `Session::ready_to_reset()`, which turns true once `Session::draw()` has seen a texture updated since the reset. The binding has no GPU drawing, so `frame()` calls `session->draw()` for that.
11. With `BVH_TYPE_DYNAMIC` a transform change rebuilds only the top-level BVH (a list of instances). A material swap also refits the mesh's own BVH and uploads its index and vertex data again (1.8 MB for 100,000 triangles), because Cycles marks the mesh modified.
12. Ask for the reset while still holding the scene mutex, as Blender's sync does. Otherwise the session thread can apply the edit before the reset arrives and add samples of the new scene to the old ones.
13. A shader nothing uses is compiled empty (SVM skips unreferenced shaders). Giving it to an object needs `Shader::tag_used()` first, or the object renders with an empty shader.
14. "Finished" is not "current sample == n": adaptive sampling can stop early, and Cycles' last, denoise-only pass sets `Progress`'s sample to 0. The binding reads the finished-tile count and the "Rendering Done" status under the scene, reset and pause locks.
15. The AgX reference matrices' rows sum to 1 only within 1.4e-4, enough to tint some greys by one 8-bit level. The binding scales the rows to sum to 1 and applies them as v_i + sum_j m_ij (v_j - v_i), so greys stay exactly grey.
16. With the approximate shadow catcher (Blender's behaviour when there is no shadow catcher pass), Cycles swaps the display pass for the shadow catcher matte: over a transparent film the caught shadow is black with partial alpha, over an opaque one it is composited onto the world.
17. Cycles loads its GPU kernels compressed (`lib/kernel_sm_XX.cubin.zst`, `lib/kernel_optix*.ptx.zst`), which is what `cmake --install` installs; uncompressed copies are not needed.
