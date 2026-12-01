# The default sky

`studio_small_09_2k.exr` is [Studio Small 09](https://polyhaven.com/a/studio_small_09) by Sergej Majboroda, from Poly Haven, under [CC0](https://polyhaven.com/license): no rights reserved. It is the 2K EXR exactly as Poly Haven serves it (MD5 `a1ff01da4269e2fd1b80ed9dc63a2df0`, as their API lists it; SHA-256 `a185f739a608da113dbe22d82c0cba7edefa03d27882c2c6beac370c0bd374b7`).

The download ships it in `sky/` and names it in `serpcycles.json` (`"sky"`), so a scene has studio light without the caller finding a sky of its own: pass that path to `set_environment()`.

2K rather than 4K: on a ring at 1600x900, 512 samples, the 2K and 4K skies render within 0.7 of 255 on average and look the same; the 4K file is 18.5 MB to the 2K's 4.9 MB. 1K (1.3 MB) visibly softens the reflections in a stone.
