# Raytraced view for FreeCAD

`Raytraced.FCMacro` draws a live Cycles render of the active FreeCAD document
over its 3D view. Orbit, pan and zoom with FreeCAD's own navigation: the
render follows the camera, a recompute, a part hidden or shown and a new
appearance, and once the view holds still it finishes on one denoised image.

Tested with FreeCAD 1.1.4 (the snap, Python 3.12) on Ubuntu 24.04, OptiX on
an RTX 5070 Laptop GPU. It needs FreeCAD 1.0 or newer for appearances read
from `ShapeAppearance`; older versions fall back to the shape colour.

## Install

1. Download serpcycles 0.2.1 or newer for your system from the
   [releases](https://github.com/chisomobanzi/serpcycles/releases) and
   unpack it somewhere FreeCAD can read. For the FreeCAD snap that means
   under your home folder but not in a hidden folder (a snap cannot read
   `~/.something` or `/tmp`).
2. Copy `Raytraced.FCMacro` (and `Raytraced.svg`, for a toolbar icon) into
   your macro folder (Macro > Macros... shows where it is).
3. Run it: Macro > Macros..., pick Raytraced, Execute. The first time it
   asks for the unpacked serpcycles folder (the one with `serpcycles.json`
   in it) and remembers it. Run it again to turn the view off.
4. For a button: Tools > Customize > Macros, add Raytraced with the icon,
   then put it on a toolbar under Toolbars.

## What it does

- Every visible shape is meshed face by face at a fine angle (MeshPart), so
  curved metal reflects smoothly and CAD edges stay sharp.
- FreeCAD's appearance presets become physically based materials: Brass,
  Bronze, Copper, Gold, Silver, Steel, Chrome, Aluminum and Pewter as metals,
  Ruby and Emerald as gems, the rest as plastics or stone of their colour.
  A transparent appearance renders as glass.
- The model stands on an unseen floor that keeps its shadows, lit by the
  studio sky that comes with serpcycles, finished with Blender's AgX look.
- While the view moves you see raw path tracing; once it stops the render
  runs to 128 samples and is denoised once.

Environment variables: `SERPCYCLES_DIR` (the unpacked folder),
`SERPCYCLES_DEVICE` (`OPTIX`, `CUDA` or `CPU`), `SERPCYCLES_SAMPLES` (where
it stops and denoises), `SERPCYCLES_SCALE` (render pixels per screen pixel).
In the snap, set `OPTIX_CACHE_PATH` to a folder under your home so OptiX
keeps its compiled kernels between runs.
