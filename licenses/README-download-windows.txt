serpcycles @VERSION@ for Windows x86_64

Python bindings for Cycles, Blender's path tracer, used on its own.
Project page and documentation: https://github.com/chisomobanzi/serpcycles

Needs:

- Windows 10 or 11 on x86-64.
- Python 3.10 to 3.14 from python.org (or a build of the same), with numpy.
- For the GPU, an NVIDIA card from the GTX 10 series onwards (GTX 10,
  GTX 16, RTX 20 to 50), with driver 570 or newer. Without one, Cycles
  renders on the CPU.

Unpack it with Windows' own tar (tar -xf serpcycles-@VERSION@-windows-x86_64.tar.xz)
or 7-Zip. Use:

    import sys
    sys.path.insert(0, r"C:\path\to\serpcycles-@VERSION@-windows-x86_64\serpcycles")
    import _serpcycles as sc
    sc.init(r"C:\path\to\serpcycles-@VERSION@-windows-x86_64")

Cycles' DLLs sit beside the module in serpcycles\, where Windows looks for
them, so nothing needs adding to PATH.

sky\studio_small_09_2k.exr is a studio sky (Poly Haven, CC0) to light a
scene with: pass its path to set_environment(). serpcycles.json lists the
Python versions and GPU kernels inside and names the sky. The licences are
in LICENSE.txt, NOTICE.txt and license\.
