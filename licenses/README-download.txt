serpcycles @VERSION@ for Linux x86_64

Python bindings for Cycles, Blender's path tracer, used on its own.
Project page and documentation: https://github.com/chisomobanzi/serpcycles

Needs:

- Linux on x86-64 with glibc 2.28 or newer: Ubuntu 20.04, Debian 10,
  RHEL 8 and later, or any distribution as recent.
- Python 3.10 to 3.14, with numpy.
- For the GPU, an NVIDIA card from the GTX 10 series onwards (GTX 10,
  GTX 16, RTX 20 to 50), with driver 570 or newer. Without one, Cycles
  renders on the CPU.

Use:

    import sys
    sys.path.insert(0, "/path/to/serpcycles-@VERSION@-linux-x86_64/serpcycles")
    import _serpcycles as sc
    sc.init("/path/to/serpcycles-@VERSION@-linux-x86_64")

sky/studio_small_09_2k.exr is a studio sky (Poly Haven, CC0) to light a
scene with: pass its path to set_environment(). serpcycles.json lists the
Python versions and GPU kernels inside and names the sky. The licences are
in LICENSE.txt, NOTICE.txt and license/.
