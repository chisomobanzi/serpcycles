#!/usr/bin/env bash
# Builds Cycles with the serpcycles module and installs both into one prefix:
#
#   <prefix>/serpcycles   the module, _serpcycles.*.so
#   <prefix>/lib          Cycles' libraries and GPU kernels
#   <prefix>/license      their licences
#
# On Windows it runs in Git Bash with Visual Studio's MSVC, for the CPU
# or --gpu-host: the GPU kernels are the same files on every system, so they
# come from a Linux build. Cycles' DLLs go beside the module there, in
# <prefix>/serpcycles, which is where Windows looks for a module's DLLs.
#
# usage: scripts/build.sh [options]
#   --gpu              NVIDIA support with its kernels (OptiX and CUDA); needs
#                      the CUDA toolkit
#   --gpu-host         NVIDIA support without the kernels, so no CUDA toolkit
#                      is needed; add the kernels to <prefix>/lib with --kernel
#   --kernel ARCH      build one GPU kernel into <prefix>/lib and nothing else:
#                      sm_XX or compute_XX for CUDA, or optix; needs the CUDA
#                      toolkit
#   --fetch-only       fetch Cycles and the libraries, then stop
#   --cuda-arch LIST   kernels for --gpu, default
#                      "sm_61;sm_75;sm_86;sm_89;sm_120;compute_75" (GTX 10,
#                      GTX 16 and RTX 20, RTX 30, 40 and 50, and PTX for
#                      newer cards)
#   --cuda DIR         the CUDA toolkit, default /usr/local/cuda
#   --native           the CPU kernel for this machine only: quicker to build,
#                      but not for sharing, as it may use instructions other
#                      CPUs lack
#   --work DIR         where the sources and the build go, default ./work
#   --prefix DIR       install prefix, default <work>/install
#   --python PY        the Python to build for, default python3
#   --jobs N           parallel jobs, default the number of CPUs
#
# Each CUDA kernel takes a few minutes (2.5 to 4 on GitHub's 4-core
# machines) and several GB of memory; --gpu builds them one at a time.
set -euo pipefail

CYCLES_TAG=v5.2.0
OPTIX_TAG=v8.1.0
PYBIND11_VERSION=3.1.0
ROOT=$(cd "$(dirname "$0")/.." && pwd)

mode=cpu
kernel=""
native=OFF
arch="sm_61;sm_75;sm_86;sm_89;sm_120;compute_75"
cuda=/usr/local/cuda
work=$ROOT/work
prefix=""
python=python3
jobs=$(nproc 2>/dev/null || echo 4)
while [ $# -gt 0 ]; do
  case $1 in
    --gpu) mode=gpu ;;
    --gpu-host) mode=gpu-host ;;
    --kernel) mode=kernel; kernel=$2; shift ;;
    --fetch-only) mode=fetch ;;
    --cuda-arch) arch=$2; shift ;;
    --cuda) cuda=$2; shift ;;
    --native) native=ON ;;
    --work) work=$2; shift ;;
    --prefix) prefix=$2; shift ;;
    --python) python=$2; shift ;;
    --jobs) jobs=$2; shift ;;
    -h|--help) sed -n '2,31p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
if [ $mode = kernel ] && ! [[ $kernel =~ ^(optix|sm_[0-9]+|compute_[0-9]+)$ ]]; then
  echo "--kernel takes sm_XX, compute_XX or optix, not '$kernel'" >&2; exit 2
fi

case $(uname -s) in
  MINGW*|MSYS*|CYGWIN*) os=windows; libplat=windows_x64 ;;
  *) os=linux; libplat=linux_x64 ;;
esac
if [ $os = windows ] && { [ $mode = gpu ] || [ $mode = kernel ]; }; then
  echo "on Windows, build for the CPU or with --gpu-host; take the GPU kernels from a Linux build" >&2
  exit 2
fi
# CMake on Windows wants C:/like/this, not Git Bash's /c/like/this.
nat() { if [ $os = windows ]; then cygpath -m "$1"; else printf '%s' "$1"; fi; }

if [ $mode != kernel ] && [ $mode != fetch ]; then
  python=$(command -v "$python") || { echo "no Python called $python" >&2; exit 1; }
  pytag=$("$python" -c 'import sys; print("cp%d%d" % sys.version_info[:2])')
fi
mkdir -p "$work"
work=$(cd "$work" && pwd)
prefix=${prefix:-$work/install}
mkdir -p "$prefix"
prefix=$(cd "$prefix" && pwd)
cycles=$work/cycles
# One build folder per kind of build, and per Python for the module, since
# a folder configured for one Python keeps that Python's module suffix.
if [ $mode = kernel ]; then
  build=$work/build-kernel-$kernel
elif [ $mode = fetch ]; then
  build=""
else
  build=$work/build-$mode-$pytag
fi

# A complete fetch leaves this behind, so a copy of the sources (a CI cache,
# say) builds without git-lfs.
fetched=$cycles/.serpcycles-fetched-$CYCLES_TAG
if [ -f "$fetched" ]; then
  echo "using the sources fetched before ($cycles)"
else
  git lfs version > /dev/null 2>&1 || { echo "git-lfs is needed (apt install git-lfs)" >&2; exit 1; }

  # Cycles, at the tag this module is written against.
  # As committed: the patch below is applied to these files, and Windows'
  # usual CRLF checkout would not match it.
  if [ ! -d "$cycles/.git" ]; then
    git -c core.autocrlf=false clone --depth 1 --branch "$CYCLES_TAG" \
      https://projects.blender.org/blender/cycles.git "$cycles"
  fi

  # Blender's prebuilt libraries for that Cycles (git LFS), without the large
  # parts Cycles does not use here: about 250 MB of the 2.2 GB on Linux.
  # Embree is built with Intel GPU support, so it needs dpcpp's SYCL runtime
  # to load even with no Intel GPU. Windows' libraries also carry debug
  # builds and their symbols, which a release build never reads.
  # Cycles marks the submodule "update = none"; its `make update` turns it on
  # like this first.
  git -C "$cycles" config --local submodule.lib/$libplat.update checkout
  GIT_LFS_SKIP_SMUDGE=1 git -C "$cycles" -c core.autocrlf=false \
    submodule update --init --depth 1 lib/$libplat
  libs=$cycles/lib/$libplat
  git -C "$libs" lfs install --local > /dev/null
  skip="dpcpp/**,llvm/**,python/**,usd/**,osl/**,shaderc/**,ffmpeg/**,openvdb/**,alembic/**,materialx/**"
  if [ $os = windows ]; then
    skip+=",MaterialX/**,**/*.pdb,**/*_d.lib,**/*_d.dll,**/*_d_*.lib,**/*_d_*.dll,**/*_debug.lib,**/*_debug.dll"
    sycl="dpcpp/bin/sycl8.dll,dpcpp/bin/ur_loader.dll,dpcpp/bin/ur_win_proxy_loader.dll"
    sycl+=",dpcpp/bin/ur_adapter_level_zero.dll,dpcpp/bin/ur_adapter_level_zero_v2.dll,dpcpp/bin/xptifw.dll"
    sycl+=",dpcpp/lib/sycl8.lib"
  else
    sycl="dpcpp/lib/libsycl*,dpcpp/lib/libur_*,dpcpp/lib/libxptifw*"
  fi
  git -C "$libs" lfs pull --exclude="$skip"
  git -C "$libs" lfs pull --include="$sycl"
  touch "$fetched"
fi

# The one change to Cycles: build the module inside its CMake tree.
git -C "$cycles" checkout -- src/app/CMakeLists.txt
git -C "$cycles" apply "$ROOT/patches/cycles-app-hook.patch"
[ $mode = fetch ] && { echo "fetched into $cycles"; exit 0; }

# NVIDIA's OptiX headers, under NVIDIA's licence: needed to build, not to run.
if [ $mode != cpu ] && [ ! -d "$work/optix" ]; then
  git clone --depth 1 --branch "$OPTIX_TAG" https://github.com/NVIDIA/optix-dev.git "$work/optix"
fi
if [ $mode = gpu ] || [ $mode = kernel ]; then
  [ -x "$cuda/bin/nvcc" ] || { echo "no nvcc in $cuda/bin (see --cuda)" >&2; exit 1; }
  export PATH=$cuda/bin:$PATH
fi

flags=()
case $mode in
  cpu)
    flags=(-DWITH_CYCLES_DEVICE_CUDA=OFF -DWITH_CYCLES_DEVICE_OPTIX=OFF) ;;
  gpu)
    flags=(-DWITH_CYCLES_DEVICE_CUDA=ON -DWITH_CYCLES_DEVICE_OPTIX=ON
           -DWITH_CYCLES_CUDA_BINARIES=ON "-DCYCLES_CUDA_BINARIES_ARCH=$arch"
           -DWITH_CYCLES_CUDA_BUILD_SERIAL=ON "-DOPTIX_ROOT_DIR=$work/optix"
           "-DCUDA_TOOLKIT_ROOT_DIR=$cuda") ;;
  gpu-host)
    # Cycles loads the CUDA driver at run time, so the host side needs no
    # toolkit; it looks for the kernels in <prefix>/lib when a GPU is used.
    flags=(-DWITH_CYCLES_DEVICE_CUDA=ON -DWITH_CYCLES_DEVICE_OPTIX=ON
           -DWITH_CYCLES_CUDA_BINARIES=OFF -DWITH_CUDA_DYNLOAD=ON
           "-DOPTIX_ROOT_DIR=$(nat "$work/optix")") ;;
  kernel)
    # The OptiX kernels' target comes after the CUDA one, so for those an
    # empty list keeps every CUDA kernel out of the build.
    k_arch=$kernel
    k_optix=OFF
    if [ "$kernel" = optix ]; then k_arch=""; k_optix=ON; fi
    flags=(-DWITH_CYCLES_DEVICE_CUDA=ON "-DWITH_CYCLES_DEVICE_OPTIX=$k_optix"
           -DWITH_CYCLES_CUDA_BINARIES=ON "-DCYCLES_CUDA_BINARIES_ARCH=$k_arch"
           "-DOPTIX_ROOT_DIR=$work/optix" "-DCUDA_TOOLKIT_ROOT_DIR=$cuda") ;;
esac
if [ $mode != kernel ]; then
  # pybind11, for this build only.
  "$python" -m pip install --quiet --upgrade --target "$work/deps" "pybind11==$PYBIND11_VERSION"
  flags+=(-DSERPENTINE_BINDING_DIR="$(nat "$ROOT/binding")"
          -Dpybind11_DIR="$(nat "$work/deps/pybind11/share/cmake/pybind11")"
          -DPYBIND11_FINDPYTHON=ON -DPython_EXECUTABLE="$(nat "$python")")
fi

cmake -S "$(nat "$cycles")" -B "$(nat "$build")" \
  -DCMAKE_INSTALL_PREFIX="$(nat "$prefix")" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DWITH_CYCLES_STANDALONE_GUI=OFF -DWITH_CYCLES_USD=OFF \
  -DWITH_CYCLES_HYDRA_RENDER_DELEGATE=OFF -DWITH_CYCLES_OSL=OFF \
  -DWITH_CYCLES_ALEMBIC=OFF -DWITH_CYCLES_OPENVDB=OFF -DWITH_CYCLES_NANOVDB=OFF \
  -DWITH_CYCLES_PATH_GUIDING=OFF -DWITH_CYCLES_NATIVE_ONLY=$native \
  -DWITH_CYCLES_DEVICE_HIP=OFF -DWITH_CYCLES_DEVICE_ONEAPI=OFF \
  "${flags[@]}"

if [ $mode = kernel ]; then
  mkdir -p "$prefix/lib"
  if [ "$kernel" = optix ]; then
    cmake --build "$build" -j "$jobs" --target cycles_kernel_optix
    cp "$build"/src/kernel/device/optix/kernel_optix*.ptx.zst "$prefix/lib/"
  else
    cmake --build "$build" -j "$jobs" --target cycles_kernel_cuda
    cp "$build"/src/kernel/device/cuda/kernel_"$kernel".*.zst "$prefix/lib/"
  fi
  ls -l "$prefix/lib"/kernel_*.zst
  exit 0
fi
cmake --build "$(nat "$build")" --config Release -j "$jobs"
cmake --install "$(nat "$build")" --config Release
if [ $os = windows ]; then
  # Cycles installs its DLLs, and the C++ runtime's, at the top of the
  # prefix, beside where its own program would go.
  mv "$prefix"/*.dll "$prefix/serpcycles/"
  # Cycles also installs a few debug DLLs: those the fetch skipped are
  # still git LFS's few-line pointers, the rest need the debug C++ runtime.
  for f in "$prefix"/serpcycles/*.dll; do
    if [ "$(head -c 24 "$f")" = "version https://git-lfs." ] ||
       grep -q -a -i 'ucrtbased\.dll' "$f"; then
      echo "not installing the debug build $(basename "$f")"
      rm "$f"
    fi
  done
fi
if [ $mode != cpu ]; then
  mkdir -p "$prefix/license"
  cp "$work/optix/LICENSE.txt" "$prefix/license/NVIDIA-OptiX-SDK-license.txt"
fi
echo "installed into $prefix"
