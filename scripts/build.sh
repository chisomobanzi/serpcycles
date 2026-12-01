#!/usr/bin/env bash
# Builds Cycles with the serpcycles module and installs both into one prefix:
#
#   <prefix>/serpcycles   the module, _serpcycles.*.so
#   <prefix>/lib          Cycles' libraries and GPU kernels
#   <prefix>/license      their licences
#
# usage: scripts/build.sh [options]
#   --gpu              NVIDIA kernels (OptiX and CUDA); needs the CUDA toolkit
#   --cuda-arch LIST   GPU kernels to build, default "sm_75;sm_86;sm_89;sm_120;compute_75"
#                      (RTX 20, 30, 40 and 50, and PTX for newer cards)
#   --cuda DIR         the CUDA toolkit, default /usr/local/cuda
#   --native           the CPU kernel for this machine only: quicker to build,
#                      but not for sharing, as it may use instructions other
#                      CPUs lack
#   --work DIR         where the sources and the build go, default ./work
#   --prefix DIR       install prefix, default <work>/install
#   --python PY        the Python to build for, default python3
#   --jobs N           parallel jobs, default the number of CPUs
#
# Each GPU kernel takes a long time (about 30 minutes) and about 8 GB of
# memory; they build one at a time.
set -euo pipefail

CYCLES_TAG=v5.2.0
OPTIX_TAG=v8.1.0
PYBIND11_VERSION=3.1.0
ROOT=$(cd "$(dirname "$0")/.." && pwd)

gpu=OFF
native=OFF
arch="sm_75;sm_86;sm_89;sm_120;compute_75"
cuda=/usr/local/cuda
work=$ROOT/work
prefix=""
python=python3
jobs=$(nproc)
while [ $# -gt 0 ]; do
  case $1 in
    --gpu) gpu=ON ;;
    --cuda-arch) arch=$2; shift ;;
    --cuda) cuda=$2; shift ;;
    --native) native=ON ;;
    --work) work=$2; shift ;;
    --prefix) prefix=$2; shift ;;
    --python) python=$2; shift ;;
    --jobs) jobs=$2; shift ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

git lfs version > /dev/null 2>&1 || { echo "git-lfs is needed (apt install git-lfs)" >&2; exit 1; }
python=$(command -v "$python") || { echo "no Python called $python" >&2; exit 1; }
mkdir -p "$work"
work=$(cd "$work" && pwd)
prefix=${prefix:-$work/install}
build=$work/build-$([ $gpu = ON ] && echo gpu || echo cpu)
cycles=$work/cycles

# Cycles, at the tag this module is written against.
if [ ! -d "$cycles/.git" ]; then
  git clone --depth 1 --branch "$CYCLES_TAG" https://projects.blender.org/blender/cycles.git "$cycles"
fi

# Blender's prebuilt libraries for that Cycles (git LFS), without the large
# parts Cycles does not use here: about 250 MB of the 2.2 GB. Embree is
# built with Intel GPU support, so it needs dpcpp's libsycl to load even
# with no Intel GPU.
# Cycles marks the submodule "update = none"; its `make update` turns it on
# like this first.
git -C "$cycles" config --local submodule.lib/linux_x64.update checkout
GIT_LFS_SKIP_SMUDGE=1 git -C "$cycles" submodule update --init --depth 1 lib/linux_x64
libs=$cycles/lib/linux_x64
git -C "$libs" lfs install --local > /dev/null
git -C "$libs" lfs pull \
  --exclude="dpcpp/**,llvm/**,python/**,usd/**,osl/**,shaderc/**,ffmpeg/**,openvdb/**,alembic/**,materialx/**"
git -C "$libs" lfs pull --include="dpcpp/lib/libsycl*,dpcpp/lib/libur_*,dpcpp/lib/libxptifw*"

# The one change to Cycles: build the module inside its CMake tree.
git -C "$cycles" checkout -- src/app/CMakeLists.txt
git -C "$cycles" apply "$ROOT/patches/cycles-app-hook.patch"

# pybind11, for this build only.
"$python" -m pip install --quiet --upgrade --target "$work/deps" "pybind11==$PYBIND11_VERSION"

gpu_flags=()
if [ $gpu = ON ]; then
  # NVIDIA's OptiX headers, under NVIDIA's licence: needed to build, not to run.
  if [ ! -d "$work/optix" ]; then
    git clone --depth 1 --branch "$OPTIX_TAG" https://github.com/NVIDIA/optix-dev.git "$work/optix"
  fi
  [ -x "$cuda/bin/nvcc" ] || { echo "no nvcc in $cuda/bin (see --cuda)" >&2; exit 1; }
  export PATH=$cuda/bin:$PATH
  gpu_flags=(-DWITH_CYCLES_CUDA_BINARIES=ON "-DCYCLES_CUDA_BINARIES_ARCH=$arch"
             -DWITH_CYCLES_CUDA_BUILD_SERIAL=ON "-DOPTIX_ROOT_DIR=$work/optix"
             "-DCUDA_TOOLKIT_ROOT_DIR=$cuda")
fi

cmake -S "$cycles" -B "$build" \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DWITH_CYCLES_STANDALONE_GUI=OFF -DWITH_CYCLES_USD=OFF \
  -DWITH_CYCLES_HYDRA_RENDER_DELEGATE=OFF -DWITH_CYCLES_OSL=OFF \
  -DWITH_CYCLES_ALEMBIC=OFF -DWITH_CYCLES_OPENVDB=OFF -DWITH_CYCLES_NANOVDB=OFF \
  -DWITH_CYCLES_PATH_GUIDING=OFF -DWITH_CYCLES_NATIVE_ONLY=$native \
  -DWITH_CYCLES_DEVICE_CUDA=$gpu -DWITH_CYCLES_DEVICE_OPTIX=$gpu \
  -DWITH_CYCLES_DEVICE_HIP=OFF -DWITH_CYCLES_DEVICE_ONEAPI=OFF \
  "${gpu_flags[@]}" \
  -DSERPENTINE_BINDING_DIR="$ROOT/binding" \
  -Dpybind11_DIR="$work/deps/pybind11/share/cmake/pybind11" \
  -DPYBIND11_FINDPYTHON=ON -DPython_EXECUTABLE="$python"
cmake --build "$build" -j "$jobs"
cmake --install "$build"
echo "installed into $prefix"
