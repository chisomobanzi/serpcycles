#!/usr/bin/env bash
# Assembles a download from build.sh's pieces:
#
#   scripts/package.sh --install DIR --out DIR [--modules DIR] [--kernels DIR]
#                      [--platform linux-x86_64|windows-x86_64]
#
#   --install DIR   a prefix from build.sh --gpu-host (or --gpu)
#   --modules DIR   more modules (_serpcycles.*.so or .pyd), one per Python,
#                   added beside its own
#   --kernels DIR   GPU kernels from build.sh --kernel, added to lib/
#   --platform P    what the prefix was built for, default linux-x86_64; it
#                   runs on Linux either way
#   --out DIR       where serpcycles-<version>-<platform>.tar.xz goes, and
#                   SHA256SUMS for every archive there
#
# On Linux every library in it is checked against the oldest Linux it is
# meant for: nothing may need a newer glibc than MAX_GLIBC (2.28) or a newer
# libstdc++ than MAX_GLIBCXX (3.4.25, GCC 8's). On Windows every DLL it
# imports must be in it, part of Windows, or Python's own. It also carries a
# default sky to light scenes with, from assets/sky/, named in
# serpcycles.json.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MAX_GLIBC=${MAX_GLIBC:-2.28}
MAX_GLIBCXX=${MAX_GLIBCXX:-3.4.25}
CYCLES_TAG=$(sed -n 's/^CYCLES_TAG=//p' "$ROOT/scripts/build.sh")
SKY=studio_small_09_2k.exr

install=""
modules=""
kernels=""
out=""
platform=linux-x86_64
while [ $# -gt 0 ]; do
  case $1 in
    --install) install=$2; shift ;;
    --modules) modules=$2; shift ;;
    --kernels) kernels=$2; shift ;;
    --out) out=$2; shift ;;
    --platform) platform=$2; shift ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
[ -d "$install/serpcycles" ] || {
  echo "--install must be a prefix with serpcycles/ in it" >&2; exit 2; }
[ -n "$out" ] || { echo "--out is needed" >&2; exit 2; }
case $platform in
  linux-x86_64) modglob='_serpcycles.cpython-3*-x86_64-linux-gnu.so'
                modver='s/_serpcycles\.cpython-3\([0-9]*\)-.*/3.\1/'
                readme=README-download.txt ;;
  windows-x86_64) modglob='_serpcycles.cp3*-win_amd64.pyd'
                  modver='s/_serpcycles\.cp3\([0-9]*\)-.*/3.\1/'
                  readme=README-download-windows.txt ;;
  *) echo "--platform is linux-x86_64 or windows-x86_64, not '$platform'" >&2; exit 2 ;;
esac

version=$(sed -n 's/.*m\.attr("__version__") = "\([^"]*\)".*/\1/p' "$ROOT/binding/serpcycles.cpp")
[ -n "$version" ] || { echo "no __version__ in binding/serpcycles.cpp" >&2; exit 1; }
name=serpcycles-$version-$platform
mkdir -p "$out"
out=$(cd "$out" && pwd)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
pkg=$stage/$name

cp -a "$install/." "$pkg/"
if [ -n "$modules" ]; then
  cp "$modules"/$modglob "$pkg/serpcycles/"
fi
if [ -n "$kernels" ]; then
  # On Windows lib/ holds only these: the DLLs sit beside the module.
  mkdir -p "$pkg/lib"
  cp "$kernels"/kernel_*.zst "$pkg/lib/"
fi
# Cycles loads only the compressed kernels. The standalone `cycles` program
# is built beside the module but is not part of this.
[ ! -d "$pkg/lib" ] || find "$pkg/lib" -maxdepth 1 \( -name 'kernel_*.cubin' -o -name 'kernel_*.ptx' \) -delete
rm -f "$pkg/cycles" "$pkg/cycles_precompute" "$pkg/cycles.exe" "$pkg/cycles_precompute.exe"

# LICENSE.txt, not LICENSE: beside license/ that would be one name to
# Windows and macOS, and the folder could not be unpacked.
cp "$ROOT/LICENSE" "$pkg/LICENSE.txt"
cp "$ROOT/licenses/blender-v5.2.0-license.md" "$pkg/license/blender-libraries-license.md"
cp "$ROOT/licenses/NOTICE.txt" "$pkg/NOTICE.txt"
sed "s/@VERSION@/$version/g" "$ROOT/licenses/$readme" > "$pkg/README.txt"
mkdir -p "$pkg/sky"
cp "$ROOT/assets/sky/$SKY" "$ROOT/assets/sky/README.md" "$pkg/sky/"

# What is in it, for anyone checking a download without loading it.
# Names matched in $1 (a glob), each cut down by the sed expression $2.
names() { local f out=""; shopt -s nullglob
  for f in $1; do out+="$(basename "$f" | sed "$2")"$'\n'; done
  shopt -u nullglob; printf '%s' "$out" | sort -V | paste -sd' '; }
pythons=$(names "$pkg/serpcycles/$modglob" "$modver")
cubins=$(names "$pkg/lib/kernel_sm_*.cubin.zst" 's/kernel_\(sm_[0-9]*\)\.cubin\.zst/\1/')
ptx=$(names "$pkg/lib/kernel_compute_*.ptx.zst" 's/kernel_\(compute_[0-9]*\)\.ptx\.zst/\1/')
optix=false
[ -f "$pkg/lib/kernel_optix.ptx.zst" ] && optix=true
[ -n "$pythons" ] || { echo "no modules in serpcycles/" >&2; exit 1; }
commit=${GITHUB_SHA:-$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)}
json_list() { local first=1; printf '['; for x in $1; do
  [ $first = 1 ] || printf ', '; printf '"%s"' "$x"; first=0; done; printf ']'; }
if [ "$platform" = linux-x86_64 ]; then
  requires="{\"glibc\": \"$MAX_GLIBC\", \"glibcxx\": \"$MAX_GLIBCXX\"}"
else
  requires='{"windows": "10"}'
fi
cat > "$pkg/serpcycles.json" <<EOF
{
  "name": "serpcycles",
  "version": "$version",
  "platform": "$platform",
  "cycles": "$CYCLES_TAG",
  "python": $(json_list "$pythons"),
  "cuda_kernels": $(json_list "$cubins"),
  "cuda_ptx": $(json_list "$ptx"),
  "optix_kernels": $optix,
  "sky": "sky/$SKY",
  "requires": $requires,
  "commit": "$commit"
}
EOF

# Our libraries find each other through RPATH, not RUNPATH. The linker
# searches LD_LIBRARY_PATH before a RUNPATH but after an RPATH, so with
# RUNPATH a host that sets LD_LIBRARY_PATH to its own libraries hands ours
# its versions instead: the FreeCAD snap's oneTBB 2021.11 in place of our
# libtbb.so.12.17, and libembree4 then fails to load on a missing symbol.
prefer_own_libs() {
  local f rp n=0
  while IFS= read -r -d '' f; do
    [ "$(head -c 4 "$f" | od -An -c | tr -d ' ')" = '177ELF' ] || continue
    rp=$(patchelf --print-rpath "$f" 2>/dev/null) || continue
    [ -n "$rp" ] || continue
    patchelf --force-rpath --set-rpath "$rp" "$f"
    n=$((n + 1))
  done < <(find "$pkg" -type f -print0)
  if find "$pkg" -type f -print0 | xargs -0 readelf -d 2>/dev/null | grep -q '(RUNPATH)'; then
    echo "a library still has a RUNPATH" >&2; exit 1
  fi
  echo "$n ELF files look in their own folders first (RPATH)"
}

# The oldest Linux it runs on is set by the newest symbol versions it needs.
check_linux() {
  local f syms g x bad=0 checked=0
  newer() { [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | tail -1)" != "$2" ]; }
  while IFS= read -r -d '' f; do
    [ "$(head -c 4 "$f" | od -An -c | tr -d ' ')" = '177ELF' ] || continue
    checked=$((checked + 1))
    syms=$(objdump -T "$f" 2>/dev/null || true)
    g=$({ grep -oE 'GLIBC_[0-9]+(\.[0-9]+)+' <<< "$syms" || true; } | sed 's/GLIBC_//' | sort -uV | tail -1)
    x=$({ grep -oE 'GLIBCXX_[0-9]+(\.[0-9]+)+' <<< "$syms" || true; } | sed 's/GLIBCXX_//' | sort -uV | tail -1)
    if { [ -n "$g" ] && newer "$g" "$MAX_GLIBC"; } || { [ -n "$x" ] && newer "$x" "$MAX_GLIBCXX"; }; then
      echo "too new: ${f#"$pkg"/} needs glibc ${g:-none}, libstdc++ ${x:-none}" >&2
      bad=1
    fi
  done < <(find "$pkg" -type f -print0)
  [ $bad = 0 ] || { echo "the download would not run on glibc $MAX_GLIBC" >&2; exit 1; }
  echo "$checked ELF files need no more than glibc $MAX_GLIBC and libstdc++ $MAX_GLIBCXX"
}

# On Windows nothing sets a library path, so everything a module loads with
# it, and everything those load in turn, must sit beside it, come with
# Windows, or be Python's. Plugins that Open Image Denoise and Intel's SYCL
# runtime load only when they find a GPU of theirs may also import that
# GPU's driver, which comes with the driver; nothing may be a debug build.
WINDOWS_DLLS='^(api-ms-win-.*|ext-ms-win-.*|kernel32|user32|gdi32|advapi32|shell32|shlwapi|ole32|oleaut32|ws2_32|bcrypt|crypt32|secur32|setupapi|cfgmgr32|dbghelp|psapi|version|iphlpapi|ntdll|winmm|comdlg32|userenv|powrprof|rpcrt4|opengl32|dxgi|d3d11|d3d12|ucrtbase|python3[0-9]*)\.dll$'
GPU_DRIVER_DLLS='^(nvcuda|amdhip64_[0-9]+|ze_loader)\.dll$'
DEBUG_CRT_DLLS='^(ucrtbased|vcruntime140d|vcruntime140_1d|msvcp140d)\.dll$'
check_windows() {
  local f d lower bad=0 checked=0 have
  local -A imports=() loaded=()
  for f in $(find "$pkg" -iname '*.dll' -not -path "$pkg/serpcycles/*"); do
    echo "not beside the module: ${f#"$pkg"/}" >&2
    bad=1
  done
  have=$(find "$pkg/serpcycles" -iname '*.dll' -printf '%f\n' | tr '[:upper:]' '[:lower:]' | sort -u)
  while IFS= read -r -d '' f; do
    checked=$((checked + 1))
    if [ "$(head -c 2 "$f")" != MZ ]; then
      echo "not a DLL: ${f#"$pkg"/}" >&2
      bad=1
      continue
    fi
    lower=$(basename "$f" | tr '[:upper:]' '[:lower:]')
    imports[$lower]=$(objdump -p "$f" | sed -n 's/^\s*DLL Name: //p' | tr '[:upper:]' '[:lower:]' | sort -u)
    if grep -qE "$DEBUG_CRT_DLLS" <<< "${imports[$lower]}"; then
      echo "a debug build: ${f#"$pkg"/}" >&2
      bad=1
    fi
  done < <(find "$pkg/serpcycles" -type f \( -iname '*.dll' -o -iname '*.pyd' \) -print0)
  # What importing a module loads with it, followed through every DLL.
  local todo=() next
  for f in "${!imports[@]}"; do
    case $f in *.pyd) todo+=("$f"); loaded[$f]=1 ;; esac
  done
  while [ ${#todo[@]} -gt 0 ]; do
    next=${todo[0]}; todo=("${todo[@]:1}")
    for d in ${imports[$next]}; do
      if [ -n "${imports[$d]+x}" ] && [ -z "${loaded[$d]+x}" ]; then
        loaded[$d]=1; todo+=("$d")
      fi
    done
  done
  for f in "${!imports[@]}"; do
    for d in ${imports[$f]}; do
      if grep -qxF "$d" <<< "$have" || grep -qE "$WINDOWS_DLLS" <<< "$d"; then
        continue
      fi
      if [ -z "${loaded[$f]+x}" ] && grep -qE "$GPU_DRIVER_DLLS" <<< "$d"; then
        continue
      fi
      echo "missing: $f imports $d" >&2
      bad=1
    done
  done
  [ $bad = 0 ] || { echo "the download would not load on a plain Windows" >&2; exit 1; }
  echo "$checked DLLs and modules import only what is beside them, Windows' own and" \
    "Python's (${#loaded[@]} load with the module; plugins may also import a GPU driver)"
}

if [ "$platform" = linux-x86_64 ]; then prefer_own_libs; check_linux; else check_windows; fi

# Windows and macOS see two names that differ only in case as one.
same=$(cd "$stage" && find "$name" | tr '[:upper:]' '[:lower:]' | sort | uniq -d)
[ -z "$same" ] || { echo "names that differ only in case: $same" >&2; exit 1; }

# Reproducible: names sorted, one owner, times from the commit.
epoch=${SOURCE_DATE_EPOCH:-$(git -C "$ROOT" log -1 --format=%ct 2>/dev/null || date +%s)}
tar -C "$stage" --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$epoch" \
  -cf - "$name" | xz -T0 -9 > "$out/$name.tar.xz"
(cd "$out" && sha256sum serpcycles-*.tar.xz > SHA256SUMS)
du -h "$out/$name.tar.xz" | cut -f1 | sed "s|^|$name.tar.xz: |"
cat "$pkg/serpcycles.json"
