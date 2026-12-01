#!/usr/bin/env bash
# Assembles the Linux download from build.sh's pieces:
#
#   scripts/package.sh --install DIR --out DIR [--modules DIR] [--kernels DIR]
#
#   --install DIR   a prefix from build.sh --gpu-host (or --gpu)
#   --modules DIR   more _serpcycles.*.so, one per Python, added beside its own
#   --kernels DIR   GPU kernels from build.sh --kernel, added to lib/
#   --out DIR       where serpcycles-<version>-linux-x86_64.tar.xz and
#                   SHA256SUMS go
#
# Every library in it is checked against the oldest Linux it is meant for:
# nothing may need a newer glibc than MAX_GLIBC (2.28) or a newer libstdc++
# than MAX_GLIBCXX (3.4.25, GCC 8's). It also carries a default sky to light
# scenes with, from assets/sky/, named in serpcycles.json.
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
while [ $# -gt 0 ]; do
  case $1 in
    --install) install=$2; shift ;;
    --modules) modules=$2; shift ;;
    --kernels) kernels=$2; shift ;;
    --out) out=$2; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
[ -d "$install/serpcycles" ] && [ -d "$install/lib" ] || {
  echo "--install must be a prefix with serpcycles/ and lib/" >&2; exit 2; }
[ -n "$out" ] || { echo "--out is needed" >&2; exit 2; }

version=$(sed -n 's/.*m\.attr("__version__") = "\([^"]*\)".*/\1/p' "$ROOT/binding/serpcycles.cpp")
[ -n "$version" ] || { echo "no __version__ in binding/serpcycles.cpp" >&2; exit 1; }
name=serpcycles-$version-linux-x86_64
mkdir -p "$out"
out=$(cd "$out" && pwd)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
pkg=$stage/$name

cp -a "$install/." "$pkg/"
if [ -n "$modules" ]; then
  cp "$modules"/_serpcycles.*.so "$pkg/serpcycles/"
fi
if [ -n "$kernels" ]; then
  cp "$kernels"/kernel_*.zst "$pkg/lib/"
fi
# Cycles loads only the compressed kernels. The standalone `cycles` program
# is built beside the module but is not part of this.
find "$pkg/lib" -maxdepth 1 \( -name 'kernel_*.cubin' -o -name 'kernel_*.ptx' \) -delete
rm -f "$pkg/cycles" "$pkg/cycles_precompute"

cp "$ROOT/LICENSE" "$pkg/LICENSE"
cp "$ROOT/licenses/blender-v5.2.0-license.md" "$pkg/license/blender-libraries-license.md"
cp "$ROOT/licenses/NOTICE.txt" "$pkg/NOTICE.txt"
sed "s/@VERSION@/$version/g" "$ROOT/licenses/README-download.txt" > "$pkg/README.txt"
mkdir -p "$pkg/sky"
cp "$ROOT/assets/sky/$SKY" "$ROOT/assets/sky/README.md" "$pkg/sky/"

# What is in it, for anyone checking a download without loading it.
# Names matched in $1 (a glob), each cut down by the sed expression $2.
names() { local f out=""; shopt -s nullglob
  for f in $1; do out+="$(basename "$f" | sed "$2")"$'\n'; done
  shopt -u nullglob; printf '%s' "$out" | sort -V | paste -sd' '; }
pythons=$(names "$pkg/serpcycles/_serpcycles.cpython-3*-x86_64-linux-gnu.so" \
  's/_serpcycles\.cpython-3\([0-9]*\)-.*/3.\1/')
cubins=$(names "$pkg/lib/kernel_sm_*.cubin.zst" 's/kernel_\(sm_[0-9]*\)\.cubin\.zst/\1/')
ptx=$(names "$pkg/lib/kernel_compute_*.ptx.zst" 's/kernel_\(compute_[0-9]*\)\.ptx\.zst/\1/')
optix=false
[ -f "$pkg/lib/kernel_optix.ptx.zst" ] && optix=true
[ -n "$pythons" ] || { echo "no modules in serpcycles/" >&2; exit 1; }
commit=${GITHUB_SHA:-$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)}
json_list() { local first=1; printf '['; for x in $1; do
  [ $first = 1 ] || printf ', '; printf '"%s"' "$x"; first=0; done; printf ']'; }
cat > "$pkg/serpcycles.json" <<EOF
{
  "name": "serpcycles",
  "version": "$version",
  "platform": "linux-x86_64",
  "cycles": "$CYCLES_TAG",
  "python": $(json_list "$pythons"),
  "cuda_kernels": $(json_list "$cubins"),
  "cuda_ptx": $(json_list "$ptx"),
  "optix_kernels": $optix,
  "sky": "sky/$SKY",
  "requires": {"glibc": "$MAX_GLIBC", "glibcxx": "$MAX_GLIBCXX"},
  "commit": "$commit"
}
EOF

# The oldest Linux it runs on is set by the newest symbol versions it needs.
newer() { [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | tail -1)" != "$2" ]; }
bad=0
checked=0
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

# Reproducible: names sorted, one owner, times from the commit.
epoch=${SOURCE_DATE_EPOCH:-$(git -C "$ROOT" log -1 --format=%ct 2>/dev/null || date +%s)}
tar -C "$stage" --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$epoch" \
  -cf - "$name" | xz -T0 -9 > "$out/$name.tar.xz"
(cd "$out" && sha256sum "$name.tar.xz" > SHA256SUMS)
du -h "$out/$name.tar.xz" | cut -f1 | sed "s|^|$name.tar.xz: |"
cat "$pkg/serpcycles.json"
