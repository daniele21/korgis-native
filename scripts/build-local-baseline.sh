#!/usr/bin/env bash
# Build reference and candidate independently from exact committed source.
# No inference, downloads, credentials, or writes to the original DS4 checkout.
set -euo pipefail
[[ $# == 1 ]] || { echo "Usage: bash scripts/build-local-baseline.sh NEW_OUTPUT_DIR" >&2; exit 2; }
[[ "$(uname -s):$(uname -m)" == "Darwin:arm64" ]] || { echo "Apple Silicon required" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIN=807d81acad0eef16bf07fd2b15bc2c502b68e5e3
HEAD="$(git -C "$ROOT" rev-parse HEAD)"
git -C "$ROOT" merge-base --is-ancestor "$PIN" "$HEAD"
[[ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ]] || { echo "Tracked changes present" >&2; exit 2; }
[[ ! -e "$1" && ! -L "$1" ]] || { echo "Output already exists" >&2; exit 2; }
mkdir -p "$1"
OUT="$(cd "$1" && pwd)"
cores="$(sysctl -n hw.logicalcpu)"
jobs=$(( cores > 1 ? cores - 1 : 1 ))
# Optional conservative cap for shared/thermally constrained hosts.
if [[ -n "${KN_BUILD_JOBS:-}" ]]; then
  [[ "$KN_BUILD_JOBS" =~ ^[1-9][0-9]*$ ]] && (( KN_BUILD_JOBS <= jobs )) || exit 2
  jobs="$KN_BUILD_JOBS"
fi
{ sw_vers; xcrun clang --version; xcrun --show-sdk-version; echo "jobs=$jobs"; } > "$OUT/toolchain.txt"
for arm in reference candidate; do
  rev="$PIN"; [[ "$arm" == reference ]] || rev="$HEAD"
  dir="$OUT/$arm"
  mkdir "$dir"
  git -C "$ROOT" archive "$rev" | tar -xf - -C "$dir"
  printf '%s\n' "$rev" > "$OUT/$arm.source-sha.txt"
  (
    cd "$dir"
    make -j "$jobs" ds4 ds4-server ds4-bench ds4-eval
    for binary in ds4 ds4-server ds4-bench ds4-eval; do
      test -x "./$binary"
      shasum -a 256 "$binary"
      "./$binary" --help > "$OUT/$arm.$binary.help.txt" 2>&1
    done
  ) 2>&1 | tee "$OUT/$arm.build.log"
  echo "KN_BUILD_PASS=$arm"
done
echo "KN_LOCAL_BASELINE_BUILD_DIR=$OUT"
echo "NO_MODEL_LOADED=1"
