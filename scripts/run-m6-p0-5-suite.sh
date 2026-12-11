#!/usr/bin/env bash
# Run P0-5 in one physical campaign; retain partial evidence on failure.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$HOME/Personal/korgis-native-results"
PREVIOUS="$ROOT/wave3b-20261210-144214"
CACHE8="$ROOT/p0-cache-sweep-20261211-165945/cache8"
PAIRS="${1:-2}"
RUN="$ROOT/p0-5-suite-$(date +%Y%m%d-%H%M%S)"
ZIP="$RUN.zip"
mkdir -p "$ROOT"
mkdir "$RUN"

finalize() {
    rc=$?
    trap - EXIT
    set +e
    printf 'exit_code=%s\nfinished=%s\n' "$rc" "$(date)" >> "$RUN/suite-status.txt"
    python3 - "$RUN" "$ZIP" <<'PY'
from pathlib import Path
import os
import sys
import zipfile

root, output = map(Path, sys.argv[1:])
with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in {"source", ".git", "__pycache__", "logits"})
        for name in sorted(files):
            p = Path(folder) / name
            if p.suffix.lower() in {".json", ".csv", ".log", ".txt", ".jsonl", ".tsv"} and not p.is_symlink():
                z.write(p, p.relative_to(root.parent))
print(f"EVIDENCE_ZIP={output}")
print(f"ZIP_SIZE_MB={output.stat().st_size/1024**2:.2f}")
PY
    zip_rc=$?
    echo "RESULTS_DIR=$RUN"
    echo "SUITE_EXIT_CODE=$rc"
    echo "ZIP_EXIT_CODE=$zip_rc"
    if [ "$rc" -eq 0 ]; then exit "$zip_rc"; fi
    exit "$rc"
}
trap finalize EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "started=$(date)" > "$RUN/suite-status.txt"
cd "$REPO"
git rev-parse HEAD > "$RUN/commit.txt"
git status --short > "$RUN/git-status.txt"
test "$(git branch --show-current)" = "experiment/phase-aware-expert-cache"
test ! -s "$RUN/git-status.txt"
test -d "$PREVIOUS"
test -f "$CACHE8/summary.json"

python3 scripts/run-m6-p0-5.py --self-test 2>&1 | tee "$RUN/self-test.log"
caffeinate -i python3 -u scripts/run-m6-p0-5.py \
    --previous "$PREVIOUS" --cache8 "$CACHE8" --out "$RUN/profile" \
    --pairs "$PAIRS" --quiet-host 2>&1 | tee "$RUN/profile.log"

python3 - "$RUN/profile/summary.json" "$PAIRS" <<'PY'
import json
import sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text())
assert r["status"] == "measurements_complete_review_required"
assert r["parity"] == "bitwise_pass"
assert len(r["runs"]) == 4 + 4 * int(sys.argv[2])
print("P05_CAMPAIGN_COMPLETE=1")
PY
echo "ALL_CAMPAIGNS_COMPLETED" >> "$RUN/suite-status.txt"
