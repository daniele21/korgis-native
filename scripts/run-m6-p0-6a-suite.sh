#!/usr/bin/env bash
# One sequential physical P0-6A campaign, private evidence export.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$HOME/Personal/korgis-native-results"
PREVIOUS="$ROOT/wave3b-20261210-144214"
PROFILE="$ROOT/p0-5-suite-20261211-172130/profile"
RUN="$ROOT/p0-6a-suite-$(date +%Y%m%d-%H%M%S)"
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
import os,sys,zipfile
root,output=map(Path,sys.argv[1:])
with zipfile.ZipFile(output,"w",zipfile.ZIP_DEFLATED,allowZip64=True) as z:
    for folder,dirs,files in os.walk(root):
        dirs[:]=sorted(d for d in dirs if d not in {"source",".git","__pycache__","logits"})
        for name in sorted(files):
            p=Path(folder)/name
            if p.suffix.lower() in {".json",".csv",".log",".txt",".jsonl",".tsv"} and not p.is_symlink():
                z.write(p,p.relative_to(root.parent))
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
test -f "$PROFILE/summary.json"
python3 scripts/run-m6-p0-6a.py --self-test 2>&1 | tee "$RUN/self-test.log"
caffeinate -i python3 -u scripts/run-m6-p0-6a.py \
    --previous "$PREVIOUS" --profile "$PROFILE" --out "$RUN/roofline" \
    --quiet-host 2>&1 | tee "$RUN/roofline.log"
python3 - "$RUN/roofline/summary.json" <<'PY'
import json,sys
from pathlib import Path
r=json.loads(Path(sys.argv[1]).read_text())
assert r["status"]=="measurements_complete_review_required"
assert len(r["groups"])==8
assert all(g["checked_matrices"]==g["selected_matrix_count"] for g in r["groups"])
print("P06A_CAMPAIGN_COMPLETE=1")
PY
echo "ALL_CAMPAIGNS_COMPLETED" >> "$RUN/suite-status.txt"
