#!/usr/bin/env python3
"""One-shot reviewed source publication, never used at runtime."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
root=Path(__file__).resolve().parents[1]
manifest=root/"profiles/qwen4/native-source.json"
data=json.loads(manifest.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
for name, expected in data["files"].items():
    if sha(root/name)!=expected: raise RuntimeError("source drift: "+name)
core=root/"ds4.c"
s=core.read_text()
for old,new in json.loads((root/"scripts/qwen4-phase-edits.json").read_text()):
    if s.count(old)!=1: raise RuntimeError("anchor drift: "+old[:100])
    s=s.replace(old,new,1)
core.write_text(s)
make=root/"Makefile"
s=make.read_text()
s,n=re.subn(r"(?m)^([^\n:]+: ds4\.c ds4\.h)(?= )",r"\1 kn_qwen4_cache_policy.h",s)
if n<2: raise RuntimeError("Makefile dependency anchors missing")
make.write_text(s)
data["files"]["kn_qwen4_cache_policy.h"]=sha(root/"kn_qwen4_cache_policy.h")
data["files"]={name:sha(root/name) for name in data["files"]}
data["policy_revision"]=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=root).strip()
data["limitations"]=["static default","opt-in engine-lifetime cold-grow; no populated shrink","physical qualification pending"]
manifest.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
