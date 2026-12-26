#!/usr/bin/env python3
"""Summarize DS4_KN_LAYER_COST lines (kn-layer-cost ...) from server/CLI logs.

The counters are cumulative for the process (warmup included) and only cover
layers that went through the streamed MoE path; direct layers do not appear.
Wall time is CPU-side time inside the streamed MoE call: `sync` is the entry
GPU drain (which also contains GPU work queued since the previous layer),
`rest` is router readback, cache lookup, reads, staging and encode, during
which the GPU has no queued work.
"""
import argparse
import json
from pathlib import Path


def parse(text):
    rows = {}
    for line in text.splitlines():
        i = line.find("kn-layer-cost ")
        if i < 0:
            continue
        f = dict(kv.split("=", 1) for kv in line[i:].split()[1:] if "=" in kv)
        layer = int(f["layer"])
        rows[layer] = {k: (f[k] if k == "label" else float(f[k])) for k in f}
    return [rows[k] for k in sorted(rows)]


def summarize(rows, bucket="dec"):
    out = []
    for r in rows:
        calls = r[bucket + "_calls"]
        wall, sync = r[bucket + "_wall_ms"], r[bucket + "_sync_ms"]
        lookups = r["hits"] + r["misses"]
        out.append(dict(layer=int(r["layer"]), calls=int(calls),
                        wall_ms_call=wall / calls if calls else None,
                        sync_ms_call=sync / calls if calls else None,
                        rest_ms_call=(wall - sync) / calls if calls else None,
                        hit_rate=r["hits"] / lookups if lookups else None,
                        pread_ms=r["pread_ms"], pread_gib=r["pread_bytes"] / 2**30))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--bucket", choices=("dec", "pre"), default="dec")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    for path in args.logs:
        table = summarize(parse(path.read_text(errors="replace")), args.bucket)
        if args.json:
            print(json.dumps({"log": path.name, "layers": table}))
            continue
        print(f"# {path}")
        print("layer calls wall/call sync/call rest/call hit_rate pread_ms")
        for t in table:
            if not t["calls"]:
                continue
            print(f"{t['layer']:5d} {t['calls']:5d} {t['wall_ms_call']:9.3f} {t['sync_ms_call']:9.3f} "
                  f"{t['rest_ms_call']:9.3f} {t['hit_rate'] or 0:8.3f} {t['pread_ms']:8.1f}")
        live = [t for t in table if t["calls"]]
        if live:
            calls = max(t["calls"] for t in live)
            wall = sum(t["wall_ms_call"] * t["calls"] for t in live) / calls
            rest = sum(t["rest_ms_call"] * t["calls"] for t in live) / calls
            print(f"streamed layers={len(live)} per-call-step wall={wall:.2f} ms rest={rest:.2f} ms")
            top = sorted(live, key=lambda t: -t["rest_ms_call"])[:8]
            print("highest rest/call:", ", ".join(f"L{t['layer']}={t['rest_ms_call']:.2f}" for t in top))


if __name__ == "__main__":
    main()
