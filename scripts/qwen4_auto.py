"""One startup decision for the inventoried M6. Never resize a live cache."""
import os
import re
import subprocess

import qwen4_engine as engine
import qwen4_mtp_research as mtp

LAYERS = {"memory": 0, "balanced": 4, "performance": 8}
GIB = 1 << 30


def available(raw):
    """Estimate free + reclaimable inactive pages, excluding speculative double counts."""
    size = re.search(r"page size of (\d+) bytes", raw)
    if not size or int(size[1]) not in (4096, 16384):
        raise ValueError("unrecognized VM page size")

    def pages(key):
        match = re.search(r"^" + re.escape(key) + r":\s*(\d+)\.?\s*$", raw, re.M)
        if not match:
            raise ValueError("missing " + key)
        return int(match[1])

    count = pages("Pages free") + min(pages("Pages inactive"), pages("File-backed pages"))
    value = count * int(size[1])
    if value > engine.PROFILE["hardware"]["ram_bytes"]:
        raise ValueError("invalid VM counts")
    return value


def probe():
    try:
        return available(subprocess.check_output(
            ["/usr/bin/vm_stat"], text=True, timeout=4))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def choose(requested, ctx, policy, force, host, headroom):
    # Round up the measured plans (9.55 and 11.24 GiB), then reserve
    # 3 GiB for system activity and another GiB for the longer context.
    limits = {"balanced": 13, "performance": 15}
    if ctx == 8192:
        limits = {k: v + 1 for k, v in limits.items()}
    if requested == "maximum":
        if policy != "static" or host["pressure_level"] not in (1, 2):
            raise ValueError("maximum requires resident-compatible startup")
        return dict(requested=requested, selected=requested, placement="resident",
                    mtp=True, direct_layers=None, reason="maximum speed, no expert streaming")
    if requested not in ("auto", *LAYERS) or ctx not in engine.PROFILE["context"]["allowed"]:
        raise ValueError("unsupported profile or context")
    if host["pressure_level"] != 1 and not (force and host["pressure_level"] == 2):
        raise RuntimeError("normal pressure required")
    if policy != "static" or force:
        if requested not in ("auto", "memory"):
            raise ValueError("hybrid requires static cache and strict memory checks")
        selected, reason = "memory", "legacy research options restrict placement to Static2"
    elif requested != "auto":
        selected, reason = requested, "explicit profile"
    elif headroom is None:
        selected, reason = "memory", "VM estimate unavailable"
    elif host["swap_used_bytes"]:
        selected, reason = "memory", "existing swap usage"
    else:
        selected = next((p for p in ("performance", "balanced")
                         if headroom >= limits[p] * GIB), "memory")
        reason = "estimated available memory vs startup thresholds"
    n = LAYERS[selected]
    return dict(requested=requested, selected=selected, direct_layers=n,
                placement=f"hybrid{n}" if n else "static2", mtp=bool(n),
                estimated_available_bytes=headroom, thresholds_gib=limits,
                swap_used_bytes=host["swap_used_bytes"], reason=reason)


def configure(decision, policy, smoke=False):
    n = decision["direct_layers"]
    if decision["placement"] == "resident":
        env = {k:v for k,v in os.environ.items() if not k.startswith(("DS4_", "KN_"))}
        env["DS4_QWEN4_MTP_PREFILL"] = "off"
        if smoke:
            env["DS4_KN_REQ_TELEMETRY"] = "1"
        return mtp.mtp_flags("server"), env
    flags = ["--ssd-streaming-full-layers", str(n)] if n else []
    flags += mtp.mtp_flags("server", bool(n))
    env = engine.profile_env(policy)
    if n:
        env["DS4_QWEN4_MTP_PREFILL"] = "off"
    if smoke:
        env["DS4_KN_REQ_TELEMETRY"] = "1"
    return flags, env


def audit(raw, decision):
    hits = re.findall(r"kn-hybrid-direct layers=(\d+) bytes=(\d+) gib=[0-9.]+ policy=(\w+) lock=(\w+)", raw)
    n = decision["direct_layers"]
    if "Metal device" not in raw or "could not mlock all buffers" in raw:
        raise RuntimeError("Metal or memory admission not confirmed")
    if not n:
        if "kn-hybrid-direct layers=" in raw:
            raise RuntimeError("unexpected hybrid placement")
        return {"direct_layers": 0}
    if len(hits) != 1 or int(hits[0][0]) != n or int(hits[0][1]) <= 0 or hits[0][2] != "additive":
        raise RuntimeError("hybrid placement not confirmed")
    return dict(direct_layers=n, direct_bytes=int(hits[0][1]), lock=hits[0][3])


def maximum_guard(base, events, journal=None):
    """Observe warnings, allow one transient critical episode per live server."""
    reg = engine.load_module("speed_guard", "scripts/run-qwen4-regression-local.py")
    window = reg.CriticalWindow(10, events, lambda: None)
    live = lambda: False

    def begin(proc):
        nonlocal live
        live = lambda: proc.poll() is None

    guard = reg.local.observed_guard(base, True, journal,
        pressure_gate=lambda h: window.observe(h, "maximum", running=live()))
    guard.begin = begin
    guard.finish = window.finish
    return guard
