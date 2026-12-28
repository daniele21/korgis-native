#!/usr/bin/env python3
"""KN-06/07/21/22. Same-GGUF, single-session HTTP screen on the M6.

prepare builds isolated servers. probe checks activation. screen measures paired
warm requests. No release qualification or implicit fallback between arms.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import qwen4_engine as engine

http = engine.load_module("kn_mtp_http", "scripts/run-qwen4-mtp-http-local.py")
base, local, reg = http.base, http.local, http.regression
UPSTREAM = "3386db4074203644fe089be721aa20a4c8069b7a"
LLAMA_SOURCE = "7b923e60af99239b876f33c192b736623ab573cf"
MODEL_SHA = "9f4ec1d7a5d00d838ff14ba914076367dd5fa9e58bcb502d0b958de1673ba956"
DEFAULT_MODEL = Path.home() / "Personal/ds4-qwen4/gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf"
RESULTS = Path.home() / "Personal/korgis-native-results"
BUDGET = {"chat-it-short": 128, "code-long-greedy": 512,
          "prose-it-greedy": 384, "json-structured": 256}
# KN hybrid direct (experimental): static2 plus N trunk layers read in place.
HYBRID = {"hybrid4": 4, "hybrid8": 8, "hybrid12": 12, "hybrid16": 16}
BASE_PROFILES = ("llama", "dwarfstar", "native", "static2", "dwarfstar_static2")
PROFILES = (*BASE_PROFILES, *HYBRID)
STREAMED = {"static2": "native", "dwarfstar_static2": "dwarfstar", **{h: "native" for h in HYBRID}}
NATIVE_STREAMED = ("static2", *HYBRID)
HYBRID_LINE = re.compile(r"kn-hybrid-direct layers=(\d+) bytes=(\d+) gib=([0-9.]+) policy=(\w+) lock=(\w+)")
DRAFT_LOG = re.compile(r"draft acceptance\s*=.*?\(\s*(\d+) accepted\s*/\s*(\d+) generated\)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    base.write_json(tmp, data)
    tmp.replace(path)


def revision():
    return engine.git("rev-parse", "HEAD").decode().strip()


def clean_env():
    return {k: v for k, v in os.environ.items()
            if not k.startswith(("LLAMA_", "GGML_", "DS4_", "KN_"))}


def checkout(project, sha, dest, log):
    """Fetch one exact commit into a new directory. No changes to existing repos."""
    url = f"https://github.com/{project}.git"
    subprocess.run(["git", "init", "-q", str(dest)], check=True)
    for cmd in (["fetch", "--depth=1", "--no-tags", url, sha], ["checkout", "--detach", sha]):
        subprocess.run(["git", *cmd], cwd=dest, check=True, stdout=log, stderr=subprocess.STDOUT)
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip() != sha:
        raise RuntimeError("unexpected upstream revision")


def prepare(args):
    build = args.build_dir
    jobs = str(max(1, (os.cpu_count() or 2) - 1))
    llama = shutil.which(os.path.expanduser(args.llama_server)) if not args.build_llama else None
    if not llama and not args.build_llama:
        raise RuntimeError("llama-server missing. Use --llama-server PATH or --build-llama with CMake")
    if args.build_llama and not shutil.which("cmake"):
        raise RuntimeError("CMake required by --build-llama")
    build.mkdir(parents=True, exist_ok=False)
    with (build / "external-build.log").open("w") as log:
        def make(where, cmd):
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, check=True, cwd=where, stdout=log, stderr=subprocess.STDOUT,
                           env=clean_env())
        if args.build_llama:
            src = build / "llama.cpp"
            checkout("ggml-org/llama.cpp", LLAMA_SOURCE, src, log)
            make(src, ["cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                       "-DGGML_METAL=ON", "-DGGML_METAL_EMBED_LIBRARY=ON", "-DBUILD_SHARED_LIBS=OFF",
                       "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_UI=OFF"])
            make(src, ["cmake", "--build", "build", "--config", "Release", "--target",
                       "llama-server", "--parallel", jobs])
            llama = src / "build/bin/llama-server"
        llama = Path(llama).resolve(strict=True)
        version = subprocess.run([str(llama), "--version"], env=clean_env(), check=True,
                                 timeout=30, capture_output=True, text=True)
        help_run = subprocess.run([str(llama), "--help"], env=clean_env(), check=True,
                                  timeout=60, capture_output=True, text=True)
        help_text = help_run.stdout + help_run.stderr
        (build / "llama-help.txt").write_text(help_text)
        for option in ("--spec-type", "draft-mtp", "--spec-draft-n-max", "--no-cache-prompt",
                       "--load-mode", "--reasoning"):
            if option not in help_text:
                raise RuntimeError(f"llama-server help missing {option}. Try --build-llama")
        upstream = build / "dwarfstar"
        checkout("antirez/ds4", UPSTREAM, upstream, log)
        make(upstream, ["make", "-j", jobs, "ds4-server"])
    engine.build_locked(build / "native")
    native, _ = engine.verify_build(build / "native")
    bins = {"llama": llama, "dwarfstar": upstream / "ds4-server", "native": native / "ds4-server"}
    save(build / "servers.json", {
        "native_revision": revision(), "upstream_revision": UPSTREAM,
        "llama_revision": LLAMA_SOURCE if args.build_llama else None,
        "llama_version": (version.stdout + version.stderr).strip(),
        "paths": {k: str(p) for k, p in bins.items()},
        "sha256": {k: engine.digest(p) for k, p in bins.items()},
    })
    print("Build ready", build)


def verify_build(build):
    meta = json.loads((build / "servers.json").read_text())
    native, info = engine.verify_build(build / "native")
    if (meta["native_revision"] != revision() or info["revision"] != revision()
            or meta["upstream_revision"] != UPSTREAM
            or native / "ds4-server" != Path(meta["paths"]["native"])):
        raise RuntimeError("build revision mismatch. Prepare a new build directory")
    dwarf = build / "dwarfstar"
    if (Path(meta["paths"]["dwarfstar"]) != dwarf / "ds4-server"
            or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dwarf, text=True).strip() != UPSTREAM):
        raise RuntimeError("wrong DwarfStar checkout")
    # The Apple backend can load kernel source from the working directory.
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=dwarf, check=True)
    for src in (ROOT / "metal").glob("*.metal"):
        if engine.digest(src) != engine.digest(native / "metal" / src.name):
            raise RuntimeError("native Metal source drift")
    for name, path in meta["paths"].items():
        if engine.digest(path) != meta["sha256"][name]:
            raise RuntimeError("binary drift: " + name)
    return meta


def schedule(profiles, rounds, maximum=False):
    """Two mirrored rounds, rotating the starting profile between pairs."""
    arms = [p + "_" + m for p in profiles for m in (("on",) if maximum else ("off", "on"))]
    orders = []
    for i in range(rounds):
        start = (i // 2) % len(arms)
        row = arms[start:] + arms[:start]
        orders.append(row[::-1] if i % 2 else row)
    return orders


def suite(mode):
    limits = {"code-long-greedy": 48} if mode == "probe" else BUDGET
    return [dict(s, max_tokens=limits[s["name"]])
            for s in http.build_suite("screen") if s["name"] in limits]


def server_config(name, exe, model, port):
    profile, state = name.rsplit("_", 1)
    on = state == "on"
    env = clean_env()
    if profile == "llama":
        flags = ["-m", str(model), "-c", "4096", "-np", "1", "--alias", http.MODEL,
                 "--jinja", "--reasoning", "off", "--no-mmproj", "--no-cache-prompt",
                 "--cache-ram", "0", "--no-warmup", "--load-mode", "mmap", "-lv", "4",
                 "--spec-type", "draft-mtp" if on else "none"]
        if on:
            flags += ["--spec-draft-n-max", "2"]
    else:
        if profile in STREAMED:
            flags = engine.profile_flags(model)
            if profile in NATIVE_STREAMED:
                env.update({k: v for k, v in engine.profile_env().items() if k.startswith("DS4_")})
                # Same per-layer cost telemetry in every native streamed arm.
                env["DS4_KN_LAYER_COST"] = "1"
            if profile in HYBRID:
                flags += ["--ssd-streaming-full-layers", str(HYBRID[profile])]
            else:
                # Upstream defaults to nine. Match the cap without injecting KN controls.
                env[engine.THREADS] = str(engine.PROFILE["workers"]["count"])
        else:
            flags = ["--metal", "-m", str(model), "--prefill-chunk", "128"]
        # Explicitly equal across both placement policies. Auto would change with streaming.
        env["DS4_QWEN4_MTP_PREFILL"] = "off"
        if profile in ("native", *NATIVE_STREAMED):
            env["DS4_KN_REQ_TELEMETRY"] = "1"
        flags += ["--ctx", "4096", *http.mtp.mtp_flags("server", on)]
    return [str(exe), *flags, "--host", "127.0.0.1", "--port", str(port)], env


def llama_counts(result, log):
    timing = result["timings"] or {}
    n = timing.get("draft_n")
    accepted = timing.get("draft_n_accepted")
    if n is None and accepted is None:
        matches = DRAFT_LOG.findall(ANSI.sub("", log))
        if not matches:
            return None
        if len(matches) != 1:
            raise RuntimeError("ambiguous llama draft statistics")
        accepted, n = map(int, matches[0])
    if type(n) is not int or type(accepted) is not int or not 0 <= accepted <= n:
        raise RuntimeError("invalid llama draft counts")
    return {"drafted": n, "accepted": accepted}


def measure(port, spec, check, log, name):
    offset = log.stat().st_size
    x = http.guarded_request(port, spec, check)
    profile, state = name.rsplit("_", 1)
    n = x["completion_tokens"]
    span = x["last_token_seconds"] - x["ttft_first_token_seconds"]
    row = dict(prompt=x["prompt_tokens"], cached=x["cached_tokens"], tokens=n,
               total_s=x["total_seconds"], ttft_s=x["ttft_visible_content_seconds"],
               client_tps=(n-1)/span if n > 1 and span > 0 else None,
               server_tps=(x["timings"] or {}).get("predicted_per_second"),
               hash=x["output_sha256"], finish=x["finish_reason"],
               complete=http.is_answer_complete(x, False),
               validation=http.validate_workload_answer(spec["name"], x["content"])["pass"])
    if not x["has_visible_content"]:
        raise RuntimeError("missing visible answer")
    if profile in ("native", "llama", *NATIVE_STREAMED):
        for i in range(31):
            with log.open("rb") as f:
                f.seek(offset)
                tail = f.read().decode(errors="replace")
            if profile == "llama":
                counts = llama_counts(x, tail)
                if counts is not None or state == "off" or n < 8:
                    break
            elif "kn-req-metrics " in tail and tail.endswith("\n"):
                break
            check()
            time.sleep(.1)
        if profile == "llama":
            row["llama_draft"] = counts
            cycles = (counts or {}).get("drafted", 0)
        else:
            if not x["response_id"]:
                raise RuntimeError("missing request id")
            metrics = http.extract_validated_req_metrics(
                tail, x["response_id"], require_telemetry=True,
                expected_completion_tokens=n, expected_reasoning_tokens=x["reasoning_tokens"])
            row["metrics"] = metrics
            cycles = metrics["mtp"]["verify_cycles"]
        if (state == "off" and cycles) or (state == "on" and n >= 8 and not cycles):
            raise RuntimeError(f"{name} MTP mismatch for {spec['name']}")
    return row, x["content"]


def check_server(name, raw):
    profile = name.rsplit("_", 1)[0]
    if profile == "llama":
        raw = ANSI.sub("", raw)
        m = re.search(r"offloaded (\d+)/(\d+) layers to GPU", raw)
        if not m or int(m[1]) < 1 or "metal" not in raw.lower() or "qwen4exp" not in raw.lower():
            raise RuntimeError("no confirmed Qwen4 Metal offload. Inspect server.log")
        if int(m[1]) != int(m[2]):
            raise RuntimeError(f"partial llama offload {m[1]}/{m[2]}. Inspect server.log")
        return {"gpu_layers": int(m[1]), "layers": int(m[2])}
    if "Metal device" not in raw:
        raise RuntimeError("missing Metal device evidence")
    plans = base.parse_cache_plans(raw)
    if profile in STREAMED:
        expected = engine.PROFILE["cache"]["effective_experts"]
        if not plans or any(p["cache_experts"] != expected for p in plans):
            raise RuntimeError(f"effective {profile} capacity mismatch, expected {expected} slots")
        direct = HYBRID_LINE.findall(raw)
        if profile in HYBRID:
            if len(direct) != 1 or int(direct[0][0]) != HYBRID[profile] or direct[0][3] != "additive":
                raise RuntimeError(f"{profile} direct layers not confirmed. Inspect server.log")
        elif direct:
            raise RuntimeError(f"unexpected direct layers in {profile}")
        return dict(plans[-1], expert_path="streaming",
                    direct_layers=int(direct[0][0]) if direct else 0,
                    direct_gib=float(direct[0][2]) if direct else 0.0,
                    direct_lock=direct[0][4] if direct else None,
                    requested_pread_threads=engine.PROFILE["workers"]["count"],
                    vision_encoder_logged="Qwen4 built-in vision encoder" in raw)
    if plans or "Qwen SSD:" in raw:
        raise RuntimeError("unexpected SSD streaming in resident arm")
    return {"expert_path": "resident"}


def audit(name, raw, results, warm):
    profile, state = name.rsplit("_", 1)
    if profile == "llama":
        if state == "off" and DRAFT_LOG.search(ANSI.sub("", raw)):
            raise RuntimeError("drafts logged on llama OFF")
        counts = [x["llama_draft"] for x in results.values() if x.get("llama_draft")]
        observed = sum(x["drafted"] for x in counts)
        evidence = dict(scope="measured_requests", drafted=observed,
                        accepted=sum(x["accepted"] for x in counts))
    elif profile in ("dwarfstar", "dwarfstar_static2"):
        parsed = http.mtp.parse_mtp_telemetry(raw)
        if parsed["malformed_lines"]:
            raise RuntimeError("invalid upstream MTP summary")
        observed = parsed["total_cycles"] or 0
        # Session totals include the warmup. Its tokens bound its verify cycles.
        if state == "on" and observed <= (warm or {}).get("tokens", 0):
            raise RuntimeError("insufficient DwarfStar verification beyond warmup")
        evidence = dict(scope="session_including_warmup", verify_cycles=observed,
                        first_accepted=parsed["total_accepted"])
    else:
        observed = sum(x["metrics"]["mtp"]["verify_cycles"] for x in results.values())
        evidence = dict(scope="measured_requests", verify_cycles=observed,
                        first_accepted=sum(x["metrics"]["mtp"]["first_accepted"] for x in results.values()))
        if profile in NATIVE_STREAMED:
            evidence["worker_audit"] = http.serve.worker_audit(raw)
            engine.audit_cache_policy(raw, "static")
    if (state == "on") != (observed > 0):
        raise RuntimeError(f"unverified MTP mode: {name}")
    return evidence


def run_arm(args, arm, report, identity, guard, initial, *, specs=None,
            direct_ids=None, supervised=False, drain_overlap=False):
    name = arm["name"]
    profile = name.rsplit("_", 1)[0]
    source = STREAMED.get(profile, profile)
    build = report["build"]
    exe = Path(build["paths"][source])
    if engine.digest(exe) != build["sha256"][source]:
        raise RuntimeError("binary changed: " + source)
    dest = args.out / f"{arm['round']:02d}-{arm.get('policy', name)}"
    dest.mkdir()
    log = dest / "server.log"
    engine.busy()
    http.port_free(args.port)
    reg.unchanged(args.model, identity)
    cmd, env = server_config(name, exe, args.model, args.port)
    if drain_overlap:
        if not supervised or name != "hybrid4_on" or direct_ids is not None:
            raise ValueError("drain experiment expects the Hybrid4 MTP control")
        env["DS4_KN_QWEN4_DRAIN_OVERLAP"] = "1"
    if direct_ids is not None:
        if HYBRID.get(profile) != len(direct_ids):
            raise ValueError("wrong number of selected layers")
        env["DS4_KN_QWEN4_DIRECT_IDS"] = ",".join(map(str, direct_ids))
    arm.update(command=cmd, env={k: v for k, v in env.items() if k.startswith("DS4_")},
               results={}, warmup=None, rss_peak_mib=None)
    save(args.out / "report.json", report)
    before = local.snapshot(base)
    samples = []
    proc = None

    def check():
        guard(initial, samples)
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited with {proc.returncode}. Inspect {log}")
        rss = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(proc.pid)],
                             capture_output=True, text=True, timeout=3).stdout.strip()
        if rss.isdigit():
            arm["rss_peak_mib"] = max(arm["rss_peak_mib"] or 0, round(int(rss)/1024, 2))
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 32768))
            tail = f.read().decode(errors="replace")
        if any(s in tail for s in http.FAILURES):
            raise RuntimeError(f"server fallback. Inspect {log}")

    try:
        guard(initial, samples)
        with log.open("w") as stream:
            start = time.monotonic()
            proc = subprocess.Popen(cmd, cwd=exe.parent if profile != "llama" else dest,
                                    env=env, stdout=stream, stderr=subprocess.STDOUT,
                                    start_new_session=not supervised)
            if getattr(args, "maximum", False):
                guard.begin(proc)
            while time.monotonic() - start < 300:
                check()
                try:
                    url = f"http://127.0.0.1:{args.port}/v1/models"
                    with http.serve.OPENER.open(url, timeout=1) as answer:
                        if http.MODEL in http.serve.model_ids(json.load(answer)):
                            break
                except OSError:
                    pass
                time.sleep(.3)
            else:
                raise RuntimeError("model readiness timeout")
            check()
            arm["startup_s"] = time.monotonic() - start
            arm["backend"] = check_server(name, log.read_text(errors="replace"))
            if supervised and profile in HYBRID:
                raw = log.read_text(errors="replace")
                ids = range(HYBRID[profile]) if direct_ids is None else direct_ids
                mask = sum(1 << i for i in ids)
                if re.findall(r"kn-direct-mask=([0-9a-f]{16})", raw) != [f"{mask:016x}"]:
                    raise RuntimeError("direct placement mismatch")
                arm["backend"].update(layer_ids=list(ids), direct_bytes=int(HYBRID_LINE.search(raw)[2]))
            if args.mode == "screen":
                warm = http.workload_spec("warm", [{"role": "user", "content": "Reply only OK."}],
                                          8, http.GREEDY)
                arm["warmup"], _ = measure(args.port, warm, check, log, name)
            for spec in (suite(args.mode) if specs is None else specs):
                reg.unchanged(args.model, identity)
                key = spec["name"]
                print(" ", key, flush=True)
                result, content = measure(args.port, spec, check, log, name)
                arm["results"][key] = result
                (dest / (key + ".txt")).write_text(content)
                save(args.out / "report.json", report)
                print("   %.2f s | %s tok/s | %s | cached=%d" % (
                    result["total_s"], fmt(result["client_tps"]), result["finish"], result["cached"]),
                    flush=True)
            check()
    finally:
        if proc is not None:
            if not supervised:
                base.stop(proc)
            elif proc.poll() is None:
                # The discovery supervisor owns the process group, including make.
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            arm["exit_code"] = proc.returncode
        arm["memory"] = reg.hash_memory_summary(samples, initial)
        arm["vm_delta"] = reg.vm_delta(before, local.snapshot(base))
    http.port_free(args.port)
    guard(initial)
    reg.unchanged(args.model, identity)
    raw = log.read_text(errors="replace")
    if proc.returncode not in (0, -signal.SIGTERM) or any(x in raw for x in http.FAILURES):
        raise RuntimeError(f"unclean server stop or fallback. Inspect {log}")
    arm["mtp"] = audit(name, raw, arm["results"], arm["warmup"])
    arm["status"] = "complete"


def fmt(value):
    return "n/a" if value is None else f"{value:.2f}"


def median(values):
    return statistics.median(values) if values and None not in values else None


def comparison(a, b):
    """Return all paired B/A observations. Matching text alone does not establish accuracy."""
    def ratios(key):
        return [y[key]/x[key] if x[key] and y[key] else None for x, y in zip(a, b)]
    pairs = list(zip(a, b))
    same_text = [x["hash"] == y["hash"] for x, y in pairs]
    same_input_counts = [(x["prompt"], x["cached"]) == (y["prompt"], y["cached"]) for x, y in pairs]
    matched = (all(same_text + same_input_counts)
               and all(x["tokens"] == y["tokens"] for x, y in pairs)
               and all(x["complete"] and x["validation"] is not False for x in a + b))
    return dict(same_text=same_text, same_input_counts=same_input_counts,
                client_tps_ratio=ratios("client_tps"), time_ratio=ratios("total_s"),
                decode_ms_saved_per_token=[
                    1000/x["client_tps"] - 1000/y["client_tps"]
                    if x["client_tps"] and y["client_tps"] else None for x, y in pairs],
                ttft_ratio=ratios("ttft_s"),
                matched_complete_time_ratio=median(ratios("total_s")) if matched else None)


def summarize(report):
    """Compact report for sharing. No prompts, paths, raw logs or generated text."""
    summary = {k: report[k] for k in ("mode", "schedule", "model_sha256", "runner_sha256", "status")}
    summary["build"] = {k: v for k, v in report["build"].items() if k not in ("paths", "llama_version")}
    summary["qualification"] = False
    summary["context"] = report["context"]
    summary["warnings"] = []
    summary["runs"] = []
    for arm in report["arms"]:
        entry = {k: arm.get(k) for k in ("name", "round", "status", "mtp", "backend",
                                         "startup_s", "rss_peak_mib", "memory", "vm_delta")}
        entry["results"] = {k: {field: value for field, value in x.items() if field != "metrics"}
                            for k, x in arm.get("results", {}).items()}
        for key, x in arm.get("results", {}).items():
            if "metrics" in x:
                # Only expose numeric counters. Upstream has no KN per-request telemetry.
                for section in ("mtp", "moe_decode"):
                    entry["results"][key][section] = {
                        k: v for k, v in x["metrics"][section].items() if type(v) in (int, float)}
        summary["runs"].append(entry)
    if report["mode"] != "screen" or report["status"] != "screen_complete_review_required":
        return summary
    rows = summary["workloads"] = {}
    for key in BUDGET:
        by_arm = {name: [a["results"][key] for a in report["arms"] if a["name"] == name]
                  for name in report["schedule"][0]}
        metrics, comparisons = {}, {}
        for name, values in by_arm.items():
            tps = [x["client_tps"] for x in values]
            metrics[name] = dict(client_tps=median(tps), ttft_s=median([x["ttft_s"] for x in values]),
                                 total_s=median([x["total_s"] for x in values]),
                                 finished=sum(x["complete"] for x in values),
                                 repeat_text=len({x["hash"] for x in values}) == 1,
                                 spread=http.evaluate_calibration_spread(tps))
            profile, state = name.rsplit("_", 1)
            if metrics[name]["spread"]["decision"] != "proceed":
                summary["warnings"].append(f"{key} / {name} has unstable or missing decode rates")
            if not metrics[name]["repeat_text"]:
                summary["warnings"].append(f"{key} / {name} changed text across rounds")
            controls = ["llama_off", "llama_" + state, profile + "_off"]
            if profile in ("native", "dwarfstar_static2", *NATIVE_STREAMED):
                controls.append("dwarfstar_" + state)
            if profile == "static2":
                controls.extend(["native_" + state, "dwarfstar_static2_" + state])
            if profile in HYBRID:
                controls.extend(["static2_" + state, "native_" + state])
            for control in dict.fromkeys(controls):
                if control in by_arm and control != name:
                    comparisons[f"{name}/{control}"] = comparison(by_arm[control], values)
        if any(not all(c["same_input_counts"]) for c in comparisons.values()):
            summary["warnings"].append(f"{key} prompt or cached counts differ. TTFT is confounded")
        rows[key] = {"medians": metrics, "paired": comparisons}
    return summary


def markdown(data):
    lines = ["# Qwen4 M6 · " + data["status"], "",
             "HTTP screening only. All finishes included. Check truncation, prefix counts and paired results in summary.json.", "",
             "| Round | Configuration | Startup s | Peak RSS MiB | Pressure | Peak swap change MiB |",
             "|---|---|---:|---:|---|---:|"]
    for row in data["runs"]:
        mem = row["memory"] or {}
        peak, start = mem.get("swap_peak_bytes"), mem.get("swap_start_bytes")
        delta = (peak-start)/2**20 if peak is not None and start is not None else None
        lines.append(f"| {row['round']} | {row['name']} | {fmt(row['startup_s'])} | "
                     f"{fmt(row['rss_peak_mib'])} | {mem.get('pressure_levels')} | {fmt(delta)} |")
    streamed = [r for r in data["runs"] if (r.get("backend") or {}).get("expert_path") == "streaming"]
    if streamed:
        lines += ["", "| Round | Configuration | Expert slots | Staging GiB | Cache GiB | Direct layers | Direct GiB | Requested pread threads | Vision logged |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---|"]
        for row in streamed:
            p = row["backend"]
            lines.append(f"| {row['round']} | {row['name']} | {p['cache_experts']} | "
                         f"{p['staging_gib']} | {p['cache_gib']} | {p.get('direct_layers', 0)} | "
                         f"{fmt(p.get('direct_gib', 0.0))} | {p['requested_pread_threads']} | "
                         f"{p['vision_encoder_logged']} |")
    for key, block in data.get("workloads", {}).items():
        lines.extend(["", "## " + key, "", "| Configuration | Client tok/s | Visible TTFT s | Total s | Complete |",
                      "|---|---:|---:|---:|---:|"])
        for name, m in block["medians"].items():
            lines.append(f"| {name} | {fmt(m['client_tps'])} | {fmt(m['ttft_s'])} | "
                         f"{fmt(m['total_s'])} | {m['finished']}/{len(data['schedule'])} |")
        lines.extend(["", "| Candidate / reference | Decode ratio | Decode ms saved/token | Time ratio | Matched complete time ratio |",
                      "|---|---:|---:|---:|---:|"])
        for pair, m in block["paired"].items():
            lines.append(f"| {pair} | {fmt(median(m['client_tps_ratio']))} | "
                         f"{fmt(median(m['decode_ms_saved_per_token']))} | "
                         f"{fmt(median(m['time_ratio']))} | {fmt(m['matched_complete_time_ratio'])} |")
    if data["warnings"]:
        lines += ["", "## Review", ""] + ["- " + w for w in data["warnings"]]
    return "\n".join(lines) + "\n"


def campaign(args):
    build = verify_build(args.build_dir)
    args.out.mkdir(parents=True, exist_ok=False)
    print("Results:", args.out, flush=True)
    maximum = getattr(args, "maximum", False)
    orders = schedule(args.profiles, 1 if args.mode == "probe" else args.rounds, maximum)
    report = dict(mode=args.mode, status="running", qualification=False, schedule=orders,
                  argv=sys.argv, runner_sha256=engine.digest(__file__), model_sha256=None,
                  context=4096, build=build, arms=[], memory_policy="strict",
                  payloads={s["name"]: http.payload(s) for s in suite(args.mode)})
    save(args.out / "report.json", report)
    try:
        initial = base.host()
        guard = local.observed_guard(base, maximum, args.out / "memory.jsonl")
        guard(initial)
        report["before"] = local.snapshot(base)
        print("Verifying shared GGUF SHA-256 with F_NOCACHE", flush=True)
        identity, info = reg.verify_model(args.model, guard, initial, nocache=True)
        report["model_sha256"] = info["sha256"]
        report["hash_check"] = info
        for ri, order in enumerate(orders, 1):
            for name in order:
                print(f"[{ri}/{len(orders)}] {name}", flush=True)
                arm = {"name": name, "round": ri, "status": "running"}
                report["arms"].append(arm)
                if maximum:
                    import qwen4_auto
                    report["memory_policy"] = "speed_transient_critical_10s"
                    speed = qwen4_auto.maximum_guard(base, arm.setdefault("critical_events", []),
                                                    args.out / "memory.jsonl")
                    try:
                        run_arm(args, arm, report, identity, speed, initial)
                    finally:
                        speed.finish()
                else:
                    run_arm(args, arm, report, identity, guard, initial)
                save(args.out / "report.json", report)
        report["status"] = args.mode + "_complete_review_required"
    except BaseException as exc:
        report.update(status="stopped", error=repr(exc))
        if report["arms"] and report["arms"][-1]["status"] == "running":
            report["arms"][-1]["status"] = "stopped"
        raise
    finally:
        save(args.out / "report.json", report)
        summary = summarize(report)
        save(args.out / "summary.json", summary)
        table = markdown(summary)
        (args.out / "summary.md").write_text(table)
        print(table, "Results:", args.out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "probe", "screen", "plan"))
    parser.add_argument("--build-dir", type=Path, default=RESULTS / "cross-runtime-build")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--llama-server")
    source.add_argument("--build-llama", action="store_true", help="compile pinned llama.cpp with CMake")
    parser.add_argument("--model", default=DEFAULT_MODEL, type=Path)
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=list(PROFILES[:3]))
    parser.add_argument("--maximum", action="store_true",
                        help="Resident llama.cpp and Korgis, MTP on, mirrored order")
    parser.add_argument("--rounds", default=2, type=int, choices=(2, 4, 6))
    parser.add_argument("--port", type=int, default=18195)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.maximum:
        args.profiles = ["llama", "native"]
    if not 1024 <= args.port <= 65535 or len(set(args.profiles)) != len(args.profiles):
        parser.error("use distinct profiles and an unprivileged port")
    if args.mode != "prepare" and (args.build_llama or args.llama_server):
        parser.error("choose the llama-server during prepare")
    args.llama_server = args.llama_server or os.getenv("LLAMA_SERVER_BIN") or "llama-server"
    if args.mode == "plan":
        print(json.dumps({"screen": schedule(args.profiles, args.rounds, args.maximum), "budget": BUDGET,
                          "dwarfstar": UPSTREAM, "gguf_sha256": MODEL_SHA}, indent=2))
        return
    if os.getenv("GITHUB_ACTIONS"):
        parser.error("local Mac terminal only")
    engine.host_check()
    if engine.PROFILE["model"]["sha256"] != MODEL_SHA:
        parser.error("reference GGUF changed")
    if engine.git("status", "--porcelain", "--untracked-files=no"):
        parser.error("use a clean checkout")
    engine.source_manifest(ROOT)
    os.umask(0o077)
    args.build_dir = args.build_dir.expanduser().resolve()
    def terminate(sig, frame):
        raise KeyboardInterrupt("SIGTERM")
    signal.signal(signal.SIGTERM, terminate)
    with engine.exclusive():
        if args.mode == "prepare":
            prepare(args)
        else:
            args.model = args.model.expanduser().resolve(strict=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            args.out = (args.out or RESULTS / f"cross-{args.mode}-{stamp}-{os.getpid()}").expanduser().resolve()
            campaign(args)


if __name__ == "__main__":
    main()
