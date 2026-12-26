#!/usr/bin/env python3
"""KN-28: quick, local-only Qwen3.8 screen. No imports from inference SDKs."""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import queue
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_engine as engine

base = engine.load_module("dense_host", "scripts/run-local-baseline.py")
HOME = Path.home()
RESULTS = HOME / "Personal/korgis-native-results"
ASSETS = HOME / "Personal/korgis-dense"
FAMILY = "qwen3.8-27b"
NAMES = dict(q4="Qwen3.8-27B-UD-Q4_K_M.gguf", q3="Qwen3.8-27B-UD-Q3_K_XL.gguf",
             mtp="mtp-Qwen3.8-27B-Q4_0.gguf", dflash="Qwen3.8-27B-DFlash2-Q4_K_M.gguf",
             splash_draft="Qwen3.8-27B-DFlash2")
ARMS = ("baseline", "ngram", "mtp", "dflash", "splash", "q3", "kv8", "prefix")
SPEC = dict(ngram="ngram-simple", mtp="draft-mtp", dflash="draft-dflash2")
HOST = "127.0.0.1"
CONTEXT = 10240
BUDGET = 128
# Long context is shared byte-for-byte between F16, Q8 and the replay.
TASKS = {
    "code": ("Refactor these Python functions. Preserve every function name and signature. "
             "Return only Python code in original order. Add a docstring and type hints to each.\n",
             "def transform_{i}(value):\n    return max(0, value * 2 + {i})\n"),
    "italian": ("Analizza i dati seguenti in italiano. Calcola i totali e confronta le regioni. "
                "Spiega in almeno 250 parole quali controlli faresti prima di decidere gli investimenti.\n",
                "Settimana {i}: Nord 112 ordini, Centro 98, Sud 105, resi totali 12.\n"),
    "long": ("Leggi il registro. Riassumi le ultime cinque voci in italiano con tutti i dettagli.\n",
             "Riga {i}: reparto vendite, area ovest, 42 richieste ricevute, 39 evase.\n"),
}


class Halt(Exception):
    """Stop the entire campaign, including during load and blocked HTTP calls."""


def clean_env():
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LLAMA_", "GGML_", "DS4_", "SPLASH_", "KN_"))}
    return dict(env, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", LC_ALL="C")


def locate(name, explicit):
    if explicit:
        return Path(explicit).expanduser().absolute()
    if name in NAMES:
        rel = NAMES[name]
        lm = HOME / ".lmstudio/models"
        candidates = [ASSETS / rel, ASSETS / "MTP" / rel, lm / "unsloth/Qwen3.8-27B-GGUF" / rel,
                      lm / "unsloth/Qwen3.8-27B-GGUF/MTP" / rel,
                      lm / "incoai/Qwen3.8-27B-DFlash2-GGUF" / rel]
        for path in candidates:
            if path.exists():
                return path
        matches = sorted(lm.glob("*/*/" + rel))
        return matches[0] if len(matches) == 1 else candidates[0]
    binary = "llama-server" if name == "llama" else "splash"
    pinned = RESULTS / "cross-runtime-build/llama.cpp/build/bin/llama-server"
    if name == "llama" and pinned.is_file():
        return pinned
    found = shutil.which(binary)
    if found:
        return Path(found)
    if name == "llama":
        lm = HOME / ".lmstudio/extensions/backends"
        builds = sorted(lm.glob("llama.cpp-*/llama-server"), reverse=True)
        if builds:
            return builds[0]
    return Path("/opt/homebrew/bin") / binary


def identity(path, binary=False):
    st = path.stat()
    info = dict(path=str(path), size=st.st_size, mtime_ns=st.st_mtime_ns, inode=st.st_ino)
    if binary:
        info["sha256"] = engine.digest(path)
    elif path.suffix == ".gguf":
        # A quick drift check without warming every page of a 16 GB model.
        with path.open("rb") as f:
            info["header_sha256"] = hashlib.sha256(f.read(65536)).hexdigest()
    return info


def command(arm, paths, port):
    model = paths["q3" if arm == "q3" else "q4"]
    bind = ["--host", HOST, "--port", str(port)]
    if arm == "splash":
        return [str(paths["splash"]), "serve", "--model", "local/" + FAMILY,
                "--model-dir", str(model), "--draft-model", str(paths["splash_draft"]),
                "--language-only", "--max-context", str(CONTEXT),
                "--max-concurrent-requests", "1", "--max-cache-disk", "0", *bind]
    cache = "q8_0" if arm == "kv8" else "f16"
    cmd = [str(paths["llama"]), "-m", str(model), "--alias", FAMILY,
           "-c", str(CONTEXT), "-np", "1", "-ngl", "999", "-fa", "on",
           "--jinja", "--reasoning", "off", "--cache-type-k", cache,
           "--cache-type-v", cache, "--spec-type", SPEC.get(arm, "none"),
           "--cache-prompt" if arm == "prefix" else "--no-cache-prompt", *bind]
    if arm in ("mtp", "dflash"):
        cmd += ["--model-draft", str(paths[arm]), "--spec-draft-n-max",
                "2" if arm == "mtp" else "7"]
    return cmd


def plan(args):
    paths = {k: locate(k, getattr(args, k)) for k in (*NAMES, "llama", "splash")}
    selected = args.only.split(",")
    if set(selected) - set(ARMS):
        raise ValueError("unknown arm, choose from " + ",".join(ARMS))
    plans, builds = {}, {}
    for arm in ARMS:
        if arm != "baseline" and arm not in selected:
            continue
        binary = "splash" if arm == "splash" else "llama"
        exe = paths[binary]
        cfg = plans[arm] = {"cmd": command(arm, paths, 0), "files": {}}
        needs = ["q3" if arm == "q3" else "q4"]
        if arm in ("mtp", "dflash"):
            needs.append(arm)
        try:
            for name in needs:
                p = paths[name]
                with p.open("rb") as f:
                    if f.read(4) != b"GGUF":
                        raise ValueError("not a GGUF: " + str(p))
                cfg["files"][name] = identity(p)
            if arm == "splash":
                d = paths["splash_draft"]
                if not (d / "config.json").is_file() or not list(d.glob("*.safetensors")):
                    raise ValueError("need local BF16 draft directory " + str(d))
                cfg["files"]["draft"] = [identity(p) for p in sorted(d.iterdir()) if p.is_file()]
            if binary not in builds:
                prefix = [str(exe)] + (["serve"] if binary == "splash" else [])
                probe = subprocess.run(prefix + ["--help"], stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, timeout=30,
                                       check=True, env=clean_env())
                builds[binary] = (identity(exe, True), probe.stdout)
            cfg["build"], help_text = builds[binary]
            required = [x for x in cfg["cmd"] if x.startswith("--")]
            if arm in SPEC:
                required.append(SPEC[arm])
            missing = [k for k in required if k not in help_text]
            if missing:
                raise ValueError("unsupported by " + str(exe) + ": " + ", ".join(missing))
        except (ValueError, OSError, subprocess.SubprocessError) as e:
            cfg["skip"] = str(e)
        print(f"{arm:10} {cfg.get('skip', 'ready')}", flush=True)
    print("Q4:", paths["q4"], "\nllama-server:", paths["llama"], flush=True)
    return plans


def api(port, route, body=None, stream=False):
    conn = http.client.HTTPConnection(HOST, port, timeout=180 if body else 1)
    start = time.monotonic()
    try:
        conn.request("POST" if body else "GET", route, json.dumps(body) if body else None,
                     {"Content-Type": "application/json", "Connection": "close"})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(f"{route} HTTP {res.status}: " + res.read(512).decode(errors="replace"))
        if stream:
            return parse_stream(iter(res.readline, b""), start, body["max_tokens"])
        return json.load(res)
    finally:
        conn.close()


def parse_stream(lines, start, budget):
    first = last = usage = finish = None
    content, timing = [], {}
    for raw in lines:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        row = json.loads(data)
        if row.get("error"):
            raise RuntimeError("error in completion stream")
        usage = row.get("usage") or usage
        timing = row.get("timings") or timing
        for choice in row.get("choices", []):
            delta = choice.get("delta") or {}
            if delta.get("reasoning_content") or delta.get("reasoning"):
                raise RuntimeError("thinking unexpectedly active")
            if delta.get("content"):
                last = time.monotonic() - start
                first = last if first is None else first
                content.append(delta["content"])
            finish = choice.get("finish_reason") or finish
    else:
        raise RuntimeError("truncated stream")
    total = time.monotonic() - start
    answer = "".join(content)
    if not usage or finish not in ("stop", "length") or not answer.strip() or "\ufffd" in answer:
        raise RuntimeError("missing usage, invalid finish or empty/damaged output")
    n, p = usage["completion_tokens"], usage["prompt_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", timing.get("cache_n"))
    if (type(n) is not int or type(p) is not int or not 0 < n <= budget or p <= 0
            or (cached is not None and (type(cached) is not int or not 0 <= cached <= p))
            or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            or "<think>" in answer):
        raise RuntimeError("invalid counters or unexpected reasoning")
    # Use one estimator across backends. A single buffered chunk has no measurable span.
    rate = (n - 1) / (last - first) if n > 1 and last > first else None
    return dict(prompt=p, cached=cached, tokens=n, finish=finish, ttft_s=first, total_s=total,
                tps=rate, server_tps=timing.get("predicted_per_second"),
                prefill_tps=timing.get("prompt_per_second"), timings=timing, usage=usage,
                output_sha256=hashlib.sha256(answer.encode()).hexdigest(), preview=answer[:140])


def complete(port, arm, prompt, limit):
    body = dict(model=("local/" if arm == "splash" else "") + FAMILY,
                messages=[dict(role="user", content=prompt)], temperature=0, max_tokens=limit,
                stream=True, stream_options={"include_usage": True},
                chat_template_kwargs={"enable_thinking": False})
    if arm != "splash":
        body.update(seed=42, cache_prompt=arm == "prefix")
    return api(port, "/v1/chat/completions", body, stream=True)


def prompt_for(key, count):
    instruction, template = TASKS[key]
    return instruction + "".join(template.format(i=i) for i in range(count))


def calibrate(port, key):
    # Leave space for the chat template. Actual counts come from the server.
    target = 8160 if key == "long" else 480
    def tokens(n):
        return len(api(port, "/tokenize", {"content": prompt_for(key, n)})["tokens"])
    a, b = tokens(0), tokens(20)
    n = max(1, round(20 * (target - a) / max(1, b - a)))
    return max(1, round(n * target / max(1, tokens(n))))


def speculation(row, log):
    timing = row["timings"]
    n, accepted = timing.get("draft_n"), timing.get("draft_n_accepted")
    log = re.sub(r"\x1b\[[0-9;]*m", "", log)
    means = re.findall(r"draft acceptance.*?mean len\s*=\s*([0-9.]+)", log)
    if len(means) == 1 and float(means[0]) >= 1:
        row["accepted_per_cycle"] = round(float(means[0]) - 1, 3)
    if n is None:
        matches = re.findall(r"draft acceptance\s*=.*?\(\s*(\d+) accepted\s*/\s*(\d+) generated", log)
        if len(matches) == 1:
            accepted, n = map(int, matches[0])
    if type(n) is int and type(accepted) is int and 0 <= accepted <= n:
        row.update(drafted=n, accepted=accepted, acceptance=accepted / n if n else None)
        cycles = timing.get("draft_cycles")
        if type(cycles) is int and cycles > 0:
            row["accepted_per_cycle"] = accepted / cycles


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def fmt(x):
    return "-" if x is None else f"{x:.2f}"


def comparison(arm, trial, baseline):
    rows = trial["rows"]
    if arm == "prefix":
        first, replay = rows["long"], rows["replay"]
        if not replay["cached"] or first["prompt"] != replay["prompt"] or first["cached"]:
            return "reuse unconfirmed"
        return f"TTFT {first['ttft_s']/replay['ttft_s']:.2f}x, reused {replay['cached']}"
    if arm == "baseline":
        return "reference"
    ratios = []
    for case in ("code", "italian"):
        r, b = rows[case], baseline["rows"][case]
        if (not r["tps"] or not b["tps"] or r["tokens"] != b["tokens"] or r["tokens"] < 64
                or r["prompt"] != b["prompt"]):
            return "unmatched counts"
        ratios.append(r["tps"] / b["tps"])
    speed = statistics.median(ratios)
    tag = "confirm" if min(ratios) >= 1.25 else "mixed" if max(ratios) >= 1.25 else "low"
    if arm in (*SPEC, "splash") and not all(r.get("drafted") for r in rows.values()):
        tag = "draft unverified"
    return f"{speed:.2f}x {tag}"


def summary(report):
    lines = [report["state"] + " | " + report["phase"] + " | " + report["updated"],
             "arm        case       prompt cached   out    tok/s   TTFT_s   wall_s   PP_t/s    result"]
    for arm, t in report["arms"].items():
        result = t.get("result") or t["state"]
        if not t["rows"]:
            lines.append(f"{arm:10} {result} {t.get('error', '')}")
        for key, r in t["rows"].items():
            cached = "-" if r["cached"] is None else str(r["cached"])
            draft = f" | accepted {r['accepted']}/{r['drafted']}" if "drafted" in r else ""
            if "accepted_per_cycle" in r:
                draft += f" ({r['accepted_per_cycle']:.2f}/cycle)"
            parity = " | output differs" if r.get("same_output") is False else ""
            lines.append(f"{arm:10} {key:9} {r['prompt']:7} {cached:>6} {r['tokens']:5} "
                         f"{fmt(r['tps']):>8} {fmt(r['ttft_s']):>8} {fmt(r['total_s']):>8} "
                         f"{fmt(r['prefill_tps']):>8}    {result}{draft}{parity}")
        if t["rows"] and t.get("error"):
            lines.append("  " + t["error"])
        if t.get("peak_rss_kib"):
            lines.append(f"  peak RSS {t['peak_rss_kib']/2**20:.2f} GiB | "
                         f"pressure {t['max_pressure']} | peak swap growth {t['swap_growth']/2**20:.1f} MiB")
    return "\n".join(lines) + "\n"


def atomic(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content)
    tmp.replace(path)


def save(out, report, phase=None):
    if phase is not None:
        report["phase"] = phase
        print(stamp(), phase, flush=True)
    report["updated"] = stamp()
    atomic(out / "report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    atomic(out / "summary.txt", summary(report))


def guarded(fn, check, timeout=240):
    # Keep pressure checks and cancellation live while waiting for the server.
    replies = queue.Queue()
    def worker():
        try:
            replies.put((True, fn()))
        except Exception as e:
            replies.put((False, e))
    end = time.monotonic() + timeout
    threading.Thread(target=worker, daemon=True).start()
    while time.monotonic() < end:
        check()
        try:
            ok, value = replies.get(timeout=0.5)
        except queue.Empty:
            continue
        if not ok:
            raise value
        return value
    raise RuntimeError("request deadline exceeded")


def monitor(initial, trial, out, proc=None):
    if (out / "STOP").exists():
        raise Halt("STOP requested")
    samples = []
    try:
        base.guard(initial, samples)
    except Exception as e:
        raise Halt(str(e)) from e
    finally:
        if samples:
            h = samples[-1]
            trial["max_pressure"] = max(trial.get("max_pressure", 0), h["pressure_level"])
            trial["swap_growth"] = max(trial.get("swap_growth", 0),
                                       h["swap_used_bytes"] - initial["swap_used_bytes"])
    if proc:
        if proc.poll() is not None:
            raise RuntimeError("server exited " + str(proc.returncode))
        # Splash may run its engine in a child. Do not sum shared mappings.
        ps = subprocess.check_output(["ps", "-axo", "pgid=,rss="], timeout=5, text=True)
        sizes = [int(p[1]) for line in ps.splitlines()
                 if len(p := line.split()) == 2 and p[0] == str(proc.pid) and p[1].isdigit()]
        if sizes:
            trial["peak_rss_kib"] = max(trial.get("peak_rss_kib", 0), *sizes)


@contextmanager
def serve(cfg, log, trial, check):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    cmd = list(cfg["cmd"])
    cmd[cmd.index("--port") + 1] = str(port)
    trial["argv"] = cmd
    start = time.monotonic()
    with log.open("x") as f:
        proc = subprocess.Popen(cmd, start_new_session=True, env=clean_env(),
                                stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
        try:
            while time.monotonic() - start < 300:
                check(proc)
                try:
                    models = api(port, "/v1/models")
                except (OSError, RuntimeError, http.client.HTTPException):
                    time.sleep(.5)
                    continue
                model_id = "local/" + FAMILY if "serve" in cmd else FAMILY
                if model_id not in [m.get("id") for m in models["data"]]:
                    raise RuntimeError("unexpected /v1/models identity")
                trial["startup_s"] = time.monotonic() - start
                yield port, lambda: check(proc)
                return
            raise RuntimeError("server readiness timeout")
        finally:
            base.stop(proc)
            # A launcher can exit before its inference worker. Never advance
            # to the next arm with an orphaned worker in our process group.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                for _ in range(20):
                    time.sleep(.1)
                    os.killpg(proc.pid, 0)
                raise Halt("server group did not exit, inspect " + log.name)
            except ProcessLookupError:
                pass


def run_arm(out, report, arm, cfg, initial):
    previous = report["arms"].get(arm)
    trial = dict(state="running", config=cfg, rows={}, start=stamp())
    if previous:
        report["history"].append(dict(arm=arm, trial=previous))
    report["arms"][arm] = trial
    log = out / f"{arm}-{time.time_ns()}.log"
    trial["log"] = log.name
    def check(proc=None):
        monitor(initial, trial, out, proc)
    try:
        engine.busy()
    except RuntimeError as e:
        raise Halt(str(e)) from e
    check()
    save(out, report, arm + " loading | " + log.name)
    with serve(cfg, log, trial, check) as (port, poll):
        save(out, report, arm + " warmup")
        trial["warmup"] = guarded(lambda: complete(port, arm, "Write the numbers from one to ten.", 8), poll)
        if arm == "baseline":
            report["counts"] = {key: guarded(lambda: calibrate(port, key), poll) for key in TASKS}
        cases = ["long", "replay"] if arm == "prefix" else ["code", "italian"]
        if arm in ("baseline", "kv8"):
            cases.append("long")
        for key in cases:
            task = "long" if key == "replay" else key
            prompt = prompt_for(task, report["counts"][task])
            limit = 32 if arm == "prefix" else BUDGET
            save(out, report, f"{arm} / {key} | max {limit}")
            offset = log.stat().st_size
            row = guarded(lambda: complete(port, arm, prompt, limit), poll)
            poll()
            with log.open("rb") as f:
                f.seek(offset)
                speculation(row, f.read().decode(errors="replace"))
            trial["rows"][key] = row
            if arm not in ("prefix", "splash") and row["cached"]:
                raise RuntimeError("unexpected prefix reuse")
            if arm != "baseline" and not (arm == "prefix" and key == "long"):
                ref = trial["rows"]["long"] if key == "replay" else report["arms"]["baseline"]["rows"][task]
                row["same_output"] = row["output_sha256"] == ref["output_sha256"] if ref["tokens"] == row["tokens"] else None
            save(out, report, f"{arm} / {key} | {fmt(row['tps'])} tok/s | TTFT {fmt(row['ttft_s'])} s")
    check()
    trial["result"] = comparison(arm, trial, report["arms"]["baseline"])
    trial.update(state="done", end=stamp())
    save(out, report, arm + " | " + trial["result"])


def campaign(args, plans):
    out = args.out
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    report = dict(state="running", arms={}, counts={}, history=[], started=stamp(),
                  runner=engine.digest(__file__), revision=engine.git("rev-parse", "HEAD").decode().strip(),
                  host=platform.platform(), model=args.model, profile=args.profile, context=CONTEXT)
    if args.resume:
        old = json.loads((out / "report.json").read_text())
        for field in ("runner", "revision", "host", "model", "profile", "context"):
            if report[field] != old[field]:
                raise ValueError(f"{field} changed, start a new --out")
        for arm, cfg in plans.items():
            prior = old["arms"].get(arm)
            if prior and prior["state"] == "done" and prior["config"] != cfg:
                raise ValueError(arm + " inputs changed, start a new --out")
        report = old
        report["state"] = "running"
        (out / "STOP").unlink(missing_ok=True)
    save(out, report, "host check")
    try:
        initial = base.host()
        report.setdefault("sessions", []).append(dict(initial=initial, start=stamp(), arms=list(plans)))
        for arm, cfg in plans.items():
            prior = report["arms"].get(arm)
            if prior and prior["state"] == "done":
                continue
            if "skip" in cfg:
                report["arms"][arm] = dict(state="skipped", error=cfg["skip"], rows={})
                save(out, report, arm + " skipped: " + cfg["skip"])
                if arm == "baseline":
                    raise Halt("baseline unavailable")
                continue
            try:
                run_arm(out, report, arm, cfg, initial)
            except (Halt, KeyboardInterrupt):
                report["arms"][arm]["state"] = "stopped"
                raise
            except Exception as e:
                report["arms"][arm].update(state="failed", error=str(e))
                save(out, report, arm + " failed: " + str(e))
                if arm == "baseline":
                    raise Halt("baseline failed, inspect " + report["arms"][arm]["log"]) from e
        failed = any(t["state"] != "done" for t in report["arms"].values())
        report["state"] = "partial" if failed else "complete"
        save(out, report, "finished")
        print(summary(report))
        return 2 if any(t["state"] == "failed" for t in report["arms"].values()) else 0
    except (Exception, KeyboardInterrupt) as e:
        report["state"] = "stopped"
        save(out, report, str(e) or "interrupted")
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=FAMILY, choices=[FAMILY])
    parser.add_argument("--profile", default="quick", choices=["quick"])
    parser.add_argument("--only", default=",".join(ARMS), help="comma-separated arms, baseline always included")
    parser.add_argument("--out", type=Path)
    modes = parser.add_mutually_exclusive_group()
    for flag in ("plan", "watch", "status", "stop", "resume"):
        modes.add_argument("--" + flag, action="store_true")
    for key in (*NAMES, "llama", "splash"):
        parser.add_argument("--" + ("llama-server" if key == "llama" else key.replace("_", "-")),
                            dest=key, default=os.getenv("LLAMA_SERVER_BIN") if key == "llama" else None)
    a = parser.parse_args()
    if not a.out and (a.resume or a.status or a.watch or a.stop):
        parser.error("--out required")
    a.out = (a.out or RESULTS / time.strftime("dense-%Y%m%d-%H%M%S")).expanduser().resolve()
    if a.stop:
        (a.out / "STOP").touch()
        return 0
    if a.status or a.watch:
        last = None
        while True:
            r = json.loads((a.out / "report.json").read_text())
            view = summary(r)
            if view != last:
                print(("\033[2J\033[H" if sys.stdout.isatty() and a.watch else "") + view, flush=True)
                last = view
            if not a.watch or r["state"] != "running":
                return 0
            time.sleep(1)
    if a.plan:
        return int("skip" in plan(a)["baseline"])
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("physical screen requires Apple Silicon and native arm64 Python")
    print("Results:", a.out, flush=True)
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    with engine.exclusive():
        if subprocess.run(["pgrep", "-x", "splash"], stdout=subprocess.DEVNULL).returncode != 1:
            raise Halt("busy host: splash")
        return campaign(a, plan(a))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Exception, KeyboardInterrupt) as exc:
        sys.exit(str(exc) or "interrupted")
