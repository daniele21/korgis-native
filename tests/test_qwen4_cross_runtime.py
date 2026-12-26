"""Offline contract tests. No production server, model, network download or macOS required."""
import contextlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import qwen4_engine as engine

bench = engine.load_module("kn_cross", "scripts/run-qwen4-cross-runtime.py")

# Real process and HTTP boundary. Emit upstream totals only on graceful shutdown.
SERVER = r'''
from http.server import BaseHTTPRequestHandler, HTTPServer
import json, os, signal, sys

cycles = 0
native = os.getenv("DS4_KN_REQ_TELEMETRY")
on = "--mtp" in sys.argv
llama = "--spec-type" in sys.argv
if llama:
    print("qwen4exp Metal offloaded 42/42 layers to GPU")
else:
    print("ds4: Metal device Apple M6")
if "--ssd-streaming" in sys.argv:
    print("Qwen SSD: 5.41 GiB static weights, 0.40 GiB graph reserve, 0.84 GiB staging, 701 cached experts (1.16 GiB)")
if "--ssd-streaming-full-layers" in sys.argv:
    n = int(sys.argv[sys.argv.index("--ssd-streaming-full-layers")+1])
    print(f"kn-hybrid-direct layers={n} bytes={n*452984832} gib={n*0.422:.3f} policy=additive lock=pageable")
if "--ssd-streaming" in sys.argv and native:
    print("kn-pool threads=4")
    for i in range(4):
        print(f"kn-worker id={i} qos=17 relative=0")
sys.stdout.flush()

def stop(*unused):
    if on:
        print(f"ds4: Qwen4-35B-A3B mtp: {cycles} verify cycles, 0 first drafts accepted (0.0%)", flush=True)
    raise SystemExit(0)

signal.signal(signal.SIGTERM, stop)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data":[{"id":"qwen4-35b-a3b-chat"}]}')

    def do_POST(self):
        global cycles
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/v1/chat/completions" and body["temperature"] == 0
        assert body["stream_options"]["include_usage"] and not body["chat_template_kwargs"]["enable_thinking"]
        self.send_response(200)
        self.end_headers()
        n = min(body["max_tokens"], 14)
        cycles += n if on else 0
        def event(**row):
            self.wfile.write(("data: " + json.dumps(dict(id="r", **row)) + "\n\n").encode())
        for s in ("unit ", "test"):
            event(choices=[dict(delta={"content":s}, finish_reason="stop" if s == "test" else None)])
        if native:
            m = dict(req_id="r", completion_tokens=n, reasoning_tokens=0,
                     mtp=dict(verify_cycles=n if on else 0, plain_cycles=0, first_proposed=n if on else 0,
                              first_accepted=0, emitted_tokens=n),
                     moe_decode=dict(layer_visits=40, unique_experts=8, hits=0, extra_batch_hits=0,
                                     misses=8, pread_bytes=1000, pread_ms=1))
            print("1226 01:23:45 kn-req-metrics " + json.dumps(m), flush=True)
        timings = {"draft_n":n,"draft_n_accepted":0} if "draft-mtp" in sys.argv else {}
        event(usage=dict(prompt_tokens=20,completion_tokens=n,prompt_tokens_details=dict(cached_tokens=0)),
              timings=timings)
        self.wfile.write(b"data: [DONE]\n\n")

HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port")+1])), Handler).serve_forever()
'''


class CrossRuntime(unittest.TestCase):
    def test_build_identity(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dwarf, native = root / "dwarfstar", root / "native/source"
            for dest in (dwarf, native):
                dest.mkdir(parents=True)
                (dest / "ds4-server").write_text("binary")
            subprocess.run(["git", "init", "-q"], cwd=dwarf, check=True)
            subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                            "commit", "-q", "--allow-empty", "-m", "fixture"], cwd=dwarf, check=True)
            sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dwarf, text=True).strip()
            llama = root / "llama-server"
            llama.write_text("test")
            paths = dict(native=str(native/"ds4-server"), dwarfstar=str(dwarf/"ds4-server"),
                         llama=str(llama))
            bench.save(root/"servers.json", dict(paths=paths, upstream_revision=sha,
                       native_revision="local", sha256={k:engine.digest(p) for k,p in paths.items()}))
            with patch.object(bench, "UPSTREAM", sha), patch.object(bench, "ROOT", root), \
                 patch.object(bench, "revision", return_value="local"), \
                 patch.object(engine, "verify_build", return_value=(native, {"revision":"local"})):
                self.assertEqual(bench.verify_build(root)["paths"], paths)
                llama.write_text("changed")
                with self.assertRaisesRegex(RuntimeError, "binary drift"):
                    bench.verify_build(root)

    def test_schedule(self):
        a, b = bench.schedule(bench.PROFILES[:3], 2)
        self.assertEqual(a[::-1], b)
        self.assertEqual(len(set(a)), 6)
        self.assertEqual(len(bench.suite("screen")), 4)
        self.assertEqual(len(bench.suite("probe")), 1)

    @patch.dict(os.environ, {"DS4_QWEN4_MTP_DEPTH":"3", "LLAMA_ARG_SPEC_TYPE":"draft-simple"})
    def test_identity_and_modes(self):
        for name in bench.schedule(bench.PROFILES, 1)[0]:
            hybrid = name.rsplit("_", 1)[0] in bench.HYBRID
            cmd, env = bench.server_config(name, "bin", "same.gguf", 18195)
            self.assertEqual(cmd[cmd.index("-m")+1], "same.gguf")
            self.assertNotIn("DS4_QWEN4_MTP_DEPTH", env)
            self.assertNotIn("LLAMA_ARG_SPEC_TYPE", env)
            self.assertNotIn("--ngrams-in-ram", cmd)
            self.assertEqual("--ssd-streaming" in cmd, "static2" in name or hybrid)
            self.assertEqual("--ssd-streaming-full-layers" in cmd, hybrid)
            if hybrid:
                self.assertEqual(int(cmd[cmd.index("--ssd-streaming-full-layers")+1]),
                                 bench.HYBRID[name.rsplit("_", 1)[0]])
                _, ref = bench.server_config("static2_" + name.rsplit("_", 1)[1], "bin", "same.gguf", 18195)
                self.assertEqual(env, ref)
            if name.startswith("llama"):
                self.assertIn("--no-cache-prompt", cmd)
                self.assertEqual("draft-mtp" in cmd, name.endswith("_on"))
            else:
                self.assertEqual(env["DS4_QWEN4_MTP_PREFILL"], "off")
                self.assertEqual("--mtp" in cmd, name.endswith("_on"))

    def test_upstream_streaming(self):
        self.assertEqual(bench.STREAMED["dwarfstar_static2"], "dwarfstar")
        for state in ("off", "on"):
            name = "dwarfstar_static2_" + state
            cmd, env = bench.server_config(name, "bin", "same.gguf", 18195)
            alt, kn = bench.server_config("static2_" + state, "bin", "same.gguf", 18195)
            self.assertEqual(cmd, alt)
            self.assertEqual(cmd[cmd.index("--ssd-streaming-cache-experts")+1], "2GB")
            self.assertEqual(cmd[cmd.index("--prefill-chunk")+1], "128")
            self.assertEqual(env[engine.THREADS], "4")
            self.assertEqual(kn[engine.THREADS], env[engine.THREADS])
            self.assertFalse(any(k.startswith("DS4_KN_") for k in env))
            for raw in ("", "Qwen SSD: 5.41 GiB static weights, 0.40 GiB graph reserve, "
                            "0.84 GiB staging, 700 cached experts (1.15 GiB)"):
                with self.assertRaisesRegex(RuntimeError, "capacity mismatch"):
                    bench.check_server(name, "Metal device Apple M6 " + raw)

    def test_mtp_proof(self):
        for name in ("llama_on", "dwarfstar_on", "dwarfstar_static2_on"):
            with self.assertRaises(RuntimeError):
                bench.audit(name, "requested mtp", {}, None)
        raw = "ds4: Qwen4-35B-A3B mtp: 3 verify cycles, 1 first drafts accepted (33.3%)"
        with self.assertRaises(RuntimeError):
            bench.audit("dwarfstar_on", raw, {}, {"tokens": 4})
        with self.assertRaises(RuntimeError):
            bench.audit("dwarfstar_off", raw, {}, None)
        self.assertEqual(bench.llama_counts({"timings":{}},
            "draft acceptance = 0.5000 (  2 accepted /  4 generated)")["accepted"], 2)
        with self.assertRaises(RuntimeError):
            bench.llama_counts({"timings":{"draft_n":1, "draft_n_accepted":2}}, "")
        with self.assertRaises(RuntimeError):
            bench.check_server("llama_on", "qwen4exp Metal offloaded 0/42 layers to GPU")
        with self.assertRaisesRegex(RuntimeError, "partial llama"):
            bench.check_server("llama_on", "qwen4exp Metal offloaded 35/42 layers to GPU")
        with self.assertRaises(RuntimeError):
            bench.check_server("native_off", "Metal device Apple M6 Qwen SSD: unexpected")

    def test_partial_or_mismatched_results(self):
        x = dict(hash="h", tokens=3, complete=True, validation=None, total_s=3.,
                 client_tps=5., ttft_s=.2, prompt=8, cached=0)
        self.assertEqual(bench.comparison([x], [x])["matched_complete_time_ratio"], 1.)
        self.assertEqual(bench.comparison([x], [dict(x, client_tps=10.)])["decode_ms_saved_per_token"], [100.])
        for k, v in (("hash","z"), ("complete",False), ("validation",False),
                     ("prompt",9), ("cached",2), ("tokens",5)):
            entry = bench.comparison([x], [dict(x, **{k:v})])
            self.assertIsNone(entry["matched_complete_time_ratio"])
            self.assertEqual(entry["time_ratio"], [1.])

    def campaign(self, mode, pressure=False, profiles=bench.BASE_PROFILES):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        exe = root / "fake"
        exe.write_text("#!" + sys.executable + "\n" + SERVER)
        exe.chmod(0o700)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        args = SimpleNamespace(model=exe, build_dir=root, out=root/"out", port=port,
                               mode=mode, profiles=profiles, rounds=2)
        names = bench.PROFILES[:3]
        build = {"paths":dict.fromkeys(names,str(exe)), "sha256":dict.fromkeys(names,engine.digest(exe))}
        def host():
            warning = pressure and any(args.out.glob("*/server.log"))
            return dict(pressure_level=2 if warning else 1, swap_used_bytes=0)
        with patch.object(bench, "verify_build", return_value=build), \
             patch.object(engine, "busy"), patch.object(bench.base, "host", side_effect=host), \
             patch.object(bench.reg, "verify_model",
                          return_value=(bench.reg.signature(exe.stat()), {"sha256":"mock"})), \
             contextlib.redirect_stdout(io.StringIO()):
            if pressure:
                with self.assertRaisesRegex(RuntimeError, "memory pressure"):
                    bench.campaign(args)
            else:
                bench.campaign(args)
        bench.http.port_free(port)
        data = (args.out/"summary.json").read_text()
        self.assertNotIn(str(root), data)
        return json.loads(data)

    def test_http(self):
        data = self.campaign("screen")
        self.assertEqual(len(data["runs"]),20)
        self.assertEqual(sum(len(x["results"]) for x in data["runs"]),80)
        self.assertTrue(all(x["status"] == "complete" for x in data["runs"]))
        block = data["workloads"]["json-structured"]["paired"]
        self.assertIsNone(block["native_on/llama_on"]["matched_complete_time_ratio"])
        self.assertIn("native_on/native_off", block)
        self.assertIn("native_on/dwarfstar_on", block)

    def test_streaming_pair(self):
        data = self.campaign("screen", profiles=("dwarfstar_static2","static2"))
        self.assertEqual(sum(len(x["results"]) for x in data["runs"]),32)
        self.assertEqual(data["schedule"][0], data["schedule"][1][::-1])
        for row in data["runs"]:
            self.assertEqual(row["backend"]["cache_experts"], 701)
            upstream = row["name"].startswith("dwarfstar_")
            self.assertEqual(row["mtp"]["scope"] == "session_including_warmup", upstream)
            self.assertEqual("worker_audit" in row["mtp"], not upstream)
            for result in row["results"].values():
                self.assertEqual("moe_decode" in result, not upstream)
                self.assertEqual("mtp" in result, not upstream)
                if not upstream:
                    self.assertEqual(result["moe_decode"]["pread_bytes"], 1000)
                    self.assertNotIn("req_id", result)
        self.assertIn("Expert slots", bench.markdown(data))
        for block in data["workloads"].values():
            self.assertEqual(set(block["paired"]), {
                "static2_on/static2_off", "dwarfstar_static2_on/dwarfstar_static2_off",
                "static2_on/dwarfstar_static2_on", "static2_off/dwarfstar_static2_off"})

    def test_hybrid_pair(self):
        data = self.campaign("screen", profiles=("static2", "hybrid4", "hybrid8"))
        self.assertEqual(sum(len(x["results"]) for x in data["runs"]), 48)
        for row in data["runs"]:
            profile = row["name"].rsplit("_", 1)[0]
            self.assertEqual(row["backend"]["cache_experts"], 701)
            self.assertEqual(row["backend"]["direct_layers"], bench.HYBRID.get(profile, 0))
            self.assertIn("worker_audit", row["mtp"])
        self.assertIn("Direct layers", bench.markdown(data))
        for block in data["workloads"].values():
            self.assertIn("hybrid8_on/static2_on", block["paired"])
            self.assertIn("hybrid4_off/static2_off", block["paired"])
        with self.assertRaisesRegex(RuntimeError, "direct layers not confirmed"):
            bench.check_server("hybrid4_on", "Metal device Apple M6 Qwen SSD: 5.41 GiB static weights, "
                               "0.40 GiB graph reserve, 0.84 GiB staging, 701 cached experts (1.16 GiB)")
        with self.assertRaisesRegex(RuntimeError, "unexpected direct layers"):
            bench.check_server("static2_on", "Metal device Apple M6 Qwen SSD: 5.41 GiB static weights, "
                               "0.40 GiB graph reserve, 0.84 GiB staging, 701 cached experts (1.16 GiB)\n"
                               "kn-hybrid-direct layers=4 bytes=1 gib=1.688 policy=additive lock=pageable")

    def test_probe(self):
        data = self.campaign("probe")
        self.assertEqual(len(data["runs"]),10)
        self.assertNotIn("workloads", data)

    def test_pressure_stop(self):
        data = self.campaign("probe", pressure=True, profiles=("dwarfstar_static2","static2"))
        self.assertEqual(data["status"], "stopped")
        self.assertEqual(len(data["runs"]), 1)
        self.assertIn(2, data["runs"][0]["memory"]["pressure_levels"])


if __name__ == "__main__":
    unittest.main()
