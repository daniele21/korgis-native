"""Model-free KN-28 tests, including a real subprocess and loopback SSE."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qwen4_engine as engine

d = engine.load_module("dense", "scripts/run-dense-discovery.py")

SERVER = r'''#!/usr/bin/env python3
from http.server import BaseHTTPRequestHandler, HTTPServer
import json, sys

args = sys.argv[1:]
if "--help" in args:
    print("--alias --jinja --reasoning --cache-type-k --cache-type-v --spec-type "
          "--cache-prompt --no-cache-prompt --port --host --model --model-dir "
          "--language-only --max-cache-disk --max-context --max-concurrent-requests "
          "--draft-model --model-draft --spec-draft-n-max ngram-simple draft-mtp draft-dflash2")
    sys.exit()

def arg(key):
    return args[args.index(key)+1]

model = arg("--model" if "serve" in args else "--alias")
previous = None
class Handler(BaseHTTPRequestHandler):
    def send(self, body):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        self.send(json.dumps(dict(data=[dict(id=model)])))

    def do_POST(self):
        global previous
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self.send(json.dumps({"tokens":[0]*(len(b["content"])//4)}))
            return
        assert b["model"] == model and b["temperature"] == 0
        assert b["chat_template_kwargs"]["enable_thinking"] is False
        msg, n = b["messages"][0]["content"], b["max_tokens"]
        p = len(msg)//4+30
        cached = p-1 if b.get("cache_prompt") and previous == msg else 0
        previous = msg
        timing = dict(predicted_per_second=10, prompt_per_second=200)
        if "--spec-type" in args and arg("--spec-type") != "none":
            timing.update(draft_n=15, draft_n_accepted=10)
        rows = [dict(choices=[dict(delta=dict(content="Hello"))]),
                dict(choices=[dict(delta=dict(content=" world"), finish_reason="length")]),
                dict(choices=[], timings=timing, usage=dict(prompt_tokens=p,completion_tokens=n,
                     prompt_tokens_details=dict(cached_tokens=cached)))]
        self.send("".join("data: "+json.dumps(row)+"\n\n" for row in rows)+"data: [DONE]\n\n")

HTTPServer((arg("--host"),int(arg("--port"))), Handler).serve_forever()
'''


class TestDiscovery(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name)
        server = root / "server"
        server.write_text(SERVER)
        server.chmod(0o700)
        files = {k: root / v for k, v in d.NAMES.items()}
        for name, f in files.items():
            if name == "splash_draft":
                f.mkdir()
                (f / "config.json").write_text("{}")
                (f / "model.safetensors").write_bytes(b"fixture")
            else:
                f.write_bytes(b"GGUF")
        self.a = types.SimpleNamespace(only=",".join(d.ARMS), llama=server, splash=server,
                                       model=d.FAMILY, profile="quick", out=root / "result",
                                       resume=False, **files)
        self.host = dict(pressure_level=1, swap_used_bytes=0)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.stack.enter_context(patch.object(d.base, "host", return_value=self.host))
        self.stack.enter_context(patch.object(d.engine, "busy"))
        self.stack.enter_context(patch.object(d.engine, "git", return_value=b"fixture"))

    def read(self):
        return json.loads((self.a.out / "report.json").read_text())

    def test_loopback_all_arms_and_resume(self):
        plans = d.plan(self.a)
        self.assertEqual(d.campaign(self.a, plans), 0)
        report = self.read()
        self.assertEqual(report["state"], "complete")
        arms = report["arms"]
        self.assertEqual(len(arms), 8)
        self.assertEqual(sum(len(t["rows"]) for t in arms.values()), 18)
        self.assertLess(abs(arms["baseline"]["rows"]["long"]["prompt"] - 8192), 32)
        self.assertIn("TTFT", arms["prefix"]["result"])
        self.assertEqual(arms["mtp"]["rows"]["code"]["accepted"], 10)
        self.assertIn("draft unverified", arms["splash"]["result"])
        self.assertIn("q8_0", arms["kv8"]["argv"])
        self.assertIn("draft-dflash2", arms["dflash"]["argv"])
        self.a.resume = True
        with patch.object(d, "serve", side_effect=AssertionError):
            self.assertEqual(d.campaign(self.a, plans), 0)
        self.a.q4.write_bytes(b"GGUFchanged")
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            d.campaign(self.a, d.plan(self.a))

    def test_missing_optional_then_resume(self):
        self.a.only = "mtp"
        self.a.mtp.unlink()
        self.assertEqual(d.campaign(self.a, d.plan(self.a)), 0)
        self.assertEqual(self.read()["arms"]["mtp"]["state"], "skipped")
        self.a.mtp.write_bytes(b"GGUF")
        self.a.resume = True
        self.assertEqual(d.campaign(self.a, d.plan(self.a)), 0)
        self.assertEqual(self.read()["state"], "complete")
        self.assertEqual(len(list(self.a.out.glob("baseline*.log"))), 1)

    def test_pressure_refusal(self):
        self.host["pressure_level"] = 2
        with patch.object(d, "serve") as server:
            self.assertEqual(d.campaign(self.a, d.plan(self.a)), 1)
            server.assert_not_called()
        self.assertIn("pressure", self.read()["phase"])

    def test_stop_and_swap(self):
        self.a.out.mkdir()
        (self.a.out / "STOP").touch()
        with self.assertRaisesRegex(d.Halt, "STOP"):
            d.monitor(self.host, {}, self.a.out)
        (self.a.out / "STOP").unlink()
        initial = self.host.copy()
        self.host["swap_used_bytes"] = 70 * 1024**2
        with self.assertRaisesRegex(d.Halt, "swap growth"):
            d.monitor(initial, {}, self.a.out)

    def test_incomplete_stream_and_reasoning(self):
        with self.assertRaisesRegex(RuntimeError, "truncated"):
            d.parse_stream([], 0, 128)
        with self.assertRaisesRegex(RuntimeError, "thinking"):
            d.parse_stream([b'data: {"choices":[{"delta":{"reasoning":"x"}}]}'], 0, 128)

    def test_log_counters(self):
        row = dict(timings={})
        d.speculation(row, "draft acceptance = 0.50000 (   10 accepted /   20 generated), mean len =  3.50")
        self.assertEqual(row["acceptance"], .5)
        self.assertEqual(row["accepted_per_cycle"], 2.5)

    def test_failed_optional_does_not_hide_results(self):
        self.a.only = "ngram,prefix"
        request = d.complete
        def selective(port, arm, prompt, limit):
            if arm == "ngram":
                raise RuntimeError("rejected")
            return request(port, arm, prompt, limit)
        with patch.object(d, "complete", selective):
            self.assertEqual(d.campaign(self.a, d.plan(self.a)), 2)
        report = self.read()
        self.assertEqual(report["arms"]["ngram"]["state"], "failed")
        self.assertEqual(report["arms"]["prefix"]["state"], "done")
        self.assertEqual(report["state"], "partial")

    def test_no_fake_speedup(self):
        rows = {k: dict(tps=10, prompt=490, tokens=128) for k in ("code", "italian")}
        ref = dict(rows=rows)
        self.assertIn("unverified", d.comparison("mtp", ref, ref))
        rows["code"]["tokens"] = 32
        self.assertEqual(d.comparison("q3", ref, ref), "unmatched counts")
        self.assertIn("unconfirmed", d.comparison("prefix", dict(
            rows={"long": {}, "replay": {"cached": None}}), ref))


if __name__ == "__main__":
    unittest.main()
