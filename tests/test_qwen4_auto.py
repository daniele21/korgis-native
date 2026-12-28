import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from test_qwen4_cross_runtime import SERVER, engine
import qwen4_auto as auto

serve = engine.load_module("serve_auto", "scripts/serve-qwen4.py")
validate = engine.load_module("validate_auto", "scripts/validate-qwen4-auto.py")
HOST = {"swap_used_bytes": 0, "pressure_level": 1}


def pick(gib, ctx=8192, policy="static", force=False, host=HOST, requested="auto"):
    return auto.choose(requested, ctx, policy, force, host,
                       None if gib is None else int(gib * auto.GIB))


class Auto(unittest.TestCase):
    def test_vm(self):
        raw = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
               "Pages free:  12.\nPages inactive: 10.\nFile-backed pages: 8.\n")
        self.assertEqual(auto.available(raw), 20 * 16384)
        with self.assertRaises(ValueError):
            auto.available("unknown")

    def test_thresholds(self):
        for size, n in [(None, 0), (13.99, 0), (14, 4), (15.99, 4), (16, 8)]:
            self.assertEqual(pick(size)["direct_layers"], n)
        self.assertEqual(pick(15, 4096)["direct_layers"], 8)
        self.assertEqual(pick(13, 4096)["direct_layers"], 4)

    def test_guardrails(self):
        self.assertFalse(pick(20, host=dict(HOST, swap_used_bytes=1))["mtp"])
        self.assertFalse(pick(20, policy="cold-grow")["mtp"])
        self.assertFalse(pick(20, force=True)["mtp"])
        for level in (0, 2, 4):
            with self.assertRaises(RuntimeError):
                pick(20, host=dict(HOST, pressure_level=level))
        with self.assertRaises(ValueError):
            pick(20, force=True, requested="performance")

    def test_manual(self):
        for profile, n in auto.LAYERS.items():
            decision = pick(20, requested=profile)
            flags, env = auto.configure(decision, "static")
            self.assertEqual(decision["direct_layers"], n)
            self.assertEqual("--mtp-exact-sampling" in flags, bool(n))
            if n:
                self.assertEqual(env["DS4_QWEN4_MTP_PREFILL"], "off")
            else:
                self.assertEqual(flags, [])

    def test_bad_placement(self):
        for n in (16, 14):
            with self.assertRaises(RuntimeError):
                auto.audit("Metal device", pick(n))
        with self.assertRaises(RuntimeError):
            auto.audit("Metal device kn-hybrid-direct layers=4", pick(10))

    def test_timeout(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            validate.run(["-c", "import time; time.sleep(20)"], time.monotonic() + .2)

    def test_launcher(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            binary = root / "ds4-server"
            binary.write_text("#!" + sys.executable + "\nimport sys\n"
                              "if '--help' in sys.argv:\n"
                              " print('--metal --ctx --host --port --ssd-streaming --ssd-streaming-cache-experts --prefill-chunk')\n"
                              " sys.exit()\n" + SERVER.replace('{"id":"qwen4-35b-a3b-chat"}',
                              '{"id":"qwen4-35b-a3b-chat"},{"id":"qwen4-35b-a3b-reasoner"}'))
            binary.chmod(0o700)
            for size in (12, 14, 18, 20):
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                folder = root / str(size)
                argv = ["serve", "--quiet-host", "--validate-startup", "--model", str(binary),
                        "--out", str(folder), "--port", str(port), "--build-dir", td]
                if size != 20:
                    argv += ["--profile", "auto"]
                with (patch.object(sys, "argv", argv), patch.object(Path, "home", return_value=root),
                      patch.object(engine, "host_check"), patch.object(engine, "busy"),
                      patch.object(engine, "verify_build", return_value=(root, {"revision":"test"})),
                      patch.dict(engine.PROFILE["model"], bytes=binary.stat().st_size),
                      patch.object(serve.base, "host", return_value=HOST),
                      patch.object(serve.base, "command", return_value="1"),
                      patch.object(serve.base, "digest", return_value=serve.MODEL_SHA),
                      patch.object(auto, "probe", return_value=size * auto.GIB)):
                    serve.main()
                m = json.loads((folder / "manifest.json").read_text())
                if size == 20:
                    self.assertEqual(m["selection"]["placement"], "resident")
                    self.assertEqual(m["context"], 4096)
                    self.assertTrue(m["mtp"])
                    self.assertNotIn("worker_audit", m)
                    self.assertEqual(m["status"], "smoke_complete")
                    continue
                self.assertEqual(m["selection"], pick(size))
                self.assertEqual(m["status"], "smoke_complete")
                self.assertEqual(m["worker_audit"]["pool_threads"], 4)
                self.assertEqual(len(validate.read(folder / "requests.json")), 3)


    def test_maximum_schedule(self):
        from test_qwen4_cross_runtime import bench
        self.assertEqual(bench.schedule(["llama", "native"], 2, True),
                         [["llama_on", "native_on"], ["native_on", "llama_on"]])

    def test_speed_guard(self):
        from unittest.mock import Mock
        events = []
        guard = auto.maximum_guard(serve.base, events)
        critical = dict(HOST, pressure_level=4)
        with patch.object(serve.base, "host", side_effect=[critical, critical, HOST, critical]):
            with self.assertRaises(RuntimeError):
                guard(HOST)
            guard.begin(Mock(poll=lambda: None))
            guard(HOST)
            guard(HOST)
            self.assertEqual(events[0]["status"], "recovered_while_running")
            with self.assertRaises(RuntimeError):
                guard(HOST)
