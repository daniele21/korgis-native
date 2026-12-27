"""Model-free Quick Discovery checks. Uses the local SSE process fixture."""
import contextlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_qwen4_cross_runtime import SERVER, engine

q = engine.load_module("kn_quick", "scripts/run-qwen4-quick-discovery.py")
cross = q.cross

# Add the direct-placement log, shutdown costs and valid synthetic sensor JSON.
FAKE = SERVER.replace("sys.stdout.flush()", """
    ids = os.getenv("DS4_KN_QWEN4_DIRECT_IDS") if "--ssd-streaming-full-layers" in sys.argv else None
    if "--ssd-streaming-full-layers" in sys.argv:
        mask = sum(1 << int(i) for i in ids.split(",")) if ids else (1<<n)-1
        print(f"kn-direct-mask={mask:016x}")
sys.stdout.flush()""").replace("    raise SystemExit(0)", """
    d = int(os.getenv("DS4_KN_QWEN4_DRAIN_OVERLAP") == "1")
    print(f"kn-drain enabled={d} eligible=60 prepared={60*d} consumed={42*d} setup_ms={d} wait_ms=8")
    for i in range(41):
        if "--ssd-streaming-full-layers" in sys.argv and mask & (1<<i): continue
        print(f"kn-layer-cost layer={i} dec_calls=2 dec_wall_ms={i+2} dec_sync_ms=1 "
              "hits=1 misses=3 pread_ms=1 pread_bytes=800")
    raise SystemExit(0)""").replace('{"content":s}', '''{"content":json.dumps([
            dict(id=k, unit="m", min_val=0, max_val=1, calibrated=True)
            for k in ("alpha","beta","gamma")]) if s=="unit " else " "}''')


class Quick(unittest.TestCase):
    def test_native_selection(self):
        src = (engine.ROOT / "ds4.c").read_text()
        start = src.index("static DS4_MAYBE_UNUSED bool qwen4_direct_selection(")
        end = src.index("/* Static decode spans plus routed", start)
        fixture = """
#include <stdint.h>
#include <stdbool.h>
#include <assert.h>
#include <stddef.h>
#define DS4_MAYBE_UNUSED
""" + src[start:end] + """
int main(void) {
    uint64_t m;
    assert(qwen4_direct_selection(NULL, 4, 40, &m) && m == 15);
    assert(qwen4_direct_selection("39,0,14,18", 4, 40, &m));
    assert(qwen4_is_direct(m,39) && qwen4_is_direct(m,0) && !qwen4_is_direct(m,40));
    assert(!qwen4_direct_selection("2,2,3,4",4,40,&m));
    assert(!qwen4_direct_selection("1,2,3,40",4,40,&m));
    assert(!qwen4_direct_selection("1,2,",3,40,&m));
    assert(!qwen4_direct_selection("1,2,3,4,5",4,40,&m));
    assert(!qwen4_direct_selection("-1",1,40,&m));
    assert(!qwen4_direct_selection("",1,40,&m));
    return 0;
}"""
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td)/"test"
            subprocess.run(["cc","-std=c11","-Wall","-Werror","-x","c","-","-o",str(exe)],
                           input=fixture,text=True,check=True)
            subprocess.run([str(exe)],check=True)

    def test_missing_cost(self):
        with self.assertRaisesRegex(ValueError, "missing trunk"):
            q.select("")

    def test_timeout_group(self):
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td)/"parent.py"
            parent.write_text("""import subprocess,sys,time
subprocess.Popen([sys.executable,'-c',
    'import signal,time,pathlib; signal.signal(signal.SIGTERM,signal.SIG_IGN); '
    'pathlib.Path("ready").touch(); time.sleep(2.5); pathlib.Path("escaped").touch()'],
    cwd=sys.argv[1])
time.sleep(30)""")
            start = time.monotonic()
            code = q.supervise([sys.executable,str(parent),td], start+2, grace=1)
            self.assertEqual(code,124)
            self.assertTrue((Path(td)/"ready").exists())
            self.assertLess(time.monotonic()-start,2.4)
            time.sleep(1.3)
            self.assertFalse((Path(td)/"escaped").exists())

    def test_parity_and_budget(self):
        x = dict(hash="same", tokens=30, prompt=12, cached=0, finish="stop", client_tps=5,
                 metrics={"mtp":{"verify_cycles":1}}, complete=True, validation=True)
        a = dict(results={q.CASES["json"]:x}, policy="hybrid4",
                 backend=dict(cache_experts=701, cache_gib=1.16, staging_gib=.84,
                              direct_lock="pageable", direct_bytes=42))
        for field,v in [("hash","wrong"),("cached",1),("tokens",32),("complete",False),
                        ("validation",False),("client_tps",None)]:
            with self.assertRaises(RuntimeError):
                q.validate(dict(a, results={q.CASES["json"]:dict(x,**{field:v})}),a)
        with self.assertRaisesRegex(RuntimeError, "byte mismatch"):
            q.validate(dict(a,policy="smart4",backend=dict(a["backend"],direct_bytes=44)),a)

    def simulate(self, pressure=False, drain=False):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        exe = root / "fake"
        exe.write_text("#!" + sys.executable + "\n" + FAKE)
        exe.chmod(0o700)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        args = SimpleNamespace(model=exe, out=root, port=port, cases=["coding","json"],
                               coding_tokens=256,json_tokens=128)
        build = dict(paths=dict(native=str(exe)),sha256=dict(native=engine.digest(exe)))
        report = dict(arms=[],cases=args.cases,qualification=False,status="running",
                      started_unix=time.time(), budget_s=1500, drain_ab=drain)
        def host():
            warning = pressure and (root/("01-overlap" if drain else "01-smart4")/"server.log").exists()
            return dict(pressure_level=2 if warning else 1,swap_used_bytes=0)
        orig = subprocess.check_output
        def system(cmd, **kw):
            if cmd == ["/usr/bin/vm_stat"]:
                return "page size of 16384 bytes\nPages wired down: 1000.\n"
            return orig(cmd, **kw)
        with patch.object(engine,"host_check"), patch.object(engine,"busy"), \
             patch.object(q,"build",return_value=build), patch.object(cross.base,"host",side_effect=host), \
             patch.object(subprocess,"check_output",side_effect=system), \
             patch.object(cross.reg,"verify_model",return_value=(cross.reg.signature(exe.stat()),{"sha256":"mock"})), \
             contextlib.redirect_stdout(io.StringIO()):
            if pressure:
                with self.assertRaisesRegex(RuntimeError,"memory pressure"):
                    q.campaign(args,report)
            else:
                q.campaign(args,report)
            q.finish(root,int(pressure),1)
            self.assertEqual(q.watch(root),0)
        cross.http.port_free(port)
        data = (root/"summary.json").read_text()
        self.assertNotIn(str(root),data)
        return json.loads(data)

    @patch.dict(os.environ, {"DS4_KN_QWEN4_DRAIN_OVERLAP":"1"})
    def test_drain_matrix(self):
        s = self.simulate(drain=True)
        self.assertEqual(s["status"],"complete_review_required")
        arms = s["runs"]
        self.assertEqual([a["policy"] for a in arms], ["control","overlap","overlap","control"])
        self.assertEqual(sum(len(a["results"]) for a in arms),8)
        self.assertTrue(all(a["backend"]["layer_ids"] == [0,1,2,3] for a in arms))
        self.assertEqual([a["drain"]["consumed"] for a in arms], [0,42,42,0])
        self.assertEqual(q.count_target(dict(cases=["coding","json"],schedule=s["schedule"])),8)
        self.assertEqual(len(s["comparison"]["json-structured"]["ratios"]["control"]),2)

    def test_drain_pressure(self):
        s = self.simulate(drain=True,pressure=True)
        self.assertIsNone(s["comparison"])
        self.assertEqual(s["status"],"stopped")
        self.assertEqual(len(s["runs"][0]["results"]),2)

    def test_drain_telemetry(self):
        row = "kn-drain enabled=1 eligible=8 prepared=8 consumed=3 setup_ms=1 wait_ms=4\n"
        log = "kn-layer-cost layer=2 dec_calls=10 dec_wall_ms=12 dec_sync_ms=7\n"
        d = q.drain_metrics(row+log,True)
        self.assertEqual([d[k] for k in ("wait_us","setup_us","entry_us","rest_us","wall_us")],
                         [500,125,700,500,1200])
        for bad in ("", row+row, row.replace("consumed=3","consumed=0"),
                    row.replace("prepared=8","prepared=7"),row.replace("enabled=1","enabled=0")):
            with self.assertRaises(RuntimeError):
                q.drain_metrics(bad+log,True)
        with self.assertRaises(RuntimeError):
            q.drain_metrics(row+log,False)

    def test_matrix(self):
        s = self.simulate()
        self.assertEqual(s["selected"],[36,37,38,39])
        self.assertEqual(s["status"],"complete_review_required")
        arms = s["runs"][1:]
        self.assertEqual([a["policy"] for a in arms],q.ORDER+q.ORDER[::-1])
        self.assertEqual(sum(len(a["results"]) for a in arms),12)
        self.assertTrue(all(a["wired_peak_bytes"] == 16384000 for a in arms))
        self.assertTrue(all(a["mtp"]["verify_cycles"] > 0 for a in arms))
        self.assertEqual(arms[1]["backend"]["layer_ids"],s["selected"])
        self.assertEqual(len(s["comparison"]),2)
        self.assertEqual(sum(s["limits"].values())*6,2304)

    def test_pressure_stop(self):
        s = self.simulate(True)
        self.assertEqual(s["status"],"stopped")
        self.assertIsNone(s["comparison"])
        self.assertEqual(len(s["runs"][1]["results"]),2)


if __name__ == "__main__":
    unittest.main()
