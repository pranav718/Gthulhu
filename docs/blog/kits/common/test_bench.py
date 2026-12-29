#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tests of the harness against a fake scheduler. Needs no root and no sched_ext.

    python3 -m unittest test_bench -v
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))

# Behaves like Gthulhu as far as the harness can see: sysfs state, strategy
# polling, log line, exit on SIGTERM. FAKE selects a failure.
FAKE = r'''#!/usr/bin/env python3
import json, os, re, signal, sys, time, urllib.request
scx, fail = os.environ["BENCH_SCX_SYSFS"], os.environ.get("FAKE", "")
def put(name, v): open(f"{scx}/{name}", "w").write(v)
def off(*_): put("state", "disabled"); put("root/ops", ""); os._exit(0)
if fail == "noattach": sys.exit(1)
signal.signal(signal.SIGTERM, off)
url = re.search(r"url: (\S+)", open(sys.argv[3]).read()).group(1)
put("enable_seq", "1"); put("root/ops", "goland"); put("state", "enabled")
seen, t0 = set(), time.time()
while True:
    if not url.endswith(":0") and fail != "nofetch":
        for s in json.load(urllib.request.urlopen(url + "/api/v1/scheduling/strategies"))["scheduling"]:
            if s["pid"] not in seen:
                seen.add(s["pid"])
                print(f'level=INFO msg="Updated priority task" pid={s["pid"]} executionTime={s["execution_time"]} priority={s["priority"]}', flush=True)
    if fail == "eject" and time.time() - t0 > 1.2: put("state", "disabled"); time.sleep(60)
    if fail == "flap" and time.time() - t0 > 1.2: put("enable_seq", "2")
    time.sleep(0.1)
'''


class Comparison(unittest.TestCase):
    def test_invalid_measurements_do_not_count_as_wins(self):
        with tempfile.TemporaryDirectory() as d:
            for i, latency in enumerate([60, 60, 80, 80, 120]):
                for arm, valid, value in (("base", True, 100), ("boost", i >= 2, latency)):
                    resp = dict.fromkeys(("p50_us", "p99_us", "p999_us"), value)
                    workload = {"service": {"resp": resp}, "batch": {"units_per_s": 1}}
                    with open(f"{d}/rep{i}-{arm}.json", "w") as f:
                        json.dump({"valid": valid, "workload": workload}, f)
            out = subprocess.check_output([sys.executable, f"{HERE}/compare.py", "resp",
                                           "--against", "base", "--arm", "boost", d], text=True)
            self.assertIn("2/3 lower", out)
            self.assertIn("=> TIE", out)


class Harness(unittest.TestCase):
    def fake_host(self):
        tmp = tempfile.mkdtemp()
        os.makedirs(f"{tmp}/scx/root")
        for f, v in (("state", "disabled"), ("root/ops", ""), ("enable_seq", "0"), ("nr_rejected", "0")):
            with open(f"{tmp}/scx/{f}", "w") as h:
                h.write(v)
        with open(f"{tmp}/main", "w") as h:
            h.write(FAKE)
        os.chmod(f"{tmp}/main", 0o755)
        return tmp

    def run_kit(self, fake="", arm="gthulhu-kernel-boost", case="colocation", extra=()):
        tmp = self.fake_host()
        p = subprocess.run(
            [sys.executable, f"{HERE}/../{case}/run.py", "--smoke", "--arms", arm, "--reps", "1", "--warmup", "1",
             "--duration", "1", "--gthulhu", f"{tmp}/main", "--out", f"{tmp}/out", *extra],
            env={**os.environ, "BENCH_SCX_SYSFS": f"{tmp}/scx", "FAKE": fake}, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(f"{tmp}/scx/state") as h:
            self.assertEqual(h.read(), "disabled")
        with open(f"{tmp}/out/rep0-{arm}.json") as h:
            return json.load(h), f"{tmp}/out", p.stdout

    def test_valid_run_boosts_every_thread(self):
        r, _, _ = self.run_kit(extra=["--threads", "3"])
        self.assertTrue(r["valid"], r["invalid_reasons"])
        self.assertEqual(len(r["boosted_threads"]), 4)  # 3 workers + the main thread
        self.assertEqual(r["detach"], "clean")

    def test_llm_boosts_only_the_engine(self):
        r, _, _ = self.run_kit(case="llm-serving")
        self.assertTrue(r["valid"], r["invalid_reasons"])
        self.assertEqual({t[2] for t in r["boosted_threads"]}, {"EngineCore"})

    def test_llm_boosts_tokenizers_on_first_arm(self):
        r, _, _ = self.run_kit(case="llm-serving", extra=["--boost-tokenizers"])
        self.assertTrue(r["valid"], r["invalid_reasons"])
        self.assertEqual({t[2] for t in r["boosted_threads"]}, {"EngineCore", "Tokenizer"})

    def test_eevdf_rejects_transient_attachment(self):
        from bench import scheduler_errors
        before = dict(state="disabled", enable_seq="1")
        after = dict(state="disabled", enable_seq="2")
        self.assertFalse(list(scheduler_errors(None, before, set(), before)))
        errors = list(scheduler_errors(None, before, set(), after))
        self.assertIn("EEVDF", " ".join(errors))

    def test_upf(self):
        r, _, _ = self.run_kit(case="upf")
        self.assertTrue(r["valid"], r["invalid_reasons"])
        self.assertEqual({t[2] for t in r["boosted_threads"]}, {"upf-worker"})

    def test_cases_with_helper_threads(self):
        for case, header, comm in (("game-server", "stdio.h", "game-tick"), ("game-streaming", "x264.h", "frame-enc"),
                                   ("rocksdb", "rocksdb/c.h", "kv-read")):
            with self.subTest(case):
                if not os.path.exists(f"/usr/include/{header}"):
                    self.skipTest(f"{header} is not installed")
                r, _, _ = self.run_kit(case=case)
                self.assertTrue(r["valid"], r["invalid_reasons"])
                names = {t[2] for t in r["boosted_threads"]}
                self.assertIn(comm, names)
                self.assertFalse({n for n in names if n.startswith(("helper", "rocksdb"))})

    @unittest.skipUnless(os.path.exists("/usr/include/rocksdb/c.h"), "needs librocksdb-dev")
    def test_rocksdb_key_space(self):
        with tempfile.TemporaryDirectory() as d:
            for keys in ("16", "1024"):
                r, _, _ = self.run_kit(arm="eevdf-solo", case="rocksdb",
                                       extra=["--dir", d, "--keys", keys, "--writes-per-s", "10"])
                self.assertTrue(r["valid"], r["invalid_reasons"])
            invalid = f"{d}/invalid"
            p = subprocess.run([f"{HERE}/bin/kvstore", "--prepare", "--db", invalid, "--keys", "7919"],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn("7919", p.stderr)
            self.assertFalse(os.path.exists(invalid))

    def test_per_thread_hints(self):
        for arm in ("eevdf-nice", "eevdf-fifo"):
            with self.subTest(arm):
                if arm == "eevdf-fifo" and os.geteuid():
                    self.skipTest("needs root")
                r, _, _ = self.run_kit(arm=arm, case="game-server")
                self.assertTrue(r["valid"], r["invalid_reasons"])

    def test_failures_invalidate(self):
        pool = ThreadPoolExecutor()
        runs = {f: pool.submit(self.run_kit, f) for f in ("eject", "flap", "nofetch", "noattach")}
        for fake, why in (("eject", "ejected"), ("flap", "ejected or replaced"),
                          ("nofetch", "never fetched"), ("noattach", "did not attach")):
            with self.subTest(fake):
                r, _, out = runs[fake].result()
                self.assertFalse(r["valid"])
                self.assertIn(why, " ".join(r["invalid_reasons"]))
                self.assertIn("INVALID", out)

    def test_variant_runs_another_build_in_the_same_session(self):
        other = self.fake_host() + "/main"
        with open(other, "a") as f:
            f.write("# another build\n")
        _, out, _ = self.run_kit(extra=["--variant", f"before=gthulhu-kernel-boost,{other},20000,12"])
        r = {x: json.load(open(f"{out}/rep0-{x}.json")) for x in ("before", "gthulhu-kernel-boost")}
        for x in r.values():
            self.assertTrue(x["valid"], x["invalid_reasons"])
        with open(f"{out}/rep0-before.gthulhu.log") as f:
            self.assertIn("executionTime=20000000 priority=12", f.read())
        env = json.load(open(f"{out}/session.json"))["env"]
        self.assertNotEqual(env["variant_sha256"]["before"], env["gthulhu_sha256"])

    def test_overload_is_reported_not_dropped(self):
        r, _, out = self.run_kit(arm="eevdf-equal", extra=["--service-us", "9000"])
        self.assertTrue(r["valid"])
        self.assertIn("OVERLOADED", out)

    def test_killing_the_harness_detaches_and_leaves_no_workload(self):
        tmp, tag = self.fake_host(), f"61.{os.getpid()}"
        p = subprocess.Popen(
            [sys.executable, f"{HERE}/../colocation/run.py", "--smoke", "--arms", "gthulhu-kernel-boost",
             "--duration", tag, "--gthulhu", f"{tmp}/main", "--out", f"{tmp}/out"],
            env={**os.environ, "BENCH_SCX_SYSFS": f"{tmp}/scx"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def workload():
            return subprocess.run(["pgrep", "-fc", f"^/.*/bin/.*--duration {tag}"], capture_output=True, text=True).stdout

        deadline = time.time() + 20
        while int(workload()) < 2 and time.time() < deadline:
            time.sleep(0.2)
        self.assertGreater(int(workload()), 1)
        p.terminate()
        p.wait(30)
        self.assertEqual(int(workload()), 0)
        with open(f"{tmp}/scx/state") as h:
            self.assertEqual(h.read(), "disabled")

    def test_smoke_runs_cannot_fill_a_post(self):
        _, out, _ = self.run_kit(arm="eevdf-solo")
        for extra in ([], ["--allow-smoke", "--fill", __file__]):
            p = subprocess.run([sys.executable, f"{HERE}/summarize.py", out, *extra], capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0)

    def test_emulated_runs_cannot_fill_a_post(self):
        p = subprocess.run([sys.executable, f"{HERE}/summarize.py", f"{HERE}/../colocation/emulated-20261227",
                            "--fill", __file__, "-o", os.devnull], capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("emulated", p.stderr)


if __name__ == "__main__":
    unittest.main()
