#!/usr/bin/env python3
"""Runner-layer tests for the eval framework, with a fake engine.

The batteries' --selftest modes verify their scorers and case files.  This file
checks the shared plumbing those selftests cannot see: return-code handling,
timeouts, worker cleanup, provenance/resume checks, cache ownership and CLI
sampling overrides.  No GPU and no model are needed.
"""
import argparse
import io
import json
import os
import stat
import sys
import tempfile
from contextlib import contextmanager
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bench_mc
import eval_ifeval
import eval_translate
from evalkit import (Engine, guard_resume, provenance, provenance_diff)
from worker_engine import WorkerEngine

ROOT = os.path.dirname(os.path.dirname(HERE))
FAKE = r'''#!/usr/bin/env python3
import json
import os
import sys
import time

args = sys.argv[1:]

def opt(name, default=None):
    if name in args:
        i = args.index(name)
        return args[i + 1] if i + 1 < len(args) else default
    return default

def sleep_env(name):
    s = float(os.environ.get(name, "0") or 0)
    if s:
        time.sleep(s)

def finish(rc=None):
    err = os.environ.get("FAKE_STDERR", "")
    if err:
        sys.stderr.write(err + "\n")
        sys.stderr.flush()
    if rc is None:
        rc = int(os.environ.get("FAKE_RC", "0"))
    sys.exit(rc)

if "--worker" in args:
    fail = os.environ.get("FAKE_WORKER_FAIL_START", "")
    if fail:
        sys.stderr.write(fail + "\n")
        sys.stderr.flush()
        sys.exit(2)
    print(json.dumps({"event": "ready", "template": "chatml"}), flush=True)
    for line in sys.stdin:
        line = line.rstrip("\n")
        if not line:
            continue
        if line.startswith("{"):
            try:
                obj = json.loads(line)
            except ValueError:
                obj = {}
            op = obj.get("op")
            if op == "stats":
                print(json.dumps({"event": "stats", "seq": 256}), flush=True)
            elif op == "load":
                print(json.dumps({"event": "loaded", "template": "chatml"}),
                      flush=True)
            elif op == "ppl":
                dump = obj.get("dump", "")
                if dump:
                    with open(dump, "w", encoding="utf-8") as f:
                        f.write(os.environ.get(
                            "FAKE_PPL_DUMP", "1 2 3.5 0 0\n2 3 4.5 0 1\n"))
                print(json.dumps({
                    "event": "ppl", "ppl": 2.0, "nll": 0.7, "tokens": 2,
                    "windows": 1, "span": 256, "stride": 128, "stream": False,
                }), flush=True)
            continue
        cols = line.split("\t")
        if len(cols) > 16 and cols[16]:
            ids = [int(x) for x in os.environ.get("FAKE_TOKENS", "1,2,3").split(",")]
            with open(cols[16], "wb") as f:
                for x in ids:
                    f.write(int(x).to_bytes(4, "little", signed=True))
        if len(cols) > 15 and cols[15]:
            vals = [float(x) for x in os.environ.get("FAKE_LOGITS", "1,2,3,4").split(",")]
            import struct
            with open(cols[15], "wb") as f:
                for x in vals:
                    f.write(struct.pack("<f", x))
        if os.environ.get("FAKE_WORKER_ERROR") or \
                os.environ.get("FAKE_RC", "0") not in ("0", ""):
            print(json.dumps({"event": "error", "message": "boom"}), flush=True)
            continue
        sleep_env("FAKE_WORKER_SLEEP")
        text = os.environ.get("FAKE_CHAT_TEXT") or \
            os.environ.get("FAKE_WORKER_TEXT", "hi")
        print(json.dumps({"event": "token", "text": text}), flush=True)
        print(json.dumps({"event": "done", "text": text + "\n\n"}), flush=True)
    sys.exit(0)

if "--ppl" in args:
    sleep_env("FAKE_SLEEP")
    path = os.environ.get("PPL_DUMP", "")
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(os.environ.get("FAKE_PPL_DUMP", "1 2 3.5 0 0\n"))
    finish()

gen = opt("--gen", "0")
sleep_env("FAKE_SLEEP")
if gen == "0":
    tk = os.environ.get("TOKENS_OUT", "")
    if tk:
        ids = [int(x) for x in os.environ.get("FAKE_TOKENS", "1,2,3").split(",")]
        with open(tk, "wb") as f:
            for x in ids:
                f.write(int(x).to_bytes(4, "little", signed=True))
    lg = os.environ.get("LOGITS_OUT", "")
    if lg:
        vals = [float(x) for x in os.environ.get("FAKE_LOGITS", "1,2,3,4").split(",")]
        with open(lg, "wb") as f:
            for x in vals:
                f.write(__import__("struct").pack("<f", x))
    finish()
else:
    text = os.environ.get("FAKE_CHAT_TEXT", "ok")
    sys.stdout.write("Assistant: " + text + "\n\n")
    sys.stdout.flush()
    finish()
'''


@contextmanager
def env_vars(**values):
    old = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def make_fake(td):
    path = os.path.join(td, "fake_engine.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(FAKE)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
    model_a = os.path.join(td, "model_a.bin")
    model_b = os.path.join(td, "model_b.bin")
    with open(model_a, "wb") as f:
        f.write(b"model-a")
    with open(model_b, "wb") as f:
        f.write(b"model-b")
    return path, model_a, model_b


def main():
    bad = []

    def check(ok, what):
        if not ok:
            bad.append(what)
            print("FAIL  %s" % what)

    with tempfile.TemporaryDirectory() as td:
        fake, model_a, model_b = make_fake(td)

        # Engine.chat: rc, stderr and timeout are all visible to the caller.
        eng = Engine(fake, model_a, {"FAKE_CHAT_TEXT": "ok",
                                     "FAKE_STDERR": "warning"},
                     system="sys", timeout=5)
        text, err, ms = eng.chat("hi", 4, 1)
        check(text == "ok" and "warning" in err and ms >= 0,
              "Engine.chat success")
        eng_bad = Engine(fake, model_a, {"FAKE_CHAT_TEXT": "partial",
                                         "FAKE_RC": "7"}, system="sys",
                         timeout=5)
        text, err, _ = eng_bad.chat("hi", 4, 1)
        check(text is None and "rc 7" in err,
              "Engine.chat refuses a non-zero exit even with an Assistant line")
        eng_slow = Engine(fake, model_a, {"FAKE_SLEEP": "1"},
                          system="sys", timeout=0.2)
        text, err, _ = eng_slow.chat("hi", 4, 1)
        check(text is None and "timeout" in err,
              "Engine.chat enforces its timeout")

        # Engine.run: dumps are used only on rc 0, and are cleaned up either way.
        eng_run = Engine(fake, model_a, {
            "FAKE_TOKENS": "1,2,3",
            "FAKE_LOGITS": "0.25,0.5,0.75,1.0",
        }, timeout=5)
        logits, ids, err, _, rc = eng_run.run("hi", want_logits=True)
        check(rc == 0 and ids == [1, 2, 3] and
              logits is not None and len(logits) == 4 and
              abs(logits[-1] - 1.0) < 1e-6,
              "Engine.run reads LOGITS_OUT/TOKENS_OUT")
        eng_run_bad = Engine(fake, model_a, {
            "FAKE_RC": "9", "FAKE_TOKENS": "1,2,3",
            "FAKE_LOGITS": "1,2,3,4",
        }, timeout=5)
        logits, ids, err, _, rc = eng_run_bad.run("hi", want_logits=True)
        check(rc == 9 and logits is None and ids is None and "rc 9" in err,
              "Engine.run refuses partial dumps from a failed process")

        # Engine.ppl: the dump is parsed on success and removed on failure.
        score_text = os.path.join(td, "text.txt")
        with open(score_text, "w", encoding="utf-8") as f:
            f.write("hello")
        dump = os.path.join(td, "score.dump")
        eng_ppl = Engine(fake, model_a, {
            "FAKE_PPL_DUMP": "1 2 3.5 0 0\n2 3 4.5 0 1\n",
        }, timeout=5)
        rows, err, _, rc = eng_ppl.ppl(score_text, dump)
        check(rc == 0 and rows == [(1, 2, 3.5, 0, 0), (2, 3, 4.5, 0, 1)],
              "Engine.ppl parses a current dump")
        check(not os.path.exists(dump), "Engine.ppl removes the dump after success")
        eng_ppl_bad = Engine(fake, model_a, {
            "FAKE_RC": "2", "FAKE_PPL_DUMP": "1 2 3.5 0 0\n",
        }, timeout=5)
        rows, err, _, rc = eng_ppl_bad.ppl(score_text, dump)
        check(rc == 2 and rows is None and not os.path.exists(dump),
              "Engine.ppl rejects and removes a failed run's dump")

        # WorkerEngine: clean shutdown, startup diagnostics, timeout, bad knob.
        wk = WorkerEngine(fake, model_a, {"FAKE_WORKER_TEXT": "reply"},
                          "sys", {"greedy": 1}, timeout=5)
        text, err, _ = wk.chat("hi", 4, 0)
        check(text == "reply" and err == "", "WorkerEngine.chat rounds trip")
        logits, ids, err, _, rc = wk.run("hi", want_logits=True)
        check(rc == 0 and ids == [1, 2, 3] and logits is not None and
              len(logits) == 4 and abs(logits[1] - 2.0) < 1e-6,
              "WorkerEngine.run reads logits and token ids")
        ppldump = os.path.join(td, "worker.dump")
        rows, err, _, rc = wk.ppl(score_text, ppldump)
        check(rc == 0 and rows == [(1, 2, 3.5, 0, 0), (2, 3, 4.5, 0, 1)]
              and not os.path.exists(ppldump),
              "WorkerEngine.ppl parses and removes the dump")
        proc = wk.proc
        wk.close()
        wk.close()
        check(proc.poll() is not None, "WorkerEngine.close stops the child")

        try:
            WorkerEngine(fake, model_a, {}, "sys", {"bogus": 1}, timeout=5)
            check(False, "WorkerEngine rejects an unknown sampling knob")
        except SystemExit as e:
            check("unknown sampling knob" in str(e),
                  "WorkerEngine rejects an unknown sampling knob")

        try:
            WorkerEngine(fake, model_a, {"FAKE_WORKER_FAIL_START": "startup boom"},
                         "sys", {"greedy": 1}, timeout=5)
            check(False, "WorkerEngine reports startup stderr")
        except SystemExit as e:
            check("startup boom" in str(e),
                  "WorkerEngine reports startup stderr")

        wslow = WorkerEngine(fake, model_a, {"FAKE_WORKER_SLEEP": "2"},
                             "sys", {"greedy": 1}, timeout=0.2)
        text, err, _ = wslow.chat("hi", 4, 0)
        check(text is None and "timeout" in err,
              "WorkerEngine.chat kills a timed-out worker")
        wslow.close()

        # Provenance: inherited engine switches, data and harness hashes, diff.
        data_path = os.path.join(td, "cases.jsonl")
        with open(data_path, "w", encoding="utf-8") as f:
            f.write('{"id":"a"}\n')
        harness_path = os.path.join(td, "scorer.py")
        with open(harness_path, "w", encoding="utf-8") as f:
            f.write("x = 1\n")
        with env_vars(RES="f32"):
            prov1 = provenance(fake, model_a, {"GPU_LAYER": "1"},
                               {"battery": "t"}, data_paths=[data_path],
                               harness_files=[harness_path])
        with env_vars(RES=None):
            prov2 = provenance(fake, model_a, {"GPU_LAYER": "1"},
                               {"battery": "t"}, data_paths=[data_path],
                               harness_files=[harness_path])
        check(prov1.get("schema") == 2 and prov1.get("env", {}).get("RES") == "f32",
              "provenance records an inherited engine switch")
        check(prov1.get("data", [{}])[0].get("sha256") and
              prov1.get("harness", [{}])[0].get("sha256"),
              "provenance hashes data and harness files")
        diffs = provenance_diff(prov1, prov2)
        check(any(d.startswith("env.RES") for d in diffs),
              "provenance_diff sees an inherited env change")
        with open(data_path, "w", encoding="utf-8") as f:
            f.write('{"id":"a","changed":true}\n')
        prov3 = provenance(fake, model_a, {"GPU_LAYER": "1"},
                           {"battery": "t"}, data_paths=[data_path],
                           harness_files=[harness_path])
        check(any(d.startswith("data:") for d in provenance_diff(prov2, prov3)),
              "provenance_diff sees a data-file edit")

        side = os.path.join(td, "run.provenance.json")
        guard_resume(side, prov1, "test", False)
        try:
            guard_resume(side, prov2, "test", True)
            check(False, "guard_resume refuses a changed provenance")
        except SystemExit as e:
            check("refusing to resume" in str(e),
                  "guard_resume refuses a changed provenance")
        guard_resume(side, prov1, "test", True)

        # Letter cache is bound to the exact container file.
        cache = os.path.join(td, "letters.json")
        letters = {"A": 1, "B": 2, "C": 3, "D": 4}
        bench_mc.save_letters_cache(cache, model_a, letters)
        check(bench_mc.load_letters_cache(cache, model_a) == letters,
              "letter cache round-trips for the same container")
        check(bench_mc.load_letters_cache(cache, model_b) is None,
              "letter cache is rejected for a different container")
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(letters, f)
        check(bench_mc.load_letters_cache(cache, model_a) is None,
              "legacy unkeyed letter cache is rejected")

        # translate: any sampling flag is an override, not only --temp.
        ns = argparse.Namespace(temp=None, top_k=5, top_p=None,
                                repeat_penalty=1.1)
        check(eval_translate.sampling_overrides(ns) ==
              {"top-k": 5, "repeat-penalty": 1.1},
              "translate sampling overrides work without --temp")
        ns_all = argparse.Namespace(temp=None, top_k=None, top_p=None,
                                    repeat_penalty=None)
        check(eval_translate.sampling_overrides(ns_all) is None,
              "translate sampling overrides stay None with no flags")
        s_err = eval_translate.summarize("m", [{"id": "x", "error": "boom"}])
        check(s_err.get("n") == 0 and s_err.get("errors") == 1 and
              s_err.get("chrf") == 0.0,
              "translate summarize handles an all-error run")
        s_ok = eval_translate.summarize("m", [{
            "id": "x", "src_lang": "zh", "tgt_lang": "en", "category": "daily",
            "chrf": 0.5, "exact": True, "len_ratio": 1.0, "tgt_ratio": 1.0,
            "leak_ratio": 0.0, "empty": False, "ms": 10.0,
        }])
        check(s_ok.get("chrf_ci95") == [0.5, 0.5],
              "translate summary carries a bootstrap CI")
        pa = os.path.join(td, "a.items.jsonl")
        pb = os.path.join(td, "b.items.jsonl")
        for path, vals in ((pa, [0.2, 0.4]), (pb, [0.3, 0.2])):
            with open(path, "w", encoding="utf-8") as f:
                for i, v in enumerate(vals):
                    f.write(json.dumps({
                        "id": "i%d" % i, "ref": "ref%d" % i, "chrf": v,
                    }) + "\n")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_cmp = eval_translate.compare_items(pa, pb, "A", "B")
        check(rc_cmp == 0 and "chrF A" in buf.getvalue() and
              "95% CI" in buf.getvalue(),
              "translate --compare reports paired chrF difference")
        mc_s = bench_mc.summarize("m", [
            {"id": "a", "lang": "en", "category": "c", "difficulty": "easy",
             "gold": 0, "pred": 0, "correct": True, "top1_letter": True,
             "p_gold": 0.7, "ms": 5.0},
            {"id": "b", "lang": "en", "category": "c", "difficulty": "easy",
             "gold": 1, "pred": 2, "correct": False, "top1_letter": False,
             "top1_id": 99, "p_gold": 0.2, "ms": 7.0},
        ])
        check(mc_s.get("acc") == 0.5 and
              len(mc_s.get("acc_ci95", [])) == 2 and
              len(mc_s.get("fmt_ci95", [])) == 2,
              "MC summary carries Wilson confidence intervals")

        # IFEval end to end: an engine error is excluded and retried on resume.
        cases = os.path.join(td, "if_cases.jsonl")
        with open(cases, "w", encoding="utf-8") as f:
            f.write(json.dumps({
                "id": "c1", "lang": "en", "prompt": "hi", "gen": 4,
                "checks": [{"kind": "contains", "text": "OK"}],
            }) + "\n")
        out = os.path.join(td, "if_out")
        argv = ["--model", "m=" + model_a, "--data", cases,
                "--engine", fake, "--out", out, "--preset", "greedy",
                "--seeds", "1", "--quiet"]
        with env_vars(FAKE_CHAT_TEXT="OK", FAKE_RC="3"):
            rc1 = eval_ifeval.main(argv)
        with open(os.path.join(out, "m.summary.json"), encoding="utf-8") as f:
            s1 = json.load(f)
        check(rc1 == 0 and s1.get("attempts") == 0 and s1.get("errors") == 1,
              "IFEval excludes an engine error from the pass rate")
        with env_vars(FAKE_CHAT_TEXT="OK", FAKE_RC="0"):
            rc2 = eval_ifeval.main(argv + ["--resume"])
        with open(os.path.join(out, "m.summary.json"), encoding="utf-8") as f:
            s2 = json.load(f)
        with open(os.path.join(out, "m.attempts.jsonl"), encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        check(rc2 == 0 and s2.get("attempts") == 1 and s2.get("errors") == 0
              and abs(s2.get("pass_rate", -1) - 1.0) < 1e-9 and
              len(lines) == 1 and "error" not in lines[0],
              "IFEval resume retries and cleans up an engine error")

    if bad:
        print("test_runner: %d problem(s)" % len(bad))
        return 1
    print("test_runner: ok (CLI, worker, provenance, cache, IFEval resume)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
