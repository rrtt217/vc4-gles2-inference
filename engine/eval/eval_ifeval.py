#!/usr/bin/env python3
"""Instruction-following checks for the tiny models: does the reply obey?

Why this exists
---------------
"the reply looked good" is not a measurement.  The chat comparison of
2026-11-12 found that the MiniMind models answer questions passably but ignore
formatting instructions (JSON, word limits, exact endings), which is the failure
a chat user hits first.  This runs a case list, samples it a few times, and
scores each case against regexes and counts, so the pass rate is a number a
re-run reproduces.

A case is one JSON object per line:

    {"id": "json-1", "lang": "zh", "prompt": "Give me a JSON object with ...",
     "gen": 160,
     "checks": [{"kind": "json_valid"}, {"kind": "json_keys", "keys": ["a"]}],
     "good_example": "{\"a\": 1}",
     "bad_example": "a = 1"}

The *_example fields are optional; --selftest uses them to check the case file
itself (every good_example must pass, every bad_example must fail), which is
what stops a wrong regex from silently scoring a model down.

Checks (all must pass): regex, absent_regex, starts_with, ends_with, min_words,
max_words, min_chars, max_chars, min_lines, max_lines, is_upper, contains,
contains_any, contains_none, json_valid, json_keys, numbered_list, bullets,
cjk_ratio_min, ascii_ratio_min.

Usage
-----
    python3 engine/eval/eval_ifeval.py \
        --model minimind3-q8=models/minimind3/minimind3.q8.mmcf --preset minimind \
        --data engine/eval/data/ifeval.jsonl --seeds 3 --out /tmp/eval_ifeval

    python3 engine/eval/eval_ifeval.py --data engine/eval/data/ifeval.jsonl --selftest
"""
import argparse
import json
import math
import os
import random
import re
import subprocess

from worker_engine import WorkerEngine
import sys
import time
from evalkit import (Engine, guard_resume, load_jsonl, load_protocol,
                     is_rwkv_container, percentile, protocol_for, provenance,
                     RWKV_SAMPLING)  # the one engine client and JSONL loader

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NL = chr(10)
DEFAULT_SYSTEM = "You are a helpful assistant."
WORD_RE = re.compile(r"([A-Za-z0-9']+|[\u4e00-\u9fff])")

# Each model's own recommended sampling settings, not one shared greedy run:
# a 64M model needs a little entropy to produce anything, the QAD LFM is
# distilled for near-greedy decoding, and RWKV-7's model card says temp 1.0 /
# top_p 0.3 / repetition_penalty 1.2 (the one copy is evalkit.RWKV_SAMPLING,
# with the source).  --preset auto picks per container: rwkv for an RWKV-7
# file (metadata key 16), minimind for everything else -- the old default.
PRESETS = {
    "minimind": {"temp": 0.85, "top-k": 50, "top-p": 0.85},
    "lfm": {"temp": 0.1, "top-k": 50, "repeat-penalty": 1.05},
    "greedy": {"greedy": 1},
    "rwkv": dict(RWKV_SAMPLING),
}


def words(text):
    return WORD_RE.findall(text)


def lines(text):
    return [ln for ln in text.splitlines() if ln.strip()]


def _json(text):
    try:
        return json.loads(text.strip())
    except ValueError:
        return None


def check_one(chk, text):
    kind = chk["kind"]
    body = text.strip()
    if kind == "regex":
        flags = 0
        for f in chk.get("flags", []):
            flags |= {"i": re.I, "m": re.M, "s": re.S}[f]
        return re.search(chk["pattern"], body, flags) is not None, ""
    if kind == "absent_regex":
        return re.search(chk["pattern"], body) is None, ""
    if kind == "starts_with":
        return text.lstrip().startswith(chk["text"]), ""
    if kind == "ends_with":
        return text.rstrip().endswith(chk["text"]), ""
    if kind == "min_words":
        return len(words(body)) >= chk["n"], "%d words" % len(words(body))
    if kind == "max_words":
        return len(words(body)) <= chk["n"], "%d words" % len(words(body))
    if kind == "min_chars":
        return len(body) >= chk["n"], "%d chars" % len(body)
    if kind == "max_chars":
        return len(body) <= chk["n"], "%d chars" % len(body)
    if kind == "min_lines":
        return len(lines(body)) >= chk["n"], "%d lines" % len(lines(body))
    if kind == "max_lines":
        return len(lines(body)) <= chk["n"], "%d lines" % len(lines(body))
    if kind == "is_upper":
        letters = [c for c in body if c.isalpha()]
        return len(letters) >= 3 and all(c.isupper() for c in letters), ""
    if kind == "contains":
        return chk["text"] in body, ""
    if kind == "contains_any":
        return any(t in body for t in chk["texts"]), ""
    if kind == "contains_none":
        hit = [t for t in chk["texts"] if t in body]
        return not hit, ("found %r" % (hit[:3],)) if hit else ""
    if kind == "json_valid":
        obj = _json(body)
        return obj is not None, "" if obj is not None else "not JSON"
    if kind == "json_keys":
        obj = _json(body)
        if not isinstance(obj, dict):
            return False, "not a JSON object"
        missing = [k for k in chk["keys"] if k not in obj]
        return not missing, ("missing %r" % (missing,)) if missing else ""
    if kind == "numbered_list":
        n = sum(1 for ln in lines(body)
                if re.match(r"^\s*\d+[.)]\s+\S", ln))
        return n >= chk["n"], "%d numbered lines" % n
    if kind == "bullets":
        n = sum(1 for ln in lines(body)
                if re.match(r"^\s*[-*\u2022]\s+\S", ln))
        return n >= chk["n"], "%d bullets" % n
    if kind == "cjk_ratio_min":
        chars = [c for c in body if not c.isspace()]
        if not chars:
            return False, "empty"
        r = sum(1 for c in chars if "\u4e00" <= c <= "\u9fff") / len(chars)
        return r >= chk["ratio"], "cjk %.2f" % r
    if kind == "ascii_ratio_min":
        chars = [c for c in body if not c.isspace()]
        if not chars:
            return False, "empty"
        r = sum(1 for c in chars if ord(c) < 128) / len(chars)
        return r >= chk["ratio"], "ascii %.2f" % r
    raise SystemExit("unknown check kind %r (see the module docstring)" % kind)


def run_checks(checks, text):
    bad = []
    for chk in checks:
        try:
            ok, detail = check_one(chk, text)
        except SystemExit:
            raise
        except Exception as e:  # a malformed case must not kill the battery
            ok, detail = False, "check error: %s" % e
        if not ok:
            bad.append({"kind": chk["kind"], "detail": detail})
    return bad


def selftest(cases):
    mismatches = 0
    for c in cases:
        for key, want_pass in (("good_example", True), ("bad_example", False)):
            if key not in c:
                continue
            fails = run_checks(c["checks"], c[key])
            got = not fails
            if got != want_pass:
                mismatches += 1
                print("FAIL %-8s %-12s expected %s, got %s: %s" %
                      (c["id"], key, "pass" if want_pass else "fail",
                       "pass" if got else "fail", fails[:2]))
    n_good = sum(1 for c in cases if "good_example" in c)

    # The rates are case-level, not attempt-level: 20 cases, two seeds each.
    bad = []
    rows_a, rows_b = [], []
    for k in range(20):
        for seed in (0, 1):
            rows_a.append({"id": "c%02d" % k, "seed": seed, "pass": k < 10, "bad": []})
            rows_b.append({"id": "c%02d" % k, "seed": seed, "pass": k < 15, "bad": []})
    sa, sb = summarize(rows_a), summarize(rows_b)
    if abs(sa["pass_rate"] - 0.5) > 1e-9 or abs(sb["pass_rate"] - 0.75) > 1e-9:
        bad.append("the pass rate of a known pattern is wrong: %.3f / %.3f" %
                   (sa["pass_rate"], sb["pass_rate"]))
    if sa["hard_pass"] != 0.5 or sb["hard_pass"] != 0.75:
        bad.append("hard pass of a known pattern is wrong: %.3f / %.3f" %
                   (sa["hard_pass"], sb["hard_pass"]))
    if not sa["pass_ci95"][0] <= 0.5 <= sa["pass_ci95"][1]:
        bad.append("the case-level interval does not contain the pass rate: %r" %
                   (sa["pass_ci95"],))
    se = summarize(rows_a + [{"id": "engine-fail", "seed": 0, "error": "boom",
                             "pass": False,
                             "bad": [{"kind": "engine", "detail": "boom"}]}])
    if (se.get("errors") != 1 or se.get("attempts") != 40 or
            abs(se.get("pass_rate", -1) - 0.5) > 1e-9 or
            se.get("by_kind", {}).get("engine")):
        bad.append("summarize mixes engine errors into the model's pass rate: %r"
                   % (se,))
    lo, hi = case_bootstrap_ci(case_groups(rows_a), case_groups(rows_b))
    if not (0.0 < lo <= 0.25 <= hi):
        bad.append("the paired interval for a 0.25 difference is %r" % ((lo, hi),))
    allpass = case_groups([{"id": "c%02d" % k, "seed": 0, "pass": True, "bad": []}
                           for k in range(5)])
    if case_bootstrap_ci(allpass) != (1.0, 1.0):
        bad.append("an all-pass set does not give a degenerate interval")
    for line in bad:
        print("FAIL  %s" % line)
    print("selftest: %d cases, %d with examples, %d mismatches, %d rate problems" %
          (len(cases), n_good, mismatches, len(bad)))
    return 1 if (mismatches or bad) else 0


def case_groups(rows):
    """case id -> (attempts passed, attempts), in first-seen order."""
    g = {}
    for r in rows:
        d = g.setdefault(r["id"], [0, 0])
        d[0] += 1 if r["pass"] else 0
        d[1] += 1
    return {k: (v[0], v[1]) for k, v in g.items()}


def case_bootstrap_ci(groups_a, groups_b=None, n_boot=1000, seed=42):
    """95% CI for a pass rate, or for the difference between two runs.

    The unit of resampling is the case, not the attempt: a case's attempts share
    one prompt and differ only in the seed, so treating them as independent
    would make the interval far too narrow.  With two runs the same resampled
    cases feed both arms, which is what makes the difference paired.
    """
    ids = sorted(groups_a)
    if not ids:
        return (0.0, 0.0)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        pick = [ids[rng.randrange(len(ids))] for _ in ids]
        pa = sum(groups_a[i][0] for i in pick)
        ta = sum(groups_a[i][1] for i in pick)
        if groups_b is None:
            vals.append(pa / ta if ta else 0.0)
            continue
        pb = sum(groups_b[i][0] for i in pick)
        tb = sum(groups_b[i][1] for i in pick)
        vals.append((pb / tb if tb else 0.0) - (pa / ta if ta else 0.0))
    vals.sort()
    return percentile(vals, 0.025), percentile(vals, 0.975)


def summarize(rows):
    good = [r for r in rows if "error" not in r and "pass" in r]
    errors = len(rows) - len(good)
    n = len(good)
    if not n:
        return {
            "attempts": 0,
            "attempts_total": len(rows),
            "errors": errors,
            "pass": 0,
            "pass_rate": 0.0,
            "pass_ci95": [0.0, 0.0],
            "cases": 0,
            "hard_pass": 0.0,
            "seeds": [],
            "by_kind": {},
            "by_lang": {},
        }
    passed = sum(1 for r in good if r["pass"])
    by_kind = {}
    for r in good:
        for b in r["bad"]:
            by_kind[b["kind"]] = by_kind.get(b["kind"], 0) + 1
    by_case = case_groups(good)
    lo, hi = case_bootstrap_ci(by_case)
    s = {
        "attempts": n,
        "attempts_total": len(rows),
        "errors": errors,
        "pass": passed,
        "pass_rate": passed / n,
        "pass_ci95": [lo, hi],
        "cases": len(by_case),
        # hard pass is a function of the seed count: one more seed can only
        # lower it, so it compares between rows that used the same seeds.
        "hard_pass": sum(1 for v in by_case.values() if v[0] == v[1]) / len(by_case),
        "seeds": sorted({r["seed"] for r in good if "seed" in r}),
        "by_kind": by_kind,
    }
    for lang in ("zh", "en"):
        sel = [r for r in good if r.get("lang") == lang]
        if sel:
            s.setdefault("by_lang", {})[lang] = sum(1 for r in sel if r["pass"]) / len(sel)
    return s


def compare_attempts(path_a, path_b, label_a=None, label_b=None):
    """Two `<model>.attempts.jsonl` files over the same cases, judged pairwise.

    The evidence is the case, not the attempt: a case one model passes on more
    seeds than the other is a paired observation, so the difference gets a
    case-level bootstrap interval and an exact sign test on the cases that moved.
    Rows the engine failed are excluded and counted -- an engine failure is not a
    property of the model.
    """
    def load(path):
        rows, errors, malformed = [], 0, 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "error" in r:
                    errors += 1
                    continue
                if "pass" not in r or "id" not in r:
                    malformed += 1
                    continue
                rows.append(r)
        return rows, errors, malformed

    ra, ea, ma = load(path_a)
    rb, eb, mb = load(path_b)
    label_a = label_a or os.path.basename(path_a).replace(".attempts.jsonl", "")
    label_b = label_b or os.path.basename(path_b).replace(".attempts.jsonl", "")
    if ma or mb:
        print("FAIL  %d rows in %s and %d in %s have no `pass`/`id`: these are "
              "not `<model>.attempts.jsonl` files" % (ma, label_a, mb, label_b))
        return 1
    ga, gb = case_groups(ra), case_groups(rb)
    if ea or eb:
        print("note: %d error rows in %s and %d in %s are excluded" %
              (ea, label_a, eb, label_b))
    only_a = sorted(set(ga) - set(gb))
    only_b = sorted(set(gb) - set(ga))
    if only_a or only_b:
        print("FAIL  the two runs do not cover the same cases: %d only in %s "
              "(%s), %d only in %s (%s)" % (
                  len(only_a), label_a, ", ".join(only_a[:3]),
                  len(only_b), label_b, ", ".join(only_b[:3])))
        return 1
    ids = sorted(ga)
    pa = sum(ga[i][0] for i in ids) / sum(ga[i][1] for i in ids)
    pb = sum(gb[i][0] for i in ids) / sum(gb[i][1] for i in ids)
    lo, hi = case_bootstrap_ci(ga, gb)
    a_better = [i for i in ids if ga[i][0] * gb[i][1] > gb[i][0] * ga[i][1]]
    b_better = [i for i in ids if gb[i][0] * ga[i][1] > ga[i][0] * gb[i][1]]
    n = len(a_better) + len(b_better)
    k = min(len(a_better), len(b_better))
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)) if n else 1.0
    seeds_a = sorted({r["seed"] for r in ra if "seed" in r})
    seeds_b = sorted({r["seed"] for r in rb if "seed" in r})
    def per_case_seeds(rows):
        out = {}
        for r in rows:
            out.setdefault(r["id"], []).append(r.get("seed"))
        return {k: sorted(v, key=lambda x: (x is not None,
                                             "" if x is None else str(x)))
                for k, v in out.items()}
    by_seeds_a, by_seeds_b = per_case_seeds(ra), per_case_seeds(rb)
    print("== %s vs %s: %d shared cases" % (label_b, label_a, len(ids)))
    print("  pass rate  %s %.3f  %s %.3f  delta %+.3f  95%% case-bootstrap CI "
          "[%+.3f, %+.3f]" % (label_a, pa, label_b, pb, pb - pa, lo, hi))
    print("  cases      %s better %d, %s better %d, tied %d  (exact sign test "
          "p=%.3f)" % (label_a, len(a_better), label_b, len(b_better),
                       len(ids) - n, p))
    if seeds_a != seeds_b:
        print("  note: different seeds (%s against %s), so hard pass is not "
              "comparable and the per-case counts are not paired by seed" %
              (seeds_a, seeds_b))
    elif by_seeds_a != by_seeds_b:
        print("  note: per-case seeds/attempt counts differ, so hard pass is not "
              "comparable and the per-case counts are not paired by seed")
    else:
        ha = sum(1 for i in ids if ga[i][0] == ga[i][1]) / len(ids)
        hb = sum(1 for i in ids if gb[i][0] == gb[i][1]) / len(ids)
        print("  hard pass  %s %.3f  %s %.3f  (same seeds, so comparable)" %
              (label_a, ha, label_b, hb))
    moved = a_better + b_better
    if moved:
        print("  cases that moved (showing %d):" % min(20, len(moved)))
        for i in moved[:20]:
            print("    %-8s %s %d/%d  %s %d/%d" %
                  (i, label_a, ga[i][0], ga[i][1], label_b, gb[i][0], gb[i][1]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--data", default=os.path.join(ROOT, "engine", "eval", "data", "ifeval.jsonl"),
                    help="case file (default: engine/eval/data/ifeval.jsonl)")
    ap.add_argument("--out", default="/tmp/eval_ifeval")
    ap.add_argument("--preset", default=None, choices=["auto"] + sorted(PRESETS),
                    help="default: the protocol row's, else auto (rwkv for an RWKV-7 "
                         "container, minimind otherwise); an explicit preset wins")
    ap.add_argument("--temp", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--repeat-penalty", type=float, default=None)
    ap.add_argument("--seeds", type=int, default=None,
                    help="default: the protocol row's, else 3")
    ap.add_argument("--gen", type=int, default=0, help="override every case's gen")
    ap.add_argument("--system", default=None,
                    help="default: the protocol row's, else 'You are a helpful "
                         "assistant.'")
    ap.add_argument("--protocol", default=None,
                    help="per-container protocol manifest (default: "
                         "engine/eval/data/protocol.json)")
    ap.add_argument("--no-protocol", action="store_true",
                    help="ignore the manifest and run this battery's defaults")
    ap.add_argument("--engine", default=os.path.join(ROOT, "engine", "engine_mm3"))
    ap.add_argument("--reuse-worker", dest="reuse_worker",
                    action="store_true", default=True,
                    help="one engine process for the whole battery (default: on; "
                         "the container is read and the programs link once instead "
                         "of per prompt)")
    ap.add_argument("--no-reuse-worker", dest="reuse_worker", action="store_false",
                    help="start one engine process per request (the old path)")
    ap.add_argument("--env", action="append", default=[], metavar="K=V")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--compare", nargs=2,
                    metavar=("A.attempts.jsonl", "B.attempts.jsonl"),
                    help="judge two runs over the same cases pairwise (case-level "
                         "bootstrap + exact sign test), no engine and no model")
    ap.add_argument("--label-a", default=None)
    ap.add_argument("--label-b", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.compare:
        return compare_attempts(args.compare[0], args.compare[1],
                                args.label_a, args.label_b)

    cases = load_jsonl(args.data, args.limit or None)
    if not cases:
        raise SystemExit("no cases in %s" % args.data)
    if args.selftest:
        return selftest(cases)
    if not args.model:
        raise SystemExit("--model NAME=PATH is required (or use --selftest)")

    overrides = {}
    for k, v in (("temp", args.temp), ("top-k", args.top_k),
                 ("top-p", args.top_p), ("repeat-penalty", args.repeat_penalty)):
        if v is not None:
            overrides[k] = v
    proto_rows = [] if args.no_protocol else load_protocol(args.protocol)
    cli_env = {}
    for kv in args.env:
        k, _, v = kv.partition("=")
        cli_env[k] = v
    os.makedirs(args.out, exist_ok=True)
    print("engine   %s" % args.engine)
    print("cases    %d from %s" % (len(cases), args.data))
    for spec in args.model:
        name, _, path = spec.partition("=")
        if not os.path.exists(path):
            raise SystemExit("no such model: %s" % path)
        # auto is per container: an RWKV-7 file gets the model card's sampling,
        # everything else keeps the minimind default the old rows were run with.
        row, pattern = protocol_for(proto_rows, path)
        env = {"KV_PACK": "16"}
        env.update(row.get("env") or {})
        env.update(cli_env)
        if_row = row.get("ifeval") or {}
        preset = args.preset or if_row.get("preset") or "auto"
        if preset == "auto":
            preset = "rwkv" if is_rwkv_container(path) else "minimind"
        if preset not in PRESETS:
            raise SystemExit("protocol row %s names preset %r, which this battery "
                             "does not have (known: %s)"
                             % (pattern, preset, ", ".join(sorted(PRESETS))))
        seeds = args.seeds if args.seeds is not None else int(if_row.get("seeds", 3))
        if args.system is not None:
            system = args.system
        elif if_row.get("system") is not None:
            system = if_row["system"]
        else:
            system = DEFAULT_SYSTEM
        sampling = dict(PRESETS[preset])
        sampling.update(overrides)
        print("%s== %s (%s)  protocol %s" %
              (NL, name, path, pattern or "none (battery defaults)"), flush=True)
        print("sampling %s  seeds %d" % (sampling, seeds), flush=True)
        out_path = os.path.join(args.out, name + ".attempts.jsonl")
        prov = provenance(args.engine, path, env, {
            "battery": "ifeval",
            "preset": preset,
            "sampling": {k: sampling[k] for k in sorted(sampling)},
            "seeds": seeds,
            "gen": args.gen,
            "system": system,
            "reuse_worker": bool(args.reuse_worker),
            "data": os.path.basename(args.data),
            "protocol_row": pattern,
        }, data_paths=[args.data],
           harness_files=[__file__,
                          os.path.join(ROOT, "engine", "eval", "evalkit.py"),
                          os.path.join(ROOT, "engine", "eval", "worker_engine.py")])
        guard_resume(os.path.join(args.out, name + ".provenance.json"), prov, name,
                     args.resume and os.path.exists(out_path))
        done = set()
        rows = []
        if args.resume and os.path.exists(out_path):
            dropped = False
            with open(out_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if ("error" in r or "pass" not in r or
                            "id" not in r or "seed" not in r):
                        dropped = True
                        continue
                    # keep the attempts so a resumed summary still covers the
                    # whole battery instead of only the new runs
                    rows.append(r)
                    done.add((r["id"], r["seed"]))
            if dropped:
                tmp = out_path + ".tmp.%d" % os.getpid()
                with open(tmp, "w", encoding="utf-8") as fh2:
                    for r in rows:
                        fh2.write(json.dumps(r, ensure_ascii=False) + NL)
                os.replace(tmp, out_path)
        if args.reuse_worker:
            eng = WorkerEngine(args.engine, path, env, system, sampling)
        else:
            eng = Engine(args.engine, path, env, system, sampling)
        try:
            with open(out_path, "a" if rows else "w", encoding="utf-8") as fh:
                for case in cases:
                    gen = args.gen or int(case.get("gen", 160))
                    for seed in range(seeds):
                        if (case["id"], seed) in done:
                            continue
                        text, err, ms = eng.chat(case["prompt"], gen, seed)
                        if text is None:
                            row = {"id": case["id"], "seed": seed, "error": err,
                                   "pass": False,
                                   "bad": [{"kind": "engine", "detail": err}]}
                        else:
                            bad = run_checks(case["checks"], text)
                            row = {"id": case["id"], "seed": seed, "text": text,
                                   "pass": not bad, "bad": bad,
                                   "ms": round(ms, 1), "lang": case.get("lang", "en")}
                        rows.append(row)
                        fh.write(json.dumps(row, ensure_ascii=False) + NL)
                        fh.flush()
                        if not args.quiet:
                            ok = sum(1 for r in rows
                                     if "error" not in r and r["pass"])
                            good_n = sum(1 for r in rows if "error" not in r)
                            print("  [%3d] %-10s seed %d  %s  pass %.2f %5.0f ms" %
                                  (len(rows), case["id"], seed,
                                   "OK" if row["pass"] else
                                   ("ERR" if "error" in row else "FAIL"),
                                   (ok / good_n) if good_n else 0.0,
                                   row.get("ms", 0)), flush=True)
        finally:
            eng.close()
        s = summarize(rows)
        s["model"] = name
        s["provenance"] = prov
        with open(os.path.join(args.out, name + ".summary.json"), "w") as fh2:
            json.dump(s, fh2, ensure_ascii=False, indent=1)
        print("  cases %d  attempts %d  pass %.3f  95%% CI [%.3f, %.3f]  "
              "hard-pass %.3f  seeds %s" %
              (s["cases"], s["attempts"], s["pass_rate"], s["pass_ci95"][0],
               s["pass_ci95"][1], s["hard_pass"], s["seeds"]))
        if s["errors"]:
            print("  engine errors: %d (excluded from pass rate; resume retries them)"
                  % s["errors"])
        if s["by_kind"]:
            print("  failed checks: %s" % "  ".join(
                "%s %d" % (k, v) for k, v in sorted(s["by_kind"].items())))
        if s.get("by_lang"):
            print("  by lang: %s" % "  ".join("%s %.3f" % (k, v)
                                              for k, v in sorted(s["by_lang"].items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
