#!/usr/bin/env python3
"""Translation quality for the tiny models, with chrF instead of impressions.

Why this exists
---------------
The chat comparison of 2026-11-12 judged translation by reading one sampled
reply to "把'今天天气很好'翻译成英文".  One sentence, one seed, no reference:
that cannot separate "the model translates" from "the model finished the
sentence".  This battery runs a fixed bilingual corpus in both directions,
greedy (translation is a deterministic task, and the earlier session learned
that sampling noise on a 64M model swamps the signal), and scores each output
against a reference with chrF, the character n-gram F-score that is
tokenizer-free and therefore comparable between a Chinese and an English
reference.

A case is one JSON object per line:

    {"id": "zh-en-01", "src_lang": "zh", "tgt_lang": "en",
     "category": "daily", "source": "今天天气很好。",
     "reference": "The weather is nice today."}

Both directions use the same Chinese instruction (\u201c...\u53ea\u8f93\u51fa\u8bd1\u6587\u3002\u201d) for the
reason the multiple-choice battery documents: the MiniMind pair ignores English
formatting instructions, and a per-language instruction would measure that
preference rather than translation.

Decoding is per container (--preset auto): greedy for the transformers, the
RWKV-7 model card's recommended sampling (temp 1.0 / top_p 0.3 /
repetition_penalty 1.2, see evalkit.RWKV_SAMPLING) for RWKV -- the same
protocol eval_ifeval scores it with.

Metrics
-------
* chrF -- character n-gram F-score, n = 1..6, beta = 2 (recall-weighted), mean
  over sentences; whitespace removed, as sacrebleu's default chrF does.  A
  reference-free copy of the source scores ~0.3-0.5 here, so read the number
  next to the "leak" column rather than alone.
* exact -- the output equals the reference after whitespace folding.
* chrf_ci95 -- 95% moving-item bootstrap interval over the per-sentence chrF
  scores, so a 30-sentence mean carries its own uncertainty.
* len -- mean output length over reference length (collapse shows as ~0.2, a
  stuck decoder as >2).
* tgt / leak -- fraction of the output's non-space characters that are in the
  *target* / *source* script (CJK for zh, ASCII letters for en).  A model that
  repeats the source instead of translating shows leak ~1.0.
* empty -- fraction of outputs with no content at all.

Usage
-----
    python3 engine/eval/eval_translate.py \
        --model minimind3-q8=models/minimind3/minimind3.q8.mmcf \
        --model minimind3-moe-q8=models/minimind3-moe/minimind3-moe.q8.mmcf \
        --model lfm2.5-qad-q4=models/lfm2.5-230m/qad/lfm2.5.qad.q4.mmcf \
        --data engine/eval/data/translate.jsonl --out /tmp/eval_translate

The per-item dump keeps every hypothesis next to its reference, so a chrF that
looks wrong can be read rather than argued about.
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
                     is_rwkv_container, protocol_for, provenance,
                     percentile, RWKV_SAMPLING)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NL = chr(10)
DEFAULT_SYSTEM = "You are a helpful assistant."
CJK_RE = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def render(item, style="zh_instr"):
    if style == "tag":
        tag = "<2en>" if item["tgt_lang"] == "en" else "<2zh>"
        return tag + item["source"]
    lang = "英文" if item["tgt_lang"] == "en" else "中文"
    return ("把下面这句话翻译成" + lang + "，只输出译文。" + NL + item["source"])


def norm(text):
    return re.sub(r"\s+", "", text)


def chrf(hyp, ref, max_n=6, beta=2.0):
    """chrF: averaged char n-gram precision/recall, then F_beta.

    sacrebleu's default (`eps_smoothing=False`) averages precision and recall
    over the *effective* orders -- the ones where both the hypothesis and the
    reference have at least one n-gram -- and only then combines them into one F
    score (`sacrebleu/metrics/chrf.py`, `_compute_f_score`).  Dividing by `max_n`
    instead counts an order neither side can produce as a zero, which caps a
    short exact match: `chrf("abc", "abc")` is 0.5 there, 1.0 here.  Doing it
    per n and averaging F instead is a third, slightly higher number.
    """
    hyp, ref = norm(hyp), norm(ref)
    if not hyp or not ref:
        return 0.0
    prec_sum = rec_sum = 0.0
    effective = 0
    for n in range(1, max_n + 1):
        h = [hyp[i:i + n] for i in range(max(0, len(hyp) - n + 1))]
        r = [ref[i:i + n] for i in range(max(0, len(ref) - n + 1))]
        if not h or not r:
            continue
        hr = {}
        for g in r:
            hr[g] = hr.get(g, 0) + 1
        match = 0
        for g in h:
            if hr.get(g, 0) > 0:
                hr[g] -= 1
                match += 1
        prec_sum += match / len(h)
        rec_sum += match / len(r)
        effective += 1
    if not effective:
        return 0.0
    prec = prec_sum / effective
    rec = rec_sum / effective
    if prec + rec == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * prec * rec / (b2 * prec + rec)


def scripts(text, lang):
    """(target-script chars, source-script chars) over the non-space chars."""
    body = norm(text)
    if not body:
        return 0, 0, 0
    if lang == "zh":
        tgt = len(CJK_RE.findall(body))
        src = sum(1 for c in body if c.isascii() and c.isalpha())
    else:
        tgt = sum(1 for c in body if c.isascii() and c.isalpha())
        src = len(CJK_RE.findall(body))
    return tgt, src, len(body)


def score(item, hyp):
    ref = item["reference"]
    tgt, src, n = scripts(hyp, item["tgt_lang"])
    return {
        "id": item["id"],
        "src_lang": item["src_lang"],
        "tgt_lang": item["tgt_lang"],
        "category": item.get("category", "?"),
        "hyp": hyp,
        "ref": ref,
        "chrf": round(chrf(hyp, ref), 4),
        "exact": norm(hyp) == norm(ref),
        "len_ratio": round(len(norm(hyp)) / max(1, len(norm(ref))), 3),
        "tgt_ratio": round(tgt / n, 3) if n else 0.0,
        "leak_ratio": round(src / n, 3) if n else 0.0,
        "empty": not hyp.strip(),
    }


def summarize(name, rows):
    good = [r for r in rows if "error" not in r]
    s = {"model": name, "n": len(good), "errors": len(rows) - len(good)}
    if not good:
        s.update({
            "chrf": 0.0, "exact": 0.0, "len": 0.0, "tgt": 0.0, "leak": 0.0,
            "empty": 0.0, "usable": 0, "half_right": 0, "copies_source": 0,
            "chrf_ci95": [0.0, 0.0], "ms": 0.0,
            "by": {"src_lang": {}, "category": {}},
        })
        return s
    vals = [r["chrf"] for r in good]
    s["chrf"] = sum(vals) / len(vals)
    s["chrf_ci95"] = list(bootstrap_ci(vals))
    s["exact"] = sum(1 for r in good if r["exact"]) / len(good)
    s["len"] = sum(r["len_ratio"] for r in good) / len(good)
    s["tgt"] = sum(r["tgt_ratio"] for r in good) / len(good)
    s["leak"] = sum(r["leak_ratio"] for r in good) / len(good)
    s["empty"] = sum(1 for r in good if r["empty"]) / len(good)
    # The counts the results table quotes, so they come from the same rows and
    # not from a side script: chrF >= 0.5 is usable, >= 0.3 half-right, and an
    # output that is more than half source script copied the source.
    s["usable"] = sum(1 for r in good if r["chrf"] >= 0.5)
    s["half_right"] = sum(1 for r in good if r["chrf"] >= 0.3)
    s["copies_source"] = sum(1 for r in good if r["leak_ratio"] > 0.5)
    s["ms"] = sum(r.get("ms", 0) for r in good) / len(good)
    by = {}
    for key in ("src_lang", "category"):
        d = {}
        for r in good:
            d.setdefault(r[key], []).append(r["chrf"])
        by[key] = {k: (sum(v) / len(v), len(v)) for k, v in sorted(d.items())}
    s["by"] = by
    return s


def bootstrap_ci(vals, n_boot=2000, seed=42):
    """95% bootstrap CI for the mean of item-level scores."""
    if not vals:
        return (0.0, 0.0)
    n = len(vals)
    rng = random.Random(seed)
    means = sorted(
        sum(vals[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    )
    return (percentile(means, 0.025), percentile(means, 0.975))


def load_item_rows(path):
    rows = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and "id" in r:
                rows[r["id"]] = r
    return rows


def compare_items(path_a, path_b, label_a=None, label_b=None):
    """Two `<model>.items.jsonl` runs judged on the same translation items."""
    a = load_item_rows(path_a)
    b = load_item_rows(path_b)
    label_a = label_a or os.path.basename(path_a).replace(".items.jsonl", "")
    label_b = label_b or os.path.basename(path_b).replace(".items.jsonl", "")
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    if only_a or only_b:
        print("FAIL  the two runs do not cover the same items: %d only in %s "
              "(%s), %d only in %s (%s)" % (
                  len(only_a), label_a, ", ".join(only_a[:3]),
                  len(only_b), label_b, ", ".join(only_b[:3])))
        return 1
    ids = sorted(a)
    ref_moved = [i for i in ids
                 if "error" not in a[i] and "error" not in b[i]
                 and a[i].get("ref") != b[i].get("ref")]
    if ref_moved:
        print("FAIL  the two runs disagree on the reference of %d items (%s): "
              "they are not the same case file" % (len(ref_moved),
                                                    ", ".join(ref_moved[:3])))
        return 1
    paired = [i for i in ids if "error" not in a[i] and "error" not in b[i]]
    skipped = len(ids) - len(paired)
    if not paired:
        print("FAIL  no non-error items shared by %s and %s" % (label_a, label_b))
        return 1
    va = [a[i]["chrf"] for i in paired]
    vb = [b[i]["chrf"] for i in paired]
    delta = [y - x for x, y in zip(va, vb)]
    lo, hi = bootstrap_ci(delta, seed=43)
    ma, mb = sum(va) / len(va), sum(vb) / len(vb)
    wins = sum(1 for d in delta if d > 0)
    losses = sum(1 for d in delta if d < 0)
    print("== %s vs %s: %d shared items (%d skipped by engine errors)"
          % (label_b, label_a, len(paired), skipped))
    print("  chrF %s %.3f  %s %.3f  delta %+.3f  95%% CI [%+.3f, %+.3f]  "
          "improved %d / worse %d / tied %d" % (
              label_a, ma, label_b, mb, mb - ma, lo, hi,
              wins, losses, len(paired) - wins - losses))
    moved = sorted(paired, key=lambda i: -abs(b[i]["chrf"] - a[i]["chrf"]))
    shown = [i for i in moved if abs(b[i]["chrf"] - a[i]["chrf"]) > 1e-9][:10]
    if shown:
        print("  largest changes:")
        for i in shown:
            print("    %-9s %s %.3f -> %s %.3f" % (
                i, label_a, a[i]["chrf"], label_b, b[i]["chrf"]))
    else:
        print("  no item-level chrF change")
    return 0


def selftest(items):
    """No model: the metric's own identities and the corpus contract.

    The metric half pins what the docstring claims -- an exact match is 1.0
    whatever its length, the documented human paraphrase is 0.6507, an empty or
    disjoint pair is 0.0, and a hypothesis shorter than the max order is scored
    over the orders it can produce (0.437262 for "abc" against "abcdef", where
    dividing by the order would have read 0.2187).  The corpus half pins the
    contract the protocol depends on: every sentence exists in both directions
    and each direction's reference is the other direction's source, so a
    half-edited pair cannot score one direction against nothing.
    """
    bad = []
    checks = [
        ("an exact match shorter than the max order is not 1.0",
         abs(chrf("abc", "abc") - 1.0) < 1e-12, chrf("abc", "abc")),
        ("an exact match at the max order is not 1.0",
         abs(chrf("abcdef", "abcdef") - 1.0) < 1e-12, chrf("abcdef", "abcdef")),
        ("the documented human paraphrase moved",
         abs(chrf("The weather is lovely today.",
                  "The weather is nice today.") - 0.6507) < 5e-4,
         chrf("The weather is lovely today.", "The weather is nice today.")),
        ("an empty hypothesis is not 0.0", chrf("", "abc") == 0.0, chrf("", "abc")),
        ("an empty reference is not 0.0", chrf("abc", "") == 0.0, chrf("abc", "")),
        ("two disjoint scripts are not 0.0",
         chrf("今天天气很好。", "The weather is nice today.") == 0.0,
         chrf("今天天气很好。", "The weather is nice today.")),
        ("a short hypothesis is not scored over its effective orders",
         abs(chrf("abc", "abcdef") - 0.437262) < 1e-6, chrf("abc", "abcdef")),
    ]
    for what, ok, got in checks:
        if not ok:
            bad.append("%s (got %.6f)" % (what, got))
    lo, hi = bootstrap_ci([0.0] * 10 + [1.0] * 10, n_boot=200, seed=1)
    if not (lo <= 0.5 <= hi):
        bad.append("item bootstrap CI does not contain the mean: (%.3f, %.3f)"
                   % (lo, hi))

    by_id = {}
    for it in items:
        if it["id"] in by_id:
            bad.append("duplicate id %s" % it["id"])
        by_id[it["id"]] = it
    for it in items:
        if it["src_lang"] == it["tgt_lang"]:
            bad.append("%s translates %s to itself" % (it["id"], it["src_lang"]))
        for key in ("source", "reference"):
            if not str(it.get(key, "")).strip():
                bad.append("%s has an empty %s" % (it["id"], key))
        parts = it["id"].split("-")
        if len(parts) < 3:
            bad.append("%s: an id is <src>-<tgt>-<n>" % it["id"])
            continue
        rev = "-".join([parts[1], parts[0]] + parts[2:])
        other = by_id.get(rev)
        if other is None:
            bad.append("%s has no reverse direction %s" % (it["id"], rev))
            continue
        if other["source"] != it["reference"] or other["reference"] != it["source"]:
            bad.append("%s and %s are not each other's source and reference"
                       % (it["id"], rev))
    for line in bad:
        print("FAIL  %s" % line)
    print("selftest: %d items, %d metric checks, %d problems" %
          (len(items), len(checks), len(bad)))
    return 1 if bad else 0


def sampling_overrides(args):
    """The explicit CLI sampling override, or None when no flag was passed."""
    out = {}
    for key, value in (("temp", args.temp), ("top-k", args.top_k),
                       ("top-p", args.top_p),
                       ("repeat-penalty", args.repeat_penalty)):
        if value is not None:
            out[key] = value
    return out or None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--data", default=os.path.join(ROOT, "engine", "eval",
                                                   "data", "translate.jsonl"))
    ap.add_argument("--out", default="/tmp/eval_translate")
    ap.add_argument("--gen", type=int, default=96)
    ap.add_argument("--preset", default=None, choices=["auto", "greedy", "rwkv"],
                    help="auto: greedy for the transformer containers (the "
                         "historical protocol), the RWKV-7 model card's sampling "
                         "(evalkit.RWKV_SAMPLING) for an RWKV container; explicit "
                         "--temp/--top-p/... still override for sensitivity runs")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--system", default=None,
                    help="default: the protocol row's, else 'You are a helpful "
                         "assistant.'")
    ap.add_argument("--prompt-style", default=None, choices=["zh_instr", "tag"],
                    help="zh_instr: Chinese translation instruction (default); "
                         "tag: <2en>/<2zh> prefix for dedicated MT models")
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
    ap.add_argument("--temp", type=float, default=None,
                    help="sample instead of greedy (sensitivity run)")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--repeat-penalty", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--selftest", action="store_true",
                    help="check the metric and the case file (no engine, no model)")
    ap.add_argument("--compare", nargs=2, metavar=("A.items.jsonl", "B.items.jsonl"),
                    help="judge two runs pairwise on the same items")
    ap.add_argument("--label-a", default=None)
    ap.add_argument("--label-b", default=None)
    args = ap.parse_args(argv)
    if args.compare:
        return compare_items(args.compare[0], args.compare[1],
                             args.label_a, args.label_b)
    overrides = sampling_overrides(args)

    # A selftest is about the whole file: `--limit` must not hide a broken pair.
    items = load_jsonl(args.data, None if args.selftest else (args.limit or None))
    if not items:
        raise SystemExit("no items in %s" % args.data)
    if args.selftest:
        return selftest(items)
    if not args.model:
        raise SystemExit("--model NAME=PATH is required (or use --selftest)")
    proto_rows = [] if args.no_protocol else load_protocol(args.protocol)
    cli_env = {}
    for kv in args.env:
        k, _, v = kv.partition("=")
        cli_env[k] = v
    os.makedirs(args.out, exist_ok=True)
    print("engine  %s" % args.engine)
    print("items   %d from %s" % (len(items), args.data))
    summaries = []
    for spec in args.model:
        name, _, path = spec.partition("=")
        if not path or not os.path.exists(path):
            raise SystemExit("no such model: %r" % spec)
        # Per container: the transformer rows stay greedy (translation is a
        # deterministic task for them and the 2026-11-12 table was run that
        # way); RWKV-7 is scored with its model card's recommended sampling,
        # the same preset eval_ifeval uses -- greedy is not its protocol.
        row, pattern = protocol_for(proto_rows, path)
        env = {"KV_PACK": "16"}
        env.update(row.get("env") or {})
        env.update(cli_env)
        tr_row = row.get("translate") or {}
        preset = args.preset or tr_row.get("preset") or "auto"
        if preset not in ("auto", "greedy", "rwkv"):
            raise SystemExit("protocol row %s names preset %r, which this battery "
                             "does not have (known: auto, greedy, rwkv)"
                             % (pattern, preset))
        if args.system is not None:
            system = args.system
        elif tr_row.get("system") is not None:
            system = tr_row["system"]
        else:
            system = DEFAULT_SYSTEM
        prompt_style = args.prompt_style or tr_row.get("prompt_style") or "zh_instr"
        if prompt_style not in ("zh_instr", "tag"):
            raise SystemExit("protocol row %s names prompt_style %r (known: zh_instr, tag)"
                             % (pattern, prompt_style))
        if overrides is not None:
            sampling = dict(overrides)
        elif preset == "rwkv" or (preset == "auto" and is_rwkv_container(path)):
            sampling = dict(RWKV_SAMPLING)
        else:
            sampling = {"greedy": 1}
        print("%s== %s (%s)  protocol %s" %
              (NL, name, path, pattern or "none (battery defaults)"), flush=True)
        print("sampling %s  seed %d  prompt_style %s" % (sampling, args.seed, prompt_style), flush=True)
        out_path = os.path.join(args.out, name + ".items.jsonl")
        prov = provenance(args.engine, path, env, {
            "battery": "translate",
            "preset": preset,
            "sampling": {k: sampling[k] for k in sorted(sampling)},
            "gen": args.gen,
            "seed": args.seed,
            "system": system,
            "prompt_style": prompt_style,
            "reuse_worker": bool(args.reuse_worker),
            "data": os.path.basename(args.data),
            "protocol_row": pattern,
        }, data_paths=[args.data],
           harness_files=[__file__,
                          os.path.join(ROOT, "engine", "eval", "evalkit.py"),
                          os.path.join(ROOT, "engine", "eval", "worker_engine.py")])
        guard_resume(os.path.join(args.out, name + ".provenance.json"), prov, name,
                     args.resume and os.path.exists(out_path))
        done = {}
        if args.resume and os.path.exists(out_path):
            dropped = False
            with open(out_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if "error" in r or "id" not in r:
                        dropped = True
                        continue
                    done[r["id"]] = r
            if dropped:
                tmp = out_path + ".tmp.%d" % os.getpid()
                with open(tmp, "w", encoding="utf-8") as fh2:
                    for r in done.values():
                        fh2.write(json.dumps(r, ensure_ascii=False) + NL)
                os.replace(tmp, out_path)
        rows = list(done.values())
        if args.reuse_worker:
            eng = WorkerEngine(args.engine, path, env, system, sampling)
        else:
            eng = Engine(args.engine, path, env, system, sampling)
        try:
            with open(out_path, "a" if rows else "w", encoding="utf-8") as fh:
                for it in items:
                    if it["id"] in done:
                        continue
                    hyp, err, ms = eng.chat(render(it, prompt_style), args.gen, args.seed)
                    if hyp is None:
                        row = {"id": it["id"], "error": err}
                    else:
                        row = score(it, hyp)
                        row["ms"] = round(ms, 1)
                    rows.append(row)
                    fh.write(json.dumps(row, ensure_ascii=False) + NL)
                    fh.flush()
                    if not args.quiet:
                        print("  [%2d/%2d] %-9s chrf %.3f %s" %
                              (len(rows), len(items), it["id"],
                               row.get("chrf", 0),
                               "OK" if row.get("chrf", 0) > 0 else "  "),
                              flush=True)
        finally:
            eng.close()
        s = summarize(name, rows)
        s["provenance"] = prov
        with open(os.path.join(args.out, name + ".summary.json"), "w") as fh2:
            json.dump(s, fh2, ensure_ascii=False, indent=1)
        summaries.append(s)
        print("  chrF %.3f [%.3f, %.3f]  exact %.3f  len %.2f  tgt %.2f  "
              "leak %.2f  %.0f ms" %
              (s["chrf"], s["chrf_ci95"][0], s["chrf_ci95"][1],
               s["exact"], s["len"], s["tgt"], s["leak"], s["ms"]))
        print("  by direction: %s" % "  ".join(
            "%s %.3f(%d)" % (k, v[0], v[1]) for k, v in s["by"]["src_lang"].items()))
        print("  usable %d/%d  half-right %d/%d  copies source %d/%d" %
              (s["usable"], s["n"], s["half_right"], s["n"],
               s["copies_source"], s["n"]))
        if s["errors"]:
            print("  engine errors: %d (excluded from chrF; resume retries them)"
                  % s["errors"])
    print("%s%-18s %4s %6s %6s %6s %6s %6s %7s" %
          (NL, "model", "n", "chrF", "exact", "len", "tgt", "leak", "ms"))
    for s in summaries:
        print("%-18s %4d %6.3f %6.3f %6.2f %6.2f %6.2f %7.0f" %
              (s["model"], s["n"], s["chrf"], s["exact"], s["len"],
               s["tgt"], s["leak"], s["ms"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
