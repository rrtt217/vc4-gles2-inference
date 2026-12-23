#!/usr/bin/env python3
"""Multiple-choice accuracy for the tiny models, scored from LOGITS_OUT.

Why this exists
---------------
The 64M-230M models cannot be judged by reading one greedy reply: the reply is
chaotic, the sampler dominates it, and 80 tokens of one sample say nothing about
whether the model *knows* an answer.  A multiple-choice question scored by the
probability of the option letter is deterministic (no sampler), cheap (one
engine run per item: prefill plus --gen 0) and gives a number a human can
re-derive: the logits of "A"/"B"/"C"/"D" at the answer position.

The letter ids are not hard-coded.  They are read out of the model's own
tokenizer with the engine's TOKENS_OUT: encode "<question>...答案：" and
"<question>...答案：A", the first id after the common prefix is the token the
model would emit for "A" at that position.  A tokenizer that splits a letter
into more than one token is refused rather than scored wrongly.

Scoring
-------
* acc      -- argmax over the four letter logits (the headline number).
* acc_cal  -- the same after subtracting the logits the same prompt suffix
              produces with *no* question ("答案：" alone): the classic
              domain-contextual calibration, which removes the letter prior.
              A model that always answers "A" scores 0.25 here, not 0.95.
* fmt      -- fraction of items whose full-vocabulary argmax *is* one of the
              four letters, i.e. whether the model is even answering in the
              asked format (a low value means the accuracy is measuring the
              model's instruction following, not its knowledge).
* p_gold   -- mean probability the model puts on the correct letter.

Usage
-----
    python3 engine/eval/bench_mc.py \
        --model minimind3-q8=models/minimind3/minimind3.q8.mmcf \
        --model moe-q8=models/minimind3-moe/minimind3-moe.q8.mmcf \
        --model lfm-qad-q4=models/lfm2.5-230m/qad/lfm2.5.qad.q4.mmcf \
        --data engine/eval/data/mc_zh.jsonl \
        --data engine/eval/data/mc_en.jsonl \
        --out /tmp/bench_mc

The per-item dump (<out>/<model>.items.jsonl) keeps the raw probabilities *and*
the full-vocabulary top ids, so a surprising number -- including a low `fmt`,
which is a boolean and says nothing about what the model wanted to say -- can be
re-checked without re-running the GPU.  --resume appends to it and skips items
already there, which is what a long battery interrupted by the harness timeout
needs.
"""
import argparse
import heapq
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
from evalkit import (Engine, container_seq, file_record, file_sha256,
                     guard_resume, load_protocol, protocol_for, provenance,
                     read_floats, read_ints, wilson_ci)  # the one engine client
from worker_engine import WorkerEngine

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LETTERS = "ABCD"
NL = chr(10)

# The rendering is a contract with the dataset files: an item carries a "lang"
# and the renderer follows from it.  The answer *instruction* is the Chinese one
# in both languages, and that is a measurement, not an oversight: with
# "Answer with the option letter only." the MiniMind pair answers English items
# with prose ("Based on...", "The question is...") under greedy decode, while
# the same question behind the Chinese instruction gets a letter from all three
# models (2026-11-12; three English phrasings tried, none worked).  A
# per-language instruction would have measured instruction-language preference
# instead of knowledge; the report's "fmt" column still shows how often the
# reply's first token is a letter.
DEFAULT_SYSTEM = "You are a helpful assistant."
SUFFIX = NL + "只回答选项字母。" + NL + "答案："
EN_PREFIX = "Question: "
DEFAULT_DATA = [os.path.join(ROOT, "engine", "eval", "data", "mc_zh.jsonl"),
                os.path.join(ROOT, "engine", "eval", "data", "mc_en.jsonl")]

# `--mode cloze`: the option's own likelihood instead of a letter.  The stems are
# language-matched and un-templated -- the base-model protocol small models are
# normally scored with -- because the letter protocol measures whether the model
# can bind an option row to a letter at all, which is a different skill from
# knowing the answer.
CLOZE_STEM = {"en": ("Question: ", NL + "Answer:"), "zh": ("", NL + "答案：")}
CLOZE_JOIN = {"en": " ", "zh": ""}
CLOZE_FREE = {"en": "Answer:", "zh": "答案："}
# The content-free filler of the calibration baseline, per prompt language.
CONTENT_FREE = {"en": "N/A", "zh": "无"}


def render(item):
    body = NL.join("%s. %s" % (L, o) for L, o in zip(LETTERS, item["options"]))
    if item.get("lang", "en") == "zh":
        return item["question"] + NL + body + SUFFIX
    return EN_PREFIX + item["question"] + NL + body + SUFFIX


def content_free(item=None):
    """The calibration baseline: the same rendering with no question in it.

    Contextual calibration subtracts the letter logits of a content-free input
    that keeps everything else the prompt has -- the four option slots included.
    A baseline with no slots measures the prior of a model that was never shown
    options, which is a different distribution, and subtracting it
    over-corrects.  The slots are filled with the same filler, so the only thing
    left to tell the letters apart is the prior itself.
    """
    lang = (item or {}).get("lang", "zh")
    filler = CONTENT_FREE.get(lang, CONTENT_FREE["zh"])
    return render({"lang": lang, "question": filler,
                   "options": [filler] * len(LETTERS), "answer": 0})


def render_shot(item):
    """A demonstration: the item's own prompt with its answer letter appended."""
    return render(item) + LETTERS[int(item["answer"])]


def shot_block(items, lang, n, skip_id=None):
    """The fixed exemplar prefix for `lang`: the first `n` items, never the item
    being scored.  Deterministic, so a re-run reproduces the same prompts."""
    picked = [it for it in items
              if it.get("lang", "en") == lang and it["id"] != skip_id][:n]
    return NL.join(render_shot(it) for it in picked)


def argmax(xs):
    best, bi = -1e30, 0
    for i, v in enumerate(xs):
        if v > best:
            best, bi = v, i
    return bi


def softmax(vals):
    m = max(vals)
    e = [math.exp(v - m) for v in vals]
    s = sum(e)
    return [x / s for x in e]


PROBE_ITEM = {"question": "1+1\u7b49\u4e8e\u51e0\uff1f",
              "options": ["1", "2", "3", "4"], "lang": "zh", "answer": 1}
# A separator that does not merge into the letter under byte-level BPE.  The
# full-width colon is the zh answer suffix; a newline is the safe fallback (it
# is also what the chat template puts in front of the reply).
PROBE_SEPARATORS = ["\uff1a", chr(10)]
# Reported as <model>.letters.json, one id per letter; the four ids are all the
# scorer needs, and they do not depend on the question or on the language.
def probe_letter_ids(engine, base_item=None):
    """The id each option letter has *at the answer position*.

    The engine renders "<user text><template><assistant marker>" and the letter
    is appended inside the user text: the tokens differ from the base prompt
    exactly in the trailing letter, so the first differing id is that letter.
    A tokenizer that merges the separator with the letter makes the splice
    visible (it is not one id), so another separator is tried before failing.
    """
    item = base_item or PROBE_ITEM
    base_prompt = render(item)
    last_err = ""
    for sep in PROBE_SEPARATORS:
        base = base_prompt + sep
        _, base_ids, err, _, rc = engine.run(base, want_logits=False)
        if not base_ids:
            last_err = "tokenizer probe failed (rc %s): %s" % (rc, err[-300:])
            continue
        ids, ok = {}, True
        for L in LETTERS:
            _, tok, err, _, rc = engine.run(base + L, want_logits=False)
            if not tok:
                last_err = "tokenizer probe failed for %r (rc %s): %s" % (
                    L, rc, err[-300:])
                ok = False
                break
            n = 0
            while n < min(len(base_ids), len(tok)) and base_ids[n] == tok[n]:
                n += 1
            # The letter lands *inside* the user text, so it is inserted before
            # the template's remaining markers: the appended list must be the
            # base list with exactly one id spliced in at n.
            if not (len(tok) == len(base_ids) + 1 and tok[n + 1:] == base_ids[n:]):
                last_err = ("letter %r is not one token after separator %r "
                            "(common prefix %d, base %d ids, appended %d ids)"
                            % (L, sep, n, len(base_ids), len(tok)))
                ok = False
                break
            if tok[n] in ids.values():
                last_err = "letters A-D map to a duplicated id %d" % tok[n]
                ok = False
                break
            ids[L] = tok[n]
        if ok:
            return ids
    raise SystemExit("cannot find the option-letter token ids: %s" % last_err)


def load_items(paths, limit=None):
    items = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("//"):
                    continue
                items.append(json.loads(line))
    return items[:limit] if limit else items


def load_done(path):
    done = {}
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "error" not in r:
                    done[r["id"]] = r
    return done


def load_letters_cache(path, model_path):
    """Cached letter ids only when they belong to this exact container file."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        model = doc.get("model") or {}
        letters = doc.get("letters")
        if (doc.get("version") != 1 or
                model.get("sha256") != file_sha256(model_path) or
                not isinstance(letters, dict) or
                sorted(letters) != list(LETTERS) or
                len({str(letters[L]) for L in LETTERS}) != 4):
            return None
        return {L: int(letters[L]) for L in LETTERS}
    except (OSError, ValueError, TypeError):
        return None


def save_letters_cache(path, model_path, letter_ids):
    doc = {"version": 1, "model": file_record(model_path),
           "letters": {L: int(letter_ids[L]) for L in LETTERS}}
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, sort_keys=True)
    os.replace(tmp, path)


def cloze_stem(item):
    lang = item.get("lang", "en")
    prefix, marker = CLOZE_STEM.get(lang, CLOZE_STEM["en"])
    return prefix + item["question"] + marker


def cloze_text(item, option):
    lang = item.get("lang", "en")
    return cloze_stem(item) + CLOZE_JOIN.get(lang, " ") + option


def score_text(engine, text):
    """(rows, err): the engine's own `--ppl` dump for `text`."""
    fd, path = tempfile.mkstemp(prefix="cloze_", suffix=".txt")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    try:
        rows, err, ms, rc = engine.ppl(path, path + ".dump")
    finally:
        if os.path.exists(path):
            os.remove(path)
    if not rows:
        return None, "rc %s: %s" % (rc, err.strip()[-200:])
    return rows, ""


def score_cloze(engine, item, seq, pmi=False):
    """One item: the four option likelihoods, and what they predict.

    logP(option | stem) is the total NLL of `stem+option` minus that of `stem`
    alone, both scored by the engine's `--ppl` path with the same BOS, so it is
    the conditional the metric is defined on and not a second scorer.  The
    subtraction assumes the stem tokenises as a prefix of the longer text;
    `boundary` counts the options where it does not, and `windowed` marks an item
    whose text did not fit the container's own window, which is not the same
    measurement and is left out of the rates.
    """
    t0 = time.time()
    base, err = score_text(engine, cloze_stem(item))
    if base is None:
        return {"id": item["id"], "error": err}
    base_nll = sum(r[2] for r in base)
    base_toks = [(r[0], r[1]) for r in base]
    windowed = bool(seq) and len(base) + 1 > seq
    ll, nbytes, boundary = [], [], 0
    for opt in item["options"]:
        rows, err = score_text(engine, cloze_text(item, opt))
        if rows is None:
            return {"id": item["id"], "error": err}
        if [(r[0], r[1]) for r in rows][:len(base_toks)] != base_toks:
            boundary += 1
        if seq and len(rows) + 1 > seq:
            windowed = True
        ll.append(-(sum(r[2] for r in rows) - base_nll))
        nbytes.append(len(opt.encode("utf-8")))
    gold = int(item["answer"])
    row = {
        "id": item["id"],
        "lang": item.get("lang", "en"),
        "category": item.get("category", "?"),
        "difficulty": item.get("difficulty", "?"),
        "gold": gold,
        "ll": [round(x, 4) for x in ll],
        "nbytes": nbytes,
        "pred_raw": argmax(ll),
        "correct_raw": argmax(ll) == gold,
        "pred_norm": argmax([l / max(1, n) for l, n in zip(ll, nbytes)]),
        "boundary": boundary,
        "windowed": windowed,
        "ms": round((time.time() - t0) * 1000.0, 1),
    }
    row["correct_norm"] = row["pred_norm"] == gold
    if pmi:
        lang = item.get("lang", "en")
        free = CLOZE_FREE.get(lang, CLOZE_FREE["en"])
        join = CLOZE_JOIN.get(lang, " ")
        fbase, err = score_text(engine, free)
        if fbase is None:
            return {"id": item["id"], "error": err}
        fbase_nll = sum(r[2] for r in fbase)
        ll_free = []
        for opt in item["options"]:
            rows, err = score_text(engine, free + join + opt)
            if rows is None:
                return {"id": item["id"], "error": err}
            ll_free.append(-(sum(r[2] for r in rows) - fbase_nll))
        row["ll_free"] = [round(x, 4) for x in ll_free]
        row["pred_pmi"] = argmax([a - b for a, b in zip(ll, ll_free)])
        row["correct_pmi"] = row["pred_pmi"] == gold
    return row


def summarize_cloze(name, rows):
    """Rates over the items that were measured as the metric defines them."""
    scored = [r for r in rows if "error" not in r and not r.get("windowed")]
    boundary_items = sum(1 for r in scored if r.get("boundary", 0) > 0)
    good = [r for r in scored if r.get("boundary", 0) == 0]
    s = {"model": name, "n": len(good),
         "errors": sum(1 for r in rows if "error" in r),
         "windowed": sum(1 for r in rows if r.get("windowed")),
         "boundary_items": boundary_items,
         "boundary_options": sum(r.get("boundary", 0) for r in scored)}
    if not good:
        return s
    for k in ("raw", "norm", "pmi"):
        col = "correct_" + k
        if all(col in r for r in good):
            wins = sum(1 for r in good if r[col])
            s["acc_" + k] = wins / len(good)
            s["acc_" + k + "_ci95"] = list(wilson_ci(wins, len(good)))
    by = {}
    for key in ("lang", "category", "difficulty"):
        d = {}
        for r in good:
            a = d.setdefault(r[key], [0, 0])
            a[0] += 1
            a[1] += 1 if r["correct_norm"] else 0
        by[key] = {k: (v[1] / v[0], v[0]) for k, v in sorted(d.items())}
    s["by_norm"] = by
    return s


def run_cloze(args, models, items, cli_env, proto_rows):
    os.makedirs(args.out, exist_ok=True)
    summaries = []
    for name, path in models:
        row, pattern = protocol_for(proto_rows, path)
        env = {"KV_PACK": "16"}
        env.update(row.get("env") or {})
        env.update(cli_env)
        seq = container_seq(path)
        if seq is None:
            print("  %s: the container declares no sequence length; a windowed "
                  "item cannot be detected" % name)
        if args.reuse_worker:
            eng = WorkerEngine(args.engine, path, env, None, {"greedy": 1})
        else:
            eng = Engine(args.engine, path, env, None, {"greedy": 1})
        print("%s== %s (%s)  cloze, seq %s, protocol %s" %
              (NL, name, path, seq, pattern or "none (battery defaults)"), flush=True)
        out_path = os.path.join(args.out, name + ".cloze.items.jsonl")
        prov = provenance(args.engine, path, env, {
            "battery": "mc",
            "mode": "cloze",
            "pmi": bool(args.pmi),
            "reuse_worker": bool(args.reuse_worker),
            "data": [os.path.basename(d) for d in args.data],
            "protocol_row": pattern,
        }, data_paths=args.data,
           harness_files=[__file__,
                          os.path.join(ROOT, "engine", "eval", "evalkit.py"),
                          os.path.join(ROOT, "engine", "eval", "worker_engine.py")])
        guard_resume(os.path.join(args.out, name + ".cloze.provenance.json"),
                     prov, name, args.resume and os.path.exists(out_path))
        done = load_done(out_path) if args.resume else {}
        rows = list(done.values())
        try:
            with open(out_path, "a" if done else "w", encoding="utf-8") as f:
                for it in items:
                    if it["id"] in done:
                        continue
                    row = score_cloze(eng, it, seq, args.pmi)
                    rows.append(row)
                    f.write(json.dumps(row, ensure_ascii=False) + NL)
                    f.flush()
                    if not args.quiet:
                        ok = sum(1 for r in rows if r.get("correct_norm"))
                        print("  [%3d/%3d] %-7s %-11s %6s  acc_norm %.3f  %5.0f ms" %
                              (len(rows), len(items), it["id"],
                               it.get("category", "?"),
                               "OK" if row.get("correct_norm") else
                               ("ERR" if "error" in row else "-"),
                               ok / len(rows), row.get("ms", 0)), flush=True)
        finally:
            eng.close()
        s = summarize_cloze(name, rows)
        s["provenance"] = prov
        with open(os.path.join(args.out, name + ".cloze.summary.json"), "w") as fh:
            json.dump(s, fh, ensure_ascii=False, indent=1)
        summaries.append(s)
        print("  n %d  acc_raw %.3f  acc_norm %.3f  acc_pmi %s  (windowed %d, "
              "boundary items %d / options %d, errors %d)" %
              (s["n"], s.get("acc_raw", float("nan")), s.get("acc_norm", float("nan")),
               ("%.3f" % s["acc_pmi"]) if "acc_pmi" in s else "-",
               s["windowed"], s["boundary_items"], s["boundary_options"],
               s["errors"]))
    print("%s%-18s %4s %8s %9s %8s %8s" %
          (NL, "model", "n", "acc_raw", "acc_norm", "acc_pmi", "windowed"))
    for s in summaries:
        print("%-18s %4d %8s %9s %8s %8d" %
              (s["model"], s["n"], pct(s.get("acc_raw")), pct(s.get("acc_norm")),
               pct(s.get("acc_pmi")), s["windowed"]))
    return 0


def score_item(engine, item, letter_ids, base, prefix=""):
    logits, ids, err, ms, rc = engine.run(prefix + render(item))
    if not logits:
        return {"id": item["id"], "error": "rc %s: %s" % (rc, err.strip()[-200:])}
    lv = [logits[letter_ids[L]] for L in LETTERS]
    p = softmax(lv)
    gold = int(item["answer"])
    pred = argmax(lv)
    top1 = argmax(logits)
    row = {
        "id": item["id"],
        "lang": item.get("lang", "en"),
        "category": item.get("category", "?"),
        "difficulty": item.get("difficulty", "?"),
        "gold": gold,
        "pred": pred,
        "correct": pred == gold,
        "p": [round(x, 6) for x in p],
        "p_gold": round(p[gold], 6),
        "letter_logits": [round(x, 4) for x in lv],
        "top1_letter": top1 in letter_ids.values(),
        # What the model actually wanted to say.  `fmt` is a boolean, so
        # without these a low value cannot be told apart from a letter in
        # another spelling (" A" against "A"): the ids are the evidence, and
        # they cost nothing to keep.
        "top1_id": top1,
        "top5_ids": heapq.nlargest(5, range(len(logits)), key=logits.__getitem__),
        "prompt_tokens": len(ids) if ids else None,
        "ms": round(ms, 1),
    }
    if base is not None:
        cal = [lv[i] - base[i] for i in range(4)]
        row["pred_cal"] = argmax(cal)
        row["correct_cal"] = row["pred_cal"] == gold
    return row


def null_accuracy(preds, golds, trials=200, seed=1234):
    """Accuracy of the same answer letters against shuffled gold labels.

    A model with a strong letter prior scores whatever the prior does against
    balanced gold, so "0.21" only means something next to the null: the accuracy
    this prediction distribution would get if the questions carried no
    information.  Deterministic (fixed seed), no GPU.
    """
    rnd = random.Random(seed)
    golds = list(golds)
    accs = []
    for _ in range(trials):
        rnd.shuffle(golds)
        accs.append(sum(1 for p, g in zip(preds, golds) if p == g) / len(preds))
    m = sum(accs) / len(accs)
    sd = (sum((a - m) ** 2 for a in accs) / len(accs)) ** 0.5
    return m, sd


def summarize(name, rows):
    good = [r for r in rows if "error" not in r]
    n = len(good)
    s = {"model": name, "n": n, "errors": len(rows) - n}
    if not n:
        return s
    wins = sum(1 for r in good if r["correct"])
    s["acc"] = wins / n
    s["acc_ci95"] = list(wilson_ci(wins, n))
    s["null_acc"], s["null_sd"] = null_accuracy(
        [r["pred"] for r in good], [r["gold"] for r in good])
    hist = {L: 0 for L in LETTERS}
    for r in good:
        hist[LETTERS[r["pred"]]] += 1
    s["pred_hist"] = hist
    fmt_wins = sum(1 for r in good if r["top1_letter"])
    s["fmt"] = fmt_wins / n
    s["fmt_ci95"] = list(wilson_ci(fmt_wins, n))
    # The ids behind a low `fmt`, so the summary decomposes it without the
    # per-item file: a letter in a spelling the probe did not take is a scoring
    # artefact, prose is the model.  Capped, most frequent first, ties by id.
    other = {}
    for r in good:
        if not r["top1_letter"] and "top1_id" in r:
            other[r["top1_id"]] = other.get(r["top1_id"], 0) + 1
    if other:
        s["top1_not_letter"] = dict(sorted(other.items(),
                                           key=lambda kv: (-kv[1], kv[0]))[:10])
    s["p_gold"] = sum(r["p_gold"] for r in good) / n
    s["ms"] = sum(r["ms"] for r in good) / n
    if "correct_cal" in good[0]:
        cal_wins = sum(1 for r in good if r["correct_cal"])
        s["acc_cal"] = cal_wins / n
        s["acc_cal_ci95"] = list(wilson_ci(cal_wins, n))
        # The calibrated predictions get their own null.  "acc_cal is k sigma
        # over its own null" is a claim the reading notes make, and it needs the
        # same shuffled-gold instrument the raw column has.
        s["null_acc_cal"], s["null_sd_cal"] = null_accuracy(
            [r["pred_cal"] for r in good], [r["gold"] for r in good])
    by = {}
    for key in ("lang", "category", "difficulty"):
        d = {}
        for r in good:
            a = d.setdefault(r[key], [0, 0])
            a[0] += 1
            a[1] += 1 if r["correct"] else 0
        by[key] = {k: (v[1] / v[0], v[0]) for k, v in sorted(d.items())}
    s["by"] = by
    return s


def pct(x):
    return "%.3f" % x if x is not None else "  -  "


def selftest(paths):
    """No model: the case files' contract and the scorer's arithmetic.

    The case-file half is the rules `docs/evaluation.md` states under "Adding
    items" -- exactly four distinct options, a 0-based `answer` in range, no
    "all of the above", unique ids, and a gold distribution a letter-prior
    model cannot score for free.  Nothing enforced them before, so a typo in a
    new item would have been scored rather than refused.  The arithmetic half
    pins what the columns claim: `softmax` is normalised and stable, and the
    null column is chance rather than the model's skill (a perfect predictor
    and a constant one both null at 0.25 against balanced gold).
    """
    bad = []
    n_items = 0
    for path in paths:
        name = os.path.basename(path)
        try:
            items = load_items([path])
        except (OSError, ValueError) as e:
            bad.append("%s: cannot read (%s)" % (name, e))
            continue
        if not items:
            bad.append("%s: no items" % name)
            continue
        n_items += len(items)
        seen = set()
        gold = [0, 0, 0, 0]
        for it in items:
            iid = it.get("id")
            if not iid:
                bad.append("%s: an item has no id" % name)
                continue
            if iid in seen:
                bad.append("%s: duplicate id %s" % (name, iid))
            seen.add(iid)
            opts = it.get("options") or []
            if len(opts) != 4:
                bad.append("%s: %s has %d options, not 4" % (name, iid, len(opts)))
            elif len(set(opts)) != 4:
                bad.append("%s: %s repeats an option" % (name, iid))
            for o in opts:
                if "all of the above" in str(o).lower() or "以上" in str(o):
                    bad.append("%s: %s has an 'all of the above' option" % (name, iid))
            ans = it.get("answer")
            if not isinstance(ans, int) or isinstance(ans, bool) or not 0 <= ans < 4:
                bad.append("%s: %s answer %r is not 0..3" % (name, iid, ans))
            else:
                gold[ans] += 1
            for key in ("question", "lang"):
                if not str(it.get(key, "")).strip():
                    bad.append("%s: %s has no %s" % (name, iid, key))
        n = len(items)
        if n >= 8:
            for k, c in enumerate(gold):
                if c == 0:
                    bad.append("%s: no item's answer is %s, so a model that always "
                               "says it is never wrong" % (name, LETTERS[k]))
                elif c > 0.4 * n:
                    bad.append("%s: %s is the answer %d times of %d (>40%%), which a "
                               "letter prior scores for free" % (name, LETTERS[k], c, n))

    p = softmax([1000.0, 999.0, 998.0, 997.0])
    if abs(sum(p) - 1.0) > 1e-9 or argmax(p) != 0:
        bad.append("softmax is not normalised and stable on large logits")
    if argmax([1.0, 3.0, 2.0]) != 1:
        bad.append("argmax does not pick the largest value")
    golds = [i % 4 for i in range(100)]
    m_perfect, _ = null_accuracy(golds, golds)
    if abs(m_perfect - 0.25) > 0.03:
        bad.append("a perfect predictor nulls at %.3f, not at chance" % m_perfect)
    m_const, _ = null_accuracy([0] * 100, golds)
    if abs(m_const - 0.25) > 0.03:
        bad.append("a constant predictor nulls at %.3f, not at chance" % m_const)

    item = {"id": "t", "lang": "zh", "question": "Q",
            "options": ["a", "b", "c", "d"], "answer": 0}
    r = render(item)
    if not r.endswith(SUFFIX) or "A. a" not in r or "D. d" not in r:
        bad.append("render does not put the four lettered options before the suffix")
    cf = content_free()
    if not (cf.endswith(SUFFIX) and "A. " in cf and "D. " in cf):
        bad.append("the calibration baseline does not carry the four option slots")
    if not content_free({"lang": "en"}).startswith(EN_PREFIX):
        bad.append("the English calibration baseline is not rendered as English")
    if render_shot(item) != r + LETTERS[item["answer"]]:
        bad.append("a demonstration does not append its own answer letter")
    if shot_block([item], "zh", 1) != render_shot(item):
        bad.append("the shot block is not the first exemplar of that language")
    if shot_block([item], "zh", 1, skip_id=item["id"]) != "":
        bad.append("the shot block can contain the item being scored")

    rows = [{"id": "x", "lang": "en", "category": "c", "difficulty": "easy",
             "gold": 0, "pred": 0, "correct": True, "correct_cal": False,
             "pred_cal": 1,
             "p": [1, 0, 0, 0], "p_gold": 1.0, "letter_logits": [1, 0, 0, 0],
             "top1_letter": False, "top1_id": 999, "top5_ids": [999], "ms": 1.0},
            {"id": "y", "lang": "en", "category": "c", "difficulty": "easy",
             "gold": 1, "pred": 1, "correct": True, "correct_cal": True,
             "pred_cal": 1,
             "p": [0, 1, 0, 0], "p_gold": 1.0, "letter_logits": [0, 1, 0, 0],
             "top1_letter": True, "top1_id": 70, "top5_ids": [70], "ms": 1.0}]
    s = summarize("selftest", rows)
    if (s["acc"], s["acc_cal"], s["fmt"]) != (1.0, 0.5, 0.5):
        bad.append("summarize's rates are wrong: %r" % ((s["acc"], s["acc_cal"], s["fmt"]),))
    if not 0.0 <= s.get("null_acc_cal", -1.0) <= 1.0 or "null_sd_cal" not in s:
        bad.append("summarize gives the calibrated predictions no null of their "
                   "own: %r" % (s.get("null_acc_cal"),))
    if s.get("top1_not_letter") != {999: 1}:
        bad.append("summarize does not aggregate the non-letter argmax ids")

    # The paired instrument.  20 items where only B is right and none the other
    # way is a real difference; 12 against 10 is +0.020 and nothing.
    ids = ["i%03d" % i for i in range(100)]
    ra = [{"id": i, "correct": k < 80} for k, i in enumerate(ids)]
    rb = [{"id": i, "correct": True} for i in ids]
    n, x, y, d, b_, c_, p, lo, hi = paired_delta(ra, rb, "correct")
    if (n, b_, c_, round(d, 6)) != (100, 20, 0, 0.2) or p > 1e-4:
        bad.append("paired_delta on 20/0 discordant pairs is wrong: "
                   "b=%d c=%d d=%.3f p=%.6f" % (b_, c_, d, p))
    # 50 shared right, 12 only B right, 10 only A right: +0.020, not significant.
    ra = [{"id": i, "correct": (k < 50) or (62 <= k < 72)} for k, i in enumerate(ids)]
    rb = [{"id": i, "correct": (k < 50) or (50 <= k < 62)} for k, i in enumerate(ids)]
    n, x, y, d, b_, c_, p, lo, hi = paired_delta(ra, rb, "correct")
    if (b_, c_) != (12, 10) or abs(d - 0.02) > 1e-9 or p < 0.5:
        bad.append("paired_delta on a balanced 12/10 split is wrong: "
                   "b=%d c=%d d=%.3f p=%.3f" % (b_, c_, d, p))
    if mcnemar_exact(0, 0) != 1.0:
        bad.append("an empty discordant set is not p=1.0")

    # The cloze stems are language-matched and carry no option slots, and
    # acc_norm divides by the continuation's bytes where acc_raw does not.
    en = {"id": "e", "lang": "en", "question": "Q",
          "options": ["a", "b", "c", "d"], "answer": 0}
    zh = {"id": "z", "lang": "zh", "question": "问",
          "options": ["甲", "乙", "丙", "丁"], "answer": 0}
    if (cloze_stem(en), cloze_text(en, "a")) != ("Question: Q" + NL + "Answer:",
                                                 "Question: Q" + NL + "Answer: a"):
        bad.append("the English cloze stem is not Question:/Answer: plus a space")
    if (cloze_stem(zh), cloze_text(zh, "甲")) != ("问" + NL + "答案：",
                                                  "问" + NL + "答案：甲"):
        bad.append("the Chinese cloze stem is not 答案： with no space")
    ll, nb = [-10.0, -4.0, -6.0, -8.0], [10, 2, 4, 8]
    if argmax(ll) != 1 or argmax([l / n for l, n in zip(ll, nb)]) != 0:
        bad.append("acc_raw and acc_norm do not disagree where they should")
    cz = summarize_cloze("t", [
        {"id": "ok", "correct_raw": True, "correct_norm": True,
         "boundary": 0, "windowed": False, "lang": "en",
         "category": "test", "difficulty": "easy"},
        {"id": "boundary", "correct_raw": True, "correct_norm": True,
         "boundary": 2, "windowed": False, "lang": "en",
         "category": "test", "difficulty": "easy"},
        {"id": "windowed", "correct_raw": True, "correct_norm": True,
         "boundary": 0, "windowed": True, "lang": "en",
         "category": "test", "difficulty": "easy"},
    ])
    if (cz.get("n") != 1 or cz.get("boundary_items") != 1 or
            cz.get("windowed") != 1 or abs(cz.get("acc_norm", -1) - 1.0) > 1e-9):
        bad.append("summarize_cloze does not exclude boundary/windowed items: %r"
                   % (cz,))

    # The shipped protocol manifest must load, and the row the tables depend on
    # -- RWKV-7 in completion mode -- must still be there.
    try:
        rows = load_protocol()
    except SystemExit as e:
        bad.append("the protocol manifest is refused: %s" % e)
        rows = []
    if rows:
        row, pattern = protocol_for(rows, "models/rwkv7/packed/rwkv7-g1d-0.1b.q8r.chat.mmcf")
        if not pattern or not (row.get("mc") or {}).get("completion"):
            bad.append("the manifest has no RWKV row that selects completion mode")
        if protocol_for(rows, "models/unknown-model.q8.mmcf")[1] is not None:
            bad.append("an unknown container matched a protocol row")

    for line in bad:
        print("FAIL  %s" % line)
    print("selftest: %d items in %d file(s), %d problems" % (n_items, len(paths), len(bad)))
    return 1 if bad else 0


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def paired_delta(rows_a, rows_b, key):
    """(n, rate_a, rate_b, delta, b, c, p, ci_lo, ci_hi) over the same items.

    `b` is "A wrong, B right" and `c` the reverse, so the difference is
    (b - c) / n and the exact McNemar test on (b, c) is the paired instrument:
    two containers answering the *same* 100 questions are not two independent
    samples, and the unpaired standard error the tables quote is the wrong one
    for that comparison.
    """
    n = len(rows_a)
    ra = sum(1 for r in rows_a if r[key]) / n
    rb = sum(1 for r in rows_b if r[key]) / n
    b = sum(1 for x, y in zip(rows_a, rows_b) if not x[key] and y[key])
    c = sum(1 for x, y in zip(rows_a, rows_b) if x[key] and not y[key])
    delta = (b - c) / n
    var = (b + c - (b - c) ** 2 / n) / (n * n)
    half = 1.96 * math.sqrt(max(0.0, var))
    return n, ra, rb, delta, b, c, mcnemar_exact(b, c), delta - half, delta + half


def compare_items(path_a, path_b, label_a=None, label_b=None):
    """Two `<model>.items.jsonl` files over the same items, judged pairwise."""
    a, b = load_done(path_a), load_done(path_b)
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
    ids = list(a)
    moved = [i for i in ids if a[i]["gold"] != b[i]["gold"]]
    if moved:
        print("FAIL  the two runs disagree on the gold answer of %d items (%s): "
              "they are not the same case file" % (len(moved), ", ".join(moved[:3])))
        return 1
    ra = [a[i] for i in ids]
    rb = [b[i] for i in ids]
    print("== %s vs %s: %d shared items" % (label_b, label_a, len(ids)))
    for key, name in (("correct", "acc"), ("correct_cal", "acc_cal")):
        if not all(key in r for r in ra + rb):
            continue
        n, x, y, d, b_, c_, p, lo, hi = paired_delta(ra, rb, key)
        print("  %-8s %s %.3f  %s %.3f  delta %+.3f  (only %s right %d, only %s "
              "right %d)  McNemar p=%.3f  95%% CI [%+.3f, %+.3f]" % (
                  name, label_a, x, label_b, y, d, label_b, b_, label_a, c_,
                  p, lo, hi))
        if b_ + c_ < 25:
            print("           (%d discordant pairs: the interval is a Wald "
                  "approximation, read the exact p)" % (b_ + c_))
    disc = [i for i in ids if a[i]["correct"] != b[i]["correct"]]
    if disc:
        print("  %d discordant items (showing %d):" % (len(disc), min(20, len(disc))))
        for i in disc[:20]:
            print("    %-8s gold=%s  %s=%s  %s=%s  top1 %s=%s %s=%s" % (
                i, a[i]["gold"], label_a, a[i]["pred"], label_b, b[i]["pred"],
                label_a, a[i].get("top1_id", "?"), label_b, b[i].get("top1_id", "?")))
    else:
        print("  no discordant item: the two runs agree on every answer")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", action="append", default=[], metavar="NAME=PATH",
                    help="repeatable")
    ap.add_argument("--data", action="append", default=[], metavar="FILE.jsonl",
                    help="repeatable (default: the two shipped case files)")
    ap.add_argument("--out", default="/tmp/bench_mc")
    ap.add_argument("--limit", type=int, default=0, help="score at most N items in total")
    ap.add_argument("--system", default=None,
                    help="system prompt (default: the protocol row's, else "
                         "'You are a helpful assistant.')")
    ap.add_argument("--completion", action="store_true",
                    help="feed the prompts raw, without --chat/--system.  RWKV "
                         "needs this: its chat template opens a think marker at "
                         "the answer position, so the first decoded token is '>' "
                         "and the letter logits score noise (fmt ~ 0).  In "
                         "completion mode the same prompt's first token is the "
                         "letter itself.  The transformer models stay in chat "
                         "mode; the letter splice probe works in both (no "
                         "template markers to land after in completion mode)")
    ap.add_argument("--engine", default=os.path.join(ROOT, "engine", "engine_mm3"))
    ap.add_argument("--env", action="append", default=[], metavar="K=V")
    ap.add_argument("--no-calibrate", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--reuse-worker", dest="reuse_worker",
                    action="store_true", default=True,
                    help="one engine process for the whole battery (default: on; "
                         "the worker writes the same logits/token/PPL dumps as "
                         "the per-process path)")
    ap.add_argument("--no-reuse-worker", dest="reuse_worker", action="store_false",
                    help="start one engine process per request (the old path)")
    ap.add_argument("--selftest", action="store_true",
                    help="check the case files and the scorer (no engine, no model)")
    ap.add_argument("--mode", default="mcf", choices=["mcf", "cloze"],
                    help="mcf: the letter logits of the zero-shot prompt (the "
                         "format test the tables report); cloze: each option's own "
                         "likelihood, scored through the engine's --ppl path")
    ap.add_argument("--pmi", action="store_true",
                    help="cloze only: also score the option under the answer marker "
                         "alone and report acc_pmi (doubles the runs per item)")
    ap.add_argument("--shots", type=int, default=0,
                    help="prepend N fixed exemplars of the same language before "
                         "every item; refused when the rendered prompt does not fit "
                         "the container's own window (the rows in "
                         "docs/evaluation.md are zero-shot at that window)")
    ap.add_argument("--compare", nargs=2, metavar=("A.items.jsonl", "B.items.jsonl"),
                    help="judge two runs over the same items pairwise (McNemar), "
                         "no engine and no model")
    ap.add_argument("--label-a", default=None)
    ap.add_argument("--label-b", default=None)
    ap.add_argument("--protocol", default=None,
                    help="per-container protocol manifest (default: "
                         "engine/eval/data/protocol.json)")
    ap.add_argument("--no-protocol", action="store_true",
                    help="ignore the manifest and run this battery's defaults")
    args = ap.parse_args(argv)

    if args.compare:
        return compare_items(args.compare[0], args.compare[1],
                             args.label_a, args.label_b)
    if not args.data:
        args.data = DEFAULT_DATA
    if args.selftest:
        return selftest(args.data)
    if not args.model:
        raise SystemExit("--model NAME=PATH is required (or use --selftest)")

    proto_rows = [] if args.no_protocol else load_protocol(args.protocol)
    cli_env = {}
    for kv in args.env:
        k, _, v = kv.partition("=")
        cli_env[k] = v
    models = []
    for spec in args.model:
        name, _, path = spec.partition("=")
        if not path:
            raise SystemExit("--model wants NAME=PATH, got %r" % spec)
        models.append((name, path))
    items = load_items(args.data, args.limit or None)
    if not items:
        raise SystemExit("no items")
    for name, path in models:
        if not os.path.exists(path):
            raise SystemExit("no such model: %s" % path)
    if args.shots and args.mode == "cloze":
        raise SystemExit("--shots is a letter-protocol option; cloze scores the "
                         "option text itself and has no letter to demonstrate")
    all_items = items
    if args.shots:
        # The exemplars are a fixed prefix, so they cannot also be scored: the
        # first N items of each language are held out of the run.
        held = set()
        for lang in sorted({it.get("lang", "en") for it in all_items}):
            same = [it for it in all_items if it.get("lang", "en") == lang]
            held.update(it["id"] for it in same[:args.shots])
        items = [it for it in all_items if it["id"] not in held]
        if not items:
            raise SystemExit("--shots %d holds out every item; use fewer shots"
                             % args.shots)
        print("shots %d: %d exemplars held out, %d items scored" %
              (args.shots, len(held), len(items)))
    if args.mode == "cloze":
        return run_cloze(args, models, items, cli_env, proto_rows)
    os.makedirs(args.out, exist_ok=True)
    print("engine  %s" % args.engine)
    print("items   %d from %d file(s)" % (len(items), len(args.data)))
    summaries = []
    for name, path in models:
        if not os.path.exists(path):
            raise SystemExit("no such model: %s" % path)
        row, pattern = protocol_for(proto_rows, path)
        env = {"KV_PACK": "16"}
        env.update(row.get("env") or {})
        env.update(cli_env)
        mc_row = row.get("mc") or {}
        completion = bool(args.completion) or bool(mc_row.get("completion"))
        if args.system is not None:
            system = args.system
        elif mc_row.get("system") is not None:
            system = mc_row["system"]
        else:
            system = DEFAULT_SYSTEM
        print("%s== %s (%s)  protocol %s" %
              (NL, name, path, pattern or "none (battery defaults)"), flush=True)
        suffix = (".shots%d" % args.shots) if args.shots else ""
        out_path = os.path.join(args.out, name + suffix + ".items.jsonl")
        prov = provenance(args.engine, path, env, {
            "battery": "mc",
            "mode": "mcf",
            "shots": args.shots,
            "system": None if completion else system,
            "completion": completion,
            "calibrate": not args.no_calibrate,
            "reuse_worker": bool(args.reuse_worker),
            "data": [os.path.basename(d) for d in args.data],
            "protocol_row": pattern,
        }, data_paths=args.data,
           harness_files=[__file__,
                          os.path.join(ROOT, "engine", "eval", "evalkit.py"),
                          os.path.join(ROOT, "engine", "eval", "worker_engine.py")])
        guard_resume(os.path.join(args.out, name + suffix + ".provenance.json"),
                     prov, name, args.resume and os.path.exists(out_path))
        # system=None is evalkit's "no --chat": the completion-mode switch.
        if args.reuse_worker:
            eng = WorkerEngine(args.engine, path, env,
                               None if completion else system, {})
        else:
            eng = Engine(args.engine, path, env, None if completion else system)
        cache = os.path.join(args.out, name + ".letters.json")
        letter_ids = load_letters_cache(cache, path)
        if not letter_ids:
            letter_ids = probe_letter_ids(eng)
            print("  letters %s" % letter_ids, flush=True)
            save_letters_cache(cache, path, letter_ids)
        base = {}
        prefix = {}
        if args.shots:
            seq = container_seq(path)
            for lang in sorted({it.get("lang", "en") for it in all_items}):
                shots = [it for it in all_items
                         if it.get("lang", "en") == lang][:args.shots]
                prefix[lang] = NL.join(render_shot(it) for it in shots) + NL
                if seq is None:
                    print("  %s: the container declares no sequence length, so the "
                          "few-shot budget cannot be checked" % name)
                    continue
                _, block_ids, _, _, _ = eng.run(prefix[lang].rstrip(NL),
                                                want_logits=False)
                exact = bool(block_ids)
                if exact:
                    block_n = len(block_ids)
                else:
                    # The block alone is already longer than the window, so the
                    # engine refused to render it; measure the exemplars one by
                    # one (each fits) and add the joins.
                    block_n = len(shots)
                    for it in shots:
                        _, ids, _, _, _ = eng.run(render_shot(it), want_logits=False)
                        if not ids:
                            raise SystemExit("cannot measure the few-shot budget: "
                                             "the engine refused a single exemplar "
                                             "(%s)" % it["id"])
                        block_n += len(ids)
                scored = [it for it in items if it.get("lang", "en") == lang]
                longest = max(scored, key=lambda it: len(render(it)))
                _, item_ids, err2, _, rc2 = eng.run(render(longest),
                                                    want_logits=False)
                if not item_ids:
                    raise SystemExit("cannot measure the few-shot budget: the "
                                     "engine refused the longest %s item (%s, rc %s)"
                                     % (lang, longest["id"], rc2))
                need = block_n + len(item_ids)
                print("  shots %d (%s): block %d%s + longest item %d = %d of %d tokens"
                      % (args.shots, lang, block_n, "" if exact else " (estimated)",
                         len(item_ids), need, seq), flush=True)
                if need > seq:
                    raise SystemExit(
                        "--shots %d does not fit %s: the container's window is %d "
                        "tokens, the %d-shot block is %d%s and the longest %s item "
                        "adds %d (%d total).  Use fewer shots or raise SEQ -- and a "
                        "run at another SEQ is not comparable with the rows in "
                        "docs/evaluation.md, which were measured at the container's "
                        "own window." % (args.shots, name, seq, args.shots, block_n,
                                         "" if exact else " (estimated)", lang,
                                         len(item_ids), need))
        if not args.no_calibrate:
            for lang in sorted({it.get("lang", "en") for it in items}):
                lg, _, err, _, rc = eng.run(prefix.get(lang, "") + content_free({"lang": lang}))
                if not lg:
                    raise SystemExit("calibration baseline failed (rc %s): %s"
                                     % (rc, err[-400:]))
                base[lang] = [lg[letter_ids[L]] for L in LETTERS]
        done = load_done(out_path) if args.resume else {}
        rows = list(done.values())
        f = open(out_path, "a" if done else "w", encoding="utf-8")
        for k, it in enumerate(items):
            if it["id"] in done:
                continue
            row = score_item(eng, it, letter_ids, base.get(it.get("lang", "en")),
                             prefix.get(it.get("lang", "en"), ""))
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + NL)
            f.flush()
            if not args.quiet:
                ok = sum(1 for r in rows if r.get("correct"))
                print("  [%3d/%3d] %-7s %-11s %6s  acc %.3f  %5.1f ms" %
                      (len(rows), len(items), it["id"], it.get("category", "?"),
                       "OK" if row.get("correct") else ("ERR" if "error" in row else "-"),
                       ok / len(rows), row.get("ms", 0)), flush=True)
        f.close()
        s = summarize(name, rows)
        s["shots"] = args.shots
        s["provenance"] = prov
        seq = container_seq(path)
        if seq:
            s["over_window"] = sum(1 for r in rows
                                   if r.get("prompt_tokens") and r["prompt_tokens"] > seq)
        with open(os.path.join(args.out, name + suffix + ".summary.json"), "w") as fh:
            json.dump(s, fh, ensure_ascii=False, indent=1)
        summaries.append(s)
        for key in ("lang", "category", "difficulty"):
            parts = ["%s %.3f(%d)" % (k, v[0], v[1]) for k, v in s["by"][key].items()]
            print("  %-10s %s" % (key, "  ".join(parts)))
        eng.close()
    print("%s%-18s %4s %6s %8s %6s %7s %-14s %7s" %
          (NL, "model", "n", "acc", "acc_cal", "fmt", "p_gold", "null(acc+/-sd)", "ms"))
    for s in summaries:
        null = ("%.3f+/-%.3f" % (s["null_acc"], s["null_sd"])) if "null_acc" in s else "  -  "
        print("%-18s %4d %6s %8s %6s %7s %-14s %7.0f" %
              (s["model"], s["n"], pct(s.get("acc")), pct(s.get("acc_cal")),
               pct(s.get("fmt")), pct(s.get("p_gold")), null, s.get("ms") or 0))
        if "pred_hist" in s:
            print("  predicted letters: %s" % "  ".join(
                "%s %d" % (k, v) for k, v in sorted(s["pred_hist"].items())))
        if s.get("top1_not_letter"):
            print("  non-letter argmax ids: %s" % "  ".join(
                "%d x%d" % (k, v) for k, v in s["top1_not_letter"].items()))
        if "null_acc_cal" in s:
            print("  null(acc_cal+/-sd): %.3f+/-%.3f" %
                  (s["null_acc_cal"], s["null_sd_cal"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
