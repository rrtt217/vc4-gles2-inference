#!/usr/bin/env python3
"""Stratified long-text perplexity runner and paired PPL_DUMP analyzer.

Runs `engine_mm3 --ppl` over the multi-domain corpus in `engine/eval/data/ppl/`
with `PPL_DUMP` enabled, and computes paired token-level statistics (mean delta
NLL, block-bootstrap 95% CI, tail percentiles, worst positions, and position-
bucket drift) when comparing two configurations of the same tokenizer/model.

Usage:
  python3 engine/eval/eval_ppl.py --selftest
  python3 engine/eval/eval_ppl.py \\
    --model mm3-q8=models/minimind3/minimind3.q8.mmcf \\
    --model mm3-q4=models/minimind3/minimind3.q4.mmcf \\
    --seq 768 --out /tmp/eval_ppl --resume
  python3 engine/eval/eval_ppl.py --compare a.dump b.dump
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from evalkit import (data_records, load_protocol, percentile, protocol_for,
                     provenance, provenance_diff)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DEFAULT_DATA_DIR = HERE / "data" / "ppl"
DEFAULT_ENGINE = REPO / "engine" / "engine_mm3"

PPL_RE = re.compile(
    r"PPL\s+([0-9.eE+-]+)\s+nll=([0-9.eE+-]+)\s+tokens=(\d+)\s+windows=(\d+)"
    r"(?:\s+span=(\d+)\s+stride=(\d+)|\s+stream=(\d+))?"
)

BUCKETS = [
    ("0-127", 0, 128),
    ("128-511", 128, 512),
    ("512-1023", 512, 1024),
    ("1024-2047", 1024, 2048),
    ("2048+", 2048, 1 << 30),
]


def parse_ppl_line(stdout: str):
    """Extract metrics dict from engine_mm3 --ppl stdout, or None."""
    for line in stdout.splitlines():
        m = PPL_RE.search(line)
        if m:
            out = {
                "ppl": float(m.group(1)),
                "nll": float(m.group(2)),
                "tokens": int(m.group(3)),
                "windows": int(m.group(4)),
            }
            if m.group(5) is not None:
                out["span"] = int(m.group(5))
                out["stride"] = int(m.group(6))
                out["stream"] = 0
            elif m.group(7) is not None:
                out["stream"] = int(m.group(7))
            return out
    return None


def load_dump(path: Path):
    """Load a PPL_DUMP file -> list of (pos, token_id, nll, window, window_pos).

    The last two columns are what a current binary writes: the window index and
    the position inside it, which is the context length the model had.  A
    3-column dump from an older binary is still read, with both as None, and the
    buckets then fall back to the document position.
    """
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) == 3:
                rows.append((int(parts[0]), int(parts[1]), float(parts[2]), None, None))
            elif len(parts) == 5:
                rows.append((int(parts[0]), int(parts[1]), float(parts[2]),
                             int(parts[3]), int(parts[4])))
            else:
                raise ValueError(f"{path}:{lineno}: expected 3 or 5 columns, got {len(parts)}")
    return rows


def _has_window(rows):
    return all(len(r) >= 5 and r[3] is not None and r[4] is not None for r in rows)


def block_bootstrap_ci(deltas, block_size=64, n_boot=1000, seed=42, groups=None):
    """95% CI for mean(deltas) via moving-block bootstrap.

    `groups` gives the lengths of contiguous strata (e.g. corpus splits).  Blocks
    are drawn inside one stratum, never across a boundary, while the mean is
    still token-weighted across the whole sample.
    """
    n = len(deltas)
    if n == 0:
        return (0.0, 0.0)
    if n <= 2:
        m = sum(deltas) / n
        return (m, m)
    if groups is None:
        groups = [n]
    groups = [int(g) for g in groups if int(g) > 0]
    if not groups or sum(groups) != n:
        raise ValueError("block bootstrap groups cover %r tokens, not %d"
                         % (groups, n))
    strata = []
    offset = 0
    for g in groups:
        b = min(block_size, max(1, g // 4))
        pref = [0.0] * (g + 1)
        for i, d in enumerate(deltas[offset:offset + g]):
            pref[i + 1] = pref[i] + d
        strata.append((g, b, g - b + 1, (g + b - 1) // b, pref))
        offset += g
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = 0.0
        cnt = 0
        for g, b, n_starts, n_blocks, pref in strata:
            gcnt = 0
            for _k in range(n_blocks):
                st = rng.randrange(n_starts)
                take = min(b, g - gcnt)
                s += pref[st + take] - pref[st]
                gcnt += take
            cnt += gcnt
        means.append(s / cnt)
    means.sort()
    return (percentile(means, 0.025), percentile(means, 0.975))


def paired_stats(rows_a, rows_b, block_size=64, n_boot=1000, seed=42,
                 aggregate=False, groups=None):
    """Compute paired token-level comparison between two PPL_DUMP sequences.

    `aggregate=True` is the pooled call across splits: the mean and the CI pool
    fine, but a bucket axis that restarts per split (the document position) must
    not be pooled, so it is dropped there and said so.
    """
    if len(rows_a) != len(rows_b):
        return {"comparable": False, "reason": f"token count mismatch ({len(rows_a)} vs {len(rows_b)})"}
    n = len(rows_a)
    if n == 0:
        return {"comparable": False, "reason": "empty dump"}
    tok_mismatch = 0
    deltas = []
    nll_a_sum = 0.0
    nll_b_sum = 0.0
    for ra, rb in zip(rows_a, rows_b):
        if ra[0] != rb[0] or ra[1] != rb[1]:
            tok_mismatch += 1
        nll_a_sum += ra[2]
        nll_b_sum += rb[2]
        deltas.append(rb[2] - ra[2])
    if tok_mismatch > 0:
        return {
            "comparable": False,
            "reason": f"tokenizer/position mismatch on {tok_mismatch}/{n} tokens",
        }
    # The window columns say whether the two runs measured the same thing.  Two
    # runs with a different span or stride score the *same* tokens at different
    # context lengths, so the (pos, token) check above cannot see it -- and
    # "PPL is not comparable across SEQ" is the rule this battery is built on.
    axis = "document"
    if _has_window(rows_a) and _has_window(rows_b):
        for ra, rb in zip(rows_a, rows_b):
            if ra[3] != rb[3] or ra[4] != rb[4]:
                return {
                    "comparable": False,
                    "reason": (
                        f"window layout differs (at pos {ra[0]}: run A window {ra[3]} "
                        f"position {ra[4]}, run B window {rb[3]} position {rb[4]}) -- "
                        "the two runs scored the same tokens at different context "
                        "lengths, which is not one measurement"
                    ),
                }
        axis = "context"
    mean_a = nll_a_sum / n
    mean_b = nll_b_sum / n
    mean_d = mean_b - mean_a
    var_d = sum((d - mean_d) ** 2 for d in deltas) / max(1, n - 1)
    se_iid = math.sqrt(var_d / n)
    ci_lo, ci_hi = block_bootstrap_ci(deltas, block_size=block_size,
                                      n_boot=n_boot, seed=seed, groups=groups)

    abs_sorted = sorted(abs(d) for d in deltas)
    signed_sorted = sorted(deltas)
    worst = sorted(
        ((rows_a[i][0], rows_a[i][1], rows_a[i][2], rows_b[i][2], deltas[i]) for i in range(n)),
        key=lambda x: x[4],
        reverse=True,
    )[:5]

    key = 4 if axis == "context" else 0
    buckets = []
    note = None
    if aggregate and axis == "document":
        note = ("not pooled across splits: the axis is the document position, which "
                "restarts at 1 in every split")
    else:
        for name, lo, hi in BUCKETS:
            idx = [i for i, r in enumerate(rows_a) if lo <= r[key] < hi]
            if not idx:
                continue
            ba = sum(rows_a[i][2] for i in idx) / len(idx)
            bb = sum(rows_b[i][2] for i in idx) / len(idx)
            bd = bb - ba
            buckets.append({
                "bucket": name,
                "tokens": len(idx),
                "nll_a": ba,
                "nll_b": bb,
                "delta_nll": bd,
                "ppl_a": math.exp(ba),
                "ppl_b": math.exp(bb),
                "rel_ppl_pct": (math.exp(bd) - 1.0) * 100.0,
            })

    out = {
        "comparable": True,
        "tokens": n,
        "bucket_axis": axis,
        "nll_a": mean_a,
        "nll_b": mean_b,
        "ppl_a": math.exp(mean_a),
        "ppl_b": math.exp(mean_b),
        "delta_nll": mean_d,
        "rel_ppl_pct": (math.exp(mean_d) - 1.0) * 100.0,
        "se_iid": se_iid,
        "ci95_delta_nll": [ci_lo, ci_hi],
        "ci95_rel_ppl_pct": [(math.exp(ci_lo) - 1.0) * 100.0, (math.exp(ci_hi) - 1.0) * 100.0],
        "abs_quantiles": {
            "p50": percentile(abs_sorted, 0.50),
            "p90": percentile(abs_sorted, 0.90),
            "p95": percentile(abs_sorted, 0.95),
            "p99": percentile(abs_sorted, 0.99),
            "max": abs_sorted[-1],
        },
        "signed_quantiles": {
            "p01": percentile(signed_sorted, 0.01),
            "p50": percentile(signed_sorted, 0.50),
            "p99": percentile(signed_sorted, 0.99),
        },
        "worst_5": [
            {"pos": p, "tok": t, "nll_a": la, "nll_b": lb, "delta": d}
            for p, t, la, lb, d in worst
        ],
        "buckets": buckets,
    }
    if note:
        out["buckets_note"] = note
    return out


def load_manifest(data_dir: Path):
    mpath = data_dir / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"manifest not found: {mpath}")
    return json.loads(mpath.read_text(encoding="utf-8"))


def run_selftest(data_dir: Path) -> int:
    manifest = load_manifest(data_dir)
    splits = manifest.get("splits", [])
    if not splits:
        print("FAIL  manifest has no splits")
        return 1
    for sp in splits:
        p = data_dir / sp["file"]
        if not p.is_file():
            print(f"FAIL  missing split file: {p}")
            return 1
        raw = p.read_bytes()
        if len(raw) != sp["bytes"]:
            print(f"FAIL  {sp['file']}: size {len(raw)} != manifest {sp['bytes']}")
            return 1
        sha = hashlib.sha256(raw).hexdigest()
        if sha != sp["sha256"]:
            print(f"FAIL  {sp['file']}: sha256 mismatch")
            return 1
        txt = raw.decode("utf-8")
        if "\x00" in txt or len(txt.strip()) < 1000:
            print(f"FAIL  {sp['file']}: invalid content or too short")
            return 1

    bad = []

    def check(ok, what):
        if not ok:
            bad.append(what)

    # Parser unit tests
    m1 = parse_ppl_line("PPL 272.5036  nll=5.6077  tokens=293  windows=1  span=768  stride=384\n")
    check(m1 and abs(m1["ppl"] - 272.5036) < 1e-6 and m1["tokens"] == 293
          and m1["stride"] == 384, "parse_ppl_line window form")
    m2 = parse_ppl_line("PPL 8.1255  nll=2.0950  tokens=421  windows=1  stream=1\n")
    check(m2 and m2["stream"] == 1 and m2["tokens"] == 421,
          "parse_ppl_line stream form")

    # Paired stats unit test: uniform +0.05 shift on 600 tokens
    a = [(i + 1, (i * 7) % 1000, 2.0 + 0.1 * ((i % 5) - 2)) for i in range(600)]
    b = [(p, t, l + 0.05) for (p, t, l) in a]
    st = paired_stats(a, b, block_size=32, n_boot=200, seed=1)
    check(st["comparable"], "paired_stats marks the uniform shift comparable")
    check(abs(st["delta_nll"] - 0.05) < 1e-9, "paired_stats mean delta")
    check(abs(st["ci95_delta_nll"][0] - 0.05) < 1e-9, "paired_stats CI lower")
    check(abs(st["ci95_delta_nll"][1] - 0.05) < 1e-9, "paired_stats CI upper")
    check(len(st["buckets"]) == 3, "paired_stats document buckets")
    stg = paired_stats(a, b, block_size=32, n_boot=200, seed=1, groups=[300, 300])
    check(stg["comparable"] and abs(stg["delta_nll"] - 0.05) < 1e-9 and
          abs(stg["ci95_delta_nll"][0] - 0.05) < 1e-9,
          "stratified block bootstrap keeps a uniform shift exact")

    # Mismatch detection test
    b_bad = [(p, t + 1, l) for (p, t, l) in a]
    st_bad = paired_stats(a, b_bad)
    check(not st_bad["comparable"], "paired_stats rejects token mismatches")

    # A current binary's dump carries the window index and the position inside
    # it, so the buckets bin on the context length the model actually had.
    w = [(i + 1, (i * 7) % 1000, 2.0, 0, i) for i in range(600)]
    w2 = [(p, t, l + 0.05, win, wp) for (p, t, l, win, wp) in w]
    st_w = paired_stats(w, w2, block_size=32, n_boot=200, seed=1)
    check(st_w["comparable"] and st_w["bucket_axis"] == "context",
          "paired_stats uses the context axis when window columns exist")
    check(len(st_w["buckets"]) == 3, "paired_stats context buckets")

    # The same tokens scored at a different context length is not one
    # measurement.  The (pos, token) check cannot see it; the window columns can.
    w_shifted = [(p, t, l, win, wp + 1) for (p, t, l, win, wp) in w]
    st_x = paired_stats(w, w_shifted)
    check(not st_x["comparable"] and "window layout differs" in st_x["reason"],
          "paired_stats rejects different window layouts")

    # An older 3-column dump still reads, and the pooled call must not bin on
    # the document position, which restarts at 1 in every split.
    st_old = paired_stats(a, b, aggregate=True)
    check(st_old["comparable"] and st_old["bucket_axis"] == "document",
          "aggregate paired_stats keeps the document axis")
    check(not st_old["buckets"] and "restarts" in st_old["buckets_note"],
          "aggregate paired_stats suppresses pooled document buckets")

    with tempfile.TemporaryDirectory() as td:
        p3 = Path(td) / "old.dump"
        p3.write_text("1 2 3.5\n2 3 4.5\n", encoding="utf-8")
        p5 = Path(td) / "new.dump"
        p5.write_text("1 2 3.5 0 0\n2 3 4.5 0 1\n", encoding="utf-8")
        check(load_dump(p3) == [(1, 2, 3.5, None, None),
                                (2, 3, 4.5, None, None)],
              "load_dump reads the old 3-column form")
        check(load_dump(p5) == [(1, 2, 3.5, 0, 0), (2, 3, 4.5, 0, 1)],
              "load_dump reads the current 5-column form")

    for line in bad:
        print("FAIL  %s" % line)
    if bad:
        print("eval_ppl selftest: %d problem(s)" % len(bad))
        return 1

    print(f"eval_ppl selftest: ok ({len(splits)} splits verified, stats/parser tests passed)")
    return 0


def format_compare(label_a: str, label_b: str, st: dict) -> str:
    if not st["comparable"]:
        return f"  {label_b} vs {label_a}: NOT COMPARABLE ({st['reason']})"
    ci = st["ci95_rel_ppl_pct"]
    q = st["abs_quantiles"]
    lines = [
        f"  {label_b} vs {label_a} ({st['tokens']} tokens):",
        f"    PPL {st['ppl_a']:.4f} -> {st['ppl_b']:.4f}  "
        f"(dNLL={st['delta_nll']:+.5f} ± {st['se_iid']:.5f} iid, "
        f"rel={st['rel_ppl_pct']:+.2f}%, 95% block-CI [{ci[0]:+.2f}%, {ci[1]:+.2f}%])",
        f"    |dNLL| quantiles: p50={q['p50']:.4f}  p90={q['p90']:.4f}  "
        f"p95={q['p95']:.4f}  p99={q['p99']:.4f}  max={q['max']:.4f}",
    ]
    if st["buckets"]:
        bstr = "  ".join(
            f"{bk['bucket']}:{bk['delta_nll']:+.4f}({bk['tokens']})"
            for bk in st["buckets"]
        )
        axis = ("context-length" if st.get("bucket_axis") == "context"
                else "document-position")
        lines.append(f"    {axis} buckets (dNLL): {bstr}")
    elif st.get("buckets_note"):
        lines.append(f"    buckets: {st['buckets_note']}")
    if st["worst_5"]:
        wstr = ", ".join(
            f"pos={w['pos']}(tok={w['tok']},{w['delta']:+.3f})"
            for w in st["worst_5"][:3]
        )
        lines.append(f"    top-3 degraded: {wstr}")
    return "\n".join(lines)


def resolve_env(env_extra):
    """The values a run will use for the keys this battery controls.

    Precedence is the run's own: an explicit `--env` wins, then a value inherited
    from the caller's shell, then the battery default.  The provenance record and
    the run have to resolve it the same way, or a resume check compares two
    different environments and refuses a resume that is in fact the same run.
    """
    out = {}
    for key, default in (("GPU_LAYER", "1"), ("KV", "q16")):
        out[key] = os.environ.get(key, default)
    out.update(env_extra)
    return out


def run_one(engine: Path, model_path: str, split_path: Path, dump_path: Path, env_extra: dict,
            prov=None):
    env = os.environ.copy()
    env.update(resolve_env(env_extra))
    env["MODEL"] = model_path
    env["PPL_DUMP"] = str(dump_path)
    t0 = time.monotonic()
    p = subprocess.run(
        [str(engine), "--ppl", str(split_path)],
        env=env,
        capture_output=True,
        text=True,
    )
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(
            f"engine exited {p.returncode} on {model_path} / {split_path.name}:\n{p.stderr[-800:]}"
        )
    res = parse_ppl_line(p.stdout)
    if not res:
        raise RuntimeError(
            f"could not parse PPL output on {model_path} / {split_path.name}:\n{p.stdout}\n{p.stderr[-400:]}"
        )
    res["wall_s"] = round(dt, 3)
    res["model"] = model_path
    res["split"] = split_path.name
    res["dump"] = str(dump_path)
    if prov is not None:
        res["provenance"] = prov
    return res


def main():
    ap = argparse.ArgumentParser(description="Stratified long-text PPL runner and paired dump analyzer")
    ap.add_argument("--selftest", action="store_true", help="Verify corpus manifest and stats unit tests (no GPU)")
    ap.add_argument("--compare", nargs=2, metavar=("DUMP_A", "DUMP_B"), help="Compare two PPL_DUMP files directly")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory with manifest.json and splits")
    ap.add_argument("--splits", default="", help="Comma-separated split names (default: all in manifest)")
    ap.add_argument("--engine", type=Path, default=DEFAULT_ENGINE, help="Path to engine_mm3 binary")
    ap.add_argument("--model", action="append", default=[], help="Model spec as label=path (repeatable)")
    ap.add_argument("--env", action="append", default=[], help="Global env KEY=VAL (repeatable)")
    ap.add_argument("--model-env", action="append", default=[], help="Per-model env label:KEY=VAL (repeatable)")
    ap.add_argument("--seq", type=int, default=0, help="Override SEQ env")
    ap.add_argument("--stride", type=int, default=-1, help="Override PPL_STRIDE env (0 = cold windows)")
    ap.add_argument("--stream", action="store_true", help="Set PPL_STREAM=1 (for RWKV continuous streaming)")
    ap.add_argument("--out", type=Path, default=Path("/tmp/eval_ppl"), help="Output directory for dumps and JSON")
    ap.add_argument("--resume", action="store_true", help="Reuse existing JSON + dump files in --out")
    ap.add_argument("--protocol", default=None,
                    help="per-container protocol manifest (default: "
                         "engine/eval/data/protocol.json)")
    ap.add_argument("--no-protocol", action="store_true",
                    help="ignore the manifest and run this battery's defaults")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(args.data_dir)

    if args.compare:
        pa, pb = Path(args.compare[0]), Path(args.compare[1])
        st = paired_stats(load_dump(pa), load_dump(pb))
        print(format_compare(pa.name, pb.name, st))
        return 0 if st["comparable"] else 1

    if not args.model:
        ap.error("provide --model label=path, --compare A B, or --selftest")

    manifest = load_manifest(args.data_dir)
    all_splits = {s["name"]: s for s in manifest["splits"]}
    if args.splits:
        want = [s.strip() for s in args.splits.split(",") if s.strip()]
        for w in want:
            if w not in all_splits:
                ap.error(f"unknown split '{w}'; available: {', '.join(all_splits)}")
        splits = [all_splits[w] for w in want]
    else:
        splits = manifest["splits"]

    global_env = {}
    for kv in args.env:
        if "=" not in kv:
            ap.error(f"bad --env '{kv}', expected KEY=VAL")
        k, v = kv.split("=", 1)
        global_env[k] = v
    if args.seq > 0:
        global_env["SEQ"] = str(args.seq)
    if args.stride >= 0:
        global_env["PPL_STRIDE"] = str(args.stride)
    if args.stream:
        global_env["PPL_STREAM"] = "1"

    per_model_env = {}
    for item in args.model_env:
        if ":" not in item or "=" not in item.split(":", 1)[1]:
            ap.error(f"bad --model-env '{item}', expected label:KEY=VAL")
        lbl, kv = item.split(":", 1)
        k, v = kv.split("=", 1)
        per_model_env.setdefault(lbl, {})[k] = v

    models = []
    for item in args.model:
        if "=" not in item:
            ap.error(f"bad --model '{item}', expected label=path")
        lbl, path = item.split("=", 1)
        models.append((lbl, path))

    args.out.mkdir(parents=True, exist_ok=True)
    results = {}  # (label, split_name) -> dict

    proto_rows = [] if args.no_protocol else load_protocol(args.protocol)
    manifest_path = args.data_dir / "manifest.json"
    for lbl, mpath in models:
        row, pattern = protocol_for(proto_rows, mpath)
        env_m = dict(row.get("env") or {})
        env_m.update(row.get("ppl", {}).get("env") or {})
        env_m.update(global_env)
        env_m.update(per_model_env.get(lbl, {}))
        if pattern:
            print(f"[protocol] {lbl}: {pattern}", flush=True)
        # One hash of the container and the binary per model, not per split.
        prov_m = provenance(str(args.engine), mpath, resolve_env(env_m),
                             {"battery": "ppl", "protocol_row": pattern},
                             data_paths=[manifest_path],
                             harness_files=[__file__,
                                            str(REPO / "engine" / "eval" /
                                                "evalkit.py")])
        for sp in splits:
            sname = sp["name"]
            spath = args.data_dir / sp["file"]
            jpath = args.out / f"{lbl}.{sname}.json"
            dpath = args.out / f"{lbl}.{sname}.dump"
            prov = json.loads(json.dumps(prov_m))
            prov["protocol"]["split"] = sname
            prov["data"] = data_records([manifest_path, spath])
            if args.resume and jpath.is_file() and dpath.is_file():
                cached = json.loads(jpath.read_text(encoding="utf-8"))
                old = cached.get("provenance")
                if old is None:
                    raise SystemExit(
                        f"refusing to resume {lbl}/{sname}: {jpath} has no provenance "
                        "record (written before this check existed); drop --resume "
                        "or use another --out")
                diffs = provenance_diff(old, prov)
                if diffs:
                    raise SystemExit(
                        f"refusing to resume {lbl}/{sname}: the run that wrote "
                        f"{jpath} differs ({'; '.join(diffs[:4])}).  A resume has to "
                        "be the same measurement; drop --resume or use another --out.")
                results[(lbl, sname)] = cached
                print(
                    f"[cached] {lbl:20s} {sname:10s} PPL={cached['ppl']:9.4f} "
                    f"nll={cached['nll']:.4f} tok={cached['tokens']} win={cached['windows']}",
                    flush=True,
                )
                continue
            print(f"[run]    {lbl:20s} {sname:10s} ...", end=" ", flush=True)
            res = run_one(args.engine, mpath, spath, dpath, env_m, prov)
            jpath.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            results[(lbl, sname)] = res
            print(
                f"PPL={res['ppl']:9.4f} nll={res['nll']:.4f} "
                f"tok={res['tokens']} win={res['windows']} ({res['wall_s']:.1f}s)",
                flush=True,
            )

    print("\n=== Summary (token-weighted across splits) ===")
    print(f"{'model':22s} {'tokens':>7s} {'w_nll':>8s} {'w_PPL':>10s} | " + " | ".join(f"{s['name']:>10s}" for s in splits))
    print("-" * (56 + 13 * len(splits)))
    summary = {"models": {}, "comparisons": {}}
    dumps_cache = {}
    for lbl, _ in models:
        tot_tok = 0
        tot_nll = 0.0
        cells = []
        per_sp = {}
        for sp in splits:
            sname = sp["name"]
            r = results[(lbl, sname)]
            rows = load_dump(Path(r["dump"]))
            dumps_cache[(lbl, sname)] = rows
            exact_nll = sum(x[2] for x in rows) / len(rows) if rows else r["nll"]
            tot_tok += len(rows) if rows else r["tokens"]
            tot_nll += exact_nll * (len(rows) if rows else r["tokens"])
            cells.append(f"{r['ppl']:10.4f}")
            per_sp[sname] = r
        wnll = tot_nll / tot_tok
        wppl = math.exp(wnll)
        print(f"{lbl:22s} {tot_tok:7d} {wnll:8.4f} {wppl:10.4f} | " + " | ".join(cells))
        summary["models"][lbl] = {"tokens": tot_tok, "weighted_nll": wnll,
                                   "weighted_ppl": wppl, "splits": per_sp,
                                   "provenance": prov_m}

    if len(models) >= 2:
        base_lbl = models[0][0]
        print(f"\n=== Paired Comparisons vs {base_lbl} ===")
        for lbl, _ in models[1:]:
            all_a, all_b = [], []
            group_lens, bad_splits = [], []
            comp_entry = {"splits": {}}
            for sp in splits:
                sname = sp["name"]
                ra = dumps_cache[(base_lbl, sname)]
                rb = dumps_cache[(lbl, sname)]
                st = paired_stats(ra, rb)
                comp_entry["splits"][sname] = st
                print(f"[{sname}]")
                print(format_compare(base_lbl, lbl, st))
                if st["comparable"]:
                    all_a.extend(ra)
                    all_b.extend(rb)
                    group_lens.append(len(ra))
                else:
                    bad_splits.append(sname)
            if bad_splits:
                print("[ALL SPLITS COMBINED] skipped: incomparable split(s): %s"
                      % ", ".join(bad_splits))
                comp_entry["aggregate_skipped"] = bad_splits
            elif all_a and len(all_a) == len(all_b):
                st_all = paired_stats(all_a, all_b, aggregate=True,
                                      groups=group_lens)
                comp_entry["aggregate"] = st_all
                print("[ALL SPLITS COMBINED]")
                print(format_compare(base_lbl, lbl, st_all))
            summary["comparisons"][f"{lbl}_vs_{base_lbl}"] = comp_entry

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
