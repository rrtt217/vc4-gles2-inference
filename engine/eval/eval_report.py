#!/usr/bin/env python3
"""Render markdown result tables from the batteries' summary JSON files.

The batteries write machine-readable summaries; docs/evaluation.md used to be
filled by hand from console output, which is how a `--seeds 3` command ended up
described as the 2-seed table.  This reads one or more output directories (or
specific summary files) and emits the same rows the document quotes, grouped by
battery and protocol mode.

    python3 engine/eval/eval_report.py --dir /tmp/eval_mc /tmp/eval_if \
        --out /tmp/eval_tables.md
"""
import argparse
import json
import os
import sys


def summary_files(paths):
    out = []
    for path in paths:
        if os.path.isdir(path):
            for dirpath, dirnames, filenames in os.walk(path):
                dirnames.sort()
                for name in sorted(filenames):
                    if name == "summary.json" or name.endswith(".summary.json"):
                        out.append(os.path.join(dirpath, name))
        else:
            out.append(path)
    return sorted(set(out))


def load_docs(paths):
    docs = []
    for path in summary_files(paths):
        try:
            with open(path, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, ValueError) as e:
            print("warning: skip %s: %s" % (path, e), file=sys.stderr)
            continue
        docs.append((path, doc))
    return docs


def fmt(x, digits=3):
    if x is None:
        return "-"
    return ("%." + str(digits) + "f") % x


def fmt_ci(val, ci, digits=3):
    if val is None:
        return "-"
    if not ci or len(ci) != 2:
        return fmt(val, digits)
    return "%s [%s, %s]" % (fmt(val, digits), fmt(ci[0], digits),
                            fmt(ci[1], digits))


def row_table(headers, rows):
    if not rows:
        return "_no rows_\n"
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
    return "\n".join(lines) + "\n"


def provenance_battery(doc):
    prov = doc.get("provenance") or {}
    proto = prov.get("protocol") or {}
    if proto.get("battery"):
        return proto["battery"]
    mode = proto.get("mode")
    if mode in ("mcf", "cloze"):
        return "mc"
    return None


def model_label(doc):
    if doc.get("model"):
        return doc["model"]
    prov = doc.get("provenance") or {}
    mpath = (prov.get("model") or {}).get("path", "")
    base = os.path.basename(mpath)
    if base.endswith(".mmcf"):
        base = base[:-5]
    return base or "?"


def render(docs, title="Evaluation summary"):
    sections = {
        "mc": {}, "ifeval": [], "translate": [], "ppl": [],
    }
    ppl_comparisons = []
    for path, doc in docs:
        # eval_ppl writes one aggregate summary for all models.
        if isinstance(doc.get("models"), dict) and "comparisons" in doc:
            for model, m in sorted(doc["models"].items()):
                if "weighted_ppl" in m:
                    sections["ppl"].append((model, m))
            for cname, entry in sorted(doc.get("comparisons", {}).items()):
                for split, st in sorted((entry.get("splits") or {}).items()):
                    ppl_comparisons.append((cname, split, st))
                if "aggregate" in entry:
                    ppl_comparisons.append((cname, "all splits", entry["aggregate"]))
            continue
        if not isinstance(doc, dict):
            continue
        battery = provenance_battery(doc)
        if battery == "mc":
            proto = (doc.get("provenance") or {}).get("protocol") or {}
            mode = proto.get("mode", "mcf")
            shots = proto.get("shots", 0) or 0
            key = "cloze" if mode == "cloze" else (
                "mcf" + (":shots=%d" % shots if shots else ""))
            sections["mc"].setdefault(key, []).append(doc)
        elif battery in ("ifeval", "translate"):
            sections[battery].append(doc)
        elif battery == "ppl" and "ppl" in doc:
            sections["ppl"].append((doc.get("model", "?"), doc))

    out = ["# %s" % title, ""]
    # --- multiple choice ----------------------------------------------------
    if sections["mc"]:
        for key in sorted(sections["mc"]):
            rows = []
            cloze = key == "cloze"
            for d in sorted(sections["mc"][key], key=model_label):
                if cloze:
                    rows.append([
                        model_label(d), d.get("n", 0), d.get("errors", 0),
                        d.get("windowed", 0), d.get("boundary_items", 0),
                        fmt_ci(d.get("acc_raw"), d.get("acc_raw_ci95")),
                        fmt_ci(d.get("acc_norm"), d.get("acc_norm_ci95")),
                        fmt_ci(d.get("acc_pmi"), d.get("acc_pmi_ci95")),
                    ])
                else:
                    rows.append([
                        model_label(d), d.get("n", 0), d.get("errors", 0),
                        fmt_ci(d.get("acc"), d.get("acc_ci95")),
                        fmt_ci(d.get("acc_cal"), d.get("acc_cal_ci95")),
                        fmt_ci(d.get("fmt"), d.get("fmt_ci95")),
                        fmt(d.get("p_gold")),
                    ])
            out += ["## Multiple choice (%s)" % key, ""]
            if cloze:
                out.append(row_table(
                    ["model", "n", "errors", "windowed", "boundary items",
                     "acc_raw", "acc_norm", "acc_pmi"], rows))
            else:
                out.append(row_table(
                    ["model", "n", "errors", "acc", "acc_cal", "fmt", "p_gold"],
                    rows))
    # --- instruction following ----------------------------------------------
    if sections["ifeval"]:
        rows = []
        for d in sorted(sections["ifeval"], key=model_label):
            rows.append([
                model_label(d), d.get("cases", 0), d.get("attempts", 0),
                d.get("errors", 0),
                fmt_ci(d.get("pass_rate"), d.get("pass_ci95")),
                fmt(d.get("hard_pass")),
            ])
        out += ["## Instruction following", "",
                row_table(["model", "cases", "attempts", "errors", "pass-rate",
                           "hard-pass"], rows)]
    # --- translation --------------------------------------------------------
    if sections["translate"]:
        rows = []
        for d in sorted(sections["translate"], key=model_label):
            rows.append([
                model_label(d), d.get("n", 0), d.get("errors", 0),
                fmt_ci(d.get("chrf"), d.get("chrf_ci95")),
                fmt(d.get("exact")), d.get("usable", 0),
            ])
        out += ["## Translation", "",
                row_table(["model", "n", "errors", "chrF", "exact", "usable"],
                          rows)]
    # --- perplexity ---------------------------------------------------------
    if sections["ppl"]:
        split_names = []
        for _, m in sections["ppl"]:
            for sname in sorted((m.get("splits") or {}).keys()):
                if sname not in split_names:
                    split_names.append(sname)
        rows = []
        for model, m in sorted(sections["ppl"], key=lambda x: x[0]):
            splits = m.get("splits") or {}
            rows.append([model, m.get("tokens", 0),
                         fmt(m.get("weighted_ppl"), 4)] +
                        [fmt((splits.get(s) or {}).get("ppl"), 4)
                         for s in split_names])
        out += ["## Perplexity (token-weighted across splits)", "",
                row_table(["model", "tokens", "weighted PPL"] + split_names, rows)]
        if ppl_comparisons:
            crow = []
            for cname, scope, st in ppl_comparisons:
                if not st.get("comparable"):
                    crow.append([cname, scope, "not comparable",
                                 st.get("reason", "")])
                    continue
                ci = st.get("ci95_rel_ppl_pct") or [None, None]
                crow.append([
                    cname, scope, st.get("tokens", 0),
                    fmt(st.get("ppl_a"), 4), fmt(st.get("ppl_b"), 4),
                    fmt(st.get("delta_nll"), 5),
                    "%+.2f%% [%+.2f%%, %+.2f%%]" % (
                        st.get("rel_ppl_pct", 0.0), ci[0], ci[1]),
                ])
            out += ["### Paired perplexity comparisons", "",
                    row_table(["comparison", "scope", "tokens", "PPL A", "PPL B",
                               "dNLL", "relative PPL (%)"], crow)]
    return "\n".join(out).rstrip() + "\n"


def selftest():
    docs = [
        ("a", {
            "model": "m1", "n": 100, "errors": 0, "acc": 0.5,
            "acc_ci95": [0.4, 0.6], "acc_cal": 0.55, "fmt": 0.9,
            "p_gold": 0.48,
            "provenance": {"protocol": {"battery": "mc", "mode": "mcf", "shots": 0}},
        }),
        ("b", {
            "model": "m1", "cases": 24, "attempts": 48, "errors": 0,
            "pass_rate": 0.5, "pass_ci95": [0.4, 0.6], "hard_pass": 0.3,
            "provenance": {"protocol": {"battery": "ifeval"}},
        }),
        ("c", {
            "model": "m1", "n": 30, "errors": 0, "chrf": 0.4,
            "chrf_ci95": [0.35, 0.45], "exact": 0.2, "usable": 12,
            "provenance": {"protocol": {"battery": "translate"}},
        }),
        ("d", {
            "models": {"m1": {"tokens": 100, "weighted_ppl": 10.0,
                              "splits": {"zh": {"ppl": 9.0}}}},
            "comparisons": {"m2_vs_m1": {
                "splits": {"zh": {
                    "comparable": True, "tokens": 100, "ppl_a": 9.0,
                    "ppl_b": 8.0, "delta_nll": -0.1, "rel_ppl_pct": -10.0,
                    "ci95_rel_ppl_pct": [-12.0, -8.0],
                }},
            }},
        }),
    ]
    md = render(docs, "selftest")
    needed = ["## Multiple choice (mcf)", "0.500 [0.400, 0.600]",
              "## Instruction following", "## Translation",
              "## Perplexity", "| m1 | 100 | 10.0000 | 9.0000 |",
              "### Paired perplexity comparisons",
              "-10.00% [-12.00%, -8.00%]"]
    bad = [x for x in needed if x not in md]
    for x in bad:
        print("FAIL  report missing %r" % x)
    print("eval_report selftest: %s" % ("ok" if not bad else "%d problem(s)" % len(bad)))
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="*", help="battery output directories or summary JSON files")
    ap.add_argument("--dir", action="append", default=[], dest="extra_dirs")
    ap.add_argument("--out", default=None, help="write markdown here instead of stdout")
    ap.add_argument("--title", default="Evaluation summary")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    paths = list(args.extra_dirs) + list(args.dirs)
    if not paths:
        raise SystemExit("give one or more battery output directories or summary JSON files")
    text = render(load_docs(paths), args.title)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
