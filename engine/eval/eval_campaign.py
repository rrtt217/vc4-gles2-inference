#!/usr/bin/env python3
"""Run a reproducible battery campaign from one JSON manifest.

The individual batteries remain the source of truth for scoring; this only
plans and invokes them with one shared model list, output tree and report.
Each run owns its `<out>/<run-name>/` directory so resume checks stay isolated,
and a final `report.md` is rendered from the summaries with eval_report.py.

    python3 engine/eval/eval_campaign.py --config campaign.json
    python3 engine/eval/eval_campaign.py --config campaign.json --plan
    python3 engine/eval/eval_campaign.py --out-dir DIR --report-only
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

from evalkit import file_sha256
import eval_report

BATTERIES = {
    "mc": "bench_mc.py",
    "ifeval": "eval_ifeval.py",
    "translate": "eval_translate.py",
    "ppl": "eval_ppl.py",
}
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def normalize_config(cfg):
    if not isinstance(cfg, dict) or cfg.get("version") != 1:
        raise SystemExit("campaign config must be a JSON object with version=1")
    models = cfg.get("models")
    if (not isinstance(models, list) or not models or
            not all(isinstance(m, str) and "=" in m for m in models)):
        raise SystemExit("campaign models must be a non-empty list of NAME=PATH strings")
    runs = cfg.get("runs")
    if not isinstance(runs, list) or not runs:
        raise SystemExit("campaign runs must be a non-empty list")
    out = cfg.get("out", "/tmp/eval_campaign")
    if not isinstance(out, str) or not out:
        raise SystemExit("campaign out must be a path string")
    env = cfg.get("env") or {}
    if not isinstance(env, dict):
        raise SystemExit("campaign env must be an object of KEY: VALUE")
    engine = cfg.get("engine", os.path.join(ROOT, "engine", "engine_mm3"))
    if not isinstance(engine, str):
        raise SystemExit("campaign engine must be a path string")
    seen = set()
    norm_runs = []
    for run in runs:
        if not isinstance(run, dict):
            raise SystemExit("each campaign run must be an object")
        name = run.get("name")
        battery = run.get("battery")
        args = run.get("args") or []
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise SystemExit("run name must match [A-Za-z0-9_.-]+: %r" % (name,))
        if name in seen:
            raise SystemExit("duplicate campaign run name: %s" % name)
        seen.add(name)
        if battery not in BATTERIES:
            raise SystemExit("run %s: unknown battery %r (known: %s)"
                             % (name, battery, ", ".join(sorted(BATTERIES))))
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise SystemExit("run %s: args must be a list of strings" % name)
        if any(a in ("--out", "--engine", "--model") for a in args):
            raise SystemExit("run %s: --out/--engine/--model are managed by the campaign"
                             % name)
        norm_runs.append({"name": name, "battery": battery, "args": list(args)})
    return {
        "version": 1,
        "out": out,
        "engine": engine,
        "models": list(models),
        "env": {str(k): str(v) for k, v in env.items()},
        "runs": norm_runs,
    }


def build_plan(cfg, resume=False):
    cfg = normalize_config(cfg)
    out_root = cfg["out"] if os.path.isabs(cfg["out"]) else os.path.join(ROOT, cfg["out"])
    engine = cfg["engine"] if os.path.isabs(cfg["engine"]) else os.path.join(ROOT, cfg["engine"])
    plan = []
    for run in cfg["runs"]:
        cmd = [sys.executable, os.path.join(HERE, BATTERIES[run["battery"]])]
        for spec in cfg["models"]:
            cmd += ["--model", spec]
        cmd += ["--out", os.path.join(out_root, run["name"])]
        cmd += ["--engine", engine]
        for key, value in sorted(cfg["env"].items()):
            cmd += ["--env", "%s=%s" % (key, value)]
        cmd += run["args"]
        if resume:
            cmd += ["--resume"]
        plan.append({
            "name": run["name"],
            "battery": run["battery"],
            "out": os.path.join(out_root, run["name"]),
            "cmd": cmd,
        })
    return cfg, out_root, engine, plan


def run_plan(cfg_path, resume=False, keep_going=False, report_only=False,
             plan_only=False, out_override=None):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if out_override:
        cfg["out"] = out_override
    cfg, out_root, engine, plan = build_plan(cfg, resume=resume)
    if plan_only:
        for item in plan:
            print("[%s] %s" % (item["name"], shlex.join(item["cmd"])))
        return 0
    os.makedirs(out_root, exist_ok=True)
    record = {
        "version": 1,
        "config": os.path.abspath(cfg_path),
        "config_sha256": file_sha256(cfg_path),
        "engine": engine,
        "models": cfg["models"],
        "runs": [],
    }
    if not report_only:
        failed = False
        for item in plan:
            t0 = time.time()
            print("== campaign %s (%s) ==" % (item["name"], item["battery"]),
                  flush=True)
            print("   " + shlex.join(item["cmd"]), flush=True)
            rc = subprocess.run(item["cmd"], cwd=ROOT).returncode
            entry = {"name": item["name"], "battery": item["battery"],
                     "out": item["out"], "cmd": item["cmd"], "rc": rc,
                     "wall_s": round(time.time() - t0, 3)}
            record["runs"].append(entry)
            with open(os.path.join(out_root, "campaign.json"), "w",
                      encoding="utf-8") as fh:
                json.dump(record, fh, ensure_ascii=False, indent=2, sort_keys=True)
            if rc != 0:
                print("campaign: %s exited %d" % (item["name"], rc),
                      file=sys.stderr)
                failed = True
                if not keep_going:
                    break
        if failed:
            return 1
    docs = eval_report.load_docs([out_root])
    text = eval_report.render(docs, "Evaluation campaign: " + os.path.basename(out_root))
    report_path = os.path.join(out_root, "report.md")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    print("campaign report: %s" % report_path)
    return 0


def selftest():
    cfg = {
        "version": 1,
        "out": "/tmp/campaign_test",
        "models": ["m1=models/a.mmcf", "m2=models/b.mmcf"],
        "env": {"GPU_LAYER": "1", "KV_PACK": "16"},
        "runs": [
            {"name": "mc_mcf", "battery": "mc",
             "args": ["--data", "engine/eval/data/mc_zh.jsonl"]},
            {"name": "translate", "battery": "translate", "args": []},
        ],
    }
    norm, _, _, plan = build_plan(cfg, resume=True)
    bad = []
    if len(plan) != 2 or plan[0]["out"] != "/tmp/campaign_test/mc_mcf":
        bad.append("run output directories are not per-run")
    cmd = plan[0]["cmd"]
    if cmd.count("--model") != 2 or "--resume" not in cmd:
        bad.append("model list/resume not forwarded")
    if "--env" not in cmd or cmd.count("--env") != 2:
        bad.append("campaign env not forwarded")
    for broken in (
        dict(cfg, version=2),
        dict(cfg, runs=[{"name": "a", "battery": "nope", "args": []}]),
        dict(cfg, runs=[{"name": "a/b", "battery": "mc", "args": []}]),
        dict(cfg, runs=[{"name": "x", "battery": "mc", "args": ["--out", "x"]}]),
    ):
        try:
            build_plan(broken)
            bad.append("invalid config accepted")
        except SystemExit:
            pass
    for line in bad:
        print("FAIL  %s" % line)
    print("eval_campaign selftest: %s" % ("ok" if not bad else "%d problem(s)" % len(bad)))
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="campaign JSON manifest")
    ap.add_argument("--out-dir", default=None,
                    help="override config out (or the tree for --report-only)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--plan", action="store_true", help="print commands, run nothing")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    if args.report_only:
        if not args.out_dir:
            raise SystemExit("--report-only needs --out-dir")
        out_root = os.path.abspath(args.out_dir)
        docs = eval_report.load_docs([out_root])
        text = eval_report.render(docs, "Evaluation campaign: " +
                                  os.path.basename(out_root))
        report_path = os.path.join(out_root, "report.md")
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write(text)
        print("campaign report: %s" % report_path)
        return 0
    if not args.config:
        raise SystemExit("--config is required (or use --selftest)")
    return run_plan(args.config, resume=args.resume, keep_going=args.keep_going,
                    plan_only=args.plan, out_override=args.out_dir)


if __name__ == "__main__":
    sys.exit(main())
