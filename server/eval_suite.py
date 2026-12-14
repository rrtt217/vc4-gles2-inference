#!/usr/bin/env python3
"""Fixed evaluation suite for the MiniMind3 GLES2 server (backlog P1-5).

This scores the **HTTP surface** of a live server: the deterministic routes,
tool routing, multi-turn plumbing, a long prompt, SSE framing, and a malformed
body.  It prints a table and writes JSON so two runs can be diffed.

    python3 server/eval_suite.py --base http://127.0.0.1:8011 --out eval.json
    python3 server/eval_suite.py --base http://127.0.0.1:8011 --ifeval \
        --container models/minimind3/minimind3.q8.mmcf

Model *quality* is not this file's job and never was: the cases that used to ask
whether the reply mentioned MiniMind or contained a "2" were impressions, which
is what `engine/eval/` exists to replace.  `--ifeval` is the bridge: it runs the
shipped instruction cases over HTTP and scores them with the batteries' own
checks, presets, protocol manifest and summary, so the server path and the
per-process path are judged by one vocabulary.  It needs the checkout
(`engine/eval/`) and `--container` (a server model id is not a path), and it is
slow on the board.  The attempts it writes are in the battery's format, so
`eval_ifeval.py --compare` judges the two paths against each other.

Marks are deliberately strict: a case passes only when the assertion holds.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

RESULTS = []


def http(base, method, path, body=None, timeout=240):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            dt = time.time() - t0
            try:
                return r.status, json.loads(raw), dt, raw
            except json.JSONDecodeError:
                return r.status, raw, dt, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        dt = time.time() - t0
        try:
            return e.code, json.loads(raw), dt, raw
        except json.JSONDecodeError:
            return e.code, raw, dt, raw
    except Exception as e:  # noqa: BLE001 - network errors are results too
        return 0, {"error": str(e)}, time.time() - t0, ""


def cma_free_kb():
    """CmaFree is the real GPU-memory signal on this board; absent elsewhere."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("CmaFree:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def record(name, ok, detail="", seconds=None, extra=None):
    RESULTS.append({"case": name, "ok": bool(ok), "detail": str(detail)[:400],
                    "seconds": round(seconds, 2) if seconds is not None else None,
                    "extra": extra or {}})
    mark = "PASS" if ok else "FAIL"
    t = f"{seconds:6.2f}s " if seconds is not None else "        "
    print(f"  {mark}  {t}{name}  {'' if ok else '-> ' + str(detail)[:160]}")


def text_of(resp):
    try:
        return resp["choices"][0]["message"].get("content") or ""
    except Exception:
        return ""


def http_sampling(sampling):
    """A battery sampling dict as the request fields the server reads.

    Only the knobs the preset names are sent, so a knob the battery leaves to the
    engine's own default stays at that default here: the server's fallback
    temperature (0.8) is not the CLI's (1.0), and every preset names a
    temperature or is greedy.  `greedy` is temperature 0 -- the engine treats a
    zero temperature as greedy on every path, which is what the worker-vs-CLI
    matrix measured.
    """
    if sampling.get("greedy"):
        return {"temperature": 0}
    out = {}
    for key, field in (("temp", "temperature"), ("top-p", "top_p"),
                       ("top-k", "top_k"), ("repeat-penalty", "repetition_penalty")):
        if key in sampling:
            out[field] = sampling[key]
    return out


def run_ifeval(a, base):
    """Score the shipped instruction cases over HTTP with engine/eval's own kit.

    The checks, the presets, the protocol manifest and the summary are imported,
    never copied: a second vocabulary here is how a server run and a battery run
    stop meaning the same thing.  The protocol is the battery's too -- preset,
    seed count and system prompt come from the row that matches the container
    the server is serving -- so this is the battery's measurement over another
    transport, and the attempts it writes are the battery's format, which is
    what `eval_ifeval.py --compare` reads to judge the two paths against each
    other.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    evaldir = os.path.join(os.path.dirname(here), "engine", "eval")
    if not os.path.isdir(evaldir):
        record("ifeval not run", False,
               "--ifeval needs the checkout (engine/eval/); this directory does "
               "not have it")
        return
    sys.path.insert(0, evaldir)
    from eval_ifeval import DEFAULT_SYSTEM, PRESETS, run_checks, summarize
    from evalkit import (container_seq, file_sha256, is_rwkv_container,
                         load_jsonl, load_protocol, protocol_for)

    # Which container is behind --model?  A server id comes from --model-id or
    # from the file name, so it cannot be mapped back to a path; --container
    # names it, and a /v1/models that ever carries a path wins over the flag.
    path = a.container
    if not path:
        code, body, _, _ = http(base, "GET", "/v1/models", timeout=15)
        entries = body.get("data") if isinstance(body, dict) else None
        for m in entries or []:
            if isinstance(m, dict) and m.get("id") == a.model and m.get("path"):
                path = m["path"]
    if not path or not os.path.exists(path):
        record("ifeval not run", False,
               "cannot tell which container serves %r: pass --container PATH "
               "(a server model id is not a path)" % a.model)
        return

    cases = load_jsonl(os.path.join(evaldir, "data", "ifeval.jsonl"))
    row, pattern = protocol_for(load_protocol(), path)

    # The battery's protocol has to be the server's too, or these attempts are a
    # different measurement -- a forced window was exactly the divergence the
    # worker path had.  The window and the KV packing are what the engine
    # reports over /health; a row that asks for anything else (pocket's grid,
    # BitCPM's f32 rms store) is refused, because the server has no switch for
    # it.  GPU_LAYER is not reported at all, so it is stated and not checked.
    want = {"GPU_LAYER": "1", "KV_PACK": "16"}
    want.update(row.get("env") or {})
    code, body, _, _ = http(base, "GET", "/health", timeout=15)
    stats = (body.get("engine") or {}) if isinstance(body, dict) else {}
    expect_seq = int(want.get("SEQ") or container_seq(path) or 0)
    served_seq, served_kv = stats.get("seq"), stats.get("kv_pack")
    if served_seq is None or served_kv is None:
        record("ifeval not run", False,
               "/health does not report the engine's window and KV packing "
               "(engine stats: %s), so the protocol cannot be confirmed"
               % sorted(stats))
        return
    if expect_seq and int(served_seq) != expect_seq:
        record("ifeval not run", False,
               "the server runs at SEQ=%s but this protocol is SEQ=%d (the "
               "container declares %s): restart it with --seq %d, a forced window "
               "is a different measurement"
               % (served_seq, expect_seq, container_seq(path), expect_seq))
        return
    expect_kv = int(want.get("KV_PACK") or 0)
    if int(served_kv) != expect_kv:
        record("ifeval not run", False,
               "the server runs KV_PACK=%s but this protocol is KV_PACK=%d: "
               "restart it with --kv-pack %d"
               % (served_kv, expect_kv, expect_kv))
        return
    cannot = sorted(k for k in want if k not in ("SEQ", "KV_PACK", "GPU_LAYER"))
    if cannot:
        record("ifeval not run", False,
               "protocol row %s asks for %s, which the server has no switch for; "
               "run eval_ifeval.py against the container directly"
               % (pattern, ", ".join(cannot)))
        return
    # http_api.py clamps max_tokens to 256; a case above it would be cut short
    # here and not in the battery.
    over = [(c["id"], int(c.get("gen", 160))) for c in cases
            if int(c.get("gen", 160)) > 256]
    if over:
        record("ifeval not run", False,
               "the server clamps max_tokens to 256 but %d case(s) ask for more "
               "(%s): the replies would be cut short" % (len(over), over[:3]))
        return

    if_row = row.get("ifeval") or {}
    preset = a.ifeval_preset or if_row.get("preset") or "auto"
    if preset == "auto":
        preset = "rwkv" if is_rwkv_container(path) else "minimind"
    if preset not in PRESETS:
        record("ifeval not run", False,
               "protocol row %s names preset %r, which engine/eval does not have "
               "(known: %s)" % (pattern, preset, ", ".join(sorted(PRESETS))))
        return
    seeds = (a.ifeval_seeds if a.ifeval_seeds is not None
             else int(if_row.get("seeds", 3)))
    system = if_row.get("system") or DEFAULT_SYSTEM
    sampling = dict(PRESETS[preset])
    fields = http_sampling(sampling)
    print("== instruction cases over HTTP (%d cases x %d seeds, engine/eval's "
          "checks)" % (len(cases), seeds))
    print("   container %s  protocol %s"
          % (path, pattern or "none (battery defaults)"))
    print("   preset %s  sampling %s  system %r" % (preset, sampling, system))
    print("   window %d  KV_PACK %d  (GPU_LAYER is not reported over HTTP; the "
          "battery runs GPU_LAYER=1)" % (expect_seq, expect_kv))
    print("   (these measure the model, not the HTTP surface: a failure here is a")
    print("    model result, and the surface verdict is the cases above)")
    rows = []
    for case in cases:
        for seed in range(seeds):
            req = {"model": a.model,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": case["prompt"]}],
                   "max_tokens": int(case.get("gen", 160)), "seed": seed}
            req.update(fields)
            code, resp, dt, _ = http(base, "POST", "/v1/chat/completions", req)
            text = text_of(resp) if code == 200 else None
            if text is None:
                detail = "http %s: %s" % (code, str(resp)[:200])
                r = {"id": case["id"], "seed": seed, "error": detail,
                     "pass": False,
                     "bad": [{"kind": "engine", "detail": detail}],
                     "lang": case.get("lang", "en")}
            else:
                bad = run_checks(case["checks"], text)
                r = {"id": case["id"], "seed": seed, "text": text,
                     "pass": not bad, "bad": bad,
                     "ms": round(dt * 1000.0, 1), "lang": case.get("lang", "en")}
            rows.append(r)
            record("ifeval %s seed %d" % (case["id"], seed), r["pass"],
                   r["bad"][:2] if r["bad"] else "", dt,
                   {"text": text, "seed": seed,
                    "checks": [c["kind"] for c in case["checks"]]})

    if a.attempts:
        attempts = a.attempts
    elif a.out:
        attempts = (a.out[:-5] if a.out.endswith(".json") else a.out) + ".attempts.jsonl"
    else:
        attempts = "/tmp/eval_suite_ifeval.attempts.jsonl"
    with open(attempts, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(attempts.replace(".attempts.jsonl", ".provenance.json"),
              "w", encoding="utf-8") as f:
        json.dump({"base": a.base, "model": a.model,
                   "container": {"path": os.path.abspath(path),
                                 "sha256": file_sha256(path)},
                   "protocol": {"row": pattern, "preset": preset,
                                "sampling": {k: sampling[k] for k in sorted(sampling)},
                                "seeds": seeds, "system": system,
                                "seq": expect_seq, "kv_pack": expect_kv,
                                "unverified": ["GPU_LAYER"]}},
                  f, ensure_ascii=False, indent=1, sort_keys=True)
    s = summarize(rows)
    print("  cases %d  attempts %d  pass %.3f  95%% CI [%.3f, %.3f]  hard-pass "
          "%.3f  seeds %s" % (s["cases"], s["attempts"], s["pass_rate"],
                              s["pass_ci95"][0], s["pass_ci95"][1],
                              s["hard_pass"], s["seeds"]))
    if s["by_kind"]:
        print("  failed checks: %s" % "  ".join(
            "%s %d" % (k, v) for k, v in sorted(s["by_kind"].items())))
    if s.get("by_lang"):
        print("  by lang: %s" % "  ".join("%s %.3f" % (k, v)
                                          for k, v in sorted(s["by_lang"].items())))
    print("  attempts written to %s (the battery's format: "
          "`eval_ifeval.py --compare` judges this path against a battery run)"
          % attempts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8011")
    ap.add_argument("--out", default="")
    ap.add_argument("--skip-model", action="store_true", help="only run deterministic cases")
    ap.add_argument("--ifeval", action="store_true",
                    help="also score the shipped instruction cases over HTTP with "
                         "engine/eval's own checks, presets, protocol manifest and "
                         "summary (needs the checkout and --container; slow on "
                         "the board)")
    ap.add_argument("--container", default=None,
                    help="the container the server is serving: --ifeval resolves "
                         "its protocol row from this path (a server model id is "
                         "not a path)")
    ap.add_argument("--ifeval-preset", default=None,
                    help="override the protocol row's preset for --ifeval "
                         "(default: the row's, else auto)")
    ap.add_argument("--ifeval-seeds", type=int, default=None,
                    help="override the protocol row's seed count for --ifeval "
                         "(default: the row's, else 3)")
    ap.add_argument("--attempts", default=None,
                    help="where --ifeval writes its attempts in the battery's "
                         "format (default: next to --out, else "
                         "/tmp/eval_suite_ifeval.attempts.jsonl)")
    ap.add_argument("--model", default="minimind3-64m")
    ap.add_argument("--baseline", default="", help="previous eval JSON to diff against")
    a = ap.parse_args()
    base = a.base.rstrip("/")
    cma_start = cma_free_kb()

    print(f"== liveness  {base}")
    code, body, dt, _ = http(base, "GET", "/health", timeout=15)
    record("health", code == 200 and isinstance(body, dict) and body.get("status") == "ok", body, dt)

    print("== deterministic routes (no model)")
    code, body, dt, _ = http(base, "GET", "/status", timeout=15)
    record("/status returns host", code == 200 and body.get("ok") and body["result"].get("host"), body, dt)
    code, body, dt, _ = http(base, "GET", "/time", timeout=15)
    record("/time returns iso", code == 200 and re.match(r"\d{4}-\d\d-\d\dT", str(body.get("result", {}).get("iso", ""))), body, dt)
    code, body, dt, _ = http(base, "GET", "/math?expr=256*37", timeout=15)
    record("/math 256*37 == 9472", code == 200 and body.get("result", {}).get("result") == 9472, body, dt)
    code, body, dt, _ = http(base, "GET", "/math?expr=1/0", timeout=15)
    record("/math rejects 1/0", code == 400 and body.get("ok") is False, body, dt)
    code, body, dt, _ = http(base, "POST", "/v1/tool",
                             {"name": "get_status_task", "arguments": {}}, timeout=15)
    record("/v1/tool alias -> system_status", code == 200 and body.get("tool") == "system_status", body, dt)
    code, body, dt, _ = http(base, "POST", "/v1/tool", {"name": "network_info"}, timeout=15)
    record("network_info has interfaces", code == 200 and "interfaces" in body.get("result", {}), body, dt)
    code, body, dt, _ = http(base, "POST", "/v1/tool", {"name": "df", "arguments": {}}, timeout=15)
    record("disk_usage alias -> usage", code == 200 and body["result"]["total_mb"] > 0, body, dt)

    print("== deterministic chat routing")
    tool = {"type": "function", "function": {
        "name": "calculate_math",
        "description": "Evaluate an arithmetic expression.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                       "required": ["expression"]}}}
    body_req = {"model": a.model, "messages": [{"role": "user", "content": "256*37"}],
                "tools": [tool], "tool_choice": "calculate_math"}
    code, resp, dt, _ = http(base, "POST", "/v1/chat/completions", body_req)
    tr = resp.get("tool_result", {}) if isinstance(resp, dict) else {}
    record("named tool_choice -> 9472", code == 200 and tr.get("result", {}).get("result") == 9472,
           resp, dt, {"no_model": True})

    if a.skip_model:
        if a.ifeval:
            print("  --ifeval needs the model path and --skip-model removed it: "
                  "the instruction cases did not run")
        return finish(a, cma_start)

    print("== model path (plumbing: the reply arrives, the template accepts it)")
    code, resp, dt, _ = http(base, "POST", "/v1/chat/completions", {
        "model": a.model,
        "messages": [{"role": "user", "content": "我在做一个树莓派项目。"},
                     {"role": "assistant", "content": "听起来不错。"},
                     {"role": "user", "content": "我该注意什么？"}],
        "max_tokens": 16, "temperature": 0})
    txt = text_of(resp)
    record("multi-turn produces text", code == 200 and len(txt.strip()) > 0,
           txt, dt, {"text": txt})

    filler = "树莓派是一块很小的电脑板。" * 20
    code, resp, dt, _ = http(base, "POST", "/v1/chat/completions", {
        "model": a.model,
        "messages": [{"role": "user", "content": filler + "\n只回答两个字：收到"}],
        "max_tokens": 8, "temperature": 0})
    txt = text_of(resp)
    usage = resp.get("usage", {}) if isinstance(resp, dict) else {}
    record("long prompt survives", code == 200 and len(txt.strip()) > 0, txt, dt,
           {"prompt_tokens": usage.get("prompt_tokens")})

    code, resp, dt, _ = http(base, "POST", "/v1/chat/completions", {
        "model": a.model, "messages": [{"role": "user", "content": "说一句话"}],
        "max_tokens": 8, "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True}})
    raw = resp if isinstance(resp, str) else json.dumps(resp)
    record("streaming has [DONE] + usage", "data: [DONE]" in raw and '"usage"' in raw,
           raw[-200:], dt)

    if a.ifeval:
        run_ifeval(a, base)

    print("== validation")
    req = urllib.request.Request(base + "/v1/chat/completions", data=b"{not json",
                                 method="POST", headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=15)
        record("malformed body rejected", False, "accepted")
    except urllib.error.HTTPError as e:
        record("malformed body rejected", e.code == 400, f"http={e.code}")

    return finish(a, cma_start)


def finish(a, cma_start=None):
    total = len(RESULTS)
    passed = sum(1 for r in RESULTS if r["ok"])
    quality = [r for r in RESULTS if r["case"].startswith("ifeval ")]
    surface = [r for r in RESULTS if not r["case"].startswith("ifeval ")]
    print(f"\n{passed}/{total} passed")
    if quality:
        print("http surface: %d/%d passed; instruction cases: %d/%d passed "
              "(a model result)" % (sum(1 for r in surface if r["ok"]), len(surface),
                                    sum(1 for r in quality if r["ok"]), len(quality)))
    slow = [r for r in RESULTS if r["seconds"]]
    if slow:
        print("slowest:", ", ".join(f"{r['case']} {r['seconds']}s"
                                    for r in sorted(slow, key=lambda r: -r["seconds"])[:3]))
    cma_end = cma_free_kb()
    if cma_start is not None and cma_end is not None:
        print(f"CmaFree: {cma_start} KB before -> {cma_end} KB after")
    if a.baseline:
        try:
            prev = json.load(open(a.baseline, encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"baseline unreadable ({exc}); skipping diff")
        else:
            old = {c["case"]: c for c in prev.get("cases", [])}
            newly_failed = [r["case"] for r in RESULTS if not r["ok"] and old.get(r["case"], {}).get("ok")]
            fixed = [r["case"] for r in RESULTS if r["ok"] and old.get(r["case"]) and not old[r["case"]]["ok"]]
            slower = []
            for r in RESULTS:
                o = old.get(r["case"])
                if o and r["seconds"] and o.get("seconds"):
                    # Sub-second timings are dominated by scheduling noise.
                    if r["seconds"] < 1.0 and o["seconds"] < 1.0:
                        continue
                    ratio = r["seconds"] / o["seconds"]
                    if ratio > 1.3:
                        slower.append((r["case"], o["seconds"], r["seconds"], ratio))
            print(f"diff vs {a.baseline}: {len(newly_failed)} newly failing, {len(fixed)} fixed, "
                  f"{len(slower)} slower by >30%")
            for case in newly_failed:
                print("  REGRESSED:", case)
            for case in fixed:
                print("  FIXED:", case)
            for case, before, after, ratio in slower:
                print(f"  SLOWER: {case} {before}s -> {after}s ({ratio:.2f}x)")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"base": a.base, "passed": passed, "total": total,
                       "cma_free_kb_start": cma_start, "cma_free_kb_end": cma_end,
                       "cases": RESULTS},
                      f, ensure_ascii=False, indent=1)
        print("wrote", a.out)
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
