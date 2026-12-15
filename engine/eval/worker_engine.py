"""A generate/prefill client for the engine's worker protocol.

The eval batteries used to start one engine process per prompt.  On a Pi Zero a
start is ~15 s (container read, EGL context, 13 program links) on top of the
generation, so a 100-item battery paid 25 minutes for the process launches alone;
in one worker the container is read once and the programs compile once.

`chat()` mirrors the interface the batteries already use (text, error, ms), and
`run()` mirrors the prefill/LOGITS_OUT half and `ppl()` mirrors `--ppl`, so the
batteries default to one persistent worker; `--no-reuse-worker` restores the
per-request CLI path.
Prompts are sent as *messages* and rendered by the container's own template
when a system prompt is set; with no system prompt they are sent raw in
completion mode, matching the per-process CLI.

**Verified against the per-process path (2026-12-14, Iris Xe).**  Three containers
(MiniMind3 q8, MNN-Pocket qat, RWKV-7 q8r) x three presets (greedy, minimind,
rwkv) x three prompts, `--gen 24`, seed 7: 27 of 27 replies are byte-identical,
including the translation prompt with a newline that an earlier note recorded as
diverging.  Two real differences had to be fixed first, and both are in this file:
the worker forced `SEQ=512` while the per-process path uses the container's own
window (on MiniMind3 q8, whose window is 256, the same greedy prompt emits two
more tokens at 512), and it returned the reply as generated while the
per-process client strips the trailing newlines the engine prints after it.
The full earlier 27-run matrix has not been repeated on the board; a sampled
board matrix passed (below), and worker reuse is now the default, with
`--no-reuse-worker` kept as the per-request fallback.

`run()` was checked against `Engine.run()` on Iris Xe with MiniMind3 q8
(2026-12-15): chat and completion prompts return bit-identical token ids and
6400 float logits, via the worker's optional logits/tokens columns.
`ppl()` was checked the same way: single-window and two-window dumps are
row-identical to `Engine.ppl()`, and a chat request after a ppl op still works.
On Pi Zero with the cross-built binary (2026-12-15): MiniMind3 q8 greedy and
minimind-preset chat replies, LFM2.5 qad q4 lfm-preset chat, and RWKV-7 q8r
rwkv-preset chat (with `SEQ=512 PPL_STREAM=1`) are byte-identical between CLI
and worker.  MiniMind3 q8 prefill returns identical token ids and 6400 logits
(`maxdiff=0.0`), both paths' PPL dumps have identical 18 rows, and RWKV's
streaming PPL dumps have identical 23 rows; chat works after the ppl op in both
cases.  RWKV-7a 0.1B q8r (DeepEmbed) was sampled too: with
`SEQ=512 PPL_STREAM=1 RWKV_GPU=1`, the rwkv-preset chat reply and the 23-row
streaming PPL dump are identical, and chat still works after the ppl op.

The control lines are the same ones the server uses: `{"op":"load"}` to replace
the container, `{"op":"stats"}` for the numbers only the engine can see, and
`{"op":"cancel"}` is available but unused here.
"""

import base64
import json
import os
import select
import subprocess
import tempfile
import time

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evalkit import SAMPLING_FLAGS, read_floats, read_ints


# The batteries run the engine with cwd=ROOT (the repository root), because their
# `--model` paths are written relative to it.  The worker must use the same base or
# the same command line means two different files.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class WorkerEngine:
    def __init__(self, binary, model, env, system, sampling, timeout=None):
        self.binary = binary
        self.model = model
        self.system = system
        self.sampling = dict(sampling)
        unknown = sorted(set(self.sampling) - set(SAMPLING_FLAGS) - {"greedy"})
        if unknown:
            raise SystemExit("unknown sampling knob %r (known: %s)"
                             % (unknown, ", ".join(sorted(SAMPLING_FLAGS))))
        if timeout is None:
            try:
                timeout = float(os.environ.get("EVAL_TIMEOUT", "1800"))
            except ValueError:
                timeout = 1800.0
        self.timeout = float(timeout) if timeout and float(timeout) > 0 else None
        # A relative binary is resolved against the caller's directory first, then
        # against ROOT: the batteries pass an absolute default, but a hand-written
        # command may pass "./engine/engine_mm3" from either place.
        if not os.path.isabs(binary) and not os.path.exists(os.path.join(os.getcwd(), binary)):
            candidate = os.path.join(ROOT, binary)
            if os.path.exists(candidate):
                binary = candidate
        e = dict(os.environ)
        e.update(env or {})
        e["MODEL"] = model
        # No SEQ default: the container's own window is what the per-process path
        # uses, and a forced SEQ is a different measurement.  Measured on Xe with
        # MiniMind3 q8 (window 256): the same greedy prompt at SEQ=512 emits two
        # more tokens than at 256, so the two paths disagreed until this line went.
        self._err = tempfile.TemporaryFile()
        self.proc = subprocess.Popen([binary, "--worker"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self._err,
                                     bufsize=0, env=e, cwd=ROOT)
        self._outbuf = b""
        ready = self._next_event(timeout=300)
        if not ready or ready.get("event") != "ready":
            tail = self._stderr_tail()
            self._stop(kill=True)
            raise SystemExit("worker did not become ready: %r%s"
                             % (ready, ("\nstderr:\n" + tail) if tail else ""))
        self.template = ready.get("template", "chatml")

    # --- plumbing ---------------------------------------------------------
    def _stderr_tail(self, limit=2000):
        try:
            self._err.flush()
            self._err.seek(0)
            data = self._err.read().decode("utf-8", "replace")
            return data[-limit:].strip()
        except (OSError, ValueError):
            return ""

    def _stop(self, kill=False):
        if self.proc.poll() is None:
            if kill:
                self.proc.kill()
            else:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=5)
                except Exception:
                    pass

    def _next_event(self, timeout=None):
        if timeout is None:
            timeout = self.timeout or 1800.0
        deadline = time.time() + timeout
        while time.time() < deadline:
            if b"\n" in self._outbuf:
                raw, self._outbuf = self._outbuf.split(b"\n", 1)
                line = raw.decode("utf-8", "replace")
                if not line.strip():
                    continue
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
            wait = max(0.0, min(1.0, deadline - time.time()))
            r, _, _ = select.select([self.proc.stdout], [], [], wait)
            if not r:
                if self.proc.poll() is not None:
                    if b"\n" in self._outbuf:
                        continue
                    return None
                continue
            chunk = os.read(self.proc.stdout.fileno(), 65536)
            if not chunk:
                if b"\n" in self._outbuf:
                    continue
                return None
            self._outbuf += chunk
        return None

    def _send(self, line):
        self.proc.stdin.write(line.encode("utf-8"))
        self.proc.stdin.flush()

    def _sampling_columns(self, seed):
        s = self.sampling
        if s.get("greedy"):
            return "0", "1", 0
        temp = float(s.get("temp", 0.8))
        top_p = float(s.get("top-p", 0.9))
        top_k = int(s.get("top-k") or 0)
        return "%.6g" % temp, "%.6g" % top_p, top_k

    def _penalties(self):
        s = self.sampling
        def num(key):
            v = s.get(key)
            return "" if v is None else "%.6g" % float(v)
        return [num("repeat-penalty"), "", "", "", ""]

    # --- the interface the batteries use ----------------------------------
    def _prompt_columns(self, prompt):
        """(prompt column, messages column) for the request line."""
        if self.system is None:
            return (base64.b64encode(prompt.encode("utf-8")).decode("ascii"), "")
        messages = []
        if self.system:
            messages.append({"role": "system", "content": self.system})
        messages.append({"role": "user", "content": prompt})
        payload = base64.b64encode(
            json.dumps({"messages": messages}, ensure_ascii=False,
                       separators=(",", ":")).encode("utf-8")).decode("ascii")
        return "", payload

    def _lost_message(self):
        tail = self._stderr_tail()
        if self.proc.poll() is None:
            self._stop(kill=True)
            msg = "worker timeout after %ss (killed)" % self.timeout
        else:
            msg = "worker exited (rc %s)" % self.proc.poll()
        if tail:
            msg += ": " + tail
        return msg

    def chat(self, prompt, gen, seed):
        prompt_col, payload = self._prompt_columns(prompt)
        temp, top_p, top_k = self._sampling_columns(seed)
        cols = [prompt_col, str(int(gen)), temp, top_p, str(int(seed))] + self._penalties()
        cols += [payload, str(top_k) if top_k else "", "", ""]
        t0 = time.time()
        self._send("\t".join(cols) + "\n")
        text = ""
        while True:
            ev = self._next_event(timeout=self.timeout)
            if ev is None:
                ms = (time.time() - t0) * 1000.0
                return None, self._lost_message(), ms
            kind = ev.get("event")
            if kind == "token":
                text += ev.get("text", "")
            elif kind == "error":
                return None, str(ev.get("message", "error")), (time.time() - t0) * 1000.0
            elif kind == "done":
                text = ev.get("text", text)
                # The per-process client strips the trailing newlines the engine
                # prints after the reply, and every published row was scored that
                # way.  The worker's event carries the reply as generated, so the
                # same normalisation here is what makes the two paths
                # interchangeable -- including for a reply that really ends in
                # newlines, which neither path lets a check see.
                return text.rstrip("\n"), "", (time.time() - t0) * 1000.0

    def run(self, prompt, want_logits=True):
        """One prefill via the worker: (logits, ids, err, ms, rc)."""
        t0 = time.time()
        tag = "%d_%.6f" % (os.getpid(), t0)
        lg = "/tmp/evalworker_%s.lg" % tag
        tk = "/tmp/evalworker_%s.tk" % tag
        for path in (lg, tk):
            if os.path.exists(path):
                os.remove(path)
        prompt_col, payload = self._prompt_columns(prompt)
        temp, top_p, top_k = self._sampling_columns(0)
        cols = ([prompt_col, "0", temp, top_p, "0"] + self._penalties() +
                [payload, str(top_k) if top_k else "", "", "", "",
                 lg if want_logits else "", tk])
        self._send("\t".join(cols) + "\n")
        err = ""
        rc = 0
        try:
            while True:
                ev = self._next_event(timeout=self.timeout)
                if ev is None:
                    ms = (time.time() - t0) * 1000.0
                    return None, None, self._lost_message(), ms, 1
                kind = ev.get("event")
                if kind == "error":
                    ms = (time.time() - t0) * 1000.0
                    return None, None, str(ev.get("message", "error")), ms, 1
                if kind == "done":
                    break
            ms = (time.time() - t0) * 1000.0
            logits = read_floats(lg) if want_logits and os.path.exists(lg) else None
            ids = read_ints(tk) if os.path.exists(tk) else None
            if want_logits and not logits:
                err = "missing or empty logits file"
                rc = 1
            return logits, ids, err, ms, rc
        except OSError as e:
            return None, None, str(e), (time.time() - t0) * 1000.0, 1
        finally:
            for path in (lg, tk):
                if os.path.exists(path):
                    os.remove(path)

    def ppl(self, path, dump=None):
        """Score a text file via the worker's ppl op: (rows, err, ms, rc)."""
        t0 = time.time()
        if dump and os.path.exists(dump):
            os.remove(dump)
        req = {"op": "ppl", "path": os.path.abspath(path)}
        if dump:
            req["dump"] = os.path.abspath(dump)
        rows = None
        err = ""
        rc = 0
        try:
            self._send(json.dumps(req, ensure_ascii=False) + "\n")
            while True:
                ev = self._next_event(timeout=self.timeout)
                if ev is None:
                    return None, self._lost_message(), \
                        (time.time() - t0) * 1000.0, 1
                kind = ev.get("event")
                if kind == "error":
                    return None, str(ev.get("message", "error")), \
                        (time.time() - t0) * 1000.0, 1
                if kind == "ppl":
                    break
            if dump and os.path.exists(dump):
                rows = []
                try:
                    with open(dump, "r", encoding="utf-8") as f:
                        for line in f:
                            parts = line.split()
                            if len(parts) >= 3:
                                rows.append((int(parts[0]), int(parts[1]),
                                             float(parts[2])) +
                                            tuple(int(x) for x in parts[3:5]))
                except (OSError, ValueError) as e:
                    rows = None
                    err = "cannot read PPL_DUMP: %s" % e
                    rc = 1
            return rows, err, (time.time() - t0) * 1000.0, rc
        except OSError as e:
            return None, str(e), (time.time() - t0) * 1000.0, 1
        finally:
            if dump and os.path.exists(dump):
                os.remove(dump)

    def stats(self):
        self._send(json.dumps({"op": "stats"}) + "\n")
        return self._next_event(timeout=60) or {}

    def load(self, model):
        self._send(json.dumps({"op": "load", "model": model}) + "\n")
        ev = self._next_event(timeout=900) or {}
        if ev.get("event") == "loaded":
            self.model = model
            self.template = ev.get("template", self.template)
        return ev

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=30)
        except Exception:
            self._stop(kill=True)
        try:
            if self.proc.stdout:
                self.proc.stdout.close()
        except Exception:
            pass
        try:
            self._err.close()
        except Exception:
            pass
