"""The eval batteries' shared half: one engine client, one JSONL loader.

`bench_mc.py`, `eval_ifeval.py` and `eval_translate.py` each carried a `class
Engine` that spawns `engine_mm3`, builds the `--chat --system --model --prompt
--gen --seed` command line, maps the sampling knobs to flags and parses the reply
out of stdout, plus two copies of the same JSONL loader and two logits/token-id
readers.  Three copies of a command line is how a flag rename silently disables
one battery, so this module is the only copy (P2-6 of the 2026-11-13 audit).

The three callers keep their scoring code, their CLI and their output files; they
only stop re-deriving the facts.

    from evalkit import Engine, load_jsonl

    eng = Engine(binary, model, env, system="You are a helpful assistant.")
    text, err, ms = eng.chat(prompt, gen=64, seed=1)      # sampled or greedy

`--gen 0` (one prefill, no decode) with `LOGITS_OUT`/`TOKENS_OUT` is `run()`, which
is what the multiple-choice battery needs: the answer is the logit row, not text.
"""

import os
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# sampling dict keys -> engine flags.  One table: `eval_ifeval.py` used to raise on
# an unknown knob while `eval_translate.py` raised KeyError, and a third spelling
# would have disagreed with both.
SAMPLING_FLAGS = {
    "temp": "--temp",
    "top-k": "--top-k",
    "top-p": "--topp",
    "repeat-penalty": "--repeat-penalty",
}


def sampling_args(sampling):
    """The flag list for a sampling dict; `{"greedy": True}` is `--greedy`."""
    if not sampling:
        return []
    if sampling.get("greedy"):
        return ["--greedy"]
    out = []
    for key in sorted(sampling):
        if key not in SAMPLING_FLAGS:
            raise SystemExit("unknown sampling knob %r (known: %s)"
                             % (key, ", ".join(sorted(SAMPLING_FLAGS))))
        out += [SAMPLING_FLAGS[key], str(sampling[key])]
    return out


# The RWKV-7 0.1B model card's recommended sampling (fla-hub/rwkv7-0.1B-g1:
# temperature 1.0, top_p 0.3, repetition_penalty 1.2, do_sample).  The repo's
# generation_config.json carries only bos/eos, so the card is the source.  One
# copy: eval_ifeval's PRESETS["rwkv"] and eval_translate's --preset rwkv both
# read it, and the batteries' RWKV rows are scored with it, not greedy.
RWKV_SAMPLING = {"temp": 1.0, "top-p": 0.3, "repeat-penalty": 1.2}


def read_meta(path):
    """(container version, {metadata key: payload}), or (0, {}) on any failure.

    Header and metadata only, never the tensors -- the same cheap probe the
    REPL's /model does.  One walk, so the batteries that ask two different
    questions of the metadata cannot disagree about what the file says.
    """
    import struct
    try:
        with open(path, "rb") as f:
            head = f.read(40)
            if len(head) < 40 or head[:4] != b"MMCF":
                return 0, {}
            ver, hsz, n, caps, mo, ms, doff, fsz = struct.unpack("<HHIIIIQQ", head[4:40])
            if ms <= 0:
                return ver, {}
            f.seek(mo)
            meta = f.read(ms)
    except OSError:
        return 0, {}
    out = {}
    i = 0
    while i + 8 <= len(meta):
        key, typ, ln = struct.unpack("<HHI", meta[i:i + 8])
        out[key] = meta[i + 8:i + 8 + ln]
        i += 8 + ln
    return ver, out


def is_rwkv_container(path):
    """True when the MMCF file declares the RWKV-7 block (metadata key 16).

    The version alone is not the answer (a future block could share v4); key
    16's first payload byte is the arch (1=rwkv7, engine/tools/mmcf_format.py
    RWKV_META_FMT).  A non-container or a read error is False: the batteries
    then keep their historical defaults.
    """
    ver, meta = read_meta(path)
    payload = meta.get(16)
    return ver >= 4 and bool(payload) and payload[0] == 1


def container_seq(path):
    """The container's own sequence length (metadata key 1's seventh int), or None.

    This is what `--ppl` uses as its window span and what the engine's context
    check compares against, so it is the budget a prompt has to fit in.
    """
    import struct
    ver, meta = read_meta(path)
    payload = meta.get(1)
    if not payload or len(payload) < 28:
        return None
    dim, hidden, layers, heads, kv, vocab, seq = struct.unpack_from("<7i", payload, 0)
    return seq if seq > 0 else None


def read_floats(path):
    """A `LOGITS_OUT` dump: float32 values, little-endian."""
    with open(path, "rb") as f:
        raw = f.read()
    import struct
    return list(struct.unpack("<%df" % (len(raw) // 4), raw[:len(raw) // 4 * 4]))


def read_ints(path):
    """A `TOKENS_OUT` dump: int32 ids, little-endian."""
    with open(path, "rb") as f:
        raw = f.read()
    import struct
    return list(struct.unpack("<%di" % (len(raw) // 4), raw[:len(raw) // 4 * 4]))


def percentile(sorted_vals, q):
    """Linear-interpolated quantile of an already sorted list (0.0 for empty)."""
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * q
    lo = int(idx // 1)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


DEFAULT_PROTOCOL = os.path.join(ROOT, "engine", "eval", "data", "protocol.json")


def load_protocol(path=None):
    """The per-container protocol rows, or [] when there is no manifest.

    A row names the containers it applies to (`match`, filename patterns), a
    shared `env` for every battery, and one section per battery.  A malformed
    manifest is refused here rather than half-applied: a protocol that is
    silently wrong is the failure this file exists to prevent.
    """
    import json
    path = path or DEFAULT_PROTOCOL
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except ValueError as e:
        raise SystemExit("protocol manifest %s is not JSON: %s" % (path, e))
    rows = doc.get("rows") if isinstance(doc, dict) else None
    if not isinstance(rows, list):
        raise SystemExit("protocol manifest %s has no `rows` list" % path)
    for row in rows:
        if not isinstance(row, dict) or not row.get("match"):
            raise SystemExit("protocol manifest %s: every row needs a non-empty "
                             "`match` list" % path)
        for key, val in row.items():
            if key in ("match", "what"):
                continue
            if not isinstance(val, dict):
                raise SystemExit("protocol manifest %s: %s must be an object"
                                 % (path, key))
    return rows


def protocol_for(rows, model_path):
    """(row, pattern): the first row whose pattern matches the container's file
    name, or ({}, None) when none does."""
    import fnmatch
    name = os.path.basename(model_path)
    for row in rows:
        for pattern in row["match"]:
            if fnmatch.fnmatch(name, pattern):
                return row, pattern
    return {}, None


def file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(binary, model, env, protocol=None):
    """What produced a run: enough to tell two runs apart.

    A resumed battery reuses rows it did not measure, so a resume that silently
    mixes two containers, two binaries or two protocols produces a number that
    describes neither.  The identity of the binary and the container, and the
    environment and protocol knobs that move the answer, are the minimum that
    makes a resume checkable -- and they are also what a reader needs before
    quoting a JSON in a document.
    """
    out = {
        "engine": {"path": os.path.abspath(binary)},
        "model": {"path": os.path.abspath(model)},
        "env": {k: env[k] for k in sorted(env)},
        "protocol": dict(protocol or {}),
    }
    for key, path in (("engine", binary), ("model", model)):
        try:
            out[key]["sha256"] = file_sha256(path)
            out[key]["bytes"] = os.path.getsize(path)
        except OSError as e:
            out[key]["sha256"] = "unreadable: %s" % e
    return out


def provenance_diff(old, new):
    """The sub-keys whose value differs, as "key.sub: old -> new" strings."""
    diffs = []
    for key in sorted(set(old) | set(new)):
        a, b = old.get(key), new.get(key)
        if not isinstance(a, dict) or not isinstance(b, dict):
            if a != b:
                diffs.append("%s: %r -> %r" % (key, a, b))
            continue
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                diffs.append("%s.%s: %r -> %r" % (key, k, a.get(k), b.get(k)))
    return diffs


def guard_resume(side, prov, what, check):
    """Record this run's provenance next to its rows, and refuse a stale resume.

    `check` is the caller saying "there are rows on disk I am about to reuse".
    With no sidecar those rows were written before this record existed and
    cannot be checked, so the resume is refused rather than assumed; without
    `check` the rows are about to be rewritten and the sidecar is replaced.
    """
    import json
    if check:
        if not os.path.exists(side):
            raise SystemExit("refusing to resume %s: its rows have no provenance "
                             "record (written before this check existed); drop "
                             "--resume or use another --out" % what)
        try:
            with open(side, "r", encoding="utf-8") as f:
                old = json.load(f)
        except ValueError:
            raise SystemExit("refusing to resume %s: %s is not readable JSON"
                             % (what, side))
        diffs = provenance_diff(old, prov)
        if diffs:
            raise SystemExit("refusing to resume %s: the run that wrote these rows "
                             "differs (%s).  A resume has to be the same "
                             "measurement; drop --resume or use another --out."
                             % (what, "; ".join(diffs[:4])))
    with open(side, "w", encoding="utf-8") as f:
        json.dump(prov, f, ensure_ascii=False, indent=1, sort_keys=True)
    return side


def load_jsonl(path, limit=None):
    """The case files: one JSON object per line, blank lines and `//` ignored."""
    import json
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            rows.append(json.loads(line))
    return rows[:limit] if limit else rows


class Engine:
    """One `engine_mm3` process per call: the batteries' unit of work."""

    def __init__(self, binary, model, env=None, system=None, sampling=None):
        self.binary = binary
        self.model = model
        self.env = dict(env or {})
        self.system = system
        self.sampling = dict(sampling or {})

    def _env(self, extra=None):
        env = dict(os.environ)
        env.update(self.env)
        if extra:
            env.update(extra)
        return env

    def _base_cmd(self, prompt, gen, seed):
        cmd = [self.binary, "--model", self.model, "--prompt", prompt,
               "--gen", str(gen)]
        if self.system is not None:
            cmd += ["--chat", "--system", self.system]
        if seed is not None:
            cmd += ["--seed", str(seed)]
        return cmd + sampling_args(self.sampling)

    def chat(self, prompt, gen, seed=None):
        """(reply text, engine stderr, wall ms); text is None when there is none."""
        cmd = self._base_cmd(prompt, gen, seed)
        t0 = time.time()
        try:
            p = subprocess.run(cmd, env=self._env(), cwd=ROOT,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as e:
            return None, str(e), (time.time() - t0) * 1000.0
        out = p.stdout.decode("utf-8", "replace")
        err = p.stderr.decode("utf-8", "replace")
        if "Assistant: " not in out:
            return None, "no Assistant line; rc %s: %s" % (p.returncode, err[-300:]), \
                (time.time() - t0) * 1000.0
        # the engine prints one newline of its own after the reply
        return out.split("Assistant: ", 1)[1].rstrip("\n"), err, (time.time() - t0) * 1000.0

    def ppl(self, path, dump=None):
        """Score a text file with `--ppl`: (rows, stderr, wall ms, rc).

        `rows` are the PPL_DUMP tuples -- (pos, token, nll) from an older
        binary, (pos, token, nll, window, window_pos) from a current one -- or
        None when no dump was written.  This is the engine's own scoring path,
        the one the gate pins, so a likelihood computed from these rows is the
        same quantity as a PPL row and not a second implementation of it.
        """
        extra = {}
        if dump:
            extra["PPL_DUMP"] = dump
            if os.path.exists(dump):
                os.remove(dump)      # a stale dump must not be read as this run's
        cmd = [self.binary, "--model", self.model, "--ppl", path]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, env=self._env(extra), cwd=ROOT,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as e:
            return None, str(e), (time.time() - t0) * 1000.0, 127
        rows = None
        if dump and os.path.exists(dump):
            rows = []
            with open(dump, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 3:
                        rows.append((int(parts[0]), int(parts[1]), float(parts[2]))
                                    + tuple(int(x) for x in parts[3:5]))
            os.remove(dump)
        return rows, p.stderr.decode("utf-8", "replace"), \
            (time.time() - t0) * 1000.0, p.returncode

    def run(self, prompt, want_logits=True):
        """One prefill (`--gen 0`): (logits, ids, err, ms, rc).

        The multiple-choice battery scores the logit row at the answer position, so
        there is nothing to decode; the two dumps are written to temp files because
        the engine writes them, not stdout.
        """
        t0 = time.time()
        tag = "%d_%.6f" % (os.getpid(), t0)
        lg = "/tmp/evalkit_%s.lg" % tag
        tk = "/tmp/evalkit_%s.tk" % tag
        extra = {"TOKENS_OUT": tk}
        if want_logits:
            extra["LOGITS_OUT"] = lg
        cmd = self._base_cmd(prompt, 0, None)
        try:
            p = subprocess.run(cmd, env=self._env(extra), cwd=ROOT,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            rc, err = p.returncode, p.stderr.decode("utf-8", "replace")
        except OSError as e:
            return None, None, str(e), (time.time() - t0) * 1000.0, 127
        logits = read_floats(lg) if want_logits and os.path.exists(lg) else None
        ids = read_ints(tk) if os.path.exists(tk) else None
        for q in (lg, tk):
            if os.path.exists(q):
                os.remove(q)
        return logits, ids, err, (time.time() - t0) * 1000.0, rc
