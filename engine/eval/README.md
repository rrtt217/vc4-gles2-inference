# `engine/eval/` — model quality

Accuracy, instruction-following and translation for a model, not a pass/fail on
the engine.  These need the engine binary and a container; they are run by hand
when a model or a quantisation changes, and their numbers go to
`docs/evaluation.md`.

`evalkit.py` is the shared half (one engine process per call, `--chat`/`--gen 0`
with `LOGITS_OUT`, the sampling table, the case loader, the provenance record);
a battery that carries its own copy of that is the bug this file exists to
prevent.

Every battery writes `<model>.provenance.json` next to its rows -- the binary's,
container's, data files' and eval scripts' SHA-256, the effective engine
environment (including inherited switches), host identity and protocol knobs --
and refuses a `--resume` whose record differs, because a resume reuses rows it
did not measure.  Engine failures are counted separately from model failures and
retried on resume.

| File | Answers | Needs | Wired into |
|---|---|---|---|
| `evalkit.py` | the shared client and case loader | engine + container | imported by the three batteries |
| `bench_mc.py` | letter-logit accuracy, calibrated accuracy (with its own shuffled-gold null) and format compliance, each option's own likelihood with `--mode cloze`, few-shot with `--shots`; worker reuse is the default for both mcf and cloze (`--no-reuse-worker` restores per-request processes) (`--selftest` checks the case files and the scorer; `--compare` judges two runs pairwise) | engine + container | manual, `--selftest` in `make check` |
| `eval_ifeval.py` | does the reply obey the instruction (`--selftest` checks the case file and the rates; `--compare` judges two runs pairwise); worker reuse is the default (`--no-reuse-worker` restores per-request processes) | engine + container | manual, `--selftest` in `make check` |
| `eval_translate.py` | does it translate, or talk about translating (chrF, the usable / half-right / copies-source counts, script leakage); `--selftest` checks the metric and the case file; worker reuse is the default (`--no-reuse-worker` restores per-request processes) | engine + container | manual, `--selftest` in `make check` |
| `eval_ppl.py` | stratified long-text PPL and paired `PPL_DUMP` statistics (`--selftest` checks manifest & math) | engine + container | manual, `--selftest` in `make check` |
| `worker_engine.py` | one engine process for a whole battery: chat, logits/tokens prefill and PPL ops (a Pi Zero start is ~15 s) | engine + container | imported by the batteries |
| `test_runner.py` | runner-layer integration tests with a fake engine: exit codes, timeouts, worker cleanup, provenance/resume, cache ownership and IFEval error retry | Python only | `make check` |
| `eval_report.py` | renders markdown result tables from battery summary JSON files, with the stored confidence intervals and error counts | Python only | `--selftest` in `make check` |
| `eval_campaign.py` | runs a named set of batteries from one JSON manifest, isolates each run's output/provenance, records commands/exit codes and renders a combined `report.md` (`--plan`, `--report-only`) | engine + containers | `--selftest` in `make check` |
| `data/ifeval.jsonl`, `data/mc_*.jsonl`, `data/translate.jsonl` | the cases | — | read by the batteries |
| `data/ppl/manifest.json`, `data/ppl/zh_prose.txt`, `data/ppl/en_prose.txt`, `data/ppl/code_tech.txt`, `data/ppl/long_doc.txt` | stratified long-text PPL splits (zh/en prose, repo code, unbroken long doc) | — | read by `eval_ppl.py` |
| `data/protocol.json` | the per-container protocol the batteries apply (completion mode, presets, seeds, the env a container needs) | — | read by every battery; `--no-protocol` ignores it |
