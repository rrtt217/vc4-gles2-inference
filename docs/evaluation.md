# Evaluation: model quality, measured instead of judged

Quality claims in this tree are numbers or they are leads.  A chat comparison on
2026-11-12 ("the compact model writes better Chinese poems, the hybrid one
terminates") produced only leads: a different sampler, prompt or seed flips them.
These three batteries turn the same questions into numbers, and every model the
engine runs is scored on them, one row each.

| Battery | Script | Answers |
|---|---|---|
| Multiple-choice knowledge/reasoning | [`engine/eval/bench_mc.py`](../engine/eval/bench_mc.py) | does the model pick the right option, and can it even answer in the asked format? |
| Instruction following | [`engine/eval/eval_ifeval.py`](../engine/eval/eval_ifeval.py) | does the reply obey the constraint (JSON, word count, exact prefix/suffix, language)? |
| Translation | [`engine/eval/eval_translate.py`](../engine/eval/eval_translate.py) | does it translate the sentence, or just talk about translating it? |
| Stratified long-text PPL | [`engine/eval/eval_ppl.py`](../engine/eval/eval_ppl.py) | how much does quantization or a kernel change move NLL across domains and long contexts (with paired 95% block-bootstrap CI)? |

The data lives next to the tools, so a re-run needs no download:

| File | Contents |
|---|---|
| [`engine/eval/data/mc_zh.jsonl`](../engine/eval/data/mc_zh.jsonl) | 50 Chinese 4-option items (math 10, chinese 8, history 8, geography 7, science 9, common_sense 5, logic 3; easy 15 / medium 25 / hard 10) |
| [`engine/eval/data/mc_en.jsonl`](../engine/eval/data/mc_en.jsonl) | 50 English 4-option items (science 14, common_sense 12, math 9, language 6, geography 5, history 4; same difficulty split) |
| [`engine/eval/data/ifeval.jsonl`](../engine/eval/data/ifeval.jsonl) | 24 instruction-following cases (zh 10, en 14), each with machine checks and a good/bad example |
| [`engine/eval/data/translate.jsonl`](../engine/eval/data/translate.jsonl) | 15 sentence pairs (daily/idiom/news/science/technical) run in **both** directions; each direction's reference is the other direction's source |

## The models in the tables

Every row below is one of these containers, on the same machine: laptop, Intel
Iris Xe (ADL GT2), `GPU_LAYER=1 KV=q16`.  The rows were re-measured on
2026-12-14, Mesa 26.2.7, against the tree at `12109e4`, with the instruments
this document describes: the slot-filled calibration baseline, `--mode cloze`,
the case-level interval, the effective-order chrF, the per-container protocol
manifest and the provenance record.  Two containers are not on this machine --
MNN-Pocket **bf16** and BitCPM-CANN-0.5B **q8** -- so their rows are the
2026-11-17 / 2026-11-19 measurements taken against `f8b3fb8`..`a07b01b` and are
marked *not re-measured*: they are not comparable with the rest of the table,
because the engine's numerics have moved since (the 2026-12-01 PPL re-baseline
is one instance).  A row is a measurement of its tree, not of this one.
The RWKV-7a DeepEmbed row was measured on 2026-12-15 with the same protocol
and instruments.

| Model | Container | What it is |
|---|---|---|
| MiniMind3 dense q8 (64M) | `models/minimind3/minimind3.q8.mmcf` | the default chat model |
| MiniMind3-MoE q8 (198M-A64M) | `models/minimind3-moe/minimind3-moe.q8.mmcf` | top-1 routing, 8 host syncs a token |
| LFM2.5-230M QAD q4 | `models/lfm2.5-230m/qad/lfm2.5.qad.q4.mmcf` | hybrid conv + attention, the vendor's QAD q4 |
| RWKV-7 0.1B q8r | `models/rwkv7/packed/rwkv7-g1d-0.1b.q8r.chat.mmcf` | recurrent, v4 container, World vocab, G1 nothink template |
| RWKV-7a 0.1B q8r (DeepEmbed) | `models/rwkv7/packed/rwkv7a-g1d-0.1b.q8r.chat.mmcf` | RWKV-7 0.1B plus the embedded DeepEmbed tail; same protocol row as RWKV-7 |
| MNN-Pocket-0.3B **qat** | `models/pocket-qat/pocket-qat.q4q24.dedup.q6.mmcf` | the GGUF `Q4_1` QAT upload, dequantized to F16 and repacked |
| MNN-Pocket-0.3B **bf16** | `models/pocket-0.3b/pocket-0.3b.q4q24.dedup.q6.mmcf` | the BF16 release, quantized here |
| BitCPM-CANN-0.5B **q8** | `models/bitcpm-0.5b/bitcpm-0.5b.q8.mmcf` | ternary MiniCPM4-0.5B (168 of 169 matrices per-row `{0, ±s}`), 434 MB, `RMS_STORE=f32` |
| BitCPM-CANN-0.5B **t3** | `models/bitcpm-0.5b/bitcpm-0.5b.t3.mmcf` | the same weights at 2 bits (167.5 MB), its own matvec path |

The two pocket containers are the same shape and size (198,007,797 B each) and
**different checkpoints**, not two packagings of one: their weights are 0.9955
cosine apart and their logits against the BF16 reference 0.9261, which is why
both are scored (measured 2026-11-17, sha256 `b164eee8…` and `d2a97700…`; the
engine's own fidelity against a float32 forward is in
[benchmarks.md](benchmarks.md)).

## Protocol

Two things are common to every row and are not repeated per table: one engine
run per item with the prompt prefilled, and the reply scored exactly as it comes
out -- no fence stripping, no case folding.  Every run also writes what produced
it next to its rows -- the binary, container, data files and eval scripts'
SHA-256, the effective engine environment (including inherited switches), host
identity and protocol knobs -- and `--resume` refuses to reuse rows whose record
differs: a resumed battery reuses rows it did not measure, so a resume that
silently mixed two containers, two protocols or two machines would produce a
number that describes neither.  Per-item engine errors are counted separately
from model failures and retried on resume.

**Per-model overrides**, and there are only four.  The batteries read them from
[`engine/eval/data/protocol.json`](../engine/eval/data/protocol.json) -- an
explicit command-line flag wins over a row, `--no-protocol` ignores the manifest,
and a container that matches no row prints that it is running the defaults:

| Model | Multiple choice | Instruction following | Translation |
|---|---|---|---|
| MiniMind3 pair | chat template, letter logits | `--preset minimind`, 2 seeds | greedy |
| LFM2.5-230M | chat template | `--preset lfm`, 2 seeds | greedy |
| RWKV-7 0.1B | **completion mode** (`--completion`) | `--preset rwkv` (card), 2 seeds | `--preset rwkv`, sampled |
| MNN-Pocket | chat template | `--preset greedy`, 3 seeds | greedy |
| BitCPM-CANN-0.5B | chat template | `--preset greedy`, 3 seeds | greedy |

* **RWKV-7's multiple choice must run in completion mode.**  Its chat template
  puts a think marker at the answer position, so the first decoded token is the
  marker, not a letter: a 100-item chat-mode run measured `fmt` ≈ 0 and `acc` at
  the null (archived at `models/rwkv7/phase4/eval_mc_chat_invalid/`).  In
  completion mode the first token's logits are the letter itself.
* **RWKV-7 is sampled at the model card's recommendation** -- `--temp 1.0
  --topp 0.3 --repeat-penalty 1.2` -- not greedy and not the engine default.
  `eval_ifeval.py --preset auto` (the default) and `eval_translate.py --preset
  auto` pick it for any container that declares RWKV-7 in metadata key 16 and
  keep the historical presets for everything else; `evalkit.RWKV_SAMPLING` holds
  the one copy.
* **The seed counts differ** (2 for the four older rows, 3 for pocket, i.e. 48
  against 72 attempts): the *rates* compare, the failure *counts* do not.  The
  per-case failure lists below are quoted with their attempt count for that
  reason.
* **BitCPM needs `RMS_STORE=f32`** on all three batteries: its residual lane sums
  reach 5.4e4 against the 24-bit store's 2048, and without the switch the reply
  degenerates instead of failing loudly (`docs/bitcpm.md`).
* **Pocket is measured on a fixed grid**, `SEQ=512 KV_GRID=512 RES=f32 ACT=f32`,
  the best configuration from its fidelity campaign -- a different format
  configuration from the other rows, chosen so the number measures the model
  rather than its encoding.

### The multiple-choice battery

`--gen 0` (no decode) and `LOGITS_OUT` carries the logits of the last prompt
token, the position where the answer starts.  The item is rendered as

    <question>
    A. <option 0>
    B. <option 1>
    C. <option 2>
    D. <option 3>
    只回答选项字母。
    答案：

(English items get a `Question: ` prefix; the instruction is Chinese for both
languages -- see "the English instruction problem" under *What these numbers
mean*.)

The four candidate ids are **not hard-coded**: the tool reads them out of the
model's own tokenizer by encoding the prompt with and without a trailing letter
and looking for the one id inserted; it tries the full-width colon first and a
newline second, and refuses the model if a letter is not one token (a merged
`":A"` token cannot be compared with a standalone `"A"`).  The MiniMind pair
gives 68-71, the LFM 542-545; `--out <dir>` keeps them in
`<model>.letters.json`.

Score of option L is the softmax over the four letter logits.  Three columns
matter:

* **acc** -- the argmax is the correct option.  Chance is 0.25.
* **acc_cal** -- the argmax after subtracting the letter logits of a
  content-free rendering of the same prompt: the same instruction, the same
  four lettered slots filled with one filler (`N/A`, `无`), and the same answer
  marker.  A model with a letter prior ("always answer A") scores 0.25 here
  where `acc` can be much higher; a model that knows the answer scores the same
  or better.  The calibrated predictions get their own shuffled-gold null
  (`null acc_cal`), because the prior that was subtracted is a different one.
* **fmt** -- the full-vocabulary argmax *is* one of A-D, i.e. the model was
  going to answer a letter at all.  When `fmt` is low, `acc` measures
  instruction following, not knowledge -- read both.  `<out>/<model>.items.jsonl`
  keeps the argmax id and the five ids above the rest, so a low `fmt` can be
  told apart from a letter in another spelling without the GPU.

`--mode cloze` scores the same items the other way round: each option's own
likelihood instead of a letter's.  The stem is language-matched and
un-templated (`Question: <q>` + a newline + `Answer: ` + the option for English,
`<q>` + a newline + `答案：` + the option for Chinese), and logP(option | stem)
is the total NLL of `stem+option` minus that of `stem` alone, both scored by the
engine's own `--ppl` path with the same BOS -- five runs per item, ten with
`--pmi`.  Three columns: **acc_raw** (the argmax of the likelihood), **acc_norm**
(the same divided by the continuation's UTF-8 byte length, which is what
lm-evaluation-harness reports for small models) and **acc_pmi** (the option's
  likelihood under the answer marker alone subtracted; `--pmi`).  An item whose
  text does not fit the container's own window is left out of the rates and
  counted, and an option whose tokenisation is not a prefix of the stem's is
  counted as a boundary and its item is left out of the rates too.  The summary
  JSON carries Wilson 95% intervals (`acc_ci95`, `acc_cal_ci95`, `acc_*_ci95`)
  next to the point estimates.

`--shots N` prepends N fixed exemplars of the same language (the first N items,
which are then held out of the scored set) and refuses to run when the rendered
prompt does not fit the container's own window, printing the arithmetic: on
MiniMind3 q8 the window is 256 tokens and a 5-shot block plus the longest item
is 560.  The rows below are zero-shot at that window, so a few-shot run belongs
in its own column and never mixed into this table.

### The instruction-following battery

Each case is a prompt plus a list of checks; a case passes when every check
passes.  Cases are sampled `--seeds` times with the model's own recommended
sampling preset:

| Preset | Settings |
|---|---|
| `minimind` | `--temp 0.85 --top-k 50 --topp 0.85` |
| `lfm` | `--temp 0.1 --top-k 50 --repeat-penalty 1.05` |
| `rwkv` | `--temp 1.0 --topp 0.3 --repeat-penalty 1.2` |
| `greedy` | `--greedy` |

Supported checks (all must pass): `regex`, `absent_regex`, `starts_with`,
`ends_with`, `min_words`, `max_words`, `min_chars`, `max_chars`,
`min_lines`, `max_lines`, `is_upper`, `contains`, `contains_any`,
`contains_none`, `json_valid`, `json_keys`, `numbered_list`, `bullets`,
`cjk_ratio_min`, `ascii_ratio_min`.  "Words" are whitespace tokens with each
CJK character counting once, so a Chinese character budget is expressible.

Two numbers: **pass rate** over all attempts, and **hard pass** = the fraction
of cases that passed on every seed.  A case whose good answer needs luck shows
up as a gap between them.  Attempts are clustered in cases -- one prompt, several
seeds -- so the pass rate's interval resamples *cases*, not attempts.  Hard pass
is a function of the seed count (one more seed can only lower it), so it compares
only between rows that used the same seeds, which the 2-seed and 3-seed rows in
the table below do not.  Two runs over the same cases are a paired question:
`eval_ifeval.py --compare A.attempts.jsonl B.attempts.jsonl` reports the
difference with a case-level bootstrap interval and an exact sign test on the
cases that moved.

`--selftest` runs no model: it checks the case file itself -- every
`good_example` must pass and every `bad_example` must fail -- so a wrong regex
cannot silently score a model down.

The same cases can be scored over the HTTP path instead:
`server/eval_suite.py --ifeval --container <path>` resolves the same protocol
row, sends the same system prompt, `gen` and seeds, scores with the same
checks and writes its attempts in this battery's format, so `--compare` judges
the two paths against each other.  It refuses a server whose window or KV
packing is not the protocol's, and a row whose env the server has no switch
for (pocket's grid, BitCPM's `RMS_STORE`).  Measured 2026-12-14 on MiniMind3 q8
(`minimind` preset, 2 seeds, `--seq 256 --kv-pack 16`): 48/48 replies
byte-identical, pass 0.188 on both sides, case-bootstrap CI `[+0.000, +0.000]`.

### The translation battery

This is the one capability the chat comparison got wrong in both directions: one
sampled reply to one sentence said the MiniMind pair "can translate" and the MoE
"cannot", and nothing separated "translated the sentence" from "finished a
sentence that started like a translation".

15 sentences, each run in **both** directions (30 items: 12 daily, 3 idiom,
1 science, 1 technical, 2 news -- the same sentence is the reference for the
other direction).  The instruction is Chinese in both directions ("把下面这句话
翻译成英文/中文，只输出译文。" + the source), for the same reason the
multiple-choice battery uses a Chinese answer instruction.

The score is **chrF** (character n-gram F-score, n = 1..6, beta = 2, precision
and recall averaged over the orders *both* sides can produce before combining,
whitespace removed -- sacrebleu's default recipe, which excludes an order
neither side has, so a short exact match scores 1.0).  It needs no tokenizer, so a Chinese and an English reference
are scored the same way; a model that copies the source scores 0.0 because the
scripts differ, and a model that paraphrases gets partial credit instead of
zero.  Alongside it the dump records:

* **exact** -- output equals the reference after whitespace folding (a strict
  number, useful for "is it ever exactly right").
* **len** -- output length over reference length (a collapse is ~0.2, a decoder
  that will not stop is >2).
* **tgt / leak** -- fraction of the output's non-space characters in the target
  / source script.  `leak` ~1.0 means "repeated the source"; a low `tgt` with
  a high chrF means the model answered in the wrong language for part of the
  string.

The summary adds `chrf_ci95`, a 95% item-bootstrap interval for the mean chrF;
`eval_translate.py --compare A.items.jsonl B.items.jsonl` reports the paired
chrF difference, its bootstrap interval and the item-level win/loss counts.

## Results

The short version, before the tables:

| Battery | Best | Then |
|---|---|---|
| Multiple choice, 100 items | **BitCPM t3 0.690** (acc_cal 0.710) | pocket qat 0.500, LFM2.5 0.430 |
| Instruction following, 24 cases | **pocket qat 0.792** | LFM2.5 0.521, BitCPM t3 0.500 |
| Translation, 30 items (chrF) | **BitCPM t3 0.498** | pocket qat 0.369, LFM2.5 0.225 |

No model wins all three, and the two leaders are two different architectures at
two different sizes: a 0.5B ternary MiniCPM4 that knows things and translates but
only half-follows an instruction, and a 0.36B Qwen3 dense model that follows
instructions best and is beaten by 0.13-0.19 on the other two.  Every row below
is one container, all on the same machine; the translation table adds the two
not-re-measured containers as rows of their own, marked.

### Multiple choice

100 items (50 zh + 50 en), one deterministic run each, 2026-12-14 (RWKV-7a
DeepEmbed: 2026-12-15), chat mode except RWKV-7/RWKV-7a, which the protocol
manifest runs in completion mode.  "Null" is
the accuracy the same prediction letters would score against shuffled gold
labels (200 permutations, fixed seed): an accuracy at the null means the letter
choice carries no information about the question.  The calibrated predictions
get their own null, because the prior that was subtracted is a different one.
Rows marked \* are the 2026-11-17 / 2026-11-19 measurements of the two
containers that are not on this machine; they are not comparable with the rest.

| Model | mode | acc | acc_cal | fmt | p_gold | null acc | null acc_cal | zh | en |
|---|---|---:|---:|---:|---:|---|---|---:|---:|
| MiniMind3 dense q8 (64M) | chat | 0.220 | 0.220 | 0.880 | 0.255 | 0.254 ± 0.035 | 0.257 ± 0.028 | 0.16 | 0.28 |
| MiniMind3-MoE q8 (198M-A64M) | chat | 0.260 | 0.270 | 0.650 | 0.253 | 0.250 ± 0.018 | 0.253 ± 0.038 | 0.26 | 0.26 |
| LFM2.5-230M QAD q4 | chat | 0.430 | 0.450 | 0.950 | 0.422 | 0.254 ± 0.038 | 0.253 ± 0.040 | 0.34 | 0.52 |
| RWKV-7 0.1B q8r | **completion** | 0.210 | 0.300 | 0.990 | 0.249 | 0.249 ± 0.042 | 0.249 ± 0.045 | 0.14 | 0.28 |
| RWKV-7a 0.1B q8r (DeepEmbed) | **completion** | 0.210 | 0.200 | 0.950 | 0.242 | 0.259 ± 0.044 | 0.254 ± 0.042 | 0.16 | 0.26 |
| MNN-Pocket qat | chat | 0.500 | 0.540 | 0.700 | 0.482 | 0.259 ± 0.037 | 0.256 ± 0.042 | 0.50 | 0.50 |
| MNN-Pocket bf16 \* | chat | 0.450 | 0.400 | 0.740 | 0.443 | 0.254 ± 0.034 | — | 0.44 | 0.46 |
| BitCPM-CANN q8 \* | chat | 0.690 | 0.660 | 0.690 | 0.637 | 0.254 ± 0.040 | — | 0.62 | 0.78 |
| BitCPM-CANN t3 | chat | **0.690** | **0.710** | 0.670 | 0.641 | 0.255 ± 0.040 | 0.251 ± 0.040 | 0.62 | 0.76 |

Chance is 0.25.  Reading the table:

* **BitCPM has the strongest signal in the table by a wide margin**: 0.690
  against a null of 0.255 ± 0.040 is 10.9 sigma, and its predicted letters are
  flat (A 32, B 24, C 19, D 25), so there is no positional prior to remove and
  `acc_cal` lands above `acc` (11.6 sigma against its own null).
* **Pocket is next**: 0.500 against 0.259 ± 0.037 is 6.5 sigma, 6.7 on
  `acc_cal`.  LFM2.5 follows at 4.7 and 4.9 sigma.
* **MiniMind3 dense sits at the null both ways**: 0.220 against 0.254 ± 0.035,
  and `acc_cal` 0.220 against 0.257 ± 0.028.  It picks "C" 65 times out of 100
  (A 30, B 4, D 1), so the letter is a positional prior, not a decision.
* **The MoE answers "A" 93 times out of 100**, is at the null (0.6 sigma, 0.4
  calibrated), and puts a letter first on only 65% of the items: a third of them
  start the reply with something else.  That is a model property, and it costs
  twice the dense model's time per item (1.8 s against 0.9 s).
* **RWKV-7 is at the null raw** (-0.9 sigma; 1.2 sigma on `acc_cal`) but
  **answers in the asked format** (`fmt` 0.990).  Its knowledge is
  English-centric (en 0.28 against zh 0.14), the opposite weighting of the
  Chinese-tuned MiniMind pair.
* **Pocket is balanced across languages** (0.50 / 0.50), the only row that is;
  BitCPM is English-heavy (0.62 / 0.76), LFM2.5 0.34 / 0.52, MiniMind3 0.16 /
  0.28.  By category pocket is science 0.739 (n=23), common_sense 0.647 (17),
  history 0.583 (12), geography 0.500 (12), language 0.333 (6), **math 0.263
  (19)**, chinese 0.250 (8), logic 0.000 (3, too small to read).  The arithmetic
  weakness is the model and not the quantisation: the board reads `84 * 3 = ` as
  `54.` and this machine as `252.`, two independent paths and one wrong answer.
* **`fmt` is a ceiling, not a footnote.**  Pocket's 0.700 means 30 items had a
  non-letter full-vocabulary argmax and are scored wrong, so 0.500 is a floor
  (0.586 among the formatted items); BitCPM's 0.670 is the same story at 0.836.
  LFM2.5 follows the letter format on 95% of the items and is less accurate
  (0.442 among them): its weak half is knowledge, pocket's and BitCPM's is
  instruction following.
* **Difficulty orders BitCPM and pocket, and nothing else.**  BitCPM t3 goes
  0.833 / 0.660 / 0.550 on easy/medium/hard (30/50/20 items) and pocket
  0.600 / 0.500 / 0.350; LFM2.5 is flat (0.433 / 0.440 / 0.400), neither MiniMind
  improves on "easy" items, and RWKV-7's is inverted (0.167 / 0.200 / 0.300) --
  at 100 items that is noise, and it is recorded here as noise.

#### The same items, scored as cloze

`--mode cloze` (method above) replaces the letter with each option's own
likelihood: five engine runs per item, 0 windowed, 0 boundary and 0 errors in
every row.  `acc_norm` divides by the option's UTF-8 byte length, the column
lm-evaluation-harness reports for small models; `acc_pmi` (`--pmi`, ten runs per
item) is not reported here.

| Model | acc_raw | acc_norm | zh raw / norm | en raw / norm |
|---|---:|---:|---:|---:|
| MiniMind3 dense q8 (64M) | 0.340 | 0.410 | 0.36 / 0.42 | 0.32 / 0.40 |
| MiniMind3-MoE q8 (198M-A64M) | 0.420 | 0.460 | 0.42 / 0.50 | 0.42 / 0.42 |
| LFM2.5-230M QAD q4 | 0.470 | 0.550 | 0.36 / 0.38 | 0.58 / 0.72 |
| RWKV-7 0.1B q8r | 0.460 | 0.540 | 0.40 / 0.46 | 0.52 / 0.62 |
| RWKV-7a 0.1B q8r (DeepEmbed) | 0.540 | 0.570 | 0.50 / 0.54 | 0.58 / 0.60 |
| MNN-Pocket qat | 0.420 | 0.460 | 0.32 / 0.34 | 0.52 / 0.58 |
| BitCPM-CANN t3 | **0.660** | **0.730** | 0.68 / 0.72 | 0.64 / 0.74 |

Reading it against the letter table:

* **The two batteries disagree about which models know things, and that is the
  measurement**: RWKV-7 goes from 0.210 under letters to 0.460 / 0.540 here, the
  MiniMind pair from 0.220 / 0.260 to 0.340 / 0.410 and 0.420 / 0.460.  Their
  knowledge is there and the letter binding is what the letter table loses.  A
  model with a good `fmt` gains least: LFM2.5 0.430 -> 0.470 / 0.550.
* **Pocket is the counter-example in the other direction**: 0.420 / 0.460
  against 0.500 under letters, so its option likelihoods are *worse* than its
  letter choice, and byte-length normalisation does not fix it.  Cloze is a
  binding probe, not a better battery.
* **The language axis is not the letter table's**: LFM2.5 (0.58 / 0.72 English
  against 0.36 / 0.38 Chinese) and pocket (0.52 / 0.58 against 0.32 / 0.34) are
  far stronger in English here, while their letter rows read 0.34 / 0.52 and
  0.50 / 0.50.  BitCPM is balanced in both batteries (0.68 / 0.72 against
  0.64 / 0.74), and it is the row to trust most: the one model that reads the
  options the same way the letter table does.

Per-item probabilities are in `<out>/<model>.items.jsonl`, and the per-model JSON
summary carries the per-category, per-language and per-difficulty splits.

### Instruction following

24 cases, 2 or 3 seeds each (48 or 72 attempts, see the protocol table), scored
as it comes out of the engine: 2026-12-14 (RWKV-7a DeepEmbed: 2026-12-15),
seeds and sampling preset from the protocol manifest.  Rows marked \* are the
2026-11-17 / 2026-11-19 measurements
of the two containers that are not on this machine.

| Model | preset | seeds | pass | hard pass | zh | en | most-failed checks |
|---|---|---:|---:|---:|---:|---:|---|
| MiniMind3 dense q8 (64M) | minimind | 2 | 0.188 | 0.167 | 0.25 | 0.14 | max_words 8, json_valid+json_keys 6+6, bullets 4, ends_with 4, max_chars 4, starts_with 4 |
| MiniMind3-MoE q8 (198M-A64M) | minimind | 2 | 0.188 | 0.167 | 0.25 | 0.14 | identical pattern to the dense model (json 6+6, max_words 8, the same four at 4) |
| LFM2.5-230M QAD q4 | lfm | 2 | 0.521 | 0.500 | 0.45 | 0.57 | json_valid+json_keys 6+6, max_words 6, max_chars 4, absent_regex 2, bullets 2, min_words 2, regex 2 |
| RWKV-7 0.1B q8r | rwkv | 2 | 0.271 | 0.250 | 0.35 | 0.21 | max_words 8, bullets 4, ends_with 4, json_valid+json_keys 4+4, max_chars 4, max_lines 4, starts_with 3 |
| RWKV-7a 0.1B q8r (DeepEmbed) | rwkv | 2 | 0.396 | 0.375 | 0.40 | 0.39 | max_words 8, bullets 4, ends_with 4, max_chars 3, max_lines/is_upper/cjk_ratio_min/contains_none 2 each |
| MNN-Pocket qat | greedy | 3 | **0.792** | **0.792** | 0.80 | 0.79 | bullets 3, ends_with 3, max_words 3, min_words 3, regex 3 |
| MNN-Pocket bf16 \* | greedy | 3 | 0.708 | 0.708 | 0.600 | 0.786 | max_words 9, bullets 3, contains_any 3, max_chars 3, min_words 3, regex 3 |
| BitCPM-CANN q8 \* | greedy | 3 | 0.500 | 0.500 | 0.500 | 0.500 | json_valid+json_keys 6+6, bullets 6, max_words 9, max_chars 6, max_lines/absent_regex/contains_none/regex 3 each |
| BitCPM-CANN t3 | greedy | 3 | 0.500 | 0.500 | 0.50 | 0.50 | max_words 9, bullets 6, json_valid+json_keys 6+6, max_chars 6, contains_none 3, max_lines 3, regex 3 |

The per-case pattern is more informative than the totals:

* **JSON is the universal failure -- except for pocket.**  Five of the six
  re-measured rows (everything except pocket) lose `json_valid` + `json_keys` on
  all 6 attempts: they wrap the object in a fenced block or answer with prose.
  Pocket's failure list has no `json_*` at all, and `hard pass == pass` in both
  of its containers: an attempt either satisfies the instruction completely or
  not at all.
* **LFM2.5 passes exactly the cases a chat user would notice**: 12 of 24 hard
  (if-03, 06, 07, 08, 10, 11, 13, 15, 16, 19, 21, 22) and it loses every case
  with an exact format or a length budget -- the JSON ones, the one-word and
  character-budget ones ("天空是蓝色的。" for "用一个词回答"), ALL CAPS.  ALL CAPS,
  bullets, numbered lists, two-line answers and the date-arithmetic regex pass
  on both seeds.
* **The MiniMind pair passes only the "write something long" cases** -- if-07,
  if-08, if-13, if-15, the length/language checks any verbose answer passes -- and
  every case with an exact format fails.  Their per-case patterns are
  *identical* (if-16 splits on one seed in both), which is what an instruction
  battery looks like when neither model has learned the meta-skill: the failure
  mode is the tuning, not the parameter count (the MoE has 3x the parameters and
  scores the same).
* **RWKV-7 sits between the two** (0.271 against 0.188 / 0.521).  Its hard-pass
  cases are the MiniMind pattern plus if-16 and if-18; if-21 passes on one seed
  only, which is the 0.271 against 0.250 gap.
* **BitCPM is the one row whose two languages agree exactly**: 0.500 in Chinese
  and 0.500 in English (36 of 72 attempts, `hard pass` the same 0.500).  Its
  failure profile is the MiniMind pair's -- length and JSON -- not LFM2.5's.
* **Which language a model follows instructions in better is not its knowledge
  language**: the MiniMind pair (zh 0.25 against en 0.14) and RWKV-7 (0.35 against
  0.21) do better in Chinese, though RWKV-7's *knowledge* is English-centric;
  LFM2.5 (0.45 against 0.57) does better in English; pocket (0.80 against 0.79)
  and BitCPM are balanced.  The instruction-format axis and the knowledge axis
  are independent, and only pocket is strong on both.
* **The spread is the product**: 0.19 (MiniMind pair), 0.27 (RWKV), 0.50
  (BitCPM), 0.52 (LFM), 0.71-0.79 (pocket) on the same 24 cases.

Two more things about reading a pass rate:

* **`gen` matters**: a case whose reply is cut at the token limit fails its
  checks for a reason the model cannot control.  Each case's `gen` was set from
  the expected answer length, and the per-attempt dump keeps the raw reply, so a
  suspected truncation can be checked before blaming the model.
* **Passing by rambling is possible** for the length/language checks
  (`min_words`, `cjk_ratio_min`): a model that answers a different question at
  length still passes.  This is what makes an instruction battery a *format*
  test, not a quality test -- read it next to the multiple-choice table, not
  instead of it.

### Translation

30 items (15 sentences x 2 directions), 2026-12-14 (RWKV-7a DeepEmbed:
2026-12-15), chrF against the reference.
"tgt/leak" are the target/source script fractions, `copies source` counts the
outputs that are more than half source script, and `>= 0.5` / `>= 0.3` are the
usable / half-right counts; all four come from the battery's own summary, so a
re-run rebuilds the table.

| Model | decode | chrF | zh->en | en->zh | >= 0.5 | >= 0.3 | len | tgt | leak | copies source |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniMind3 dense q8 (64M) | greedy | 0.120 | 0.201 | 0.038 | 1/30 | 2/30 | 3.70 | 0.52 | 0.41 | 11/30 |
| MiniMind3-MoE q8 (198M-A64M) | greedy | 0.142 | 0.186 | 0.098 | 1/30 | 4/30 | 3.10 | 0.73 | 0.20 | 7/30 |
| LFM2.5-230M QAD q4 | greedy | 0.225 | 0.233 | 0.218 | 3/30 | 11/30 | 1.07 | 0.71 | 0.20 | 6/30 |
| RWKV-7 0.1B q8r | rwkv | 0.138 | 0.130 | 0.147 | 2/30 | 6/30 | 4.03 | 0.35 | 0.48 | 16/30 |
| RWKV-7a 0.1B q8r (DeepEmbed) | rwkv | 0.058 | 0.045 | 0.072 | 1/30 | 2/30 | 1.57 | 0.19 | 0.72 | 23/30 |
| MNN-Pocket qat | greedy | 0.369 | **0.515** | 0.223 | 10/30 | 17/30 | 1.19 | 0.80 | 0.13 | 3/30 |
| MNN-Pocket bf16 | greedy | 0.383 | 0.480 | 0.286 | - | - | 1.12 | - | - | - |
| BitCPM-CANN q8 | greedy | 0.495 | 0.511 | 0.479 | - | - | 1.11 | - | - | - |
| BitCPM-CANN t3 | greedy | **0.498** | 0.508 | **0.488** | 13/30 | 22/30 | 1.10 | 0.88 | 0.03 | 1/30 |

The two rows with `-` are *not re-measured*: those containers are not on this
machine, so their chrF is the 2026-11-17 / 2026-11-19 measurement of an older
tree and their counts were never reported.

Reading it:

* **BitCPM t3 leads, and it is now balanced.**  0.498 with zh->en 0.508 and
  en->zh 0.488, 13 of 30 usable and 22 half-right, and three outputs exactly
  equal to the reference (en-zh-01, -02, -08).  The 2026-11-19 row had the
  ternary body costing the en->zh direction (0.521 / 0.415); on this tree it
  does not, so that reading is retired.
* **Pocket qat is second and unchanged** (0.369 against 0.366 on 2026-11-17),
  with the same shape as its other batteries: it reads Chinese better than it
  writes it (zh->en 0.515, en->zh 0.223), never preambles, and copies the
  source in 3 of 30.
* **LFM2.5 fell**: 0.328 (2026-11-12) to 0.225, usable 8/30 to 3/30 and
  half-right 13/30 to 11/30, at the same length (1.07 against 1.0).  Its short
  simple sentences still come out well (0.735, 0.732, 0.714) and it still
  almost never talks about translating (2 of 30); what moved is the middle of
  the distribution.  The engine's numerics moved between the two runs (the
  2026-11-25 codec change and the 2026-12-01 PPL re-baseline are the known
  instances) and this battery does not isolate which one: a lead for
  [lfm2.5-230m.md](lfm2.5-230m.md), not a result.
* **RWKV-7 rose**: 0.099 (2026-11-16) to 0.138, half-right 4/30 to 6/30, on
  the tree that carries the 2026-12-10 F32 precision upgrade.  It still
  rambles -- mean length 4.0x the reference, 19 of 30 answers opening with a
  translation preamble, 16 of 30 more than half source script -- and its best
  cells are a correct sentence behind that preamble (en-zh-11 at 0.741).
* **The MiniMind pair still describes the request instead of translating it**:
  0.120 and 0.142, 11 and 7 outputs more than half source script (the dense
  model's are all en->zh: asked for Chinese, it repeats the English), 8 and 10
  preambles.  The one cell that works is the one the 2026-11-12 chat comparison
  saw: zh-en-01 at 0.829, which is also the dense model's single usable output.
  One sentence per prompt decides nothing.
* **A human paraphrase scores ~0.65, not 1.0, on this corpus** ("The weather is
  lovely today." against "The weather is nice today." gives 0.651, pinned by
  `--selftest`).  So 0.22 means "half the content is wrong", not "almost
  right", and 0.50 is the best this corpus has produced outside the MT
  fine-tune below.
* **A real MT fine-tune on the same engine is a different league** (*not
  re-measured*, 2026-11): the official LFM2-350M-ENJP-MT (EN<->JA) packed into
  a q4 container scores 0.559 on a 9-sentence probe against 0.419 for the
  untuned 230M base, and 0.675 for the vendor GGUF through llama.cpp.  Build
  steps and packing traps in
  [lfm2.5-230m.md](lfm2.5-230m.md#a-translation-fine-tune-of-the-same-architecture-lfm2-350m-enjp-mt).
* **The loss is not boilerplate.**  Keeping only the first line -- or the first
  sentence after an instruction preamble -- and rescoring moves chrF by -0.013
  to +0.001 across the six rows, and the reference appears verbatim inside the
  output in 0 to 3 of 30.  A preamble ("翻译成中文：", "Here is the translation
  of...") is present in 0-9 of 30 outputs, so it is worth a few items, not the
  gap: what the weak rows get wrong is the translation itself.  That is also why
  a few-shot prompt can only be expected to move the rows that *copy the
  source* (11 / 7 / 16 of 30 for MiniMind3, the MoE and RWKV-7) rather than the
  ones that translate badly.

The raw per-attempt replies (ifeval), per-item probabilities (multiple choice)
and hypotheses (translation) are in each run's `--out` directory next to the
summaries.

## What these numbers mean, and what they do not

* **The letter battery measures binding as much as knowledge.**  `acc` is the
  argmax over four letter logits after a zero-shot prompt, so a model that
  cannot map option rows to letters scores at chance however much it knows.
  Measured with this tree's own battery over all 100 items (Iris Xe, 2026-12-14):
  RWKV-7 q8r reads 0.210 with `fmt` 0.990 against a null of 0.249 ± 0.042 and
  0.460 / 0.540 under `--mode cloze`, the MiniMind pair goes 0.220 / 0.260 to
  0.340 / 0.420 (0.410 / 0.460 normalised).  The gap is binding, not knowledge,
  and the letter columns stay the format test they were built as.  Cloze is not
  a general win in either direction: pocket reads 0.420 / 0.460 against its
  letter 0.500, so a model that binds well loses by having its options scored
  instead of its letter.
* **The calibration baseline carries the option slots.**  It used to be the
  instruction and the answer marker alone, which measures the prior of a model
  that was never shown options; the four lettered slots are filled with one
  filler now, and the rows below were measured with that baseline.  Read
  `acc_cal` against `null acc_cal`, not against `null acc`: removing a prior
  the model does not have moves the column without moving the model.
* **One table, two protocols.**  The transformer rows run `--chat` and the RWKV
  row `--completion`, because its template opens a think marker at the answer
  position.  The columns are computed the same way, but they are not the same
  measurement, and a comparison across that boundary is not like for like.
* **The letter probe takes one spelling.**  It refuses a model whose letter is
  not a single token after the separator, but a model that answers `" A"`
  instead of `"A"` is scored as not answering in format.  `top1_id` and
  `top5_ids` in `<out>/<model>.items.jsonl` are what tells the two apart
  without the GPU; on pocket-qat's first 20 English items no item's argmax was a
  space-prefixed letter, so this is a hazard rather than a measured bias.
* **100 items is a coarse instrument.**  With 100 questions the standard error
  of an accuracy near 0.25 is about 0.043, so differences under ~0.09 between
  two models are not resolved.  Read the per-category columns as leads and the
  totals as ±0.05.  Two runs over the *same* items are a different question, and
  `bench_mc.py --compare A.items.jsonl B.items.jsonl` answers it with the paired
  McNemar test on the discordant answers, which is what a container A/B on these
  100 items should be judged with -- the unpaired standard error above is the
  wrong instrument for it.
* **Chance is 0.25, and the letter prior is real.**  The 64M model answers "C"
  65 times out of 100, the MoE "A" 94 times, pocket "A" 57 times; against
  balanced gold those constants alone score ~0.25.  `acc_cal` subtracts the
  letter prior and the null column says what the same letters would score against
  shuffled gold, so "0.22" or "0.25" is not read as "the model tried".
* **The English instruction problem.**  With "Answer with the option letter
  only." the MiniMind pair replies with prose to English items ("Based on...",
  "The question is...") under greedy decoding, for every English phrasing
  tried; the same question behind the Chinese instruction gets a letter from
  all three transformer models.  The battery therefore uses the Chinese
  instruction for both languages, and `fmt` reports compliance anyway.  This is
  a property of the models, not of the harness: a per-language instruction would
  have measured it instead of knowledge.
* **Instruction following is a separate axis.**  A model can know the answer
  and still fail a case because it added "Here are three bullets:" above the
  bullets or wrapped JSON in a code fence.  The ifeval pass rate is the number
  a chat user feels first, and it does not correlate with the MC accuracy: the
  best MC row is also the best ifeval row, but the MiniMind pair and RWKV-7
  order differently on the two.
* **This is not a leaderboard.**  The items are our own, deliberately easy
  (they are meant to be answerable by a bright child, which is roughly the
  ceiling of a 64M model).  They do not compare with published C-Eval / ARC
  numbers, which use thousands of items and full-size models.
* **Quantization is part of the model.**  LFM2.5 is measured at QAD q4 because
  that is the container that works best for it, the MiniMind pair at q8, pocket
  at q4 body + q6 head on a f32 stream grid, RWKV-7 at q8 with per-row scales.  A
  cross-precision comparison is a different experiment (`bench_mc.py` takes any
  container, so run both -- the two pocket rows are exactly that experiment).

## Reproducing every row

The three batteries, one command each (the protocol manifest supplies the preset
and seed count per container; an explicit flag here overrides it):

```bash
python3 engine/eval/bench_mc.py \
  --model minimind3-q8=models/minimind3/minimind3.q8.mmcf \
  --model minimind3-moe-q8=models/minimind3-moe/minimind3-moe.q8.mmcf \
  --model lfm2.5-qad-q4=models/lfm2.5-230m/qad/lfm2.5.qad.q4.mmcf \
  --data engine/eval/data/mc_zh.jsonl \
  --data engine/eval/data/mc_en.jsonl \
  --out /tmp/eval_mc --resume

python3 engine/eval/eval_ifeval.py \
  --model minimind3-q8=models/minimind3/minimind3.q8.mmcf --preset minimind --seeds 2 \
  --data engine/eval/data/ifeval.jsonl --out /tmp/eval_ifeval

python3 engine/eval/eval_translate.py \
  --model minimind3-q8=models/minimind3/minimind3.q8.mmcf \
  --model minimind3-moe-q8=models/minimind3-moe/minimind3-moe.q8.mmcf \
  --model lfm2.5-qad-q4=models/lfm2.5-230m/qad/lfm2.5.qad.q4.mmcf \
  --data engine/eval/data/translate.jsonl --out /tmp/eval_translate
```

RWKV-7, where two of the three need a flag (`--preset auto`, the default, picks
the rwkv preset from metadata key 16 by itself; the explicit flag pins it):

```bash
python3 engine/eval/bench_mc.py \
  --model rwkv7-q8r=models/rwkv7/packed/rwkv7-g1d-0.1b.q8r.chat.mmcf \
  --data engine/eval/data/mc_zh.jsonl --data engine/eval/data/mc_en.jsonl \
  --out /tmp/eval_mc --completion --resume

python3 engine/eval/eval_ifeval.py \
  --model rwkv7-q8r=models/rwkv7/packed/rwkv7-g1d-0.1b.q8r.chat.mmcf \
  --preset rwkv --seeds 2 \
  --data engine/eval/data/ifeval.jsonl --out /tmp/eval_ifeval

python3 engine/eval/eval_translate.py \
  --model rwkv7-q8r=models/rwkv7/packed/rwkv7-g1d-0.1b.q8r.chat.mmcf \
  --preset rwkv --data engine/eval/data/translate.jsonl --out /tmp/eval_translate
```

The RWKV-7a DeepEmbed rows use the same three commands with
`--model rwkv7a-q8r=models/rwkv7/packed/rwkv7a-g1d-0.1b.q8r.chat.mmcf`; add
`--mode cloze` to the `bench_mc.py` command for the cloze row, and use the
`eval_ppl.py` command below for its long-text PPL row.

MNN-Pocket, on its fixed grid and with absolute paths (the batteries spawn a
tokenizer probe whose cwd is not `engine/`):

```bash
cd engine
M=$(readlink -f ../models/pocket-qat/pocket-qat.q4q24.dedup.q6.mmcf)
E='--env GPU_LAYER=1 --env SEQ=512 --env KV=q16 --env KV_GRID=512 --env RES=f32 --env ACT=f32'
python3 eval/bench_mc.py      --model qat=$M --data eval/data/mc_en.jsonl \
    --data eval/data/mc_zh.jsonl $E --out /tmp/pocket_mc
python3 eval/eval_ifeval.py   --model qat=$M --preset greedy $E --out /tmp/pocket_if
python3 eval/eval_translate.py --model qat=$M --preset greedy $E --out /tmp/pocket_tr
```

`--resume` appends to `<out>/<model>.items.jsonl` and skips items already
scored, which is what a battery cut off by a tool timeout needs; every item's
four probabilities are kept there, so a surprising number can be re-checked
without the GPU.  One item costs 0.9 s on the dense model, 2.6 s on the LFM and
2.7 s on the MoE, so the full 100-item, three-model battery is ~10 minutes on the
laptop GPU.  The RWKV-7 runs of 2026-11-16 are archived at
`models/rwkv7/phase4/{eval_mc,eval_ifeval,eval_translate}/`, and the superseded
rounds next to them (chat-mode MC, greedy ifeval, truncated-template ifeval)
carry READMEs.

The chat and multiple-choice batteries reuse one engine worker per model by
default (loaded once; logits/token/PPL dumps are identical to the per-process
path).  `--no-reuse-worker` restores one process per request when a
per-request isolation check is needed.

The summaries are the machine-readable record of a run.  `eval_report.py` turns
them into a working markdown artifact for inspecting a campaign; it is not a
replacement for the durable rows in this page.  Refresh those rows here rather
than keeping a report only under `.bench/`:

```bash
python3 engine/eval/eval_report.py --dir /tmp/eval_mc /tmp/eval_ifeval \
  --dir /tmp/eval_translate --dir /tmp/eval_ppl --out /tmp/eval_tables.md
```

It groups MC mcf/cloze, IFEval, translation and PPL summaries, keeps the stored
confidence intervals and error counts, and leaves only the prose narrative to
be edited by hand.

For a whole campaign, put the shared model list, env and per-battery runs in
one manifest and let `eval_campaign.py` plan or execute it:

```json
{
  "version": 1,
  "out": "/tmp/eval_campaign",
  "models": [
    "minimind3-q8=models/minimind3/minimind3.q8.mmcf",
    "lfm2.5-qad-q4=models/lfm2.5-230m/qad/lfm2.5.qad.q4.mmcf"
  ],
  "env": {"GPU_LAYER": "1", "KV_PACK": "16"},
  "runs": [
    {"name": "mc_mcf", "battery": "mc",
     "args": ["--data", "engine/eval/data/mc_zh.jsonl",
              "--data", "engine/eval/data/mc_en.jsonl"]},
    {"name": "mc_cloze", "battery": "mc",
     "args": ["--mode", "cloze", "--data", "engine/eval/data/mc_zh.jsonl",
              "--data", "engine/eval/data/mc_en.jsonl"]},
    {"name": "ifeval", "battery": "ifeval", "args": ["--seeds", "2"]},
    {"name": "translate", "battery": "translate", "args": []},
    {"name": "ppl", "battery": "ppl", "args": ["--seq", "768"]}
  ]
}
```

`--plan` prints the exact commands without touching a GPU; `--resume` is
forwarded to every battery; each run writes into `<out>/<name>/` and the
campaign leaves `campaign.json` with the config hash, commands, return codes
and wall times, plus the combined `report.md`.  `--report-only --out-dir DIR`
rebuilds the report from existing summaries.

## Adding items

```json
{"id":"zh-051","lang":"zh","category":"math","difficulty":"medium",
 "question":"...","options":["...","...","...","..."],"answer":1,
 "why":"<=40 char justification"}
```

Rules that the tool relies on: exactly four distinct options; `answer` is the
0-based index; questions are self-contained and unambiguous; no "all of the
above"; no current events.  Keep the correct index roughly balanced across
A-D, or a letter-prior model scores above chance for free.

For instruction cases the schema is
`{"id","lang","prompt","gen","checks":[...],"good_example","bad_example"}`;
after editing, `--selftest` must report zero mismatches.

## Stratified long-text perplexity

`engine/data/ppl_test.txt` (1,264 B, ~250–420 tokens) stays pinned for
`engine/scripts/regression.sh` and must not be modified.  Because it fits inside
one window (`SEQ=512`–`768`) and covers a single Chinese paragraph, it never
exercises sliding-window warm-up, long-position KV/RoPE drift, or RWKV-7
continuous streaming (`PPL_STREAM=1`).

[`engine/eval/eval_ppl.py`](../engine/eval/eval_ppl.py) scores four self-contained
splits under `engine/eval/data/ppl/` (`manifest.json` pins SHA-256 checksums;
`--selftest` checks the corpus and statistics without a GPU):

| Split | Bytes | Domain | Role |
|---|---:|---|---|
| `zh_prose.txt` | 11,029 | Chinese science & history essays | long-form Chinese prose (non-AI domain) |
| `en_prose.txt` | 13,468 | English science & history essays | long-form English prose (non-AI domain) |
| `code_tech.txt` | 16,414 | repo C++ & Python (`ppl.cpp` + `evalkit.py`) | zero-contamination code, symbols & numeric stress |
| `long_doc.txt` | 17,490 | single unbroken physics treatise | 10–15 sliding windows; tests warm-up & `PPL_STREAM=1` |

Every run captures `PPL_DUMP` per `(model, split)` so same-tokenizer A/B pairs
report paired $\Delta\text{NLL}$, moving-block bootstrap 95% CIs (block size 64),
tail quantiles (`p50`/`p90`/`p95`/`p99`/`max`), worst degraded positions, and
**context-length** buckets (`0-127` through `2048+`, binned on the window-local
position the dump carries).  The document position is a different axis: it keeps
counting across windows whose session was rebuilt, so in the windowed protocol
it says nothing about how much context the model had, and it restarts at 1 in
every split, so the pooled comparison does not bin on it.  A pair whose window
layouts differ is refused -- two runs with a different `SEQ` or `PPL_STRIDE`
score the same tokens at different context lengths, which is not one
measurement.

Single-container reference (`GPU_LAYER=1 KV_PACK=16 RWKV_GPU=1`, protocol
`rwkv7*.mmcf` with `SEQ=512 PPL_STREAM=1`, Iris Xe, 2026-12-15):

| Model | Tokens | Weighted PPL | `zh_prose` | `en_prose` | `code_tech` | `long_doc` |
|---|---:|---:|---:|---:|---:|---:|
| RWKV-7a 0.1B q8r (DeepEmbed) | 14,476 | 12.4620 | 10.7498 | 18.6009 | 8.2510 | 19.4464 |

Reference Iris Xe quantization-loss pairs (2026-12-14, `GPU_LAYER=1 KV=q16`;
Pocket adds `KV_GRID=512 RES=f32 ACT=f32`).  The MiniMind-family containers carry
their completion BOS from this date on (key 8 `bos = <|im_start|>`, key 10
`add_bos = 0`), so a `--ppl` run and a chat run start on the same token:

| Pair | Scope | Tokens | Baseline PPL | Target PPL | Paired $\Delta\text{NLL}$ | Relative PPL (95% block-CI) |
|---|---|---:|---:|---:|---:|---|
| MiniMind3 `q4` vs `q8` (`SEQ=768`) | all 4 splits (54 windows) | 21,255 | 19.4217 | 24.4760 | +0.23130 | +26.02% [+24.60%, +27.62%] |
| MiniMind3 `q4` vs `q8` (`SEQ=768`) | `zh_prose` / `en_prose` / `code_tech` / `long_doc` | 3,551 / 4,735 / 6,980 / 5,989 | 34.1974 / 19.3959 / 16.5498 / 16.7515 | 42.1063 / 25.5543 / 20.0539 / 21.6323 | +0.20805 / +0.27574 / +0.19205 / +0.25570 | +23.13% / +31.75% / +21.17% / +29.14% |
| MiniMind3 `q8` vs `i16` (`SEQ=768`) | `zh_prose + long_doc` | 9,540 | 21.7361 | 21.8485 | +0.00515 | +0.52% [+0.15%, +0.87%] |
| MiniMind3 `q4` vs `i16` (`SEQ=768`) | `zh_prose + long_doc` | 9,540 | 21.7361 | 27.7183 | +0.24312 | +27.52% [+25.44%, +29.59%] |
| Feng-30M `q4` vs `q8` (`SEQ=512`) | `zh_prose + long_doc` | 9,371 | 105.7376 | 111.0186 | +0.04874 | +4.99% [+4.33%, +5.67%] |
| MiniMind3-MoE `q4` vs `q8` (`SEQ=768`) | `zh_prose + long_doc` | 9,540 | 26.7995 | 31.4187 | +0.15902 | +17.24% [+14.78%, +19.24%] |
| MiniMind2-small `q8` vs `i16` (`SEQ=512`) | `zh_prose + long_doc` | 9,577 | 44.3560 | 45.0361 | +0.01522 | +1.53% [+0.91%, +2.25%] |
| MiniMind2-small `q4` vs `i16` (`SEQ=512`) | `zh_prose + long_doc` | 9,577 | 44.3560 | 67.5415 | +0.42050 | +52.27% [+47.03%, +58.00%] |
| RWKV-7 0.1B `q4` vs `q8r` (`SEQ=512`, `PPL_STREAM=1`) | `long_doc` (1 continuous pass) | 3,321 | 23.7875 | 30.5764 | +0.25107 | +28.54% [+24.43%, +32.10%] |
| RWKV-7 0.1B `q8r.q4head` vs `q8r` (`PPL_STREAM=1`) | `long_doc` (pure Q4 head) | 3,321 | 23.7875 | 24.5281 | +0.03066 | +3.11% [+2.22%, +4.12%] |
| RWKV-7 0.1B `q4.q4head` vs `q4` (`PPL_STREAM=1`) | `long_doc` (pure Q4 head on Q4) | 3,321 | 30.5764 | 31.4748 | +0.02896 | +2.94% [+1.82%, +3.91%] |
| RWKV-7 0.1B `q4.q4head` vs `q8r` (`PPL_STREAM=1`) | `long_doc` (Q4 body + Q4 head) | 3,321 | 23.7875 | 31.4748 | +0.28003 | +32.32% [+27.68%, +36.35%] |
| LFM2.5-230M `q4.q6` vs `q4.dedup` (`SEQ=512`) | `long_doc` (13 windows) | 3,334 | 31.6277 | 29.1365 | -0.08204 | -7.88% [-10.25%, -5.64%] |
| LFM2.5-230M `qad.q4` vs `q4.dedup` (`SEQ=512`) | `long_doc` (13 windows) | 3,334 | 31.6277 | 30.4433 | -0.03817 | -3.74% [-6.92%, -1.08%] |
| MNN-Pocket 0.3B `qat.q4q24.q6` vs `q4.dedupq8` (`SEQ=512`) | `long_doc` (12 windows, diff ckpt) | 3,292 | 186.5210 | 155.5466 | -0.18160 | -16.61% [-23.61%, -9.27%] |

Reading the pairs:

* **The short file is no longer a biased sample**: on `engine/data/ppl_test.txt`
  (`SEQ=768`) MiniMind3 `q4` vs `q8` reads 24.1419 against 30.7687, +27.45%,
  while the 21,255-token corpus reads +26.02% (worst on `en_prose` at +31.75%,
  tightest on `code_tech` at +21.17%).  The 2026-12-12 pair read +19.74% short
  against +37.23% corpus; both were measured without the completion BOS, and
  with it the two agree.  (`PPL_EXPECT` / `Q4_PPL_EXPECT` are these two numbers.)
* **Q8 costs about a percent against i16**: MiniMind3 +0.52% [+0.15%, +0.87%]
  and MiniMind2-small +1.53% [+0.91%, +2.25%], both significant and both under
  2%.  The 2026-12-12 rows read -0.80% and -2.90% with a CI that crossed zero;
  q8 reading *better* than i16 was the no-BOS regime, not the quantization.
* **Head quantization is cheap compared to body Q4, and the LFM 6-bit head is
  free**: on RWKV-7 0.1B, `q4head` saves 38 MB for +3.11% on `q8r` (+2.94% on
  `q4`), an order of magnitude smaller than Q4 body (+28.54%).  On LFM2.5-230M
  the `q6` head reads 7.88% *better* than `dedup` while saving 16.5 MB, and
  `qad` 3.74% better.  The 2026-12-12 LFM rows (+1.45% / +18.86%) were measured
  before the `ppl.cpp` window-BOS pin, which left every window after the first
  cold.
* **Architecture & QAT effects**: Feng-30M tolerates Q4 well (+4.99%),
  MiniMind3-MoE loses +17.24% with sharp tail spikes from top-1 routing flips,
  and MiniMind2-small loses +52.27% under Q4 -- a quarter of the 2026-12-12 row
  (+244.20%), which compared against a baseline that had collapsed without the
  BOS.  MNN-Pocket's QAT checkpoint (`pocket-qat.q4q24.dedup.q6.mmcf`, 198.0 MB)
  beats the non-QAT one (212.7 MB) by -16.61% despite using a 6-bit head.
* **The completion BOS is in the container, not in the measurement**: every
  MiniMind-family container records `bos = <|im_start|>` (key 8) with key 10
  `add_bos = 0`, so `--ppl`, `--prompt` and the chat path all start on the same
  token.  With `bos = -1` the same containers read MiniMind3 q8 278.2794 on
  `ppl_test.txt` against 24.0730 with the marker (2026-12-14, each container's
  own seq), MiniMind2-small q8 14999.1892 against 24.4800, MiniMind3-MoE q8
  364.6646 against 22.5513.  `mmcf_pack.py` refuses to write that choice
  silently now; MNN-Pocket is worse with either candidate BOS (+0.4176 nats
  with `<|im_start|>`, +0.0959 with `<|endoftext|>`, same scored tokens) and
  keeps `bos = -1`, which is also why the window pin below never touched it.
  - The two RWKV-7 `.q4head.` containers were packed before the packer derived
    the RWKV specials; they now carry `bos/eos/stop = 0/261/261` like their
    siblings, so the three head rows are measured on the same 3,321 tokens as
    their baselines instead of a hand-trimmed `[16:]`.
  - `engine/src/frontend/ppl.cpp` pins `bos_id` at `j=0` of every sliding
    window; that is what keeps a multi-window row comparable to its baseline,
    and the LFM2.5 numbers above depend on it (its `bos = 1`; a container with
    no BOS cannot be affected).

```bash
python3 engine/eval/eval_ppl.py --selftest
python3 engine/eval/eval_ppl.py \
  --model mm3-q8=models/minimind3/minimind3.q8.mmcf \
  --model mm3-q4=models/minimind3/minimind3.q4.mmcf \
  --seq 768 --out /tmp/eval_ppl_mm3 --resume
python3 engine/eval/eval_ppl.py \
  --model rwkv7-q8r=models/rwkv7/packed/rwkv7-g1d-0.1b.q8r.chat.mmcf \
  --model rwkv7-q4=models/rwkv7/packed/rwkv7-g1d-0.1b.q4.chat.mmcf \
  --seq 512 --stream --splits long_doc --out /tmp/eval_ppl_rwkv --resume

python3 engine/eval/eval_ppl.py \
  --model rwkv7a-q8r=models/rwkv7/packed/rwkv7a-g1d-0.1b.q8r.chat.mmcf \
  --seq 512 --stream --out /tmp/eval_ppl_rwkv7a --resume
```
