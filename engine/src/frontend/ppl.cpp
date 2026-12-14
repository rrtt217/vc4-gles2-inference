// `--ppl`: perplexity of a text file, one sliding window at a time.
//
// Moved out of `main()` (2026-11-14, P2-1 of the 2026-11-13 audit).  It is the one
// number the gate pins (270.3170 on Xe, 271.2855 on the Pi Zero), so it is also the
// best-instrumented thing to extract: if the move changes anything, the gate says
// so immediately.
//
// Two rules live here and must not be "simplified":
//   - the text goes in *with* BOS (this path feeds raw text, no template);
//   - a window warms up on `warm` tokens before scoring `stride` of them, because
//     a window that starts mid-text is cold and a cold window is not a perplexity
//     (docs/benchmarks.md, 2026-11-12).

#include "core/common.h"
#include "core/model.h"
#include "core/session.h"
#include "frontend/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

int run_ppl(const std::string& ppl_path, Model& model, GPU& gpu, Tokenizer& tokenizer) {
    if (model.is_encdec()) {
        cerr << "--ppl is not supported for encoder-decoder models\n";
        return 1;
    }
    string text;
    if (!read_text_file(ppl_path, text)) { cerr << "cannot read " << ppl_path << "\n"; return 1; }
    // BOS, because this path feeds raw text to the model and no template is
    // involved.  It used to pass false/false, which is what chat *without*
    // a BOS policy means -- and for LFM2.5 (whose template supplies
    // <|startoftext|>) it measured a prompt the model never sees: PPL 85.4
    // without the BOS against 14.7 with it, nats 4.45 against 2.69.  It is
    // also what llama.cpp's llama-perplexity does (add_special from the
    // GGUF's add_bos_token).
    auto tokens = tokenizer.encode(text, /*bos=*/true, /*dummy_prefix=*/false);
    if ((int)tokens.size() < 4) { cerr << "not enough tokens\n"; return 1; }
    // Score every token of the file, in windows of at most SEQ tokens.
    //
    // A window that starts mid-text is cold: it has no left context, and on
    // a real document that costs ~1.8 nats/token (measured 2026-11-12 on
    // this file: 3.80 nats with the document before it, 5.61 starting at
    // token 512 -- f32 numpy, so it is the model and not the engine).  So a
    // sum of cold windows is not a perplexity anyone else reports, and the
    // 2026-11-11 note that called it a window-by-window degradation was
    // reading llama.cpp's warm chunks against our cold ones.
    //
    // Each window therefore warms up on the tokens before the ones it
    // scores: it feeds `span` tokens and scores the last `stride` of them,
    // which is the sliding-window protocol (`--ppl-stride` in llama.cpp,
    // `--stride` in HuggingFace's evaluate).  Default stride is SEQ/2 so
    // every scored token has at least SEQ/2 tokens of context and each
    // window pays half its passes for context.  PPL_STRIDE=0 restores the
    // old cold-window behaviour (stride SEQ-1, no warm-up), which is the
    // only way to reproduce the pre-2026-11-12 long-file numbers.
    const int span = model.seq;
    int stride = span / 2 > 0 ? span / 2 : 1;
    if (const char* ps = getenv("PPL_STRIDE")) stride = atoi(ps);
    if (stride < 0) stride = 0;
    if (stride == 0) stride = span - 1;             // cold windows
    if (stride > span - 1) stride = span - 1;
    const int warm = span - stride;                 // context tokens per window
    std::unique_ptr<FILE, int(*)(FILE*)> ppl_dump(nullptr, fclose);
    if (const char* dp = getenv("PPL_DUMP")) {
        if (*dp) {
            FILE* f = fopen(dp, "w");
            if (!f) {
                cerr << "ppl: cannot open PPL_DUMP path " << dp << "\n";
                return 1;
            }
            ppl_dump.reset(f);
        }
    }
    double nll = 0.0;
    long cnt = 0;
    int windows = 0;
    bool failed = false;
    const long n = (long)tokens.size();
    // RWKV-7 keeps an O(1) recurrent state with no fixed context window:
    // PPL_STREAM=1 scores the whole file in a single continuous pass instead of
    // resetting the state at every SEQ boundary.
    if (model.is_rwkv() && env_flag("PPL_STREAM")) {
        Session win(model, gpu);
        g_progress.begin("ppl", (uint64_t)(n - 1));
        for (long j = 0; j + 1 < n; ++j) {
            if (g_stop) break;
            const long t = j + 1;
            vector<float> lg = win.step(tokens[j], (int)j, true);
            if (tokens[t] < 0 || (int)lg.size() <= tokens[t]) {
                cerr << "ppl: logits size " << lg.size()
                     << " out of range for token " << tokens[t]
                     << " at pos " << t << "\n";
                failed = true;
                break;
            }
            double mx = -1e30;
            for (float v : lg) mx = max((double)v, mx);
            double se = 0.0;
            for (float v : lg) se += exp((double)v - mx);
            double logp = ((double)lg[tokens[t]] - mx) - log(se);
            nll += -logp;
            // One continuous pass, so the window-local position *is* the
            // document position here (window 0, no reset).
            if (FILE* pf = ppl_dump.get())
                fprintf(pf, "%ld %d %.6f 0 %ld\n", t, tokens[t], -logp, j);
            ++cnt;
            g_progress.set((size_t)cnt);
        }
        g_progress.end();
        if (failed) return 1;
        if (g_stop) {
            cerr << "ppl: interrupted after " << cnt << "/" << (n - 1) << " tokens\n";
            return 130;
        }
        if (!cnt) { cerr << "no tokens scored\n"; return 1; }
        printf("PPL %.4f  nll=%.4f  tokens=%ld  windows=1  stream=1\n",
               exp(nll / cnt), nll / cnt, cnt);
        return 0;
    }
    const int bos_id = tokenizer.bos_id();
    long next = 1;                                  // first token still to score
    // One line over the whole run: on the board this is minutes.  Its size is
    // not stated -- the window count comes from this loop's own warm-up
    // arithmetic (the first window covers `span` tokens, every later one
    // `stride`), and re-deriving it here would be a second copy of the protocol
    // to drift.  So the line is a count and a clock.
    g_progress.begin_open("ppl", "win");
    while (next < n) {
        if (g_stop) break;
        // Models with an explicit BOS (e.g. LFM2.5 bos=1) rely on it at pos 0
        // as an attention sink.  Pinning it at j=0 of every sliding window
        // (matching llama-perplexity) keeps win1+ on the same distribution as
        // win0; win0 already has tokens[0] == bos_id, so single-window runs
        // (including regression.sh) are bit-for-bit unchanged.
        const bool win_bos = (windows > 0 && bos_id >= 0);
        vector<int> wtoks;
        long t_base = 0;                            // doc index predicted by wtoks[j] is t_base + j
        if (win_bos) {
            const long warm_doc = std::max(0L, (long)warm - 1);
            const long a = std::max(0L, next - warm_doc);
            const long doc_len = std::min((long)(span - 1), n - a);
            if (doc_len < 1) break;
            wtoks.reserve((size_t)(doc_len + 1));
            wtoks.push_back(bos_id);
            wtoks.insert(wtoks.end(), tokens.begin() + a, tokens.begin() + a + doc_len);
            t_base = a;                             // j=0 (bos) predicts tokens[a]
        } else {
            const long a = windows == 0 ? 0 : next - warm;
            const long len = std::min((long)span, n - a);
            if (len < 2 || a < 0) break;
            wtoks.assign(tokens.begin() + a, tokens.begin() + a + len);
            t_base = a + 1;                         // j=0 (tokens[a]) predicts tokens[a+1]
        }
        const long wlen = (long)wtoks.size();
        Session win(model, gpu);
        for (long j = 0; j + 1 < wlen; ++j) {
            if (g_stop) break;
            const long t = t_base + j;              // doc token this position predicts
            const bool score = t >= next;
            // Prefill query batching: the warm-up run (positions whose
            // prediction is not scored) goes through the group path when it
            // is on, so --ppl exercises it; scored positions stay serial
            // because each needs its own logits.
            if (!score && win.group_ok() && t + 1 < next && j + 2 < wlen) {
                size_t group_n = (size_t)win.group_size();
                group_n = std::min(group_n, (size_t)(next - t));
                group_n = std::min(group_n, (size_t)(wlen - j - 1));
                vector<int> group_toks(wtoks.begin() + j,
                                       wtoks.begin() + j + (long)group_n);
                win.step_group(group_toks, (int)j, false);
                j += (long)group_n - 1;
                continue;
            }
            vector<float> lg = win.step(wtoks[j], (int)j, score);
            if (!score) continue;
            const int target = wtoks[j + 1];
            if (target < 0 || (int)lg.size() <= target) {
                cerr << "ppl: logits size " << lg.size()
                     << " out of range for token " << target
                     << " at pos " << t << "\n";
                failed = true;
                break;
            }
            double mx = -1e30;
            for (float v : lg) mx = max((double)v, mx);
            double se = 0.0;
            for (float v : lg) se += exp((double)v - mx);
            double logp = ((double)lg[target] - mx) - log(se);
            nll += -logp;
            // PPL_DUMP=path writes one line per scored token.  The mean is
            // not enough to see what a gap is made of: a handful of
            // catastrophic positions and a uniform 2% error both raise PPL.
            // The last two columns are the window index and the position inside
            // it, which is the context length the model actually had.  `t` is
            // the document index and keeps counting across windows whose
            // session was rebuilt, so only the window-local column is a
            // position the model saw -- and two runs with a different span or
            // stride score the same tokens at different context lengths, which
            // the dump can now say instead of leaving to the reader.
            if (FILE* pf = ppl_dump.get())
                fprintf(pf, "%ld %d %.6f %d %ld\n", t, target, -logp, windows, j);
            ++cnt;
            next = t + 1;
        }
        if (failed) break;
        ++windows;
        g_progress.set((uint64_t)windows);
    }
    g_progress.end();
    if (failed) return 1;
    if (g_stop) {
        cerr << "ppl: interrupted after " << cnt << "/" << (n - 1) << " tokens\n";
        return 130;
    }
    if (!cnt) { cerr << "no tokens scored\n"; return 1; }
    printf("PPL %.4f  nll=%.4f  tokens=%ld  windows=%d  span=%d  stride=%d\n",
           exp(nll / cnt), nll / cnt, cnt, windows, span, stride);
    return 0;
}
