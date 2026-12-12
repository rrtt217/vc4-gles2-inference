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
            if (FILE* pf = ppl_dump.get()) fprintf(pf, "%ld %d %.6f\n", t, tokens[t], -logp);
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
    long next = 1;                                  // first token still to score
    // One line over the whole run: on the board this is minutes.  Its size is
    // not stated -- the window count comes from this loop's own warm-up
    // arithmetic (the first window covers `span` tokens, every later one
    // `stride`), and re-deriving it here would be a second copy of the protocol
    // to drift.  So the line is a count and a clock.
    g_progress.begin_open("ppl", "win");
    while (next < n) {
        if (g_stop) break;
        const long a = windows == 0 ? 0 : next - warm;   // first token fed
        const long len = std::min((long)span, n - a);
        if (len < 2 || a < 0) break;
        Session win(model, gpu);
        for (long j = 0; j + 1 < len; ++j) {
            if (g_stop) break;
            const long t = a + j + 1;               // token this position predicts
            const bool score = t >= next;
            // Prefill query batching: the warm-up run (positions whose
            // prediction is not scored) goes through the group path when it
            // is on, so --ppl exercises it; scored positions stay serial
            // because each needs its own logits.
            if (!score && win.group_ok() && a + j + 2 < next && j + 2 < len) {
                size_t group_n = (size_t)win.group_size();
                group_n = std::min(group_n, (size_t)(next - a - j - 1));
                group_n = std::min(group_n, (size_t)(len - j - 1));
                vector<int> group_toks(tokens.begin() + (a + j),
                                       tokens.begin() + (a + j + (long)group_n));
                win.step_group(group_toks, (int)j, false);
                j += (long)group_n - 1;
                continue;
            }
            vector<float> lg = win.step(tokens[a + j], (int)j, score);
            if (!score) continue;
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
            // PPL_DUMP=path writes one line per scored token.  The mean is
            // not enough to see what a gap is made of: a handful of
            // catastrophic positions and a uniform 2% error both raise PPL.
            if (FILE* pf = ppl_dump.get()) fprintf(pf, "%ld %d %.6f\n", t, tokens[t], -logp);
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
