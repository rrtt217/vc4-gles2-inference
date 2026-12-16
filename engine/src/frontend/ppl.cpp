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

#include "frontend/ppl.h"

#include "core/common.h"
#include "core/model.h"
#include "core/session.h"
#include "core/adapter.h"
#include "frontend/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

// Shared by the CLI and the worker's `ppl` control op.  `reuse_session` is null
// for the CLI (a fresh Session per window, matching the historical gate); the
// worker passes its resident Session so a battery of short texts pays neither a
// process start nor a GL context rebuild, and each window still resets state.
static PplResult ppl_core(const std::string& ppl_path, Model& model, GPU& gpu,
                          Tokenizer& tokenizer, Session* reuse_session,
                          const Adapter* adapter, FILE* ppl_dump) {
    PplResult res;
    if (model.is_encdec()) {
        res.error = "--ppl is not supported for encoder-decoder models";
        return res;
    }
    string text;
    if (!read_text_file(ppl_path, text)) {
        res.error = "cannot read " + ppl_path;
        return res;
    }
    // BOS, because this path feeds raw text to the model and no template is
    // involved.  It used to pass false/false, which is what chat *without*
    // a BOS policy means -- and for LFM2.5 (whose template supplies
    // <|startoftext|>) it measured a prompt the model never sees: PPL 85.4
    // without the BOS against 14.7 with it, nats 4.45 against 2.69.  It is
    // also what llama.cpp's llama-perplexity does (add_special from the
    // GGUF's add_bos_token).
    auto tokens = tokenizer.encode(text, /*bos=*/true, /*dummy_prefix=*/false);
    if ((int)tokens.size() < 4) {
        res.error = "not enough tokens";
        return res;
    }
    const int span = model.seq;
    int stride = span / 2 > 0 ? span / 2 : 1;
    if (const char* ps = getenv("PPL_STRIDE")) stride = atoi(ps);
    if (stride < 0) stride = 0;
    if (stride == 0) stride = span - 1;             // cold windows
    if (stride > span - 1) stride = span - 1;
    const int warm = span - stride;                 // context tokens per window
    res.span = span;
    res.stride = stride;
    const long n = (long)tokens.size();
    res.total_tokens = n - 1;
    double nll = 0.0;
    long cnt = 0;
    int windows = 0;
    bool failed = false;

    auto use_session = [&](std::unique_ptr<Session>& owned) -> Session& {
        if (reuse_session) {
            // Do NOT Session::reset() here: reset() destroys and reconstructs
            // the session, and a reconstruct calls GPU::init_rwkv() which
            // allocates new scene textures without releasing the old ones.
            // The worker's ppl op repeats this per item/window, so that path
            // leaked GPU textures (very visibly on a DeepEmbed container).
            // Clear the running state in place instead; the next window starts
            // at position 0 and overwrites its KV rows as it goes.
            reuse_session->zero_conv_state();
            reuse_session->zero_rwkv_state();
            return *reuse_session;
        }
        owned = std::make_unique<Session>(model, gpu);
        if (adapter) {
            string aerr;
            if (!owned->set_adapter(adapter, &aerr)) {
                cerr << "adapter: " << aerr << "\n";
                exit(2);
            }
            owned->zero_rwkv_state();
        }
        return *owned;
    };

    // RWKV-7 keeps an O(1) recurrent state with no fixed context window:
    // PPL_STREAM=1 scores the whole file in a single continuous pass instead of
    // resetting the state at every SEQ boundary.
    if (model.is_rwkv() && env_flag("PPL_STREAM")) {
        res.stream = true;
        std::unique_ptr<Session> owned;
        Session& win = use_session(owned);
        g_progress.begin("ppl", (uint64_t)(n - 1));
        for (long j = 0; j + 1 < n; ++j) {
            if (g_stop) break;
            const long t = j + 1;
            vector<float> lg = win.step(tokens[j], (int)j, true);
            if (tokens[t] < 0 || (int)lg.size() <= tokens[t]) {
                res.error = "ppl: logits size " + std::to_string(lg.size()) +
                            " out of range for token " + std::to_string(tokens[t]) +
                            " at pos " + std::to_string(t);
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
            if (FILE* pf = ppl_dump)
                fprintf(pf, "%ld %d %.6f 0 %ld\n", t, tokens[t], -logp, j);
            ++cnt;
            g_progress.set((size_t)cnt);
        }
        g_progress.end();
        if (failed) return res;
        res.nll = nll;
        res.tokens = cnt;
        if (g_stop) {
            res.interrupted = true;
            res.error = "ppl: interrupted after " + std::to_string(cnt) + "/" +
                        std::to_string(n - 1) + " tokens";
            return res;
        }
        if (!cnt) {
            res.error = "no tokens scored";
            return res;
        }
        res.ok = true;
        res.ppl = exp(nll / cnt);
        res.windows = 1;
        return res;
    }

    const int bos_id = tokenizer.bos_id();
    long next = 1;                                  // first token still to score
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
        std::unique_ptr<Session> owned;
        Session& win = use_session(owned);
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
                res.error = "ppl: logits size " + std::to_string(lg.size()) +
                            " out of range for token " + std::to_string(target) +
                            " at pos " + std::to_string(t);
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
            // it, which is the context length the model actually had.
            if (FILE* pf = ppl_dump)
                fprintf(pf, "%ld %d %.6f %d %ld\n", t, target, -logp, windows, j);
            ++cnt;
            next = t + 1;
        }
        if (failed) break;
        ++windows;
        g_progress.set((uint64_t)windows);
    }
    g_progress.end();
    res.nll = nll;
    res.tokens = cnt;
    res.windows = windows;
    if (failed) return res;
    if (g_stop) {
        res.interrupted = true;
        res.error = "ppl: interrupted after " + std::to_string(cnt) + "/" +
                    std::to_string(n - 1) + " tokens";
        return res;
    }
    if (!cnt) {
        res.error = "no tokens scored";
        return res;
    }
    res.ok = true;
    res.ppl = exp(nll / cnt);
    return res;
}

int run_ppl(const std::string& ppl_path, Model& model, GPU& gpu,
            Tokenizer& tokenizer, const Adapter* adapter) {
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
    PplResult r = ppl_core(ppl_path, model, gpu, tokenizer, nullptr, adapter,
                           ppl_dump.get());
    if (!r.error.empty()) cerr << r.error << "\n";
    if (r.interrupted) return 130;
    if (!r.ok) return 1;
    if (r.stream) {
        printf("PPL %.4f  nll=%.4f  tokens=%ld  windows=1  stream=1\n",
               r.ppl, r.nll, r.tokens);
    } else {
        printf("PPL %.4f  nll=%.4f  tokens=%ld  windows=%d  span=%d  stride=%d\n",
               r.ppl, r.nll, r.tokens, r.windows, r.span, r.stride);
    }
    return 0;
}

PplResult score_ppl(const std::string& ppl_path, Model& model, GPU& gpu,
                    Tokenizer& tokenizer, Session& session,
                    const std::string& dump_path) {
    std::unique_ptr<FILE, int(*)(FILE*)> ppl_dump(nullptr, fclose);
    if (!dump_path.empty()) {
        FILE* f = fopen(dump_path.c_str(), "w");
        if (!f) {
            PplResult r;
            r.error = "ppl: cannot open PPL_DUMP path " + dump_path;
            return r;
        }
        ppl_dump.reset(f);
    }
    return ppl_core(ppl_path, model, gpu, tokenizer, &session, nullptr, ppl_dump.get());
}
