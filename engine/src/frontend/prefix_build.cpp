// `--build-prefix-cache PROMPTFILE OUT`: write one KV cache and exit.
//
// Moved out of `main()` (2026-11-14, P2-1 of the 2026-11-13 audit).  The header is
// rendered with the container's own template when the prompt argument is `-` or
// `auto` (the Python builder used to hard-code ChatML, which is wrong for every
// template that is not ChatML); a real file is tokenised as raw text instead.
// `docs/prefix-cache.md` owns the format and the measurements.

#include "frontend/prefix_build.h"

#include "frontend/chattmpl.h"
#include "frontend/cli.h"
#include "core/common.h"
#include "core/model.h"
#include "core/session.h"
#include "frontend/tokenizer.h"

#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

int build_prefix_cache(Model& model, Tokenizer& tokenizer,
                       const ChatTemplate* chat_tmpl, const Options& opt,
                       const std::string& tools_array, bool enc_bos,
                       const std::string& bos_str, const std::string& eos_str,
                       bool quiet, Session& session) {

    vector<int> tokens;
    const bool auto_header = opt.build_cache_prompt == "-" || opt.build_cache_prompt == "auto";
    uint64_t system_fnv = 0, tools_fnv = 0;
    if (auto_header) {
        // Render the header the way a request would: the container's own
        // template, the system prompt and the tool list.  This is the whole
        // point of the mode -- the Python builder used to hard-code ChatML,
        // which is wrong for every other template.
        if (!chat_tmpl) {
            cerr << "no chat template in this container; pass a prompt file instead of '-'\n";
            return 1;
        }
        vector<ChatMsg> msgs;
        ChatMsg sys;
        sys.role = "system";
        sys.content = opt.system_prompt;
        msgs.push_back(sys);
        vector<PromptPart> parts;
        try {
            parts = chat_tmpl->render(msgs, tools_array, /*add_generation_prompt=*/false,
                                      opt.open_thinking, bos_str, eos_str);
        } catch (const std::exception& e) {
            cerr << "chat template failed: " << e.what() << "\n";
            return 1;
        }
        tokens = tokenizer.encode_parts(parts, enc_bos, enc_bos);
        system_fnv = fnv64(opt.system_prompt);
        // The *raw* tools text, so a verifier can hash what it passed
        // without reproducing the array normalisation.
        tools_fnv = fnv64(opt.tools_json);
        if (!quiet)
            cerr << "CACHE_HEADER template=" << (model.template_name.empty() ? "(kind)" : model.template_name)
                 << " system=" << opt.system_prompt.size() << " B tools=" << tools_array.size() << " B\n";
    } else {
        string text;
        if (!read_text_file(opt.build_cache_prompt, text)) { cerr << "cannot read cache prompt\n"; return 1; }
        tokens = tokenizer.encode(text, false, false);
    }
    if (tokens.empty() || (int)tokens.size() > model.seq) {
        cerr << "cache prompt empty or too long (" << tokens.size() << ")\n"; return 1;
    }
    // One bar over the prompt: this mode reads nothing but a prompt file and
    // then prefills it, so the wait is exactly this loop.
    ProgressScope pref("prefill", tokens.size(), "tok");
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (g_stop) return 1;
        if (session.group_ok() && i + 1 < tokens.size() && (int)i + 1 < model.seq) {
            size_t n = std::min((size_t)session.group_size(), tokens.size() - i);
            n = std::min(n, (size_t)(model.seq - (int)i));
            vector<int> span(tokens.begin() + i, tokens.begin() + i + (long)n);
            session.step_group(span, (int)i, false);
            pref.set(i + n);
            i += n - 1;
        } else if (session.prefill_batch_ok()) {
            // RWKV-7: the same chunked prefill a chat turn runs.  The fused loop
            // and the batched prefill reach different states for the same tokens
            // (docs/rwkv7.md known gap 2), so a snapshot built by one and resumed
            // by the other answers from a state nobody computed.  The file
            // records which loop made it; building it with the chat's own loop is
            // what makes the default configuration usable at all.
            size_t n = (size_t)session.prefill_batch_size();
            n = std::min(n, tokens.size() - i);
            n = std::min(n, (size_t)(model.seq - (int)i));
            vector<int> span(tokens.begin() + i, tokens.begin() + i + (long)n);
            session.prefill_batch(span, false);
            pref.set(i + n);
            i += n - 1;
        } else {
            session.step(tokens[i], (int)i, false);
            pref.set(i + 1);
        }
    }
    pref.end();
    if (!session.save_prefix_cache(opt.build_cache_out, tokens, system_fnv, tools_fnv)) {
        cerr << "cannot save prefix cache (GPU attention required)\n"; return 1;
    }
    cout << "CACHE_SAVED " << opt.build_cache_out << " tokens=" << tokens.size() << "\n";
    return 0;
}
