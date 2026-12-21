// The worker protocol: `engine_mm3 --worker`, one request at a time.
//
// Moved out of `main()` (2026-11-14, P2-1 of the 2026-11-13 audit).  It is the one
// part of main() whose per-turn state nothing else shares -- its own request loop,
// its own sampler, its own event stream -- which is why it could be lifted whole.
// The stdin reader came with it: a cancel has to be seen *while* a request is
// generating, so the buffer is the worker's, not the CLI's.  The protocol is
// documented in `server/README.md`; `scripts/swap_matrix.py` drives it.

#include "frontend/worker.h"
#include "core/switches.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <poll.h>
#include <unistd.h>

#include "core/common.h"
#include "jinja/json.h"   // -isystem third_party
#include "constrain/grammar.h"
#include "constrain/gbnf.h"
#include "constrain/gbnf_full.h"
#include "constrain/schema.h"
#include "frontend/sampling.h"
#include "frontend/tools.h"
#include "frontend/ppl.h"



// Requests and control lines arrive on stdin, and a *cancel* has to be seen
// while a request is generating -- which getline() cannot do without swallowing
// the next request.  One buffer, filled from the raw fd, serves both: blocking
// lines for the request loop, and a non-consuming peek for the token loop.
static std::string g_inbuf;

static bool stdin_fill(int timeout_ms) {
    struct pollfd fd = {0, POLLIN, 0};
    if (poll(&fd, 1, timeout_ms) <= 0) return false;
    char tmp[4096];
    const ssize_t n = read(0, tmp, sizeof(tmp));
    if (n <= 0) return false;
    g_inbuf.append(tmp, (size_t) n);
    return true;
}

// timeout_ms < 0 blocks until a line arrives or the stream closes; 0 only takes
// what is already there.
static bool stdin_line(std::string& line, int timeout_ms) {
    for (;;) {
        const size_t nl = g_inbuf.find('\n');
        if (nl != std::string::npos) {
            line = g_inbuf.substr(0, nl);
            g_inbuf.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            return true;
        }
        if (!stdin_fill(timeout_ms)) {
            if (timeout_ms >= 0) return false;
            if (g_inbuf.empty()) return false;      // EOF
            line.swap(g_inbuf);
            g_inbuf.clear();
            return true;
        }
    }
}

// Is the buffer's first line a cancel?  Consumes it only then, so a request that
// arrived early stays queued for the request loop.
static bool take_pending_cancel() {
    const size_t nl = g_inbuf.find('\n');
    if (nl == std::string::npos) return false;
    const std::string head = g_inbuf.substr(0, nl);
    if (head.find("\"op\"") == std::string::npos || head.find("cancel") == std::string::npos)
        return false;
    g_inbuf.erase(0, nl + 1);
    return true;
}

// The server speaks bits (`KV_PACK=16`), so this field stays numeric: the
// packed width, 0 for the one-value-a-texel encodings.  The axis itself is
// `KV=i24|q8|q16|bf16|f32` since 2026-11-17; KV_PACK is a legacy spelling
// kRenames understands.  One definition: the startup `ready` event and the
// `stats` op have to report the same number.
static long long kv_bits() {
    const char* kv = sw_str("KV");
    if (kv && !strcmp(kv, "q16")) return 16LL;
    if (kv && !strcmp(kv, "q8")) return 8LL;
    return 0LL;
}

int run_worker(App& app, Session& session, bool enc_bos, bool chat_dump) {

    // Every worker event is a JSON object; common_json decides the spelling
    // (escaping, numbers) so no line here assembles JSON by hand.
    // dump_safe, not dump: a token's bytes can be invalid UTF-8 on their own
    // (the event stream is line-framed, so a throw here would kill the turn),
    // and bad bytes become U+FFFD instead.
    auto emit = [&](const common_json& j) { cout << j.dump_safe() << "\n" << flush; };
    string req_id;            // column 13, echoed in this request's events
    auto emit_req = [&](common_json j) {
        if (!req_id.empty()) j["id"] = req_id;
        emit(j);
    };
    auto emit_error = [&](const string& message) {
        emit_req(common_json::object({{"event", string("error")}, {"message", message}}));
    };
    auto fnv_hex = [](uint64_t v) {
        char b[32];
        snprintf(b, sizeof(b), "%016llx", (unsigned long long)v);
        return string(b);
    };
    // Process-level defaults (CLI flags / env vars), restored before each request.
    const SamplingSettings base_sampling = g_sampling;
    vector<int> cache_tokens;
    RwkvTurnCache rwkv_turn;
    if (!app.opt.prefix_cache_path.empty() && !app.load_prefix_cache_any(app.opt.prefix_cache_path, cache_tokens, session))
        cerr << "PREFIX_CACHE ignored " << app.opt.prefix_cache_path << "\n";
    // The HTTP layer renders the prompt text itself, so it has to know which
    // template this checkpoint wants.  The container states it (kind + name)
    // and the resolution above already turned it into these three flags, so
    // report the effective one: the server must not guess from a file name.
    const char* effective_template = app.opt.tbb_template ? "tinybrainbot"
                                    : app.opt.minimind3_template ? "minimind3"
                                    : app.opt.qwen_template ? "chatml" : "plain";
    emit(common_json::object({
        {"event", string("ready")},
        {"prefix_cache_tokens", (long long) cache_tokens.size()},
        {"template", string(effective_template)},
        {"chat_template", app.chat_tmpl != nullptr},
        {"adapter", app.adapter_mounted ? app.adapter_path : string("")},
        {"adapter_fnv64", app.adapter_mounted ? fnv_hex(app.adapter.content_fnv64()) : string("")},
        {"adapter_enabled", !env_zero("ADAPTER_ENABLE")},
        {"cma_free_kb", (long long) proc_meminfo_kb("CmaFree:")},
        {"programs", (long long) app.gpu.program_count()},
        // The plan this process runs, reported at startup and not only after a
        // `load`: a client that has to know whether it is talking to the
        // protocol it thinks (the eval bridge compares both against the
        // container's own window and the batteries' KV packing) cannot ask for
        // a `stats` op over HTTP, and a single-model server never loads.
        {"seq", app.model.seq},
        {"kv_pack", (long long) kv_bits()}}));
    string line;
    while (stdin_line(line, -1)) {
        if (g_stop) break;
        if (line.empty()) continue;
        // A control line: one JSON object, e.g. {"op":"load","model":"..."}.
        // A request line starts with base64 of the prompt, whose alphabet has
        // no '{', so the two cannot be confused and the tab-separated
        // request format (and its byte-compatible events) is untouched.
        if (line[0] == '{') {
            const common_json op = common_json::parse_no_throw(line);
            const string kind = (op.is_discarded() || !op.is_object() || !op.contains("op") ||
                                 !op.at("op").is_string()) ? string() : (string) op.at("op");
            if (kind == "cancel") {
                const string want_id = (op.contains("id") && op.at("id").is_string())
                                           ? (string) op.at("id") : string();
                emit(common_json::object({{"event", string("cancelled")},
                                          {"id", want_id},
                                          {"idle", true}}));
                continue;
            }
            if (kind == "stats") {
                // What only the engine can answer: the CMA left on the board
                // (the number that decides whether another model fits), the
                // compiled-program count (what a swap keeps) and the plan
                // this process is running.
                emit(common_json::object({{"event", string("stats")},
                                          {"cma_free_kb", (long long) proc_meminfo_kb("CmaFree:")},
                                          {"mem_available_kb", (long long) proc_meminfo_kb("MemAvailable:")},
                                          {"programs", (long long) app.gpu.program_count()},
                                          {"seq", app.model.seq},
                                          {"kv_pack", (long long) kv_bits()},
                                          {"template", app.model.template_name.empty() ? string("(kind ") + std::to_string(app.model.template_kind) + ")" : app.model.template_name},
                                          {"adapter", app.adapter_mounted ? app.adapter_path : string("")},
                                          {"adapter_fnv64", app.adapter_mounted ? fnv_hex(app.adapter.content_fnv64()) : string("")},
                                          {"adapter_enabled", !env_zero("ADAPTER_ENABLE")},
                                          {"uptime_ms", (long long) run_time_ms()}}));
                continue;
            }
            if (kind == "adapter") {
                string path = (op.contains("path") && op.at("path").is_string())
                                  ? (string) op.at("path") : string();
                bool off = path.empty() || path == "off" ||
                           (op.contains("off") && op.at("off").is_boolean() && op.at("off").get<bool>());
                if (off) {
                    app.unmount_adapter();
                    string uerr;
                    if (!session.set_adapter(nullptr, &uerr)) emit_error("adapter: " + uerr);
                    session.zero_conv_state();
                    session.zero_rwkv_state();
                    cache_tokens.clear();
                    rwkv_turn.clear();
                    emit(common_json::object({{"event", string("adapter")},
                                              {"mounted", false},
                                              {"path", string("")},
                                              {"name", string("")},
                                              {"content_fnv64", string("")},
                                              {"prefix_cache_tokens", (long long) cache_tokens.size()}}));
                    continue;
                }
                string err;
                if (!app.mount_adapter(path, err)) {
                    emit_error("adapter: " + err);
                    continue;
                }
                if (!session.set_adapter(&app.adapter, &err)) {
                    app.unmount_adapter();
                    emit_error("adapter: " + err);
                    continue;
                }
                session.zero_conv_state();
                session.zero_rwkv_state();
                cache_tokens.clear();
                rwkv_turn.clear();
                if (!app.opt.prefix_cache_path.empty())
                    app.load_prefix_cache_any(app.opt.prefix_cache_path, cache_tokens, session);
                emit(common_json::object({{"event", string("adapter")},
                                          {"mounted", true},
                                          {"path", app.adapter_path},
                                          {"name", app.adapter.name()},
                                          {"content_fnv64", fnv_hex(app.adapter.content_fnv64())},
                                          {"enabled", !env_zero("ADAPTER_ENABLE")},
                                          {"prefix_cache_tokens", (long long) cache_tokens.size()}}));
                continue;
            }
            if (kind == "ppl") {
                const string path = (op.contains("path") && op.at("path").is_string())
                                        ? (string) op.at("path") : string();
                const string dump = (op.contains("dump") && op.at("dump").is_string())
                                        ? (string) op.at("dump") : string();
                if (path.empty()) { emit_error("ppl: no path"); continue; }
                PplResult r = score_ppl(path, app.model, app.gpu,
                                        app.tokenizer, session, dump);
                cache_tokens.clear();
                rwkv_turn.clear();
                // Reset state in place, never Session::reset(): the latter
                // reconstructs the session without GPU::release_scene() and
                // leaks the previous scene's textures (severe on DeepEmbed).
                session.zero_conv_state();
                session.zero_rwkv_state();
                if (!r.ok) {
                    emit_error(r.error.empty() ? "ppl failed" : r.error);
                    continue;
                }
                common_json ev = common_json::object({
                    {"event", string("ppl")},
                    {"ppl", r.ppl},
                    {"nll", r.nll},
                    {"tokens", (long long) r.tokens},
                    {"windows", (long long) r.windows},
                    {"span", (long long) r.span},
                    {"stride", (long long) r.stride},
                    {"stream", r.stream},
                });
                emit(ev);
                continue;
            }
            if (kind != "load") { emit_error("unknown op \"" + kind + "\""); continue; }
            const string want = (op.contains("model") && op.at("model").is_string())
                                    ? (string) op.at("model") : string();
            if (want.empty()) { emit_error("load: no model path"); continue; }
            // Same sequence as the REPL's /model and as startup, in the same
            // order: release the scene, read, prepare (FFN split and hidden
            // scale -- the Mats), template/tokenizer, upload, session.  No
            // capacity pre-check: the kernel's free-CMA figure is not the budget
            // a new scene gets (see the REPL's /model).
            const auto t_load = Clock::now();
            app.unmount_adapter();
            app.gpu.release_scene();
            app.model.reset();
            if (!app.model.load(want)) {
                emit_error("load: cannot read " + want);
                // No model is loaded any more, so every later request would
                // fail differently.  A driver deserves one clear failure.
                return 1;
            }
            app.prepare_model();
            if (!app.setup_from_model()) return 2;
            app.upload_weights();
            session.reset();
            session.set_rwkv_adapter(nullptr);
            session.precompile_programs(true);
            // The rolling prefix cache belongs to the model that produced
            // it: keeping it made the next request skip prefill against a
            // prefix the new model never saw, which answered with repeated
            // syllables ("德德德德...").  Same reason the REPL clears
            // kv_tokens.
            cache_tokens.clear();
            rwkv_turn.clear();
            // The cache belongs to a container: the one loaded for the
            // previous model went with session.reset(), so the new
            // container's is loaded here.  With a directory this is the
            // whole per-model story; with a single file the header check
            // refuses it and the swap runs uncached.
            if (!app.opt.prefix_cache_path.empty()) app.load_prefix_cache_any(app.opt.prefix_cache_path, cache_tokens, session);
            // The template and the chat support belong to the *container*,
            // so a client that caches them (the server decides from these
            // whether a chat completion can be served) has to be told.
            emit(common_json::object({{"event", string("loaded")},
                                      {"model", want},
                                      {"load_ms", (double) elapsed_ms(t_load, Clock::now())},
                                      {"template", app.model.template_name.empty() ? app.model.template_kind >= 2 ? string("minimind3") : string("chatml") : app.model.template_name},
                                      {"chat_template", app.chat_tmpl != nullptr},
                                      {"chat_support", app.model.have_capabilities ? (bool) (app.model.capabilities & 1) : true},
                                      {"adapter", string("")},
                                      {"seq", app.model.seq},
                                      {"cma_free_kb", (long long) proc_meminfo_kb("CmaFree:")},
                                      {"programs", (long long) app.gpu.program_count()}}));
            continue;
        }
        vector<string> f;
        size_t start = 0;
        while (start <= line.size()) {
            size_t tab = line.find('\t', start);
            f.push_back(line.substr(start, tab == string::npos ? string::npos : tab - start));
            if (tab == string::npos) break;
            start = tab + 1;
        }
        if (f.size() < 5) { emit_error("bad request line"); continue; }
        string prompt = base64_decode(f[0]);
        int max_new = max(0, atoi(f[1].c_str()));
        float wt = atof(f[2].c_str());
        float wp = atof(f[3].c_str());
        uint32_t seed = (uint32_t)strtoul(f[4].c_str(), nullptr, 10);
        if (wp <= 0.0f || wp > 1.0f) wp = 0.9f;
        // Optional per-request sampling fields (6..10).  Absent fields keep the
        // process defaults, so an old client that sends five columns still works.
        g_sampling = base_sampling;
        if (f.size() > 5 && !f[5].empty()) g_sampling.repetition_penalty = atof(f[5].c_str());
        if (f.size() > 6 && !f[6].empty()) g_sampling.frequency_penalty = atof(f[6].c_str());
        if (f.size() > 7 && !f[7].empty()) g_sampling.presence_penalty = atof(f[7].c_str());
        if (f.size() > 8 && !f[8].empty()) g_sampling.no_repeat_ngram = atoi(f[8].c_str());
        if (f.size() > 9 && !f[9].empty()) g_sampling.min_p = atof(f[9].c_str());
        // Column 13: opaque request id, echoed so a log line and an HTTP
        // request can be matched.  Column 14: 1 = report a logprob per
        // token in `done`.
        req_id = f.size() > 12 ? f[12] : string();
        const bool want_logprobs = f.size() > 13 && !f[13].empty() && atoi(f[13].c_str()) != 0;
        // Columns 16/17: optional raw-output paths for the eval client.  They
        // are written with the same binary formats as LOGITS_OUT/TOKENS_OUT
        // so a worker run is interchangeable with a per-process run.
        const string logits_path = f.size() > 15 ? f[15] : string();
        const string tokens_path = f.size() > 16 ? f[16] : string();
        const bool want_logits = !logits_path.empty();
        if (g_sampling.repetition_penalty < 0.5f) g_sampling.repetition_penalty = 0.5f;
        if (g_sampling.repetition_penalty > 2.0f) g_sampling.repetition_penalty = 2.0f;
        if (g_sampling.frequency_penalty < -2.0f) g_sampling.frequency_penalty = -2.0f;
        if (g_sampling.frequency_penalty > 2.0f) g_sampling.frequency_penalty = 2.0f;
        if (g_sampling.presence_penalty < -2.0f) g_sampling.presence_penalty = -2.0f;
        if (g_sampling.presence_penalty > 2.0f) g_sampling.presence_penalty = 2.0f;
        if (g_sampling.no_repeat_ngram < 0) g_sampling.no_repeat_ngram = 0;
        if (g_sampling.no_repeat_ngram > 8) g_sampling.no_repeat_ngram = 8;
        if (g_sampling.min_p < 0.0f) g_sampling.min_p = 0.0f;
        if (g_sampling.min_p > 1.0f) g_sampling.min_p = 1.0f;
        // Column 15: base64 of the OpenAI `response_format` object.  The engine
        // is the source of truth for what it can constrain, so an unsupported
        // type or schema keyword is a clear error, not a silent no-op.  Both
        // matchers live above the logits boundary (a host-side mask, like the
        // penalties), force the full-logits path, and are architecture-agnostic.
        JsonConstraint json_constraint;
        Grammar schema_grammar;
        GrammarConstraint schema_constraint;
        GbnfGrammar gbnf_grammar;
        GbnfConstraint gbnf_constraint;
        Constraint* active = nullptr;
        if (f.size() > 14 && !f[14].empty()) {
            const common_json rf = common_json::parse_no_throw(base64_decode(f[14]));
            const string rtype = (rf.is_object() && rf.contains("type") && rf.at("type").is_string())
                                     ? (string) rf.at("type") : string();
            // Mirror the turn's own EOS rule (below) so the grammar releases EOS
            // exactly when the worker would end the turn on it.
            vector<int> eos_ids;
            if (app.model.have_specials) {
                if (app.model.id_bos >= 0) eos_ids.push_back(app.model.id_bos);
                if (app.model.id_eos >= 0) eos_ids.push_back(app.model.id_eos);
                if (app.model.id_stop >= 0) eos_ids.push_back(app.model.id_stop);
            } else {
                eos_ids.push_back(1);
                eos_ids.push_back(2);
            }
            if (rtype == "json_object") {
                json_constraint.init(app.tokenizer, app.model.vocab, eos_ids);
                active = &json_constraint;
            } else if (rtype == "json_schema") {
                if (!rf.contains("json_schema") || !rf.at("json_schema").is_object() ||
                    !rf.at("json_schema").contains("schema")) {
                    emit_error("json_schema requires a json_schema.schema object");
                    continue;
                }
                string serr;
                if (!compile_schema(rf.at("json_schema").at("schema"), schema_grammar, serr)) {
                    emit_error("json_schema: " + serr);
                    continue;
                }
                schema_constraint.init(app.tokenizer, app.model.vocab, eos_ids, schema_grammar);
                active = &schema_constraint;
            } else if (rtype == "grammar") {
                if (!rf.contains("grammar") || !rf.at("grammar").is_string()) {
                    emit_error("grammar requires a 'grammar' string (GBNF text)");
                    continue;
                }
                string gerr;
                if (!gbnf_grammar.parse((string) rf.at("grammar"), gerr)) {
                    emit_error("grammar: " + gerr);
                    continue;
                }
                gbnf_constraint.init(app.tokenizer, app.model.vocab, eos_ids, gbnf_grammar);
                active = &gbnf_constraint;
            } else {
                emit_error("response_format type \"" + rtype + "\" not supported (use json_object, json_schema or grammar)");
                continue;
            }
        }
        const bool constrained = active != nullptr;
        // Column 11 (new): base64 of {"messages":[..],"tools":[..]}.  The
        // server sends it only when this container carries a chat template,
        // because only then can the engine be the renderer.
        vector<PromptPart> req_parts;
        vector<ChatMsg> req_msgs;
        string req_tools;
        bool req_open_thinking = app.opt.open_thinking;
        bool is_chat_req = false;
        if (f.size() > 10 && !f[10].empty()) {
            string perr;
            int req_thinking = -1;
            if (!chat_parse_request(base64_decode(f[10]), req_msgs, req_tools, perr, req_thinking)) {
                emit_error("bad request: " + perr);
                continue;
            }
            if (!app.chat_tmpl) {
                emit_error("this checkpoint carries no chat template; send a prompt string");
                continue;
            }
            is_chat_req = true;
            req_open_thinking = req_thinking >= 0 ? req_thinking != 0 : app.opt.open_thinking;
            try {
                req_parts = app.chat_tmpl->render(req_msgs, req_tools, true,
                                              req_open_thinking,
                                              app.bos_str, app.eos_str);
            } catch (const std::exception& e) {
                emit_error(string("chat template render: ") + e.what());
                continue;
            }
            if (chat_dump)
                for (auto& p : req_parts)
                    fprintf(stderr, "PROMPT[%s] %3zu B  %s\n", p.is_input ? "in" : "tmpl",
                        p.text.size(), dump_escape(p.text).c_str());
        }
        // Raw-prompt requests mirror the CLI's completion path (`complete()`
        // tokenizes with BOS and the dummy prefix); message requests mirror
        // `--chat` and use the container's template.  For RWKV multi-turn chat,
        // continue from the live recurrent state by tokenising only the new
        // suffix after the previous assistant reply so generation-only markers
        // (e.g. rwkv7-g1's `<think>\n</think>`) or greedy re-tokenisation merges
        // do not force a full re-prefill from token 0.
        vector<int> tokens;
        bool rwkv_continued = false;
        if (app.model.is_rwkv() && is_chat_req && app.chat_tmpl &&
            !rwkv_turn.empty() && rwkv_turn.tokens == cache_tokens) {
            vector<PromptPart> suffix_parts;
            if (rwkv_continue_suffix(*app.chat_tmpl, rwkv_turn, req_msgs, req_tools, req_parts,
                                     req_open_thinking, app.bos_str, app.eos_str,
                                     suffix_parts)) {
                auto suffix_toks = app.tokenizer.encode_parts(suffix_parts, false, false);
                if (!suffix_toks.empty()) {
                    tokens = rwkv_turn.tokens;
                    tokens.insert(tokens.end(), suffix_toks.begin(), suffix_toks.end());
                    rwkv_continued = true;
                }
            }
        }
        if (!rwkv_continued) {
            tokens = req_parts.empty() ? app.tokenizer.encode(prompt, true, true)
                                       : app.tokenizer.encode_parts(req_parts, enc_bos, enc_bos);
        }
        if (chat_dump) {
            fprintf(stderr, "PROMPT_IDS %zu:", tokens.size());
            for (int t : tokens) fprintf(stderr, " %d", t);
            fprintf(stderr, "\n");
        }
        if (tokens.empty()) {
            emit_error("empty prompt");
            continue;
        }
        if ((int)tokens.size() >= app.model.seq) {
            emit_error("context full");
            continue;
        }
        if (!tokens_path.empty()) {
            ofstream tf(tokens_path, ios::binary);
            if (!tf) {
                emit_error("cannot write tokens file " + tokens_path);
                continue;
            }
            for (int t : tokens) tf.write((char*)&t, 4);
        }
        int common = 0;
        while (common < (int)cache_tokens.size() && common < (int)tokens.size() &&
               cache_tokens[common] == tokens[common]) ++common;
        // Same rule as the CLI: a hybrid conv block or RWKV recurrent state
        // holds the exact running history of `cache_tokens` and cannot be
        // rewound to a shorter prefix or re-fed its final token without
        // corrupting the state.  Only an exact proper-prefix continuation
        // (`0 < common == cache_tokens.size() < tokens.size()`) may keep it;
        // every other case zeros the state and prefills from token 0.
        if (app.model.is_rwkv()) {
            if (common == 0 || common < (int)cache_tokens.size() || common >= (int)tokens.size()) {
                session.zero_rwkv_state();
                rwkv_turn.clear();
                common = 0;
            }
        } else if (app.model.hybrid) {
            if (common == 0 || common < (int)cache_tokens.size() || common >= (int)tokens.size()) {
                session.zero_conv_state();
                common = 0;
            }
        }
        int prefill_from = common;
        if (prefill_from >= (int)tokens.size()) prefill_from = (int)tokens.size() - 1;
        int prefill_tokens = (int)tokens.size() - prefill_from;
        emit_req(common_json::object({
            {"event", string("start")},
            {"prompt_tokens", (long long) tokens.size()},
            {"cached_tokens", common},
            {"prefill_tokens", prefill_tokens},
        }));
        int req_top_k = app.opt.top_k;
        if (f.size() > 11 && !f[11].empty()) req_top_k = atoi(f[11].c_str());
        if (req_top_k < 0) req_top_k = 0;
        bool greedy_req = wt <= 0.0f;
        // The candidate path reads back only the top-k logits, so it cannot
        // answer "what was the probability of this token" over the whole
        // vocabulary; a request that asks for it uses the full logits.
        bool cand_mode = app.opt.top_k_candidates && req_top_k > 0 && !greedy_req &&
                         !sampling_penalties_active() && !want_logprobs && !constrained &&
                         !want_logits;
        // Greedy fast path: the argmax runs on the GPU, only the winning id
        // is read back.  Penalties, logprobs and a constraint need the full
        // vector, so they keep the old path (GPU_ARGMAX=0 A/Bs the reduction).
        const bool fast_greedy = greedy_req && !want_logprobs &&
                                 !sampling_penalties_active() && session.greedy_fast_ok() &&
                                 !constrained && !want_logits;
        int next_fast = -1;
        vector<float> logits;
        CandidateResult cand;
        for (int i = prefill_from; i < (int)tokens.size(); ++i) {
            if (g_stop) break;
            bool last = i + 1 == (int)tokens.size();
            if (last && fast_greedy) {
                next_fast = session.step_greedy(tokens[i], i);
            } else if (last && cand_mode) {
                cand = session.step_candidates(tokens[i], i, req_top_k, wt, wp);
                if (!cand.complete) { logits = std::move(cand.full); cand_mode = false; }
            } else if (session.group_ok() && i + (cand_mode ? 2 : 1) < (int)tokens.size() &&
                       i + (cand_mode ? 2 : 1) < app.model.seq) {
                int n = std::min(session.group_size(),
                                 (int)tokens.size() - i - (cand_mode ? 1 : 0));
                n = std::min(n, app.model.seq - i - (cand_mode ? 1 : 0));
                const bool ends = (i + n == (int)tokens.size());
                vector<int> span(tokens.begin() + i, tokens.begin() + i + n);
                if (ends && fast_greedy) {
                    next_fast = session.step_group_greedy(span, i);
                } else {
                    vector<float> lg2 = session.step_group(span, i, ends);
                    if (ends && !lg2.empty()) logits = std::move(lg2);
                }
                i += n - 1;
            } else if (!fast_greedy && !cand_mode && session.prefill_batch_ok()) {
                int n = std::min(session.prefill_batch_size(), (int)tokens.size() - i);
                n = std::min(n, app.model.seq - i);
                const bool ends = (i + n == (int)tokens.size());
                vector<int> span(tokens.begin() + i, tokens.begin() + i + n);
                vector<float> lg2 = session.prefill_batch(span, ends);
                if (ends && !lg2.empty()) logits = std::move(lg2);
                i += n - 1;
            } else {
                logits = session.step(tokens[i], i, last);
            }
        }
        if (g_stop) break;
        if (want_logits) {
            if (logits.empty()) {
                emit_error("no logits produced for logits path");
                continue;
            }
            ofstream lf(logits_path, ios::binary);
            if (!lf) {
                emit_error("cannot write logits file " + logits_path);
                continue;
            }
            lf.write((char*)logits.data(), logits.size() * 4);
        }
        int pos = (int)tokens.size();
        max_new = min(max_new, app.model.seq - pos);
// The request's own seed (column 5 of the request line).  It was parsed
// and then never used -- `rng` was built from the CLI seed, so the seed the
// server sends on every request did nothing; -Wall found it on 2026-11-14.
mt19937 rng(seed);
        vector<common_json> lp_rows;   // one per generated token, when asked
        string pending, full, finish = "length";
        int generated = 0;
        int prev = tokens.back();
        vector<int> all_tokens = tokens;
        vector<int> recent;
        bool cancelled = false;
        for (int i = 0; i < max_new; ++i) {
            if (g_stop) { finish = "stop"; break; }
            // A cancel is a control line on the same stream.  A draw cannot
            // be interrupted, so a token is the granularity; it keeps the
            // request protocol intact instead of needing a thread.
            if (i % 4 == 0 && stdin_fill(0) && take_pending_cancel()) {
                cancelled = true;
                finish = "cancelled";
                break;
            }
            int next;
            float next_lp = 0.0f;
            if (fast_greedy) {
                next = next_fast;   // produced by the previous step_greedy
            } else {
                // The grammar mask is the same kind of host-side edit as the
                // penalties: forbidden ids become -1e30f.  It goes first so the
                // penalties' max-relative cut (min_p) is measured over the legal
                // set, and temperature / top-k / top-p then act on it only.
                if (constrained) active->mask(logits);
                apply_sampling_penalties(logits, recent);
                if (want_logprobs) {
                    const SampledToken s = greedy_req
                        ? argmax_token_report(logits)
                        : sample_token_report(logits, wt, wp, req_top_k, rng);
                    next = s.id;
                    next_lp = s.logprob;
                } else {
                    next = greedy_req ? argmax_token(logits)
                                      : (cand_mode ? sample_candidate_result(cand, wt, wp, req_top_k, rng)
                                                   : sample_token(logits, wt, wp, req_top_k, rng));
                }
            }
            // Advance the grammar by the drawn token (a no-op for EOS).  This
            // reproduces mask()'s end state, so the next step's mask is exact.
            if (constrained) active->accept(next);
            const bool is_eos = app.model.have_specials
                    ? ((app.model.id_bos >= 0 && next == app.model.id_bos) ||
                       (app.model.id_eos >= 0 && next == app.model.id_eos) ||
                       (app.model.id_stop >= 0 && next == app.model.id_stop))
                    : (next == 1 || next == 2);
            if (is_eos) {
                if (!app.model.is_rwkv()) {
                    session.step(next, pos++, false);
                    all_tokens.push_back(next);
                }
                finish = "stop";
                break;
            }
            string piece = app.tokenizer.decode({next}, prev);
            if (want_logprobs)
                lp_rows.push_back(common_json::object(
                    {{"id", next}, {"text", piece}, {"lp", next_lp}}));
            pending += piece;
            string text = utf8_take(pending);
            if (!text.empty()) {
                if (app.model.is_rwkv() && app.eos_str == "\n\n") {
                    const size_t prev_len = full.size();
                    full += text;
                    const size_t scan_from = prev_len > 0 ? prev_len - 1 : 0;
                    const size_t cut = full.find("\n\n", scan_from);
                    if (cut != string::npos) {
                        if (cut > prev_len)
                            emit_req(common_json::object({{"event", string("token")}, {"text", full.substr(prev_len, cut - prev_len)}}));
                        full.resize(cut);
                        finish = "stop";
                        break;
                    }
                    emit_req(common_json::object({{"event", string("token")}, {"text", text}}));
                } else {
                    full += text;
                    emit_req(common_json::object({{"event", string("token")}, {"text", text}}));
                }
            }
            prev = next;
            ++generated;
            all_tokens.push_back(next);
            recent.push_back(next);
            if (fast_greedy) {
                next_fast = session.step_greedy(next, pos++);
            } else if (cand_mode) {
                cand = session.step_candidates(next, pos++, req_top_k, wt, wp);
                if (!cand.complete) { logits = std::move(cand.full); cand_mode = false; }
            } else {
                logits = session.step(next, pos++, true);
            }
        }
        if (!pending.empty()) {
            string text = "\xEF\xBF\xBD";
            full += text;
            emit_req(common_json::object({{"event", string("token")}, {"text", text}}));
        }
        if (g_stop) finish = "stop";
        if (g_stop) {
            cache_tokens.clear();
            rwkv_turn.clear();
            session.zero_conv_state();
            session.zero_rwkv_state();
        } else {
            cache_tokens = all_tokens;
            if (app.model.is_rwkv() && is_chat_req && !cancelled) {
                rwkv_turn.prompt_msgs = std::move(req_msgs);
                rwkv_turn.reply_msg = ChatMsg{"assistant", full, "", ""};
                rwkv_turn.tools = std::move(req_tools);
                rwkv_turn.tokens = all_tokens;
            } else {
                rwkv_turn.clear();
            }
        }
        if (cancelled)
            emit_req(common_json::object({{"event", string("cancelled")}, {"id", req_id}}));
        common_json done_ev = common_json::object({
            {"event", string("done")},
            {"text", full},
            {"finish_reason", finish},
            {"prompt_tokens", (long long) tokens.size()},
            {"completion_tokens", generated},
            {"cached_tokens", common},
            {"prefill_tokens", prefill_tokens},
            {"cma_free_kb", (long long) proc_meminfo_kb("CmaFree:")},
            {"mem_available_kb", (long long) proc_meminfo_kb("MemAvailable:")},
            {"programs", (long long) app.gpu.program_count()},
        });
        if (want_logprobs) {
            common_json rows = common_json::array();
            for (auto& r : lp_rows) rows.push_back(r);
            done_ev["logprobs"] = rows;
        }
        emit_req(done_ev);
    }
    return 0;
}
