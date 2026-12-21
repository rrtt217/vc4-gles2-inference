#include "frontend/chattmpl.h"

#include "jinja/json.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"

#include <stdexcept>

using namespace jinja;

struct ChatTemplate::Impl {
    bool ok = false;
    std::string error;
    program prog;
};

ChatTemplate::ChatTemplate(const std::string& src) : src_(src), impl_(new Impl) {
    try {
        lexer lx;
        auto tokens = lx.tokenize(src);
        impl_->prog = parse_from_tokens(tokens);
        impl_->ok = true;
    } catch (const std::exception& e) {
        impl_->ok = false;
        impl_->error = e.what();
    }
}

ChatTemplate::~ChatTemplate() = default;

bool ChatTemplate::ok() const { return impl_ && impl_->ok; }

const std::string& ChatTemplate::error() const {
    static const std::string empty;
    return impl_ ? impl_->error : empty;
}

std::vector<PromptPart> ChatTemplate::render(const std::vector<ChatMsg>& msgs,
                                             const std::string& tools,
                                             bool add_generation_prompt,
                                             bool open_thinking,
                                             const std::string& bos_token,
                                             const std::string& eos_token) const {
    if (!ok()) throw std::runtime_error("chat template did not compile: " + error());

    // The context is a JSON document; build it as one.  `tool_calls` and
    // `tools` arrive as JSON text from the caller and are parsed here, so an
    // invalid document fails where it always did (common_json::parse throws and
    // the caller sees the message) instead of being spliced into a larger
    // string and reported as a syntax error at the wrong offset.
    common_json ctx_json = common_json::object();
    common_json msgs_json = common_json::array();
    for (const auto& m : msgs) {
        common_json msg = common_json::object();
        msg["role"] = m.role;
        msg["content"] = m.content;
        if (!m.reasoning.empty()) msg["reasoning_content"] = m.reasoning;
        if (!m.tool_calls.empty()) {
            common_json tc = common_json::parse(m.tool_calls);
            // OpenAI clients send `function.arguments` as a JSON string, while
            // templates like LFM2.5 iterate `func_args.items()` and require a
            // mapping (and templates that accept strings also format objects
            // via `| tojson`).  Decode JSON-object strings into objects here so
            // multi-turn tool history works across every template.
            if (tc.is_array()) {
                for (auto& call : tc) {
                    if (!call.is_object() || !call.contains("function")) continue;
                    auto& fn = call["function"];
                    if (!fn.is_object() || !fn.contains("arguments")) continue;
                    if (fn["arguments"].is_string()) {
                        common_json parsed_args =
                            common_json::parse_no_throw((std::string)fn["arguments"]);
                        if (!parsed_args.is_discarded() && parsed_args.is_object())
                            fn["arguments"] = std::move(parsed_args);
                    }
                }
            }
            msg["tool_calls"] = std::move(tc);
        }
        msgs_json.push_back(msg);
    }
    // Templates that render a reasoning field (LFM2.5) only keep it in history
    // when preserve_thinking is set; the engine sets it whenever a message
    // carries reasoning, and --thinking asks for it for the current turn.
    bool preserve_thinking = open_thinking;
    for (const auto& m : msgs)
        if (!m.reasoning.empty()) preserve_thinking = true;
    ctx_json["messages"] = msgs_json;
    ctx_json["tools"] = tools.empty() ? common_json::array() : common_json::parse(tools);
    ctx_json["add_generation_prompt"] = add_generation_prompt;
    ctx_json["open_thinking"] = open_thinking;
    ctx_json["preserve_thinking"] = preserve_thinking;
    ctx_json["bos_token"] = bos_token;
    ctx_json["eos_token"] = eos_token;

    context ctx(src_);
    const common_json& parsed = ctx_json;
    // mark_input=true is the whole point: everything from the context (message
    // roles and contents, tool definitions) is caller text, never template text.
    global_from_json(ctx, parsed, /*mark_input=*/true);
    // ... but the special-token strings are *template* text, not caller text:
    // marked as input, `{{- bos_token -}}` would be tokenised as the literal
    // characters "<|startoftext|>" (4 tokens) instead of the BOS id.  The
    // template context is the only place this distinction is visible, so it is
    // made here rather than in the tokenizer.
    ctx.set_val("bos_token", mk_val<value_string>(bos_token));
    ctx.set_val("eos_token", mk_val<value_string>(eos_token));

    runtime rt(ctx);
    auto out = rt.execute(impl_->prog);

    std::vector<PromptPart> parts;
    for (auto& v : out->val_arr) {
        auto gathered = runtime::gather_string_parts(v);
        for (auto& p : gathered->val_str.parts) {
            if (p.val.empty()) continue;
            if (!parts.empty() && parts.back().is_input == p.is_input)
                parts.back().text += p.val;
            else
                parts.push_back(PromptPart{p.val, p.is_input});
        }
    }
    return parts;
}

bool chat_parse_request(const std::string& json, std::vector<ChatMsg>& msgs,
                        std::string& tools, std::string& err, int& open_thinking) {
    open_thinking = -1;
    try {
        auto root = common_json::parse(json);
        auto get_str = [](const common_json& o, const char* key) -> std::string {
            if (!o.contains(key)) return "";
            const common_json& v = o.at(key);
            if (!v.is_string()) return "";
            return static_cast<std::string>(v);
        };
        if (!root.contains("messages")) { err = "no messages"; return false; }
        const common_json& msv = root.at("messages");
        if (!msv.is_array()) { err = "messages is not an array"; return false; }
        for (common_json m : msv) {
            ChatMsg cm;
            cm.role = get_str(m, "role");
            cm.content = get_str(m, "content");
            if (cm.role.empty()) { err = "message without a role"; return false; }
            if (m.contains("tool_calls")) {
                const common_json& tc = m.at("tool_calls");
                if (tc.is_array() && tc.size() > 0) cm.tool_calls = tc.dump();
            }
            msgs.push_back(std::move(cm));
        }
        if (msgs.empty()) { err = "no messages"; return false; }
        if (root.contains("open_thinking")) {
            const common_json& ot = root.at("open_thinking");
            if (ot.is_boolean()) open_thinking = ot.get<bool>() ? 1 : 0;
        }
        if (root.contains("tools")) {
            const common_json& tv = root.at("tools");
            if (tv.is_array()) tools = tv.size() ? tv.dump() : "";
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

std::string chat_tools_array(const std::string& tools) {
    size_t i = 0;
    while (i < tools.size() && isspace((unsigned char)tools[i])) ++i;
    if (i >= tools.size()) return "";
    if (tools[i] == '[') return tools;
    // One JSON object per line (minimind3/tools.json): wrap it into an array.
    std::string out = "[";
    bool first = true;
    size_t pos = 0;
    while (pos < tools.size()) {
        size_t eol = tools.find('\n', pos);
        if (eol == std::string::npos) eol = tools.size();
        std::string line = tools.substr(pos, eol - pos);
        pos = eol + 1;
        bool blank = true;
        for (char c : line) if (!isspace((unsigned char)c)) { blank = false; break; }
        if (blank) continue;
        if (!first) out += ",";
        out += line;
        first = false;
    }
    out += "]";
    return out;
}

namespace {

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

std::string join_parts(const std::vector<PromptPart>& parts) {
    std::string out;
    size_t n = 0;
    for (const auto& p : parts) n += p.text.size();
    out.reserve(n);
    for (const auto& p : parts) out += p.text;
    return out;
}

bool same_msg(const ChatMsg& a, const ChatMsg& b) {
    return a.role == b.role && a.content == b.content &&
           a.tool_calls == b.tool_calls && a.reasoning == b.reasoning;
}

bool reply_matches(const ChatMsg& cur, const ChatMsg& prev) {
    if (cur.role != "assistant") return false;
    if (cur.tool_calls != prev.tool_calls || cur.reasoning != prev.reasoning) return false;
    if (cur.content == prev.content) return true;
    // OpenAI clients frequently trim the leading newline RWKV-7 emits after
    // `</think>`; treat whitespace-only trimming as the same reply.
    const std::string pt = trim_ws(prev.content);
    return !pt.empty() && trim_ws(cur.content) == pt;
}

}  // namespace

bool rwkv_continue_suffix(const ChatTemplate& tmpl,
                          const RwkvTurnCache& prev,
                          const std::vector<ChatMsg>& msgs,
                          const std::string& tools,
                          const std::vector<PromptPart>& rendered_parts,
                          bool open_thinking,
                          const std::string& bos_token,
                          const std::string& eos_token,
                          std::vector<PromptPart>& out_suffix) {
    out_suffix.clear();
    if (prev.empty() || prev.prompt_msgs.empty()) return false;
    if (tools != prev.tools) return false;
    const size_t k = prev.prompt_msgs.size();
    if (msgs.size() < k + 2) return false;
    for (size_t i = 0; i < k; ++i)
        if (!same_msg(msgs[i], prev.prompt_msgs[i])) return false;
    if (!reply_matches(msgs[k], prev.reply_msg)) return false;
    if (!msgs[k].tool_calls.empty()) return false;

    const std::string all_text = join_parts(rendered_parts);
    std::vector<ChatMsg> prefix_msgs(msgs.begin(), msgs.begin() + (long)(k + 1));
    std::vector<PromptPart> upto_parts;
    try {
        upto_parts = tmpl.render(prefix_msgs, tools, /*add_generation_prompt=*/false,
                                 open_thinking, bos_token, eos_token);
    } catch (...) {
        return false;
    }
    const std::string upto_text = join_parts(upto_parts);
    if (all_text.size() <= upto_text.size() ||
        all_text.compare(0, upto_text.size(), upto_text) != 0)
        return false;

    size_t close_len = 0;
    if (!msgs[k].content.empty()) {
        size_t last_in = upto_parts.size();
        for (size_t i = upto_parts.size(); i-- > 0;) {
            if (upto_parts[i].is_input) { last_in = i; break; }
        }
        if (last_in == upto_parts.size()) return false;
        const std::string& t = upto_parts[last_in].text;
        const std::string& c = msgs[k].content;
        if (t.size() < c.size() || t.compare(t.size() - c.size(), c.size(), c) != 0)
            return false;
        for (size_t i = last_in + 1; i < upto_parts.size(); ++i)
            close_len += upto_parts[i].text.size();
    } else {
        std::string sa, sb;
        try {
            prefix_msgs[k].content = "A";
            sa = join_parts(tmpl.render(prefix_msgs, tools, false,
                                        open_thinking, bos_token, eos_token));
            prefix_msgs[k].content = "B";
            sb = join_parts(tmpl.render(prefix_msgs, tools, false,
                                        open_thinking, bos_token, eos_token));
        } catch (...) {
            return false;
        }
        size_t lcs = 0;
        while (lcs < sa.size() && lcs < sb.size() &&
               sa[sa.size() - 1 - lcs] == sb[sb.size() - 1 - lcs]) ++lcs;
        if (lcs > upto_text.size() ||
            upto_text.compare(upto_text.size() - lcs, lcs, sa, sa.size() - lcs, lcs) != 0)
            return false;
        close_len = lcs;
    }

    if (close_len > upto_text.size()) return false;
    const size_t reply_end = upto_text.size() - close_len;
    const std::string suffix = all_text.substr(reply_end);
    if (suffix.empty()) return false;
    out_suffix.push_back(PromptPart{suffix, false});
    return true;
}
