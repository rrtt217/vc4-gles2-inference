#include "kernel_gen.h"

#include "shaders_internal.h"

#include <cctype>
#include <cstdlib>
#include <string>
#include <vector>

using std::string;
using std::to_string;
using std::vector;
using std::to_string;

namespace {
// The q16 pair writer, byte for byte the string shaders_q8.cpp uses
// (kEnc16Mul), kept here because that one lives in an anonymous namespace.
const char* kEnc16Mul =
    "vec2 enc16(float s,float w){float v=clamp(floor(s*w+0.5),-32768.0,32767.0);"
    "if(v<0.0)v+=65536.0;float hi=floor(v/256.0);"
    "return vec2(hi/255.0,(v-hi*256.0)/255.0);}";
}  // namespace

string kg_matvec_pair(const KMatvec& s) {
    if (s.act != XFormat::I16_2) return string();
    if (s.rows <= 0 || s.cols <= 0 || s.rows % 2 || s.cols % 4) return string();
    const int K = s.strip;
    if (K < 1 || (s.cols / 4) % K) return string();
    const int axw = x_texels(s.cols, s.act);
    const string ROWS = to_string(s.rows), COLS4 = to_string(s.cols / 4);
    const string AXW = to_string(axw);
    const string WR0 = "vec2((float(q)+0.5)/float(" + COLS4 + "),(float(r0)+0.5)/float(" + ROWS + "))";
    const string WR1 = "vec2((float(q)+0.5)/float(" + COLS4 + "),(float(r1)+0.5)/float(" + ROWS + "))";
    const string WD = s.wrow ? wrow_scale(s.rows) : "";
    const string SC0 = s.wrow ? "s.x" : "ws", SC1 = s.wrow ? "s.y" : "ws";
    const string SP = s.wrow ? "vec2 s=wsr2(r0);" : "";
    const string head = "precision highp float;uniform sampler2D W,X;uniform float ws;" + WD
                        + kDec16A + kDec16B + kEnc16Mul;

    if (K == 1) {
        // The shipped text, unchanged (test_kernel_gen pins it).
        return head +
            "void main(){int t=int(gl_FragCoord.x);int r0=2*t;int r1=r0+1;" + SP +
            "float s0=0.0,s1=0.0;"
            "for(int q=0;q<" + COLS4 + ";q++){"
            "vec4 xa=texture2D(X,vec2((float(2*q)+0.5)/float(" + AXW + "),0.5));"
            "vec4 xb=texture2D(X,vec2((float(2*q+1)+0.5)/float(" + AXW + "),0.5));"
            "float a0=dA(xa),a1=dB(xa),a2=dA(xb),a3=dB(xb);"
            "vec4 c=texture2D(W," + WR0 + ");vec4 w=c*255.0-128.0;"
            "s0+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
            "c=texture2D(W," + WR1 + ");w=c*255.0-128.0;"
            "s1+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;}"
            "vec2 p1=enc16(s0," + SC0 + "),p2=enc16(s1," + SC1 + ");"
            "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}";
    }

    // Strip-mined: K column iterations a step, each into its own accumulator
    // pair, so K independent fetch/multiply chains are in flight.  The
    // summation order changes with K, which is why the A/B records PPL and not
    // the greedy string.
    string body = "void main(){int t=int(gl_FragCoord.x);int r0=2*t;int r1=r0+1;" + SP;
    for (int k = 0; k < K; ++k)
        body += "float a" + to_string(k) + "=0.0,b" + to_string(k) + "=0.0;";
    body += "for(int q=0;q<" + to_string(s.cols / 4 / K) + ";q++){";
    for (int k = 0; k < K; ++k) {
        const string i = to_string(k);
        body += "int c" + i + "=q*" + to_string(K) + "+" + i + ";";
        body += "vec4 xa" + i + "=texture2D(X,vec2((float(2*c" + i + ")+0.5)/float(" + AXW + "),0.5));";
        body += "vec4 xb" + i + "=texture2D(X,vec2((float(2*c" + i + "+1)+0.5)/float(" + AXW + "),0.5));";
        body += "float d" + i + "=dA(xa" + i + "),e" + i + "=dB(xa" + i + "),f" + i +
                "=dA(xb" + i + "),g" + i + "=dB(xb" + i + ");";
        body += "vec4 w" + i + "=texture2D(W,vec2((float(c" + i + ")+0.5)/float(" + COLS4 + "),(float(r0)+0.5)/float(" + ROWS + ")));";
        body += "w" + i + "=w" + i + "*255.0-128.0;a" + i + "+=w" + i + ".x*d" + i + "+w" + i + ".y*e" + i + "+w" + i + ".z*f" + i + "+w" + i + ".w*g" + i + ";";
        body += "w" + i + "=texture2D(W,vec2((float(c" + i + ")+0.5)/float(" + COLS4 + "),(float(r1)+0.5)/float(" + ROWS + ")));";
        body += "w" + i + "=w" + i + "*255.0-128.0;b" + i + "+=w" + i + ".x*d" + i + "+w" + i + ".y*e" + i + "+w" + i + ".z*f" + i + "+w" + i + ".w*g" + i + ";";
    }
    body += "}";
    string sum0 = "float s0=", sum1 = "float s1=";
    for (int k = 0; k < K; ++k) {
        sum0 += (k ? "+a" : "a") + to_string(k);
        sum1 += (k ? "+b" : "b") + to_string(k);
    }
    body += sum0 + ";" + sum1 + ";";
    body += "vec2 p1=enc16(s0," + SC0 + "),p2=enc16(s1," + SC1 + ");";
    body += "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}";
    return head + body;
}


// A strip transform for any builder that follows the engine convention:
//
//   float s0=0.0,s1=0.0; for(int q=0;q<N;q++){ ...body... }
//
// with the accumulators declared before the loop and `q` the only loop
// variable.  K copies of the body, the loop variable renamed to q*K+k and the
// accumulators renamed sN_k, turn one chain into K independent ones; the sums
// are folded back after the loop.  K=1 returns the text untouched, so a
// builder that does not follow the convention keeps its shipped text (the
// transform refuses rather than guessing).
static string rename_word(const string& s, const string& from, const string& to) {
    string out;
    out.reserve(s.size());
    size_t i = 0;
    auto is_id = [](char c) { return isalnum((unsigned char)c) || c == '_'; };
    while (i < s.size()) {
        const size_t at = s.find(from, i);
        if (at == string::npos) { out.append(s, i, string::npos); break; }
        const bool left_ok = at == 0 || !is_id(s[at - 1]);
        const bool right_ok = at + from.size() >= s.size() || !is_id(s[at + from.size()]);
        out.append(s, i, at - i);
        if (left_ok && right_ok) out += to;
        else out.append(s, at, from.size());
        i = at + from.size();
    }
    return out;
}

string kg_strip_loop(const string& text, int K) {
    if (K <= 1) return text;
    const string anchor = "for(int q=0;q<";
    const size_t ls = text.find(anchor);
    if (ls == string::npos) return string();
    const size_t bound_at = ls + anchor.size();
    const size_t semi = text.find(';', bound_at);
    if (semi == string::npos) return string();
    const int n = atoi(text.substr(bound_at, semi - bound_at).c_str());
    if (n <= 0 || n % K) return string();
    const size_t brace = text.find('{', semi);
    if (brace == string::npos) return string();
    int depth = 0;
    size_t end = brace;
    for (; end < text.size(); ++end) {
        if (text[end] == '{') ++depth;
        else if (text[end] == '}') { if (--depth == 0) break; }
    }
    if (end >= text.size()) return string();
    const string head = text.substr(0, ls);
    const string body = text.substr(brace + 1, end - brace - 1);
    const string tail = text.substr(end + 1);

    // The accumulators: every "float sN=" in the head.
    vector<string> accs;
    for (size_t at = head.find("float s"); at != string::npos; at = head.find("float s", at + 6)) {
        const size_t eq = at + 6;
        if (eq >= head.size() || !isdigit((unsigned char)head[eq])) continue;
        string name = "s";
        size_t j = eq;
        while (j < head.size() && isdigit((unsigned char)head[j])) name += head[j++];
        if (head.compare(j, 2, "=") == 0) accs.push_back(name);
    }
    if (accs.empty()) return string();

    string out = head;
    for (const string& a : accs)
        for (int k = 0; k < K; ++k) out += "float " + a + "_" + to_string(k) + "=0.0;";
    out += "for(int q=0;q<" + to_string(n / K) + ";q++){";
    for (int k = 0; k < K; ++k) {
        string b = rename_word(body, "q", "(q*" + to_string(K) + "+" + to_string(k) + ")");
        for (const string& a : accs) b = rename_word(b, a, a + "_" + to_string(k));
        out += b;
    }
    out += "}";
    for (const string& a : accs) {
        out += "float " + a + "=";
        for (int k = 0; k < K; ++k) out += (k ? "+" : "") + a + "_" + to_string(k);
        out += ";";
    }
    out += tail;
    return out;
}

string kg_strip(const string& text, int K) {
    if (K <= 1) return text;
    const string out = kg_strip_loop(text, K);
    return out.empty() ? text : out;
}

int kg_matvec_budget(const KMatvec& s) {
    if (s.strip < 1) return 0;
    // Per strip step: four fetches, two coordinate evaluations, four decode
    // moves and eight multiply-adds (paired into four instructions) -- a
    // planning number, to be checked against VC4_DEBUG=qpu and the counters.
    return s.strip * 14 + 6;
}