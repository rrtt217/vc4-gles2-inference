#include "kernel_gen.h"

#include "shaders_internal.h"

#include <string>

using std::string;
using std::to_string;

namespace {

// The q16 pair writers, byte for byte the strings shaders_q8.cpp uses.  They
// live in that TU's anonymous namespace, so a generated body that needs the
// same text has to carry its own copy; the golden test is what keeps the two
// from drifting.
const char* kEnc16Mul =
    "vec2 enc16(float s,float w){float v=clamp(floor(s*w+0.5),-32768.0,32767.0);"
    "if(v<0.0)v+=65536.0;float hi=floor(v/256.0);"
    "return vec2(hi/255.0,(v-hi*256.0)/255.0);}";
const char* kEnc16Raw =
    "vec2 enc16(float v){v=clamp(floor(v+0.5),-32768.0,32767.0);"
    "if(v<0.0)v+=65536.0;float hi=floor(v/256.0);"
    "return vec2(hi/255.0,(v-hi*256.0)/255.0);}";

const char* const kPairLogitsAcc[] = {"s0", "s1"};
const char* const kPairSwigluAcc[] = {"s10", "s20", "s11", "s21"};
const char* const kAddAcc[] = {"s"};
const char* const kAddPairAcc[] = {"s0", "s1"};
const char* const kSingleAcc[] = {"s"};

// One emitted body.  The spec says which family, which codec and which row
// expression; this struct only knows how to spell the four shipped shapes with
// those values.  K = 1 spells them exactly as shaders_q8.cpp does; K > 1 is
// the same body K times, one braced chain a piece, with the accumulators split
// and folded after the loop.
struct Emit {
    const KMatvec& s;
    const int K;
    const string COLS4, ROWS, AXW;

    Emit(const KMatvec& m)
        : s(m), K(m.strip), COLS4(to_string(m.cols / 4)), ROWS(to_string(m.rows)),
          AXW(to_string(x_texels(m.cols, m.act))) {}

    // K = 1 keeps the shipped spelling; a strip wraps the column index in
    // parentheses so "2*q" still means twice the logical column.
    string q(int k) const {
        if (K == 1) return string("q");
        return "(q*" + to_string(K) + "+" + to_string(k) + ")";
    }

    // Each strip chain owns its accumulators; K = 1 keeps the unsuffixed names
    // the shipped builder uses.
    string acc(const char* base, int k) const {
        if (K == 1) return string(base);
        return string(base) + "_" + to_string(k);
    }

    const char* const* accs() const {
        switch (s.family) {
            case KFamily::PairLogits: return kPairLogitsAcc;
            case KFamily::PairSwiglu: return kPairSwigluAcc;
            case KFamily::Add: return kAddAcc;
            case KFamily::AddPair: return kAddPairAcc;
            case KFamily::SingleRow: return kSingleAcc;
        }
        return kAddAcc;
    }
    int nacc() const {
        switch (s.family) {
            case KFamily::PairLogits: return 2;
            case KFamily::PairSwiglu: return 4;
            case KFamily::Add: return 1;
            case KFamily::AddPair: return 2;
            case KFamily::SingleRow: return 1;
        }
        return 0;
    }

    string act_named(int k, const char* line) const {
        const string Q = q(k);
        return "vec4 xa=texture2D(X,vec2((float(2*" + Q + ")+0.5)/float(" + AXW + ")," + line + "));"
               "vec4 xb=texture2D(X,vec2((float(2*" + Q + "+1)+0.5)/float(" + AXW + ")," + line + "));"
               "float a0=dA(xa),a1=dB(xa),a2=dA(xb),a3=dB(xb);";
    }
    string act_assign(int k, const char* line) const {
        const string Q = q(k);
        return "vec4 xa=texture2D(X,vec2((float(2*" + Q + ")+0.5)/float(" + AXW + ")," + line + "));"
               "vec4 xb=texture2D(X,vec2((float(2*" + Q + "+1)+0.5)/float(" + AXW + ")," + line + "));";
    }
    string coord(int k, const string& row) const {
        return "vec2((float(" + q(k) + ")+0.5)/float(" + COLS4 + "),(float(" + row +
               ")+0.5)/float(" + ROWS + "))";
    }

    string body_pair_logits(int k) const {
        const string w0 = coord(k, "r0"), w1 = coord(k, "r1");
        return act_named(k, "0.5") +
               "vec4 c=texture2D(W," + w0 + ");vec4 w=c*255.0-128.0;" +
               acc("s0", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W," + w1 + ");w=c*255.0-128.0;" +
               acc("s1", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;";
    }
    string body_pair_swiglu(int k) const {
        const string w0 = coord(k, "r0"), w1 = coord(k, "r1");
        return act_named(k, "0.5") +
               "vec4 c=texture2D(W1," + w0 + ");vec4 w=c*255.0-128.0;" +
               acc("s10", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W2," + w0 + ");w=c*255.0-128.0;" +
               acc("s20", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W1," + w1 + ");w=c*255.0-128.0;" +
               acc("s11", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;" +
               "c=texture2D(W2," + w1 + ");w=c*255.0-128.0;" +
               acc("s21", k) + "+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;";
    }
    string body_add(int k) const {
        return "vec4 c=texture2D(W," + coord(k, "r") + ");vec4 w=c*255.0-128.0;" +
               act_assign(k, "0.5") +
               acc("s", k) + "+=w.x*dA(xa)+w.y*dB(xa)+w.z*dA(xb)+w.w*dB(xb);";
    }
    string body_add_pair(int k) const {
        const string w0 = coord(k, "r0");
        const string w1 = coord(k, "min(r1," + to_string(s.rows - 1) + ")");
        return "vec4 c0=texture2D(W," + w0 + ");" +
               "vec4 c1=texture2D(W," + w1 + ");" +
               "vec4 w0=c0*255.0-128.0;vec4 w1=c1*255.0-128.0;" +
               act_named(k, s.xrow.c_str()) +
               acc("s0", k) + "+=w0.x*a0+w0.y*a1+w0.z*a2+w0.w*a3;" +
               acc("s1", k) + "+=w1.x*a0+w1.y*a1+w1.z*a2+w1.w*a3;";
    }
    string body(int k) const {
        switch (s.family) {
            case KFamily::PairLogits: return body_pair_logits(k);
            case KFamily::PairSwiglu: return body_pair_swiglu(k);
            case KFamily::Add: return body_add(k);
            case KFamily::AddPair: return body_add_pair(k);
            case KFamily::SingleRow: return body_add(k);
        }
        return string();
    }

    string loop() const {
        string out = "for(int q=0;q<" + to_string(s.cols / 4 / K) + ";q++){";
        for (int k = 0; k < K; ++k) {
            if (K > 1) out += "{";
            out += body(k);
            if (K > 1) out += "}";
        }
        out += "}";
        return out;
    }

    string decls() const {
        const char* const* a = accs();
        const int n = nacc();
        string out;
        for (int k = 0; k < K; ++k) {
            out += "float ";
            for (int i = 0; i < n; ++i) {
                if (i) out += ",";
                out += acc(a[i], k);
                out += "=0.0";
            }
            out += ";";
        }
        return out;
    }

    string folds() const {
        if (K == 1) return string();
        const char* const* a = accs();
        const int n = nacc();
        string out;
        for (int i = 0; i < n; ++i) {
            out += "float " + string(a[i]) + "=";
            for (int k = 0; k < K; ++k) {
                if (k) out += "+";
                out += acc(a[i], k);
            }
            out += ";";
        }
        return out;
    }

    string prelude() const {
        const string WD = s.wrow ? wrow_scale(s.rows) : "";
        switch (s.family) {
            case KFamily::PairLogits:
                return "precision highp float;uniform sampler2D W,X;uniform float ws;" + WD +
                       kDec16A + kDec16B + kEnc16Mul;
            case KFamily::PairSwiglu:
                return head(s.act) + hid_scale_def(s.hs) +
                       "uniform sampler2D W1,W2,X;uniform float ws1,ws2;" +
                       (s.wrow ? wrow_scale(s.rows, "WS1", "wsr1", "ws1") +
                                 wrow_scale(s.rows, "WS2", "wsr2", "ws2")
                               : "") +
                       kDec16A + kDec16B + qz_sl();
            case KFamily::Add:
                return "precision highp float;uniform sampler2D W,X,R;uniform float ws;" + WD +
                       kDec16A + kDec16B;
            case KFamily::AddPair:
                return "precision highp float;uniform sampler2D W,X,R" +
                       string(s.bias ? ",B" : "") + ";uniform float ws;" +
                       (s.xrow == "0.5" ? "" : "uniform float xr;") + WD +
                       kDec16A + kDec16B + kEnc16Raw;
            case KFamily::SingleRow:
                return "precision highp float;" + x_proj_glsl(s.proj) +
                       "uniform sampler2D W,X;uniform float ws;" + WD + kDec16A + kDec16B;
        }
        return string();
    }

    string prologue() const {
        switch (s.family) {
            case KFamily::PairLogits:
                return string("void main(){int t=int(gl_FragCoord.x);int r0=2*t;int r1=r0+1;") +
                       (s.wrow ? "vec2 s=wsr2(r0);" : "");
            case KFamily::PairSwiglu:
                return "void main(){int t=int(gl_FragCoord.x);int r0=2*t;"
                       "int r1=min(r0+1," + to_string(s.rows - 1) + ");" +
                       (s.wrow ? "vec2 s1=wsr12(r0),s2=wsr22(r0);" : "");
            case KFamily::Add:
            case KFamily::SingleRow:
                return "void main(){int r=int(gl_FragCoord.x);";
            case KFamily::AddPair: {
                const string rw = to_string((s.rows + 1) / 2);
                string out = string("void main(){int t=int(gl_FragCoord.x);int r0=2*t;int r1=r0+1;") +
                             (s.wrow ? "vec2 sc=wsr2(r0);" : "");
                out += "vec4 rc=texture2D(R,vec2((float(t)+0.5)/float(" + rw + "),0.5));"
                       "float res0=dA(rc),res1=dB(rc);";
                if (s.bias)
                    out += "vec4 bt=texture2D(B,vec2((float(t)+0.5)/float(" + rw + "),0.5));"
                           "float b0=dA(bt),b1=dB(bt);";
                return out;
            }
        }
        return string();
    }

    string epilogue() const {
        switch (s.family) {
            case KFamily::PairLogits: {
                const string SC0 = s.wrow ? "s.x" : "ws";
                const string SC1 = s.wrow ? "s.y" : "ws";
                return "vec2 p1=enc16(s0," + SC0 + "),p2=enc16(s1," + SC1 + ");"
                       "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}";
            }
            case KFamily::PairSwiglu: {
                const string A10 = s.wrow ? "s1.x" : "ws1", A20 = s.wrow ? "s2.x" : "ws2";
                const string A11 = s.wrow ? "s1.y" : "ws1", A21 = s.wrow ? "s2.y" : "ws2";
                const string HM = hid_scale_mul(s.hs);
                return "float v1=(r0+1<" + ROWS + ")?sl(qz(s11*" + A11 + "),qz(s21*" + A21 +
                       ")):0.0;"
                       "gl_FragColor=x_st2(sl(qz(s10*" + A10 + "),qz(s20*" + A20 + "))" + HM +
                       ",v1" + HM + ");}";
            }
            case KFamily::Add: {
                const string SC = s.wrow ? "wsr(r)" : "ws";
                return "float v=clamp(floor(s*" + SC + "+0.5),-32768.0,32767.0);"
                       "vec4 rc=texture2D(R,vec2((float(r)+0.5)/float(" + ROWS + "),0.5));"
                       "float oq=v+x_q16raw_at(rc.rg);"
                       "gl_FragColor=vec4(x_q16enc_at(oq/256.0,256.0),0.0,1.0);}";
            }
            case KFamily::AddPair: {
                const string SC0 = s.wrow ? "sc.x" : "ws", SC1 = s.wrow ? "sc.y" : "ws";
                const string B0 = s.bias ? "+b0" : "", B1 = s.bias ? "+b1" : "";
                return "vec2 p1=enc16(s0*" + SC0 + "+res0" + B0 + "),"
                       "p2=enc16(s1*" + SC1 + "+res1" + B1 + ");"
                       "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}";
            }
            case KFamily::SingleRow: {
                const string SC = s.wrow ? "wsr(r)" : "ws";
                return "gl_FragColor=x_projenc(s*" + SC + ");}";
            }
        }
        return string();
    }
};

bool kg_supported(const KMatvec& s) {
    if (s.rows <= 0 || s.cols <= 0 || s.cols % 4) return false;
    if (s.strip < 1) return false;
    if ((s.cols / 4) % s.strip) return false;
    if (s.act != XFormat::I16_2) return false;
    if (s.weight != KWeightCodec::Q8) return false;
    if (!s.inline_decode) return false;
    switch (s.family) {
        case KFamily::PairLogits:
            return s.rows >= 2 && s.rows % 2 == 0 && s.rows_per_frag == 2 &&
                   s.pack == KOutPack::Q16Pair && !s.bias && s.hs == 0 && s.xrow == "0.5";
        case KFamily::PairSwiglu:
            return s.rows >= 2 && s.rows_per_frag == 2 && s.pack == KOutPack::SwigluPair &&
                   !s.bias && s.hs >= 0 && s.hs <= 5 && s.xrow == "0.5";
        case KFamily::Add:
            return s.rows >= 1 && s.rows_per_frag == 1 && s.pack == KOutPack::AddQ16 &&
                   s.res == XFormat::I16_1 && s.out == XFormat::I16_1 &&
                   !s.bias && s.hs == 0 && s.xrow == "0.5";
        case KFamily::AddPair:
            return s.rows >= 2 && s.rows_per_frag == 2 && s.pack == KOutPack::Q16Pair &&
                   s.res == XFormat::I16_2 && s.out == XFormat::I16_2 &&
                   s.hs == 0 && (s.xrow == "0.5" || s.xrow == "xr");
        case KFamily::SingleRow:
            return s.rows >= 1 && s.rows_per_frag == 1 && s.pack == KOutPack::Proj &&
                   (s.proj == XFormat::I24_1 || s.proj == XFormat::F32) &&
                   !s.bias && s.hs == 0 && s.xrow == "0.5";
    }
    return false;
}

}  // namespace

KMatvec kg_pair_logits(int rows, int cols, bool wrow) {
    KMatvec s;
    s.family = KFamily::PairLogits;
    s.rows = rows;
    s.cols = cols;
    s.wrow = wrow;
    s.rows_per_frag = 2;
    s.pack = KOutPack::Q16Pair;
    return s;
}

KMatvec kg_pair_swiglu(int rows, int cols, bool wrow, int hs) {
    KMatvec s;
    s.family = KFamily::PairSwiglu;
    s.rows = rows;
    s.cols = cols;
    s.wrow = wrow;
    s.hs = hs;
    s.rows_per_frag = 2;
    s.pack = KOutPack::SwigluPair;
    return s;
}

KMatvec kg_add(int rows, int cols, bool wrow) {
    KMatvec s;
    s.family = KFamily::Add;
    s.rows = rows;
    s.cols = cols;
    s.wrow = wrow;
    s.rows_per_frag = 1;
    s.res = XFormat::I16_1;
    s.out = XFormat::I16_1;
    s.pack = KOutPack::AddQ16;
    return s;
}

KMatvec kg_add_pair(int rows, int cols, bool wrow, bool bias, const char* xrow) {
    KMatvec s;
    s.family = KFamily::AddPair;
    s.rows = rows;
    s.cols = cols;
    s.wrow = wrow;
    s.bias = bias;
    s.xrow = xrow ? xrow : "0.5";
    s.rows_per_frag = 2;
    s.res = XFormat::I16_2;
    s.out = XFormat::I16_2;
    s.pack = KOutPack::Q16Pair;
    return s;
}

KMatvec kg_single_row(int rows, int cols, XFormat proj, bool wrow) {
    KMatvec s;
    s.family = KFamily::SingleRow;
    s.rows = rows;
    s.cols = cols;
    s.wrow = wrow;
    s.proj = proj;
    s.rows_per_frag = 1;
    s.pack = KOutPack::Proj;
    return s;
}

string kg_matvec(const KMatvec& s) {
    if (!kg_supported(s)) return string();
    const Emit e(s);
    return e.prelude() + e.prologue() + e.decls() + e.loop() + e.folds() + e.epilogue();
}

int kg_matvec_budget(const KMatvec& s) {
    if (!kg_supported(s)) return 0;
    // Per strip step: four fetches, two coordinate evaluations, four decode
    // moves and eight multiply-adds (paired into four instructions) -- the
    // pair-logits reference the audit prints next to the measured exec cycles.
    // A planning number, not a measurement.
    return s.strip * 14 + 6;
}
