#include "shaders_internal.h"
#include "shaders/shaders.h"
#include "core/switches.h"

#include <cstring>
#include <string>

using std::string;
using std::to_string;

namespace {
// ---- how the rmsnorm's partial sums travel (RMS_STORE=i24|f32) --------------
// The stream is one XFormat at a time.  `S24_1` is a lane sum at a *fixed*
// 1/4096 step: at layer 0 the lane sums land at 55-91 LSB -- about seven bits,
// one LSB being 0.9% of a lane -- which is the 0.212% scale difference the
// board shows against Xe on layer 0's normalised row, compounding over 28
// layers.  `F32` stores the same four bytes as a bit-cast float, exact at every
// magnitude.  `i24` stays the default so no pin moves.
//
// Both codecs come from xformat.  The f32 branch used to hand-copy
// `x_f32`/`x_f32enc` under the names `s_ld`/`s_st` -- a second copy of a codec,
// which is the drift this module exists to remove.  Sharing `F32` here cannot
// confuse a scale: the format states no step, so the sum and a value stream
// decode by the same, step-free rule.
// False until a container states metadata key 19; the switch is the second
// input and the container wins, because a model that saturates the 24-bit store
// answers wrongly without f32 and the operator cannot be relied on to set it.
static bool g_rms_f32_container = false;

static XFormat rms_store_fmt() {
    // Not a function-local static: `/model` swaps the container and the answer
    // has to change with it.  Shader builders run once per program (x_prog
    // caches by name and validates the text's hash), so this is not hot, and a
    // latch here would make the second model write the first model's partial
    // sums -- which is the failure `prog_key_hash_` exists to catch one layer
    // further down.
    if (g_rms_f32_container) return XFormat::F32;
    const char* v = sw_str("RMS_STORE");
    return (v && !strcmp(v, "f32")) ? XFormat::F32 : XFormat::S24_1;
}
// The aliases the rms builders use, pointed at the selected format's own
// functions (`x_codec_glsl` below is what defines them).
static std::string rms_store_glsl() {
    return rms_store_fmt() == XFormat::F32
               ? "\n#define S_ST(V) x_f32enc(V)\n#define S_LD(C) x_f32(C)\n"
               : "\n#define S_ST(V) x_s24enc(V)\n#define S_LD(C) x_s24(C)\n";
}
// The selected format's codec plus the S_ST/S_LD aliases: every builder that
// writes or reads an rms partial sum emits this, once.
static string encs_glsl() { return x_codec_glsl(rms_store_fmt()) + rms_store_glsl(); }
}  // namespace

// For a consumer outside this TU (the q8 matvec that folds the rms coefficient
// into its activation decode): the same aliases, so the partial plane has one
// decoder in the tree.
string rms_store_alias_glsl() { return rms_store_glsl(); }

XFormat rms_store_format() { return rms_store_fmt(); }

void set_rms_store_f32(bool on) { g_rms_f32_container = on; }
bool rms_store_f32_from_container() { return g_rms_f32_container; }

string swiglu_pair(int hidden, XFormat out, int hs) {
    need_dim("swiglu_pair", hidden);
    const string H = to_string(hidden);
    const string HD = hid_scale_def(hs), HM = hid_scale_mul(hs);
    string act =
        "float actv(int i){if(i>=" + H + ")return 0.0;"
        "vec2 g=X2(A,2*i," + H + ".0);"
        "return (g.x/(1.0+" + EXP("-g.x") + "))*g.y;}";
    string body;
    switch (out) {
        case XFormat::F32:
            body = "void main(){int i=int(gl_FragCoord.x);"
                   "gl_FragColor=x_f32enc(actv(i)" + HM + ");}";
            // head(I16_2), not head(F32): the pair buffer A holds two q16 values a
            // texel and actv() reads it with X2.  Only the *store* is f32.
            return head(XFormat::I16_2) + poly_src() + x_codec_glsl(XFormat::F32) + x_codec_glsl(XFormat::BF16) + HD +
               "uniform sampler2D A;" + act + body;
        case XFormat::BF16:
            // Two values a texel, same pair index as the q16 form; the store is bf16.
            body = "void main(){int t=int(gl_FragCoord.x);int i0=2*t;"
                   "gl_FragColor=x_bf16enc2(actv(i0)" + HM + ",actv(i0+1)" + HM + ");}";
            return head(XFormat::I16_2) + poly_src() + x_codec_glsl(XFormat::BF16) + HD +
                   "uniform sampler2D A;" + act + body;
        case XFormat::I8_4:
            body = "void main(){int t=int(gl_FragCoord.x);int i0=4*t;"
                   "gl_FragColor=x_i8enc4(actv(i0)" + HM + ",actv(i0+1)" + HM + ",actv(i0+2)" + HM + ",actv(i0+3)" + HM + ");}";
            break;
        case XFormat::I16_2:
            body = "void main(){int t=int(gl_FragCoord.x);int i0=2*t;"
                   "gl_FragColor=x_st2(actv(i0)" + HM + ",actv(i0+1)" + HM + ");}";
            break;
        case XFormat::I16_1:
        case XFormat::I24_1:
        case XFormat::S24_1:
            fprintf(stderr, "swiglu_pair: unsupported output format %s\n", x_format_name(out));
            abort();
    }
    return head(XFormat::I16_2) + poly_src() + x_codec_glsl(XFormat::BF16) + HD +
           "uniform sampler2D A;" + act + body;
}

string swiglu_2row(int hidden, XFormat out, int hs, XFormat proj) {
    need_dim("swiglu_2row", hidden);
    const string H = to_string(hidden);
    const string HD = hid_scale_def(hs), HM = hid_scale_mul(hs);
    const bool f32_in = (proj == XFormat::F32);
    const string rd = f32_in ? "x_f32" : "x_q24";
    const string in_codec = f32_in ? x_codec_glsl(XFormat::F32) : string();
    string read =
        "float yat(int i){float x=float(i);"
        "vec4 ca=texture2D(A,vec2((x+0.5)/float(" + H + "),0.25));"
        "vec4 cb=texture2D(A,vec2((x+0.5)/float(" + H + "),0.75));"
        "float a=" + rd + "(ca),b=" + rd + "(cb);"
        "return (a/(1.0+" + EXP("-a") + "))*b;}";
    string body;
    switch (out) {
        case XFormat::F32:
            // One value a texel: the fragment index *is* the hidden index, so
            // there is no i0 offset and no pair to pack.  This is the only output
            // format that can hold a hidden state beyond the q16 rail (-128), and
            // pocket's peaks at 1005 (probe_residuals.py).
            body = "void main(){int i=int(gl_FragCoord.x);"
                   "gl_FragColor=x_f32enc(yat(i)" + HM + ");}";
            return head(XFormat::I16_2) + poly_src() + x_codec_glsl(XFormat::F32) + x_codec_glsl(XFormat::BF16) +
                   HD +
                   "uniform sampler2D A;" + read + body;
        case XFormat::BF16:
            body = "void main(){int t=int(gl_FragCoord.x);int i0=2*t;"
                   "gl_FragColor=x_bf16enc2(yat(i0)" + HM + ",yat(i0+1)" + HM + ");}";
            return head(XFormat::I16_2) + poly_src() + in_codec + x_codec_glsl(XFormat::BF16) + HD +
                   "uniform sampler2D A;" + read + body;
        case XFormat::I8_4:
            body = "void main(){int t=int(gl_FragCoord.x);int i0=4*t;"
                   "gl_FragColor=x_i8enc4(yat(i0)" + HM + ",yat(i0+1)" + HM + ",yat(i0+2)" + HM + ",yat(i0+3)" + HM + ");}";
            break;
        case XFormat::I16_2:
            body = "void main(){int t=int(gl_FragCoord.x);int i0=2*t;"
                   "gl_FragColor=x_st2(yat(i0)" + HM + ",yat(i0+1)" + HM + ");}";
            break;
        case XFormat::I16_1:
        case XFormat::I24_1:
        case XFormat::S24_1:
            fprintf(stderr, "swiglu_2row: unsupported output format %s\n", x_format_name(out));
            abort();
    }
    return head(XFormat::I16_2) + poly_src() + in_codec + HD + "uniform sampler2D A;" + read + body;
}

// swiglu over the two rows of a buffer that holds **q16 pairs** (x_st2q): row 0
// is the gate, row 1 the up projection, and texel t of each holds rows 2t and
// 2t+1.  This is the FFN gate's shape when the weights are 2-bit: one texel
// carries both column groups of one row, so a pair kernel writes adjacent rows
// of *one* matrix and the two matrices are two rows of the buffer.
// swiglu over the two rows of a buffer that holds **q16 pairs** (x_st2q): row 0
// is the gate, row 1 the up projection, and texel t of each holds rows 2t and
// 2t+1.  This is the FFN gate's shape when the weights are 2-bit: one texel
// carries both column groups of one row, so a pair kernel writes adjacent rows
// of *one* matrix and the two matrices are two rows of the buffer.
string swiglu_pair2row(int hidden, XFormat out, int hs) {
    need_dim("swiglu_pair2row", hidden);
    // `out` is always I16_2 here (a pair texture is the point of the kernel);
    // the parameter stays so the call sites read like the other swiglu builders
    // and a future hidden format has one place to grow.
    (void)out;
    const string NP = to_string((hidden + 1) / 2);
    const string HD = hid_scale_def(hs), HM = hid_scale_mul(hs);
    const string rd = "float i16(vec2 c){return x_i16raw(c)/256.0;}";
    // One texel is two rows, so a fragment reads each texture once and gets both
    // halves: no parity test (which would need ESSL 3.00 bitwise ops), no mix(),
    // and two fetches where reading the rows one at a time took four.
    const string body =
        "uniform sampler2D A;"
        "void main(){int t=int(gl_FragCoord.x);"
        "vec4 ca=texture2D(A,vec2((float(t)+0.5)/float(" + NP + "),0.25));"
        "vec4 cb=texture2D(A,vec2((float(t)+0.5)/float(" + NP + "),0.75));"
        "float g0=i16(ca.rg),g1=i16(ca.ba);"
        "float u0=i16(cb.rg),u1=i16(cb.ba);"
        "float y0=(g0/(1.0+" + EXP("-g0") + "))*u0;"
        "float y1=(g1/(1.0+" + EXP("-g1") + "))*u1;"
        "gl_FragColor=x_st2(y0" + HM + ",y1" + HM + ");}";
    return head(XFormat::I16_2) + HD + rd + body;
}

string swiglu_pair2row_2d(int hidden, XFormat out, int hs) {
    need_dim("swiglu_pair2row_2d", hidden);
    (void)out;
    const string NP = to_string((hidden + 1) / 2);
    const string HD = hid_scale_def(hs), HM = hid_scale_mul(hs);
    const string rd = "float i16(vec2 c){return x_i16raw(c)/256.0;}";
    const string body =
        "uniform sampler2D A,B;uniform float xh;"
        "void main(){float ay=(float(int(gl_FragCoord.y))+0.5)/xh;"
        "int t=int(gl_FragCoord.x);"
        "vec4 ca=texture2D(A,vec2((float(t)+0.5)/float(" + NP + "),ay));"
        "vec4 cb=texture2D(B,vec2((float(t)+0.5)/float(" + NP + "),ay));"
        "float g0=i16(ca.rg),g1=i16(ca.ba);"
        "float u0=i16(cb.rg),u1=i16(cb.ba);"
        "float y0=(g0/(1.0+" + EXP("-g0") + "))*u0;"
        "float y1=(g1/(1.0+" + EXP("-g1") + "))*u1;"
        "gl_FragColor=x_st2(y0" + HM + ",y1" + HM + ");}";
    return head(XFormat::I16_2) + HD + rd + body;
}

string swiglu(int hidden, bool fused, XFormat out, int hs, XFormat proj) {
    need_dim("swiglu", hidden);
    const string H = to_string(hidden);
    const string HD = hid_scale_def(hs), HM = hid_scale_mul(hs);
    const bool f32_in = (proj == XFormat::F32);
    const string rd = f32_in ? "x_f32" : "x_q24";
    const string in_codec = f32_in ? x_codec_glsl(XFormat::F32) : string();
    string read;
    if (fused) {
        read = "uniform sampler2D A;"
               "float yat(int i){float x=float(i);"
               "vec4 ca=texture2D(A,vec2((x+0.5)/float(" + to_string(2 * hidden) + "),0.5));"
               "vec4 cb=texture2D(A,vec2((x+0.5+float(" + H + "))/float(" + to_string(2 * hidden) + "),0.5));"
               "float a=" + rd + "(ca),b=" + rd + "(cb);"
               "return (a/(1.0+" + EXP("-a") + "))*b;}";
    } else {
        read = "uniform sampler2D A,B;"
               "float yat(int i){float x=float(i);"
               "vec4 ca=texture2D(A,vec2((x+0.5)/float(" + H + "),0.5));"
               "vec4 cb=texture2D(B,vec2((x+0.5)/float(" + H + "),0.5));"
               "float a=" + rd + "(ca),b=" + rd + "(cb);"
               "return (a/(1.0+" + EXP("-a") + "))*b;}";
    }
    string body;
    switch (out) {
        case XFormat::F32:
            body = "void main(){int i=int(gl_FragCoord.x);"
                   "gl_FragColor=x_f32enc(yat(i)" + HM + ");}";
            return head(XFormat::I16_2) + poly_src() + x_codec_glsl(XFormat::F32) + HD + read + body;
        case XFormat::BF16:
            body = "void main(){int t=int(gl_FragCoord.x);int i0=2*t;"
                   "gl_FragColor=x_bf16enc2(yat(i0)" + HM + ",yat(i0+1)" + HM + ");}";
            return head(XFormat::I16_2) + poly_src() + in_codec + x_codec_glsl(XFormat::BF16) + HD + read + body;
        case XFormat::I8_4:
            body = "void main(){int t=int(gl_FragCoord.x);int i0=4*t;"
                   "gl_FragColor=x_i8enc4(yat(i0)" + HM + ",yat(i0+1)" + HM + ",yat(i0+2)" + HM + ",yat(i0+3)" + HM + ");}";
            break;
        case XFormat::I16_2:
            body = "void main(){int t=int(gl_FragCoord.x);int i0=2*t;"
                   "gl_FragColor=x_st2(yat(i0)" + HM + ",yat(i0+1)" + HM + ");}";
            break;
        case XFormat::I16_1:
        case XFormat::I24_1:
        case XFormat::S24_1:
            fprintf(stderr, "swiglu: unsupported output format %s\n", x_format_name(out));
            abort();
    }
    return head(XFormat::I16_2) + poly_src() + in_codec + x_codec_glsl(XFormat::BF16) + HD + read + body;
}

string rms_stats_split(int dim, XFormat residual, bool r_h2) {
    need_dim("rms_stats_split", dim);
    const string D = to_string(dim);
    const string RW = to_string(x_texels(dim, residual));
    if (r_h2 && residual == XFormat::I16_2) {
        const string RW2 = to_string((dim + 3) / 4);
        return head(residual) + x_residual_glsl(residual) +
            "uniform sampler2D X;" + encs_glsl() +
            "float rh2(int i){int p=i/2;int px=p/2;int py=p-px*2;"
            "vec4 c=texture2D(X,vec2((float(px)+0.5)/" + RW2 + ".0,(float(py)+0.5)*0.5));"
            "return (i-p*2==0)?x_i16(c.rg):x_i16(c.ba);}"
            "void main(){int pid=int(gl_FragCoord.x);int per=(" + D + "+31)/32;"
            "int i0=pid*per;float s=0.0;"
            "for(int k=0;k<per;k++){int i=i0+k;if(i<" + D + "){"
            "float v=rh2(i);s+=v*v;}}"
            "gl_FragColor=S_ST(s);}";
    }
    if (r_h2 && residual == XFormat::I24_1) {
        const string RW2 = to_string(dim / 2);
        return head(residual) + x_residual_glsl(residual) +
            "uniform sampler2D X;" + encs_glsl() +
            "float rh2(int i){int px=i/2;int py=i-px*2;"
            "return x_q24(texture2D(X,vec2((float(px)+0.5)/" + RW2 + ".0,(float(py)+0.5)*0.5)));}"
            "void main(){int pid=int(gl_FragCoord.x);int per=(" + D + "+31)/32;"
            "int i0=pid*per;float s=0.0;"
            "for(int k=0;k<per;k++){int i=i0+k;if(i<" + D + "){"
            "float v=rh2(i);s+=v*v;}}"
            "gl_FragColor=S_ST(s);}";
    }
    return head(residual) + x_residual_glsl(residual) +
        "uniform sampler2D X;"
               + encs_glsl() +
        "void main(){int pid=int(gl_FragCoord.x);int per=(" + D + "+31)/32;"
        "int i0=pid*per;float s=0.0;"
        "for(int k=0;k<per;k++){int i=i0+k;if(i<" + D + "){"
        "float v=Y1(X,i," + RW + ".0);s+=v*v;}}"
        "gl_FragColor=S_ST(s);}";
}

string rms_stats_reduce() {
    // The 32 partial sums are read through S_LD, not a local 24-bit decoder:
    // RMS_STORE=f32 changes what is in those texels, and a hardcoded decoder
    // here silently read the float bytes as fixed point (PPL 6399 instead of
    // 270.32, found 2026-11-18).
    return frag_prec() +
        "uniform sampler2D S;" + encs_glsl() +
        "void main(){float s=0.0;for(int p=0;p<32;p++){"
        "s+=S_LD(texture2D(S,vec2((float(p)+0.5)/32.0,0.5)));}"
        "gl_FragColor=S_ST(s);}";
}

static string rms_y1_row(XFormat rf, const string& rw, const string& row_expr) {
    switch (rf) {
        case XFormat::I16_2:
            return "#define YR1(T,I) ((((I)/2)*2)==(I) ? "
                   "x_i16(texture2D(T,vec2((float((I)/2)+0.5)/(" + rw + ".0),(" + row_expr + "))).rg) : "
                   "x_i16(texture2D(T,vec2((float((I)/2)+0.5)/(" + rw + ".0),(" + row_expr + "))).ba))\n";
        case XFormat::I16_1:
            return "#define YR1(T,I) x_i16(texture2D(T,vec2((float(I)+0.5)/(" + rw + ".0),(" + row_expr + "))).rg)\n";
        case XFormat::I24_1:
            return "#define YR1(T,I) x_q24(texture2D(T,vec2((float(I)+0.5)/(" + rw + ".0),(" + row_expr + "))))\n";
        case XFormat::S24_1:
            return "#define YR1(T,I) x_s24(texture2D(T,vec2((float(I)+0.5)/(" + rw + ".0),(" + row_expr + "))))\n";
        case XFormat::F32:
            return "#define YR1(T,I) x_f32(texture2D(T,vec2((float(I)+0.5)/(" + rw + ".0),(" + row_expr + "))))\n";
        case XFormat::BF16:
            return "#define YR1(T,I) ((((I)/2)*2)==(I) ? "
                   "x_bf16(texture2D(T,vec2((float((I)/2)+0.5)/(" + rw + ".0),(" + row_expr + "))).rg) : "
                   "x_bf16(texture2D(T,vec2((float((I)/2)+0.5)/(" + rw + ".0),(" + row_expr + "))).ba))\n";
        case XFormat::I8_4:
            return {};
    }
    return {};
}

string rms_stats_split_2d(int dim, XFormat residual) {
    need_dim("rms_stats_split_2d", dim);
    const string D = to_string(dim);
    const string RW = to_string(x_texels(dim, residual));
    return head(residual) + x_residual_glsl(residual) +
        "uniform sampler2D X;uniform float xh,yoff;"
               + encs_glsl() + rms_y1_row(residual, RW, "ay") +
        "void main(){float ay=(float(int(gl_FragCoord.y))+yoff+0.5)/xh;"
        "int pid=int(gl_FragCoord.x);int per=(" + D + "+31)/32;"
        "int i0=pid*per;float s=0.0;"
        "for(int k=0;k<per;k++){int i=i0+k;if(i<" + D + "){"
        "float v=YR1(X,i);s+=v*v;}}"
        "gl_FragColor=S_ST(s);}";
}

string rms_stats_reduce_2d() {
    return frag_prec() +
        "uniform sampler2D S;uniform float xh,yoff;" + encs_glsl() +
        "void main(){float ay=(float(int(gl_FragCoord.y))+yoff+0.5)/xh;"
        "float s=0.0;for(int p=0;p<32;p++){"
        "s+=S_LD(texture2D(S,vec2((float(p)+0.5)/32.0,ay)));}"
        "gl_FragColor=S_ST(s);}";
}

// One elementwise multiply of two conv-block activations, two values per
// fragment.  A and B are not always the same width: the in_proj gate reads two
// matvec outputs (24-bit, one value per texel), while the second gate reads a
// matvec output and the convolution's result (q16, two values per texel).  The
// decoder is chosen per operand, so an I16_2 side costs one fetch where a
// 24-bit side costs two.
static string mul_act_read(const char* tex, const char* var, XFormat f, int dim, int tw,
                           const string& row) {
    // GLSL for `vec2 var` = the two values at output texel q, in activation
    // units: an I16_2 texel already holds the pair, a one-value-per-texel store
    // (the projection's i24 or f32) takes two fetches and no /256.  `row` is
    // the source's texture row -- "0.5" for the one-row serial operands, "ay"
    // for a height-batched (PREFILL_2D) one, where each batch row is a position.
    const string TW = to_string(tw), AW = to_string(dim);
    if (f == XFormat::I16_2)
        return string("vec2 ") + var + "=x_i16pairq(texture2D(" + tex +
               ",vec2((float(q)+0.5)/" + TW + ".0," + row + ")))/256.0;";
    // Both operands can be the projection's, so the coordinate gets a
    // per-operand name.  x_projdec is that store's reader (i24 at 1/256, or the
    // f32 bit-cast under PROJ=f32) -- reading an f32 texel as i24 is noise.
    return string("vec2 ") + var + "=vec2(0.0);{float t=(float(2*q)+0.5)/" + AW + ".0;"
                  + var + "=vec2(x_projdec(texture2D(" + tex + ",vec2(t," + row + "))),"
               "x_projdec(texture2D(" + tex + ",vec2(t+1.0/" + AW + ".0," + row + "))));}";
}

string mul_act(int dim, XFormat xf, XFormat af, XFormat bf) {
    if (xf != XFormat::I16_2)
        { fprintf(stderr, "shader mul_act: the conv block is q16 only\n"); exit(2); }
    // Output is the q16 pair the next matvec_add reads.  A 24-bit operand is
    // real-valued (x_i24q), so the product is real and x_st2 is the right store
    // for both mixes; an I16_2 operand is raw q16, hence the /256.
    const string ra = mul_act_read("A", "av", af, dim, x_texels(dim, af), "0.5");
    const string rb = mul_act_read("B", "bv", bf, dim, x_texels(dim, bf), "0.5");
    return head(xf) + x_proj_glsl(af) + x_proj_glsl(bf) +
        "uniform sampler2D A,B;"
        "void main(){int q=int(gl_FragCoord.x);" + ra + rb +
        "gl_FragColor=x_st2(av.x*bv.x,av.y*bv.y);}";
}

// The height-batched form of the same gate: one fragment a texel of one row of
// the batch, both operands read at that row.  `xh` is the batch target's height
// (the H of PREFILL_2D), the same uniform the 2D matvec family carries.
string mul_act_2d(int dim, XFormat xf, XFormat af, XFormat bf) {
    if (xf != XFormat::I16_2)
        { fprintf(stderr, "shader mul_act_2d: the conv block is q16 only\n"); exit(2); }
    const string ra = mul_act_read("A", "av", af, dim, x_texels(dim, af), "ay");
    const string rb = mul_act_read("B", "bv", bf, dim, x_texels(dim, bf), "ay");
    return head(xf) + x_proj_glsl(af) + x_proj_glsl(bf) +
        "uniform sampler2D A,B;uniform float xh;"
        "void main(){float ay=(float(int(gl_FragCoord.y))+0.5)/xh;"
        "int q=int(gl_FragCoord.x);" + ra + rb +
        "gl_FragColor=x_st2(av.x*bv.x,av.y*bv.y);}";
}

string conv3_act(int dim, XFormat xf) {
    if (xf != XFormat::I16_2)
        { fprintf(stderr, "shader conv3_act: the conv block is q16 only\n"); exit(2); }
    const int tw = x_texels(dim, xf);
    // Two channels per fragment: every input is an I16_2 texel holding the pair
    // (2q, 2q+1), and so is the depthwise kernel row, so each of the four
    // textures is fetched once instead of once per channel.  The result is the
    // q16 pair the second gate reads -- one rounding here instead of a 24-bit
    // store and a decode in the gate, at the cost of the sub-q16 fraction that
    // the gate then had to multiply anyway.
    return head(xf) +
        "uniform sampler2D S0,S1,G,K;"
        "void main(){int q=int(gl_FragCoord.x);"
        "float u=(float(q)+0.5)/float(" + to_string(tw) + ");"
        "vec2 a=x_i16pairq(texture2D(S0,vec2(u,0.5)));"
        "vec2 b=x_i16pairq(texture2D(S1,vec2(u,0.5)));"
        "vec2 c=x_i16pairq(texture2D(G,vec2(u,0.5)));"
        // Row t of K holds tap t for channels 2q and 2q+1, so the pair decode
        // is the kernel row's own layout.
        "vec2 k0=x_i16pairq(texture2D(K,vec2(u,0.5/3.0)));"
        "vec2 k1=x_i16pairq(texture2D(K,vec2(u,1.5/3.0)));"
        "vec2 k2=x_i16pairq(texture2D(K,vec2(u,2.5/3.0)));"
        // Raw q16 units: a raw product is real*256, so three of them come back
        // down by 256; 0.00390625 is exact scaling (a power of two), and it
        // avoids the reciprocal the driver emits for a division.
        "vec2 cv=(k0*a+k1*b+k2*c)*0.00390625;"
        "gl_FragColor=x_st2q(cv.x,cv.y);}";
}

string copy_act(int dim, XFormat xf) {
    const int tw = x_texels(dim, xf);
    return head(xf) +
        "uniform sampler2D A;"
        "void main(){int q=int(gl_FragCoord.x);"
        "gl_FragColor=texture2D(A,vec2((float(q)+0.5)/float(" + to_string(tw) + "),0.5));}";
}

// The 2D form: the batch's height axis *is* the time axis, so fragment (q, b)
// convolves channel pair 2q at position pos0+b.  Taps 1 and 2 read the batch's
// own rows b-1 and b-2; at the bottom of the batch they read the two state
// rows instead -- S1 holds x[pos0-1] and S0 x[pos0-2], exactly the values the
// serial kernel's three-draw rotation leaves there -- so a batch of any height
// sees the same history a token-at-a-time run would.  The rows above b are read
// unconditionally and overwritten in those two cases: a fetch of a row outside
// the batch is a clamp, and its value is discarded.
string conv3_act_2d(int dim, XFormat xf) {
    if (xf != XFormat::I16_2)
        { fprintf(stderr, "shader conv3_act_2d: the conv block is q16 only\n"); exit(2); }
    const int tw = x_texels(dim, xf);
    const string TW = to_string(tw);
    const string u = "vec2((float(q)+0.5)/float(" + TW + "),";
    return head(xf) +
        "uniform sampler2D S0,S1,G,K;uniform float xh;"
        "void main(){int q=int(gl_FragCoord.x);int b=int(gl_FragCoord.y);"
        "vec2 c=x_i16pairq(texture2D(G," + u + "(float(b)+0.5)/xh)));"
        "vec2 bv=x_i16pairq(texture2D(G," + u + "(float(b)-0.5)/xh)));"
        "vec2 av=x_i16pairq(texture2D(G," + u + "(float(b)-1.5)/xh)));"
        "if(b==0){bv=x_i16pairq(texture2D(S1," + u + "0.5)));"
        "av=x_i16pairq(texture2D(S0," + u + "0.5)));}"
        "else if(b==1){av=x_i16pairq(texture2D(S1," + u + "0.5)));}"
        // Row t of K holds tap t for channels 2q and 2q+1, the serial kernel's
        // own layout; tap 0 is the oldest input (x[pos-2]).
        "vec2 k0=x_i16pairq(texture2D(K," + u + "0.5/3.0)));"
        "vec2 k1=x_i16pairq(texture2D(K," + u + "1.5/3.0)));"
        "vec2 k2=x_i16pairq(texture2D(K," + u + "2.5/3.0)));"
        "vec2 cv=(k0*av+k1*bv+k2*c)*0.00390625;"
        "gl_FragColor=x_st2q(cv.x,cv.y);}";
}

// One row of a height-batched target into a one-row target: the state update
// after a 2D conv batch (the batch's last two rows become the next batch's
// history).  Raw bytes, like copy_act -- the state holds the gate's own q16
// encoding, which is what the convolution reads back.
string copy_row_2d(int dim, XFormat xf) {
    const int tw = x_texels(dim, xf);
    return head(xf) +
        "uniform sampler2D A;uniform float yu;"
        "void main(){int q=int(gl_FragCoord.x);"
        "gl_FragColor=texture2D(A,vec2((float(q)+0.5)/float(" + to_string(tw) + "),yu));}";
}

// A row permutation of a height-batched target: destination row `y` takes
// source row `u_p<y>`.  PREFILL_2D's MoE prefill groups the batch by the
// router's expert so that one expert's FFN can run on contiguous rows, and both
// the residual stream and the FFN input have to be reordered for it.  A reorder
// is not arithmetic: the store is a raw texel copy, like copy_row_2d, so the
// bytes survive for every residual/activation format (and for a bit-cast f32
// one, where decoding and re-encoding would not be the identity).
//
// Each destination row's source is a uniform rather than a one-row index
// texture: ESSL 1.00 has no dynamic index into a uniform array, and the batch
// height is a compile-time constant (PREFILL_2D = 2|4|8), so the chain is
// emitted for exactly the rows a batch has and costs one compare a row.
string perm_row_2d(int tw, int H) {
    if (tw <= 0 || H < 2 || H > 8)
        { fprintf(stderr, "shader perm_row_2d: %dx%d\n", tw, H); exit(2); }
    const string TW = to_string(tw);
    string s = frag_prec() + "uniform sampler2D A;uniform float xh";
    for (int i = 0; i < H; ++i) s += ",u_p" + to_string(i);
    s += ";void main(){int q=int(gl_FragCoord.x);int y=int(gl_FragCoord.y);"
         "float s=u_p0;";
    for (int i = 1; i < H; ++i)
        s += "if(y==" + to_string(i) + ")s=u_p" + to_string(i) + ";";
    s += "gl_FragColor=texture2D(A,vec2((float(q)+0.5)/float(" + TW + "),(s+0.5)/xh));}";
    return s;
}

string rms_norm(int dim, XFormat residual, XFormat out, bool fused_reduce,
                bool use_eps_uniform, bool r_h2) {
    need_dim("rms_norm", dim);
    const string eps_src = use_eps_uniform ? "eps" : "1e-5";
    // Fusing the 32-way reduce into every normalising fragment keeps the exact
    // summation order, so the result is bit-identical to the separate pass; it
    // trades one draw for 32 texture reads per output fragment.
    const string ss_read = fused_reduce
        ? "float ss=0.0;for(int p=0;p<32;p++){"
          "ss+=S_LD(texture2D(S,vec2((float(p)+0.5)/32.0,0.5)));}"
        : "float ss=S_LD(texture2D(S,vec2(0.5,0.5)));";
    const string D = to_string(dim);
    const string RW = to_string(x_texels(dim, residual));
    const string DW = to_string(x_texels(dim, XFormat::I16_2));
    // W is packed two q16 per texel, matching the output granularity.
    const string wsplit =
        "vec4 wc=texture2D(W,vec2((float(t)+0.5)/float(" + DW + "),0.5));"
        "float w0=x_i16(wc.rg);float w1=x_i16(wc.ba);";
    string body;
    switch (out) {
        case XFormat::I8_4:
            body =
                "void main(){int t=int(gl_FragCoord.x);int i0=4*t;"
                + ss_read +
                "float inv=inversesqrt(ss/float(" + D + ")+" + eps_src + ");"
                "vec4 wa=texture2D(W,vec2((float(2*t)+0.5)/float(" + DW + "),0.5));"
                "vec4 wb=texture2D(W,vec2((float(2*t+1)+0.5)/float(" + DW + "),0.5));"
                "float v0=Y1(X,i0," + RW + ".0)*inv*x_i16(wa.rg);"
                "float v1=Y1(X,i0+1," + RW + ".0)*inv*x_i16(wa.ba);"
                "float v2=Y1(X,i0+2," + RW + ".0)*inv*x_i16(wb.rg);"
                "float v3=Y1(X,i0+3," + RW + ".0)*inv*x_i16(wb.ba);"
                "gl_FragColor=x_i8enc4(v0,v1,v2,v3);}";
            break;
        case XFormat::F32:
            // One value a texel: the q16 pair store below would write two values into
            // one texel and the f32 consumer would read them as raw bits.  The norm
            // weight plane stays two q16 a texel, so the index is halved here.
            body =
                "vec4 rms_f32enc(float v){return x_f32enc(v);}\n"
                "void main(){int t=int(gl_FragCoord.x);"
                + ss_read +
                "float inv=inversesqrt(ss/float(" + D + ")+" + eps_src + ");"
                "int tw=t/2;int lo2=t-tw*2;"
                "vec4 wc=texture2D(W,vec2((float(tw)+0.5)/float(" + DW + "),0.5));"
                "float w=(lo2==0)?x_i16(wc.rg):x_i16(wc.ba);"
                "gl_FragColor=rms_f32enc(Y1(X,t," + RW + ".0)*inv*w);}";
            break;
        case XFormat::BF16:
        case XFormat::I16_2:
            if (r_h2 && residual == XFormat::I16_2 && out == XFormat::I16_2) {
                const string RW2 = to_string((dim + 3) / 4);
                body =
                    "void main(){int t=int(gl_FragCoord.x);int px=t/2;int py=t-px*2;"
                    + ss_read +
                    "float inv=inversesqrt(ss/float(" + D + ")+" + eps_src + ");" + wsplit +
                    "vec4 xc=texture2D(X,vec2((float(px)+0.5)/" + RW2 + ".0,(float(py)+0.5)*0.5));"
                    "float v0=x_i16(xc.rg)*inv*w0;"
                    "float v1=0.0;if(2*t+1<" + D + ")v1=x_i16(xc.ba)*inv*w1;"
                    "gl_FragColor=x_st2(v0,v1);}";
                break;
            }
            if (r_h2 && residual == XFormat::I24_1 && out == XFormat::I16_2) {
                const string RW2 = to_string(dim / 2);
                body =
                    "void main(){int t=int(gl_FragCoord.x);"
                    + ss_read +
                    "float inv=inversesqrt(ss/float(" + D + ")+" + eps_src + ");" + wsplit +
                    "float ux=(float(t)+0.5)/" + RW2 + ".0;"
                    "float v0=x_q24(texture2D(X,vec2(ux,0.25)))*inv*w0;"
                    "float v1=x_q24(texture2D(X,vec2(ux,0.75)))*inv*w1;"
                    "gl_FragColor=x_st2(v0,v1);}";
                break;
            }
            body =
                "void main(){int t=int(gl_FragCoord.x);int i0=2*t;int i1=i0+1;"
                + ss_read +
                "float inv=inversesqrt(ss/float(" + D + ")+" + eps_src + ");" + wsplit +
                "float v0=Y1(X,i0," + RW + ".0)*inv*w0;"
                "float v1=0.0;if(i1<" + D + ")v1=Y1(X,i1," + RW + ".0)*inv*w1;" +
                (out == XFormat::BF16 ? string("gl_FragColor=x_bf16enc2(v0,v1);}")
                                      : string("gl_FragColor=x_st2(v0,v1);}"));
            break;
        case XFormat::I16_1:
        case XFormat::I24_1:
        case XFormat::S24_1:
            fprintf(stderr, "rms_norm: unsupported output format %s\n", x_format_name(out));
            abort();
    }
    // x_residual_glsl(BF16) now carries the bf16 helpers itself, so the
    // conditional below is redundant for that one format -- but it is what
    // every other format's text contains, and the emitted text is the
    // numerics (gate/shader_hashes.txt), so it stays exactly as it was.
    return head(residual) + encs_glsl() + x_residual_glsl(residual) +
           // An f32 store needs x_f32enc in scope; every other store format
           // reaches the encoders through rms_store_glsl above.
           (out == XFormat::F32 ? x_codec_glsl(XFormat::F32) : string()) +
           (residual == XFormat::BF16 ? string() : x_codec_glsl(XFormat::BF16)) +
        "uniform sampler2D X,W,S;uniform float dummy;" + (use_eps_uniform ? "uniform float eps;" : string()) + body;
}

string rms_norm_2d(int dim, XFormat residual, XFormat out, bool fused_reduce,
                   bool use_eps_uniform) {
    need_dim("rms_norm_2d", dim);
    const string eps_src = use_eps_uniform ? "eps" : "1e-5";
    const string ss_read = fused_reduce
        ? "float ss=0.0;for(int p=0;p<32;p++){"
          "ss+=S_LD(texture2D(S,vec2((float(p)+0.5)/32.0,ay)));}"
        : "float ss=S_LD(texture2D(S,vec2(0.5,ay)));";
    const string D = to_string(dim);
    const string RW = to_string(x_texels(dim, residual));
    const string DW = to_string(x_texels(dim, XFormat::I16_2));
    const string wsplit =
        "vec4 wc=texture2D(W,vec2((float(t)+0.5)/float(" + DW + "),0.5));"
        "float w0=x_i16(wc.rg);float w1=x_i16(wc.ba);";
    string body;
    switch (out) {
        case XFormat::I8_4:
            body =
                "void main(){float ay=(float(int(gl_FragCoord.y))+yoff+0.5)/xh;"
                "int t=int(gl_FragCoord.x);int i0=4*t;"
                + ss_read +
                "float inv=inversesqrt(ss/float(" + D + ")+" + eps_src + ");"
                "vec4 wa=texture2D(W,vec2((float(2*t)+0.5)/float(" + DW + "),0.5));"
                "vec4 wb=texture2D(W,vec2((float(2*t+1)+0.5)/float(" + DW + "),0.5));"
                "float v0=YR1(X,i0)*inv*x_i16(wa.rg);"
                "float v1=YR1(X,i0+1)*inv*x_i16(wa.ba);"
                "float v2=YR1(X,i0+2)*inv*x_i16(wb.rg);"
                "float v3=YR1(X,i0+3)*inv*x_i16(wb.ba);"
                "gl_FragColor=x_i8enc4(v0,v1,v2,v3);}";
            break;
        case XFormat::F32:
            body =
                "vec4 rms_f32enc(float v){return x_f32enc(v);}\n"
                "void main(){float ay=(float(int(gl_FragCoord.y))+yoff+0.5)/xh;"
                "int t=int(gl_FragCoord.x);"
                + ss_read +
                "float inv=inversesqrt(ss/float(" + D + ")+" + eps_src + ");"
                "int tw=t/2;int lo2=t-tw*2;"
                "vec4 wc=texture2D(W,vec2((float(tw)+0.5)/float(" + DW + "),0.5));"
                "float w=(lo2==0)?x_i16(wc.rg):x_i16(wc.ba);"
                "gl_FragColor=rms_f32enc(YR1(X,t)*inv*w);}";
            break;
        case XFormat::BF16:
        case XFormat::I16_2:
            body =
                "void main(){float ay=(float(int(gl_FragCoord.y))+yoff+0.5)/xh;"
                "int t=int(gl_FragCoord.x);int i0=2*t;int i1=i0+1;"
                + ss_read +
                "float inv=inversesqrt(ss/float(" + D + ")+" + eps_src + ");" + wsplit +
                "float v0=YR1(X,i0)*inv*w0;"
                "float v1=0.0;if(i1<" + D + ")v1=YR1(X,i1)*inv*w1;" +
                (out == XFormat::BF16 ? string("gl_FragColor=x_bf16enc2(v0,v1);}")
                                      : string("gl_FragColor=x_st2(v0,v1);}"));
            break;
        case XFormat::I16_1:
        case XFormat::I24_1:
        case XFormat::S24_1:
            fprintf(stderr, "rms_norm_2d: unsupported output format %s\n",
                    x_format_name(out));
            abort();
    }
    return head(residual) + encs_glsl() + x_residual_glsl(residual) +
           rms_y1_row(residual, RW, "ay") +
           (out == XFormat::F32 ? x_codec_glsl(XFormat::F32) : string()) +
           (residual == XFormat::BF16 ? string() : x_codec_glsl(XFormat::BF16)) +
        "uniform sampler2D X,W,S;uniform float dummy,xh,yoff;" +
        (use_eps_uniform ? "uniform float eps;" : string()) + body;
}

// ---- post-norm block row passes --------------------------------------------
// A post-norm block needs a LayerNorm (mean removed, not just the rms), a bias
// after a projection, and a non-gated FFN activation.  None of these knows what
// a transformer is: they are row-elementwise on the streams the block already
// uses, so a decoder-only post-norm model would call the same kernels.  The
// block's layer order is Session's.
// The v5 LayerNorm's statistics, as a split scan: 64 lanes hold sum(x)
// (0..31) and sum(x^2) (32..63) as f32 bit-cast values, so no magnitude rails
// them.  The reduce folds them into (mean, sd), scales both by a per-row
// 2^-k that puts the larger near 96 and writes k in the second row of the
// stats target; the apply multiplies x by 2^-k, so the pair is scale-free.
// The one-fragment (mean, 1/sd) q16 this replaces was safe only near sd=1
// (probes/lnstats_probe: 0.32% at 1, 17% at 100, 99% at 1000).
std::string ln_stats_split(int dim, XFormat rf) {
    need_dim("ln_stats_split", dim);
    const string D = to_string(dim), RW = to_string(x_texels(dim, rf));
    const string PER = to_string((dim + 31) / 32);
    return head(kLnPairFmt) + x_residual_glsl(rf) + x_codec_glsl(XFormat::F32) +
        "uniform sampler2D X;"
        "void main(){int j=int(gl_FragCoord.x);int lane=j-(j/32)*32;bool sq=(j>=32);"
        "int i0=lane*" + PER + ";float s=0.0;"
        "for(int k=0;k<" + PER + ";k++){int i=i0+k;if(i<" + D + "){"
        "float v=Y1(X,i," + RW + ".0);s+=sq?v*v:v;}}"
        "gl_FragColor=x_f32enc(s);}";
}

// 16-lane split scan for fused LayerNorm: 32 fragments (0..15 sum(x),
// 16..31 sum(x^2)), consumed directly by ln_apply_q16_fused without a reduce pass.
std::string ln_stats_split16(int dim, XFormat rf) {
    need_dim("ln_stats_split16", dim);
    const string D = to_string(dim), RW = to_string(x_texels(dim, rf));
    const string PER = to_string((dim + 15) / 16);
    return head(kLnPairFmt) + x_residual_glsl(rf) + x_codec_glsl(XFormat::F32) +
        "uniform sampler2D X;"
        "void main(){int j=int(gl_FragCoord.x);int lane=j-(j/16)*16;bool sq=(j>=16);"
        "int i0=lane*" + PER + ";float s=0.0;"
        "for(int k=0;k<" + PER + ";k++){int i=i0+k;if(i<" + D + "){"
        "float v=Y1(X,i," + RW + ".0);s+=sq?v*v:v;}}"
        "gl_FragColor=x_f32enc(s);}";
}

// The split scan for one row of a batch residual plane: the same lanes, the
// same sum, the row from gl_FragCoord.y.  Written as a separate text so the
// shipped one-row kernel keeps its bytes (gate/shader_hashes.sh); the X decode
// is per format because Y1 hardcodes row 0.5.
std::string ln_stats_split_row(int dim, XFormat rf, int bh) {
    need_dim("ln_stats_split_row", dim);
    const string D = to_string(dim), RW = to_string(x_texels(dim, rf));
    const string PER = to_string((dim + 31) / 32);
    // A macro, not a function: Y1 in x_residual_glsl is a macro whose two-fetch
    // ternary the driver inlines one way; a helper taking the same fetches made
    // the square sums reassociate by one LSB (the mean matched, the inverse
    // standard deviation did not).  Same text shape, row substituted.
    const string ROWV = "(float(gl_FragCoord.y)/float(BH))";
    string xv;
    switch (rf) {
        case XFormat::I16_2:
            xv = "#define XV(I) ((((I)/2)*2)==(I) ? x_i16(texture2D(X,vec2((float((I)/2)+0.5)/float(" + RW +
                 ")," + ROWV + ")).rg) : x_i16(texture2D(X,vec2((float((I)/2)+0.5)/float(" + RW +
                 ")," + ROWV + ")).ba))\n";
            break;
        case XFormat::I16_1:
            xv = "#define XV(I) x_i16(texture2D(X,vec2((float(I)+0.5)/float(" + RW + ")," + ROWV + ")).rg)\n";
            break;
        case XFormat::I24_1:
            xv = "#define XV(I) x_q24(texture2D(X,vec2((float(I)+0.5)/float(" + RW + ")," + ROWV + ")))\n";
            break;
        case XFormat::F32:
            xv = "#define XV(I) x_f32(texture2D(X,vec2((float(I)+0.5)/float(" + RW + ")," + ROWV + ")))\n";
            break;
        case XFormat::BF16:
        case XFormat::S24_1:
        case XFormat::I8_4:
            fprintf(stderr, "ln_stats_split_row: unsupported residual format %s\n", x_format_name(rf));
            abort();
    }
    return head(kLnPairFmt) + "#define BH " + to_string(bh) + "\n" +
        x_residual_glsl(rf) + x_codec_glsl(XFormat::F32) +
        "uniform sampler2D X;\n" + xv +
        "void main(){int j=int(gl_FragCoord.x);int lane=j-(j/32)*32;bool sq=(j>=32);"
        "int i0=lane*" + PER + ";float s=0.0;"
        "for(int k=0;k<" + PER + ";k++){int i=i0+k;if(i<" + D + "){"
        "float v=XV(i);s+=sq?v*v:v;}}"
        "gl_FragColor=x_f32enc(s);}";
}

// The reduce for every row: grid (2, n), x=0 mean and x=1 1/sd, both f32, into
// a (2, seq) plane.  The loop is ln_stats_reduce's.
std::string ln_stats_reduce_row(int dim, int bh) {
    return head(kLnPairFmt) + "#define BH " + to_string(bh) + "\n" +
        x_codec_glsl(XFormat::F32) +
        "uniform sampler2D S;uniform float eps;"
        "void main(){int b=int(gl_FragCoord.y);float sx=0.0,sxx=0.0;"
        "for(int p=0;p<32;p++){"
        "sx+=x_f32(texture2D(S,vec2((float(p)+0.5)/64.0,(float(b)+0.5)/float(BH))));"
        "sxx+=x_f32(texture2D(S,vec2((float(p+32)+0.5)/64.0,(float(b)+0.5)/float(BH))));}"
        "float mean=sx/float(" + to_string(dim) + ");"
        "float sd=sqrt(max(sxx/float(" + to_string(dim) + ")-mean*mean,0.0)+eps);"
        "if(gl_FragCoord.x<1.0)gl_FragColor=x_f32enc(mean);"
        "else gl_FragColor=x_f32enc(1.0/sd);}";
}

// The apply for one row: X row `xr`, the (mean, 1/sd) at (0/1, xr) of the batch
// statistics plane, the output still this position's one-row target.  The
// expression is ln_apply_q16's.
std::string ln_apply_q16_row(int dim, XFormat rf, XFormat out, int bh) {
    need_dim("ln_apply_q16_row", dim);
    const string RW = to_string(x_texels(dim, rf));
    const string WW = to_string(x_texels(dim, kLnPairFmt));
    const auto term = [&](const string& k) {
        return "(XV(" + k + ")-mu)*inv*wv(" + k + ")+bv(" + k + ")";
    };
    const string xv = rf == XFormat::I16_2
        ? "float XV(int i){vec4 c=texture2D(X,vec2((float(i/2)+0.5)/float(" + RW +
          "),xr));return ((i/2)*2==i)?x_i16(c.rg):x_i16(c.ba);}"
        : "float XV(int i){return x_q24(texture2D(X,vec2((float(i)+0.5)/float(" + RW + "),xr)));}";
    string body =
        "float wv(int i){vec4 c=texture2D(W,vec2((float(i/2)+0.5)/float(" + WW + "),0.5));"
        "return ((i/2)*2==i)?x_i16(c.rg):x_i16(c.ba);}\n"
        "float bv(int i){vec4 c=texture2D(B,vec2((float(i/2)+0.5)/float(" + WW + "),0.5));"
        "return ((i/2)*2==i)?x_i16(c.rg):x_i16(c.ba);}\n" + xv +
        "void main(){float mu=x_f32(texture2D(S,vec2(0.25,xr)));"
        "float inv=x_f32(texture2D(S,vec2(0.75,xr)));";
    const int n = x_per_texel(out);
    if (n == 4)
        body += "int t=int(gl_FragCoord.x);int i0=4*t;"
                "gl_FragColor=XST4(" + term("i0") + "," + term("i0+1") + ","
                + term("i0+2") + "," + term("i0+3") + ");}";
    else if (n == 2)
        body += "int t=int(gl_FragCoord.x);int i0=2*t;"
                "float v0=" + term("i0") + ";float v1=" + term("i0+1") + ";"
                "gl_FragColor=XST2(v0,v1);}";
    else
        body += "int i0=int(gl_FragCoord.x);"
                "gl_FragColor=XST1(" + term("i0") + ");}";
    return head(out) + "#define BH " + to_string(bh) + "\n" +
        x_residual_glsl(rf) + x_codec_glsl(XFormat::F32) +
        "uniform sampler2D X,S,W,B;uniform float xr;" + body;
}

// 2D batched LayerNorm apply: normalises rows 0..n-1 in one draw using
// gl_FragCoord.y as the row coordinate into X and S.
std::string ln_apply_q16_2d(int dim, XFormat rf, XFormat out, int bh) {
    need_dim("ln_apply_q16_2d", dim);
    const string RW = to_string(x_texels(dim, rf));
    const string WW = to_string(x_texels(dim, kLnPairFmt));
    const auto term = [&](const string& k) {
        return "(XV(" + k + ",xr)-mu)*inv*wv(" + k + ")+bv(" + k + ")";
    };
    const string xv = rf == XFormat::I16_2
        ? "float XV(int i,float xr){vec4 c=texture2D(X,vec2((float(i/2)+0.5)/float(" + RW +
          "),xr));return ((i/2)*2==i)?x_i16(c.rg):x_i16(c.ba);}"
        : "float XV(int i,float xr){return x_q24(texture2D(X,vec2((float(i)+0.5)/float(" + RW + "),xr)));}";
    string body =
        "float wv(int i){vec4 c=texture2D(W,vec2((float(i/2)+0.5)/float(" + WW + "),0.5));"
        "return ((i/2)*2==i)?x_i16(c.rg):x_i16(c.ba);}\n"
        "float bv(int i){vec4 c=texture2D(B,vec2((float(i/2)+0.5)/float(" + WW + "),0.5));"
        "return ((i/2)*2==i)?x_i16(c.rg):x_i16(c.ba);}\n" + xv +
        "void main(){float xr=(float(int(gl_FragCoord.y))+0.5)/float(BH);"
        "float mu=x_f32(texture2D(S,vec2(0.25,xr)));"
        "float inv=x_f32(texture2D(S,vec2(0.75,xr)));";
    const int n = x_per_texel(out);
    if (n == 4)
        body += "int t=int(gl_FragCoord.x);int i0=4*t;"
                "gl_FragColor=XST4(" + term("i0") + "," + term("i0+1") + ","
                + term("i0+2") + "," + term("i0+3") + ");}";
    else if (n == 2)
        body += "int t=int(gl_FragCoord.x);int i0=2*t;"
                "float v0=" + term("i0") + ";float v1=" + term("i0+1") + ";"
                "gl_FragColor=XST2(v0,v1);}";
    else
        body += "int i0=int(gl_FragCoord.x);"
                "gl_FragColor=XST1(" + term("i0") + ");}";
    return head(out) + "#define BH " + to_string(bh) + "\n" +
        x_residual_glsl(rf) + x_codec_glsl(XFormat::F32) +
        "uniform sampler2D X,S,W,B;" + body;
}

std::string ln_stats_reduce(int dim) {
    const string D = to_string(dim);
    // Row 0 is the mean, row 1 the inverse standard deviation, both f32.  The
    // two have reciprocal scales: the mean lives on the row's own grid, while
    // 1/sd is unbounded as the row flattens, so one fixed-point pair cannot
    // serve both.  The pair this replaced scaled both by 2^-k (k from
    // max(|mean|, sd)) and rescaled x in the apply to match; probes/
    // lnstats_probe measures that pair against this one, and this one is the
    // floor on every row, including the rows where |mean| >> sd and the
    // subtraction cancels.  f32 here means a bit-cast, i.e. an ESSL 3.00
    // kernel -- the f32 and bf16 streams already are.
    return head(kLnPairFmt) + x_codec_glsl(XFormat::F32) +
        "uniform sampler2D S;uniform float eps;"
        "void main(){float sx=0.0,sxx=0.0;"
        "for(int p=0;p<32;p++){"
        "sx+=x_f32(texture2D(S,vec2((float(p)+0.5)/64.0,0.5)));"
        "sxx+=x_f32(texture2D(S,vec2((float(p+32)+0.5)/64.0,0.5)));}"
        "float mean=sx/float(" + D + ");"
        "float sd=sqrt(max(sxx/float(" + D + ")-mean*mean,0.0)+eps);"
        "if(gl_FragCoord.y<1.0)gl_FragColor=x_f32enc(mean);"
        "else gl_FragColor=x_f32enc(1.0/sd);}";
}

std::string ln_apply_q16(int dim, XFormat rf, XFormat out) {
    need_dim("ln_apply_q16", dim);
    const string RW = to_string(x_texels(dim, rf));
    const string WW = to_string(x_texels(dim, kLnPairFmt));
    // S row 0 is the mean and row 1 the inverse std, both f32 (see
    // ln_stats_reduce); W and B are their own layout (kLnPairFmt), not the
    // residual's: `rf` is the format of X only.
    // The *output* shape follows `x_per_texel(out)`, not a per-format literal:
    // `x_f32enc2` never existed in the format module, and writing it here made
    // every ACT=f32 run of the encoder fail to compile.
    const auto term = [&](const string& k) {
        return "(Y1(X," + k + "," + RW + ".0)-mu)*inv*wv(" + k + ")+bv(" + k + ")";
    };
    string body =
        "float wv(int i){vec4 c=texture2D(W,vec2((float(i/2)+0.5)/float(" + WW + "),0.5));"
        "return ((i/2)*2==i)?x_i16(c.rg):x_i16(c.ba);}\n"
        "float bv(int i){vec4 c=texture2D(B,vec2((float(i/2)+0.5)/float(" + WW + "),0.5));"
        "return ((i/2)*2==i)?x_i16(c.rg):x_i16(c.ba);}\n"
        "void main(){float mu=x_f32(texture2D(S,vec2(0.5,0.25)));"
        "float inv=x_f32(texture2D(S,vec2(0.5,0.75)));";
    const int n = x_per_texel(out);
    if (n == 4)
        body += "int t=int(gl_FragCoord.x);int i0=4*t;"
                "gl_FragColor=XST4(" + term("i0") + "," + term("i0+1") + ","
                + term("i0+2") + "," + term("i0+3") + ");}";
    else if (n == 2)
        body += "int t=int(gl_FragCoord.x);int i0=2*t;"
                "float v0=" + term("i0") + ";float v1=" + term("i0+1") + ";"
                "gl_FragColor=XST2(v0,v1);}";
    else
        body += "int i0=int(gl_FragCoord.x);"
                "gl_FragColor=XST1(" + term("i0") + ");}";
    return head(out) + x_residual_glsl(rf) + x_codec_glsl(XFormat::F32) +
        "uniform sampler2D X,S,W,B;" + body;
}

// Fused LayerNorm apply: folds the 16-lane (sum_x, sum_xx) reduction directly
// into the apply fragment so ln_q16 takes 2 draws instead of 3.  X, W, and B
// are fetched in the prologue before the S loop to keep VC4 TMU ordering safe.
std::string ln_apply_q16_fused(int dim, XFormat rf, XFormat out) {
    need_dim("ln_apply_q16_fused", dim);
    const string D = to_string(dim);
    const string RW = to_string(x_texels(dim, rf));
    const string WW = to_string(x_texels(dim, kLnPairFmt));
    string xfetch;
    if (rf == XFormat::I16_2)
        xfetch = "vec4 xc=texture2D(X,vec2((float(t)+0.5)/float(" + RW + "),0.5));"
                 "float x0=x_i16(xc.rg),x1=x_i16(xc.ba);";
    else
        xfetch = "float x0=Y1(X,2*t," + RW + ".0),x1=Y1(X,2*t+1," + RW + ".0);";
    const string body =
        "void main(){int t=int(gl_FragCoord.x);" + xfetch +
        "vec4 wc=texture2D(W,vec2((float(t)+0.5)/float(" + WW + "),0.5));"
        "vec4 bc=texture2D(B,vec2((float(t)+0.5)/float(" + WW + "),0.5));"
        "float w0=x_i16(wc.rg),w1=x_i16(wc.ba);"
        "float b0=x_i16(bc.rg),b1=x_i16(bc.ba);"
        "float sx=0.0,sxx=0.0;"
        "for(int p=0;p<16;p++){"
        "sx+=x_f32(texture2D(S,vec2((float(p)+0.5)/32.0,0.5)));"
        "sxx+=x_f32(texture2D(S,vec2((float(p+16)+0.5)/32.0,0.5)));}"
        "float mu=sx/float(" + D + ");"
        "float inv=1.0/sqrt(max(sxx/float(" + D + ")-mu*mu,0.0)+eps);"
        "gl_FragColor=XST2((x0-mu)*inv*w0+b0,(x1-mu)*inv*w1+b1);}";
    return head(out) + x_residual_glsl(rf) + x_codec_glsl(XFormat::F32) +
        "uniform sampler2D X,S,W,B;uniform float eps;" + body;
}

// The bias pass for one row of a batch plane: X is read at the row the draw
// writes (gl_FragCoord.y), B is still the one-row bias.  The arithmetic is
// bias_add_q16's; the row substitution is the only change, which is why it is a
// separate text rather than a flag in the hotspot.
std::string bias_add_q16_batch(int dim, XFormat xf, XFormat f, int rows) {
    need_dim("bias_add_q16_batch", dim);
    const string AS = to_string(x_texels(dim, xf));
    const string BS = to_string(x_texels(dim, f));
    const bool pr = x_per_texel(f) == 2;
    // The two X layouts the qkv plane can have (PROJ is I24_1 or F32; the qkv
    // store is the p16 pair).  XV(I) returns X's value at index I for row y.
    string xv;
    switch (xf) {
        case XFormat::I24_1:
            xv = "float XV(int i){return x_q24(texture2D(X,vec2((float(i)+0.5)/float(" + AS +
                 "),(float(gl_FragCoord.y)+0.5)/float(BROWS))));}";
            break;
        case XFormat::F32:
            xv = "float XV(int i){return x_f32(texture2D(X,vec2((float(i)+0.5)/float(" + AS +
                 "),(float(gl_FragCoord.y)+0.5)/float(BROWS))));}";
            break;
        case XFormat::I16_2:
            xv = "float XV(int i){vec4 c=texture2D(X,vec2((float(i/2)+0.5)/float(" + AS +
                 "),float(gl_FragCoord.y)/float(BROWS)));"
                 "return ((i/2)*2==i)?x_i16(c.rg):x_i16(c.ba);}";
            break;
        case XFormat::I16_1:
        case XFormat::BF16:
        case XFormat::S24_1:
        case XFormat::I8_4:
            fprintf(stderr, "bias_add_q16_batch: unsupported format %s\n", x_format_name(xf));
            abort();
    }
    const auto val = [&](const string& k) {
        return "XV(" + k + ")+X1(B," + k + "," + BS + ".0)";
    };
    string body = "void main(){";
    if (pr)
        body += "int t=int(gl_FragCoord.x);int i0=2*t;"
                "gl_FragColor=XST2(" + val("i0") + "," + val("i0+1") + ");";
    else
        body += "int i0=int(gl_FragCoord.x);"
                "gl_FragColor=XST1(" + val("i0") + ");";
    // x_residual_glsl(xf) already carries the X codec and the X1/XST helpers
    // for this format; x_glsl(xf) on top redefined them.
    return head(f) + "#define BROWS " + to_string(rows) + "\n" + x_residual_glsl(xf) +
        "uniform sampler2D X,B;" + xv + body + "}";
}

std::string bias_add_q16(int dim, XFormat xf, XFormat f) {
    need_dim("bias_add_q16", dim);
    const string AS = to_string(x_texels(dim, xf));   // X: what the matvec wrote
    const string BS = to_string(x_texels(dim, f));    // B and the output
    // X is **not** the output's format, and this kernel is the one place that
    // has to know it.  `matvec_q8` writes with `x_i24encq` unconditionally
    // (34 emitted sites -- the output half of *every* q8 projection), while the
    // activation axis may say I16_2.  Reading a 2048-texel I24 row as 1024 I16_2
    // pairs is what made the non-gated FFN's first hidden layer come back as
    // "the even values are the bias alone".
    // B rides the output's format, because B is a host-uploaded row packed in it
    // and the pass after this one reads what this writes.
    const bool pr = x_per_texel(f) == 2;
    const auto val = [&](const string& k) {
        return "Y1(X," + k + "," + AS + ".0)+X1(B," + k + "," + BS + ".0)";
    };
    string body = "void main(){";
    if (pr)
        body += "int t=int(gl_FragCoord.x);int i0=2*t;"
                "gl_FragColor=XST2(" + val("i0") + "," + val("i0+1") + ");";
    else
        body += "int i0=int(gl_FragCoord.x);"
                "gl_FragColor=XST1(" + val("i0") + ");";
    return head(f) + x_residual_glsl(xf) +
        "uniform sampler2D X,B;" + body + "}";
}

std::string act_swish(int dim, XFormat f) {
    need_dim("act_swish", dim);
    const string AS = to_string(x_texels(dim, f));
    // swish(x) = x*sigmoid(x), two values a fragment where the format holds two
    // and one where it holds one.  The *producer* comes from the format module
    // (`XST1`/`XST2`), never written by hand: `x_f32enc2` was invented here to
    // mean "F32 but two a fragment", the format has no such thing, and every
    // `ACT=f32` run of the encoder failed to compile -- a dead branch that only
    // shows when the axis actually moves.
    const bool pr = x_per_texel(f) == 2;
    string body = "void main(){";
    if (x_per_texel(f) == 4)
        body += "int t=int(gl_FragCoord.x);int i0=4*t;"
                "float x0=Y1(X,i0," + AS + ".0);float x1=Y1(X,i0+1," + AS + ".0);"
                "float x2=Y1(X,i0+2," + AS + ".0);float x3=Y1(X,i0+3," + AS + ".0);"
                "gl_FragColor=XST4(x0/(1.0+" + EXP("-x0") + "),x1/(1.0+" + EXP("-x1") + "),"
                "x2/(1.0+" + EXP("-x2") + "),x3/(1.0+" + EXP("-x3") + "));";
    else if (pr)
        body += "int t=int(gl_FragCoord.x);int i0=2*t;"
                "float x0=Y1(X,i0," + AS + ".0);float x1=Y1(X,i0+1," + AS + ".0);"
                "gl_FragColor=XST2(x0/(1.0+" + EXP("-x0") + "),x1/(1.0+" + EXP("-x1") + "));";
    else
        body += "int i0=int(gl_FragCoord.x);"
                "float x0=Y1(X,i0," + AS + ".0);"
                "gl_FragColor=XST1(x0/(1.0+" + EXP("-x0") + "));";
    return head(f) + x_residual_glsl(f) + "uniform sampler2D X;" + body + "}";
}

// swish(x + b) in one pass.  `bias_add_f` then `act_swish` is two draws and two
// texture round trips for what is one elementwise expression, and the bias add
// alone measured 0.59 ms against the 0.50 ms matvec that fed it -- the pass is
// its own cost on a board where a draw is 1.25 ms.
//
// Two slots, because the operands are two formats: X is what the projection
// wrote (I24 today, `xf`) and B is a host-uploaded row in the output's format.
// `head(f)` names slot X for f, `x_residual_glsl(xf)` names slot Y for xf, so
// nothing collides -- the same arrangement every two-format kernel here uses.
std::string act_swish_biased(int dim, XFormat xf, XFormat f) {
    need_dim("act_swish_biased", dim);
    const string AS = to_string(x_texels(dim, xf));
    const string BS = to_string(x_texels(dim, f));
    // The sum goes into a local first.  Composing `X+B/(1+exp(-(X+B)))` straight
    // from the pieces emitted `x + b/(1+exp(-(x+b)))` -- `/` binds tighter than
    // `+`, so the activation landed on the bias alone and the translation came
    // back empty.  A local also evaluates the sum once, not twice.
    const auto sum = [&](const string& k) {
        return "Y1(X," + k + "," + AS + ".0)+X1(B," + k + "," + BS + ".0)";
    };
    const auto sw = [](const char* v) {
        const string neg = string("-") + v;
        return string(v) + "/(1.0+" + EXP(neg.c_str()) + ")";
    };
    string body = "void main(){";
    const int n = x_per_texel(f);
    if (n == 4)
        body += "int t=int(gl_FragCoord.x);int i0=4*t;"
                "float v0=" + sum("i0") + ";float v1=" + sum("i0+1") + ";"
                "float v2=" + sum("i0+2") + ";float v3=" + sum("i0+3") + ";"
                "gl_FragColor=XST4(" + sw("v0") + "," + sw("v1") + ","
                + sw("v2") + "," + sw("v3") + ");";
    else if (n == 2)
        body += "int t=int(gl_FragCoord.x);int i0=2*t;"
                "float v0=" + sum("i0") + ";float v1=" + sum("i0+1") + ";"
                "gl_FragColor=XST2(" + sw("v0") + "," + sw("v1") + ");";
    else
        body += "int i0=int(gl_FragCoord.x);"
                "float v0=" + sum("i0") + ";"
                "gl_FragColor=XST1(" + sw("v0") + ");";
    return head(f) + x_residual_glsl(xf) + "uniform sampler2D X,B;" + body + "}";
}

// ---- the BiCrossGate FFN's elementwise passes ------------------------------
// Three passes no other block needs.  The block is
//
//     q1,q2 = q(x).chunk(2);  a = act1(q1*x);  c = act2(q2*x)
//     y = down( gate(concat(a,c)) * up(x) )
//
// so a kernel has to (a) multiply a matvec output by the activation stream,
// (b) apply gelu to one half and silu to the other, and (c) multiply two
// full-width activation streams.  None of the existing kernels can do it:
// `swiglu*` read both operands from *one* texture (two rows, two lanes or two
// x-halves), `mul_act` is gated to the LFM2 conv block and exits unless its
// output is I16_2, and `rwkv_mul` is I24_1-only and gated to RWKV.
//
// The erf here is the Abramowitz-Stegun 7.1.26 form, |error| < 1.5e-7 -- the
// exact-form GELU PyTorch's F.gelu computes.  `tanh(0.7979(x+0.044715x^3))` is
// the other common spelling and it is a *different function* where this block's
// operand lives (it reaches |15|), so it is not substituted.  Horner on
// `t = 1/(1+p|x|)` keeps it to one reciprocal and no branch, which is what
// VC4 wants (docs/vc4-glsl-costs.md: a data-dependent branch costs a quad).
static string erf_src() {
    // Abramowitz-Stegun 7.1.26, |error| < 1.5e-7 -- the exact-form GELU
    // PyTorch's F.gelu computes.  EXP() is resolved here, at build time, so
    // EXP=poly reaches it like every other kernel's exponential.
    return string("float erf_a(float z){float s=z<0.0?-1.0:1.0;float x=abs(z);"
                  "float t=1.0/(1.0+0.3275911*x);"
                  "float y=t*(0.254829592+t*(-0.284496736+t*(1.421413741+"
                  "t*(-1.453152027+t*1.061405429))));"
                  "return s*(1.0-y*") + EXP("-x*x") + ");}\n";
}
static string gelu_fwd() {
    return "float gelu_a(float v){return 0.5*v*(1.0+erf_a(v*0.70710678));}\n";
}

// One half of the BiCrossGate gate: `act(qk * x)` for the k-th half of a 2*dim
// matvec output.  Two draws, one a half, so each fragment reads one value of the
// matvec result and one of the activation stream and writes one -- no
// cross-fragment addressing and no second program text per half (`half` is a
// uniform).
std::string bicross_act(int dim, XFormat pf, XFormat xf, XFormat out, int act, bool batched_y) {
    need_dim("bicross_act", dim);
    const string D = to_string(dim), PW = to_string(x_texels(2 * dim, pf));
    const string XW = to_string(x_texels(dim, xf));
    // `half` picks the slice of the 2*dim matvec output, and `dst` where the
    // result lands: both halves are written into ONE 2*dim activation texture
    // (at i and i+dim), so the following gate matvec reads it as a single row.
    const string q = "x_projdec(texture2D(A,vec2((float(i)+0.5)/float(" + PW + "),0.5)))";
    const string v = q + "*X1(X,i," + XW + ".0)";
    const string neg = "-(" + v + ")";
    const string silu = "(" + v + "/(1.0+" + EXP(neg.c_str()) + "))";
    // `act` carries both codes: low byte for q1*x, high byte for q2*x.
    const int act1 = act & 0xFF, act2 = (act >> 8) & 0xFF;
    const string a = (act1 == 2) ? ("gelu_a(" + v + ")") : silu;
    // The store index is `i + hsel*dim`, so the output texture is 2*dim wide and
    // the two draws fill it without a second target or a concatenate pass.
    // `head(out)` already carries X1/XST1 for the output stream and the
    // projection's own reader, so `x_projdec` comes from there; X1 for the
    // *activation* stream is the one thing it does not define, and asking
    // x_residual_glsl for it when the two streams are the same format would
    // redefine Y1/Y2/YST1 and fail the preprocessor.
    // The store is the *output* stream's, and I16_2 defines XST2 only -- a
    // one-value store there is XST2(v,0) (the .rg half), which is what the
    // gate matvec's X1 reads back.  Writing XST1 unconditionally compiled for
    // i24/f32 and failed for the default i16.
    // The 2*dim output is `concat(a, c)`, so output index o < dim is act1's and
    // o >= dim is act2's.  For I16_2 a fragment at texel t holds values 2t and
    // 2t+1, which always land in the same half (dim is even), so the two lanes
    // share one activation -- no cross-half pairing, which is what an earlier
    // version of this kernel got wrong (it paired i with i+dim and the gate
    // then read a mixture of the two halves).
    const bool pr = x_per_texel(out) == 2;
    // One expression a half; the same text is used for both lanes, so the
    // activation is chosen by the lane's half index at run time.
    auto A1v = [&](const char* v) {
        const string t(v);
        return (act1 == 2) ? ("gelu_a(" + t + ")")
                           : ("(" + t + "/(1.0+" + EXP(("-(" + t + ")").c_str()) + "))");
    };
    auto A2v = [&](const char* v) {
        const string t(v);
        return (act2 == 2) ? ("gelu_a(" + t + ")")
                           : ("(" + t + "/(1.0+" + EXP(("-(" + t + ")").c_str()) + "))");
    };
    string body;
    if (batched_y && pr && xf == XFormat::I16_2)
        body = "void main(){float ay=(float(int(gl_FragCoord.y))+0.5)/xh;"
               "int t=int(gl_FragCoord.x);int i0=2*t;int i1=i0+1;"
               "int h0=i0/" + D + ";int h1=i1/" + D + ";"
               "int x0=i0-" + D + "*h0;int x1=i1-" + D + "*h1;"
               "vec2 p0=x_i16pair(texture2D(X,vec2((float(x0/2)+0.5)/float(" + XW + "),ay)));"
               "vec2 p1=x_i16pair(texture2D(X,vec2((float(x1/2)+0.5)/float(" + XW + "),ay)));"
               "float xv0=(mod(float(x0),2.0)<0.5)?p0.x:p0.y;"
               "float xv1=(mod(float(x1),2.0)<0.5)?p1.x:p1.y;"
               "float v0=x_projdec(texture2D(A,vec2((float(i0)+0.5)/float(" + PW + "),ay)))*xv0;"
               "float v1=x_projdec(texture2D(A,vec2((float(i1)+0.5)/float(" + PW + "),ay)))*xv1;"
               "float a0=(h0==0)?" + A1v("v0") + ":" + A2v("v0") + ";"
               "float a1=(h1==0)?" + A1v("v1") + ":" + A2v("v1") + ";"
               "gl_FragColor=XST2(a0,a1);}";
    else if (pr)
        body = "void main(){int t=int(gl_FragCoord.x);int i0=2*t;int i1=i0+1;"
               "int h0=i0/" + D + ";int h1=i1/" + D + ";"
               "float v0=x_projdec(texture2D(A,vec2((float(i0)+0.5)/float(" + PW + "),0.5)))"
               "*X1(X,i0-" + D + "*h0," + XW + ".0);"
               "float v1=x_projdec(texture2D(A,vec2((float(i1)+0.5)/float(" + PW + "),0.5)))"
               "*X1(X,i1-" + D + "*h1," + XW + ".0);"
               "float a0=(h0==0)?" + A1v("v0") + ":" + A2v("v0") + ";"
               "float a1=(h1==0)?" + A1v("v1") + ":" + A2v("v1") + ";"
               // The store is `XST2`, the macro `head(out)` defines for this
               // stream's format -- not a hand-rolled q16.  The matvec that reads
               // it converts to q16 units itself (`X2Q` is `X2*256` for bf16 and
               // a raw pair read for I16_2), so a fixed q16 store here made
               // ACT=bf16 decode bf16 bytes as q16 and answer garbage.
               "gl_FragColor=XST2(a0,a1);}";
    else
        body = "void main(){int o=int(gl_FragCoord.x);int h=o/" + D + ";"
               "float v=x_projdec(texture2D(A,vec2((float(o)+0.5)/float(" + PW + "),0.5)))"
               "*X1(X,o-" + D + "*h," + XW + ".0);"
               "float a=(h==0)?" + A1v("v") + ":" + A2v("v") + ";"
               "gl_FragColor=XST1(a);}";
    return head(out) + poly_src() + x_proj_glsl(pf) + erf_src() + gelu_fwd() +
        "uniform sampler2D A,X;uniform float " + string(batched_y ? "xh;" : "dummy;") + body;
}

// A*B, two different samplers, both full-width activation streams, result in
// the activation stream.  The dense path had no such kernel (see the note
// above); this is it, and it stays generic over the two input formats so
// ACT=i16 / i8 / bf16 / f32 all reach it through xformat's own decoders.
// A*B elementwise, two samplers, each operand in its own stream format.  The
// BiCrossGate block needs it because its two operands are the *projection*
// store (matvec outputs) while the result belongs in the activation stream --
// and no existing kernel reads two operands with two non-activation formats.
std::string mul2(int dim, XFormat out, XFormat af, XFormat bf, bool batched_y) {
    need_dim("mul2", dim);
    const string AW = to_string(x_texels(dim, af)), BW = to_string(x_texels(dim, bf));
    const string D = to_string(dim);
    const bool pr = x_per_texel(out) == 2;
    const string Y = batched_y ? "ay" : "0.5";
    // The projection store is addressed by value index -- which is what the
    // multiply below needs; the q16 stream is addressed by pair.
    auto rd = [&](const char* tex, XFormat f, const string& i) {
        if (f == XFormat::I16_2) {
            const string TW = to_string(x_texels(dim, f));
            return string("x_i16(texture2D(") + tex + ",vec2((float(int(" + i +
                   ")/2)+0.5)/" + TW + ".0," + Y + "))." +
                   "(((" + i + ")&1)==0?rg:ba)";
        }
        return string("x_projdec(texture2D(") + tex + ",vec2((float(" + i +
               ")+0.5)/" + to_string(dim) + ".0," + Y + ")))";
    };
    const string yp = batched_y ? "float ay=(float(int(gl_FragCoord.y))+0.5)/xh;" : "";
    string body;
    if (pr)
        body = "void main(){" + yp + "int t=int(gl_FragCoord.x);int i0=2*t;"
               "float a0=" + rd("A", af, "i0") + ";float a1=" + rd("A", af, "i0+1") + ";"
               "float b0=" + rd("B", bf, "i0") + ";float b1=" + rd("B", bf, "i0+1") + ";"
               "gl_FragColor=XST2(a0*b0,a1*b1);}";
    else
        body = "void main(){" + yp + "int i=int(gl_FragCoord.x);"
               "gl_FragColor=XST1(" + rd("A", af, "i") + "*" + rd("B", bf, "i") + ");}";
    // x_projdec comes from x_proj_glsl for whichever operand uses it; the q16
    // macro X1 is NOT used here, because it is defined by the *output* format
    // (head(out)) and reading a projection texel through it produced 0.25 every
    // second value.
    return head(out) + x_codec_glsl(af) + x_proj_glsl(af) + x_proj_glsl(bf) +
        "uniform sampler2D A,B;" + string(batched_y ? "uniform float xh;" : "") + body;
}

// Squared ReLU on the caller's activation stream (default I24_1 for legacy
// callers/digests; RWKV passes F32).
std::string act_sqrelu(int dim, XFormat xf) {
    need_dim("act_sqrelu", dim);
    const string D = to_string(x_texels(dim, xf));
    return head(xf) +
        "uniform sampler2D X;"
        "void main(){int i=int(gl_FragCoord.x);float r=max(X1(X,i," + D + ".0),0.0);"
        "gl_FragColor=XST1(r*r);}";
}

// Haidass Canon causal depthwise conv (kernel size 3) over raw QKV:
//   qkv_out[t] = qkv[t] + qkv[t]*w[:,0] + s1*w[:,1] + s2*w[:,2]
// S0 = t-2, S1 = t-1, S2 = t (all raw qkv texels), W = qkv_rows x 3 (i24@65536).
std::string att_canon_act(int qkv_rows, bool qkv_pair, XFormat proj_fmt, int src_tw) {
    const string R = to_string(qkv_rows);
    const int base_tw = qkv_pair ? (qkv_rows + 1) / 2 : qkv_rows;
    const string TW = to_string(src_tw > 0 ? src_tw : base_tw);
    if (qkv_pair) {
        return frag_prec() + x_scaled_glsl() +
            "uniform sampler2D S0,S1,S2,W;"
            "float cw(int r,int k){return x_i24dec_at(texture2D(W,vec2((float(r)+0.5)/" + R + ".0,(float(k)+0.5)/3.0)),65536.0);}"
            "void main(){int x=int(gl_FragCoord.x);float u=(float(x)+0.5)/" + TW + ".0;"
            "vec4 c0=texture2D(S0,vec2(u,0.5));vec4 c1=texture2D(S1,vec2(u,0.5));vec4 c2=texture2D(S2,vec2(u,0.5));"
            "int r0=2*x,r1=r0+1;"
            "float a0=x_q16dec_at(c0.rg,256.0),b0=x_q16dec_at(c1.rg,256.0),d0=x_q16dec_at(c2.rg,256.0);"
            "float o0=d0+d0*cw(r0,0)+b0*cw(r0,1)+a0*cw(r0,2);"
            "float o1=0.0;"
            "if(r1<" + R + "){float a1=x_q16dec_at(c0.ba,256.0),b1=x_q16dec_at(c1.ba,256.0),d1=x_q16dec_at(c2.ba,256.0);"
            "o1=d1+d1*cw(r1,0)+b1*cw(r1,1)+a1*cw(r1,2);}"
            "gl_FragColor=vec4(x_q16enc_at(o0,256.0),x_q16enc_at(o1,256.0));}";
    }
    const string st = (proj_fmt == XFormat::F32) ? "x_f32enc(" : "x_i24enc_at(";
    const string st_end = (proj_fmt == XFormat::F32) ? ")" : ",256.0)";
    return frag_prec() + x_scaled_glsl() + x_proj_glsl(proj_fmt) +
        (proj_fmt == XFormat::F32 ? x_codec_glsl(XFormat::F32) : string()) +
        "uniform sampler2D S0,S1,S2,W;"
        "float cw(int r,int k){return x_i24dec_at(texture2D(W,vec2((float(r)+0.5)/" + R + ".0,(float(k)+0.5)/3.0)),65536.0);}"
        "void main(){int r=int(gl_FragCoord.x);float u=(float(r)+0.5)/" + TW + ".0;"
        "float a=x_projdec(texture2D(S0,vec2(u,0.5)));"
        "float b=x_projdec(texture2D(S1,vec2(u,0.5)));"
        "float d=x_projdec(texture2D(S2,vec2(u,0.5)));"
        "float o=d+d*cw(r,0)+b*cw(r,1)+a*cw(r,2);"
        "gl_FragColor=" + st + "o" + st_end + ";}";
}

std::string att_canon_act_2d(int qkv_rows, bool qkv_pair, XFormat proj_fmt, int src_tw) {
    const string R = to_string(qkv_rows);
    const int base_tw = qkv_pair ? (qkv_rows + 1) / 2 : qkv_rows;
    const string TW = to_string(src_tw > 0 ? src_tw : base_tw);
    if (qkv_pair) {
        return frag_prec() + x_scaled_glsl() +
            "uniform sampler2D S0,S1,S2,W;uniform float xh;"
            "float cw(int r,int k){return x_i24dec_at(texture2D(W,vec2((float(r)+0.5)/" + R + ".0,(float(k)+0.5)/3.0)),65536.0);}"
            "void main(){int x=int(gl_FragCoord.x);int y=int(gl_FragCoord.y);float u=(float(x)+0.5)/" + TW + ".0;"
            "vec4 c2=texture2D(S2,vec2(u,(float(y)+0.5)/xh));"
            "vec4 c1=(y>=1)?texture2D(S2,vec2(u,(float(y-1)+0.5)/xh)):texture2D(S1,vec2(u,0.5));"
            "vec4 c0=(y>=2)?texture2D(S2,vec2(u,(float(y-2)+0.5)/xh)):((y==1)?texture2D(S1,vec2(u,0.5)):texture2D(S0,vec2(u,0.5)));"
            "int r0=2*x,r1=r0+1;"
            "float a0=x_q16dec_at(c0.rg,256.0),b0=x_q16dec_at(c1.rg,256.0),d0=x_q16dec_at(c2.rg,256.0);"
            "float o0=d0+d0*cw(r0,0)+b0*cw(r0,1)+a0*cw(r0,2);"
            "float o1=0.0;"
            "if(r1<" + R + "){float a1=x_q16dec_at(c0.ba,256.0),b1=x_q16dec_at(c1.ba,256.0),d1=x_q16dec_at(c2.ba,256.0);"
            "o1=d1+d1*cw(r1,0)+b1*cw(r1,1)+a1*cw(r1,2);}"
            "gl_FragColor=vec4(x_q16enc_at(o0,256.0),x_q16enc_at(o1,256.0));}";
    }
    const string st = (proj_fmt == XFormat::F32) ? "x_f32enc(" : "x_i24enc_at(";
    const string st_end = (proj_fmt == XFormat::F32) ? ")" : ",256.0)";
    return frag_prec() + x_scaled_glsl() + x_proj_glsl(proj_fmt) +
        (proj_fmt == XFormat::F32 ? x_codec_glsl(XFormat::F32) : string()) +
        "uniform sampler2D S0,S1,S2,W;uniform float xh;"
        "float cw(int r,int k){return x_i24dec_at(texture2D(W,vec2((float(r)+0.5)/" + R + ".0,(float(k)+0.5)/3.0)),65536.0);}"
        "void main(){int r=int(gl_FragCoord.x);int y=int(gl_FragCoord.y);float u=(float(r)+0.5)/" + TW + ".0;"
        "float d=x_projdec(texture2D(S2,vec2(u,(float(y)+0.5)/xh)));"
        "float b=(y>=1)?x_projdec(texture2D(S2,vec2(u,(float(y-1)+0.5)/xh))):x_projdec(texture2D(S1,vec2(u,0.5)));"
        "float a=(y>=2)?x_projdec(texture2D(S2,vec2(u,(float(y-2)+0.5)/xh))):((y==1)?x_projdec(texture2D(S1,vec2(u,0.5))):x_projdec(texture2D(S0,vec2(u,0.5))));"
        "float o=d+d*cw(r,0)+b*cw(r,1)+a*cw(r,2);"
        "gl_FragColor=" + st + "o" + st_end + ";}";
}

// Raw RGBA row copy out of a 2D target (preserves exact bytes for Canon state).
std::string copy_raw_row_2d(int tex_w) {
    return frag_prec() +
        "uniform sampler2D A;uniform float yu;"
        "void main(){int x=int(gl_FragCoord.x);"
        "gl_FragColor=texture2D(A,vec2((float(x)+0.5)/" + to_string(tex_w) + ".0,yu));}";
}

// Residual + i24@65536 host delta vector (used for Haidass N-gram injection).
std::string res_add_delta(int dim, XFormat res_fmt, bool batched_y, bool r_h2) {
    const string D = to_string(dim);
    const string RW = to_string(x_texels(dim, res_fmt));
    const string yr = batched_y ? "(float(int(gl_FragCoord.y))+0.5)/xh" : "0.5";
    const string decl = "uniform sampler2D H,DLT;" + string(batched_y ? "uniform float xh;" : "");
    const string d_rd = "x_i24dec_at(texture2D(DLT,vec2((float(i)+0.5)/" + D + ".0," + yr + ")),65536.0)";
    if (r_h2 && !batched_y && res_fmt == XFormat::I24_1) {
        const string RW2 = to_string(dim / 2);
        return head(res_fmt) + x_scaled_glsl() + decl +
            "void main(){int fx=int(gl_FragCoord.x);int fy=int(gl_FragCoord.y);int i=fx*2+fy;"
            "vec4 c=texture2D(H,vec2((float(fx)+0.5)/" + RW2 + ".0,(float(fy)+0.5)*0.5));"
            "float v=x_q24(c)+" + d_rd + ";"
            "gl_FragColor=XST1(v);}";
    }
    if (x_per_texel(res_fmt) == 2) {
        const string dec_rg = (res_fmt == XFormat::BF16) ? "x_bf16(c.rg)" : "x_i16(c.rg)";
        const string dec_ba = (res_fmt == XFormat::BF16) ? "x_bf16(c.ba)" : "x_i16(c.ba)";
        return head(res_fmt) + x_scaled_glsl() + decl +
            "float dl(int i){return " + d_rd + ";}"
            "void main(){int x=int(gl_FragCoord.x);int i0=2*x;"
            "vec4 c=texture2D(H,vec2((float(x)+0.5)/" + RW + ".0," + yr + "));"
            "float v0=" + dec_rg + "+dl(i0);"
            "float v1=" + dec_ba + "+((i0+1<" + D + ")?dl(i0+1):0.0);"
            "gl_FragColor=XST2(v0,v1);}";
    }
    const string dec1 = (res_fmt == XFormat::F32) ? "x_f32(c)"
                      : (res_fmt == XFormat::I24_1) ? "x_q24(c)"
                      : "x_i16(c.rg)";
    return head(res_fmt) + x_scaled_glsl() + decl +
        "void main(){int i=int(gl_FragCoord.x);"
        "vec4 c=texture2D(H,vec2((float(i)+0.5)/" + RW + ".0," + yr + "));"
        "float v=" + dec1 + "+" + d_rd + ";"
        "gl_FragColor=XST1(v);}";
}
