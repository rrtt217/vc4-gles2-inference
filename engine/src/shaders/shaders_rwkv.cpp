#include "shaders_internal.h"
#include "shaders/shaders.h"

#include <string>

using std::string;
using std::to_string;

// ---- RWKV-7 (Goose) GPU layer loop (P6) ------------------------------------
// See shaders.h for the format plan.  I24_1 activations, q16 residual, constant
// vectors uploaded *64 (RS = 1/64).  The stats loops keep the rms_stats_split
// shape (bounds sentinel, no data-dependent conditional update) so VC4's rolled
// loop cannot drop an accumulator (docs/vc4-glsl-costs.md section 6).
namespace {
const char* kRwkvRS = "#define RS 0.015625\n";  // 1/64, the constant-vector store scale
string rwkv_head() { return head(XFormat::I24_1); }
// f32 <-> RGBA8 bit-cast for the ES3 kernels (WKV state and the norm stats).
// R is the low byte, A the high; floor(c*255+0.5) recovers the exact byte.
const string kBC =
    "float bcRd(sampler2D t,vec2 uv){vec4 c=texture(t,uv);"
    "uint u=uint(floor(c.r*255.0+0.5))|(uint(floor(c.g*255.0+0.5))<<8)|"
    "(uint(floor(c.b*255.0+0.5))<<16)|(uint(floor(c.a*255.0+0.5))<<24);"
    "return uintBitsToFloat(u);}"
    "vec4 bcWr(float f){uint u=floatBitsToUint(f);"
    "return vec4(float(u&255u),float((u>>8)&255u),float((u>>16)&255u),"
    "float((u>>24)&255u))/255.0;}\n";
// I24_1 read with the ES3 texture() (texture2D is gone in 300 es).
string rd24es(const char* tex, const string& idx, const string& W) {
    return string("x_q24(texture(") + tex + ",vec2((float(" + idx + ")+0.5)/" + W + ",0.5)))";
}
// 2D constant-vector read: texel (idx, row) of a dim x rows texture (the wide
// constants are 2D so the width stays dim <= VC4's 2048; see init_rwkv).
string rd24_2d(const char* tex, const string& idx, const string& row, const string& W, const string& H) {
    return string("x_q24(texture2D(") + tex + ",vec2((float(" + idx + ")+0.5)/" + W +
           ",(float(" + row + ")+0.5)/" + H + ")))";
}
string rd24es_2d(const char* tex, const string& idx, const string& row, const string& W, const string& H) {
    return string("x_q24(texture(") + tex + ",vec2((float(" + idx + ")+0.5)/" + W +
           ",(float(" + row + ")+0.5)/" + H + ")))";
}
string wkv_uv(const string& j, const string& row, const string& HS, const string& ROWS) {
    return "vec2((float(" + j + ")+0.5)/" + HS + ".0,(float(" + row + ")+0.5)/" + ROWS + ".0)";
}
}  // namespace

std::string rwkv_ln_stats(int dim, XFormat rf) {
    need_dim("rwkv_ln_stats", dim);
    const string D = to_string(dim), RW = to_string(x_texels(dim, rf));
    // mean/invstd accumulate in f32 registers and are stored bit-cast f32 (ES3).
    // A fixed-point mean loses precision the invstd then amplifies: the token-
    // normed embedding has std ~0.013, so a 1/4096 mean step is ~18% of a
    // normalized component.  f32 stats match the CPU's double accumulation.
    // The residual is the q16 I16_1 stream; the loop is a plain float sum.
    return rwkv_head() + kBC +
        "uniform sampler2D X;uniform float eps;"
        "void main(){float s=0.0,s2=0.0;"
        "for(int i=0;i<" + D + ";i++){"
        "float v=x_i16(texture(X,vec2((float(i)+0.5)/" + RW + ".0,0.5)).rg);s+=v;s2+=v*v;}"
        "float mean=s/float(" + D + ");"
        "float inv=inversesqrt(s2/float(" + D + ")-mean*mean+eps);"
        "if(gl_FragCoord.x<1.0)gl_FragColor=bcWr(mean);else gl_FragColor=bcWr(inv);}";
}

std::string rwkv_ln_norm(int dim, XFormat rf) {
    need_dim("rwkv_ln_norm", dim);
    const string D = to_string(dim), RW = to_string(x_texels(dim, rf));
    return rwkv_head() + kBC + kRwkvRS +
        "uniform sampler2D X,S,W;"
        "void main(){int i=int(gl_FragCoord.x);"
        "float mean=bcRd(S,vec2(0.25,0.5));"
        "float inv=bcRd(S,vec2(0.75,0.5));"
        "float x=x_i16(texture(X,vec2((float(i)+0.5)/" + RW + ".0,0.5)).rg);"
        "float w=" + rd24es_2d("W", "i", "0", D + ".0", "2.0") + "*RS;"
        "float b=" + rd24es_2d("W", "i", "1", D + ".0", "2.0") + "*RS;"
        "gl_FragColor=x_q24enc(((x-mean)*inv*w+b)*256.0);}";
}

std::string rwkv_ln_stats_p(int dim) {
    need_dim("rwkv_ln_stats_p", dim);
    const string D = to_string(dim);
    return rwkv_head() + kBC +
        "uniform sampler2D X;uniform float eps;"
        "void main(){float s=0.0,s2=0.0;"
        "for(int i=0;i<" + D + ";i++){float v=" + rd24es("X", "i", D + ".0") + "*0.00390625;s+=v;s2+=v*v;}"
        "float mean=s/float(" + D + ");"
        "float inv=inversesqrt(s2/float(" + D + ")-mean*mean+eps);"
        "if(gl_FragCoord.x<1.0)gl_FragColor=bcWr(mean);else gl_FragColor=bcWr(inv);}";
}

std::string rwkv_ln_norm_p(int dim) {
    need_dim("rwkv_ln_norm_p", dim);
    const string D = to_string(dim);
    return rwkv_head() + kBC + kRwkvRS +
        "uniform sampler2D X,S,W;"
        "void main(){int i=int(gl_FragCoord.x);"
        "float mean=bcRd(S,vec2(0.25,0.5));"
        "float inv=bcRd(S,vec2(0.75,0.5));"
        "float x=" + rd24es("X", "i", D + ".0") + "*0.00390625;"
        "float w=" + rd24es_2d("W", "i", "0", D + ".0", "2.0") + "*RS;"
        "float b=" + rd24es_2d("W", "i", "1", D + ".0", "2.0") + "*RS;"
        "gl_FragColor=x_q24enc(((x-mean)*inv*w+b)*256.0);}";
}

// q16 residual + I24_1 delta -> q16 (the CPU add_q16 two-step: the matvec output
// is read at I24 precision, then added to the q16 residual and re-rounded).  Used
// instead of the fused matvec_add, whose dot VC4 drops on the RWKV I24_1 chain.
std::string rwkv_res_add(int dim) {
    need_dim("rwkv_res_add", dim);
    const string D = to_string(dim);
    return head(XFormat::I24_1) + x_residual_glsl(XFormat::I16_1) +
        "uniform sampler2D R,D;"
        "void main(){int i=int(gl_FragCoord.x);"
        "float r=Y1(R,i," + D + ".0);"
        "float d=" + rd24("D", "i", D + ".0") + ";"
        "gl_FragColor=x_st1(r+d);}";
}

std::string rwkv_first_add(int dim) {
    need_dim("rwkv_first_add", dim);
    const string D = to_string(dim);
    // q16(x0/256 + delta): the first residual add, x0 precise (*256 I24_1).
    return rwkv_head() + poly_src() +
        "uniform sampler2D P,D;"
        "void main(){int i=int(gl_FragCoord.x);"
        "float v=" + rd24("P", "i", D + ".0") + "*0.00390625+" + rd24("D", "i", D + ".0") + ";"
        "gl_FragColor=x_st1(v);}";
}

std::string rwkv_gn_stats(int dim, int hs) {
    need_dim("rwkv_gn_stats", dim);
    const string D = to_string(dim), HS = to_string(hs), H = to_string(dim / hs);
    // One fragment per (head, row): row 0 the mean, row 1 the invstd, both
    // bit-cast f32 (the WKV output is small, so a fixed-point mean/invstd would
    // round coarsely relative to it).  eps 64e-5 is the architecture's own.
    return rwkv_head() + kBC +
        "uniform sampler2D Y;"
        "void main(){int h=int(gl_FragCoord.x);float s=0.0,s2=0.0;"
        "for(int i=0;i<" + HS + ";i++){"
        "float v=" + rd24es("Y", "h*" + HS + "+i", D + ".0") + "*0.0625;s+=v;s2+=v*v;}"
        "float mean=s/float(" + HS + ");"
        "float inv=inversesqrt(s2/float(" + HS + ")-mean*mean+64e-5);"
        "if(gl_FragCoord.y<1.0)gl_FragColor=bcWr(mean);else gl_FragColor=bcWr(inv);}";
}

std::string rwkv_gn_norm(int dim, int hs) {
    need_dim("rwkv_gn_norm", dim);
    const string D = to_string(dim), HS = to_string(hs), H = to_string(dim / hs);
    return rwkv_head() + kBC + kRwkvRS +
        "uniform sampler2D Y,S,W;"
        "void main(){int i=int(gl_FragCoord.x);int h=i/" + HS + ";"
        "float mean=bcRd(S,vec2((float(h)+0.5)/" + H + ".0,0.25));"
        "float inv=bcRd(S,vec2((float(h)+0.5)/" + H + ".0,0.75));"
        "float y=" + rd24es("Y", "i", D + ".0") + "*0.0625;"
        "float w=" + rd24es_2d("W", "i", "0", D + ".0", "2.0") + "*RS;"
        "float b=" + rd24es_2d("W", "i", "1", D + ".0", "2.0") + "*RS;"
        "gl_FragColor=x_q24enc(((y-mean)*inv*w+b)*256.0);}";
}

std::string rwkv_lerp(int dim, int which, int nrows) {
    need_dim("rwkv_lerp", dim);
    const string D = to_string(dim), NR = to_string(nrows), WH = to_string(which);
    return rwkv_head() + poly_src() + kRwkvRS +
        "uniform sampler2D XN,SH,L;"
        "void main(){int i=int(gl_FragCoord.x);"
        "float x=" + rd24("XN", "i", D + ".0") + "*0.00390625;"
        "float sh=" + rd24("SH", "i", D + ".0") + "*0.00390625;"
        "float lp=" + rd24_2d("L", "i", WH, D + ".0", NR + ".0") + "*RS;"
        "gl_FragColor=x_q24enc(x+(sh-x)*lp);}";
}

std::string rwkv_l2_stats(int dim, int hs) {
    need_dim("rwkv_l2_stats", dim);
    const string D = to_string(dim), HS = to_string(hs);
    return rwkv_head() + poly_src() + kRwkvRS +
        "uniform sampler2D K,SC;"
        "void main(){int h=int(gl_FragCoord.x);float ss=0.0;"
        "for(int i=0;i<" + HS + ";i++){int o=h*" + HS + "+i;"
        "float z=" + rd24("K", "o", D + ".0") + "*" + rd24_2d("SC", "o", "0", D + ".0", "3.0") + "*RS;ss+=z*z;}"
        "gl_FragColor=x_q24enc(sqrt(ss));}";
}

std::string rwkv_l2_norm(int dim, int hs) {
    need_dim("rwkv_l2_norm", dim);
    const string D = to_string(dim), HS = to_string(hs), H = to_string(dim / hs);
    return rwkv_head() + poly_src() + kRwkvRS +
        "uniform sampler2D K,SC,N;"
        "void main(){int i=int(gl_FragCoord.x);int h=i/" + HS + ";"
        "float z=" + rd24("K", "i", D + ".0") + "*" + rd24_2d("SC", "i", "0", D + ".0", "3.0") + "*RS;"
        "float nrm=x_q24(texture2D(N,vec2((float(h)+0.5)/" + H + ".0,0.5)));"
        "gl_FragColor=x_q24enc((z/max(nrm,1e-12))*16.0);}";
}

std::string rwkv_keydelta(int dim) {
    need_dim("rwkv_keydelta", dim);
    const string D = to_string(dim);
    return rwkv_head() + poly_src() + kRwkvRS +
        "uniform sampler2D K,A,SC;"
        "void main(){int i=int(gl_FragCoord.x);"
        "float k=" + rd24("K", "i", D + ".0") + ";"
        "float a=" + rd24("A", "i", D + ".0") + "*0.0625;"
        "float ka=" + rd24_2d("SC", "i", "1", D + ".0", "3.0") + "*RS;"
        "gl_FragColor=x_q24enc(k*(1.0+(a-1.0)*ka));}";
}

std::string rwkv_tanh(int dim) {
    need_dim("rwkv_tanh", dim);
    const string D = to_string(dim);
    // Overflow-safe: exp(-2|x|) in (0,1], the decay/gate logits reach +-80.
    return rwkv_head() + poly_src() +
        "uniform sampler2D X;"
        "float th(float x){float a=abs(x);float e=exp(-2.0*a);float t=(1.0-e)/(1.0+e);"
        "return x<0.0?-t:t;}"
        "void main(){int i=int(gl_FragCoord.x);"
        "gl_FragColor=x_q24enc(th(" + rd24("X", "i", D + ".0") + "));}";
}

std::string rwkv_sigmoid(int dim, bool has_bias, int oscale) {
    need_dim("rwkv_sigmoid", dim);
    const string D = to_string(dim), OS = to_string(oscale);
    const string bias = has_bias ? ("z+=" + rd24("B", "i", D + ".0") + "*RS;") : "";
    return rwkv_head() + (has_bias ? kRwkvRS : "") +
        "uniform sampler2D X;" + (has_bias ? "uniform sampler2D B;" : "") +
        "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}return 1.0/(1.0+" + EXP("-z") + ");}"
        "void main(){int i=int(gl_FragCoord.x);float z=" + rd24("X", "i", D + ".0") + ";" + bias +
        "gl_FragColor=x_q24enc(sg(z)*" + OS + ".0);}";
}

std::string rwkv_decay(int dim) {
    need_dim("rwkv_decay", dim);
    const string D = to_string(dim);
    // w = exp(-sigmoid(u+w0)/sqrt(e)) in (0.545,1]; store (1-w)*256 so the I24
    // 1/256 texel step becomes 1/65536 in w (W-1).  0.60653... = 1/sqrt(e).
    return rwkv_head() + poly_src() + kRwkvRS +
        "uniform sampler2D X,B;"
        "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}return 1.0/(1.0+" + EXP("-z") + ");}"
        "void main(){int i=int(gl_FragCoord.x);"
        "float u=" + rd24("X", "i", D + ".0") + ";"
        "float w0=" + rd24("B", "i", D + ".0") + "*RS;"
        "float w=exp(-sg(u+w0)*0.60653065971263342);"
        "gl_FragColor=x_q24enc((1.0-w)*256.0);}";
}

std::string rwkv_vres(int dim) {
    need_dim("rwkv_vres", dim);
    const string D = to_string(dim);
    return rwkv_head() + poly_src() + kRwkvRS +
        "uniform sampler2D V,VF,U,B;"
        "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}return 1.0/(1.0+" + EXP("-z") + ");}"
        "void main(){int i=int(gl_FragCoord.x);"
        "float v=" + rd24("V", "i", D + ".0") + ";"
        "float vf=" + rd24("VF", "i", D + ".0") + ";"
        "float u=" + rd24("U", "i", D + ".0") + ";"
        "float v0=" + rd24("B", "i", D + ".0") + "*RS;"
        "gl_FragColor=x_q24enc(v+(vf-v)*sg(u+v0));}";
}

std::string rwkv_mul(int dim, int adiv) {
    need_dim("rwkv_mul", dim);
    const string D = to_string(dim);
    const string AS = adiv == 256 ? "*0.00390625" : "";
    return rwkv_head() + poly_src() +
        "uniform sampler2D A,B;"
        "void main(){int i=int(gl_FragCoord.x);"
        "gl_FragColor=x_q24enc(" + rd24("A", "i", D + ".0") + AS + "*" + rd24("B", "i", D + ".0") + ");}";
}

std::string rwkv_rk_reduce(int dim, int hs) {
    need_dim("rwkv_rk_reduce", dim);
    const string D = to_string(dim), HS = to_string(hs);
    return rwkv_head() + poly_src() + kRwkvRS +
        "uniform sampler2D K,R,SC;"
        "void main(){int h=int(gl_FragCoord.x);float acc=0.0;"
        "for(int i=0;i<" + HS + ";i++){int o=h*" + HS + "+i;"
        "acc+=" + rd24("K", "o", D + ".0") + "*" + rd24("R", "o", D + ".0") + "*"
        + rd24_2d("SC", "o", "2", D + ".0", "3.0") + "*RS;}"
        "gl_FragColor=x_q24enc(acc);}";
}

std::string rwkv_rk_add(int dim, int hs) {
    need_dim("rwkv_rk_add", dim);
    const string D = to_string(dim), HS = to_string(hs), H = to_string(dim / hs);
    return rwkv_head() + poly_src() +
        "uniform sampler2D Y,V,RK;"
        "void main(){int i=int(gl_FragCoord.x);int h=i/" + HS + ";"
        "float y=" + rd24("Y", "i", D + ".0") + "*0.00390625;"
        "float v=" + rd24("V", "i", D + ".0") + ";"
        "float rk=x_q24(texture2D(RK,vec2((float(h)+0.5)/" + H + ".0,0.5)));"
        "gl_FragColor=x_q24enc((y+v*rk)*256.0);}";
}

// Fused O16+O17: (gn(y) + v * rk) * g in one draw, eliminating the separate
// rwkv_mul pass (12 draws/token on 0.1B) and one I24_1 round-trip.
std::string rwkv_rk_add_gate(int dim, int hs) {
    need_dim("rwkv_rk_add_gate", dim);
    const string D = to_string(dim), HS = to_string(hs), H = to_string(dim / hs);
    return rwkv_head() + poly_src() +
        "uniform sampler2D Y,V,RK,G;"
        "void main(){int i=int(gl_FragCoord.x);int h=i/" + HS + ";"
        "float y=" + rd24("Y", "i", D + ".0") + "*0.00390625;"
        "float v=" + rd24("V", "i", D + ".0") + ";"
        "float rk=x_q24(texture2D(RK,vec2((float(h)+0.5)/" + H + ".0,0.5)));"
        "float g=" + rd24("G", "i", D + ".0") + ";"
        "gl_FragColor=x_q24enc((y+v*rk)*g);}";
}

// WKV7 state layout: one RGBA8 texture per layer buffer, hs texels wide (the
// column j) and heads*hs rows tall (row = h*hs + i).  Each texel holds the four
// bytes of an IEEE-754 f32 S[h][i][j] (bit-cast, NOT a fixed-point encode), so
// the recurrence runs in exact f32 like the CPU reference -- the S-1 fixed-point
// grid cost (+0.154 nats) disappears.  These kernels are native ESSL 3.00: the
// link layer upgrades them when it sees uintBitsToFloat (gpu_prog.cpp), which
// needs the MESA ES3 override that RWKV_GPU requests (gpu_gl.cpp).  floatBitsToUint
// / uintBitsToFloat are measured ok on VC4 Mesa 300 es (docs/vc4-glsl-costs.md
// section 5).  sa/update/out are the three passes; the loop bounds are the
// literal head_size so Mesa unrolls them (no rolled-loop conditional hazard).


std::string rwkv_wkv_sa(int heads, int hs) {
    const string HS = to_string(hs), ROWS = to_string(heads * hs), D = ROWS;
    // sa_i = -<S[i], kk>, exact f32, one fragment per (head, row).  kk is *16.
    return rwkv_head() + kBC +
        "uniform sampler2D ST,KK;"
        "void main(){int row=int(gl_FragCoord.x);int h=row/" + HS + ";"
        "float sa=0.0;"
        "for(int j=0;j<" + HS + ";j++){"
        "float S=bcRd(ST," + wkv_uv("j", "row", HS, ROWS) + ");"
        "sa-=S*" + rd24es("KK", "h*" + HS + "+j", D + ".0") + "*0.0625;}"
        "gl_FragColor=bcWr(sa);}";
}

std::string rwkv_wkv_update(int heads, int hs) {
    const string HS = to_string(hs), ROWS = to_string(heads * hs), D = ROWS;
    // One fragment per state element (j, row), exact f32:
    //   S_new = S_old*w + v_i*k_j + sa_i*(kk_j*a_j)
    // Seven samplers: state, sa, decay, v, k, kk, a (no scale textures -- the
    // bit-cast f32 carries its own exponent).  w = 1 - decay/256, kk is *16.
    return rwkv_head() + kBC +
        "uniform sampler2D ST,SA,DC,V,K,KK,A;"
        "void main(){int j=int(gl_FragCoord.x);int row=int(gl_FragCoord.y);"
        "int h=row/" + HS + ";int i=row-h*" + HS + ";"
        "float S=bcRd(ST," + wkv_uv("j", "row", HS, ROWS) + ");"
        "float sa=bcRd(SA,vec2((float(row)+0.5)/" + ROWS + ".0,0.5));"
        "float w=1.0-" + rd24es("DC", "h*" + HS + "+j", D + ".0") + "*0.00390625;"
        "float v=" + rd24es("V", "h*" + HS + "+i", D + ".0") + ";"
        "float k=" + rd24es("K", "h*" + HS + "+j", D + ".0") + ";"
        "float kk=" + rd24es("KK", "h*" + HS + "+j", D + ".0") + "*0.0625;"
        "float a=" + rd24es("A", "h*" + HS + "+j", D + ".0") + "*0.0625;"
        "gl_FragColor=bcWr(S*w+v*k+sa*(kk*a));}";
}

std::string rwkv_wkv_out(int heads, int hs) {
    const string HS = to_string(hs), ROWS = to_string(heads * hs), D = ROWS;
    // out_i = <S_new[i], r>, exact f32 dot, stored *16 for the group norm.
    return rwkv_head() + kBC +
        "uniform sampler2D ST,R;"
        "void main(){int row=int(gl_FragCoord.x);int h=row/" + HS + ";"
        "float acc=0.0;"
        "for(int j=0;j<" + HS + ";j++){"
        "float S=bcRd(ST," + wkv_uv("j", "row", HS, ROWS) + ");"
        "acc+=S*" + rd24es("R", "h*" + HS + "+j", D + ".0") + ";}"
        "gl_FragColor=x_q24enc(acc*16.0);}";
}

// H=2 interleaved INT8 matvec for RWKV-7 decode: renders an even-row matrix
// into a (rows/2) x 2 target with r = int(gl_FragCoord.x)*2 + int(gl_FragCoord.y).
// Every VC4 2x2 pixel quad computes 4 consecutive rows (2x, 2x+1, 2x+2, 2x+3),
// filling 100% of quad lanes instead of 50% on H=1 targets and cutting quad
// count in half.  Coordinates are hoisted and the 5 texture fetches per 4-col
// step are issued back-to-back before x_q24raw decoding so VC4's TMU pipelines
// them without serializing.  x_h2 reads an H=2 I24_1 input; otherwise uniform
// `xy` selects the row of X (0.5 for 1-row inputs, (k+0.5)/6.0 for lerp6).
// act: 0=none, 1=sqrelu, 2=tanh, 3=sigmoid (exact q16-clamped pre-act rounding).
std::string rwkv_q8_h2(int rows, int cols, bool wrow, bool x_h2, int act) {
    need_shape("rwkv_q8_h2", rows, cols, 4);
    if (rows % 2 != 0) {
        fprintf(stderr, "shader rwkv_q8_h2: rows=%d must be even\n", rows);
        exit(2);
    }
    const string ROWS = to_string(rows), COLS = to_string(cols);
    const string COLS4 = to_string(cols / 4), COLS2 = to_string(cols / 2);
    const string SC = wrow ? "wsr(r)" : "ws";
    string s = head(XFormat::I24_1) + x_proj_glsl(XFormat::I24_1) +
        (act >= 2 ? poly_src() : string()) +
        "uniform sampler2D W,X;uniform float ws;" +
        (x_h2 ? string() : string("uniform float xy;")) +
        (wrow ? wrow_scale(rows, "WS", "wsr", "ws") : string());
    if (act == 2) {
        s += "float th(float x){float a=abs(x);float e=exp(-2.0*a);float t=(1.0-e)/(1.0+e);"
             "return x<0.0?-t:t;}";
    } else if (act == 3) {
        s += "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}"
             "return 1.0/(1.0+" + EXP("-z") + ");}";
    }
    s += "void main(){int r=int(gl_FragCoord.x)*2+int(gl_FragCoord.y);"
         "float vr=(float(r)+0.5)/float(" + ROWS + ");"
         "float iw=1.0/float(" + COLS4 + ");float wq=0.5*iw;";
    if (x_h2) {
        s += "float ix=1.0/float(" + COLS2 + ");float ix2=2.0*ix;float xq=0.5*ix;"
             "float s=0.0;"
             "for(int q=0;q<" + COLS4 + ";q++){"
             "vec4 c=texture2D(W,vec2(wq,vr));"
             "vec4 t0=texture2D(X,vec2(xq,0.25));"
             "vec4 t1=texture2D(X,vec2(xq,0.75));"
             "vec4 t2=texture2D(X,vec2(xq+ix,0.25));"
             "vec4 t3=texture2D(X,vec2(xq+ix,0.75));"
             "vec4 w=c*255.0-128.0;"
             "s+=w.x*x_q24raw(t0)+w.y*x_q24raw(t1)+w.z*x_q24raw(t2)+w.w*x_q24raw(t3);"
             "wq+=iw;xq+=ix2;}";
    } else {
        s += "float ix=1.0/float(" + COLS + ");float ix2=2.0*ix;float ix3=3.0*ix;float ix4=4.0*ix;"
             "float xq=0.5*ix;"
             "float s=0.0;"
             "for(int q=0;q<" + COLS4 + ";q++){"
             "vec4 c=texture2D(W,vec2(wq,vr));"
             "vec4 t0=texture2D(X,vec2(xq,xy));"
             "vec4 t1=texture2D(X,vec2(xq+ix,xy));"
             "vec4 t2=texture2D(X,vec2(xq+ix2,xy));"
             "vec4 t3=texture2D(X,vec2(xq+ix3,xy));"
             "vec4 w=c*255.0-128.0;"
             "s+=w.x*x_q24raw(t0)+w.y*x_q24raw(t1)+w.z*x_q24raw(t2)+w.w*x_q24raw(t3);"
             "wq+=iw;xq+=ix4;}";
    }
    if (act == 1) {
        s += "float v=clamp(floor(s*" + SC + "+0.5),-32768.0,32767.0)*0.00390625;"
             "float rv=max(v,0.0);gl_FragColor=x_q24enc(rv*rv);}";
    } else if (act == 2) {
        s += "float v=clamp(floor(s*" + SC + "+0.5),-32768.0,32767.0)*0.00390625;"
             "gl_FragColor=x_q24enc(th(v));}";
    } else if (act == 3) {
        s += "float v=clamp(floor(s*" + SC + "+0.5),-32768.0,32767.0)*0.00390625;"
             "gl_FragColor=x_q24enc(sg(v));}";
    } else {
        s += "gl_FragColor=x_projenc(s*" + SC + ");}";
    }
    return s;
}

std::string rwkv_lerp6(int dim) {
    need_dim("rwkv_lerp6", dim);
    const string D = to_string(dim);
    return rwkv_head() + poly_src() + kRwkvRS +
        "uniform sampler2D XN,SH,L;"
        "void main(){int i=int(gl_FragCoord.x);int row=int(gl_FragCoord.y);"
        "float x=" + rd24("XN", "i", D + ".0") + "*0.00390625;"
        "float sh=" + rd24("SH", "i", D + ".0") + "*0.00390625;"
        "float lp=" + rd24_2d("L", "i", "row", D + ".0", "6.0") + "*RS;"
        "gl_FragColor=x_q24enc(x+(sh-x)*lp);}";
}

std::string rwkv_decay_h2(int dim) {
    need_dim("rwkv_decay_h2", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2);
    return rwkv_head() + poly_src() + kRwkvRS +
        "uniform sampler2D X,B;"
        "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}return 1.0/(1.0+" + EXP("-z") + ");}"
        "void main(){int i=int(gl_FragCoord.x);int x=i/2;float y=(i-x*2==0)?0.25:0.75;"
        "float u=x_q24(texture2D(X,vec2((float(x)+0.5)/float(" + D2 + "),y)));"
        "float w0=" + rd24("B", "i", D + ".0") + "*RS;"
        "float w=exp(-sg(u+w0)*0.60653065971263342);"
        "gl_FragColor=x_q24enc((1.0-w)*256.0);}";
}

std::string rwkv_vres_h2(int dim) {
    need_dim("rwkv_vres_h2", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2);
    return rwkv_head() + poly_src() + kRwkvRS +
        "uniform sampler2D V,VF,U,B;"
        "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}return 1.0/(1.0+" + EXP("-z") + ");}"
        "void main(){int i=int(gl_FragCoord.x);int x=i/2;float y=(i-x*2==0)?0.25:0.75;"
        "float v=" + rd24("V", "i", D + ".0") + ";"
        "float vf=" + rd24("VF", "i", D + ".0") + ";"
        "float u=x_q24(texture2D(U,vec2((float(x)+0.5)/float(" + D2 + "),y)));"
        "float v0=" + rd24("B", "i", D + ".0") + "*RS;"
        "gl_FragColor=x_q24enc(v+(vf-v)*sg(u+v0));}";
}

std::string rwkv_sigmoid_h2(int dim, bool has_bias, int oscale) {
    need_dim("rwkv_sigmoid_h2", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2), OS = to_string(oscale);
    const string bias = has_bias ? ("z+=" + rd24("B", "i", D + ".0") + "*RS;") : "";
    return rwkv_head() + (has_bias ? kRwkvRS : "") +
        "uniform sampler2D X;" + (has_bias ? "uniform sampler2D B;" : "") +
        "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}return 1.0/(1.0+" + EXP("-z") + ");}"
        "void main(){int i=int(gl_FragCoord.x);int x=i/2;float y=(i-x*2==0)?0.25:0.75;"
        "float z=x_q24(texture2D(X,vec2((float(x)+0.5)/float(" + D2 + "),y)));" + bias +
        "gl_FragColor=x_q24enc(sg(z)*" + OS + ".0);}";
}

std::string rwkv_rk_add_gate_h2(int dim, int hs) {
    need_dim("rwkv_rk_add_gate_h2", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2), HS = to_string(hs), H = to_string(dim / hs);
    return rwkv_head() + poly_src() +
        "uniform sampler2D Y,V,RK,G;"
        "void main(){int i=int(gl_FragCoord.x);int h=i/" + HS + ";int x=i/2;float gy=(i-x*2==0)?0.25:0.75;"
        "float y=" + rd24("Y", "i", D + ".0") + "*0.00390625;"
        "float v=" + rd24("V", "i", D + ".0") + ";"
        "float rk=x_q24(texture2D(RK,vec2((float(h)+0.5)/" + H + ".0,0.5)));"
        "float g=x_q24(texture2D(G,vec2((float(x)+0.5)/float(" + D2 + "),gy)));"
        "gl_FragColor=x_q24enc((y+v*rk)*g);}";
}

std::string rwkv_h2_to_h1(int dim) {
    need_dim("rwkv_h2_to_h1", dim);
    const string D2 = to_string(dim / 2);
    return "precision highp float;uniform sampler2D A;"
        "void main(){int i=int(gl_FragCoord.x);int x=i/2;"
        "float y=(i-x*2==0)?0.25:0.75;"
        "gl_FragColor=texture2D(A,vec2((float(x)+0.5)/float(" + D2 + "),y));}";
}

std::string rwkv_first_add_h2(int dim) {
    need_dim("rwkv_first_add_h2", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2);
    return rwkv_head() + poly_src() +
        "uniform sampler2D P,D;"
        "void main(){int i=int(gl_FragCoord.x);int x=i/2;"
        "float y=(i-x*2==0)?0.25:0.75;"
        "float p=" + rd24("P", "i", D + ".0") + "*0.00390625;"
        "float d=x_q24(texture2D(D,vec2((float(x)+0.5)/float(" + D2 + "),y)));"
        "gl_FragColor=x_st1(p+d);}";
}

std::string rwkv_res_add_h2(int dim) {
    need_dim("rwkv_res_add_h2", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2);
    return head(XFormat::I24_1) + x_residual_glsl(XFormat::I16_1) +
        "uniform sampler2D R,D;"
        "void main(){int i=int(gl_FragCoord.x);int x=i/2;"
        "float y=(i-x*2==0)?0.25:0.75;"
        "float r=Y1(R,i," + D + ".0);"
        "float d=x_q24(texture2D(D,vec2((float(x)+0.5)/float(" + D2 + "),y)));"
        "gl_FragColor=x_st1(r+d);}";
}

// Combined two-chunk channel-mix residual add from H=2 value projections:
// matches rwkv_res_add(rwkv_res_add(R, A), B) with exact two-step q16 rounding.
std::string rwkv_res_add2_h2(int dim) {
    need_dim("rwkv_res_add2_h2", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2);
    return head(XFormat::I24_1) + x_residual_glsl(XFormat::I16_1) +
        "uniform sampler2D R,A,B;"
        "void main(){int i=int(gl_FragCoord.x);int x=i/2;"
        "float y=(i-x*2==0)?0.25:0.75;"
        "vec2 uv=vec2((float(x)+0.5)/float(" + D2 + "),y);"
        "float r=Y1(R,i," + D + ".0);"
        "float a=x_q24(texture2D(A,uv));"
        "float b=x_q24(texture2D(B,uv));"
        "float m=clamp(floor((r+a)*256.0+0.5),-32768.0,32767.0)*0.00390625;"
        "gl_FragColor=x_st1(m+b);}";
}

// H=2 paired-row q8 logits kernel for I24_1 activations: each fragment computes
// 2 consecutive rows (packed as q16 pair RG=r0, BA=r1) into a ceil(rows/4) x 2
// tile strip so VC4 2x2 quads compute 8 rows at 100% lane occupancy while
// sharing the X4Q fetch across both rows (2x fewer TMU quads than H=1).
// Matches Q8PairLogits's minimal live-register loop body (no hoisted xq/ix
// steppers) so Mesa VC4 compiles it with zero TMU register spills.
std::string rwkv_q8_pair_h2(int rows, int cols, bool wrow) {
    need_shape("rwkv_q8_pair_h2", rows, cols, 4);
    const string ROWS = to_string(rows), COLS = to_string(cols);
    const string COLS4 = to_string(cols / 4), LAST = to_string(rows - 1);
    const string SC0 = wrow ? "sc.x" : "ws";
    const string SC1 = wrow ? "sc.y" : "ws";
    return head(XFormat::I24_1) +
        "uniform sampler2D W,X;uniform float ws;" +
        (wrow ? wrow_scale(rows, "WS", "wsr", "ws") : string()) +
        "void main(){"
        "int fy=int(gl_FragCoord.y)-2*int(floor(gl_FragCoord.y*0.5));"
        "int t=int(gl_FragCoord.x)*2+fy;"
        "int r0=min(2*t," + LAST + ");int r1=min(r0+1," + LAST + ");" +
        (wrow ? "vec2 sc=wsr2(r0);" : string()) +
        "float s0=0.0,s1=0.0;"
        "for(int q=0;q<" + COLS4 + ";q++){"
        "vec4 x=X4Q(X,q*4," + COLS + ".0);"
        "vec4 c=texture2D(W,vec2((float(q)+0.5)/float(" + COLS4 + "),(float(r0)+0.5)/float(" + ROWS + ")));"
        "vec4 w=c*255.0-128.0;"
        "s0+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;"
        "c=texture2D(W,vec2((float(q)+0.5)/float(" + COLS4 + "),(float(r1)+0.5)/float(" + ROWS + ")));"
        "w=c*255.0-128.0;"
        "s1+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;}"
        "gl_FragColor=x_st2q(s0*" + SC0 + ",s1*" + SC1 + ");}";
}

// H=2 paired-row batch matvec for RWKV-7 prefill: x_q8_batch with two output
// rows a fragment, so the four X fetches of a step serve both rows (3 TMU
// fetches a row instead of 5) and the fragment count halves.  The batch row is
// gl_FragCoord.y / 2 and the row parity its low bit, so the target is the same
// ceil(rows/4) x 2 strip rwkv_q8_pair_h2 renders into and a VC4 2x2 quad
// computes 8 rows at full lane occupancy.  `xh`/`xw` stay the staging texture's
// own dimensions, as in the H=1 batch kernel.
//
// Bit-exact against x_q8_batch, not merely close: x_projenc stores
// clamp(floor(q+0.5),-32768,32767) in a 24-bit container and x_st2q stores the
// same integer in 16 bits, so both read back as the same q16 value over 256.
std::string rwkv_q8_batch_h2(int rows, int cols, bool wrow) {
    need_shape("rwkv_q8_batch_h2", rows, cols, 4);
    if (rows % 2 != 0) {
        fprintf(stderr, "shader rwkv_q8_batch_h2: rows=%d must be even\n", rows);
        exit(2);
    }
    const string ROWS = to_string(rows), COLS = to_string(cols);
    const string COLS4 = to_string(cols / 4);
    const string SC0 = wrow ? "sc.x" : "ws";
    const string SC1 = wrow ? "sc.y" : "ws";
    return head(XFormat::I24_1) +
        "uniform sampler2D W,X;uniform float ws;uniform float xh;uniform float xw;" +
        (wrow ? wrow_scale(rows, "WS", "wsr", "ws") : string()) +
        "void main(){"
        "int y=int(gl_FragCoord.y);int b=y/2;int fy=y-2*b;"
        "int t=int(gl_FragCoord.x)*2+fy;"
        "int r0=2*t;int r1=r0+1;"
        "float ay=(float(b)+0.5)/xh;" +
        (wrow ? "vec2 sc=wsr2(r0);" : string()) +
        "float s0=0.0,s1=0.0;"
        "for(int q=0;q<" + COLS4 + ";q++){"
        "vec4 x=vec4(x_q24raw(texture2D(X,vec2((float(q*4)+0.5)/xw,ay))),"
        "x_q24raw(texture2D(X,vec2((float(q*4+1)+0.5)/xw,ay))),"
        "x_q24raw(texture2D(X,vec2((float(q*4+2)+0.5)/xw,ay))),"
        "x_q24raw(texture2D(X,vec2((float(q*4+3)+0.5)/xw,ay))));"
        "vec4 c=texture2D(W,vec2((float(q)+0.5)/float(" + COLS4 + "),(float(r0)+0.5)/float(" + ROWS + ")));"
        "vec4 w=c*255.0-128.0;"
        "s0+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;"
        "c=texture2D(W,vec2((float(q)+0.5)/float(" + COLS4 + "),(float(r1)+0.5)/float(" + ROWS + ")));"
        "w=c*255.0-128.0;"
        "s1+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;}"
        "gl_FragColor=x_st2q(s0*" + SC0 + ",s1*" + SC1 + ");}";
}
