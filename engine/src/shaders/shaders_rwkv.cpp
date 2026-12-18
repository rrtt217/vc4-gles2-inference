#include "shaders_internal.h"
#include "shaders/shaders.h"

#include <string>

using std::string;
using std::to_string;

// ---- RWKV-7 (Goose) GPU layer loop (P6 / F32 precision upgrade) --------------
// See shaders.h for the format plan.  Every elementwise tensor, residual,
// constant vector, token-shift row, and WKV state travels as bit-cast IEEE-754
// float32 in RGBA8 (XFormat::F32, native ESSL 3.00 via link_program's es3ify).
// Only the logits head (rwkv_q8_pair_h2) packs 2 output rows per texel via
// x_st2 (I16_2) so VC4's single color attachment halves draws and glReadPixels
// bandwidth; rwkv_q8_batch_h2 uses H=2 interleaved x_f32enc (1 row/texel) so
// batched prefill matches serial F32 bit-for-bit.
namespace {
string rwkv_head() {
    return frag_prec() + x_codec_glsl(XFormat::F32);
}
string rdf32(const char* tex, const string& idx, const string& W) {
    return string("x_f32(texture2D(") + tex + ",vec2((float(" + idx + ")+0.5)/" + W + ",0.5)))";
}
string rdf32_h2(const char* tex, const string& idx, const string& W2) {
    return string("x_f32(texture2D(") + tex + ",vec2((float((" + idx + ")/2)+0.5)/" + W2 +
           ",(((" + idx + ")-(((" + idx + ")/2)*2))==0)?0.25:0.75)))";
}
string rdf32_2d(const char* tex, const string& idx, const string& row, const string& W, const string& H) {
    return string("x_f32(texture2D(") + tex + ",vec2((float(" + idx + ")+0.5)/" + W +
           ",(float(" + row + ")+0.5)/" + H + ")))";
}
string wkv_uv(const string& j, const string& row, const string& HS, const string& ROWS) {
    return "vec2((float(" + j + ")+0.5)/" + HS + ".0,(float(" + row + ")+0.5)/" + ROWS + ".0)";
}
}  // namespace

std::string rwkv_ln_stats(int dim, XFormat rf, bool x_h2) {
    need_dim("rwkv_ln_stats", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2), RW = to_string(x_texels(dim, rf));
    const string rdx = (x_h2 && rf == XFormat::F32) ? rdf32_h2("X", "i", D2 + ".0")
                                                     : ("Y1(X,i," + RW + ".0)");
    return (rf == XFormat::F32 ? rwkv_head() : head(rf) + x_codec_glsl(XFormat::F32)) +
        (x_h2 && rf == XFormat::F32 ? string() : x_residual_glsl(rf)) +
        "uniform sampler2D X;uniform float eps;"
        "void main(){float s=0.0,s2=0.0;"
        "for(int i=0;i<" + D + ";i++){"
        "float v=" + rdx + ";s+=v;s2+=v*v;}"
        "float mean=s/float(" + D + ");"
        "float inv=inversesqrt(s2/float(" + D + ")-mean*mean+eps);"
        "if(gl_FragCoord.x<1.0)gl_FragColor=x_f32enc(mean);else gl_FragColor=x_f32enc(inv);}";
}

std::string rwkv_ln_norm(int dim, XFormat rf, bool x_h2) {
    need_dim("rwkv_ln_norm", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2), RW = to_string(x_texels(dim, rf));
    const string rdx = (x_h2 && rf == XFormat::F32) ? rdf32_h2("X", "i", D2 + ".0")
                                                     : ("Y1(X,i," + RW + ".0)");
    return (rf == XFormat::F32 ? rwkv_head() : head(rf) + x_codec_glsl(XFormat::F32)) +
        (x_h2 && rf == XFormat::F32 ? string() : x_residual_glsl(rf)) +
        "uniform sampler2D X,S,W;"
        "void main(){int i=int(gl_FragCoord.x);"
        "float mean=x_f32(texture2D(S,vec2(0.25,0.5)));"
        "float inv=x_f32(texture2D(S,vec2(0.75,0.5)));"
        "float x=" + rdx + ";"
        "float w=" + rdf32_2d("W", "i", "0", D + ".0", "2.0") + ";"
        "float b=" + rdf32_2d("W", "i", "1", D + ".0", "2.0") + ";"
        "gl_FragColor=x_f32enc((x-mean)*inv*w+b);}";
}

std::string rwkv_res_add(int dim) {
    need_dim("rwkv_res_add", dim);
    const string D = to_string(dim);
    return rwkv_head() +
        "uniform sampler2D R,D;"
        "void main(){int i=int(gl_FragCoord.x);"
        "float r=" + rdf32("R", "i", D + ".0") + ";"
        "float d=" + rdf32("D", "i", D + ".0") + ";"
        "gl_FragColor=x_f32enc(r+d);}";
}

std::string rwkv_gn_stats(int dim, int hs) {
    need_dim("rwkv_gn_stats", dim);
    const string D = to_string(dim), HS = to_string(hs), H = to_string(dim / hs);
    // One fragment per (head, row): row 0 the mean, row 1 the invstd, both
    // bit-cast f32.  eps 64e-5 is the architecture's own.
    return rwkv_head() +
        "uniform sampler2D Y;"
        "void main(){int h=int(gl_FragCoord.x);float s=0.0,s2=0.0;"
        "for(int i=0;i<" + HS + ";i++){"
        "float v=" + rdf32("Y", "h*" + HS + "+i", D + ".0") + ";s+=v;s2+=v*v;}"
        "float mean=s/float(" + HS + ");"
        "float inv=inversesqrt(s2/float(" + HS + ")-mean*mean+64e-5);"
        "if(gl_FragCoord.y<1.0)gl_FragColor=x_f32enc(mean);else gl_FragColor=x_f32enc(inv);}";
}

std::string rwkv_gn_norm(int dim, int hs) {
    need_dim("rwkv_gn_norm", dim);
    const string D = to_string(dim), HS = to_string(hs), H = to_string(dim / hs);
    return rwkv_head() +
        "uniform sampler2D Y,S,W;"
        "void main(){int i=int(gl_FragCoord.x);int h=i/" + HS + ";"
        "float mean=x_f32(texture2D(S,vec2((float(h)+0.5)/" + H + ".0,0.25)));"
        "float inv=x_f32(texture2D(S,vec2((float(h)+0.5)/" + H + ".0,0.75)));"
        "float y=" + rdf32("Y", "i", D + ".0") + ";"
        "float w=" + rdf32_2d("W", "i", "0", D + ".0", "2.0") + ";"
        "float b=" + rdf32_2d("W", "i", "1", D + ".0", "2.0") + ";"
        "gl_FragColor=x_f32enc((y-mean)*inv*w+b);}";
}

std::string rwkv_lerp(int dim, int which, int nrows) {
    need_dim("rwkv_lerp", dim);
    const string D = to_string(dim), NR = to_string(nrows), WH = to_string(which);
    return rwkv_head() +
        "uniform sampler2D XN,SH,L;"
        "void main(){int i=int(gl_FragCoord.x);"
        "float x=" + rdf32("XN", "i", D + ".0") + ";"
        "float sh=" + rdf32("SH", "i", D + ".0") + ";"
        "float lp=" + rdf32_2d("L", "i", WH, D + ".0", NR + ".0") + ";"
        "gl_FragColor=x_f32enc(x+(sh-x)*lp);}";
}

std::string rwkv_l2_stats(int dim, int hs, bool k_h2) {
    need_dim("rwkv_l2_stats", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2), HS = to_string(hs);
    const string rdk = k_h2 ? rdf32_h2("K", "o", D2 + ".0") : rdf32("K", "o", D + ".0");
    return rwkv_head() +
        "uniform sampler2D K,SC;"
        "void main(){int h=int(gl_FragCoord.x);float ss=0.0;"
        "for(int i=0;i<" + HS + ";i++){int o=h*" + HS + "+i;"
        "float z=" + rdk + "*" + rdf32_2d("SC", "o", "0", D + ".0", "3.0") + ";ss+=z*z;}"
        "gl_FragColor=x_f32enc(sqrt(ss));}";
}

std::string rwkv_l2_norm(int dim, int hs, bool k_h2) {
    need_dim("rwkv_l2_norm", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2), HS = to_string(hs), H = to_string(dim / hs);
    const string rdk = k_h2 ? rdf32_h2("K", "i", D2 + ".0") : rdf32("K", "i", D + ".0");
    return rwkv_head() +
        "uniform sampler2D K,SC,N;"
        "void main(){int i=int(gl_FragCoord.x);int h=i/" + HS + ";"
        "float z=" + rdk + "*" + rdf32_2d("SC", "i", "0", D + ".0", "3.0") + ";"
        "float nrm=x_f32(texture2D(N,vec2((float(h)+0.5)/" + H + ".0,0.5)));"
        "gl_FragColor=x_f32enc(z/max(nrm,1e-12));}";
}

std::string rwkv_keydelta(int dim, bool k_h2, bool a_h2) {
    need_dim("rwkv_keydelta", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2);
    const string rdk = k_h2 ? rdf32_h2("K", "i", D2 + ".0") : rdf32("K", "i", D + ".0");
    const string rda = a_h2 ? rdf32_h2("A", "i", D2 + ".0") : rdf32("A", "i", D + ".0");
    return rwkv_head() +
        "uniform sampler2D K,A,SC;"
        "void main(){int i=int(gl_FragCoord.x);"
        "float k=" + rdk + ";"
        "float a=" + rda + ";"
        "float ka=" + rdf32_2d("SC", "i", "1", D + ".0", "3.0") + ";"
        "gl_FragColor=x_f32enc(k*(1.0+(a-1.0)*ka));}";
}

std::string rwkv_tanh(int dim) {
    need_dim("rwkv_tanh", dim);
    const string D = to_string(dim);
    // Overflow-safe: exp(-2|x|) in (0,1], the decay/gate logits reach +-80.
    return rwkv_head() +
        "uniform sampler2D X;"
        "float th(float x){float a=abs(x);float e=exp(-2.0*a);float t=(1.0-e)/(1.0+e);"
        "return x<0.0?-t:t;}"
        "void main(){int i=int(gl_FragCoord.x);"
        "gl_FragColor=x_f32enc(th(" + rdf32("X", "i", D + ".0") + "));}";
}

std::string rwkv_sigmoid(int dim, bool has_bias, int oscale) {
    need_dim("rwkv_sigmoid", dim);
    const string D = to_string(dim);
    const string bias = has_bias ? ("z+=" + rdf32("B", "i", D + ".0") + ";") : "";
    const string mul = oscale != 1 ? ("*" + to_string(oscale) + ".0") : "";
    return rwkv_head() + poly_src() +
        "uniform sampler2D X;" + (has_bias ? "uniform sampler2D B;" : "") +
        "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}return 1.0/(1.0+" + EXP("-z") + ");}"
        "void main(){int i=int(gl_FragCoord.x);float z=" + rdf32("X", "i", D + ".0") + ";" + bias +
        "gl_FragColor=x_f32enc(sg(z)" + mul + ");}";
}

std::string rwkv_decay(int dim) {
    need_dim("rwkv_decay", dim);
    const string D = to_string(dim);
    // w = exp(-sigmoid(u+w0)/sqrt(e)) in (0.545,1]; stored directly in f32
    // (24 mantissa bits -> ~6e-8 step, no 1-w scaling needed).  0.60653... = 1/sqrt(e).
    return rwkv_head() + poly_src() +
        "uniform sampler2D X,B;"
        "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}return 1.0/(1.0+" + EXP("-z") + ");}"
        "void main(){int i=int(gl_FragCoord.x);"
        "float u=" + rdf32("X", "i", D + ".0") + ";"
        "float w0=" + rdf32("B", "i", D + ".0") + ";"
        "float w=exp(-sg(u+w0)*0.60653065971263342);"
        "gl_FragColor=x_f32enc(w);}";
}

std::string rwkv_vres(int dim) {
    need_dim("rwkv_vres", dim);
    const string D = to_string(dim);
    return rwkv_head() + poly_src() +
        "uniform sampler2D V,VF,U,B;"
        "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}return 1.0/(1.0+" + EXP("-z") + ");}"
        "void main(){int i=int(gl_FragCoord.x);"
        "float v=" + rdf32("V", "i", D + ".0") + ";"
        "float vf=" + rdf32("VF", "i", D + ".0") + ";"
        "float u=" + rdf32("U", "i", D + ".0") + ";"
        "float v0=" + rdf32("B", "i", D + ".0") + ";"
        "gl_FragColor=x_f32enc(v+(vf-v)*sg(u+v0));}";
}

std::string rwkv_mul(int dim, int adiv) {
    need_dim("rwkv_mul", dim);
    const string D = to_string(dim);
    const string AS = adiv == 256 ? "*0.00390625" : "";
    return rwkv_head() +
        "uniform sampler2D A,B;"
        "void main(){int i=int(gl_FragCoord.x);"
        "gl_FragColor=x_f32enc(" + rdf32("A", "i", D + ".0") + AS + "*" + rdf32("B", "i", D + ".0") + ");}";
}

std::string rwkv_rk_reduce(int dim, int hs, bool r_h2) {
    need_dim("rwkv_rk_reduce", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2), HS = to_string(hs);
    const string rdr = r_h2 ? rdf32_h2("R", "o", D2 + ".0") : rdf32("R", "o", D + ".0");
    return rwkv_head() +
        "uniform sampler2D K,R,SC;"
        "void main(){int h=int(gl_FragCoord.x);float acc=0.0;"
        "for(int i=0;i<" + HS + ";i++){int o=h*" + HS + "+i;"
        "acc+=" + rdf32("K", "o", D + ".0") + "*" + rdr + "*"
        + rdf32_2d("SC", "o", "2", D + ".0", "3.0") + ";}"
        "gl_FragColor=x_f32enc(acc);}";
}

std::string rwkv_rk_add(int dim, int hs, bool v_h2) {
    need_dim("rwkv_rk_add", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2), HS = to_string(hs), H = to_string(dim / hs);
    const string rdv = v_h2 ? rdf32_h2("V", "i", D2 + ".0") : rdf32("V", "i", D + ".0");
    return rwkv_head() +
        "uniform sampler2D Y,V,RK;"
        "void main(){int i=int(gl_FragCoord.x);int h=i/" + HS + ";"
        "float y=" + rdf32("Y", "i", D + ".0") + ";"
        "float v=" + rdv + ";"
        "float rk=x_f32(texture2D(RK,vec2((float(h)+0.5)/" + H + ".0,0.5)));"
        "gl_FragColor=x_f32enc(y+v*rk);}";
}

// Fused O16+O17: (gn(y) + v * rk) * g in one draw, eliminating the separate
// rwkv_mul pass (12 draws/token on 0.1B) and one round-trip.
std::string rwkv_rk_add_gate(int dim, int hs) {
    need_dim("rwkv_rk_add_gate", dim);
    const string D = to_string(dim), HS = to_string(hs), H = to_string(dim / hs);
    return rwkv_head() +
        "uniform sampler2D Y,V,RK,G;"
        "void main(){int i=int(gl_FragCoord.x);int h=i/" + HS + ";"
        "float y=" + rdf32("Y", "i", D + ".0") + ";"
        "float v=" + rdf32("V", "i", D + ".0") + ";"
        "float rk=x_f32(texture2D(RK,vec2((float(h)+0.5)/" + H + ".0,0.5)));"
        "float g=" + rdf32("G", "i", D + ".0") + ";"
        "gl_FragColor=x_f32enc((y+v*rk)*g);}";
}

// WKV7 state layout: one RGBA8 texture per layer buffer, hs texels wide (the
// column j) and heads*hs rows tall (row = h*hs + i).  All inputs and outputs
// are bit-cast IEEE-754 f32 (x_f32 / x_f32enc via ESSL 3.00).  sa/update/out
// are the three passes; literal head_size bounds keep VC4 unrolling safe.
std::string rwkv_wkv_sa(int heads, int hs) {
    const string HS = to_string(hs), ROWS = to_string(heads * hs), D = ROWS;
    return rwkv_head() +
        "uniform sampler2D ST,KK;"
        "void main(){int row=int(gl_FragCoord.x);int h=row/" + HS + ";"
        "float sa=0.0;"
        "for(int j=0;j<" + HS + ";j++){"
        "float S=x_f32(texture2D(ST," + wkv_uv("j", "row", HS, ROWS) + "));"
        "sa-=S*" + rdf32("KK", "h*" + HS + "+j", D + ".0") + ";}"
        "gl_FragColor=x_f32enc(sa);}";
}

std::string rwkv_wkv_update(int heads, int hs, bool dc_h2, bool v_h2, bool a_h2) {
    const string HS = to_string(hs), ROWS = to_string(heads * hs), D = ROWS, D2 = to_string((heads * hs) / 2);
    const string rdw = dc_h2 ? rdf32_h2("DC", "h*" + HS + "+j", D2 + ".0") : rdf32("DC", "h*" + HS + "+j", D + ".0");
    const string rdv = v_h2  ? rdf32_h2("V",  "h*" + HS + "+i", D2 + ".0") : rdf32("V",  "h*" + HS + "+i", D + ".0");
    const string rda = a_h2  ? rdf32_h2("A",  "h*" + HS + "+j", D2 + ".0") : rdf32("A",  "h*" + HS + "+j", D + ".0");
    // One fragment per state element (j, row), exact f32:
    //   S_new = S_old*w + v_i*k_j + sa_i*(kk_j*a_j)
    return rwkv_head() +
        "uniform sampler2D ST,SA,DC,V,K,KK,A;"
        "void main(){int j=int(gl_FragCoord.x);int row=int(gl_FragCoord.y);"
        "int h=row/" + HS + ";int i=row-h*" + HS + ";"
        "float S=x_f32(texture2D(ST," + wkv_uv("j", "row", HS, ROWS) + "));"
        "float sa=x_f32(texture2D(SA,vec2((float(row)+0.5)/" + ROWS + ".0,0.5)));"
        "float w=" + rdw + ";"
        "float v=" + rdv + ";"
        "float k=" + rdf32("K", "h*" + HS + "+j", D + ".0") + ";"
        "float kk=" + rdf32("KK", "h*" + HS + "+j", D + ".0") + ";"
        "float a=" + rda + ";"
        "gl_FragColor=x_f32enc(S*w+v*k+sa*(kk*a));}";
}

std::string rwkv_wkv_out(int heads, int hs, bool r_h2) {
    const string HS = to_string(hs), ROWS = to_string(heads * hs), D = ROWS, D2 = to_string((heads * hs) / 2);
    const string rdr = r_h2 ? rdf32_h2("R", "h*" + HS + "+j", D2 + ".0") : rdf32("R", "h*" + HS + "+j", D + ".0");
    return rwkv_head() +
        "uniform sampler2D ST,R;"
        "void main(){int row=int(gl_FragCoord.x);int h=row/" + HS + ";"
        "float acc=0.0;"
        "for(int j=0;j<" + HS + ";j++){"
        "float S=x_f32(texture2D(ST," + wkv_uv("j", "row", HS, ROWS) + "));"
        "acc+=S*" + rdr + ";}"
        "gl_FragColor=x_f32enc(acc);}";
}

// H=2 interleaved INT8 matvec for RWKV-7 decode: renders an even-row matrix
// into a (rows/2) x 2 target with r = int(gl_FragCoord.x)*2 + int(gl_FragCoord.y).
// Every VC4 2x2 pixel quad computes 4 consecutive rows (2x, 2x+1, 2x+2, 2x+3),
// filling 100% of quad lanes instead of 50% on H=1 targets and cutting quad
// count in half.  Inputs and outputs are bit-cast F32 (verified 0-spill and
// 2-threaded on VC4 via VC4_DEBUG=qpu).
// act: 0=none, 1=sqrelu, 2=tanh, 3=sigmoid, 4=sqrelu*mod, 5=bias (exact f32, no q16 clamp/round).
std::string rwkv_q8_h2(int rows, int cols, bool wrow, bool x_h2, int act) {
    need_shape("rwkv_q8_h2", rows, cols, 4);
    if (rows % 2 != 0) {
        fprintf(stderr, "shader rwkv_q8_h2: rows=%d must be even\n", rows);
        exit(2);
    }
    const string ROWS = to_string(rows), ROWS2 = to_string(rows / 2), COLS = to_string(cols);
    const string COLS4 = to_string(cols / 4), COLS2 = to_string(cols / 2);
    const string SC = wrow ? "wsr(r)" : "ws";
    string s = rwkv_head() +
        ((act == 2 || act == 3 || act == 6 || act == 7) ? poly_src() : string()) +
        "uniform sampler2D W,X" + (act >= 4 ? ",M" : "") + ";uniform float ws;" +
        (x_h2 ? string() : string("uniform float xy;")) +
        (wrow ? wrow_scale(rows, "WS", "wsr", "ws") : string());
    if (act == 2) {
        s += "float th(float x){float a=abs(x);float e=exp(-2.0*a);float t=(1.0-e)/(1.0+e);"
             "return x<0.0?-t:t;}";
    } else if (act == 3 || act == 6 || act == 7) {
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
             "s+=w.x*x_f32(t0)+w.y*x_f32(t1)+w.z*x_f32(t2)+w.w*x_f32(t3);"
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
             "s+=w.x*x_f32(t0)+w.y*x_f32(t1)+w.z*x_f32(t2)+w.w*x_f32(t3);"
             "wq+=iw;xq+=ix4;}";
    }
    if (act == 1) {
        s += "float rv=max(s*" + SC + ",0.0);gl_FragColor=x_f32enc(rv*rv);}";
    } else if (act == 4) {
        // Derive H=2 UV from integer `r` (not raw gl_FragCoord): on VC4,
        // raw gl_FragCoord.xy UV after a long loop lands on texel boundaries
        // (PPL 287.6 vs 7.35; verified via GLSL_OVERRIDE 2026-12-13).
        s += "float rv=max(s*" + SC + ",0.0);int mx=r/2;"
             "float dm=x_f32(texture2D(M,vec2((float(mx)+0.5)/float(" + ROWS2 + "),"
             "(r-mx*2==0)?0.25:0.75)));"
             "gl_FragColor=x_f32enc(rv*rv*dm);}";
    } else if (act == 5) {
        // DeepEmbed bias add (`s0`) or H=1 residual add: `M` is `ROWS x 1` bit-cast f32.
        s += "float b=x_f32(texture2D(M,vec2(vr,0.5)));"
             "gl_FragColor=x_f32enc(s*" + SC + "+b);}";
    } else if (act == 6) {
        // Fused decay: exp(-sigmoid(s*SC + w0) / sqrt(e)), M is `ROWS x 1` w0.
        s += "float b=x_f32(texture2D(M,vec2(vr,0.5)));"
             "gl_FragColor=x_f32enc(exp(-sg(s*" + SC + "+b)*0.60653065971263342));}";
    } else if (act == 7) {
        // Fused ICLR gate: sigmoid(s*SC + a0), M is `ROWS x 1` a0.
        s += "float b=x_f32(texture2D(M,vec2(vr,0.5)));"
             "gl_FragColor=x_f32enc(sg(s*" + SC + "+b));}";
    } else if (act == 8) {
        // Fused H=2 residual add: M is `(ROWS/2) x 2` bit-cast f32.
        s += "int mx=r/2;float dm=x_f32(texture2D(M,vec2((float(mx)+0.5)/float(" + ROWS2 + "),"
             "(r-mx*2==0)?0.25:0.75)));"
             "gl_FragColor=x_f32enc(s*" + SC + "+dm);}";
    } else if (act == 2) {
        s += "gl_FragColor=x_f32enc(th(s*" + SC + "));}";
    } else if (act == 3) {
        s += "gl_FragColor=x_f32enc(sg(s*" + SC + "));}";
    } else {
        s += "gl_FragColor=x_f32enc(s*" + SC + ");}";
    }
    return s;
}

// H=2 interleaved INT4 (group-32 asymmetric) matvec for RWKV-7 decode: mirrors
// rwkv_q8_h2 on a (rows/2) x 2 target with r = int(gl_FragCoord.x)*2 + int(gl_FragCoord.y)
// so VC4 2x2 quads run at 100% lane occupancy and mixed-precision Q4 layers keep
// fused post-ops (sqrelu, tanh, sigmoid, DeepEmbed modulation, bias).
// fmt4=true uses GL_RGBA4 (4 weights/texel, n/15); fmt4=false uses packed RGBA8 (8 nibbles/texel).
std::string rwkv_q4_h2(int rows, int cols, bool fmt4, bool x_h2, int act) {
    need_shape("rwkv_q4_h2", rows, cols, 32);
    if (rows % 2 != 0) {
        fprintf(stderr, "shader rwkv_q4_h2: rows=%d must be even\n", rows);
        exit(2);
    }
    const string ROWS = to_string(rows), ROWS2 = to_string(rows / 2), COLS = to_string(cols);
    const string COLS2 = to_string(cols / 2), GROUPS = to_string(cols / 32);
    const string TEXW = to_string(fmt4 ? (cols / 4) : (cols / 8));
    string s = head(XFormat::F32) +
        ((act == 2 || act == 3 || act == 6 || act == 7) ? poly_src() : string()) +
        "uniform sampler2D W,P,X" + (act >= 4 ? ",M" : "") + ";uniform float ps;" +
        (x_h2 ? string() : string("uniform float xy;"));
    if (act == 2) {
        s += "float th(float x){float a=abs(x);float e=exp(-2.0*a);float t=(1.0-e)/(1.0+e);"
             "return x<0.0?-t:t;}";
    } else if (act == 3 || act == 6 || act == 7) {
        s += "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}"
             "return 1.0/(1.0+" + EXP("-z") + ");}";
    }
    const string fetch4 = x_h2
        ? "t0=texture2D(X,vec2(xq,0.25));t1=texture2D(X,vec2(xq,0.75));"
          "t2=texture2D(X,vec2(xq+ix,0.25));t3=texture2D(X,vec2(xq+ix,0.75));"
          "x0=x_f32(t0);x1=x_f32(t1);x2=x_f32(t2);x3=x_f32(t3);xq+=ix2;"
        : "t0=texture2D(X,vec2(xq,xy));t1=texture2D(X,vec2(xq+ix,xy));"
          "t2=texture2D(X,vec2(xq+ix2,xy));t3=texture2D(X,vec2(xq+ix3,xy));"
          "x0=x_f32(t0);x1=x_f32(t1);x2=x_f32(t2);x3=x_f32(t3);xq+=ix4;";
    s += "void main(){int r=int(gl_FragCoord.x)*2+int(gl_FragCoord.y);"
         "float vr=(float(r)+0.5)/float(" + ROWS + ");"
         "float ip=1.0/float(" + GROUPS + ");float wp=0.5*ip;"
         "float iw=1.0/float(" + TEXW + ");float wq=0.5*iw;";
    if (x_h2) {
        s += "float ix=1.0/float(" + COLS2 + ");float ix2=2.0*ix;float xq=0.5*ix;";
    } else {
        s += "float ix=1.0/float(" + COLS + ");float ix2=2.0*ix;float ix3=3.0*ix;float ix4=4.0*ix;"
             "float xq=0.5*ix;";
    }
    if (fmt4) {
        s += "float ps15=15.0*ps;";
    }
    s += "float s=0.0;vec4 t0,t1,t2,t3;float x0,x1,x2,x3;"
         "for(int g=0;g<" + GROUPS + ";g++){"
         "vec4 p=texture2D(P,vec2(wp,vr));wp+=ip;";
    if (fmt4) {
        s += "float sc=x_i16raw(p.rg)*ps15,mn=x_i16raw(p.ba)*ps;"
             "float xsum=0.0,d=0.0;"
             "for(int t=0;t<8;t++){"
             "vec4 w=texture2D(W,vec2(wq,vr));" + fetch4 +
             "d+=w.x*x0+w.y*x1+w.z*x2+w.w*x3;"
             "xsum+=x0+x1+x2+x3;wq+=iw;}"
             "s+=sc*d+mn*xsum;}";
    } else {
        s += "float sc=x_i16raw(p.rg)*ps,mn=x_i16raw(p.ba)*ps;"
             "float xsum=0.0,d=0.0;"
             "for(int t=0;t<4;t++){"
             "vec4 w=texture2D(W,vec2(wq,vr));"
             "float b0=floor(w.r*255.0+0.5),b1=floor(w.g*255.0+0.5),"
             "b2=floor(w.b*255.0+0.5),b3=floor(w.a*255.0+0.5);"
             "float h0=floor(b0*0.0625),h1=floor(b1*0.0625),"
             "h2=floor(b2*0.0625),h3=floor(b3*0.0625);"
             "float l0=b0-h0*16.0,l1=b1-h1*16.0,l2=b2-h2*16.0,l3=b3-h3*16.0;" +
             fetch4 + "d+=l0*x0+h0*x1+l1*x2+h1*x3;xsum+=x0+x1+x2+x3;" +
             fetch4 + "d+=l2*x0+h2*x1+l3*x2+h3*x3;xsum+=x0+x1+x2+x3;wq+=iw;}"
             "s+=sc*d+mn*xsum;}";
    }
    if (act == 1) {
        s += "float rv=max(s,0.0);gl_FragColor=x_f32enc(rv*rv);}";
    } else if (act == 4) {
        s += "float rv=max(s,0.0);int mx=r/2;"
             "float dm=x_f32(texture2D(M,vec2((float(mx)+0.5)/float(" + ROWS2 + "),"
             "(r-mx*2==0)?0.25:0.75)));"
             "gl_FragColor=x_f32enc(rv*rv*dm);}";
    } else if (act == 5) {
        s += "float b=x_f32(texture2D(M,vec2(vr,0.5)));"
             "gl_FragColor=x_f32enc(s+b);}";
    } else if (act == 6) {
        s += "float b=x_f32(texture2D(M,vec2(vr,0.5)));"
             "gl_FragColor=x_f32enc(exp(-sg(s+b)*0.60653065971263342));}";
    } else if (act == 7) {
        s += "float b=x_f32(texture2D(M,vec2(vr,0.5)));"
             "gl_FragColor=x_f32enc(sg(s+b));}";
    } else if (act == 8) {
        s += "int mx=r/2;float dm=x_f32(texture2D(M,vec2((float(mx)+0.5)/float(" + ROWS2 + "),"
             "(r-mx*2==0)?0.25:0.75)));"
             "gl_FragColor=x_f32enc(s+dm);}";
    } else if (act == 2) {
        s += "gl_FragColor=x_f32enc(th(s));}";
    } else if (act == 3) {
        s += "gl_FragColor=x_f32enc(sg(s));}";
    } else {
        s += "gl_FragColor=x_f32enc(s);}";
    }
    return s;
}

std::string rwkv_lerp6(int dim) {
    need_dim("rwkv_lerp6", dim);
    const string D = to_string(dim);
    return rwkv_head() +
        "uniform sampler2D XN,SH,L;"
        "void main(){int i=int(gl_FragCoord.x);int row=int(gl_FragCoord.y);"
        "float x=" + rdf32("XN", "i", D + ".0") + ";"
        "float sh=" + rdf32("SH", "i", D + ".0") + ";"
        "float lp=" + rdf32_2d("L", "i", "row", D + ".0", "6.0") + ";"
        "gl_FragColor=x_f32enc(x+(sh-x)*lp);}";
}

std::string rwkv_decay_h2(int dim) {
    need_dim("rwkv_decay_h2", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2);
    return rwkv_head() + poly_src() +
        "uniform sampler2D X,B;"
        "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}return 1.0/(1.0+" + EXP("-z") + ");}"
        "void main(){int i=int(gl_FragCoord.x);int x=i/2;float y=(i-x*2==0)?0.25:0.75;"
        "float u=x_f32(texture2D(X,vec2((float(x)+0.5)/float(" + D2 + "),y)));"
        "float w0=" + rdf32("B", "i", D + ".0") + ";"
        "float w=exp(-sg(u+w0)*0.60653065971263342);"
        "gl_FragColor=x_f32enc(w);}";
}

std::string rwkv_vres_h2(int dim, bool v_h2) {
    need_dim("rwkv_vres_h2", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2);
    if (v_h2) {
        // H=2 in, H=2 out: renders into (dim/2) x 2 at 100% VC4 quad occupancy.
        return rwkv_head() + poly_src() +
            "uniform sampler2D V,VF,U,B;"
            "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}return 1.0/(1.0+" + EXP("-z") + ");}"
            "void main(){int x=int(gl_FragCoord.x);int fy=int(gl_FragCoord.y);int i=x*2+fy;"
            "vec2 uv=vec2((float(x)+0.5)/float(" + D2 + "),fy==0?0.25:0.75);"
            "float v=x_f32(texture2D(V,uv));"
            "float vf=x_f32(texture2D(VF,uv));"
            "float u=x_f32(texture2D(U,uv));"
            "float v0=" + rdf32("B", "i", D + ".0") + ";"
            "gl_FragColor=x_f32enc(v+(vf-v)*sg(u+v0));}";
    }
    return rwkv_head() + poly_src() +
        "uniform sampler2D V,VF,U,B;"
        "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}return 1.0/(1.0+" + EXP("-z") + ");}"
        "void main(){int i=int(gl_FragCoord.x);int x=i/2;float y=(i-x*2==0)?0.25:0.75;"
        "float v=" + rdf32("V", "i", D + ".0") + ";"
        "float vf=" + rdf32("VF", "i", D + ".0") + ";"
        "float u=x_f32(texture2D(U,vec2((float(x)+0.5)/float(" + D2 + "),y)));"
        "float v0=" + rdf32("B", "i", D + ".0") + ";"
        "gl_FragColor=x_f32enc(v+(vf-v)*sg(u+v0));}";
}

std::string rwkv_sigmoid_h2(int dim, bool has_bias, int oscale) {
    need_dim("rwkv_sigmoid_h2", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2);
    const string bias = has_bias ? ("z+=" + rdf32("B", "i", D + ".0") + ";") : "";
    const string mul = oscale != 1 ? ("*" + to_string(oscale) + ".0") : "";
    return rwkv_head() + poly_src() +
        "uniform sampler2D X;" + (has_bias ? "uniform sampler2D B;" : "") +
        "float sg(float z){if(z<0.0){float e=" + EXP("z") + ";return e/(1.0+e);}return 1.0/(1.0+" + EXP("-z") + ");}"
        "void main(){int i=int(gl_FragCoord.x);int x=i/2;float y=(i-x*2==0)?0.25:0.75;"
        "float z=x_f32(texture2D(X,vec2((float(x)+0.5)/float(" + D2 + "),y)));" + bias +
        "gl_FragColor=x_f32enc(sg(z)" + mul + ");}";
}

std::string rwkv_rk_add_gate_h2(int dim, int hs, bool v_h2) {
    need_dim("rwkv_rk_add_gate_h2", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2), HS = to_string(hs), H = to_string(dim / hs);
    const string rdv = v_h2
        ? ("x_f32(texture2D(V,vec2((float(x)+0.5)/float(" + D2 + "),gy)))")
        : rdf32("V", "i", D + ".0");
    return rwkv_head() +
        "uniform sampler2D Y,V,RK,G;"
        "void main(){int i=int(gl_FragCoord.x);int h=i/" + HS + ";int x=i/2;float gy=(i-x*2==0)?0.25:0.75;"
        "float y=" + rdf32("Y", "i", D + ".0") + ";"
        "float v=" + rdv + ";"
        "float rk=x_f32(texture2D(RK,vec2((float(h)+0.5)/" + H + ".0,0.5)));"
        "float g=x_f32(texture2D(G,vec2((float(x)+0.5)/float(" + D2 + "),gy)));"
        "gl_FragColor=x_f32enc((y+v*rk)*g);}";
}

std::string rwkv_h2_to_h1(int dim) {
    need_dim("rwkv_h2_to_h1", dim);
    const string D2 = to_string(dim / 2);
    return frag_prec() + "uniform sampler2D A;"
        "void main(){int i=int(gl_FragCoord.x);int x=i/2;"
        "float y=(i-x*2==0)?0.25:0.75;"
        "gl_FragColor=texture2D(A,vec2((float(x)+0.5)/float(" + D2 + "),y));}";
}

std::string rwkv_res_add_h2(int dim) {
    need_dim("rwkv_res_add_h2", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2);
    return rwkv_head() +
        "uniform sampler2D R,D;"
        "void main(){int i=int(gl_FragCoord.x);int x=i/2;"
        "float y=(i-x*2==0)?0.25:0.75;"
        "float r=" + rdf32("R", "i", D + ".0") + ";"
        "float d=x_f32(texture2D(D,vec2((float(x)+0.5)/float(" + D2 + "),y)));"
        "gl_FragColor=x_f32enc(r+d);}";
}

// Combined two-chunk channel-mix residual add from H=2 value projections:
// exact f32 sum r + a + b without intermediate q16 rounding.
std::string rwkv_res_add2_h2(int dim) {
    need_dim("rwkv_res_add2_h2", dim);
    const string D = to_string(dim), D2 = to_string(dim / 2);
    return rwkv_head() +
        "uniform sampler2D R,A,B;"
        "void main(){int i=int(gl_FragCoord.x);int x=i/2;"
        "float y=(i-x*2==0)?0.25:0.75;"
        "vec2 uv=vec2((float(x)+0.5)/float(" + D2 + "),y);"
        "float r=" + rdf32("R", "i", D + ".0") + ";"
        "float a=x_f32(texture2D(A,uv));"
        "float b=x_f32(texture2D(B,uv));"
        "gl_FragColor=x_f32enc(r+a+b);}";
}

// H=2 paired-row q8 logits kernel for F32 activations: reads F32 inputs via X4
// and packs 2 rows/texel as q16 pair via x_st2 into a ceil(rows/4) x 2 strip
// (VC4 has GL_MAX_COLOR_ATTACHMENTS = 1, so keeping 2 rows/texel preserves
// draw and read-back throughput).
std::string rwkv_q8_pair_h2(int rows, int cols, bool wrow) {
    need_shape("rwkv_q8_pair_h2", rows, cols, 4);
    const string ROWS = to_string(rows), COLS = to_string(cols);
    const string COLS4 = to_string(cols / 4), LAST = to_string(rows - 1);
    const string SC0 = wrow ? "sc.x" : "ws";
    const string SC1 = wrow ? "sc.y" : "ws";
    return head(XFormat::F32) +
        "uniform sampler2D W,X;uniform float ws;" +
        (wrow ? wrow_scale(rows, "WS", "wsr", "ws") : string()) +
        "void main(){"
        "int fy=int(gl_FragCoord.y)-2*int(floor(gl_FragCoord.y*0.5));"
        "int t=int(gl_FragCoord.x)*2+fy;"
        "int r0=min(2*t," + LAST + ");int r1=min(r0+1," + LAST + ");" +
        (wrow ? "vec2 sc=wsr2(r0);" : string()) +
        "float s0=0.0,s1=0.0;"
        "for(int q=0;q<" + COLS4 + ";q++){"
        "vec4 x=X4(X,q*4," + COLS + ".0);"
        "vec4 c=texture2D(W,vec2((float(q)+0.5)/float(" + COLS4 + "),(float(r0)+0.5)/float(" + ROWS + ")));"
        "vec4 w=c*255.0-128.0;"
        "s0+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;"
        "c=texture2D(W,vec2((float(q)+0.5)/float(" + COLS4 + "),(float(r1)+0.5)/float(" + ROWS + ")));"
        "w=c*255.0-128.0;"
        "s1+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;}"
        "gl_FragColor=x_st2(s0*" + SC0 + ",s1*" + SC1 + ");}";
}

// H=2 interleaved INT4 (group-32 asymmetric) paired-row logits kernel for RWKV-7:
// mirrors rwkv_q8_pair_h2 (2 rows/texel via x_st2, 8 consecutive rows per 2x2 quad)
// with P fetched after each group's inner dot loop to keep VC4 register pressure low.
std::string rwkv_q4_pair_h2(int rows, int cols, bool fmt4) {
    need_shape("rwkv_q4_pair_h2", rows, cols, 32);
    const string ROWS = to_string(rows), COLS = to_string(cols);
    const string GROUPS = to_string(cols / 32), LAST = to_string(rows - 1);
    const string TEXW = to_string(fmt4 ? (cols / 4) : (cols / 8));
    string s = head(XFormat::F32) +
        "uniform sampler2D W,P,X;uniform float ps;"
        "void main(){"
        "int fy=int(gl_FragCoord.y)-2*int(floor(gl_FragCoord.y*0.5));"
        "int t=int(gl_FragCoord.x)*2+fy;"
        "int r0=min(2*t," + LAST + ");int r1=min(r0+1," + LAST + ");"
        "float vr0=(float(r0)+0.5)/float(" + ROWS + ");"
        "float vr1=(float(r1)+0.5)/float(" + ROWS + ");"
        "float ip=1.0/float(" + GROUPS + ");float wp=0.5*ip;"
        "float iw=1.0/float(" + TEXW + ");float wq=0.5*iw;"
        "float ix=1.0/float(" + COLS + ");float ix2=2.0*ix;float ix3=3.0*ix;float ix4=4.0*ix;"
        "float xq=0.5*ix;";
    if (fmt4) {
        s += "float ps15=15.0*ps;"
             "float s0=0.0,s1=0.0;"
             "for(int g=0;g<" + GROUPS + ";g++){"
             "float d0=0.0,d1=0.0,xsum=0.0;"
             "for(int j=0;j<8;j++){"
             "float x0=x_f32(texture2D(X,vec2(xq,0.5)));"
             "float x1=x_f32(texture2D(X,vec2(xq+ix,0.5)));"
             "float x2=x_f32(texture2D(X,vec2(xq+ix2,0.5)));"
             "float x3=x_f32(texture2D(X,vec2(xq+ix3,0.5)));"
             "xsum+=x0+x1+x2+x3;"
             "vec4 w0=texture2D(W,vec2(wq,vr0));"
             "d0+=w0.x*x0+w0.y*x1+w0.z*x2+w0.w*x3;"
             "vec4 w1=texture2D(W,vec2(wq,vr1));"
             "d1+=w1.x*x0+w1.y*x1+w1.z*x2+w1.w*x3;"
             "wq+=iw;xq+=ix4;}"
             "vec4 p0=texture2D(P,vec2(wp,vr0));"
             "vec4 p1=texture2D(P,vec2(wp,vr1));wp+=ip;"
             "s0+=x_i16raw(p0.rg)*ps15*d0+x_i16raw(p0.ba)*ps*xsum;"
             "s1+=x_i16raw(p1.rg)*ps15*d1+x_i16raw(p1.ba)*ps*xsum;}"
             "gl_FragColor=x_st2(s0,s1);}";
    } else {
        s += "float s0=0.0,s1=0.0;"
             "for(int g=0;g<" + GROUPS + ";g++){"
             "float d0=0.0,d1=0.0,xsum=0.0;"
             "for(int j=0;j<4;j++){"
             "float x0=x_f32(texture2D(X,vec2(xq,0.5)));"
             "float x1=x_f32(texture2D(X,vec2(xq+ix,0.5)));"
             "float x2=x_f32(texture2D(X,vec2(xq+ix2,0.5)));"
             "float x3=x_f32(texture2D(X,vec2(xq+ix3,0.5)));"
             "xq+=ix4;"
             "float x4=x_f32(texture2D(X,vec2(xq,0.5)));"
             "float x5=x_f32(texture2D(X,vec2(xq+ix,0.5)));"
             "float x6=x_f32(texture2D(X,vec2(xq+ix2,0.5)));"
             "float x7=x_f32(texture2D(X,vec2(xq+ix3,0.5)));"
             "xq+=ix4;"
             "xsum+=x0+x1+x2+x3+x4+x5+x6+x7;"
             "vec4 w=texture2D(W,vec2(wq,vr0));"
             "float b0=floor(w.r*255.0+0.5),b1=floor(w.g*255.0+0.5),"
             "b2=floor(w.b*255.0+0.5),b3=floor(w.a*255.0+0.5);"
             "float h0=floor(b0*0.0625),h1=floor(b1*0.0625),"
             "h2=floor(b2*0.0625),h3=floor(b3*0.0625);"
             "d0+=(b0-h0*16.0)*x0+h0*x1+(b1-h1*16.0)*x2+h1*x3"
             "+(b2-h2*16.0)*x4+h2*x5+(b3-h3*16.0)*x6+h3*x7;"
             "w=texture2D(W,vec2(wq,vr1));"
             "b0=floor(w.r*255.0+0.5);b1=floor(w.g*255.0+0.5);"
             "b2=floor(w.b*255.0+0.5);b3=floor(w.a*255.0+0.5);"
             "h0=floor(b0*0.0625);h1=floor(b1*0.0625);"
             "h2=floor(b2*0.0625);h3=floor(b3*0.0625);"
             "d1+=(b0-h0*16.0)*x0+h0*x1+(b1-h1*16.0)*x2+h1*x3"
             "+(b2-h2*16.0)*x4+h2*x5+(b3-h3*16.0)*x6+h3*x7;"
             "wq+=iw;}"
             "vec4 p0=texture2D(P,vec2(wp,vr0));"
             "vec4 p1=texture2D(P,vec2(wp,vr1));wp+=ip;"
             "s0+=x_i16raw(p0.rg)*ps*d0+x_i16raw(p0.ba)*ps*xsum;"
             "s1+=x_i16raw(p1.rg)*ps*d1+x_i16raw(p1.ba)*ps*xsum;}"
             "gl_FragColor=x_st2(s0,s1);}";
    }
    return s;
}

// H=2 interleaved batch matvec for RWKV-7 prefill: reads F32 staging rows and
// writes 1 exact f32 row/texel via x_f32enc into a (rows/2) x 2*bh strip
// (row = 2*x + fy) so VC4 2x2 quads run at full occupancy without q16 loss.
std::string rwkv_q8_batch_h2(int rows, int cols, bool wrow) {
    need_shape("rwkv_q8_batch_h2", rows, cols, 4);
    if (rows % 2 != 0) {
        fprintf(stderr, "shader rwkv_q8_batch_h2: rows=%d must be even\n", rows);
        exit(2);
    }
    const string ROWS = to_string(rows);
    const string COLS4 = to_string(cols / 4);
    const string SC = wrow ? "wsr(r)" : "ws";
    return rwkv_head() +
        "uniform sampler2D W,X;uniform float ws;uniform float xh;uniform float xw;" +
        (wrow ? wrow_scale(rows, "WS", "wsr", "ws") : string()) +
        "void main(){"
        "int y=int(gl_FragCoord.y);int b=y/2;int fy=y-2*b;"
        "int r=int(gl_FragCoord.x)*2+fy;"
        "float ay=(float(b)+0.5)/xh;"
        "float vr=(float(r)+0.5)/float(" + ROWS + ");"
        "float iw=1.0/float(" + COLS4 + ");float wq=0.5*iw;"
        "float ix=1.0/xw;float ix2=2.0*ix;float ix3=3.0*ix;float ix4=4.0*ix;"
        "float xq=0.5*ix;"
        "float s=0.0;"
        "for(int q=0;q<" + COLS4 + ";q++){"
        "vec4 c=texture2D(W,vec2(wq,vr));"
        "vec4 t0=texture2D(X,vec2(xq,ay));"
        "vec4 t1=texture2D(X,vec2(xq+ix,ay));"
        "vec4 t2=texture2D(X,vec2(xq+ix2,ay));"
        "vec4 t3=texture2D(X,vec2(xq+ix3,ay));"
        "vec4 w=c*255.0-128.0;"
        "s+=w.x*x_f32(t0)+w.y*x_f32(t1)+w.z*x_f32(t2)+w.w*x_f32(t3);"
        "wq+=iw;xq+=ix4;}"
        "gl_FragColor=x_f32enc(s*" + SC + ");}";
}

// DeepEmbed low-rank token modulation: ss[k] = sum_j proj[j] * semb[l, j, k],
// reading H=2 proj P ((rank/2) x 2) and F32 semb E (rank x (layers*rank)),
// writing H=2 output ((rank/2) x 2).
std::string rwkv_de_ss(int rank, int layers) {
    need_dim("rwkv_de_ss", rank);
    if (rank % 2 != 0 || layers <= 0) {
        fprintf(stderr, "shader rwkv_de_ss: rank=%d must be even and layers=%d > 0\n",
                rank, layers);
        exit(2);
    }
    const string RANK = to_string(rank), RANK2 = to_string(rank / 2);
    const string TOT = to_string(layers * rank);
    return rwkv_head() +
        "uniform sampler2D P,E;uniform float y0;"
        "void main(){"
        "int k=int(gl_FragCoord.x)*2+int(gl_FragCoord.y);"
        "float vk=(float(k)+0.5)/float(" + RANK + ");"
        "float dy=1.0/float(" + TOT + ");"
        "float s=0.0;"
        "for(int q=0;q<" + RANK2 + ";q++){"
        "float px=(float(q)+0.5)/float(" + RANK2 + ");"
        "float p0=x_f32(texture2D(P,vec2(px,0.25)));"
        "float p1=x_f32(texture2D(P,vec2(px,0.75)));"
        "float ey=y0+float(2*q)*dy;"
        "float e0=x_f32(texture2D(E,vec2(vk,ey)));"
        "float e1=x_f32(texture2D(E,vec2(vk,ey+dy)));"
        "s+=p0*e0+p1*e1;}"
        "gl_FragColor=x_f32enc(s);}";
}
