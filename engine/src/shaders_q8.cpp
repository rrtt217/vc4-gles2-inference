#include "shaders_internal.h"
#include "shaders.h"

#include <string>

using std::string;
using std::to_string;

namespace {
// q16 pair from a scaled value (s*w) and from a value already in q16 units.
const string kEnc16Mul =
    "vec2 enc16(float s,float w){float v=clamp(floor(s*w+0.5),-32768.0,32767.0);"
    "if(v<0.0)v+=65536.0;float hi=floor(v/256.0);"
    "return vec2(hi/255.0,(v-hi*256.0)/255.0);}";
const string kEnc16Raw =
    "vec2 enc16(float v){v=clamp(floor(v+0.5),-32768.0,32767.0);"
    "if(v<0.0)v+=65536.0;float hi=floor(v/256.0);"
    "return vec2(hi/255.0,(v-hi*256.0)/255.0);}";
}  // namespace

// q8 vocabulary projection, two output rows per fragment.  One activation
// decode feeds two dot products, so both the fragment count and the activation
// decode halve: 1536 vocabulary rows become 768 fragments.  Each accumulator
// sums in exactly the order matvec_q8 uses, and x_st2q applies the same q16
// rounding and clamp as x_i24encq, so the packed pair holds the same two
// integers that the unpacked pass writes.
string matvec_q8_add(int rows, int cols, XFormat xf, XFormat rf, XFormat of, bool wrow) {
    need_shape("matvec_q8_add", rows, cols, 4);
    const int axw = x_texels(cols, xf);
    const string ROWS = to_string(rows), COLS4 = to_string(cols / 4), AXW = to_string(axw);
    const string WD = wrow ? wrow_scale(rows) : "";
    const string SC = wrow ? "wsr(r)" : "ws";
    if (xf == XFormat::I16_2 && rf == XFormat::I16_1 && of == XFormat::I16_1) {
        // Inline form: VC4 compiles this noticeably faster than the generic
        // helper-based version (the helper takes two texel fetches as arguments).
        return "precision highp float;uniform sampler2D W,X,R;uniform float ws;" + WD +
               kDec16A + kDec16B +
               // `dr` was this kernel's own q16 decode with the pre-6234328
               // rail; the raw form is xformat's now.
               "void main(){int r=int(gl_FragCoord.x);float s=0.0;"
               "for(int q=0;q<" + COLS4 + ";q++){"
               "vec4 c=texture2D(W,vec2((float(q)+0.5)/float(" + COLS4 + "),"
               "(float(r)+0.5)/float(" + ROWS + ")));"
               "vec4 w=c*255.0-128.0;"
               "vec4 xa=texture2D(X,vec2((float(2*q)+0.5)/float(" + AXW + "),0.5));"
               "vec4 xb=texture2D(X,vec2((float(2*q+1)+0.5)/float(" + AXW + "),0.5));"
               "s+=w.x*dA(xa)+w.y*dB(xa)+w.z*dA(xb)+w.w*dB(xb);}"
               "float v=clamp(floor(s*" + SC + "+0.5),-32768.0,32767.0);"
               "vec4 rc=texture2D(R,vec2((float(r)+0.5)/float(" + ROWS + "),0.5));"
               "float oq=v+x_q16raw_at(rc.rg);"
               "gl_FragColor=vec4(x_q16enc_at(oq/256.0,256.0),0.0,1.0);}";
    }
    const string ST = (of == rf) ? std::string("YST1Q") : std::string("xs1");
    return head(xf) + x_residual_glsl(rf) + (of == rf ? std::string() : x_store_glsl(of)) +
        "uniform sampler2D W,X,R;uniform float ws;" + WD +
        "void main(){int r=int(gl_FragCoord.x);float s=0.0;"
        "for(int q=0;q<" + COLS4 + ";q++){"
        "vec4 c=texture2D(W,vec2((float(q)+0.5)/float(" + COLS4 + "),"
        "(float(r)+0.5)/float(" + ROWS + ")));"
        "vec4 w=c*255.0-128.0;"
        "vec4 x=X4Q(X,q*4," + AXW + ".0);"
        "s+=w.x*x.x+w.y*x.y+w.z*x.z+w.w*x.w;}"
        "float res=Y1Q(R,r," + to_string(x_texels(rows, rf)) + ".0);"
        "gl_FragColor=" + ST + "(s*" + SC + "+res);}";
}

// The matvec-add for one row of a batch context plane: X is read at the row
// `xr` (a normalized coordinate) while the residual R stays this position's
// one-row target.  The arithmetic and the single encode are matvec_q8_add's;
// only X's row moves, which is what lets the v pass write one context plane
// and the wo add read row b of it.  I16_2 X only (the v5 activation stream):
// any other format returns an empty string and the caller keeps the serial
// kernel.
string matvec_q8_add_xrow(int rows, int cols, XFormat xf, XFormat rf, XFormat of, bool wrow) {
    if (xf != XFormat::I16_2) return string();
    need_shape("matvec_q8_add_xrow", rows, cols, 4);
    const int axw = x_texels(cols, xf);
    const string ROWS = to_string(rows), COLS4 = to_string(cols / 4), AXW = to_string(axw);
    const string WD = wrow ? wrow_scale(rows) : "";
    const string SC = wrow ? "wsr(r)" : "ws";
    const string ST = (of == rf) ? std::string("YST1Q") : std::string("xs1");
    return head(xf) + x_residual_glsl(rf) + (of == rf ? std::string() : x_store_glsl(of)) +
        "uniform sampler2D W,X,R;uniform float ws;uniform float xr;" + WD +
        "vec2 X2R(int b){return x_i16pairq(texture2D(X,vec2((float(b/2)+0.5)/float(" + AXW +
        "),xr)));}"
        "void main(){int r=int(gl_FragCoord.x);float s=0.0;"
        "for(int q=0;q<" + COLS4 + ";q++){"
        "vec4 c=texture2D(W,vec2((float(q)+0.5)/float(" + COLS4 + "),"
        "(float(r)+0.5)/float(" + ROWS + ")));"
        "vec4 w=c*255.0-128.0;"
        "vec2 p0=X2R(q*4),p1=X2R(q*4+2);"
        "s+=w.x*p0.x+w.y*p0.y+w.z*p1.x+w.w*p1.y;}"
        "float res=Y1Q(R,r," + to_string(x_texels(rows, rf)) + ".0);"
        "gl_FragColor=" + ST + "(s*" + SC + "+res);}";
}

// `bias` folds a separate `bias_add` pass into this one.  The bias rides the
// output row, so the two rows a fragment writes are two reads of the bias plane
// and no extra draw is issued.  It is **not** byte-identical to a `bias_add`
// after the matvec: the sum rounds once here and twice there, by up to 1/256.
string matvec_q8_pair(int rows, int cols, XFormat xf, bool wrow) {
    need_shape("matvec_q8_pair", rows, cols, 4);
    const int axw = x_texels(cols, xf);
    const string ROWS = to_string(rows), COLS4 = to_string(cols / 4), AXW = to_string(axw);
    const string WD = wrow ? (wrow_scale(rows, "WS1", "wsr1", "ws1") +
                              wrow_scale(rows, "WS2", "wsr2", "ws2")) : "";
    const string SC1 = wrow ? "wsr1(r)" : "ws1";
    const string SC2 = wrow ? "wsr2(r)" : "ws2";
    if (xf == XFormat::I16_2) {
        return "precision highp float;uniform sampler2D W1,W2,X;uniform float ws1,ws2;" + WD +
               kDec16A + kDec16B
               + kEnc16Mul +
               "void main(){int r=int(gl_FragCoord.x);float s1=0.0,s2=0.0;"
               "for(int q=0;q<" + COLS4 + ";q++){"
               "vec4 c1=texture2D(W1,vec2((float(q)+0.5)/float(" + COLS4 + "),"
               "(float(r)+0.5)/float(" + ROWS + ")));"
               "vec4 c2=texture2D(W2,vec2((float(q)+0.5)/float(" + COLS4 + "),"
               "(float(r)+0.5)/float(" + ROWS + ")));"
               "vec4 w1=c1*255.0-128.0;vec4 w2=c2*255.0-128.0;"
               "vec4 xa=texture2D(X,vec2((float(2*q)+0.5)/float(" + AXW + "),0.5));"
               "vec4 xb=texture2D(X,vec2((float(2*q+1)+0.5)/float(" + AXW + "),0.5));"
               "float a0=dA(xa),a1=dB(xa),a2=dA(xb),a3=dB(xb);"
               "s1+=w1.x*a0+w1.y*a1+w1.z*a2+w1.w*a3;"
               "s2+=w2.x*a0+w2.y*a1+w2.z*a2+w2.w*a3;}"
               "vec2 p1=enc16(s1," + SC1 + "),p2=enc16(s2," + SC2 + ");"
               "gl_FragColor=vec4(p1.x,p1.y,p2.x,p2.y);}";
    }
    return head(xf) +
        "uniform sampler2D W1,W2,X;uniform float ws1,ws2;" + WD +
        "void main(){int r=int(gl_FragCoord.x);float s1=0.0,s2=0.0;"
        "for(int q=0;q<" + COLS4 + ";q++){"
        "vec4 c1=texture2D(W1,vec2((float(q)+0.5)/float(" + COLS4 + "),"
        "(float(r)+0.5)/float(" + ROWS + ")));"
        "vec4 c2=texture2D(W2,vec2((float(q)+0.5)/float(" + COLS4 + "),"
        "(float(r)+0.5)/float(" + ROWS + ")));"
        "vec4 w1=c1*255.0-128.0;vec4 w2=c2*255.0-128.0;"
        "vec4 x=X4Q(X,q*4," + AXW + ".0);"
        "s1+=w1.x*x.x+w1.y*x.y+w1.z*x.z+w1.w*x.w;"
        "s2+=w2.x*x.x+w2.y*x.y+w2.z*x.z+w2.w*x.w;}"
        "gl_FragColor=x_st2q(s1*" + SC1 + ",s2*" + SC2 + ");}";
}

// Two-position gate packing (WORKLOG item 7b).  One fragment evaluates one
// gate row for BOTH positions: the two weight texels (W1 and W3, row r) are
// fetched once and each feeds two activation quads, so a weight byte is used
// twice and the weight traffic per position halves.  A fragment writes one
// RGBA8 texel, i.e. two q16 values, which is one row for two positions - that
// is why this kernel is one row per fragment (viewport rows wide) and not the
// row pair the single-position kernel uses: four q16 would need two texels and
// vc4 has no MRT.  The activation input is one texture holding position A in
// [0,axw) and position B in [axw,2*axw); the output is the P2 layout
// (xformat.h).  Per (row, position) the fetch order, the four MACs and the
// qz/sl/encode steps are the same operations in the same order as
// matvec_q8_pair_swiglu, so the bytes must match two single-position draws.
string matvec_q8_gate2(int rows, int cols) {
    need_shape("matvec_q8_gate2", rows, cols, 4);
    const int axw = x_texels(cols, XFormat::I16_2);
    const string ROWS = to_string(rows), COLS4 = to_string(cols / 4);
    const string AXW = to_string(axw), AXW2 = to_string(2 * axw);
    const string WR = "vec2((float(q)+0.5)/float(" + COLS4 + "),"
                      "(float(r)+0.5)/float(" + ROWS + "))";
    return head(XFormat::I16_2) + x_pair2_glsl() +
        "uniform sampler2D W1,W2,X;uniform float ws1,ws2;"
               + kDec16A + kDec16B
               + qz_sl() +
        "void main(){int r=int(gl_FragCoord.x);"
        "float s10=0.0,s20=0.0,s11=0.0,s21=0.0;"
        "for(int q=0;q<" + COLS4 + ";q++){"
        "vec4 xa=texture2D(X,vec2((float(2*q)+0.5)/float(" + AXW2 + "),0.5));"
        "vec4 xb=texture2D(X,vec2((float(2*q+1)+0.5)/float(" + AXW2 + "),0.5));"
        "vec4 xc=texture2D(X,vec2((float(2*q+" + AXW + ")+0.5)/float(" + AXW2 + "),0.5));"
        "vec4 xd=texture2D(X,vec2((float(2*q+" + AXW + "+1)+0.5)/float(" + AXW2 + "),0.5));"
        "float a0=dA(xa),a1=dB(xa),a2=dA(xb),a3=dB(xb);"
        "float b0=dA(xc),b1=dB(xc),b2=dA(xd),b3=dB(xd);"
        "vec4 c=texture2D(W1," + WR + ");vec4 w=c*255.0-128.0;"
        "s10+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
        "s11+=w.x*b0+w.y*b1+w.z*b2+w.w*b3;"
        "c=texture2D(W2," + WR + ");w=c*255.0-128.0;"
        "s20+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
        "s21+=w.x*b0+w.y*b1+w.z*b2+w.w*b3;}"
        "gl_FragColor=x_p2_st(sl(qz(s10*ws1),qz(s20*ws2)),"
        "sl(qz(s11*ws1),qz(s21*ws2)));}";
}

// Two-position w2 matvec: one fragment evaluates output row r for both
// positions.  The P2 gate output gives .rg = position A and .ba = position B
// for the same column, so a four-weight texel needs four P2 texels and feeds
// eight MACs (four per position): the weight byte is used twice.  The output
// is the P2 layout, which the CPU read-back deinterleaves.
string matvec_q8_p2(int rows, int cols, bool wrow) {
    need_shape("matvec_q8_p2", rows, cols, 4);
    const string ROWS = to_string(rows), COLS4 = to_string(cols / 4);
    const string CW = to_string(cols);
    // One fragment is one output row for BOTH positions, so the row scale is a
    // single value and one fetch; there is no row pair to read here.
    const string WD = wrow ? wrow_scale(rows) : "";
    const string SP = wrow ? "float s0=wsr(r);" : "";
    const string SC = wrow ? "s0" : "ws";
    return head(XFormat::I16_2) + x_pair2_glsl() +
        "uniform sampler2D W,X;uniform float ws;"
        + (wrow ? "\n" : "") + WD +
        "void main(){int r=int(gl_FragCoord.x);" + SP + "float sa=0.0,sb=0.0;"
        "for(int q=0;q<" + COLS4 + ";q++){"
        "vec4 c=texture2D(W,vec2((float(q)+0.5)/float(" + COLS4 + "),"
        "(float(r)+0.5)/float(" + ROWS + ")));"
        "vec4 w=c*255.0-128.0;"
        "vec4 t0=texture2D(X,vec2((float(4*q)+0.5)/float(" + CW + "),0.5));"
        "vec4 t1=texture2D(X,vec2((float(4*q+1)+0.5)/float(" + CW + "),0.5));"
        "vec4 t2=texture2D(X,vec2((float(4*q+2)+0.5)/float(" + CW + "),0.5));"
        "vec4 t3=texture2D(X,vec2((float(4*q+3)+0.5)/float(" + CW + "),0.5));"
        "float a0=x_p2_a(t0),a1=x_p2_a(t1),a2=x_p2_a(t2),a3=x_p2_a(t3);"
        "float b0=x_p2_b(t0),b1=x_p2_b(t1),b2=x_p2_b(t2),b3=x_p2_b(t3);"
        "sa+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
        "sb+=w.x*b0+w.y*b1+w.z*b2+w.w*b3;}"
        "gl_FragColor=x_p2_stq(sa*" + SC + ",sb*" + SC + ");}";
}


// The packed gate on the P2 FFN input: four activation texels per iteration,
// each carrying one value per position, so the fetch count and the MAC order
// are exactly those of matvec_q8_gate2 and the output bytes match it.
string matvec_q8_gate2_p2(int rows, int cols, bool wrow) {
    need_shape("matvec_q8_gate2_p2", rows, cols, 4);
    const string ROWS = to_string(rows), COLS4 = to_string(cols / 4);
    const string CW = to_string(cols);
    const string WR = "vec2((float(q)+0.5)/float(" + COLS4 + ")," 
                      "(float(r)+0.5)/float(" + ROWS + "))";
    // Two different planes, i.e. two samplers: that is fine on VC4 (the
    // undefined case is two fetches from the *same* sampler).
    const string WD = wrow ? (wrow_scale(rows, "WS1", "wsr1", "ws1") +
                              wrow_scale(rows, "WS2", "wsr2", "ws2")) : "";
    const string SP = wrow ? "float s1=wsr1(r),s2=wsr2(r);" : "";
    const string C1 = wrow ? "s1" : "ws1", C2 = wrow ? "s2" : "ws2";
    // The scale uniforms have to be declared before the helpers that read
    // them (GLSL is not hoisted), which is why WD comes after this string.
    return head(XFormat::I16_2) + x_pair2_glsl() +
        "uniform sampler2D W1,W2,X;uniform float ws1,ws2;" + WD + qz_sl() +
        "void main(){int r=int(gl_FragCoord.x);" + SP + 
        "float s10=0.0,s20=0.0,s11=0.0,s21=0.0;"
        "for(int q=0;q<" + COLS4 + ";q++){"
        "vec4 t0=texture2D(X,vec2((float(4*q)+0.5)/float(" + CW + "),0.5));"
        "vec4 t1=texture2D(X,vec2((float(4*q+1)+0.5)/float(" + CW + "),0.5));"
        "vec4 t2=texture2D(X,vec2((float(4*q+2)+0.5)/float(" + CW + "),0.5));"
        "vec4 t3=texture2D(X,vec2((float(4*q+3)+0.5)/float(" + CW + "),0.5));"
        "float a0=x_p2_a(t0),a1=x_p2_a(t1),a2=x_p2_a(t2),a3=x_p2_a(t3);"
        "float b0=x_p2_b(t0),b1=x_p2_b(t1),b2=x_p2_b(t2),b3=x_p2_b(t3);"
        "vec4 c=texture2D(W1," + WR + ");vec4 w=c*255.0-128.0;"
        "s10+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
        "s11+=w.x*b0+w.y*b1+w.z*b2+w.w*b3;"
        "c=texture2D(W2," + WR + ");w=c*255.0-128.0;"
        "s20+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
        "s21+=w.x*b0+w.y*b1+w.z*b2+w.w*b3;}"
        "gl_FragColor=x_p2_st(sl(qz(s10*" + C1 + "),qz(s20*" + C2 + ")),"
        "sl(qz(s11*" + C1 + "),qz(s21*" + C2 + ")));}";
}

// BiCrossGate's last matvec: up(x) with the gate's projection store folded in.
//
// The block used to run `mul2` as its own pass -- gate[i]*up[i] into the FFN
// stream -- and on VC4 a pass costs ~1 ms whatever it carries, so folding it
// into the consumer is the only way to stop paying for it
// (docs/miniyuanyuan.md, "What a pass costs").  This is
// matvec_q8_pair_swiglu's text with the second *weight* replaced by the first
// operand's *store*: one fragment still writes two hidden values per texel, the
// dot product is still q16 units, and `sl()` becomes a plain multiply because
// the gate needs no SiLU.
//
// The 1/256 is not a magic scale.  `qz(s*ws)` is the row's dot in q16 units,
// `x_projdec` returns the real value `x_projenc` stored, and q16 x real / 256 is
// therefore the product in activation units -- the number `mul2` wrote and the
// one `down` reads.  Both operands sit on the 1/256 lattice either way, so this
// is the same product, computed one pass earlier.
string matvec_q8_p2_add_p2(int rows, int cols, bool wrow) {
    need_shape("matvec_q8_p2_add_p2", rows, cols, 4);
    const string ROWS = to_string(rows), COLS4 = to_string(cols / 4), CW = to_string(cols);
    const string WD = wrow ? wrow_scale(rows) : "";
    const string SP = wrow ? "float s0=wsr(r);" : "";
    const string SC = wrow ? "s0" : "ws";
    return head(XFormat::I16_2) + x_pair2_glsl() +
        "uniform sampler2D W,X,RA;uniform float ws;"
        + (wrow ? "\n" : "") + WD +
        "void main(){int r=int(gl_FragCoord.x);" + SP + "float sa=0.0,sb=0.0;"
        "for(int q=0;q<" + COLS4 + ";q++){"
        "vec4 c=texture2D(W,vec2((float(q)+0.5)/float(" + COLS4 + ")," 
        "(float(r)+0.5)/float(" + ROWS + ")));"
        "vec4 w=c*255.0-128.0;"
        "vec4 t0=texture2D(X,vec2((float(4*q)+0.5)/float(" + CW + "),0.5));"
        "vec4 t1=texture2D(X,vec2((float(4*q+1)+0.5)/float(" + CW + "),0.5));"
        "vec4 t2=texture2D(X,vec2((float(4*q+2)+0.5)/float(" + CW + "),0.5));"
        "vec4 t3=texture2D(X,vec2((float(4*q+3)+0.5)/float(" + CW + "),0.5));"
        "float a0=x_p2_a(t0),a1=x_p2_a(t1),a2=x_p2_a(t2),a3=x_p2_a(t3);"
        "float b0=x_p2_b(t0),b1=x_p2_b(t1),b2=x_p2_b(t2),b3=x_p2_b(t3);"
        "sa+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
        "sb+=w.x*b0+w.y*b1+w.z*b2+w.w*b3;}"
        "vec4 rc=texture2D(RA,vec2((float(r)+0.5)/float(" + ROWS + "),0.5));"
        "gl_FragColor=x_p2_stq(sa*" + SC + "+x_p2_a(rc),sb*" + SC + "+x_p2_b(rc));}";
}


// Two-position w2 with the residual add (step 7c).  The single-position path
// adds the residual *before* rounding (enc16(s*ws+res)); rounding the matvec
// first and adding afterwards is not the same expression and it shows: at
// layer 0 of MiniMind3 (token 0) 2 of 768 q16 values moved by one LSB, where
// the float sum lands inside one ULP of a 0.5 boundary.  So the add has to
// happen inside the kernel, in the same expression order as the serial path.
string matvec_q8_p2_add(int rows, int cols, XFormat rf, bool wrow) {
    need_shape("matvec_q8_p2_add", rows, cols, 4);
    const string ROWS = to_string(rows), COLS4 = to_string(cols / 4), CW = to_string(cols);
    const string RW = to_string(x_texels(rows, rf));
    const string WD = wrow ? wrow_scale(rows) : "";
    const string SP = wrow ? "float s0=wsr(r);" : "";
    const string SC = wrow ? "s0" : "ws";
    return head(XFormat::I16_2) + x_pair2_glsl(rf) + x_residual_glsl(rf) +
        "uniform sampler2D W,X,RA,RB;uniform float ws;"
        + (wrow ? "\n" : "") + WD +
        "void main(){int r=int(gl_FragCoord.x);" + SP + "float sa=0.0,sb=0.0;"
        "for(int q=0;q<" + COLS4 + ";q++){"
        "vec4 c=texture2D(W,vec2((float(q)+0.5)/float(" + COLS4 + ")," 
        "(float(r)+0.5)/float(" + ROWS + ")));"
        "vec4 w=c*255.0-128.0;"
        "vec4 t0=texture2D(X,vec2((float(4*q)+0.5)/float(" + CW + "),0.5));"
        "vec4 t1=texture2D(X,vec2((float(4*q+1)+0.5)/float(" + CW + "),0.5));"
        "vec4 t2=texture2D(X,vec2((float(4*q+2)+0.5)/float(" + CW + "),0.5));"
        "vec4 t3=texture2D(X,vec2((float(4*q+3)+0.5)/float(" + CW + "),0.5));"
        "float a0=x_p2_a(t0),a1=x_p2_a(t1),a2=x_p2_a(t2),a3=x_p2_a(t3);"
        "float b0=x_p2_b(t0),b1=x_p2_b(t1),b2=x_p2_b(t2),b3=x_p2_b(t3);"
        "sa+=w.x*a0+w.y*a1+w.z*a2+w.w*a3;"
        "sb+=w.x*b0+w.y*b1+w.z*b2+w.w*b3;}"
        "float ra=Y1Q(RA,r," + RW + ".0),rb=Y1Q(RB,r," + RW + ".0);"
        "gl_FragColor=x_p2_stq(sa*" + SC + "+ra,sb*" + SC + "+rb);}";
}
