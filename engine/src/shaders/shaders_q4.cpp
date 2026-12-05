#include "shaders_internal.h"
#include "shaders/shaders.h"
#include "gpu/gpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using std::string;
using std::to_string;

namespace {
static string q4_xsum() {
    return "xsum+=xa.x+xa.y+xa.z+xa.w+xb.x+xb.y+xb.z+xb.w;";
}
}  // namespace

// Q4_FMT=rgba4 (default off): the same fused gate with the INT4 matrices bound
// as 4-bit texels.  Four weights per texel and *no decode at all* -- the
// sampler returns n/15, the group scale carries the 15, and the four weights of
// a texel come back in reverse column order, so each texel pairs with
// `xa.wzyx`.  It exists because the packed gate is 143 ms of a 286 ms q4 token
// and only ~32 ms of that is the floor chain (Q4_NOUNPACK): the rest is eight
// scalar taps and an eight-term scalar dot per texel, which is the shape a
// four-lane texel does not need.
// The flat-loop rewrite HELPED the gate (a pair kernel: 8 weight fetches and
// four accumulators per inner iteration) but HURT the single-row qkv and
// w2/wo kernels (2 fetches, one accumulator): measured on the Pi Zero
// 2026-11-16, all-flat 197.5 ms/token against gate-only-flat 185.0 and
// all-nested 227.3 -- the qkv/w2 flat form is ~12.5 ms/token slower than
// nested, so the kept w2 builder stays nested by default.  Q4_W2_FLAT=1 opts
// into the flat form (kept as the measurement arm that produced the negative
// result); the gate's flat arm went with the 4x4 gate when it moved to the
// generator (2026-12-03).
static bool q4w2_flat(){ return getenv("Q4_W2_FLAT") != nullptr; }

// Flat 8-wide w2/wo residual-add matvec, byte-identical to the nested
// matvec_i4_add_4x4.  Keeps the generic X4Q activation decode (this kernel
// never used the inline dA/dB form) and the residual add.  Same per-group
// conditional float structure as the flat qkv/gate.
static string i4_w2_flat(int rows, int cols, XFormat xf, XFormat rf, XFormat of) {
    const int texw = cols / 4;
    const int groups = (cols + 31) / 32;
    const int axw = x_texels(cols, xf);
    const string ROWS = to_string(rows), GROUPS = to_string(groups),
                 TEXW = to_string(texw), ITERS = to_string(cols / 8), AXW = to_string(axw);
    const string ST = (of == rf) ? std::string("YST1Q") : std::string("xs1");
    return head(xf) + x_residual_glsl(rf) + (of == rf ? std::string() : x_store_glsl(of)) +
        "uniform sampler2D W,P,X,R;uniform float ps;"
        "void main(){int r=int(gl_FragCoord.x);float s=0.0;"
        "float vr=(float(r)+0.5)/float(" + ROWS + "),itw=1.0/float(" + TEXW + ");"
        "float sc=0.0,mn=0.0,d=0.0,xsum=0.0;"
        "for(int q=0;q<" + ITERS + ";q++){"
        "int g=q/4;"
        "if(q-g*4==0){"
        "d=0.0;xsum=0.0;"
        "vec4 p=texture2D(P,vec2((float(g)+0.5)/float(" + GROUPS + "),vr));"
        "float u=65280.0*15.0*ps,v=255.0*15.0*ps;"
        "sc=p.r*u+p.g*v;mn=x_i16raw(p.ba)*ps;}"
        "int c=q*8;"
        "vec4 xa=X4Q(X,c," + AXW + ".0);"
        "vec4 xb=X4Q(X,c+4," + AXW + ".0);"
        + q4_xsum() +
        "float c0=(float(q*2)+0.5)*itw,c1=c0+itw;"
        "vec4 w0=texture2D(W,vec2(c0,vr)),w1=texture2D(W,vec2(c1,vr));"
        "d+=w0.x*xa.x+w0.y*xa.y+w0.z*xa.z+w0.w*xa.w+w1.x*xb.x+w1.y*xb.y+w1.z*xb.z+w1.w*xb.w;"
        "if(q-g*4==3){s+=sc*d+mn*xsum;}}"
        "float res=Y1Q(R,r," + to_string(x_texels(rows, rf)) + ".0);"
        "gl_FragColor=" + ST + "(s+res);}";
}

string matvec_i4_add_4x4(int rows, int cols, XFormat xf, XFormat rf, XFormat of) {
    need_shape("matvec_i4_add_4x4", rows, cols, 32);
    if (q4w2_flat()) return i4_w2_flat(rows, cols, xf, rf, of);
    const int texw = cols / 4;
    const int groups = (cols + 31) / 32;
    const int axw = x_texels(cols, xf);
    const string ROWS = to_string(rows), GROUPS = to_string(groups), TEXW = to_string(texw);
    const string MA = "+mn*xsum";
    const string ST = (of == rf) ? std::string("YST1Q") : std::string("xs1");
    return head(xf) + x_residual_glsl(rf) + (of == rf ? std::string() : x_store_glsl(of)) +
        "uniform sampler2D W,P,X,R;uniform float ps;"
        "void main(){int r=int(gl_FragCoord.x);float s=0.0;"
        "float vr=(float(r)+0.5)/float(" + ROWS + "),itw=1.0/float(" + TEXW + ");"
        "for(int g=0;g<" + GROUPS + ";g++){"
        "vec4 p=texture2D(P,vec2((float(g)+0.5)/float(" + GROUPS + "),vr));"
        "float u=65280.0*15.0*ps,v=255.0*15.0*ps;"
        "float sc=p.r*u+p.g*v,mn=x_i16raw(p.ba)*ps;"
        "float xsum=0.0,d=0.0;"
        "for(int t=0;t<4;t++){int c=g*32+t*8;"
        "vec4 xa=X4Q(X,c," + to_string(axw) + ".0);"
        "vec4 xb=X4Q(X,c+4," + to_string(axw) + ".0);"
        + q4_xsum() +
        "float c0=(float(g*8+t*2)+0.5)*itw,c1=c0+itw;"
        "vec4 w0=texture2D(W,vec2(c0,vr)),w1=texture2D(W,vec2(c1,vr));"
        "d+=w0.x*xa.x+w0.y*xa.y+w0.z*xa.z+w0.w*xa.w+w1.x*xb.x+w1.y*xb.y+w1.z*xb.z+w1.w*xb.w;}"
        "s+=sc*d" + MA + ";}"
        "float res=Y1Q(R,r," + to_string(x_texels(rows, rf)) + ".0);"
        "gl_FragColor=" + ST + "(s+res);}";
}

