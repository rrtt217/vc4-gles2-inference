// MMAD LoRA low-rank passes.
//
// A LoRA projection adds scale * B * (A * x) to an existing linear projection.
// The fused GPU layer loop keeps the frozen base weights in their own textures;
// these builders add the adapter's rank-sized arithmetic without touching them.
// Each builder reads A/B as exact F32 textures (one value a texel) so a packed
// adapter's decoded floats are used verbatim; the activation and output streams
// keep the container's existing XFormat codecs.

#include "shaders_internal.h"
#include "shaders/shaders.h"
#include "core/xformat.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

using std::string;
using std::to_string;

namespace {

string hsample(const string& idx) {
    return "x_f32(texture2D(H,vec2((float(" + idx + ")+0.5)/HW,0.5)))";
}

string bsample(const string& row, const string& r, int bw, int bh) {
    return "x_f32(texture2D(B,vec2((float(" + r + ")+0.5)/float(" + to_string(bw) +
           "),(float(" + row + ")+0.5)/float(" + to_string(bh) + "))))";
}

}  // namespace

string lora_a_shader(int cols, int total_rank, XFormat xf) {
    const string C = to_string(cols);
    const string R = to_string(total_rank);
    const string XTW = to_string(x_texels(cols, xf)) + ".0";
    string s = frag_prec() + x_glsl(xf) + x_codec_glsl(XFormat::F32);
    s += "uniform sampler2D A;\nuniform sampler2D X;\n";
    s += "void main(){\n int r=int(gl_FragCoord.x);\n float acc=0.0;\n";
    const int full = (cols / 4) * 4;
    if (full > 0) {
        s += " for(int j=0;j<" + to_string(full) + ";j+=4){\n";
        for (int k = 0; k < 4; ++k) {
            const string jk = "j+" + to_string(k);
            s += "  float a" + to_string(k) + "=x_f32(texture2D(A,vec2((float(" + jk +
                 ")+0.5)/float(" + C + "),(float(r)+0.5)/float(" + R + "))));\n";
        }
        s += "  vec4 xv=X4(X,j," + XTW + ");\n";
        s += "  acc+=a0*xv.x+a1*xv.y+a2*xv.z+a3*xv.w;\n }\n";
    }
    for (int j = full; j < cols; ++j) {
        const string jj = to_string(j);
        s += " acc+=x_f32(texture2D(A,vec2((float(" + jj + ")+0.5)/float(" + C +
             "),(float(r)+0.5)/float(" + R + "))))*X1(X," + jj + "," + XTW + ");\n";
    }
    s += " gl_FragColor=x_f32enc(acc);\n}\n";
    return s;
}

string lora_res_shader(int rows, int rank, XFormat rf) {
    if (x_per_texel(rf) != 1 && x_per_texel(rf) != 2) {
        fprintf(stderr, "lora_res_shader: residual format %s is not supported\n",
                x_format_name(rf));
        abort();
    }
    const string RW = to_string(x_texels(rows, rf)) + ".0";
    const string ROWS = to_string(rows);
    const string RANK = to_string(rank);
    string s = frag_prec() + x_glsl(rf) + x_codec_glsl(XFormat::F32);
    s += "uniform sampler2D H;\nuniform sampler2D B;\nuniform sampler2D R;\n"
         "uniform float scale;\nuniform float HW;\n";
    s += "float hv(int r){return " + hsample("r") + ";}\n";
    s += "float bv(int row,int r){return " +
         bsample("row", "r", rank, rows) + ";}\n";
    s += "float dv(int row){float s=0.0;for(int r=0;r<" + RANK +
         ";r++)s+=hv(r)*bv(row,r);return s*scale;}\n";
    if (x_per_texel(rf) == 1) {
        s += "void main(){int i=int(gl_FragCoord.x);"
             "float y=X1(R,i," + RW + ")+dv(i);gl_FragColor=XST1(y);}\n";
    } else {
        s += "void main(){int t=int(gl_FragCoord.x);int i0=2*t;int i1=i0+1;"
             "float y0=X1(R,i0," + RW + ")+dv(i0);"
             "float y1=X1(R,i1," + RW + ")+dv(i1);"
             "gl_FragColor=XST2(y0,y1);}\n";
    }
    return s;
}

string lora_ffn_shader(int hidden, int rg, bool has_g, int ru, bool has_u,
                       XFormat out_fmt, int hs, XFormat proj_fmt) {
    const int h_g = has_g ? rg : 0;
    const int rmax = std::max(has_g ? rg : 0, has_u ? ru : 0);
    const int nmod = (has_g ? 1 : 0) + (has_u ? 1 : 0);
    // B is laid out horizontally: [gate(rank) | up(rank)] x hidden rows.
    // Stacking gate+up vertically would be 2*hidden tall and exceed VC4's
    // 2048 texel limit at SmolLM2's hidden=1536.
    const int bw = rmax * nmod;
    const int bh = hidden;
    if (rmax <= 0 || nmod <= 0) {
        fprintf(stderr, "lora_ffn_shader: no gate/up module\n");
        abort();
    }
    const string H = to_string(hidden);
    const string HD = hid_scale_def(hs), HM = hid_scale_mul(hs);
    string s = head(XFormat::I16_2) + poly_src() + x_codec_glsl(XFormat::F32) +
               x_proj_glsl(proj_fmt);
    if (out_fmt == XFormat::BF16) s += x_codec_glsl(XFormat::BF16);
    s += HD;
    s += "uniform sampler2D BASE;\nuniform sampler2D H;\nuniform sampler2D B;\n"
         "uniform float SG;\nuniform float SU;\nuniform float HW;\n";
    s += "float hv(int i){return " + hsample("i") + ";}\n";
    s += "float bv(int row,int r){return " +
         bsample("row", "r", bw, bh) + ";}\n";
    // Fuse gate/up LoRA delta + SwiGLU into one pass writing directly to ffn_h_:
    // both base rows are fetched unconditionally and combined straight-line,
    // avoiding the intermediate 2-row FBO and cutting 5 draws/layer to 1.
    s += "float yat(int i){"
         "vec2 u1=vec2((float(i)+0.5)/float(" + H + "),0.25);"
         "vec2 u2=vec2((float(i)+0.5)/float(" + H + "),0.75);"
         "float g=x_projdec(texture2D(BASE,u1));"
         "float u=x_projdec(texture2D(BASE,u2));";
    if (has_g) {
        s += "float sg=0.0;for(int r=0;r<" + to_string(rg) +
             ";r++)sg+=hv(" + to_string(0) + "+r)*bv(i," + to_string(0) +
             "+r);g+=sg*SG;";
    }
    if (has_u) {
        s += "float su=0.0;for(int r=0;r<" + to_string(ru) +
             ";r++)su+=hv(" + to_string(h_g) + "+r)*bv(i," +
             to_string(has_g ? rmax : 0) + "+r);u+=su*SU;";
    }
    s += "return (g/(1.0+" + EXP("-g") + "))*u;}\n";
    switch (out_fmt) {
        case XFormat::F32:
            s += "void main(){int i=int(gl_FragCoord.x);"
                 "gl_FragColor=x_f32enc(yat(i)" + HM + ");}\n";
            break;
        case XFormat::BF16:
            s += "void main(){int t=int(gl_FragCoord.x);int i0=2*t;"
                 "gl_FragColor=x_bf16enc2(yat(i0)" + HM + ",yat(i0+1)" + HM + ");}\n";
            break;
        case XFormat::I8_4:
            s += "void main(){int t=int(gl_FragCoord.x);int i0=4*t;"
                 "gl_FragColor=x_i8enc4(yat(i0)" + HM + ",yat(i0+1)" + HM +
                 ",yat(i0+2)" + HM + ",yat(i0+3)" + HM + ");}\n";
            break;
        case XFormat::I16_2:
            s += "void main(){int t=int(gl_FragCoord.x);int i0=2*t;"
                 "gl_FragColor=x_st2(yat(i0)" + HM + ",yat(i0+1)" + HM + ");}\n";
            break;
        case XFormat::I16_1:
        case XFormat::I24_1:
        case XFormat::S24_1:
            fprintf(stderr, "lora_ffn_shader: unsupported output format %s\n",
                    x_format_name(out_fmt));
            abort();
    }
    return s;
}

string lora_qkv_shader(int dim, int kv_dim, bool has_q, int rq, bool has_k, int rk,
                       bool has_v, int rv, bool pair_layout, XFormat proj_fmt) {
    const int qdim = dim, kdim = kv_dim, vdim = kv_dim;
    const int qkv_rows = qdim + kdim + vdim;
    const int qkv_w = pair_layout ? (qkv_rows + 1) / 2 : qkv_rows;
    const int rmax = std::max(has_q ? rq : 0, std::max(has_k ? rk : 0, has_v ? rv : 0));
    const int bh = (has_q ? qdim : 0) + (has_k ? kdim : 0) + (has_v ? vdim : 0);
    if (rmax <= 0 || bh <= 0) {
        fprintf(stderr, "lora_qkv_shader: no q/k/v module\n");
        abort();
    }
    const int hq = 0;
    const int hk = has_q ? rq : 0;
    const int hv = hk + (has_k ? rk : 0);
    const int bq = 0;
    const int bk = has_q ? qdim : 0;
    const int bv = bk + (has_k ? kdim : 0);
    string s = frag_prec() + x_codec_glsl(XFormat::F32);
    s += pair_layout ? x_scaled_glsl() : x_proj_glsl(proj_fmt);
    s += "uniform sampler2D Q;\nuniform sampler2D H;\nuniform sampler2D B;\n"
         "uniform float SQ;\nuniform float SK;\nuniform float SV;\nuniform float HW;\n";
    s += "float hv(int i){return " + hsample("i") + ";}\n";
    s += "float bv(int row,int r){return " +
         bsample("row", "r", rmax, bh) + ";}\n";
    s += "float drow(int row){float s=0.0;";
    if (has_q) {
        s += "if(row<" + to_string(qdim) + "){float t=0.0;for(int r=0;r<" +
             to_string(rq) + ";r++)t+=hv(" + to_string(hq) + "+r)*bv(" +
             to_string(bq) + "+row,r);s=t*SQ;}";
    }
    if (has_k) {
        s += "if(row>=" + to_string(qdim) + " && row<" + to_string(qdim + kdim) +
             "){int j=row-" + to_string(qdim) + ";float t=0.0;for(int r=0;r<" +
             to_string(rk) + ";r++)t+=hv(" + to_string(hk) + "+r)*bv(" +
             to_string(bk) + "+j,r);s=t*SK;}";
    }
    if (has_v) {
        s += "if(row>=" + to_string(qdim + kdim) + " && row<" + to_string(qkv_rows) +
             "){int j=row-" + to_string(qdim + kdim) + ";float t=0.0;for(int r=0;r<" +
             to_string(rv) + ";r++)t+=hv(" + to_string(hv) + "+r)*bv(" +
             to_string(bv) + "+j,r);s=t*SV;}";
    }
    s += "return s;}\n";
    if (pair_layout) {
        s += "void main(){int t=int(gl_FragCoord.x);int i0=2*t;int i1=i0+1;"
             "vec4 c=texture2D(Q,vec2((float(t)+0.5)/float(" + to_string(qkv_w) +
             "),0.5));"
             "float q0=x_q16raw_at(c.rg);float q1=x_q16raw_at(c.ba);"
             "float d0=drow(i0);float d1=(i1<" + to_string(qkv_rows) +
             ")?drow(i1):0.0;"
             "vec2 e0=x_q16enc_at(q0/256.0+d0,256.0);"
             "vec2 e1=x_q16enc_at(q1/256.0+d1,256.0);"
             "gl_FragColor=vec4(e0.x,e0.y,e1.x,e1.y);}\n";
    } else {
        s += "void main(){int i=int(gl_FragCoord.x);"
             "float base=x_projdec(texture2D(Q,vec2((float(i)+0.5)/float(" +
             to_string(qkv_w) + "),0.5)));"
             "gl_FragColor=x_projenc((base+drow(i))*256.0);}\n";
    }
    return s;
}
