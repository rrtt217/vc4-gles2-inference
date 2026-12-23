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

string hsample(const string& idx, bool batched_y = false) {
    const string y = batched_y ? "(floor(gl_FragCoord.y)+0.5)/xh" : "0.5";
    return "x_f32(texture2D(H,vec2((float(" + idx + ")+0.5)/HW," + y + ")))";
}

string bsample(const string& row, const string& r, int bw, int bh) {
    return "x_f32(texture2D(B,vec2((float(" + r + ")+0.5)/float(" + to_string(bw) +
           "),(float(" + row + ")+0.5)/float(" + to_string(bh) + "))))";
}

int lora_wstep(XFormat wf) {
    if (wf == XFormat::I8_4) return 4;
    if (wf == XFormat::BF16) return 2;
    return 1;
}

int lora_rpad(int rmax, XFormat wf) {
    const int st = lora_wstep(wf);
    return ((rmax + st - 1) / st) * st;
}

string lora_wcodec(XFormat wf) {
    if (wf == XFormat::BF16) return x_codec_glsl(XFormat::BF16);
    if (wf == XFormat::I8_4) return x_scaled_glsl();
    return "";
}

// Emit rank dot-product into `acc` (already declared and initialized to 0.0)
// for packed BF16 (2/texel) or I8_4 (4/texel + uniform BS) B weights.
string emit_bdot_packed(const string& acc, const string& row_expr, int h_off,
                        int col_t, int rank, int bt, int bh, XFormat wf) {
    const string BT = to_string(bt), BH = to_string(bh);
    const string v = "(float(" + row_expr + ")+0.5)/float(" + BH + ")";
    string s;
    if (wf == XFormat::BF16) {
        const int pairs = rank / 2;
        if (pairs > 0) {
            s += "for(int t=0;t<" + to_string(pairs) + ";t++){"
                 "vec2 bp=x_bf16pair(texture2D(B,vec2((float(" + to_string(col_t) +
                 "+t)+0.5)/float(" + BT + ")," + v + ")));" +
                 acc + "+=hv(" + to_string(h_off) + "+2*t)*bp.x+hv(" +
                 to_string(h_off) + "+2*t+1)*bp.y;}";
        }
        if (rank & 1) {
            s += "{vec2 bp=x_bf16pair(texture2D(B,vec2((float(" +
                 to_string(col_t + pairs) + ")+0.5)/float(" + BT + ")," + v + ")));" +
                 acc + "+=hv(" + to_string(h_off + rank - 1) + ")*bp.x;}";
        }
        return s;
    }
    const int quads = rank / 4;
    if (quads > 0) {
        s += "for(int t=0;t<" + to_string(quads) + ";t++){"
             "vec4 bp=texture2D(B,vec2((float(" + to_string(col_t) +
             "+t)+0.5)/float(" + BT + ")," + v + "));" +
             acc + "+=hv(" + to_string(h_off) + "+4*t)*x_i8byte_at(bp.r)+"
             "hv(" + to_string(h_off) + "+4*t+1)*x_i8byte_at(bp.g)+"
             "hv(" + to_string(h_off) + "+4*t+2)*x_i8byte_at(bp.b)+"
             "hv(" + to_string(h_off) + "+4*t+3)*x_i8byte_at(bp.a);}";
    }
    const int rem = rank & 3;
    if (rem > 0) {
        static const char* comp[3] = {".r", ".g", ".b"};
        s += "{vec4 bp=texture2D(B,vec2((float(" + to_string(col_t + quads) +
             ")+0.5)/float(" + BT + ")," + v + "));";
        for (int k = 0; k < rem; ++k) {
            s += acc + "+=hv(" + to_string(h_off + quads * 4 + k) +
                 ")*x_i8byte_at(bp" + comp[k] + ");";
        }
        s += "}";
    }
    s += acc + "*=BS;";
    return s;
}

}  // namespace

string lora_a_shader(int cols, int total_rank, XFormat xf, XFormat wfmt, bool batched_y) {
    const string C = to_string(cols);
    const string R = to_string(total_rank);
    const string XTW = to_string(x_texels(cols, xf)) + ".0";
    if (batched_y && xf != XFormat::I16_2) {
        fprintf(stderr, "lora_a_shader: batched_y requires I16_2 activation, got %s\n",
                x_format_name(xf));
        abort();
    }
    const string x4_stmt = batched_y
        ? ("  vec4 xv=vec4(x_i16pair(texture2D(X,vec2((float(j/2)+0.5)/" + XTW +
           ",vy))),x_i16pair(texture2D(X,vec2((float(j/2+1)+0.5)/" + XTW + ",vy))));\n")
        : ("  vec4 xv=X4(X,j," + XTW + ");\n");
    auto x1_expr = [&](int j) -> string {
        if (!batched_y) return "X1(X," + to_string(j) + "," + XTW + ")";
        return string("x_i16(texture2D(X,vec2((float(") + to_string(j / 2) +
               ")+0.5)/" + XTW + ",vy))." + ((j & 1) ? "ba)" : "rg)");
    };
    if (wfmt == XFormat::F32) {
        string s = frag_prec() + x_glsl(xf) + x_codec_glsl(XFormat::F32);
        s += "uniform sampler2D A;\nuniform sampler2D X;\n";
        if (batched_y) s += "uniform float xh;\n";
        s += "void main(){\n int r=int(gl_FragCoord.x);\n";
        if (batched_y) s += " float vy=(floor(gl_FragCoord.y)+0.5)/xh;\n";
        s += " float acc=0.0;\n";
        const int full = (cols / 4) * 4;
        if (full > 0) {
            s += " for(int j=0;j<" + to_string(full) + ";j+=4){\n";
            for (int k = 0; k < 4; ++k) {
                const string jk = "j+" + to_string(k);
                s += "  float a" + to_string(k) + "=x_f32(texture2D(A,vec2((float(" + jk +
                     ")+0.5)/float(" + C + "),(float(r)+0.5)/float(" + R + "))));\n";
            }
            s += x4_stmt;
            s += "  acc+=a0*xv.x+a1*xv.y+a2*xv.z+a3*xv.w;\n }\n";
        }
        for (int j = full; j < cols; ++j) {
            const string jj = to_string(j);
            s += " acc+=x_f32(texture2D(A,vec2((float(" + jj + ")+0.5)/float(" + C +
                 "),(float(r)+0.5)/float(" + R + "))))*" + x1_expr(j) + ";\n";
        }
        s += " gl_FragColor=x_f32enc(acc);\n}\n";
        return s;
    }
    if (wfmt != XFormat::BF16 && wfmt != XFormat::I8_4) {
        fprintf(stderr, "lora_a_shader: unsupported weight format %s\n", x_format_name(wfmt));
        abort();
    }
    const int step = lora_wstep(wfmt);
    const string ATW = to_string((cols + step - 1) / step);
    string s = frag_prec() + x_glsl(xf) + x_codec_glsl(XFormat::F32) + lora_wcodec(wfmt);
    s += "uniform sampler2D A;\nuniform sampler2D X;\n";
    if (batched_y) s += "uniform float xh;\n";
    if (wfmt == XFormat::I8_4) s += "uniform float AS;\n";
    s += "void main(){\n int r=int(gl_FragCoord.x);\n";
    if (batched_y) s += " float vy=(floor(gl_FragCoord.y)+0.5)/xh;\n";
    s += " float acc=0.0;\n";
    const int full = (cols / 4) * 4;
    if (wfmt == XFormat::BF16) {
        if (full > 0) {
            s += " for(int j=0;j<" + to_string(full) + ";j+=4){\n";
            s += "  vec2 p0=x_bf16pair(texture2D(A,vec2((float(j/2)+0.5)/float(" + ATW +
                 "),(float(r)+0.5)/float(" + R + "))));\n";
            s += "  vec2 p1=x_bf16pair(texture2D(A,vec2((float(j/2+1)+0.5)/float(" + ATW +
                 "),(float(r)+0.5)/float(" + R + "))));\n";
            s += x4_stmt;
            s += "  acc+=p0.x*xv.x+p0.y*xv.y+p1.x*xv.z+p1.y*xv.w;\n }\n";
        }
        for (int j = full; j < cols; ++j) {
            s += " {vec2 p=x_bf16pair(texture2D(A,vec2((float(" + to_string(j / 2) +
                 ")+0.5)/float(" + ATW + "),(float(r)+0.5)/float(" + R + "))));"
                 "acc+=" + string((j & 1) ? "p.y" : "p.x") + "*" + x1_expr(j) + ";}\n";
        }
        s += " gl_FragColor=x_f32enc(acc);\n}\n";
    } else {
        if (full > 0) {
            s += " for(int j=0;j<" + to_string(full) + ";j+=4){\n";
            s += "  vec4 ap=texture2D(A,vec2((float(j/4)+0.5)/float(" + ATW +
                 "),(float(r)+0.5)/float(" + R + ")));\n";
            s += x4_stmt;
            s += "  acc+=x_i8byte_at(ap.r)*xv.x+x_i8byte_at(ap.g)*xv.y+"
                 "x_i8byte_at(ap.b)*xv.z+x_i8byte_at(ap.a)*xv.w;\n }\n";
        }
        static const char* comp[4] = {".r", ".g", ".b", ".a"};
        for (int j = full; j < cols; ++j) {
            s += " {vec4 ap=texture2D(A,vec2((float(" + to_string(j / 4) +
                 ")+0.5)/float(" + ATW + "),(float(r)+0.5)/float(" + R + ")));"
                 "acc+=x_i8byte_at(ap" + comp[j & 3] + ")*" + x1_expr(j) + ";}\n";
        }
        s += " gl_FragColor=x_f32enc(acc*AS);\n}\n";
    }
    return s;
}

string lora_res_shader(int rows, int rank, XFormat rf, XFormat wfmt, bool batched_y) {
    if (x_per_texel(rf) != 1 && x_per_texel(rf) != 2) {
        fprintf(stderr, "lora_res_shader: residual format %s is not supported\n",
                x_format_name(rf));
        abort();
    }
    if (batched_y && rf != XFormat::I24_1 && rf != XFormat::I16_2 &&
        rf != XFormat::BF16 && rf != XFormat::F32) {
        fprintf(stderr, "lora_res_shader: batched_y unsupported residual %s\n",
                x_format_name(rf));
        abort();
    }
    if (wfmt != XFormat::F32 && wfmt != XFormat::BF16 && wfmt != XFormat::I8_4) {
        fprintf(stderr, "lora_res_shader: unsupported weight format %s\n", x_format_name(wfmt));
        abort();
    }
    const string RW = to_string(x_texels(rows, rf)) + ".0";
    const string RANK = to_string(rank);
    string s = frag_prec() + x_glsl(rf) + x_codec_glsl(XFormat::F32) + lora_wcodec(wfmt);
    s += "uniform sampler2D H;\nuniform sampler2D B;\nuniform sampler2D R;\n"
         "uniform float HW;\n";
    if (batched_y) s += "uniform float xh;\n";
    if (wfmt == XFormat::I8_4) s += "uniform float BS;\n";
    s += "float hv(int r){return " + hsample("r", batched_y) + ";}\n";
    if (wfmt == XFormat::F32) {
        s += "float bv(int row,int r){return " +
             bsample("row", "r", rank, rows) + ";}\n";
        s += "float dv(int row){float s=0.0;for(int r=0;r<" + RANK +
             ";r++)s+=hv(r)*bv(row,r);return s;}\n";
    } else {
        const int bt = lora_rpad(rank, wfmt) / lora_wstep(wfmt);
        s += "float dv(int row){float s=0.0;" +
             emit_bdot_packed("s", "row", 0, 0, rank, bt, rows, wfmt) +
             "return s;}\n";
    }
    if (!batched_y) {
        if (x_per_texel(rf) == 1) {
            s += "void main(){int i=int(gl_FragCoord.x);"
                 "float y=X1(R,i," + RW + ")+dv(i);gl_FragColor=XST1(y);}\n";
        } else {
            s += "void main(){int t=int(gl_FragCoord.x);int i0=2*t;int i1=i0+1;"
                 "float y0=X1(R,i0," + RW + ")+dv(i0);"
                 "float y1=X1(R,i1," + RW + ")+dv(i1);"
                 "gl_FragColor=XST2(y0,y1);}\n";
        }
    } else if (rf == XFormat::I24_1) {
        s += "void main(){int i=int(gl_FragCoord.x);float vy=(floor(gl_FragCoord.y)+0.5)/xh;"
             "float y=x_q24(texture2D(R,vec2((float(i)+0.5)/" + RW + ",vy)))+dv(i);"
             "gl_FragColor=XST1(y);}\n";
    } else if (rf == XFormat::BF16) {
        s += "void main(){int t=int(gl_FragCoord.x);int i0=2*t;int i1=i0+1;"
             "float vy=(floor(gl_FragCoord.y)+0.5)/xh;"
             "vec2 rp=x_bf16pair(texture2D(R,vec2((float(t)+0.5)/" + RW + ",vy)));"
             "gl_FragColor=XST2(rp.x+dv(i0),rp.y+dv(i1));}\n";
    } else if (rf == XFormat::F32) {
        s += "void main(){int i=int(gl_FragCoord.x);float vy=(floor(gl_FragCoord.y)+0.5)/xh;"
             "float y=x_f32(texture2D(R,vec2((float(i)+0.5)/" + RW + ",vy)))+dv(i);"
             "gl_FragColor=XST1(y);}\n";
    } else {
        s += "void main(){int t=int(gl_FragCoord.x);int i0=2*t;int i1=i0+1;"
             "float vy=(floor(gl_FragCoord.y)+0.5)/xh;"
             "vec2 rp=x_i16pair(texture2D(R,vec2((float(t)+0.5)/" + RW + ",vy)));"
             "gl_FragColor=XST2(rp.x+dv(i0),rp.y+dv(i1));}\n";
    }
    return s;
}

string lora_ffn_shader(int hidden, int rg, bool has_g, int ru, bool has_u,
                       XFormat out_fmt, int hs, XFormat proj_fmt, XFormat wfmt, bool batched_y) {
    if (wfmt != XFormat::F32 && wfmt != XFormat::BF16 && wfmt != XFormat::I8_4) {
        fprintf(stderr, "lora_ffn_shader: unsupported weight format %s\n", x_format_name(wfmt));
        abort();
    }
    const int h_g = has_g ? rg : 0;
    const int rmax = std::max(has_g ? rg : 0, has_u ? ru : 0);
    const int nmod = (has_g ? 1 : 0) + (has_u ? 1 : 0);
    // B is laid out horizontally: [gate(rank) | up(rank)] x hidden rows.
    // Stacking gate+up vertically would be 2*hidden tall and exceed VC4's
    // 2048 texel limit at SmolLM2's hidden=1536.
    const int rpad = nmod > 0 ? lora_rpad(rmax, wfmt) : 0;
    const int bw = rpad * nmod;
    const int bh = hidden;
    if (nmod > 0 && rmax <= 0) {
        fprintf(stderr, "lora_ffn_shader: invalid gate/up rank\n");
        abort();
    }
    const string H = to_string(hidden);
    const string HD = hid_scale_def(hs), HM = hid_scale_mul(hs);
    string s = head(XFormat::I16_2) + poly_src() +
               (nmod > 0 ? x_codec_glsl(XFormat::F32) : string()) + x_proj_glsl(proj_fmt);
    if (out_fmt == XFormat::BF16 || (nmod > 0 && wfmt == XFormat::BF16)) s += x_codec_glsl(XFormat::BF16);
    if (nmod > 0 && wfmt == XFormat::I8_4) s += x_scaled_glsl();
    s += HD;
    if (batched_y) {
        s += "uniform sampler2D BG;\nuniform sampler2D BU;\nuniform float xh;\n";
    } else {
        s += "uniform sampler2D BASE;\n";
    }
    if (nmod > 0) {
        s += "uniform sampler2D H;\nuniform sampler2D B;\nuniform float HW;\n";
        if (wfmt == XFormat::I8_4) s += "uniform float BS;\n";
        s += "float hv(int i){return " + hsample("i", batched_y) + ";}\n";
        if (wfmt == XFormat::F32) {
            s += "float bv(int row,int r){return " +
                 bsample("row", "r", bw, bh) + ";}\n";
        }
    }
    // Fuse gate/up LoRA delta + SwiGLU into one pass writing directly to ffn_h_:
    // both base rows are fetched unconditionally and combined straight-line,
    // avoiding the intermediate 2-row FBO and cutting 5 draws/layer to 1.
    if (batched_y) {
        s += "float yat(int i){"
             "float vy=(floor(gl_FragCoord.y)+0.5)/xh;"
             "vec2 uv=vec2((float(i)+0.5)/float(" + H + "),vy);"
             "float g=x_projdec(texture2D(BG,uv));"
             "float u=x_projdec(texture2D(BU,uv));";
    } else {
        s += "float yat(int i){"
             "vec2 u1=vec2((float(i)+0.5)/float(" + H + "),0.25);"
             "vec2 u2=vec2((float(i)+0.5)/float(" + H + "),0.75);"
             "float g=x_projdec(texture2D(BASE,u1));"
             "float u=x_projdec(texture2D(BASE,u2));";
    }
    const int step = lora_wstep(wfmt);
    const int bt = bw / step;
    if (has_g) {
        if (wfmt == XFormat::F32) {
            s += "float sg=0.0;for(int r=0;r<" + to_string(rg) +
                 ";r++)sg+=hv(" + to_string(0) + "+r)*bv(i," + to_string(0) +
                 "+r);g+=sg;";
        } else {
            s += "float sg=0.0;" + emit_bdot_packed("sg", "i", 0, 0, rg, bt, bh, wfmt) +
                 "g+=sg;";
        }
    }
    if (has_u) {
        if (wfmt == XFormat::F32) {
            s += "float su=0.0;for(int r=0;r<" + to_string(ru) +
                 ";r++)su+=hv(" + to_string(h_g) + "+r)*bv(i," +
                 to_string(has_g ? rmax : 0) + "+r);u+=su;";
        } else {
            const int u_col_t = has_g ? (rpad / step) : 0;
            s += "float su=0.0;" + emit_bdot_packed("su", "i", h_g, u_col_t, ru, bt, bh, wfmt) +
                 "u+=su;";
        }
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

string lora_ffn_add_shader(int hidden, int rg, bool has_g, int ru, bool has_u,
                           XFormat proj_fmt, XFormat wfmt) {
    if (wfmt != XFormat::F32 && wfmt != XFormat::BF16 && wfmt != XFormat::I8_4) {
        fprintf(stderr, "lora_ffn_add_shader: unsupported weight format %s\n", x_format_name(wfmt));
        abort();
    }
    const int h_g = has_g ? rg : 0;
    const int rmax = std::max(has_g ? rg : 0, has_u ? ru : 0);
    const int nmod = (has_g ? 1 : 0) + (has_u ? 1 : 0);
    const int rpad = lora_rpad(rmax, wfmt);
    const int bw = rpad * nmod;
    const int bh = hidden;
    const int step = lora_wstep(wfmt);
    const int bt = bw / step;
    if (rmax <= 0 || nmod <= 0) {
        fprintf(stderr, "lora_ffn_add_shader: no gate/up module\n");
        abort();
    }
    const string H = to_string(hidden);
    string s = frag_prec() + x_codec_glsl(XFormat::F32) + x_proj_glsl(proj_fmt) + lora_wcodec(wfmt);
    s += "uniform sampler2D BASE;\nuniform sampler2D H;\nuniform sampler2D B;\n"
         "uniform float HW;\n";
    if (wfmt == XFormat::I8_4) s += "uniform float BS;\n";
    s += "float hv(int i){return " + hsample("i", false) + ";}\n";
    if (wfmt == XFormat::F32) {
        s += "float bv(int row,int r){return " + bsample("row", "r", bw, bh) + ";}\n";
    }
    s += "void main(){int i=int(gl_FragCoord.x);"
         "vec2 u1=vec2((float(i)+0.5)/float(" + H + "),0.25);"
         "vec2 u2=vec2((float(i)+0.5)/float(" + H + "),0.75);"
         "float bg=x_projdec(texture2D(BASE,u1));"
         "float bu=x_projdec(texture2D(BASE,u2));"
         "float sg=0.0,su=0.0;";
    if (has_g) {
        if (wfmt == XFormat::F32) {
            s += "for(int r=0;r<" + to_string(rg) + ";r++)sg+=hv(r)*bv(i,r);";
        } else {
            s += emit_bdot_packed("sg", "i", 0, 0, rg, bt, bh, wfmt);
        }
    }
    if (has_u) {
        if (wfmt == XFormat::F32) {
            s += "for(int r=0;r<" + to_string(ru) + ";r++)su+=hv(" + to_string(h_g) +
                 "+r)*bv(i," + to_string(has_g ? rmax : 0) + "+r);";
        } else {
            const int u_col_t = has_g ? (rpad / step) : 0;
            s += emit_bdot_packed("su", "i", h_g, u_col_t, ru, bt, bh, wfmt);
        }
    }
    s += "float w=clamp(float(int(gl_FragCoord.y)),0.0,1.0);"
         "float y=((bg+sg)*(1.0-w))+(bu+su)*w;"
         "gl_FragColor=x_projenc(y*256.0);}\n";
    return s;
}

string lora_ffn_add_branch_2d_shader(int hidden, int rank, int h_off, int b_col, int bw,
                                     XFormat proj_fmt, XFormat wfmt) {
    if (wfmt != XFormat::F32 && wfmt != XFormat::BF16 && wfmt != XFormat::I8_4) {
        fprintf(stderr, "lora_ffn_add_branch_2d_shader: unsupported weight format %s\n",
                x_format_name(wfmt));
        abort();
    }
    const int step = lora_wstep(wfmt);
    const int bt = bw / step;
    const string H = to_string(hidden);
    string s = frag_prec() + x_codec_glsl(XFormat::F32) + x_proj_glsl(proj_fmt) + lora_wcodec(wfmt);
    s += "uniform sampler2D BASE;\nuniform sampler2D H;\nuniform sampler2D B;\n"
         "uniform float HW;\nuniform float xh;\n";
    if (wfmt == XFormat::I8_4) s += "uniform float BS;\n";
    s += "float hv(int i){return " + hsample("i", true) + ";}\n";
    if (wfmt == XFormat::F32) {
        s += "float bv(int row,int r){return " + bsample("row", "r", bw, hidden) + ";}\n";
    }
    s += "void main(){int i=int(gl_FragCoord.x);float vy=(floor(gl_FragCoord.y)+0.5)/xh;"
         "float y=x_projdec(texture2D(BASE,vec2((float(i)+0.5)/float(" + H + "),vy)));"
         "float acc=0.0;";
    if (wfmt == XFormat::F32) {
        s += "for(int r=0;r<" + to_string(rank) + ";r++)acc+=hv(" + to_string(h_off) +
             "+r)*bv(i," + to_string(b_col) + "+r);";
    } else {
        s += emit_bdot_packed("acc", "i", h_off, b_col / step, rank, bt, hidden, wfmt);
    }
    s += "gl_FragColor=x_projenc((y+acc)*256.0);}\n";
    return s;
}

string lora_qkv_shader(int dim, int kv_dim, bool has_q, int rq, bool has_k, int rk,
                       bool has_v, int rv, bool pair_layout, XFormat proj_fmt, XFormat wfmt,
                       bool batched_y) {
    if (wfmt != XFormat::F32 && wfmt != XFormat::BF16 && wfmt != XFormat::I8_4) {
        fprintf(stderr, "lora_qkv_shader: unsupported weight format %s\n", x_format_name(wfmt));
        abort();
    }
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
    const int bt = lora_rpad(rmax, wfmt) / lora_wstep(wfmt);
    string s = frag_prec() + x_codec_glsl(XFormat::F32);
    s += pair_layout ? x_scaled_glsl() : x_proj_glsl(proj_fmt);
    if (wfmt == XFormat::BF16) s += x_codec_glsl(XFormat::BF16);
    s += "uniform sampler2D Q;\nuniform sampler2D H;\nuniform sampler2D B;\n"
         "uniform float HW;\n";
    if (batched_y) s += "uniform float xh;\n";
    if (wfmt == XFormat::I8_4) s += "uniform float BS;\n";
    s += "float hv(int i){return " + hsample("i", batched_y) + ";}\n";
    if (wfmt == XFormat::F32) {
        s += "float bv(int row,int r){return " +
             bsample("row", "r", rmax, bh) + ";}\n";
    }
    s += "float drow(int row){float s=0.0;";
    if (has_q) {
        if (wfmt == XFormat::F32) {
            s += "if(row<" + to_string(qdim) + "){float t=0.0;for(int r=0;r<" +
                 to_string(rq) + ";r++)t+=hv(" + to_string(hq) + "+r)*bv(" +
                 to_string(bq) + "+row,r);s=t;}";
        } else {
            s += "if(row<" + to_string(qdim) + "){float acc=0.0;" +
                 emit_bdot_packed("acc", to_string(bq) + "+row", hq, 0, rq, bt, bh, wfmt) +
                 "s=acc;}";
        }
    }
    if (has_k) {
        if (wfmt == XFormat::F32) {
            s += "if(row>=" + to_string(qdim) + " && row<" + to_string(qdim + kdim) +
                 "){int j=row-" + to_string(qdim) + ";float t=0.0;for(int r=0;r<" +
                 to_string(rk) + ";r++)t+=hv(" + to_string(hk) + "+r)*bv(" +
                 to_string(bk) + "+j,r);s=t;}";
        } else {
            s += "if(row>=" + to_string(qdim) + " && row<" + to_string(qdim + kdim) +
                 "){int j=row-" + to_string(qdim) + ";float acc=0.0;" +
                 emit_bdot_packed("acc", to_string(bk) + "+j", hk, 0, rk, bt, bh, wfmt) +
                 "s=acc;}";
        }
    }
    if (has_v) {
        if (wfmt == XFormat::F32) {
            s += "if(row>=" + to_string(qdim + kdim) + " && row<" + to_string(qkv_rows) +
                 "){int j=row-" + to_string(qdim + kdim) + ";float t=0.0;for(int r=0;r<" +
                 to_string(rv) + ";r++)t+=hv(" + to_string(hv) + "+r)*bv(" +
                 to_string(bv) + "+j,r);s=t;}";
        } else {
            s += "if(row>=" + to_string(qdim + kdim) + " && row<" + to_string(qkv_rows) +
                 "){int j=row-" + to_string(qdim + kdim) + ";float acc=0.0;" +
                 emit_bdot_packed("acc", to_string(bv) + "+j", hv, 0, rv, bt, bh, wfmt) +
                 "s=acc;}";
        }
    }
    s += "return s;}\n";
    const string ycoord = batched_y ? "(floor(gl_FragCoord.y)+0.5)/xh" : "0.5";
    if (pair_layout) {
        s += "void main(){int t=int(gl_FragCoord.x);int i0=2*t;int i1=i0+1;"
             "vec4 c=texture2D(Q,vec2((float(t)+0.5)/float(" + to_string(qkv_w) +
             ")," + ycoord + "));"
             "float q0=x_q16raw_at(c.rg);float q1=x_q16raw_at(c.ba);"
             "float d0=drow(i0);float d1=(i1<" + to_string(qkv_rows) +
             ")?drow(i1):0.0;"
             "vec2 e0=x_q16enc_at(q0/256.0+d0,256.0);"
             "vec2 e1=x_q16enc_at(q1/256.0+d1,256.0);"
             "gl_FragColor=vec4(e0.x,e0.y,e1.x,e1.y);}\n";
    } else {
        s += "void main(){int i=int(gl_FragCoord.x);"
             "float base=x_projdec(texture2D(Q,vec2((float(i)+0.5)/float(" +
             to_string(qkv_w) + ")," + ycoord + ")));"
             "gl_FragColor=x_projenc((base+drow(i))*256.0);}\n";
    }
    return s;
}
