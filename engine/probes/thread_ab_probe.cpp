// Controlled threaded/single-thread A/B: the same one-fetch arithmetic, with
// the N arm given 20 uniform-dependent live values so threaded RA must fail.
// Only the register plan (and therefore threading) differs; all uniforms are 0,
// so the colour bytes are identical.
#include "egl_surfaceless.h"
#include "matvec_bench.h"
#include "perfcnt.h"

#include <GLES2/gl2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>

using std::string;
using std::vector;

bool gpu_q4_shift() { return false; }

static string n_uniforms() {
    string s;
    for (int i = 0; i < 20; ++i) s += "uniform vec4 u" + std::to_string(i) + ";";
    return s;
}
static string n_samples() {
    string s;
    for (int i = 0; i < 20; ++i)
        s += "vec4 z" + std::to_string(i) + "=texture2D(Z,vec2((float(" + std::to_string(i) +
             ")+0.5)/20.0,0.5));";
    s += "vec4 zz=z0";
    for (int i = 1; i < 20; ++i) s += "+z" + std::to_string(i);
    s += ";";
    return s;
}
static string n_sum() {
    string s;
    for (int i = 0; i < 20; ++i) s += "vec4 a" + std::to_string(i) + "=c*u" + std::to_string(i) + ";";
    s += "vec4 z=a0";
    for (int i = 1; i < 20; ++i) s += "+a" + std::to_string(i);
    s += ";";
    return s;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int W = 1024;
    EglSurfaceless e = egl_surfaceless_init(2);
    if (!e.ok()) return 1;
    printf("== thread_ab_probe ==\n%s %dx1\n", (const char*)glGetString(GL_RENDERER), W);
    mb_quad();
    vector<unsigned char> px((size_t)W * 4);
    for (int i = 0; i < W; ++i) {
        const unsigned char v = (unsigned char)((i * 37 + 11) & 255);
        px[(size_t)i*4+0] = v; px[(size_t)i*4+1] = (unsigned char)(255-v);
        px[(size_t)i*4+2] = (unsigned char)(i & 255); px[(size_t)i*4+3] = 255;
    }
    GLuint xt = mb_texture(W, 1, px);
    unsigned char zpx[4] = {0,0,0,0};
    GLuint zt = mb_texture(1, 1, vector<unsigned char>(zpx, zpx+4));
    const string base = "precision highp float;uniform sampler2D X;";
    const string body = "void main(){vec4 c=texture2D(X,vec2((float(gl_FragCoord.x)+0.5)/" +
                        std::to_string(W) + ".0,0.5));";
    const string t = base + body + "gl_FragColor=c;}";
    const string n = base + n_uniforms() + "uniform sampler2D Z;" + body + n_samples() + "gl_FragColor=c+zz;}";
    GLuint pt = mb_program(t), pn = mb_program(n);
    if (!pt || !pn) return 1;
    MbTarget tt = mb_target(W, 1), tn = mb_target(W, 1);
    auto setu = [&](GLuint p) {
        glUseProgram(p);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, xt);
        glUniform1i(glGetUniformLocation(p, "X"), 0);
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, zt);
        glUniform1i(glGetUniformLocation(p, "Z"), 1);
        for (int i = 0; i < 20; ++i) glUniform4f(glGetUniformLocation(p, ("u"+std::to_string(i)).c_str()), 0.0f, 0.0f, 0.0f, 0.0f);
    };
    PerfMon pm;
    const bool have = !pm.missing() && pm.pick({"clk-cycles-fragment-shading","executing-valid-instr","idle-clk-cycles","text-quads-processed"});
    auto run = [&](GLuint p, MbTarget& o, const char* name) {
        setu(p);
        glBindFramebuffer(GL_FRAMEBUFFER, o.fbo); glViewport(0,0,W,1);
        glDrawArrays(GL_TRIANGLES,0,3); glFinish();
        double best = 1e9;
        for (int r=0;r<8;++r) { glFinish(); auto a=std::chrono::steady_clock::now(); for(int i=0;i<5;++i) glDrawArrays(GL_TRIANGLES,0,3); glFinish(); double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-a).count()/5.0; best=std::min(best,ms); }
        unsigned long long bi=~0ull,bf=~0ull,be=~0ull,bq=0;
        if (have) { pm.begin(); glDrawArrays(GL_TRIANGLES,0,3); glFinish(); auto s=pm.end(); for(size_t i=0;i<pm.picked_count();++i){const string& n=pm.picked_name(i); if(n.find("idle")!=string::npos)bi=std::min(bi,(unsigned long long)s.value[i]); else if(n.find("fragment-shading")!=string::npos)bf=std::min(bf,(unsigned long long)s.value[i]); else if(n.find("executing")!=string::npos)be=std::min(be,(unsigned long long)s.value[i]); else if(n.find("quads")!=string::npos)bq=(unsigned long long)s.value[i];} }
        printf("%s wall=%.4f frag=%.4f exec=%.4f idle=%.4f quads=%llu\n",name,best,
               bf==~0ull?0.0:bf*(1.0/(PERFCNT_QPUS*PERFCNT_CLOCK_MHZ*1000.0)),
               be==~0ull?0.0:be*(1.0/(PERFCNT_QPUS*PERFCNT_CLOCK_MHZ*1000.0)),
               bi==~0ull?0.0:bi*(1.0/(PERFCNT_QPUS*PERFCNT_CLOCK_MHZ*1000.0)),bq);
        return o;
    };
    run(pt, tt, "T");
    run(pn, tn, "N");
    auto a=mb_read(tt), b=mb_read(tn);
    int maxd=0; for(size_t i=0;i<a.size();++i) maxd=std::max(maxd,std::abs((int)a[i]-(int)b[i]));
    printf("pairs max_abs_byte=%d\n",maxd);
    return 0;
}
