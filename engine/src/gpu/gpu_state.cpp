// GL objects and the scene they belong to: the texture/target factories, the
// release/reset path, and the bind cache the factories invalidate.
//
// Split out of gpu.cpp (2026-11-14).  Every other area of that file -- matvec
// kernels, attention, conv, FFN -- calls into this, so it is the first cut: with
// the shared state declared in gpu_internal.h, the next cuts can move without
// touching it again.
//
// `release_scene()` deletes every texture and framebuffer the context created and
// `reset_targets()` zeroes the scratch targets; together they are what lets a
// model be replaced without rebuilding the context (AGENTS.md, "Switching models
// without restarting the engine").  gate/check_target_reset.sh keeps that
// ledger complete.

#include "gpu/gpu.h"
#include <algorithm>

// TARGET_LOG's counters, file-static so every construction site can bump one.
long g_tl[6] = {0, 0, 0, 0, 0, 0};   // targets, textures, depth tex, fbo, resets, depth bytes
#include "gpu_internal.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

// GLES2's headers carry GL_DEPTH_COMPONENT16 and no 24-bit form; the number is
// the one gl2ext.h spells GL_DEPTH_COMPONENT24_OES.
#ifndef GL_DEPTH_COMPONENT24
#define GL_DEPTH_COMPONENT24 0x81A6
#endif

// Scene ledgers, private to this file: nothing outside the release path may walk
// them (a texture is owned by whichever factory made it).
static std::vector<GLuint> g_scene_tex;
static std::vector<GLuint> g_scene_fbo;

static size_t g_tex_bytes;   // this scene's uploaded texture bytes

int g_up_tex = 0;
double g_up_tex_ms = 0.0;

GLuint g_bound_tex[8] = {0, 0, 0, 0, 0, 0, 0, 0};
GLuint g_cur_fbo = 0xFFFFFFFFu;
GLuint g_cur_prog = 0xFFFFFFFFu;

static bool ffn_flush_on() { static const bool on = env_set("FFN_FLUSH"); return on; }
static bool ffn_sync_on() { static const bool on = env_set("FFN_SYNC"); return on; }

bool ffn_flush_wanted(bool fast_finish) { return fast_finish || ffn_flush_on(); }

void ffn_sync() {
    if (ffn_sync_on()) { glFlush(); glFinish(); }
}

void gl_state_forget_bindings() {
    for (int i = 0; i < 8; i++) g_bound_tex[i] = 0xFFFFFFFFu;
    g_cur_fbo = 0xFFFFFFFFu;
}

// MMAD LoRA hot swap: delete one adapter-owned texture and remove its name
// from the scene ledger, so release_scene() cannot delete it twice and the
// ledger still accounts every texture the engine has made.
void gpu_scene_forget_texture(GLuint t) {
    if (!t) return;
    for (auto it = g_scene_tex.begin(); it != g_scene_tex.end(); ++it) {
        if (*it == t) { glDeleteTextures(1, &t); g_scene_tex.erase(it); return; }
    }
}

GLint GPU::aloc(GLuint prog, const char* name) {
        if (prog != aloc_prog_ || !aloc_tab_) {
            aloc_tab_ = &aloc_cache_[prog];
            aloc_prog_ = prog;
        }
        for (const auto& e : *aloc_tab_) if (e.name == name) return e.loc;
        GLint loc = glGetAttribLocation(prog, name);
        aloc_tab_->push_back({name, loc});
        return loc;
    }


// ---- PROFILE_CPU ----------------------------------------------------------
// The switch is latching on purpose: a token that reads it once costs one
// getenv, and nothing else in the file may change a GL call because of it.
unsigned long long GPU::cpu_ns_now() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec;
}

GPU::CpuScope::CpuScope(GPU* g_, int c_)
    : g(g_), c(c_), prev(g_->cpu_cat_), t0(cpu_ns_now()) {
        if (g->cpu_scope_depth_ == 0) {
                g->cpu_cat_ = c;
                ++g->cpu_cat_calls_[c];
        }
        ++g->cpu_scope_depth_;
}

GPU::CpuScope::~CpuScope() {
        // Only the outermost scope books time and owns cpu_cat_: a nested
        // scope (attention_block -> att_qkv_draw_to) would otherwise attribute
        // its draws, GL calls and finishes to the inner category while scope
        // stays on the outer one, making the inner family's setup negative.
        if (--g->cpu_scope_depth_ == 0) {
                g->cpu_cat_scope_ns_[c] += cpu_ns_now() - t0;
                g->cpu_cat_ = prev;
        }
}

// GL_AUDIT=1: the self-sampling audit.  A draw that samples a texture which is
// also an attachment of its own FBO is the one configuration that breaks the
// job (one submit a draw) and serialises the chain -- measured at 0.49-0.95 ms
// a draw against 0.06 ms in probes/draw_model_probe's fb arms, and it is
// invisible to every counter that names work.  The switch is default-off so a
// shipped run is unchanged; when on, it costs two GL queries a draw and prints
// one line a hit plus a summary, so an audit is a run and not a reading.
void GPU::audit_draw() {
        GLint fbo = 0;
        glGetIntegerv(GL_FRAMEBUFFER_BINDING, &fbo);
        GLuint attached[2] = {0, 0};
        static const GLenum at[2] = {GL_COLOR_ATTACHMENT0, GL_DEPTH_ATTACHMENT};
        for (int k = 0; k < 2; ++k) {
                GLint obj = 0;
                glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, at[k],
                                                      GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &obj);
                if (obj != GL_TEXTURE) continue;
                glGetFramebufferAttachmentParameteriv(
                    GL_FRAMEBUFFER, at[k], GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &obj);
                attached[k] = (GLuint)obj;
        }
        // Only a unit the CURRENT PROGRAM samples counts.  The bind cache is
        // deliberately stale -- the engine never unbinds a unit it has finished
        // with -- so a texture sitting on a unit the program does not declare is
        // not a dependency and must not be reported: the first version of this
        // audit reported 211 of 5090 draws for exactly that reason, and every
        // one of them was a unit the program had no sampler for.
        // The criterion is Mesa's, not the shader's: vc4_predraw_check_textures
        // walks the bound sampler views up to the shader's sampler COUNT
        // (vc4_draw.c:119, stage_tex->num_textures), so a unit the program
        // declares but never samples still flushes the job that wrote it.  The
        // engine knows the declared count only through the names its builder
        // binds, so the audit treats every unit up to the highest one bound for
        // this program as declared -- a superset of what the shader samples and
        // the closest thing to num_textures the caller can see.
        auto it = sampler_set_.find(g_cur_prog);
        if (it == sampler_set_.end()) { ++audit_draws_; return; }
        int maxu = -1;
        for (const SampRec& s : it->second) maxu = std::max(maxu, s.unit);
        if (maxu < 0) { ++audit_draws_; return; }
        // GL_AUDIT_INJECT=1: the audit's own control.  Deliberately leaves the
        // target's colour attachment bound on a unit the program samples, once,
        // so "0 hits" can be shown to mean something.  The injected draw renders
        // garbage -- that is the point of a control run.
        static bool injected = false;
        static const bool inject = getenv("GL_AUDIT_INJECT") != nullptr;
        if (inject && !injected && attached[0] && !it->second.empty()) {
                const int u = it->second[0].unit;
                if (u >= 0 && u < 8) {
                        glActiveTexture(GL_TEXTURE0 + u);
                        glBindTexture(GL_TEXTURE_2D, attached[0]);
                        g_bound_tex[u] = attached[0];
                        injected = true;
                }
        }
        GLint vp[4] = {0, 0, 0, 0};
        bool have_vp = false;
        for (int u = 0; u <= std::min(maxu, 7); ++u) {
                const GLuint t = g_bound_tex[u];
                if (!t) continue;
                if (t != attached[0] && t != attached[1]) continue;
                const SampRec* named = nullptr;
                for (const SampRec& s : it->second) if (s.unit == u) named = &s;
                const SampRec s = named ? *named : SampRec{"(declared, unsampled)", u};
                if (!have_vp) { glGetIntegerv(GL_VIEWPORT, vp); have_vp = true; }
                ++audit_hits_;
                // One row a (program, unit, plane), not one row a draw: the
                // question is which kernel samples its own target, and how big
                // the plane is.
                const string key = g_prog_key + " | " + s.name + " unit " + to_string(s.unit) +
                                   (t == attached[0] ? " colour" : " depth") + " | " +
                                   to_string(vp[2]) + "x" + to_string(vp[3]);
                ++audit_rows_[key];
        }
        ++audit_draws_;
}


void GPU::audit_report() const {
        vector<pair<string, long>> rows(audit_rows_.begin(), audit_rows_.end());
        std::sort(rows.begin(), rows.end(),
             [](const pair<string, long>& a, const pair<string, long>& b) {
                     return a.second > b.second;
             });
        for (const auto& r : rows)
                fprintf(stderr, "GL_AUDIT row %6ld draws  %s\n", r.second, r.first.c_str());
        fprintf(stderr, "GL_AUDIT draws=%ld self_sampled=%ld families=%zu %s\n", audit_draws_,
                audit_hits_, audit_rows_.size(), audit_hits_ ? "FAIL" : "ok");
}

void GPU::draw_tri() {
        if (audit_on_) audit_draw();
        if (!cpu_prof()) {
                // The shipped path, byte for byte.
                glDrawArrays(GL_TRIANGLES, 0, 3);
                ++draws_;
                return;
        }
        const unsigned long long t0 = cpu_ns_now();
        glDrawArrays(GL_TRIANGLES, 0, 3);
        ++draws_;
        const unsigned long long d = cpu_ns_now() - t0;
        cpu_draw_ns_ += d;
        ++cpu_prof_draws_;
        cpu_cat_draw_ns_[cpu_cat_] += d;
        ++cpu_cat_draws_[cpu_cat_];
}

void GPU::cpu_prof_decode_begin() {
        cpu_prof_warm_ = true;   // from here on every step is steady
        cpu_prof_steps_ = 0;
        attn_key_ns_ = attn_uloc_ns_ = attn_coord_ns_ = attn_fbo_ns_ = 0;
        cpu_step_wall_ns_ = 0;
        cpu_step_draw_ns_ = 0;
        cpu_step_draws_ = 0;
        cpu_step_finish_ns_ = 0;
        cpu_step_finish_calls_ = 0;
        for (int c = 0; c < CPU_CATS; ++c) {
                cpu_step_scope_ns_[c] = 0;
                cpu_step_scope_calls_[c] = 0;
                cpu_step_cat_draw_ns_[c] = 0;
                cpu_step_cat_draws_[c] = 0;
                cpu_step_cat_finish_ns_[c] = 0;
                cpu_step_cat_finish_calls_[c] = 0;
                cpu_step_cat_gl_ns_[c] = 0;
                for (int k = 0; k < GL_CALLS; ++k) cpu_step_gl_calls_[c][k] = 0;
        }
}

void GPU::cpu_prof_report() const {
        const double per_token = cpu_prof_steps_ > 0 ? (double)cpu_prof_steps_ : 1.0;
        const double wall_ms = (double)cpu_step_wall_ns_ / 1e6 / per_token;
        const double draw_ms = (double)cpu_step_draw_ns_ / 1e6 / per_token;
        const long draws = cpu_step_draws_;
        double scope_total = 0.0;
        for (int c = 0; c < CPU_CATS; ++c) scope_total += (double)cpu_step_scope_ns_[c] / 1e6 / per_token;
        // Every number below is per STEP (the run's average); the totals are
        // labelled so the two units cannot be read as one.
        const double draws_ps = cpu_prof_steps_ ? (double)draws / per_token : 0.0;
        const double setup_ms = scope_total - draw_ms;
        // Closure: the per-step wall is the family scopes plus whatever ran
        // outside them.  Printing the residual is what makes the two numbers
        // comparable instead of two unrelated averages.
        const double finish_ms = (double)cpu_step_finish_ns_ / 1e6 / per_token;
        const double other_ms = wall_ms - draw_ms - finish_ms;
        const double outside = wall_ms - scope_total;
        cerr << "CLOSURE wall=" << wall_ms << "ms/step = draw=" << draw_ms
             << " + finish=" << finish_ms << " + other=" << other_ms
             << " (check: " << (wall_ms > 0 ? 100.0 * (draw_ms + finish_ms + other_ms) / wall_ms : 0)
             << "% of wall) | submit=" << scope_total
             << " + outside=" << outside << "ms (" << (wall_ms > 0 ? 100.0 * outside / wall_ms : 0)
             << "%) scopes_vs_submit=" << (scope_total - (double)(cpu_step_scope_ns_[0] +
                    cpu_step_scope_ns_[1] + cpu_step_scope_ns_[2] + cpu_step_scope_ns_[3] +
                    cpu_step_scope_ns_[4] + cpu_step_scope_ns_[5]) / 1e6 / per_token)
             << "ms\n";
        {
                // MiniMind3 dense decode, draws a token on VC4 and on Xe.  The
                // base assumes paired QKV (`QKV_PAIR=1` on q8); formats without
                // QkvPair (q4) split 1536-row QKV across kDrawCap (+8 draws over
                // 8 layers).  Non-MiniMind3 models print expect=n/a instead of a
                // spurious MISMATCH.
                const bool mm3 = (att_dim_ == 768 && att_kv_dim_ == 384 &&
                                  att_heads_ == 8 && att_kv_heads_ == 4 &&
                                  att_qk_norm_ && rms_att_tex_.size() == 8);
                if (mm3) {
                        const int base = renderer_.find("VC4") != string::npos ? 127 : 144;
                        const int expect = base + (att_qkv_unpaired_ ? (int)rms_att_tex_.size() : 0);
                        const double dps = draws_ps;
                        cerr << "DRAWS_CHECK draws/step=" << dps << " expect=" << expect << " "
                             << (dps > expect - 1.0 && dps < expect + 1.0 ? "ok" : "MISMATCH") << "\n";
                } else {
                        cerr << "DRAWS_CHECK draws/step=" << draws_ps << " expect=n/a\n";
                }
        }
        cerr << "PROFILE_CPU steps=" << cpu_prof_steps_
             << " wall=" << wall_ms << "ms/step"
             << " submit=" << scope_total << "ms/step"
             << " draw=" << draw_ms << "ms/step"
             << " setup=" << setup_ms << "ms/step"
             << " draws=" << draws_ps << "/step"
             << " draws_total=" << draws
             << " per_draw=" << (draws ? (double)cpu_step_draw_ns_ / (double)draws / 1e3 : 0.0) << "us"
             << " setup_per_draw=" << (draws ? (double)(cpu_step_scope_ns_[0] + cpu_step_scope_ns_[1] +
                                                 cpu_step_scope_ns_[2] + cpu_step_scope_ns_[3] +
                                                 cpu_step_scope_ns_[4] + cpu_step_scope_ns_[5] -
                                                 cpu_step_draw_ns_) / (double)draws / 1e3 : 0.0) << "us\n";
        static const char* names[CPU_CATS] = {"matvec", "attn", "ffn", "rms", "logits", "other"};
        for (int c = 0; c < CPU_CATS; ++c) {
                const double scope_ms = (double)cpu_step_scope_ns_[c] / 1e6 / per_token;
                const long d = cpu_step_cat_draws_[c];
                const double draw_c = (double)cpu_step_cat_draw_ns_[c] / 1e6 / per_token;
                const double finish_c = (double)cpu_step_cat_finish_ns_[c] / 1e6 / per_token;
                const double setup_c = scope_ms - draw_c;
                const double per_draw = d ? (double)cpu_step_cat_draw_ns_[c] / (double)d / 1e3 : 0.0;
                const double per_draw_setup = d ? (scope_ms - draw_c) * 1e3 / (double)d : 0.0;
                const double dd = d ? (double)d : 1.0;
                cerr << "PROF_CPU " << names[c]
                     << " draws=" << (double)d / per_token << "/step"
                     << " calls=" << (double)cpu_step_scope_calls_[c] / per_token << "/step"
                     << " scope=" << scope_ms << "ms/step"
                     << " draw=" << draw_c << "ms/step"
                     << " setup=" << setup_c << "ms/step"
                     << " finish=" << finish_c << "ms/step"
                     << " gl=" << (double)cpu_step_cat_gl_ns_[c] / 1e6 / per_token << "ms/step"
                     << " math+str=" << (setup_c - (double)cpu_step_cat_gl_ns_[c] / 1e6 / per_token)
                     << "ms/step"
                     << " per_draw=" << per_draw << "us"
                     << " setup_per_draw=" << per_draw_setup << "us"
                     << " gl/draw: bind=" << (double)cpu_step_gl_calls_[c][GL_BIND] / dd
                     << " unif=" << (double)cpu_step_gl_calls_[c][GL_UNIF] / dd
                     << " prog=" << (double)cpu_step_gl_calls_[c][GL_PROG] / dd
                     << " view=" << (double)cpu_step_gl_calls_[c][GL_VIEW] / dd
                     << " attr=" << (double)cpu_step_gl_calls_[c][GL_ATTR] / dd << "\n";
        }
        {
                // PROF_ATTN_SPLIT: the attention entry's setup, split into the
                // key+x_prog call, uloc, the explicit coordinate/rope work and
                // the residual (bind/uniform/finish).  attn_setup is the same
                // scope - draw the attn table above prints, so the four terms
                // must close on it.
                const double attn_setup = (double)(cpu_step_scope_ns_[CPU_ATTN] -
                                                   cpu_step_cat_draw_ns_[CPU_ATTN]) / 1e6 / per_token;
                const double a = (double)attn_key_ns_ / 1e6 / per_token;
                const double b = (double)attn_uloc_ns_ / 1e6 / per_token;
                const double c = (double)attn_coord_ns_ / 1e6 / per_token;
                const double d = attn_setup - a - b - c;
                const double sum = a + b + c + d;
                const double err = attn_setup > 0 ? 100.0 * std::fabs(sum - attn_setup) / attn_setup : 0.0;
                cerr << "PROF_ATTN_SPLIT a=" << a << " b=" << b << " c=" << c
                     << " d=" << d << " total=" << attn_setup << " err=" << err << "%\n";
                // d's own split: bind_fbo is a GL call but its timing was not in
                // the gl column, so this says whether the residual is the
                // necessary target bind or CPU work we can still remove.
                const double d_fbo = (double)attn_fbo_ns_ / 1e6 / per_token;
                const double d_gl = (double)cpu_step_cat_gl_ns_[CPU_ATTN] / 1e6 / per_token;
                const double d_finish = (double)cpu_step_cat_finish_ns_[CPU_ATTN] / 1e6 / per_token;
                const double d_other = d - d_fbo - d_gl - d_finish;
                cerr << "PROF_ATTN_D fbo=" << d_fbo << " gl=" << d_gl
                     << " finish=" << d_finish << " other=" << d_other
                     << " d=" << d << "\n";
        }
}

void GPU::reset_format_plan(){
        res_pack_ = false;
        act_fmt_ = XFormat::I16_2;
        ffn_fmt_ = XFormat::I16_2;
        res_fmt_ = XFormat::I16_1;
        proj_fmt_ = XFormat::I24_1;
    }

void GPU::reset_targets(){
        ++g_tl[4];
        // Every scratch target this GPU owns, in one place: release_scene()
        // deletes their textures, and a Target that still carried a deleted
        // name would be *reused* by the guarded create sites in this file
        // ("if (t.tex == 0 || ...)") - silent garbage instead of a new one.
        // gate/check_target_reset.sh fails if a Target member is added
        // without being listed here.
        conv_t_b_ = Target();
        conv_t_c_ = Target();
        conv_t_x_ = Target();
        conv_cv_ = Target();
        conv_y_ = Target();
        logits_target_ = Target();
        // Not a Target, so the gate does not ask for it here, but a stale width
        // would read the depth plane at a size the next model's pass never drew.
        // logits_pass() re-derives it every pass; this is the belt to that
        // braces, and logits_r3_ has always needed the same.
        logits_r3_ = false;
        logits_r3_w_ = 0;
        logits_h2_ = false;
        candidate_target_ = Target();
        argmax_chunk_ = Target();
        argmax_group_ = Target();
        argmax_tile_ = Target();
        sum_target_ = Target();
        ffn_a_ = Target();
        ffn_b_ = Target();
        ffn_h_ = Target();
        ffn_ab_ = Target();
        lora_h_ = Target();
        lora_res_ = Target();
        lora_qkv_ = Target();
        lora_ffn_ab_ = Target();
        p2d_lora_h_ = Target();
        p2d_lora_qkv_ = Target();
        p2d_lora_g_ = Target();
        p2d_lora_u_ = Target();
        p2d_lora_tmp_ = Target();
        // QKV_R3_STALE's plane: a depth target the live qkv draw never writes.
        // It is a Target member like the rest, so it belongs in this list --
        // gate/check_target_reset.sh is what says so.
        qkv_lane_stale_ = Target();
        // The BiCrossGate FFN's three scratch targets (metadata key 23).
        bic_ac_ = Target();
        bic_g_ = Target();
        bic_up_ = Target();
        bic_m_ = Target();
        bic_q_ = Target();
        ffn_ab_a_ = Target();
        ffn_ab_b_ = Target();
        ffn_h_a_ = Target();
        ffn_h_b_ = Target();
        ffn_hm_ = Target();
        cross_q_target_ = Target();
        qkv_target_ = Target();
        att_scores_ = Target();
        att_stats_ = Target();
        att_probs_ = Target();
        att_out_ = Target();
        qrot_target_ = Target();
        qscale_target_ = Target();
        qrot_batch_ = Target();
        scores_batch_ = Target();
        v5_h_.clear();
        hidden_a_ = Target();
        hidden_b_ = Target();
        xb_ = Target();
        xbf_ = Target();
        xf_ = Target();
        rms_stats_ = Target();
        // v5: the cross-attention planes, one per decoder layer (a Target
        // container, so this is the list the gate checks it against).
        cross_kv_.clear();
        cross_proj_ = Target();
        enc_h_batch_ = Target();
        enc_ffn_batch_ = Target();
        stats_batch_ = Target();
        enc_ctx_ = Target();
        ln_part_b_ = Target();
        ln_stat_b_ = Target();
        ln_r1_ = Target();
        ln_r2_ = Target();
        qkv_batch_ = Target();
        qkv_bias_batch_ = Target();
        enc_qkv_src_ = 0;
        // v5: the LayerNorm's (mean, sd)*2^-k / k rows, and the split scan's lanes.
        ln_stat_ = Target();
        ln_partial_ = Target();
        qkv_biased_ = Target();
        // v5 scratch
        cd_a_ = Target();
        cd_b_ = Target();
        cd_c_ = Target();
        cd_d_ = Target();
        rms_partial_ = Target();
        ffn_pair_a_ = Target();
        ffn_pair_b_ = Target();
        probe_ = Target();
        p2d_h_a_ = Target();
        p2d_h_b_ = Target();
        p2d_rms_part_ = Target();
        p2d_rms_stat_ = Target();
        p2d_xb_ = Target();
        p2d_qkv_ = Target();
        p2d_qscale_ = Target();
        p2d_qrot_ = Target();
        p2d_scores_ = Target();
        p2d_stats_ = Target();
        p2d_att_out_ = Target();
        p2d_ffn_a_ = Target();
        p2d_ffn_b_ = Target();
        p2d_t3_a_ = Target();
        p2d_t3_b_ = Target();
        p2d_hc_a_ = Target();
        p2d_hc_b_ = Target();
        p2d_bf_c_ = Target();
        p2d_router_ = Target();
        p2d_conv_b_ = Target();
        p2d_conv_c_ = Target();
        p2d_conv_x_ = Target();
        p2d_conv_g_ = Target();
        p2d_conv_cv_ = Target();
        p2d_conv_y_ = Target();
        p2d_bic_q_ = Target();
        p2d_bic_ac_ = Target();
        p2d_bic_g_ = Target();
        p2d_bic_m_ = Target();
        p2d_bic_up_ = Target();
        canon_state_.clear();
        head_gate_target_ = Target();
        p2d_head_gate_ = Target();
        p2d_qkv_raw_ = Target();
        ngram_delta_t_ = Target();
        p2d_ngram_delta_t_ = Target();
        canon_w_tex_.clear();
        canon_cur_.clear();
        canon_w_ = 0;
        att_rope_dim_ = 0;
        att_qk_eps_ = 1e-6f;
        att_has_canon_ = false;
        att_value_residual_ = false;
        att_head_gate_ = false;
        att_head_gate_fused_ = false;
        att_head_gate_scale_.clear();
        att_value_mix_.clear();
        // Model-scoped *singletons* that are not Targets.  The ledger above
        // deletes their textures, but a name left behind is a name the next model
        // will bind: `init_persistent()` is skipped for a v5 container (it has no
        // model-wide norm), so after a dense -> v5 swap `hidden_in_` still named a
        // deleted texture and `upload_hidden`'s "allocate on demand" test
        // (`hidden_in_ == 0`) was false -- it bound the corpse.  Same for
        // `rms_final_tex_`, and `rope_tex_` is `rope_parts_[0]`, which this list
        // clears underneath it.
        hidden_in_ = hidden_in_w_ = hidden_in_h_ = 0;
        res_h2_ = false;
        probe_zero_tex_ = 0;
        rms_final_tex_ = 0;
        rope_tex_ = 0;
        conv_state_.clear();
        vs_targets_.clear();
        kv_cache_.clear();
        kv_parts_.clear();
        vs_parts_.clear();
        rope_parts_.clear();
        score_parts_.clear();
        stats_parts_.clear();
        v_parts_.clear();
        stats_gmax_ = Target();
        v_fold_tmp_ = Target();
        p2d_score_parts_.clear();
        p2d_stats_parts_.clear();
        p2d_v_parts_.clear();
        p2d_stats_gmax_ = Target();
        p2d_v_fold_tmp_ = Target();
        p2d_v_fold_tmp2_ = Target();
        v_fold_tmp2_ = Target();
        att_nseg_ = 1;
        att_seg_ = 0;
        rwkv_tmp_.clear();
        rwkv_state_.clear();
        rwkv_shift_.clear();
        rwkv_const_.clear();
        rwkv_in_tex_.clear();
        rwkv_in_w_.clear();
        rwkv_vfirst_ = Target();
        rwkv_x0_ = Target();
        rwkv_mvrows_ = Target();
        rwkv_batch_in_ = Target();
        rwkv_batch_out_ = Target();
        rwkv_cur_ = 0;
        rwkv_dim_ = 0;
        rwkv_layers_ = 0;
        rwkv_heads_ = 0;
        rwkv_hs_ = 0;
        rwkv_have_vfirst_ = false;
        rwkv_de_gpu_ = false;
        rwkv_de_rank_ = 0;
        rwkv_de_s1_.clear();
        rwkv_de_s2a_.clear();
        rwkv_de_s2b_.clear();
        rwkv_de_s0a_.clear();
        rwkv_de_s0b_.clear();
        rwkv_de_semb_ = 0;
        rwkv_de_semb_buf_.clear();
        // target_for(rows) caches by row count and is filled lazily *during*
        // generation, so it is the one Target store that only exists after a
        // turn has run: leaving it behind made a model swap reuse deleted
        // handles, and only when the old model had already generated.
        targets_.clear();
    }

void GPU::release_scene(){
        gpu_dmabuf_release_all();
        // Deleting a name that is already gone is a no-op in GL, so a texture
        // rebuilt in place (the conv kernel) can sit in the list twice.

        for (GLuint t : g_scene_tex) glDeleteTextures(1, &t);
        for (GLuint f : g_scene_fbo) glDeleteFramebuffers(1, &f);
        g_scene_tex.clear();
        g_scene_fbo.clear();
        // The counter is the *current* scene's footprint; leaving it cumulative
        // made a 161 MB container report "342166488 B so far" after a swap to it
        // (2026-11-15), which reads like a leak and is not one.
        g_tex_bytes = 0;
        // The per-layer handle vectors point at names that are gone.  Keeping
        // them would make a reload reuse or re-delete stale names; the textures
        // themselves are already in the ledger above.
        reset_targets();
        // The upload cache is keyed by slot number and still holds the deleted
        // names; without this the next model would draw into textures that no
        // longer exist (the first swap's answer came back empty exactly so).
        input_textures_.clear();
        conv_k_tex_.clear();
        rwkv_const_.clear();
        rwkv_in_tex_.clear();
        rwkv_in_w_.clear();
        rms_att_tex_.clear();
        rms_ffn_tex_.clear();
        // v5: the bias and LayerNorm rows, and the two f32 metadata vectors.
        enc_rows_.clear();
        q_norm_tex_.clear();
        k_norm_tex_.clear();
        merged_ws_tex_.clear();
        lora_layers_.clear();
        lora_tex_.clear();
        lora_active_ = false;
        lora_ffn_serial_ = false;
        gl_state_forget_bindings();
        glFinish();
        // A deletion that goes wrong shows up here and nowhere else: nothing in
        // the engine reads glGetError, so this is the one check on the ledger.
        if (GLenum err = glGetError())
            fprintf(stderr, "RELEASE: gl error 0x%04x after scene release\n", err);
    }

GPU::~GPU(){
        if (dpy_ == EGL_NO_DISPLAY) return;
        // Run the same path a model swap runs, so it is exercised by every run
        // of the gate rather than only when someone changes models.
        release_scene();
        eglMakeCurrent(dpy_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (ctx_ != EGL_NO_CONTEXT) {
            eglDestroyContext(dpy_, ctx_);
            ctx_ = EGL_NO_CONTEXT;
        }
        eglTerminate(dpy_);
        dpy_ = EGL_NO_DISPLAY;
    }

// Every allocation failure on this box is a memory failure first; print the
// budget with it.  CMA is the Pi's binding constraint (the 198M MoE at q8 takes
// it and the session's FBOs fail), and the CmaTotal line
// is what bounds it -- CmaFree is only "what a caller can still probably get",
// and it is not occupancy (see the Q4_TEX_STATS note below).  A desktop driver
// has no CMA at all, so the line adapts.
static void report_mem(const char* tag){
        FILE* f = fopen("/proc/meminfo", "r");
        if (!f) return;
        char line[256];
        long cma_free = -1, cma_total = -1, mem_free = -1;
        while (fgets(line, sizeof line, f)) {
                if (!strncmp(line, "CmaFree:", 8)) sscanf(line + 8, "%ld", &cma_free);
                else if (!strncmp(line, "CmaTotal:", 9)) sscanf(line + 9, "%ld", &cma_total);
                else if (!strncmp(line, "MemFree:", 8)) sscanf(line + 8, "%ld", &mem_free);
        }
        fclose(f);
        if (cma_total > 0)
                fprintf(stderr, "%s: CmaFree %ld kB of %ld kB, MemFree %ld kB\n",
                        tag, cma_free, cma_total, mem_free);
        else
                fprintf(stderr, "%s: MemFree %ld kB (no CMA)\n", tag, mem_free);
}

size_t gpu_scene_bytes(){ return g_tex_bytes; }

// Q4_TEX_STATS=1: print, per texture, which path it took and its logical size.
// It deliberately does *not* report a CmaFree delta any more: on this driver
// those deltas are page-cache migration, not the texture (the same shape read
// 2020, 2436, 4576 and 4544 kB in four consecutive uploads, and an RGBA8 upload
// once *raised* CmaFree).  The driver's BO ledger is
// /sys/kernel/debug/dri/0/bo_stats, read around the whole process.
static bool q4_tex_stats(){
        static const char* e = getenv("Q4_TEX_STATS");
        static const bool v = e && strcmp(e, "0") != 0;
        return v;
}

// Batched upload.  Every make_texture() used to end with glFlush + glFinish,
// so a container drained the whole pipeline once per texture -- 480 times for
// the t3 body, 43.2 s for 157 MB on the Pi.  Nothing between two uploads reads
// the previous one, and the GL command stream already orders a texture's upload
// before the first draw that samples it, so the drains bought no ordering: they
// only serialised the SD page faults that a borrowed container pays for.
//
// The batch flushes every 32 textures to keep the command queue bounded; the
// single finish that matters is the bracket's end, and it is the one counted in
// g_up_tex_ms, so UPLOAD_TIME still measures the wall time the phase waits.
// `UPLOAD_SYNC=1` restores the per-texture form, which is how this was priced.
static bool upload_sync_per_texture(){
        static const bool v = env_flag("UPLOAD_SYNC");
        return v;
}
static bool g_up_batch = false;
static int g_up_pending = 0;

static void upload_sync_point(){
        if (!g_up_batch || upload_sync_per_texture()) { glFlush(); glFinish(); return; }
        if (++g_up_pending >= 32) { glFlush(); g_up_pending = 0; }
}

void GPU::upload_batch_begin(){ g_up_batch = true; g_up_pending = 0; }

void GPU::upload_batch_end(){
        g_up_batch = false; g_up_pending = 0;
        const double t0 = shader_time_ms();
        glFlush(); glFinish();
        g_up_tex_ms += shader_time_ms() - t0;
}


GLuint GPU::make_texture(int w, int h, const void* data){
        ++g_tl[1];
        const double t0 = shader_time_ms();
        GLuint t = 0; glGenTextures(1, &t); g_scene_tex.push_back(t);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, t); gl_state_forget_bindings();
        while (glGetError() != GL_NO_ERROR) {}
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data);
        if (GLenum e = glGetError()) {
                cerr << "texture upload failed: RGBA8 " << w << "x" << h
                     << " (0x" << hex << e << dec << "), "
                     << g_scene_tex.size() << " textures / " << g_tex_bytes << " B so far\n";
                report_mem("texture upload");
                exit(1);
        }
        g_tex_bytes += (size_t)w * h * 4;
        if (q4_tex_stats())
                fprintf(stderr, "rgba8  %5dx%-5d logical %6zu kB  upload\n",
                        w, h, (size_t)w * h * 4 / 1024);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        upload_sync_point();
        g_up_tex_ms += shader_time_ms() - t0; ++g_up_tex;
        return t;
    }

GLuint GPU::make_q4_texture(int w, int h, const void* data){
        const double t0 = shader_time_ms();
        // Reverse the four nibbles of every 16-bit texel on the way in.  The
        // sampler hands back the texel's four weights in reverse column order
        // (GL packs R into the most significant nibble), which cost 52 ms of
        // the gate at 1216 rows as a .wzyx operand per dot.  Reversing here is
        // the same permutation with no quality effect, and lets the kernel dot
        // the texel against the activations in natural order.
        const size_t n = (size_t)w * h;
        const uint16_t* src = (const uint16_t*)data;
        std::vector<uint16_t> rev(n);
        for (size_t i = 0; i < n; ++i) {
                const uint16_t v = src[i];
                rev[i] = (uint16_t)(((v & 0x000F) << 12) | ((v & 0x00F0) << 4) |
                                    ((v & 0x0F00) >> 4) | ((v & 0xF000) >> 12));
        }
        // Imported where the platform allows it: a two-byte surface, which the
        // upload path cannot produce (gpu_dmabuf.cpp explains why).
        // `rev`, not `src`: an imported surface reports the word's nibbles
        // reversed (a self-check on the board: word 0xa727 samples as
        // 10 7 2 7), the same order the upload path sees as .wzyx.
        if (GLuint imported = gpu_dmabuf_texture(w, h, rev.data())) {
                g_tex_bytes += (size_t)w * h * 2;
                if (q4_tex_stats())
                        fprintf(stderr, "q4tex  %5dx%-5d logical %6zu kB  dma-buf tiled import\n",
                                w, h, (size_t)w * h * 2 / 1024);
                return imported;
        }
        GLuint t = 0; glGenTextures(1, &t); g_scene_tex.push_back(t);
        // The fallback costs *twice* the memory on VC4: the driver cannot render
        // to B4G4R4A4, so glTexImage2D's RGBA4 request comes back as RGBA8.
        // A model whose q4 widths miss the 64-texel grid therefore doubles its
        // whole weight footprint and dies at about half its size -- silently,
        // until this line.  It stays a warning, not an error: the upload is
        // correct, only larger (2026-11-17, models/pocket-0.3b).
        static bool fallback_warned = false;
        if (!fallback_warned && gpu_dmabuf_available()) {
                fallback_warned = true;
                cerr << "q4 texture " << w << "x" << h
                     << ": dma-buf import failed, uploading RGBA8 (2x memory)\n";
        }
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, t); gl_state_forget_bindings();
        // A 4-bit texel is two bytes, so a row of w texels is 2w bytes; the
        // default alignment of 4 only holds when that is a multiple of four.
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        while (glGetError() != GL_NO_ERROR) {}
        // Which internal format to ask for depends on what the driver does with
        // it, and the two cases are opposite:
        //
        //  * vc4 cannot render to B4G4R4A4, so st_ChooseTextureFormat's render
        //    target binding sends find_supported_format to RGBA8 and the nibbles
        //    are expanded: four bytes a texel, measured against bo_stats.  That
        //    is why the import above exists; this path is its fallback there.
        //  * everywhere else RGBA4 *is* renderable, the same table entry is
        //    chosen, and a sized GL_RGBA4 really is two bytes a texel -- asking
        //    for the unsized form there throws half the memory away.
        //
        // The sized spelling is only legal from ES 3.0 (ES2 requires
        // internalformat == format) and the engine knows which context it got:
        // gpu_q4_shift() is true exactly when the driver reports ESSL 3.
        const GLint internal = gpu_q4_shift() ? GL_RGBA4 : GL_RGBA;
        glTexImage2D(GL_TEXTURE_2D, 0, internal, w, h, 0, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4,
                     rev.data());
        if (GLenum e = glGetError()) {
                cerr << "texture upload failed: RGBA4 " << w << "x" << h
                     << " (0x" << hex << e << dec << "), "
                     << g_scene_tex.size() << " textures / " << g_tex_bytes << " B so far\n";
                report_mem("texture upload");
                exit(1);
        }
        g_tex_bytes += (size_t)w * h * 2;
        if (q4_tex_stats())
                fprintf(stderr, "q4tex  %5dx%-5d logical %6zu kB  upload (RGBA8, 2x)\n",
                        w, h, (size_t)w * h * 2 / 1024);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        upload_sync_point();
        g_up_tex_ms += shader_time_ms() - t0; ++g_up_tex;
        return t;
    }

GLuint GPU::make_q24_texture(const vector<float>& x, float scale){
        vector<uint8_t> data((size_t)x.size() * 4);
        for (size_t i = 0; i < x.size(); ++i) {
            int64_t q = (int64_t)llrintf(x[i] * scale) + 8388608;
            if (q < 0) q = 0;
            if (q > 16777215) q = 16777215;
            size_t o = i * 4;
            data[o + 0] = 0;
            data[o + 1] = (uint8_t)(q >> 16);
            data[o + 2] = (uint8_t)(q >> 8);
            data[o + 3] = (uint8_t)q;
        }
        return make_texture((int)x.size(), 1, data.data());
    }

// RMS weight vectors packed two q16 per texel: the norm pass writes two (or
// four) outputs per fragment, so a pair read halves its W fetches.
GLuint GPU::make_q16_pair_texture(const vector<float>& x){
        vector<uint8_t> data = x_pack(x, XFormat::I16_2);
        return make_texture(x_texels((int)x.size(), XFormat::I16_2), 1, data.data());
    }

GLuint GPU::make_q16_texture(const vector<float>& x){
        vector<uint8_t> data((size_t)x.size() * 4);
        for (size_t i = 0; i < x.size(); ++i) {
            uint16_t u = (uint16_t)quantize_act(x[i]);
            data[i * 4 + 0] = u >> 8; data[i * 4 + 1] = u & 255;
            data[i * 4 + 2] = 0; data[i * 4 + 3] = 255;
        }
        return make_texture((int)x.size(), 1, data.data());
    }

// A DEPTH_COMPONENT24 texture, the one surface the RGBA8 upload path cannot
// make.  Only the three-row logits plane asks for one (LOGITS_R3): the third
// row of every fragment leaves through gl_FragDepth, so the depth store is data.
// probes/store_ceiling_probe read the store back (0xffffff levels) and
// probes/three_lane_probe priced the attachment as free; the texture goes into
// the scene ledger like every other texture, so release_scene() deletes it and a
// model swap cannot leak it.
GLuint GPU::make_depth_texture(int w, int h){
        ++g_tl[2];
        GLuint t = 0;
        glGenTextures(1, &t); g_scene_tex.push_back(t);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, t);
        gl_state_forget_bindings();
        while (glGetError() != GL_NO_ERROR) {}
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, w, h, 0, GL_DEPTH_COMPONENT,
                     GL_UNSIGNED_INT, nullptr);
        if (GLenum e = glGetError()) {
                cerr << "texture upload failed: DEPTH_COMPONENT24 " << w << "x" << h
                     << " (0x" << hex << e << dec << "), " << g_scene_tex.size()
                     << " textures / " << g_tex_bytes << " B so far\n";
                report_mem("depth texture upload");
                exit(1);
        }
        // The driver allocates a 32-bit word per texel for a 24-bit depth
        // attachment; the ledger is a footprint, so it counts that.
        g_tex_bytes += (size_t)w * h * 4;
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        return t;
    }

// TARGET_LOG=1: how many targets, textures, depth textures and FBO attachments the
// run builds, and how many targets reset_targets() releases.  A plane rebuilt a
// draw is milliseconds and hides in the same bucket as a submit; counting the
// constructions is the only thing that separates them from the draw's own cost.
void GPU::target_log_report() const {
        fprintf(stderr,
                "TARGET_LOG make_target=%ld make_texture=%ld make_depth=%ld attach=%ld "
                "reset_targets=%ld depth_bytes=%ld\n",
                g_tl[0], g_tl[1], g_tl[2], g_tl[3], g_tl[4], g_tl[5]);
}

Target GPU::make_target(int w, int h, bool depth){
        ++g_tl[0];
        if (w <= 0 || h <= 0 || w > max_target_dim_ || h > max_target_dim_) {
            cerr << "target " << w << "x" << h
                 << " exceeds GL target limit " << max_target_dim_ << "\n";
            exit(1);
        }
        Target t; t.w = w; t.h = h;
        t.tex = make_texture(w, h, nullptr);
        if (depth) { t.depth = make_depth_texture(w, h); g_tl[5] += (long)w * h * 4; }
        ++g_tl[3];
        glGenFramebuffers(1, &t.fbo); g_scene_fbo.push_back(t.fbo);
        bind_fbo(t.fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
        if (depth)
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                                   t.depth, 0);
        const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
        if (status != GL_FRAMEBUFFER_COMPLETE) {
            const GLenum err = glGetError();
            GLint max_tex = 0, max_rb = 0, max_vp[2] = { 0, 0 };
            glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_tex);
            glGetIntegerv(GL_MAX_RENDERBUFFER_SIZE, &max_rb);
            glGetIntegerv(GL_MAX_VIEWPORT_DIMS, max_vp);
            GLint depth_bits = 0;
            if (depth) glGetIntegerv(GL_DEPTH_BITS, &depth_bits);
            cerr << "FBO incomplete: " << w << "x" << h
                 << (depth ? " depth24" : "")
                 << " status 0x" << hex << status << dec
                 << " glerr 0x" << hex << err << dec
                 << " max_tex " << max_tex << " max_rb " << max_rb
                 << " max_viewport " << max_vp[0] << "x" << max_vp[1]
                 << " tex " << t.tex << (depth ? " depth tex " + std::to_string(t.depth) : "")
                 << " depth_bits " << depth_bits
                 << ", textures " << g_scene_tex.size()
                 << " / " << g_tex_bytes << " B\n";
            report_mem("FBO incomplete");
            exit(1);
        }
        return t;
    }

Target& GPU::target_for(int rows){
        auto it = targets_.find(rows);
        if (it != targets_.end()) return it->second;
        Target t = make_target(rows, 1);
        targets_[rows] = t;
        return targets_[rows];
    }


void GPU::attach_dump_fbo(Target& t){
        if (t.fbo) return;
        glGenFramebuffers(1, &t.fbo);
        bind_fbo(t.fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
}
