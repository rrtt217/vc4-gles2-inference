// App: the engine's state and the load/prepare/upload steps that main() used to
// carry as `[&]` lambdas (2026-11-14, P2-1 of the 2026-11-13 audit).

#include "frontend/app.h"

#include <algorithm>
#include <filesystem>
#include <iostream>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <string>
#include <unordered_map>
#include <vector>

#include "core/common.h"
#include "core/adapter.h"

bool App::mount_adapter(const std::string& path, std::string& err) {
    Adapter a;
    if (!Adapter::load(path, a, &err)) return false;
    if (a.is_rwkv_state()) {
        if (!model.is_rwkv()) {
            err = "an rwkv_state adapter requires an RWKV-7 base model";
            return false;
        }
    } else if (a.is_lora()) {
        if (model.is_rwkv() || model.is_encdec() || model.is_moe() || model.is_bicross()) {
            err = "LoRA runtime supports dense transformer bases only";
            return false;
        }
        if (model.ffn_chunked) {
            err = "LoRA runtime does not support chunked-FFN containers";
            return false;
        }
        for (const AdapterModule& m : a.modules()) {
            if (m.target_id > 6) {
                err = "LoRA module target " + std::to_string(m.target_id) +
                      " (hybrid conv in/out projection) is not implemented";
                return false;
            }
        }
    } else {
        err = "adapter " + path + " has unsupported adapter_type " + std::to_string(a.type());
        return false;
    }
    if (!a.matches(model, &err)) return false;
    adapter = std::move(a);
    adapter_mounted = true;
    adapter_path = path;
    return true;
}

void App::unmount_adapter() {
    adapter = Adapter();
    adapter_mounted = false;
    adapter_path.clear();
}

void App::prepare_model() {
    if (getenv("Q8_PARTS"))
        model.apply_precision(getenv("Q8_LAYERS") ? getenv("Q8_LAYERS") : "", getenv("Q8_PARTS"));
    model.split_ffn(gpu.max_target_dim());
    // RWKV-7: qkv[l] is [W_r; W_k; W_v] in one matrix, and the layer loop
    // draws the three bands with three different inputs.  The split has to
    // happen while the weights are still borrowed from the container mapping
    // (release_map() drops it at the end of upload_weights()), so it runs here
    // with the other prepare-time steps and the swap repeats it.
    model.split_rwkv(getenv("RWKV_CHUNK_TEST") ? 2048 : gpu.max_target_dim());
    model.fuse_head_gate();        // Haidass: append 8 head_gate rows to qkv
    model.apply_q4_fmt();          // Q4_FMT=rgba4: gate matrices as 4-bit texels
    model.apply_hidden_scale();
    if (getenv("SHADER_TIME")) fprintf(stderr, "STARTUP %7.1f ms  ffn split\n", run_time_ms());
    if (getenv("Q4_WEIGHTS"))
        model.quantize_q4_weights(getenv("Q4_SCOPE") ? getenv("Q4_SCOPE") : "all");
    if (!opt.tools_json.empty() && model.seq < 768) model.seq = 768;
    if ((opt.worker || !opt.build_cache_prompt.empty()) && model.seq < 1024 && !getenv("SEQ")) model.seq = 1024;
    // The GL target limit bounds the *textures* the attention block allocates,
    // and since the long-context split (docs/long-context.md) the sequence is
    // spread over as many of them as it needs: a segment is at most one
    // texture, so the context is bounded by memory rather than by 2048.
    // MAX_SEG caps the number of segments, which is the only reason to refuse a
    // window the driver could still address.  RWKV-7 has no attention block at
    // all (its state is O(1): H*64*64 per layer plus two shift vectors), so it
    // allocates no seq-sized GL target and is not clamped here.
    if (!model.is_rwkv()) {
        const int target_limit = gpu.max_target_dim();
        const int max_seg = env_int("MAX_SEG", 16);
        const long capacity = (long)target_limit * (max_seg > 0 ? max_seg : 1);
        if (model.seq > capacity) {
            cerr << "SEQ " << model.seq << " exceeds " << max_seg << " segments of "
                 << target_limit << " (" << capacity << "); clamping to " << capacity << "\n";
            model.seq = (int)capacity;
        }
    }
    if (model.seq < 16) model.seq = 16;
    if (!system_from_cli && !model.default_system.empty()) system_prompt = model.default_system;
}

bool App::setup_from_model() {
    chat_tmpl.reset();
    opt.qwen_template = opt.minimind3_template = opt.tbb_template = false;
    if (!model.template_name.empty() || model.template_kind >= 0) {
        const int k = model.template_kind;
        bool want_qwen = false, want_mm3 = false, want_tbb = false;
        if (k == 3) { want_tbb = true; }
        else if (k == 2) { want_qwen = want_mm3 = true; }
        else if (k == 1) { want_qwen = true; }
        else if (k == 0) { want_qwen = want_mm3 = false; }
        else {   // unknown kind: fall back to the name
            want_tbb = model.template_name == "tinybrainbot";
            want_qwen = model.template_name == "qwen" || model.template_name == "minimind3";
            want_mm3 = model.template_name == "minimind3";
        }
        const bool was_qwen = opt.qwen_template, was_mm3 = opt.minimind3_template;
        opt.qwen_template = want_qwen;
        opt.minimind3_template = want_mm3;
        opt.tbb_template = want_tbb;
        if (opt.tbb_template) opt.qwen_template = false;   // its own markers, not chatml
        if (((!was_qwen && opt.qwen_template) || (!was_mm3 && opt.minimind3_template)) && !quiet)
            cerr << "template: " << (model.template_name.empty() ? "kind " + std::to_string(k) : model.template_name)
                 << " (from the checkpoint)\n";
    }
    // Metadata key 9: the model's own Jinja template.  When it is present it
    // is the prompt builder; template_kind stays as the fallback for
    // containers written before the key existed.  CHAT_TEMPLATE=<file>
    // overrides key 9 so a template can be iterated or enabled without
    // repacking the container.  A template the vendored engine cannot parse
    // is refused here, not silently swapped for a built-in one.
    const char* tmpl_env = getenv("CHAT_TEMPLATE");
    if (tmpl_env && *tmpl_env) {
        ifstream tf(tmpl_env, ios::binary);
        if (!tf) {
            cerr << "CHAT_TEMPLATE: cannot open " << tmpl_env << "\n";
            return false;
        }
        string src((istreambuf_iterator<char>(tf)), istreambuf_iterator<char>());
        chat_tmpl.reset(new ChatTemplate(src));
        if (!chat_tmpl->ok()) {
            cerr << "CHAT_TEMPLATE rejected (" << tmpl_env << "): " << chat_tmpl->error() << "\n";
            return false;
        }
        if (!quiet) cerr << "chat template: " << src.size()
             << " B from " << tmpl_env << " (CHAT_TEMPLATE override)\n";
    } else if (!model.chat_template.empty()) {
        chat_tmpl.reset(new ChatTemplate(model.chat_template));
        if (!chat_tmpl->ok()) {
            cerr << "chat template rejected: " << chat_tmpl->error() << "\n";
            return false;
        }
        if (!quiet) cerr << "chat template: " << model.chat_template.size()
             << " B from the checkpoint (" << model.chat_templates.size() << " variant(s))\n";
    }
    tokenizer.reset();
    if (model.tok_blob && !getenv("TOKENIZER")) {
        if (!tokenizer.load_memory(model.tok_blob, model.tok_blob_bytes, model.vocab)) return false;
        if (!quiet) cerr << "tokenizer: " << model.tok_blob_bytes << " B embedded in the checkpoint\n";
    } else if (!tokenizer.load(opt.tokenizer_path, model.vocab)) {
        return false;
    }
    tokenizer.set_bos(model.have_specials ? model.id_bos : 1);
    if (model.have_specials && !quiet)
        cerr << "specials: bos " << model.id_bos << " eos " << model.id_eos
             << " stop " << model.id_stop << " (from the checkpoint)\n";
    // The template's `{{ bos_token }}` / `{{ eos_token }}` need the *text* of
    // those ids, not just the id: LFM2.5's template starts with
    // `{{- bos_token -}}`, and handing it "" dropped the BOS from every chat
    // prompt (the tokenizer does not add one, because the template is
    // supposed to).  llama.cpp passes the strings; so must this.
    bos_str = tokenizer.id_text(model.id_bos);
    eos_str = tokenizer.id_text(model.id_eos);
    tokenizer.set_qwen(opt.qwen_template || opt.minimind3_template);
    tokenizer.set_bytelevel(opt.minimind3_template);
    // ... and the container's prefix policy (metadata key 10's third byte):
    // a SentencePiece vocabulary needs the space marker on every run between
    // template markers, which the byte-level models were never sensitive to.
    tokenizer.set_seg_prefix(model.sp_prefix);
    // RWKV-7's World vocabulary is greedy longest match over raw bytes: no BPE
    // merges, no <0xNN> spelling (docs/rwkv7.md).  The mode
    // belongs to the container, so it is set here where the tokenizer is built
    // -- and this function is the one the REPL's /model calls again, which is
    // what makes a swap out of (or into) an RWKV container set it correctly.
    tokenizer.set_rwkv(model.is_rwkv());
    tokenizer.set_unigram(model.tok_unigram);
    // A flat vocabulary segmented by longest match (metadata key 10's fifth
    // byte).  Like the two above, the mode belongs to the container, so a
    // /model swap into or out of such a file sets it here.
    tokenizer.set_greedy(model.tok_greedy);
    return true;
}

void App::upload_weights() {
    // The rmsnorm epsilon is model state that lives in the GPU (and, per
    // AGENTS.md, changing it changes the emitted shader text).  It used to
    // sit one line above this block, so a model swap kept the previous
    // model's value: invisible when reloading the same file, wrong for any
    // other container.
    gpu.set_rms_eps(model.rms_eps, model.rms_eps_stated);
    // Metadata key 19: the rms partial sums' width, a property of the
    // checkpoint (see shaders.h).  Set beside the epsilon and for the same
    // reason -- it changes the emitted text, so a swap has to restate it or the
    // second model runs the first one's store.
    set_rms_store_f32(model.rms_store_f32);
    // One list of everything that reaches a texture.  It exists so the progress
    // bar can know the total before the first texture does, and so a new tensor
    // group cannot be uploaded but forgotten in the count.  Empty Mats are the
    // precision a chunked or dense model does not use; the MoE branch has always
    // skipped them and now every branch does.
    vector<Mat*> mats;
    auto add_one = [&](Mat& m) { if (m.rows > 0) mats.push_back(&m); };
    auto add = [&](vector<Mat>& v) {
        for (auto& m : v) add_one(m);
    };
    // An RWKV-7 container's qkv is [W_r; W_k; W_v]: rwkv_r/k/v below are its
    // three row bands, so uploading qkv as well would put the same bytes in
    // textures twice.
    if (!model.is_rwkv()) add(model.qkv);
    add(model.rwkv_r);
    add(model.rwkv_k);
    add(model.rwkv_v);
    // The four low-rank pairs (decay, ICLR, value-residual, gate).  Empty Mats
    // are places the container does not use -- layer 0 has no value pair (it
    // records v_first instead) and an ungated model has no gate.
    add(model.rwkv_w1); add(model.rwkv_w2);
    add(model.rwkv_v1); add(model.rwkv_v2);
    add(model.rwkv_a1); add(model.rwkv_a2);
    add(model.rwkv_g1); add(model.rwkv_g2);
    add(model.wo);
    add(model.conv_in_b);
    add(model.conv_in_c);
    add(model.conv_in_x);
    add(model.conv_out);
    add(model.w13);
    // The BiCrossGate FFN's two extra matrices (metadata key 23).  They were
    // missing from this list, so every bicross draw read an unbound texture and
    // returned zero -- the model loaded, ran, and answered from a block whose
    // q/gate projections were all zero.  The list is the one place a tensor
    // group can be uploaded but forgotten, which is exactly what happened.
    add(model.bicross_q);
    add(model.bicross_gate);
    add(model.head_gate);
    // RWKV chunked (VC4) draws the cm halves, not the full 3072-row key/value;
    // uploading the full w1/w2 too would exceed the 2048-row texture limit.
    if (!model.is_rwkv() || !model.ffn_chunked) { add(model.w1); add(model.w2); }
    add(model.w3);
    add(model.w1a);
    add(model.w1b);
    add(model.w3a);
    add(model.w3b);
    add(model.w2a);
    add(model.w2b);
    add(model.router);
    for (auto& layer : model.moe) {
        for (auto& e : layer) {
            // A MoeExpert holds the whole FFN or its two chunks, never both.
            add_one(e.w1); add_one(e.w3); add_one(e.w2);
            add_one(e.w1a); add_one(e.w3a); add_one(e.w2a);
            add_one(e.w1b); add_one(e.w3b); add_one(e.w2b);
        }
    }
    // v5: the encoder stack and the cross-attention are ordinary Mats; the bias
    // rows and the LayerNorm (w,b) pairs are the two things a decoder-only
    // container never had, and they are uploaded after the matrices.
    add(model.u_enc_qkv);
    add(model.u_enc_wo);
    add(model.u_enc_w1);
    add(model.u_enc_w2);
    add(model.u_cross_q);
    add(model.u_cross_k);
    add(model.u_cross_v);
    add(model.u_cross_o);
    add(model.logits_tiles);
    uint64_t total = 0;
    for (const Mat* m : mats) total += mat_bytes(*m);
    // With MODEL_BORROW (the default) the weights are still in the checkpoint
    // mapping, so this loop is where the container is actually *read*: the pages
    // fault as their bytes reach a texture.  On the Pi that is 6.12 s of SD card
    // against 2.99 s of texture time, which is why the bar spans this phase.
    g_progress.begin("upload", total);
    // One finish for the whole batch, not one a texture: see
    // GPU::upload_batch_begin (the Pi paid 43.2 s of per-texture drains on the
    // t3 container).  drop_pages() below is still safe -- glTexImage2D consumes
    // its client pointer before it returns, per the GL spec, not at the finish.
    gpu.upload_batch_begin();
    uint64_t done = 0;
    // Prefetch one matrix ahead: the next matrix's bytes are read while this
    // one is being uploaded, so the SD faults overlap with texture work
    // instead of landing inside the next glTexImage2D.  The window is one
    // matrix, which the drop_pages() below keeps resident-free.
    const bool prefetch = !env_zero("UPLOAD_PREFETCH");
    // A container may alias: two records can name the same bytes, which is how a
    // block whose FFN is shared by layer pairs stores six groups for twelve
    // layers.  The reader gives each record its own `Mat` pointing into the same
    // mapping, so without this the GPU would make one texture per *record* and
    // pay the duplicated size in CMA -- the sharing would buy disk and page
    // cache and nothing else, which on the Pi is the least valuable resource.
    //
    // The rule is the bytes: a Mat that borrows the same mapping at the same
    // offset for the same length is the same matrix, so it reuses the first
    // one's handles.  Copied Mats (MODEL_BORROW=0, or a rewrite path that
    // materialised them) have no borrowed pointer and never alias, which is
    // correct -- equal size there does not mean equal bytes.
    struct AliasKey {
        const void* p; size_t bytes; int rows, cols;
        bool operator==(const AliasKey& o) const {
            return p == o.p && bytes == o.bytes && rows == o.rows && cols == o.cols;
        }
    };
    struct AliasKeyHash {
        size_t operator()(const AliasKey& k) const {
            size_t h = std::hash<const void*>()(k.p);
            h ^= std::hash<size_t>()(k.bytes) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= (size_t)k.rows * 1315423911u + (size_t)k.cols;
            return h;
        }
    };
    std::unordered_map<AliasKey, const Mat*, AliasKeyHash> uploaded;
    size_t aliased = 0;
    uint64_t saved_bytes = 0;
    for (size_t i = 0; i < mats.size(); ++i) {
        Mat* m = mats[i];
        const void* bytes = mat_borrowed_ptr(*m);
        if (bytes) {
            AliasKey k{bytes, mat_bytes(*m), m->rows, m->cols};
            auto it = uploaded.find(k);
            if (it != uploaded.end()) {
                // Same blob: take the first one's handles instead of uploading
                // again.  `tex_lo/tex_hi` and the q4 planes travel with `tex`
                // because a borrowed Mat is never rewritten after the upload.
                m->tex = it->second->tex;
                m->q4_param_tex = it->second->q4_param_tex;
                m->row_scale_tex = it->second->row_scale_tex;
                m->tex_lo = it->second->tex_lo;
                m->tex_hi = it->second->tex_hi;
                ++aliased;
                saved_bytes += mat_bytes(*m);
                done += mat_bytes(*m);
                g_progress.set(done);
                continue;
            }
            uploaded.emplace(k, m);
        }
        if (prefetch && i + 1 < mats.size()) model.prefetch(*mats[i + 1]);
        gpu.upload(*m);
        // The bytes just consumed are dead: drop their pages now instead of
        // holding the whole container in the page cache while the rest of it
        // becomes textures.  On the Pi those pages and the textures come from
        // the same movable pool, and a 200 MB container could not be uploaded
        // while it was also resident (models/pocket-0.3b, 2026-11-17).
        model.drop_pages(*m);
        done += mat_bytes(*m);
        g_progress.set(done);
    }
    gpu.upload_batch_end();
    g_progress.end();
    if (aliased) {
        // Say it out loud: the container's sharing bought its CMA saving here,
        // and a run that reports the file size against the texture size looks
        // like a leak without this line.
        std::cerr << "alias: " << aliased << " tensor(s) reused another's texture"
                  << " (" << (saved_bytes / 1024) << " KiB not uploaded twice)\n";
    }
    // The v5 bias/LayerNorm rows are NOT uploaded here: they are packed in the
    // container's formats, which the Session decides, so Session's constructor
    // uploads them after it has.  Doing it here sent them out one-value-a-texel
    // in front of an I16_2 reader.
    model.release_map();
#ifdef __GLIBC__
    malloc_trim(0);
#endif
}

bool App::load_prefix_cache_any(const string& path, vector<int>& toks, Session& session) {
    namespace fs = std::filesystem;
    // One place that loads and says so: a tool that checks "did the engine
    // really load this cache" greps for that line, so it must not depend on
    // whether the path was a file or a directory.
    auto load_one = [&](const string& p) -> bool {
        toks.clear();
        if (!session.load_prefix_cache(p, toks)) return false;
        if (!quiet) cerr << "PREFIX_CACHE " << p << " " << toks.size() << " tokens\n";
        return true;
    };
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        vector<string> files;
        for (const auto& e : fs::directory_iterator(path, ec))
            if (e.path().extension() == ".kv") files.push_back(e.path().string());
        std::sort(files.begin(), files.end());
        for (const string& f : files)
            if (load_one(f)) return true;
        return false;
    }
    return load_one(path);
}
