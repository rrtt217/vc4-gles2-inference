// Unit tests for the MMAD v1 adapter parser (no GPU, no model file).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <unistd.h>

#include "checks.h"
#include "core/adapter.h"
#include "core/model.h"

namespace {

uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
uint64_t rd64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

void put16(std::vector<uint8_t>& b, size_t off, uint16_t v) { std::memcpy(b.data() + off, &v, 2); }
void put32(std::vector<uint8_t>& b, size_t off, uint32_t v) { std::memcpy(b.data() + off, &v, 4); }
void put64(std::vector<uint8_t>& b, size_t off, uint64_t v) { std::memcpy(b.data() + off, &v, 8); }

void app16(std::vector<uint8_t>& b, uint16_t v) {
    uint8_t x[2] = {(uint8_t)v, (uint8_t)(v >> 8)};
    b.insert(b.end(), x, x + 2);
}
void app32(std::vector<uint8_t>& b, uint32_t v) {
    uint8_t x[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    b.insert(b.end(), x, x + 4);
}
void app64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t)(v >> (8 * i)));
}
void appf(std::vector<uint8_t>& b, float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    app32(b, bits);
}

uint32_t crc32(const std::vector<uint8_t>& d) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        init = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (uint8_t x : d) c = table[(c ^ x) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

uint64_t fnv_update(uint64_t h, const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
uint64_t content_hash(const std::vector<uint8_t>& table,
                      const std::vector<uint8_t>& data,
                      const std::vector<uint32_t>& offs) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < offs.size(); ++i) {
        const uint8_t* r = table.data() + i * 48;
        uint8_t head[18];
        std::memcpy(head, r, 2);          // kind
        std::memcpy(head + 2, r + 2, 4);  // dtype, flags, group, pad
        std::memcpy(head + 6, r + 6, 8);  // rows, cols
        std::memcpy(head + 14, r + 34, 4);// scale
        uint8_t norm[18];
        std::memcpy(norm, head, 18);
        norm[3] = norm[4] = norm[5] = 0;  // flags/group/pad are reserved
        h = fnv_update(h, norm, 18);
        h = fnv_update(h, data.data() + offs[i], (size_t)rd64(r + 22));
    }
    return h;
}

struct TSpec {
    uint16_t kind;
    uint8_t dtype;
    uint32_t rows, cols;
    float scale = 1.0f;
    std::vector<uint8_t> payload;
};

struct ModSpec {
    uint16_t layer;
    uint8_t target_id;
    uint8_t rank;
    float scale;
};

std::vector<uint8_t> f32_payload(const std::vector<float>& v) {
    std::vector<uint8_t> b;
    for (float x : v) appf(b, x);
    return b;
}

AdapterGeometry make_geom(uint8_t arch, int dim, int hidden, int layers,
                          int heads, int kv, int hs) {
    AdapterGeometry g;
    g.target_arch = arch;
    g.dim = dim; g.hidden = hidden; g.layers = layers;
    g.heads = heads; g.kv_heads = kv; g.head_size = hs;
    return g;
}

void append_meta(std::vector<uint8_t>& md, uint16_t key, const std::vector<uint8_t>& body) {
    app16(md, key);
    app16(md, 1);
    app32(md, (uint32_t)body.size());
    md.insert(md.end(), body.begin(), body.end());
}

std::vector<uint8_t> build_mmad(uint16_t type, const AdapterGeometry& g,
                                const std::vector<TSpec>& tensors,
                                const std::string& name, const std::string& base,
                                uint8_t state_dtype = 0, uint8_t state_flags = 3,
                                uint16_t default_r = 2, uint8_t lora_dtype = 0,
                                uint8_t lora_flags = 0, float default_alpha = 4.0f,
                                const std::vector<ModSpec>& mods = {}) {
    std::vector<uint8_t> geom;
    geom.push_back(g.target_arch);
    geom.push_back(0); geom.push_back(0); geom.push_back(0);
    app32(geom, (uint32_t)g.dim); app32(geom, (uint32_t)g.hidden);
    app32(geom, (uint32_t)g.layers); app32(geom, (uint32_t)g.heads);
    app32(geom, (uint32_t)g.kv_heads); app32(geom, (uint32_t)g.head_size);

    std::vector<uint8_t> table;
    std::vector<uint8_t> data;
    std::vector<uint32_t> offs;
    for (const TSpec& t : tensors) {
        while (data.size() % 16) data.push_back(0);
        offs.push_back((uint32_t)data.size());
        std::vector<uint8_t> r(48, 0);
        uint16_t kind = t.kind;
        std::memcpy(r.data(), &kind, 2);
        r[2] = t.dtype;
        std::memcpy(r.data() + 6, &t.rows, 4);
        std::memcpy(r.data() + 10, &t.cols, 4);
        uint64_t off = data.size();
        uint64_t blen = t.payload.size();
        std::memcpy(r.data() + 14, &off, 8);
        std::memcpy(r.data() + 22, &blen, 8);
        uint32_t c = crc32(t.payload);
        std::memcpy(r.data() + 30, &c, 4);
        std::memcpy(r.data() + 34, &t.scale, 4);
        table.insert(table.end(), r.begin(), r.end());
        data.insert(data.end(), t.payload.begin(), t.payload.end());
    }
    uint64_t ch = content_hash(table, data, offs);
    std::vector<uint8_t> md;
    append_meta(md, 1, geom);
    std::vector<uint8_t> nb(name.begin(), name.end()); nb.push_back(0);
    append_meta(md, 2, nb);
    std::vector<uint8_t> bb(base.begin(), base.end()); bb.push_back(0);
    append_meta(md, 3, bb);
    std::vector<uint8_t> hb; app64(hb, ch);
    append_meta(md, 4, hb);
    if (type == 1) {
        append_meta(md, 10, {state_dtype, state_flags, 0, 0});
    } else {
        std::vector<uint8_t> lm;
        app16(lm, default_r); lm.push_back(lora_dtype); lm.push_back(lora_flags);
        appf(lm, default_alpha);
        append_meta(md, 20, lm);
        std::vector<uint8_t> mb;
        for (const ModSpec& m : mods) {
            app16(mb, m.layer); mb.push_back(m.target_id); mb.push_back(m.rank);
            appf(mb, m.scale);
        }
        append_meta(md, 21, mb);
    }
    while (md.size() % 4) md.push_back(0);
    uint64_t meta_end = 64 + md.size();
    uint64_t table_end = meta_end + table.size();
    uint64_t data_off = (table_end + 15) / 16 * 16;
    uint64_t file_size = data_off + data.size();
    std::vector<uint8_t> out;
    out.push_back('M'); out.push_back('M'); out.push_back('A'); out.push_back('D');
    app16(out, 1); app16(out, type); app16(out, 64); app16(out, 0);
    app32(out, (uint32_t)tensors.size());
    app32(out, 64); app32(out, (uint32_t)md.size());
    app64(out, data_off); app64(out, file_size);
    uint32_t hc = crc32(out);
    app32(out, hc);
    out.insert(out.end(), 20, 0);
    out.insert(out.end(), md.begin(), md.end());
    out.insert(out.end(), table.begin(), table.end());
    out.insert(out.end(), (size_t)(data_off - table_end), 0);
    out.insert(out.end(), data.begin(), data.end());
    return out;
}

std::string g_path;

void write_blob(const std::vector<uint8_t>& b) {
    std::ofstream f(g_path, std::ios::binary);
    f.write((const char*)b.data(), (std::streamsize)b.size());
}

bool load_blob(const std::vector<uint8_t>& b, Adapter& a, std::string* err) {
    write_blob(b);
    return Adapter::load(g_path, a, err);
}

size_t find_tlv(const std::vector<uint8_t>& b, uint16_t want, size_t* hdr_off = nullptr) {
    size_t p = 64;
    size_t end = 64 + rd32(b.data() + 20);
    while (p + 8 <= end) {
        uint16_t key = rd16(b.data() + p);
        uint32_t ln = rd32(b.data() + p + 4);
        if (key == want) {
            if (hdr_off) *hdr_off = p;
            return p + 8;
        }
        p += 8 + ln;
    }
    return (size_t)-1;
}

void expect_reject(const std::vector<uint8_t>& b, const char* what) {
    Adapter a;
    std::string err;
    if (load_blob(b, a, &err))
        checks::fail(__FILE__, __LINE__, std::string("accepted invalid file: ") + what);
    else if (err.empty())
        checks::fail(__FILE__, __LINE__, std::string("rejected without error: ") + what);
}

}  // namespace

int main() {
    g_path = "/tmp/vc4_test_adapter_" + std::to_string(getpid()) + ".mmad";
    std::remove(g_path.c_str());

    // --- RWKV state: shared geometry, f32 payloads, shift present -------------
    const AdapterGeometry rg = make_geom(3, 4, 8, 2, 2, 0, 2);
    std::vector<TSpec> rw_t;
    std::vector<float> wkv_vals, sh_vals;
    for (int i = 0; i < 16; ++i) { wkv_vals.push_back((float)i); sh_vals.push_back((float)(i + 100)); }
    rw_t.push_back({1, 0, 8, 2, 1.0f, f32_payload(wkv_vals)});
    rw_t.push_back({2, 0, 2, 8, 1.0f, f32_payload(sh_vals)});
    std::vector<uint8_t> rw_blob = build_mmad(1, rg, rw_t, "rwkv-state", "base.mmcf");
    {
        Adapter a; std::string err;
        CHECK(load_blob(rw_blob, a, &err));
        CHECK_LL(a.version(), 1);
        CHECK_LL(a.type(), Adapter::kTypeRwkvState);
        CHECK_STR(a.name(), "rwkv-state");
        CHECK_STR(a.base_model(), "base.mmcf");
        CHECK(a.content_fnv64() != 0);
        CHECK_LL(a.tensors().size(), 2);
        if (a.tensors().size() == 2) {
            CHECK_LL(a.tensors()[0].kind, 0x01);
            CHECK_LL(a.tensors()[1].kind, 0x02);
            CHECK(a.tensors()[0].data[3] == 3.0f);
            CHECK(a.tensors()[1].data[7] == 107.0f);
        }
        CHECK_LL(a.state_flags(), 3);
        CHECK(a.has_shift());
        Model m;
        m.dim = 4; m.hidden = 8; m.layers = 2; m.heads = 2;
        m.head_dim = 2; m.kv_heads = 0; m.rwkv.arch = 1; m.rwkv.head_size = 2;
        CHECK(a.matches(m, &err));
        Model bad = m; bad.dim = 5;
        CHECK(!a.matches(bad, &err));
        CHECK(err.find("dim") != std::string::npos);
    }

    // RWKV state without optional shift.
    {
        std::vector<TSpec> t = {rw_t[0]};
        std::vector<uint8_t> b = build_mmad(1, rg, t, "rwkv-wkv", "base.mmcf", 0, 1);
        Adapter a; std::string err;
        CHECK(load_blob(b, a, &err));
        CHECK_LL(a.state_flags(), 1);
        CHECK(!a.has_shift());
    }

    // --- LoRA dense: f32, two modules, shapes from geometry -------------------
    const AdapterGeometry dg = make_geom(1, 8, 16, 2, 2, 1, 4);
    std::vector<TSpec> lora_t;
    std::vector<float> av, bv;
    for (int i = 0; i < 2 * 8; ++i) av.push_back((float)i * 0.5f);
    for (int i = 0; i < 8 * 2; ++i) bv.push_back((float)i * 0.25f);
    lora_t.push_back({0x10, 0, 2, 8, 1.0f, f32_payload(av)});
    lora_t.push_back({0x11, 0, 8, 2, 1.0f, f32_payload(bv)});
    std::vector<float> av2(3 * 8, 1.0f), bv2(16 * 3, 2.0f);
    lora_t.push_back({0x10, 0, 3, 8, 1.0f, f32_payload(av2)});
    lora_t.push_back({0x11, 0, 16, 3, 1.0f, f32_payload(bv2)});
    std::vector<ModSpec> mods = {{0, 0, 2, 2.0f}, {1, 4, 3, 1.5f}};
    std::vector<uint8_t> lora_blob = build_mmad(2, dg, lora_t, "lora-base",
                                               "base.mmcf", 0, 0, 2, 0, 0, 4.0f, mods);
    {
        Adapter a; std::string err;
        CHECK(load_blob(lora_blob, a, &err));
        CHECK(a.is_lora());
        CHECK_LL(a.default_r(), 2);
        CHECK_LL(a.lora_dtype(), 0);
        CHECK(!a.rslora());
        CHECK(a.default_alpha() == 4.0f);
        CHECK_LL(a.modules().size(), 2);
        if (a.modules().size() == 2) {
            CHECK(a.modules()[0].a_index == 0 && a.modules()[0].b_index == 1);
            CHECK(a.modules()[0].scale == 2.0f);
            CHECK(a.modules()[1].a_index == 2 && a.modules()[1].b_index == 3);
            CHECK(a.modules()[1].scale == 1.5f);
        }
        Model m;
        m.dim = 8; m.hidden = 16; m.layers = 2; m.heads = 2;
        m.kv_heads = 1; m.head_dim = 4;
        CHECK(a.matches(m, &err));
        Model moe = m; moe.experts = 2;
        CHECK(!a.matches(moe, &err));
    }

    // --- LoRA f16 and q8 payloads -------------------------------------------
    {
        const AdapterGeometry g16 = make_geom(1, 2, 2, 1, 1, 1, 1);
        std::vector<uint8_t> a16 = {0x00, 0x3C, 0x00, 0xC0}; // 1.0, -2.0
        std::vector<uint8_t> b16 = {0x00, 0x38, 0x00, 0x34}; // 0.5, 0.25
        std::vector<TSpec> t = {{0x10, 1, 1, 2, 1.0f, a16},
                                {0x11, 1, 2, 1, 1.0f, b16}};
        std::vector<ModSpec> mm = {{0, 0, 1, 1.0f}};
        auto b = build_mmad(2, g16, t, "f16", "base", 0, 0, 1, 1, 0, 1.0f, mm);
        Adapter ad; std::string err;
        CHECK(load_blob(b, ad, &err));
        CHECK_LL(ad.lora_dtype(), 1);
        CHECK(ad.tensors()[0].data[0] == 1.0f);
        CHECK(ad.tensors()[0].data[1] == -2.0f);
        CHECK(ad.tensors()[1].data[0] == 0.5f);
        CHECK(ad.tensors()[1].data[1] == 0.25f);

        const AdapterGeometry gq = make_geom(1, 4, 4, 1, 1, 1, 4);
        std::vector<uint8_t> aq = {127, 129, 64, 192}; // 127,-127,64,-64 as int8
        std::vector<uint8_t> bq = {10, 20, 30, 40};
        std::vector<TSpec> tq = {{0x10, 2, 1, 4, 0.5f, aq},
                                 {0x11, 2, 4, 1, 0.5f, bq}};
        auto bq_blob = build_mmad(2, gq, tq, "q8", "base", 0, 0, 1, 2, 0, 1.0f, mm);
        Adapter aq_ad; err.clear();
        CHECK(load_blob(bq_blob, aq_ad, &err));
        CHECK_LL(aq_ad.lora_dtype(), 2);
        CHECK(aq_ad.tensors()[0].data[0] == 63.5f);
        CHECK(aq_ad.tensors()[0].data[1] == -63.5f);
    }

    // --- Rejection matrix ----------------------------------------------------
    {
        expect_reject([&] { auto b = rw_blob; b[0] = 'X'; return b; }(), "bad magic");
        expect_reject([&] { auto b = rw_blob; put16(b, 4, 2); return b; }(), "bad version");
        expect_reject([&] { auto b = rw_blob; put16(b, 6, 3); return b; }(), "unknown type");
        expect_reject([&] { auto b = rw_blob; put16(b, 8, 63); return b; }(), "header size");
        expect_reject([&] { auto b = rw_blob; put16(b, 10, 1); return b; }(), "header flags");
        expect_reject([&] { auto b = rw_blob; b[44] = 1; return b; }(), "reserved bytes");
        expect_reject([&] { auto b = rw_blob; b[40] ^= 1; return b; }(), "header crc");
        expect_reject([&] { auto b = rw_blob; b.pop_back(); return b; }(), "truncated file");
        expect_reject([&] { auto b = rw_blob; put64(b, 32, (uint64_t)b.size() + 1); return b; }(),
                      "file_size mismatch");
        expect_reject([&] { auto b = rw_blob; put32(b, 16, 63); return b; }(), "meta offset");
        expect_reject([&] { auto b = rw_blob; put32(b, 20, 13); return b; }(), "meta alignment");
        expect_reject([&] { auto b = rw_blob; put64(b, 24, rd64(b.data() + 24) + 1); return b; }(),
                      "data alignment");
        expect_reject([&] { auto b = rw_blob; b[rd64(b.data() + 24)] ^= 1; return b; }(),
                      "payload crc");
        size_t table_off = 64 + rd32(rw_blob.data() + 20);
        expect_reject([&] { auto b = rw_blob; b[table_off + 40] = 1; return b; }(),
                      "record reserved");
        expect_reject([&] { auto b = rw_blob; put32(b, table_off + 30, 0); return b; }(),
                      "missing record crc");
        expect_reject([&] {
            auto b = rw_blob;
            size_t pos = find_tlv(b, 4);
            b[pos + 7] ^= 1;
            return b;
        }(), "content hash mismatch");
        expect_reject([&] {
            auto b = rw_blob;
            size_t hdr = 0;
            find_tlv(b, 2, &hdr);
            put16(b, hdr, 99);
            return b;
        }(), "unknown metadata key");
        expect_reject([&] {
            auto b = rw_blob;
            size_t pos = find_tlv(b, 1);
            b[pos] = 9;
            return b;
        }(), "bad geometry arch");

        std::vector<TSpec> no_wkv = {rw_t[1]};
        expect_reject(build_mmad(1, rg, rw_t, "rwkv", "b", 1, 3),
                      "state dtype f16 unsupported");
        expect_reject(build_mmad(1, rg, rw_t, "rwkv", "b", 0, 0),
                      "state flags without wkv");
        expect_reject(build_mmad(1, rg, no_wkv, "rwkv", "b", 0, 3),
                      "state missing wkv record");
        TSpec bad_shape = rw_t[0];
        bad_shape.rows = 7;
        bad_shape.payload.resize(7 * 2 * 4);
        expect_reject(build_mmad(1, rg, {bad_shape, rw_t[1]}, "rwkv", "b"),
                      "state wkv shape");

        // LoRA malformed combinations.
        expect_reject(build_mmad(2, dg, lora_t, "lora", "b", 0, 0, 2, 1, 0, 4.0f, mods),
                      "lora dtype mismatch");
        std::vector<ModSpec> dup = {{0, 0, 2, 2.0f}, {0, 0, 3, 1.5f}};
        expect_reject(build_mmad(2, dg, lora_t, "lora", "b", 0, 0, 2, 0, 0, 4.0f, dup),
                      "duplicate lora module");
        std::vector<ModSpec> bad_tid = {{0, 9, 2, 2.0f}, {1, 4, 3, 1.5f}};
        expect_reject(build_mmad(2, dg, lora_t, "lora", "b", 0, 0, 2, 0, 0, 4.0f, bad_tid),
                      "unknown lora target");
        std::vector<TSpec> swapped = {lora_t[1], lora_t[0], lora_t[2], lora_t[3]};
        expect_reject(build_mmad(2, dg, swapped, "lora", "b", 0, 0, 2, 0, 0, 4.0f, mods),
                      "swapped lora A/B");
        std::vector<ModSpec> bad_rank = {{0, 0, 3, 2.0f}, {1, 4, 3, 1.5f}};
        expect_reject(build_mmad(2, dg, lora_t, "lora", "b", 0, 0, 2, 0, 0, 4.0f, bad_rank),
                      "lora rank mismatch");
        expect_reject(build_mmad(2, rg, lora_t, "lora", "b", 0, 0, 2, 0, 0, 4.0f, mods),
                      "lora on rwkv base");
        expect_reject(build_mmad(2, dg, lora_t, "lora", "b", 0, 0, 2, 0, 0, 4.0f, {}),
                      "lora empty modules");
    }

    std::remove(g_path.c_str());
    if (!checks::g_fail) std::printf("test_adapter: all checks passed\n");
    return checks::g_fail ? 1 : 0;
}
