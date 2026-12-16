#include "core/adapter.h"
#include "core/model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr char kMagic[4] = {'M', 'M', 'A', 'D'};
constexpr uint16_t kVersion = 1;
constexpr uint16_t kHeaderSize = 64;
constexpr uint16_t kRecSize = 48;
constexpr uint16_t kMetaAlign = 4;
constexpr uint16_t kDataAlign = 16;

constexpr uint16_t kKeyGeometry = 1;
constexpr uint16_t kKeyName = 2;
constexpr uint16_t kKeyBaseModel = 3;
constexpr uint16_t kKeyContentFnv64 = 4;
constexpr uint16_t kKeyRwkvMeta = 10;
constexpr uint16_t kKeyLoraMeta = 20;
constexpr uint16_t kKeyLoraModules = 21;

constexpr uint16_t kKindStateWkv = 0x01;
constexpr uint16_t kKindStateShift = 0x02;
constexpr uint16_t kKindLoraA = 0x10;
constexpr uint16_t kKindLoraB = 0x11;

constexpr uint8_t kDtypeF32 = 0;
constexpr uint8_t kDtypeF16 = 1;
constexpr uint8_t kDtypeQ8 = 2;

static uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
static uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
static int32_t rdi32(const uint8_t* p) { int32_t v; std::memcpy(&v, p, 4); return v; }
static float rdf(const uint8_t* p) { float v; std::memcpy(&v, p, 4); return v; }

static uint32_t crc32_buf(const uint8_t* data, size_t n) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : (c >> 1);
            table[i] = c;
        }
        init = true;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i)
        crc = table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

static void fnv_bytes(uint64_t& h, const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
}
static void fnv_u16(uint64_t& h, uint16_t v) {
    uint8_t b[2] = {(uint8_t)v, (uint8_t)(v >> 8)};
    fnv_bytes(h, b, 2);
}
static void fnv_u32(uint64_t& h, uint32_t v) {
    uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8),
                    (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    fnv_bytes(h, b, 4);
}
static void fnv_f32(uint64_t& h, float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    fnv_u32(h, bits);
}

static float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while (!(mant & 0x400)) { mant <<= 1; --e; }
            mant &= 0x3FF;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static size_t dtype_bytes(uint8_t dt) {
    return dt == kDtypeF32 ? 4 : dt == kDtypeF16 ? 2 : dt == kDtypeQ8 ? 1 : 0;
}

static void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

static bool parse_nul_string(const std::vector<uint8_t>& body, std::string& out,
                             const char* what, std::string* err) {
    if (body.empty() || body.back() != 0) {
        set_err(err, std::string(what) + " metadata is not NUL-terminated");
        return false;
    }
    for (size_t i = 0; i + 1 < body.size(); ++i) {
        if (body[i] == 0) {
            set_err(err, std::string(what) + " metadata has an embedded NUL");
            return false;
        }
    }
    out.assign((const char*)body.data(), body.size() - 1);
    return true;
}

struct Rec {
    uint16_t kind = 0;
    uint8_t dtype = 0;
    uint32_t rows = 0, cols = 0;
    uint64_t off = 0, bytes = 0;
    uint32_t crc = 0;
    float scale = 1.0f;
    size_t payload_pos = 0;
};

static bool validate_geometry(const AdapterGeometry& g, std::string* err) {
    if (g.target_arch < 1 || g.target_arch > 4) {
        set_err(err, "unknown target_arch " + std::to_string(g.target_arch));
        return false;
    }
    if (g.dim <= 0 || g.hidden <= 0 || g.layers <= 0 || g.heads <= 0 || g.head_size <= 0) {
        set_err(err, "geometry dim/hidden/layers/heads/head_size must be positive");
        return false;
    }
    if (g.kv_heads < 0) {
        set_err(err, "geometry kv_heads must be non-negative");
        return false;
    }
    if (g.target_arch == 3 && g.kv_heads != 0) {
        set_err(err, "rwkv7 geometry must have kv_heads = 0");
        return false;
    }
    return true;
}

static bool decode_payload(const Rec& r, const uint8_t* p, std::vector<float>& out,
                           std::string* err) {
    const size_t n = (size_t)r.rows * (size_t)r.cols;
    out.clear();
    out.reserve(n);
    if (r.dtype == kDtypeF32) {
        for (size_t i = 0; i < n; ++i) out.push_back(rdf(p + i * 4));
    } else if (r.dtype == kDtypeF16) {
        for (size_t i = 0; i < n; ++i) out.push_back(half_to_float(rd16(p + i * 2)));
    } else if (r.dtype == kDtypeQ8) {
        for (size_t i = 0; i < n; ++i) {
            int8_t v;
            std::memcpy(&v, p + i, 1);
            out.push_back((float)v * r.scale);
        }
    } else {
        set_err(err, "unknown adapter tensor dtype " + std::to_string(r.dtype));
        return false;
    }
    return true;
}

static bool validate_tensors(const std::vector<AdapterTensor>& tensors, uint16_t type,
                             const AdapterGeometry& geom, uint8_t state_dtype,
                             uint8_t state_flags, uint16_t default_r,
                             uint8_t lora_dtype, uint8_t lora_flags,
                             float default_alpha,
                             const std::vector<AdapterModule>& modules,
                             const std::vector<Rec>& recs, std::string* err) {
    if (type == Adapter::kTypeRwkvState) {
        if (geom.target_arch != Adapter::kArchRwkv7) {
            set_err(err, "rwkv_state adapter requires target_arch rwkv7 (3)");
            return false;
        }
        if (state_dtype != kDtypeF32) {
            set_err(err, "rwkv_state only supports state_dtype f32 (0)");
            return false;
        }
        if (state_flags & ~(uint8_t)3) {
            set_err(err, "rwkv_state has unknown state_flags");
            return false;
        }
        if (!(state_flags & 1)) {
            set_err(err, "rwkv_state must set state_flags bit0 (has_wkv)");
            return false;
        }
        const size_t want_n = (state_flags & 2) ? 2 : 1;
        if (tensors.size() != want_n) {
            set_err(err, "rwkv_state tensor count does not match state_flags");
            return false;
        }
        const uint64_t wkv_rows = (uint64_t)geom.layers * (uint64_t)geom.heads *
                                  (uint64_t)geom.head_size;
        const AdapterTensor& w = tensors[0];
        if (w.kind != kKindStateWkv || w.dtype != kDtypeF32 ||
            w.rows != wkv_rows || w.cols != (uint64_t)geom.head_size) {
            set_err(err, "state_wkv shape/kind/dtype mismatch");
            return false;
        }
        if (state_flags & 2) {
            const AdapterTensor& sh = tensors[1];
            if (sh.kind != kKindStateShift || sh.dtype != kDtypeF32 ||
                sh.rows != (uint64_t)geom.layers ||
                sh.cols != (uint64_t)geom.dim * 2u) {
                set_err(err, "state_shift shape/kind/dtype mismatch");
                return false;
            }
        }
        return true;
    }
    if (type == Adapter::kTypeLora) {
        if (geom.target_arch != Adapter::kArchDenseHybrid &&
            geom.target_arch != Adapter::kArchMoe) {
            set_err(err, "lora adapter requires dense/moe target_arch");
            return false;
        }
        if (default_r == 0) {
            set_err(err, "lora default_r must be positive");
            return false;
        }
        if (lora_dtype > kDtypeQ8) {
            set_err(err, "unknown lora_dtype " + std::to_string(lora_dtype));
            return false;
        }
        if (lora_flags & ~(uint8_t)1) {
            set_err(err, "lora has unknown flags");
            return false;
        }
        if (!std::isfinite(default_alpha)) {
            set_err(err, "lora default_alpha is not finite");
            return false;
        }
        if (modules.empty() || tensors.size() != 2 * modules.size() ||
            recs.size() != tensors.size()) {
            set_err(err, "lora module table and tensor count do not match");
            return false;
        }
        std::vector<std::pair<uint32_t, uint32_t>> seen;
        for (size_t j = 0; j < modules.size(); ++j) {
            const AdapterModule& m = modules[j];
            if (m.target_id > 8) {
                set_err(err, "module " + std::to_string(j) +
                             ": unknown target_id " + std::to_string(m.target_id));
                return false;
            }
            if (m.rank == 0 || !std::isfinite(m.scale)) {
                set_err(err, "module " + std::to_string(j) + ": invalid rank or scale");
                return false;
            }
            std::pair<uint32_t, uint32_t> key((uint32_t)m.layer, (uint32_t)m.target_id);
            if (std::find(seen.begin(), seen.end(), key) != seen.end()) {
                set_err(err, "duplicate lora module");
                return false;
            }
            seen.push_back(key);
            const AdapterTensor& a = tensors[2 * j];
            const AdapterTensor& b = tensors[2 * j + 1];
            if (a.kind != kKindLoraA || b.kind != kKindLoraB) {
                set_err(err, "module " + std::to_string(j) +
                             ": records must be lora_A then lora_B");
                return false;
            }
            if (a.dtype != lora_dtype || b.dtype != lora_dtype) {
                set_err(err, "module " + std::to_string(j) +
                             ": tensor dtype does not match lora_dtype");
                return false;
            }
            if (a.rows != m.rank || b.cols != m.rank) {
                set_err(err, "module " + std::to_string(j) + ": rank mismatch");
                return false;
            }
            const uint64_t D = (uint64_t)geom.dim;
            const uint64_t hidden = (uint64_t)geom.hidden;
            const uint64_t kv = (uint64_t)geom.kv_heads * (uint64_t)geom.head_size;
            uint64_t in_dim = 0, out_dim = 0;
            bool check_shape = true;
            switch (m.target_id) {
            case 0: in_dim = D; out_dim = D; break;
            case 1: in_dim = D; out_dim = kv; break;
            case 2: in_dim = D; out_dim = kv; break;
            case 3: in_dim = D; out_dim = D; break;
            case 4: in_dim = D; out_dim = hidden; break;
            case 5: in_dim = D; out_dim = hidden; break;
            case 6: in_dim = hidden; out_dim = D; break;
            default: check_shape = false; break;
            }
            if (check_shape && (a.cols != in_dim || b.rows != out_dim)) {
                set_err(err, "module " + std::to_string(j) + ": projection shape mismatch");
                return false;
            }
        }
        return true;
    }
    set_err(err, "unknown adapter_type " + std::to_string(type));
    return false;
}

}  // namespace

bool Adapter::load(const std::string& path, Adapter& out, std::string* err) {
    out = Adapter();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        set_err(err, "cannot open adapter " + path);
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz < (std::streamoff)kHeaderSize) {
        set_err(err, "truncated MMAD header");
        return false;
    }
    f.seekg(0);
    std::vector<uint8_t> raw((size_t)sz);
    if (!f.read((char*)raw.data(), sz)) {
        set_err(err, "short read on adapter " + path);
        return false;
    }
    const uint8_t* h = raw.data();
    if (std::memcmp(h, kMagic, 4) != 0) {
        set_err(err, "not an MMAD container (bad magic)");
        return false;
    }
    const uint16_t version = rd16(h + 4);
    const uint16_t type = rd16(h + 6);
    const uint16_t header_size = rd16(h + 8);
    const uint16_t flags = rd16(h + 10);
    const uint32_t n_tensors = rd32(h + 12);
    const uint32_t meta_off = rd32(h + 16);
    const uint32_t meta_size = rd32(h + 20);
    const uint64_t data_off = rd64(h + 24);
    const uint64_t file_size = rd64(h + 32);
    const uint32_t header_crc = rd32(h + 40);
    if (version != kVersion) {
        set_err(err, "unsupported MMAD version " + std::to_string(version));
        return false;
    }
    if (type != kTypeRwkvState && type != kTypeLora) {
        set_err(err, "unknown adapter_type " + std::to_string(type));
        return false;
    }
    if (header_size != kHeaderSize) {
        set_err(err, "bad MMAD header size");
        return false;
    }
    if (flags != 0) {
        set_err(err, "MMAD header flags are reserved");
        return false;
    }
    for (int i = 44; i < 64; ++i) {
        if (h[i] != 0) {
            set_err(err, "MMAD header reserved bytes are non-zero");
            return false;
        }
    }
    if (meta_off != kHeaderSize || (meta_size % kMetaAlign) != 0) {
        set_err(err, "bad metadata offset/alignment");
        return false;
    }
    if ((data_off % kDataAlign) != 0) {
        set_err(err, "data_offset is not 16-byte aligned");
        return false;
    }
    if (header_crc != 0 && header_crc != crc32_buf(raw.data(), 40)) {
        set_err(err, "MMAD header CRC mismatch");
        return false;
    }
    if (file_size != raw.size()) {
        set_err(err, "file_size field does not match the file");
        return false;
    }
    if (data_off > raw.size()) {
        set_err(err, "data_offset is past EOF");
        return false;
    }
    const uint64_t meta_end = (uint64_t)meta_off + meta_size;
    if (meta_end > data_off) {
        set_err(err, "metadata block overlaps the data area");
        return false;
    }

    // Metadata TLVs.
    std::map<uint16_t, std::vector<uint8_t>> md;
    {
        size_t p = meta_off;
        const size_t end = (size_t)meta_end;
        while (p < end) {
            if (end - p < 8) {
                for (; p < end; ++p) {
                    if (raw[p] != 0) {
                        set_err(err, "non-zero metadata padding");
                        return false;
                    }
                }
                break;
            }
            const uint16_t key = rd16(raw.data() + p);
            const uint16_t typ = rd16(raw.data() + p + 2);
            const uint32_t ln = rd32(raw.data() + p + 4);
            if (key == 0 && typ == 0 && ln == 0) {
                for (; p < end; ++p) {
                    if (raw[p] != 0) {
                        set_err(err, "non-zero metadata padding");
                        return false;
                    }
                }
                break;
            }
            if ((uint64_t)p + 8 + ln > end) {
                set_err(err, "metadata entry " + std::to_string(key) +
                             " overruns the metadata block");
                return false;
            }
            if (typ != 1) {
                set_err(err, "metadata key " + std::to_string(key) +
                             " has an unsupported type");
                return false;
            }
            if (md.count(key)) {
                set_err(err, "duplicate metadata key " + std::to_string(key));
                return false;
            }
            md[key].assign(raw.begin() + p + 8, raw.begin() + p + 8 + ln);
            p += 8 + ln;
        }
    }
    const uint16_t extra = type == kTypeRwkvState ? kKeyRwkvMeta : kKeyLoraMeta;
    for (const auto& kv : md) {
        const uint16_t key = kv.first;
        if (key == kKeyGeometry || key == kKeyName || key == kKeyBaseModel ||
            key == kKeyContentFnv64 || key == extra)
            continue;
        if (type == kTypeLora && key == kKeyLoraModules) continue;
        set_err(err, "unknown metadata key " + std::to_string(key));
        return false;
    }
    for (uint16_t key : {(uint16_t)kKeyGeometry, (uint16_t)kKeyName,
                         (uint16_t)kKeyBaseModel, (uint16_t)kKeyContentFnv64,
                         extra}) {
        if (!md.count(key)) {
            set_err(err, "missing metadata key " + std::to_string(key));
            return false;
        }
    }
    if (type == kTypeLora && !md.count(kKeyLoraModules)) {
        set_err(err, "missing lora module metadata (key 21)");
        return false;
    }
    AdapterGeometry geom;
    {
        const auto& b = md[kKeyGeometry];
        if (b.size() != 28) {
            set_err(err, "geometry payload must be 28 B");
            return false;
        }
        geom.target_arch = b[0];
        geom.dim = rdi32(b.data() + 4);
        geom.hidden = rdi32(b.data() + 8);
        geom.layers = rdi32(b.data() + 12);
        geom.heads = rdi32(b.data() + 16);
        geom.kv_heads = rdi32(b.data() + 20);
        geom.head_size = rdi32(b.data() + 24);
        if (!validate_geometry(geom, err)) return false;
    }
    std::string name, base_model;
    if (!parse_nul_string(md[kKeyName], name, "name", err)) return false;
    if (!parse_nul_string(md[kKeyBaseModel], base_model, "base_model", err)) return false;
    if (md[kKeyContentFnv64].size() != 8) {
        set_err(err, "content_fnv64 metadata must be 8 B");
        return false;
    }
    const uint64_t stored_fnv = rd64(md[kKeyContentFnv64].data());

    // Tensor record table.
    const size_t table_off = (size_t)meta_end;
    const uint64_t table_bytes = (uint64_t)n_tensors * kRecSize;
    if (table_bytes > data_off || table_off > data_off - table_bytes) {
        set_err(err, "tensor record table overruns the data area");
        return false;
    }
    const size_t table_end = table_off + (size_t)table_bytes;
    for (size_t i = table_end; i < (size_t)data_off; ++i) {
        if (raw[i] != 0) {
            set_err(err, "non-zero padding before data area");
            return false;
        }
    }
    std::vector<Rec> recs;
    recs.reserve(n_tensors);
    std::vector<AdapterTensor> tensors;
    tensors.reserve(n_tensors);
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (uint32_t i = 0; i < n_tensors; ++i) {
        const uint8_t* r = raw.data() + table_off + (size_t)i * kRecSize;
        for (int k = 40; k < kRecSize; ++k) {
            if (r[k] != 0) {
                set_err(err, "tensor " + std::to_string(i) +
                             ": reserved record bytes are non-zero");
                return false;
            }
        }
        Rec rec;
        rec.kind = rd16(r);
        rec.dtype = r[2];
        const uint8_t rflags = r[3];
        const uint8_t group = r[4];
        rec.rows = rd32(r + 6);
        rec.cols = rd32(r + 10);
        rec.off = rd64(r + 14);
        rec.bytes = rd64(r + 22);
        rec.crc = rd32(r + 30);
        rec.scale = rdf(r + 34);
        if (rflags != 0 || group != 0) {
            set_err(err, "tensor " + std::to_string(i) +
                         ": flags/group are reserved");
            return false;
        }
        const size_t bpt = dtype_bytes(rec.dtype);
        if (bpt == 0) {
            set_err(err, "tensor " + std::to_string(i) +
                         ": unknown dtype " + std::to_string(rec.dtype));
            return false;
        }
        if (rec.rows == 0 || rec.cols == 0) {
            set_err(err, "tensor " + std::to_string(i) + ": empty shape");
            return false;
        }
        uint64_t want = (uint64_t)rec.rows * (uint64_t)rec.cols;
        if (want > 0xFFFFFFFFFFFFFFFFull / bpt) {
            set_err(err, "tensor " + std::to_string(i) + ": shape overflows");
            return false;
        }
        want *= bpt;
        if (rec.bytes != want) {
            set_err(err, "tensor " + std::to_string(i) +
                         ": payload size does not match shape/dtype");
            return false;
        }
        if ((rec.off % kDataAlign) != 0) {
            set_err(err, "tensor " + std::to_string(i) +
                         ": offset is not 16-byte aligned");
            return false;
        }
        if (rec.off > raw.size() - (size_t)data_off ||
            rec.bytes > raw.size() - (size_t)data_off - rec.off) {
            set_err(err, "tensor " + std::to_string(i) + ": payload overruns EOF");
            return false;
        }
        rec.payload_pos = (size_t)data_off + (size_t)rec.off;
        if (rec.crc == 0) {
            set_err(err, "tensor " + std::to_string(i) + ": missing CRC");
            return false;
        }
        if (rec.crc != crc32_buf(raw.data() + rec.payload_pos, (size_t)rec.bytes)) {
            set_err(err, "tensor " + std::to_string(i) + ": payload CRC mismatch");
            return false;
        }
        if (!std::isfinite(rec.scale) || (rec.dtype == kDtypeQ8 && rec.scale < 0.0f)) {
            set_err(err, "tensor " + std::to_string(i) + ": invalid scale");
            return false;
        }
        const uint64_t start = rec.payload_pos;
        const uint64_t end = start + rec.bytes;
        for (const auto& rg : ranges) {
            if (start < rg.second && rg.first < end) {
                set_err(err, "tensor " + std::to_string(i) +
                             ": overlaps another tensor payload");
                return false;
            }
        }
        ranges.push_back({start, end});
        AdapterTensor t;
        t.kind = rec.kind;
        t.dtype = rec.dtype;
        t.rows = rec.rows;
        t.cols = rec.cols;
        t.scale = rec.scale;
        if (!decode_payload(rec, raw.data() + rec.payload_pos, t.data, err))
            return false;
        tensors.push_back(std::move(t));
        recs.push_back(rec);
    }
    // Content hash: Python's <HBBBBIIf layout (kind, dtype, 0,0,0, rows,
    // cols, scale) followed by the raw payload bytes of each record.
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < recs.size(); ++i) {
        const Rec& rec = recs[i];
        fnv_u16(hash, rec.kind);
        const uint8_t tail[4] = {rec.dtype, 0, 0, 0};
        fnv_bytes(hash, tail, 4);
        fnv_u32(hash, rec.rows);
        fnv_u32(hash, rec.cols);
        fnv_f32(hash, rec.scale);
        fnv_bytes(hash, raw.data() + rec.payload_pos, (size_t)rec.bytes);
    }
    if (hash != stored_fnv) {
        set_err(err, "content_fnv64 mismatch");
        return false;
    }

    uint8_t state_dtype = 0, state_flags = 0;
    uint16_t default_r = 0;
    uint8_t lora_dtype = 0, lora_flags = 0;
    float default_alpha = 0.0f;
    std::vector<AdapterModule> modules;
    if (type == kTypeRwkvState) {
        const auto& b = md[kKeyRwkvMeta];
        if (b.size() != 4) {
            set_err(err, "rwkv metadata must be 4 B");
            return false;
        }
        state_dtype = b[0];
        state_flags = b[1];
        if (b[2] != 0 || b[3] != 0) {
            set_err(err, "rwkv metadata padding is non-zero");
            return false;
        }
    } else {
        const auto& b = md[kKeyLoraMeta];
        if (b.size() != 8) {
            set_err(err, "lora metadata must be 8 B");
            return false;
        }
        default_r = rd16(b.data());
        lora_dtype = b[2];
        lora_flags = b[3];
        default_alpha = rdf(b.data() + 4);
        const auto& mb = md[kKeyLoraModules];
        if (mb.empty() || (mb.size() % 8) != 0) {
            set_err(err, "lora module table length is invalid");
            return false;
        }
        for (size_t p = 0; p < mb.size(); p += 8) {
            AdapterModule m;
            m.layer = rd16(mb.data() + p);
            m.target_id = mb[p + 2];
            m.rank = mb[p + 3];
            m.scale = rdf(mb.data() + p + 4);
            const size_t idx = modules.size();
            m.a_index = (uint32_t)(2 * idx);
            m.b_index = (uint32_t)(2 * idx + 1);
            modules.push_back(m);
        }
    }
    if (!validate_tensors(tensors, type, geom, state_dtype, state_flags,
                          default_r, lora_dtype, lora_flags, default_alpha,
                          modules, recs, err))
        return false;
    out.version_ = version;
    out.type_ = type;
    out.flags_ = flags;
    out.content_fnv64_ = stored_fnv;
    out.geometry_ = geom;
    out.name_ = std::move(name);
    out.base_model_ = std::move(base_model);
    out.tensors_ = std::move(tensors);
    out.state_dtype_ = state_dtype;
    out.state_flags_ = state_flags;
    out.default_r_ = default_r;
    out.lora_dtype_ = lora_dtype;
    out.lora_flags_ = lora_flags;
    out.default_alpha_ = default_alpha;
    out.modules_ = std::move(modules);
    return true;
}

AdapterGeometry Adapter::geometry_for_model(const Model& m) {
    AdapterGeometry g;
    g.target_arch = m.is_rwkv() ? kArchRwkv7
                  : m.is_encdec() ? kArchEncdec
                  : (m.experts > 0 ? kArchMoe : kArchDenseHybrid);
    g.dim = m.dim;
    g.hidden = m.hidden;
    g.layers = m.layers;
    g.heads = m.heads;
    g.kv_heads = m.is_rwkv() ? 0 : m.kv_heads;
    g.head_size = m.is_rwkv() ? m.rwkv.head_size
                 : (m.head_dim > 0 ? m.head_dim : (m.heads ? m.dim / m.heads : 0));
    return g;
}

bool Adapter::matches(const AdapterGeometry& g, std::string* err) const {
    struct Field { const char* name; int64_t a, b; };
    const Field fields[] = {
        {"target_arch", geometry_.target_arch, g.target_arch},
        {"dim", geometry_.dim, g.dim},
        {"hidden", geometry_.hidden, g.hidden},
        {"layers", geometry_.layers, g.layers},
        {"heads", geometry_.heads, g.heads},
        {"kv_heads", geometry_.kv_heads, g.kv_heads},
        {"head_size", geometry_.head_size, g.head_size},
    };
    for (const Field& f : fields) {
        if (f.a != f.b) {
            set_err(err, std::string("adapter geometry ") + f.name +
                         " mismatch: adapter " + std::to_string(f.a) +
                         ", model " + std::to_string(f.b));
            return false;
        }
    }
    return true;
}

bool Adapter::matches(const Model& m, std::string* err) const {
    return matches(geometry_for_model(m), err);
}
