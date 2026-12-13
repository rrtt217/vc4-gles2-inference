// The DeepEmbed embedded non-mmap tail reader (core/deepembed.h).

#include "core/deepembed.h"
#include "core/switches.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

// The tail's 64-byte header, as engine/tools/mmcf_format.py writes it:
// <8sHBBIIIIIQQQII> -- magic, version, dtype, rank, vocab, layers, de_dim,
// group, record_bytes, payload_off, scale_off, scale_bytes, payload_crc,
// header_crc.  `payload_off` and `scale_off` are relative to `de.tail_off`.
constexpr int kHeaderSize = 64;
constexpr char kMagic[8] = {'M', 'M', 'C', 'F', 'D', 'E', '0', '1'};
// A scale table up to this size is read whole at open and kept resident; above
// it the scales travel with the record (q8-row is 3 MiB, q8-g32 50 MiB,
// q4-g32 100 MiB at 0.1B).
constexpr size_t kResidentScaleBytes = 16u << 20;

uint16_t rd16(const uint8_t* p){ uint16_t v; memcpy(&v, p, 2); return v; }
uint32_t rd32(const uint8_t* p){ uint32_t v; memcpy(&v, p, 4); return v; }
uint64_t rd64(const uint8_t* p){ uint64_t v; memcpy(&v, p, 8); return v; }

// CRC-32 (IEEE, the same polynomial the container header uses).
uint32_t crc32(const uint8_t* p, size_t n){
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : (c >> 1);
            table[i] = c;
        }
        init = true;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

// IEEE half -> float.  The group formats keep their scales as f16, and ARMv6
// has no __fp16, so this is the decode.
inline float half_to_float(uint16_t h){
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {                      // subnormal: normalise the mantissa
            exp = 1;
            while ((man & 0x400u) == 0) { man <<= 1; --exp; }
            man &= 0x3FFu;
            bits = sign | ((exp + 112) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

bool pread_full(int fd, uint8_t* dst, size_t n, uint64_t off){
    while (n > 0) {
        const ssize_t got = pread(fd, dst, n, (off_t)off);
        if (got <= 0) {
            if (got < 0 && errno == EINTR) continue;
            return false;
        }
        dst += got;
        off += (uint64_t)got;
        n -= (size_t)got;
    }
    return true;
}

}  // namespace

void de_modulate(const float* s1, const float* s2, const float* s0,
                 const float* semb, const float* xn2,
                 int dim, int rank, float* mod, int offset, int n){
    // proj = xn2 @ s1, the token's own row: no table lookup in this half.
    std::vector<float> proj((size_t)rank, 0.0f);
    for (int i = 0; i < dim; ++i) {
        const float x = xn2[i];
        const float* r = s1 + (size_t)i * rank;
        for (int j = 0; j < rank; ++j) proj[(size_t)j] += x * r[j];
    }
    // ss = proj @ semb, the row read as rank x rank.
    std::vector<float> ss((size_t)rank, 0.0f);
    for (int i = 0; i < rank; ++i) {
        const float p = proj[(size_t)i];
        const float* r = semb + (size_t)i * rank;
        for (int j = 0; j < rank; ++j) ss[(size_t)j] += p * r[j];
    }
    // mod = ss @ s2 + s0, for this slice of the hidden.
    for (int i = 0; i < n; ++i) {
        const int o = offset + i;
        const float* r = s2 + (size_t)o * rank;
        float acc = s0[o];
        for (int j = 0; j < rank; ++j) acc += ss[(size_t)j] * r[j];
        mod[i] = acc;
    }
}

bool DeepEmbedStore::open(const std::string& path, const Model::DeepEmbed& de,
                          int layers, std::string* err, bool validate_only){
    close();
    auto fail = [&](const std::string& what) {
        if (err) *err = what;
        close();
        return false;
    };
    if ((de.tail_off % 4096) != 0)
        return fail(path + ": unaligned DeepEmbed tail_off");
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return fail("cannot open " + path + ": " + strerror(errno));
    struct stat st {};
    if (fstat(fd_, &st) != 0) return fail("cannot stat " + path);
    const uint64_t file_size = (uint64_t)st.st_size;
    if (de.tail_off + kHeaderSize > file_size)
        return fail(path + ": truncated before DeepEmbed tail header");
    uint8_t head[kHeaderSize];
    if (!pread_full(fd_, head, sizeof head, de.tail_off))
        return fail(path + ": short DeepEmbed tail header");
    if (memcmp(head, kMagic, sizeof kMagic) != 0)
        return fail(path + ": missing or corrupt DeepEmbed tail (bad magic)");
    if (crc32(head, 60) != rd32(head + 60))
        return fail(path + ": DeepEmbed tail header crc mismatch");
    const int version = rd16(head + 8);
    dtype_ = head[10];
    rank_ = head[11];
    vocab_ = (int)rd32(head + 12);
    layers_ = (int)rd32(head + 16);
    de_dim_ = (int)rd32(head + 20);
    group_ = (int)rd32(head + 24);
    record_bytes_ = rd32(head + 28);
    const uint64_t rel_payload = rd64(head + 32);
    const uint64_t rel_scale = rd64(head + 40);
    scale_bytes_ = (size_t)rd64(head + 48);
    if (version != de.version || dtype_ != de.dtype || rank_ != de.rank ||
        vocab_ != de.vocab || de_dim_ != de.de_dim || group_ != de.group ||
        layers_ != layers) {
        return fail(path + ": the DeepEmbed tail describes a different table than the "
                    "container's key 24 (version " + std::to_string(version) +
                    " dtype " + std::to_string(dtype_) + " rank " + std::to_string(rank_) +
                    " vocab " + std::to_string(vocab_) + " dim " + std::to_string(de_dim_) +
                    " group " + std::to_string(group_) + " layers " + std::to_string(layers_) + ")");
    }
    // Bytes one layer's row occupies, and the per-token scales: the same two
    // formulas mmcf_format.py packs with, restated here so a reader never has
    // to trust the file's own arithmetic.
    row_bytes_ = (dtype_ == 1) ? (size_t)de_dim_ * 2
               : (dtype_ == 4) ? (size_t)de_dim_ / 2
                               : (size_t)de_dim_;
    const size_t groups = group_ ? (size_t)de_dim_ / (size_t)group_ : 0;
    const size_t want_scale = dtype_ == 1 ? 0
                              : dtype_ == 2 ? (size_t)layers_ * 4
                              : dtype_ == 3 ? (size_t)layers_ * groups * 2
                                            : (size_t)layers_ * groups * 4;
    if (want_scale != scale_bytes_)
        return fail(path + ": the record layout does not match its own header");
    scales_inline_ = (rel_scale == 0 && scale_bytes_ > 0);
    if (rel_payload < kHeaderSize || (rel_payload % 4096) != 0)
        return fail(path + ": invalid DeepEmbed tail payload offset");
    if (!scales_inline_ && scale_bytes_ > 0 && rel_scale < kHeaderSize)
        return fail(path + ": invalid DeepEmbed tail scale offset");
    payload_off_ = de.tail_off + rel_payload;
    scale_off_ = (!scales_inline_ && scale_bytes_ > 0) ? (de.tail_off + rel_scale) : 0;
    const size_t need_rec = row_bytes_ * (size_t)layers_ + (scales_inline_ ? scale_bytes_ : 0);
    if (need_rec > record_bytes_)
        return fail(path + ": the record layout does not match its own header");
    const uint64_t scale_end = (!scales_inline_ && scale_bytes_ > 0)
        ? (scale_off_ + (uint64_t)vocab_ * scale_bytes_)
        : 0;
    const uint64_t need = std::max(payload_off_ + (uint64_t)vocab_ * record_bytes_, scale_end);
    if (file_size < need)
        return fail(path + ": truncated DeepEmbed tail (" + std::to_string(file_size) +
                    " B, the table needs " + std::to_string(need) + ")");
    if (validate_only) {
        // RWKV_DE=0 ablation: tail is verified above, keep zero RAM allocated.
        ::close(fd_); fd_ = -1;
        scales_resident_ = false;
        n_slots_ = 0; slot_bytes_ = record_bytes_; chunk_slots_ = 1;
        return true;
    }
    scales_resident_ = !scales_inline_ && scale_bytes_ > 0 &&
                       (uint64_t)vocab_ * scale_bytes_ <= kResidentScaleBytes;
    if (scales_resident_) {
        scales_.resize((size_t)vocab_ * scale_bytes_);
        if (!pread_full(fd_, scales_.data(), scales_.size(), scale_off_))
            return fail(path + ": short scale table in DeepEmbed tail");
        posix_fadvise(fd_, (off_t)scale_off_, (off_t)scales_.size(), POSIX_FADV_DONTNEED);
    }
    // DE_CACHE_MB: the fixed RAM budget for token records (default 8 MiB, about
    // 680 q8-row tokens at 12 KB), allocated lazily in chunks so short runs or
    // small vocabularies never pre-commit the full pool.
    const size_t budget = (size_t)std::max(0, sw_int("DE_CACHE_MB", 8)) * 1024u * 1024u;
    slot_bytes_ = record_bytes_ + ((scales_resident_ || scales_inline_ || scale_bytes_ == 0) ? 0 : scale_bytes_);
    n_slots_ = std::max<size_t>(1, budget / slot_bytes_);
    chunk_slots_ = std::min<size_t>(32, n_slots_);
    return true;
}

void DeepEmbedStore::close(){
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
    { std::vector<uint8_t> empty; scales_.swap(empty); }
    { std::vector<std::vector<uint8_t>> empty; chunks_.swap(empty); }
    lru_.clear();
    map_.clear();
    scales_resident_ = false;
    scales_inline_ = false;
    n_slots_ = 0;
    chunk_slots_ = 1;
}

uint8_t* DeepEmbedStore::slot_ptr(size_t slot){
    const size_t cidx = slot / chunk_slots_;
    const size_t csub = slot % chunk_slots_;
    while (chunks_.size() <= cidx) {
        const size_t i = chunks_.size();
        const size_t cnt = std::min(chunk_slots_, n_slots_ - i * chunk_slots_);
        chunks_.emplace_back(cnt * slot_bytes_, 0);
    }
    return chunks_[cidx].data() + csub * slot_bytes_;
}

const uint8_t* DeepEmbedStore::scale_ptr(int token, const uint8_t* rec) const {
    if (scales_resident_) return scales_.data() + (size_t)token * scale_bytes_;
    if (scales_inline_) return rec + (size_t)layers_ * row_bytes_;
    return rec + record_bytes_;
}

int DeepEmbedStore::fetch(int token){
    auto it = map_.find(token);
    if (it != map_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second.it);   // most recently used
        ++hits_;
        return (int)it->second.slot;
    }
    ++misses_;
    size_t slot;
    if (map_.size() < n_slots_) {
        slot = map_.size();
    } else {
        auto last = std::prev(lru_.end());
        const int victim = *last;
        slot = map_[victim].slot;
        map_.erase(victim);
        lru_.erase(last);
    }
    uint8_t* rec = slot_ptr(slot);
    const uint64_t off = payload_off_ + (uint64_t)token * record_bytes_;
    if (!pread_full(fd_, rec, record_bytes_, off)) {
        // A short read is not a recoverable state: the row would be garbage.
        // Leave the slot unmapped so the next call reads it again, and say so
        // once -- the caller cannot tell a zero row from a real one.
        static bool warned = false;
        if (!warned) {
            fprintf(stderr, "deepembed: short read of token %d at offset %llu\n",
                    token, (unsigned long long)off);
            warned = true;
        }
        memset(rec, 0, record_bytes_);
    }
    bytes_read_ += record_bytes_;
    // The record is in this cache now, so the kernel's copy is waste: on a Pi
    // the page cache and the textures come from the same movable pool.
    posix_fadvise(fd_, (off_t)off, (off_t)record_bytes_, POSIX_FADV_DONTNEED);
    if (!scales_resident_ && !scales_inline_ && scale_bytes_) {
        const uint64_t soff = scale_off_ + (uint64_t)token * scale_bytes_;
        if (!pread_full(fd_, rec + record_bytes_, scale_bytes_, soff))
            memset(rec + record_bytes_, 0, scale_bytes_);
        bytes_read_ += scale_bytes_;
        posix_fadvise(fd_, (off_t)soff, (off_t)scale_bytes_, POSIX_FADV_DONTNEED);
    }
    lru_.push_front(token);
    map_[token] = SlotRef{slot, lru_.begin()};
    return (int)slot;
}

void DeepEmbedStore::decode(const uint8_t* q, const uint8_t* sc, int layer,
                            float* out) const {
    const int n = de_dim_;
    switch (dtype_) {
    case 1: {   // bf16: the top half of an f32
        for (int i = 0; i < n; ++i) {
            const uint32_t bits = (uint32_t)rd16(q + 2 * (size_t)i) << 16;
            memcpy(out + i, &bits, 4);
        }
        return;
    }
    case 2: {   // q8-row: one f32 scale for the whole row
        const uint32_t sb = rd32(sc + (size_t)layer * 4);
        float s;
        memcpy(&s, &sb, sizeof s);
        for (int i = 0; i < n; ++i) out[i] = (float)(int8_t)q[i] * s;
        return;
    }
    case 3: {   // q8-g32: one f16 scale per group
        const uint8_t* ls = sc + (size_t)layer * ((size_t)n / (size_t)group_) * 2;
        for (int i = 0; i < n; ++i)
            out[i] = (float)(int8_t)q[i] * half_to_float(rd16(ls + (size_t)(i / group_) * 2));
        return;
    }
    case 4: {   // q4-g32: two nibbles a byte (even index low), f16 scale and min per group
        const uint8_t* ls = sc + (size_t)layer * ((size_t)n / (size_t)group_) * 4;
        for (int i = 0; i < n; ++i) {
            const int byte = q[i >> 1];
            const int nib = (i & 1) ? (byte >> 4) : (byte & 15);
            const uint8_t* g = ls + (size_t)(i / group_) * 4;
            out[i] = (float)nib * half_to_float(rd16(g)) + half_to_float(rd16(g + 2));
        }
        return;
    }
    default:
        memset(out, 0, sizeof(float) * (size_t)n);
        return;
    }
}

void DeepEmbedStore::row(int token, int layer, float* out){
    const int slot = fetch(token);
    const uint8_t* rec = slot_ptr((size_t)slot);
    const uint8_t* sc = scale_ptr(token, rec);
    decode(rec + (size_t)layer * row_bytes_, sc, layer, out);
}

void DeepEmbedStore::token_rows(int token, float* out){
    const int slot = fetch(token);
    const uint8_t* rec = slot_ptr((size_t)slot);
    const uint8_t* sc = scale_ptr(token, rec);
    for (int l = 0; l < layers_; ++l)
        decode(rec + (size_t)l * row_bytes_, sc, l, out + (size_t)l * de_dim_);
}
