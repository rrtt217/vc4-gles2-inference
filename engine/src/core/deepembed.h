#pragma once
// The DeepEmbed per-token table (docs/rwkv7.md, metadata key 24).
//
// An RWKV-7a channel mix multiplies relu(x W_k)^2 by a vector that depends on
// the token being run:
//
//     ss  = (xn2 @ s1) @ semb[layer, token].reshape(rank, rank)
//     mod = ss @ s2 + s0
//
// `semb` is 65536 x 1024 x 12 layers at 0.1B -- 816M parameters, 4.27x the
// backbone, 771 MiB at one int8 a value -- so it is not uploaded, not mapped
// and not held in RAM: it lives in an embedded non-mmap tail section at
// `de.tail_off` inside the `.mmcf` container, and this class reads one token
// record at a time with `pread`, keeps it in a fixed-size LRU, and hands back
// `de_dim` floats per (token, layer).
//
// Two properties are deliberate:
//
//   * **pread, never mmap.**  A Pi Zero's 32-bit address space and its CMA pool
//     must not carry a table it touches one 12 KB record of per token, and the
//     page cache must not either: every record read is followed by
//     POSIX_FADV_DONTNEED, because the record is already in this cache.
//   * **a fixed RAM budget.**  The cache is `DE_CACHE_MB` (default 8 MiB, about
//     680 q8-row tokens) and never grows, so a long prompt cannot turn the
//     table into a second copy of itself in memory.
//
// The per-token scales are a second, dense table in the same file.  At 48 B a
// token (q8-row) the whole thing is 3 MiB and is read once at open; the group
// formats' scales (768 B and 1536 B a token) are read with the record instead.

#include "core/model.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

// The modulation itself, from the three projections and one table row:
//
//     proj = xn2 @ s1                         [rank]
//     ss   = proj @ semb.reshape(rank, rank)  [rank]
//     mod  = ss @ s2 + s0                     [hidden]
//
// written into `mod` for the hidden slice [offset, offset + n).  It is a free
// function because two callers own the two halves of the work: the CPU layer
// loop multiplies its relu^2 hidden by it in place, and the fused GPU loop
// uploads it as a texture and multiplies there.  One implementation, so the two
// loops cannot drift apart.
//
// `semb` is `rank * rank` floats, row-major -- the way rwkv_v7a_demo.py
// reshapes the table's row.
void de_modulate(const float* s1, const float* s2, const float* s0,
                 const float* semb, const float* xn2,
                 int dim, int rank, float* mod, int offset, int n);

class DeepEmbedStore {
public:
    // Open the container and read its embedded DeepEmbed tail at `de.tail_off`,
    // checking it against metadata key 24.  Returns false with `err` filled
    // when the tail is missing, truncated, corrupt or describes a different
    // table -- the caller must refuse to run rather than fall back to an
    // unmodulated channel mix.  When `validate_only` is true (RWKV_DE=0
    // ablation), the header/size check still runs and the fd/cache stays closed
    // with zero bytes allocated.
    bool open(const std::string& container_path, const Model::DeepEmbed& de,
              int layers, std::string* err, bool validate_only = false);
    void close();
    ~DeepEmbedStore() { close(); }
    bool is_open() const { return fd_ >= 0; }

    // The dequantised table row for (token, layer): `de_dim` floats into `out`.
    void row(int token, int layer, float* out);
    // All `layers` rows for `token` (`layers * de_dim` floats into `out`) from
    // a single cache lookup / pread.
    void token_rows(int token, float* out);

    int de_dim() const { return de_dim_; }
    int rank() const { return rank_; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t bytes_read() const { return bytes_read_; }
    size_t slots() const { return n_slots_; }
    size_t slot_bytes() const { return slot_bytes_; }
    bool scales_resident() const { return scales_resident_; }
    bool scales_inline() const { return scales_inline_; }
    const char* scales_mode() const {
        if (scale_bytes_ == 0) return "none";
        if (scales_resident_) return "resident";
        return scales_inline_ ? "inline" : "per record";
    }

private:
    struct SlotRef {
        size_t slot;
        std::list<int>::iterator it;
    };
    int fetch(int token);
    uint8_t* slot_ptr(size_t slot);
    const uint8_t* scale_ptr(int token, const uint8_t* rec) const;
    void decode(const uint8_t* q, const uint8_t* sc, int layer, float* out) const;

    int fd_ = -1;
    int dtype_ = 0, rank_ = 0, group_ = 0, de_dim_ = 0, layers_ = 0, vocab_ = 0;
    size_t record_bytes_ = 0;      // one token's payload (+ inline scales), page-aligned
    size_t row_bytes_ = 0;         // one layer's row inside a record
    size_t scale_bytes_ = 0;       // one token's scales
    uint64_t payload_off_ = 0, scale_off_ = 0;
    bool scales_resident_ = false;
    bool scales_inline_ = false;
    std::vector<uint8_t> scales_;  // the whole scale table when it is resident
    std::vector<std::vector<uint8_t>> chunks_;  // lazy chunked cache up to n_slots_
    size_t n_slots_ = 0, slot_bytes_ = 0, chunk_slots_ = 1;
    std::list<int> lru_;           // tokens, front = most recently used
    std::unordered_map<int, SlotRef> map_;
    uint64_t hits_ = 0, misses_ = 0, bytes_read_ = 0;
};
