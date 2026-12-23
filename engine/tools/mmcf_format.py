"""The MMCF container layout, in one place.

Three tools read and write this format (`mmcf_pack.py`, `mmcf_dump.py`,
`mmcf_requant_q8.py`) and until 2026-11-14 each carried its own copy of the magic,
the record size, the `struct` format strings, the TLV helper and the tables of
dtypes, kinds and template kinds.  They happened to agree; the dtype table already
did not (q6 was missing from one copy, which is how P1-3 found it).  This module is
now the source, and `engine/gate/test_mmcf_format.py` proves it against real
containers and against the C++ reader.

Layout (little-endian, no implicit padding -- every `struct` format is `<`):

    0    magic "MMCF"
    4    version u16, header size u16, n_tensors u32, caps u32,
         meta_off u32? no: meta_off u32, meta_size u32, data_off u64, file_size u64
    40   header crc32 (of bytes 0..39, 0 = absent)
    44   reserved to header size (64)
    then the metadata TLV block, then the tensor record table, then the data.

A tensor record is 48 bytes in v2 and 64 in v3 (v3 appends `aux` for MoE)
and v4 (RWKV-7) keeps v3's 64-byte record unchanged: everything v4 adds is
model-wide (metadata key 16) or a new tensor *kind* whose shape the record
already carries, so no per-tensor field had to grow.  `rec_unpack` returns the
same 11-tuple for every version by padding the v2 case.

Versions: 2 dense, 3 mixture of experts, 4 RWKV-7.  The number is what lets an
older engine refuse a file at the header instead of half-loading it (a v4 file
carries tensors a v3 reader would ignore, and a reader that ignored them would
run a transformer block over an RWKV checkpoint).
"""

import struct
import zlib

MAGIC = b"MMCF"
HEADER_SIZE = 64
# magic, version, header size, n_tensors, caps, meta_off, meta_size, data_off, size
HEADER_FMT = "<4sHHIIIIQQ"
HEADER_CRC_OFF = 40
HEADER_CRC_SPAN = 40

REC_SIZE_V2 = 48
REC_SIZE_V3 = 64

# Container versions.  A file is dense (2), mixture of experts (3) or RWKV-7
# (4) and the reader dispatches on the number, not on a magic.
VERSION_DENSE = 2
VERSION_MOE = 3
VERSION_RWKV7 = 4
# 5 is the encoder-decoder family (a Marian checkpoint: an encoder stack, a
# cross-attention in every decoder layer, bias vectors and a learned position
# table).  It reuses v2's 48-byte record -- nothing here needs an `aux` -- and
# its dispatch is on the header version for the same reason v4's is: a v2
# reader must not half-load it.
VERSION_ENCDEC = 5


def rec_size(version):
    """Bytes per tensor record for a container version.

    v4 (RWKV-7) reuses v3's 64-byte record.  Nothing v4 adds is per tensor: the
    architecture's hyper-parameters (head width, the four low ranks, the
    LayerNorm epsilon) are model-wide and live in metadata key 16, and the new
    tensor kinds carry their shape in the record's existing rows/cols fields.
    A longer record would therefore be 16 zero bytes per tensor, and keeping 64
    is what lets one reader parse v2/v3/v4 tables with the same field offsets.
    """
    # v5 is the encoder-decoder's and it keeps v2's 48-byte record: the encoder
    # kinds carry their shape in the fields a dense record already has.  Only
    # v3/v4 (the `aux` expert index and RWKV's) are 64.
    return REC_SIZE_V3 if version in (3, 4) else REC_SIZE_V2


# --- dtypes -------------------------------------------------------------
# 6 is the 6-bit embedding body `mmcf_pack.py --head-q6` writes: two planes per row
# (dim/2 bytes of 4 bits, dim/4 bytes of 2) plus a per-row scale tensor.
#
# 7 is the 2-bit ternary body `--quant t3` writes: 16 weights an RGBA8 texel,
# four a byte, two bits a weight (bit 0 magnitude, bit 1 sign, so a weight is
# `mag * (1 - 2*sign)`), plus a per-row scale plane (part 3) exactly like
# `--q8-row-scale`.  It is only ever written for a matrix that *is* per-row
# ternary -- the packer certifies that before it packs (docs/checkpoint-container.md).
DT_F32, DT_I16, DT_Q8U8, DT_Q8I8, DT_Q4, DT_BLOB, DT_Q6, DT_T3 = range(8)
DTYPES = {DT_F32: "f32", DT_I16: "i16", DT_Q8U8: "q8u8", DT_Q8I8: "q8i8",
          DT_Q4: "q4", DT_BLOB: "blob", DT_Q6: "q6", DT_T3: "t3"}

# --- tensor ids ---------------------------------------------------------
# The id is kind(8) | layer(6) | part(2); part 0 is the tensor, parts 1/2 are a
# q4 matrix's group scale/min planes and part 3 is a q8 per-row scale plane.
#
# RWKV-7 (v4) reuses four ids and opens 17 of its own: the time-mix block has
# no qkv semantics, but its three projections are three (dim x dim) matrices in
# one row block (0x10, exactly how a qkv is read), and W_o / the channel-mix
# key / value have the same shapes as wo / w1 / w2 (0x11/0x12/0x15).  The
# remaining per-layer tensors are the ones a transformer block never had: six
# token-shift lerps, three low-rank bias vectors, three per-channel scales,
# three LayerNorms (w and b inside one row, like rms_att), the channel-mix
# lerp, and the four low-rank pairs (decay, value-residual, ICLR, gate).  The
# names follow llama.cpp's so a reader can compare the two.
KINDS = {
    1: "embedding", 2: "embedding_scale", 3: "rms_att", 4: "rms_ffn",
    5: "rms_final", 6: "q_norm", 7: "k_norm", 8: "embedding_i16",
    0x10: "qkv", 0x11: "wo", 0x12: "w1", 0x13: "w3", 0x14: "w13", 0x15: "w2",
    0x16: "router",
    0x17: "conv_in", 0x18: "conv_w", 0x19: "conv_out",
    0x1A: "time_mix_lerp", 0x1B: "time_mix_bias", 0x1C: "time_mix_scale",
    0x1D: "att_norm", 0x1E: "att_norm_2", 0x1F: "time_mix_ln",
    0x20: "logits_tile", 0x21: "channel_mix_lerp", 0x22: "tok_norm",
    0x23: "output_norm",
    0x24: "time_mix_w1", 0x25: "time_mix_w2",
    0x26: "time_mix_v1", 0x27: "time_mix_v2",
    0x28: "time_mix_a1", 0x29: "time_mix_a2",
    0x2A: "time_mix_g1", 0x2B: "time_mix_g2",
    0x30: "tokenizer_blob",
    # Version 5 (encoder-decoder).  The encoder layers get their own kinds
    # rather than reusing the decoder's `layer` bits, because the layer field is
    # what a reader indexes `qkv[l]` with and an encoder block is not that
    # matrix.  The bias vectors and the position table are f32 rows: a
    # quantised LayerNorm weight is a systematic per-channel gain, and there are
    # only 60 KiB of them.
    0x31: "enc_qkv", 0x32: "enc_wo", 0x33: "enc_w1", 0x34: "enc_w2",
    0x35: "cross_q", 0x36: "cross_k", 0x37: "cross_v", 0x38: "cross_o",
    0x39: "bias_dim", 0x3A: "bias_ffn", 0x3B: "logits_bias", 0x3C: "pos_table",
    # The BiCrossGate FFN's two matrices a SwiGLU does not have (metadata key
    # 23).  `up`/`down` reuse w1/w2, so only these two are new.  A reader that
    # predates them ignores the ids, and the container still loads -- but it
    # then runs a SwiGLU over w1/w2 and answers nonsense, which is why key 23 is
    # what makes the block readable at all: the kinds alone do not say the FFN
    # is a different block.
    0x3D: "bicross_q", 0x3E: "bicross_gate",
    # RWKV-7a DeepEmbed (metadata key 24).  The channel mix is modulated by a
    # per-token table, and three small per-layer tensors carry the projection
    # around it: `s1` (dim x rank, the checkpoint's own orientation), `s2`
    # **transposed** to (hidden x rank) so a row of the record is one output
    # channel's rank weights -- a Mat as the engine reads one -- and `s0`
    # (hidden).  All three are f32, one record each with rows = layers, like
    # every other RWKV vector group.  The table itself is not a tensor record:
    # it is 816M parameters, so it lives in a non-mmap tail section inside the
    # same container (see DE_MAGIC below).
    0x2C: "de_s1", 0x2D: "de_s2", 0x2E: "de_s0",
    # Haidass 2.0 (metadata key 25): Canon depthwise QKV conv, value residual
    # mix, per-head attention sigmoid gate, and exact N-gram lookup table.
    0x3F: "canon_w", 0x40: "value_mix", 0x41: "head_gate",
    0x42: "ngram_proj", 0x43: "ngram_table", 0x44: "ngram_scale",
    0x45: "ngram_bi_keys", 0x46: "ngram_bi_rows",
    0x47: "ngram_tri_keys", 0x48: "ngram_tri_rows",
}

# Kinds a per-layer record uses (the layer bits are 0 for the model-wide
# vector records and for the two global norms).
PER_LAYER_KINDS = frozenset([0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16,
                              0x17, 0x18, 0x19,
                              0x3D, 0x3E, 0x3F, 0x41,
                              0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B])

# The RWKV-7 ids as named constants, so the packer, the dump tool and the
# reader-side tables name the same number.
K_RWKV_LERP, K_RWKV_BIAS, K_RWKV_SCALE = 0x1A, 0x1B, 0x1C
K_RWKV_ATT_NORM, K_RWKV_ATT_NORM_2, K_RWKV_LN_X = 0x1D, 0x1E, 0x1F
K_RWKV_CM_LERP = 0x21
K_RWKV_TOK_NORM, K_RWKV_OUT_NORM = 0x22, 0x23
K_RWKV_W1, K_RWKV_W2 = 0x24, 0x25
K_RWKV_V1, K_RWKV_V2 = 0x26, 0x27
K_RWKV_A1, K_RWKV_A2 = 0x28, 0x29
K_RWKV_G1, K_RWKV_G2 = 0x2A, 0x2B
# The DeepEmbed projections (metadata key 24), as named constants so the packer,
# the dump tool and the reader name the same number.
K_DE_S1, K_DE_S2, K_DE_S0 = 0x2C, 0x2D, 0x2E
# Haidass 2.0 (metadata key 25) tensor kinds.
K_CANON_W = 0x3F
K_VALUE_MIX = 0x40
K_HEAD_GATE = 0x41
K_NGRAM_PROJ = 0x42
K_NGRAM_TABLE = 0x43
K_NGRAM_SCALE = 0x44
K_NGRAM_BI_KEYS = 0x45
K_NGRAM_BI_ROWS = 0x46
K_NGRAM_TRI_KEYS = 0x47
K_NGRAM_TRI_ROWS = 0x48
HAIDASS_KINDS = (K_CANON_W, K_VALUE_MIX, K_HEAD_GATE, K_NGRAM_PROJ,
                 K_NGRAM_TABLE, K_NGRAM_SCALE, K_NGRAM_BI_KEYS, K_NGRAM_BI_ROWS,
                 K_NGRAM_TRI_KEYS, K_NGRAM_TRI_ROWS)
# kind -> (branch, 0 = down projection rank x dim, 1 = up projection dim x rank)
RWKV_MATS = {
    K_RWKV_W1: ("decay", 0), K_RWKV_W2: ("decay", 1),
    K_RWKV_V1: ("value", 0), K_RWKV_V2: ("value", 1),
    K_RWKV_A1: ("iclr", 0), K_RWKV_A2: ("iclr", 1),
    K_RWKV_G1: ("gate", 0), K_RWKV_G2: ("gate", 1),
}

# The f32 per-channel vector groups of a v4 container: kind -> (name, group
# order).  The record is rows = layers (1 for the two globals) and
# cols = len(groups) * dim, with the groups in the order listed -- the HF/GGUF
# order, so a reader can compare against llama.cpp byte for byte.
RWKV_VECTORS = {
    K_RWKV_LERP:       ("time_mix_lerp", ("r", "w", "k", "v", "a", "g")),
    K_RWKV_BIAS:       ("time_mix_bias", ("w0", "a0", "v0")),
    K_RWKV_SCALE:      ("time_mix_scale", ("k_k", "k_a", "r_k")),
    K_RWKV_ATT_NORM:   ("att_norm", ("w", "b")),
    K_RWKV_ATT_NORM_2: ("att_norm_2", ("w", "b")),
    K_RWKV_LN_X:       ("time_mix_ln", ("w", "b")),
    K_RWKV_CM_LERP:    ("channel_mix_lerp", ("k",)),
    K_RWKV_TOK_NORM:   ("tok_norm", ("w", "b")),
    K_RWKV_OUT_NORM:   ("output_norm", ("w", "b")),
}
# The model-wide ones (rows = 1, layer bits 0).
RWKV_GLOBAL_VECTORS = (K_RWKV_TOK_NORM, K_RWKV_OUT_NORM)

# --- v5 bias rows (metadata key 21) -------------------------------------
# `bias_dim` is one f32 row a vector, cols = dim; `bias_ffn` the same for the
# 2048-wide fc1 biases.  The rows are grouped by block, in this order, and a
# reader indexes them arithmetically -- there is no table in the file:
#
#   dim rows: decoder layer l at  l*15,  rows q, k, v, o, cq, ck, cv, co,
#             ln1_w, ln1_b, ln2_w, ln2_b, ln3_w, ln3_b, fc2_b
#             encoder layer m at  layers*15 + m*9, rows q, k, v, o,
#             ln1_w, ln1_b, ln2_w, ln2_b, fc2_b
#   ffn rows: decoder layer l at l, encoder layer m at layers + m
#
# The two counts are metadata key 21's <HH>.  A reader that finds a different
# count refuses the file rather than indexing past the tensor.
BIAS_DIM_ORDER = ("q", "k", "v", "o", "cq", "ck", "cv", "co",
                  "ln1_w", "ln1_b", "ln2_w", "ln2_b", "ln3_w", "ln3_b", "fc2_b")
BIAS_ENC_DIM_ORDER = ("q", "k", "v", "o", "ln1_w", "ln1_b", "ln2_w", "ln2_b",
                      "fc2_b")

# --- RWKV-7 metadata (key 16) -------------------------------------------
# One record per model, 16 bytes: the architecture, the WKV head width, a flag
# word, the LayerNorm epsilon and the four low ranks.  The ranks cannot be
# derived: llama.cpp's fallback formula (round(d^e * m / 32) * 32) gives 160
# for 0.4B's gate where the config states 128, so the file carries them.
#
# The per-head group norm's epsilon (64e-5) is deliberately *not* here: it is
# part of the architecture (llama.cpp and the official numpy forward both
# hardcode it), and a model that wanted another one would be a different
# block, not a parameter.
KEY_RWKV = 16

# Metadata key 17: the head input's store scale exponent, one byte `k`.
#
# The vector that feeds the logits matvec is the final LayerNorm's output, and
# the engine writes it through the q16 activation format (+-127.996).  RWKV-7's
# 0.1B peaks at 315.6 there -- 2.5x the rail -- so the packer stores it *2^-k
# and multiplies every logits tile's scale by 2^k, which keeps the dot product
# in the model's own units with no kernel change.  Absent (or 0) = the input is
# written unscaled, which is every container packed before 2026-11-16.
KEY_LOGIT_SHIFT = 17

# Metadata key 18: the per-dimension rope frequency factors, `head_dim/2`
# little-endian f32s in ascending pair order.
#
# MiniCPM4 (and the BitCPM ternary QAT releases of it) scale rope pair i's
# angle by 1/factor[i] -- 32 different bases for a 64-wide head, which one
# theta cannot express:
#
#     freq_i = theta^(-2i/head_dim) / factor_i
#
# Only the *static* table is representable: the packer accepts it when the
# model's short and long tables agree and it does not stretch (see
# mmcf_hf.rope_factors).  Absent = every factor is 1.0, which is every
# container packed before 2026-11-18.
KEY_ROPE_FACTORS = 18


def pack_rope_factors(factors):
    """Metadata key 18's payload: one f32 per rope pair, pair 0 first."""
    return struct.pack("<%df" % len(factors), *[float(x) for x in factors])


def unpack_rope_factors(payload):
    """The inverse; a length that is not a multiple of 4 is a corrupt file."""
    if len(payload) % 4:
        raise ValueError("rope factor payload is %d bytes" % len(payload))
    return list(struct.unpack("<%df" % (len(payload) // 4), payload))


RWKV_META_FMT = "<BBBBfHHHH"    # arch, head_size, flags, pad, norm_eps, r_w, r_a, r_v, r_g
RWKV_META_SIZE = struct.calcsize(RWKV_META_FMT)
RWKV_ARCH_RWKV7 = 1
RWKV_ARCH_NAMES = {RWKV_ARCH_RWKV7: "rwkv7"}
# flags bit 0: the time-mix has the optional gate branch (W_g1/W_g2 present)
RWKV_FLAG_GATE = 1


def pack_rwkv_meta(arch=RWKV_ARCH_RWKV7, head_size=64, flags=0, norm_eps=1e-5,
                   r_w=0, r_a=0, r_v=0, r_g=0):
    """Metadata key 16's payload (16 bytes; see RWKV_META_FMT)."""
    return struct.pack(RWKV_META_FMT, int(arch), int(head_size), int(flags), 0,
                       float(norm_eps), int(r_w), int(r_a), int(r_v), int(r_g))


def parse_rwkv_meta(payload):
    """The inverse: the dict the reader and the dump tool use."""
    if len(payload) < RWKV_META_SIZE:
        raise ValueError("rwkv metadata is %d B, the record is %d"
                         % (len(payload), RWKV_META_SIZE))
    arch, head, flags, _pad, eps, r_w, r_a, r_v, r_g = \
        struct.unpack(RWKV_META_FMT, payload[:RWKV_META_SIZE])
    return dict(arch=arch, head_size=head, flags=flags, norm_eps=eps,
                r_w=r_w, r_a=r_a, r_v=r_v, r_g=r_g,
                gate=bool(flags & RWKV_FLAG_GATE))


# --- RWKV-7a DeepEmbed (metadata key 24 and the non-mmap tail section) ---
# A DeepEmbed channel mix multiplies relu(x W_k)^2 by a per-token, per-layer
# vector before the value matvec:
#
#     ss  = (xn2 @ s1) @ semb[layer, token].reshape(rank, rank)     # [rank]
#     mod = ss @ s2 + s0                                            # [hidden]
#     out = (relu(xk2 @ W_k)^2 * mod) @ W_v
#
# `semb` is `s_emb + ln0(emb) @ s_emb_x.T`, merged and quantised at pack time,
# and it is the model's largest tensor by far (65536 x 1024 x 12 layers = 816M
# parameters, 4.27x the backbone).  It is therefore **not a mapped tensor
# record**: it lives in a 4 KB-aligned non-mmap tail section inside the same
# `.mmcf` container, read with `pread` and never mapped, so a Pi Zero never
# spends address space or CMA on a table it touches one 12 KB record of per
# token.  The container carries the three small projections (kinds
# 0x2C/0x2D/0x2E) and key 24, which names `tail_off` and what the tail must
# contain; a reader that finds the key without a valid tail refuses the file
# rather than running a plain RWKV-7 channel mix.
KEY_DEEPEMBED = 24
DE_META_FMT = "<BBBBHHIIQ"   # version, dtype, rank, flags, group, pad, de_dim, vocab, tail_off
DE_META_SIZE = struct.calcsize(DE_META_FMT)
DE_VERSION = 1
# The table's storage.  The engine reads all four; `bf16` is the unquantised
# reference the DeepEmbed measurements were taken against (docs/rwkv7.md).
DE_DTYPE_BF16, DE_DTYPE_Q8_ROW, DE_DTYPE_Q8_G32, DE_DTYPE_Q4_G32 = 1, 2, 3, 4
DE_DTYPE_NAMES = {DE_DTYPE_BF16: "bf16", DE_DTYPE_Q8_ROW: "q8-row",
                  DE_DTYPE_Q8_G32: "q8-g32", DE_DTYPE_Q4_G32: "q4-g32"}
DE_DTYPES = {v: k for k, v in DE_DTYPE_NAMES.items()}
# flags bit 0: `s_emb_x` was folded into the table at pack time (the only form
# the engine reads -- the merge is a per-token matvec the runtime would
# otherwise repeat 12 times a token).
# flags bit 1: the table is stored in the container's embedded non-mmap tail.
DE_FLAG_MERGED = 1
DE_FLAG_TAIL = 2

# The embedded tail section (at `tail_off`, 4 KB-aligned): a 64-byte header,
# the per-token scale table, then the payload.  `scale_off` and `payload_off`
# inside this header are relative to `tail_off`.
#
#   payload   vocab records of `record_bytes` (rounded up to 4 KB), token-major:
#             record t holds layer 0's `de_dim` values, then layer 1's, ...
#   scales    vocab records of `scale_bytes`, the same order.  One contiguous
#             pread per token either way; the scales are read whole into RAM at
#             open when they fit (3 MiB for q8-row), which is what keeps a q8-row
#             record at exactly 3 pages of payload.
DE_MAGIC = b"MMCFDE01"
DE_HEADER_SIZE = 64
DE_HEADER_FMT = "<8sHBBIIIIIQQQII"
DE_RECORD_ALIGN = 4096


def pack_de_meta(version=DE_VERSION, dtype=DE_DTYPE_Q8_ROW, rank=32, flags=0,
                 group=0, de_dim=0, vocab=0, tail_off=0):
    """Metadata key 24's payload (24 bytes; see DE_META_FMT)."""
    return struct.pack(DE_META_FMT, int(version), int(dtype), int(rank),
                       int(flags), int(group), 0, int(de_dim), int(vocab),
                       int(tail_off))


def parse_de_meta(payload):
    """The inverse: the dict the reader and the dump tool use."""
    if len(payload) < DE_META_SIZE:
        raise ValueError("deepembed metadata is %d B, the record is %d"
                         % (len(payload), DE_META_SIZE))
    version, dtype, rank, flags, group, _pad, de_dim, vocab, tail_off = \
        struct.unpack(DE_META_FMT, payload[:DE_META_SIZE])
    return dict(version=version, dtype=dtype, rank=rank, flags=flags,
                group=group, de_dim=de_dim, vocab=vocab, tail_off=tail_off,
                merged=bool(flags & DE_FLAG_MERGED),
                tail=bool(flags & DE_FLAG_TAIL))


def de_payload_bytes(dtype, de_dim):
    """Bytes one layer's row occupies in a payload record."""
    if dtype == DE_DTYPE_BF16:
        return de_dim * 2
    if dtype == DE_DTYPE_Q4_G32:
        return de_dim // 2
    return de_dim          # q8-row and q8-g32: one int8 a value


def de_scale_bytes(dtype, de_dim, group, layers):
    """Bytes one token's scales occupy in the scale table.

    q8-row keeps one f32 per layer (the row's max/127); the group formats keep
    one f16 per group of `group` values, plus a second f16 minimum for the
    asymmetric 4-bit form.  bf16 has no scales at all.
    """
    if dtype == DE_DTYPE_BF16:
        return 0
    if dtype == DE_DTYPE_Q8_ROW:
        return layers * 4
    groups = de_dim // group
    return layers * groups * 2 * (2 if dtype == DE_DTYPE_Q4_G32 else 1)


def de_scales_inline(dtype):
    """True when group scales live inside each token's payload record (`scale_off == 0`)."""
    return dtype in (DE_DTYPE_Q8_G32, DE_DTYPE_Q4_G32)


def de_tail_layout(dtype, de_dim, group, layers, vocab):
    """Return `(record_bytes, scale_bytes, scale_off, payload_off, tail_size)`.

    `scale_off` and `payload_off` are relative to the tail section's start.
    `q8-row` stores its compact scale table separately at `scale_off == 4096`
    (3 MiB at 0.1B, resident in RAM); `q8-g32` and `q4-g32` pack each token's
    scales inline immediately after `layers * row` (`scale_off == 0`) so a
    cache miss needs only one contiguous `pread`.
    """
    row = de_payload_bytes(dtype, de_dim)
    scale_bytes = de_scale_bytes(dtype, de_dim, group, layers)
    inline = de_scales_inline(dtype) and scale_bytes > 0
    if inline:
        record_bytes = -(-(layers * row + scale_bytes) // DE_RECORD_ALIGN) * DE_RECORD_ALIGN
        scale_off = 0
        payload_off = DE_RECORD_ALIGN
    elif scale_bytes == 0:
        record_bytes = -(-(layers * row) // DE_RECORD_ALIGN) * DE_RECORD_ALIGN
        scale_off = 0
        payload_off = DE_RECORD_ALIGN
    else:
        record_bytes = -(-(layers * row) // DE_RECORD_ALIGN) * DE_RECORD_ALIGN
        scale_off = DE_RECORD_ALIGN
        payload_off = -(-(scale_off + vocab * scale_bytes) // DE_RECORD_ALIGN) * DE_RECORD_ALIGN
    tail_size = payload_off + vocab * record_bytes
    return record_bytes, scale_bytes, scale_off, payload_off, tail_size


def pack_de_header(version, dtype, rank, vocab, layers, de_dim, group,
                   record_bytes, payload_off, scale_off, scale_bytes,
                   payload_crc):
    """The DeepEmbed tail's 64-byte header, header CRC included."""
    body = struct.pack(DE_HEADER_FMT, DE_MAGIC, int(version), int(dtype),
                       int(rank), int(vocab), int(layers), int(de_dim),
                       int(group), int(record_bytes), int(payload_off),
                       int(scale_off), int(scale_bytes), int(payload_crc), 0)
    assert len(body) == DE_HEADER_SIZE
    return body[:60] + struct.pack("<I", crc32(body[:60]))


def parse_de_header(raw):
    """The DeepEmbed tail header, parsed; raises ValueError on a bad magic or CRC."""
    if len(raw) < DE_HEADER_SIZE:
        raise ValueError("deepembed tail header is %d B" % len(raw))
    (magic, version, dtype, rank, vocab, layers, de_dim, group, record_bytes,
     payload_off, scale_off, scale_bytes, payload_crc, header_crc) = \
        struct.unpack(DE_HEADER_FMT, raw[:DE_HEADER_SIZE])
    if magic != DE_MAGIC:
        raise ValueError("not a deepembed tail (magic %r)" % magic)
    if header_crc != crc32(raw[:60]):
        raise ValueError("deepembed tail header crc mismatch")
    return dict(version=version, dtype=dtype, rank=rank, vocab=vocab,
                layers=layers, de_dim=de_dim, group=group,
                record_bytes=record_bytes, payload_off=payload_off,
                scale_off=scale_off, scale_bytes=scale_bytes,
                payload_crc=payload_crc)


# --- Haidass 2.0 (metadata key 25) --------------------------------------
KEY_HAIDASS = 25
HAIDASS_META_FMT = "<BBHBBBBIIII"
HAIDASS_META_SIZE = struct.calcsize(HAIDASS_META_FMT)
HAIDASS_VERSION = 1
HAIDASS_FLAG_CANON = 1
HAIDASS_FLAG_VALUE_RESIDUAL = 2
HAIDASS_FLAG_HEAD_GATE = 4
HAIDASS_FLAG_NGRAM = 8
HAIDASS_FLAG_EOS_RESETS = 16
HAIDASS_NG_F32, HAIDASS_NG_I16, HAIDASS_NG_Q8 = 0, 1, 2
HAIDASS_NG_NAMES = {HAIDASS_NG_F32: "f32", HAIDASS_NG_I16: "i16", HAIDASS_NG_Q8: "q8"}


def pack_haidass_meta(version=HAIDASS_VERSION, flags=0, rope_dim=0,
                      canon_kernel=0, ngram_insert_after=0, ngram_rank=0,
                      ngram_table_dtype=HAIDASS_NG_Q8, ngram_rows=0,
                      ngram_oov_row=0, ngram_bi_n=0, ngram_tri_n=0):
    """Metadata key 25's payload (24 bytes; see HAIDASS_META_FMT)."""
    return struct.pack(HAIDASS_META_FMT, int(version), int(flags),
                       int(rope_dim), int(canon_kernel),
                       int(ngram_insert_after), int(ngram_rank),
                       int(ngram_table_dtype), int(ngram_rows),
                       int(ngram_oov_row), int(ngram_bi_n), int(ngram_tri_n))


def parse_haidass_meta(payload):
    """The inverse of pack_haidass_meta."""
    if len(payload) < HAIDASS_META_SIZE:
        raise ValueError("haidass metadata is %d B, the record is %d"
                         % (len(payload), HAIDASS_META_SIZE))
    (version, flags, rope_dim, canon_kernel, ng_insert, ng_rank, ng_dtype,
     ng_rows, ng_oov, ng_bi, ng_tri) = struct.unpack(HAIDASS_META_FMT, payload[:HAIDASS_META_SIZE])
    return dict(
        version=version, flags=flags, rope_dim=rope_dim,
        canon_kernel=canon_kernel, ngram_insert_after=ng_insert,
        ngram_rank=ng_rank, ngram_table_dtype=ng_dtype,
        ngram_rows=ng_rows, ngram_oov_row=ng_oov,
        ngram_bi_n=ng_bi, ngram_tri_n=ng_tri,
        canon=bool(flags & HAIDASS_FLAG_CANON),
        value_residual=bool(flags & HAIDASS_FLAG_VALUE_RESIDUAL),
        head_gate=bool(flags & HAIDASS_FLAG_HEAD_GATE),
        ngram=bool(flags & HAIDASS_FLAG_NGRAM),
        eos_resets=bool(flags & HAIDASS_FLAG_EOS_RESETS),
    )


SCHEMES = {0: "i16", 1: "q8", 2: "q4", 3: "t3"}

# kind byte -> the name `mmcf_dump.py` prints.  Kind 1 covers both chatml and
# qwen, which is why the display name carries both.
TEMPLATE_KIND_NAMES = {0: "plain", 1: "chatml/qwen", 2: "minimind3", 3: "tinybrainbot"}

# name -> kind byte in metadata key 4.  The packer validates against this table
# (an unknown name used to become ChatML silently) and the engine's fallback path
# reads the *name*, so the two have to agree.
TEMPLATE_KINDS = {"plain": 0, "qwen": 1, "chatml": 1, "minimind3": 2, "tinybrainbot": 3}

# metadata key 5 mirrors the header's caps word: bit 3 is reserved and the packer
# never sets it, and the engine reads the word only to discard it.
CAPS = [(1, "chat"), (2, "tools"), (4, "vision"), (8, "reserved")]


def crc32(data):
    """The CRC the header and every tensor record carry."""
    return zlib.crc32(data) & 0xFFFFFFFF


def tlv(key, typ, payload):
    """One metadata entry: key u16, type u16, length u32, payload."""
    return struct.pack("<HHI", key, typ, len(payload)) + payload


def rec_unpack(rec):
    """(id, dtype, flags, group, rows, cols, off, bytes, crc, scale, aux)."""
    tid, dt, flags, group, _pad = struct.unpack("<HBBBB", rec[:6])
    rows, cols = struct.unpack("<II", rec[6:14])
    off, blen = struct.unpack("<QQ", rec[14:30])
    crc, = struct.unpack("<I", rec[30:34])
    scale, = struct.unpack("<f", rec[34:38])
    aux, = struct.unpack("<H", rec[38:40]) if len(rec) >= 40 else (0,)
    return tid, dt, flags, group, rows, cols, off, blen, crc, scale, aux


def pack_rec(tid, dt, flags, group, rows, cols, off, blen, crc, scale, aux=0,
             size=REC_SIZE_V3):
    """The inverse of rec_unpack; `size` truncates to the v2 layout."""
    b = struct.pack("<HBBBB", tid, dt, flags, group, 0)
    b += struct.pack("<II", rows, cols)
    b += struct.pack("<QQ", off, blen)
    b += struct.pack("<I", crc)
    b += struct.pack("<f", float(scale))
    b += struct.pack("<H", aux)
    # v2's 48-byte record is the 40 bytes above plus 8 reserved (zero) bytes; the
    # packer has always written them, so the round trip has to reproduce them.
    return b[:size] + b"\0" * max(0, size - len(b))


class Header:
    """The 64-byte header, parsed.  `raw` keeps the bytes for a round trip."""

    __slots__ = ("magic", "version", "header_size", "n_tensors", "caps",
                 "meta_off", "meta_size", "data_off", "file_size", "header_crc",
                 "header_crc_ok", "rec_size")

    def __init__(self, raw):
        if raw[:4] != MAGIC:
            raise ValueError("not an MMCF container (magic %r)" % raw[:4])
        (magic, self.version, self.header_size, self.n_tensors, self.caps,
         self.meta_off, self.meta_size, self.data_off, self.file_size) = \
            struct.unpack_from(HEADER_FMT, raw, 0)
        self.magic = magic
        self.header_crc, = struct.unpack_from("<I", raw, HEADER_CRC_OFF)
        self.header_crc_ok = (self.header_crc == 0 or
                              self.header_crc == crc32(raw[:HEADER_CRC_SPAN]))
        self.rec_size = rec_size(self.version)

    def pack(self):
        """Rebuild the first 64 bytes; used by the round-trip test."""
        out = struct.pack(HEADER_FMT, self.magic, self.version, self.header_size,
                          self.n_tensors, self.caps, self.meta_off, self.meta_size,
                          self.data_off, self.file_size)
        out += struct.pack("<I", crc32(out[:HEADER_CRC_SPAN]) if self.header_crc else 0)
        return out + b"\0" * (self.header_size - len(out))


def parse_header(raw):
    return Header(raw)
