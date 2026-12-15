# Lava quant GEMV: the GGUF bytes of a projection or an expert bank stay on the
# device and the matmul dequantizes them inside the kernel. The CUDA path
# (cuda_quant_dense.jl, cuda_quant_gemm.jl) quantizes the activation to Q8_1 and
# runs an integer dot with dp4a; Lava has no dp4a, and this port keeps the
# activation in F32, so every product is exact up to F32 accumulation. The
# weight decode follows the same GGML block layouts as the CUDA kernels.

using Lava.KernelAbstractions: @kernel, @index, @localmem, @synchronize

include("gguf_elem_decode.jl")

# Lanes per output row. Fixed at compile time: Lava bakes the SPIR-V
# LocalSize from workgroupsize, and a shape-dependent size would recompile
# the pipeline for every projection.
const _LQ_LANES = 64

# The IQ4_NL codebook, shared by IQ4_NL and IQ4_XS (ggml kvalues_iq4nl).
const _LQ_KVALUES_IQ4NL =
    Float32[-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

# Device-resident dense quant weight, in one of two layouts. LavaBlockQuant keeps
# the GGUF bytes: `data` holds rows 1..nrows in block order, row r starting at byte
# (r-1)*row_bytes. LavaQ8Quant is the repacked Q8_0 layout defined below.
abstract type LavaDenseQuant end

struct LavaBlockQuant <: LavaDenseQuant
    data::Lava.LavaArray{UInt8,1}
    data_u32::Union{Nothing, Lava.LavaArray{UInt32,1}}
    ggml_type::Int32
    kind::Int
    ne0::Int
    nrows::Int
    row_bytes::Int
end

function LavaBlockQuant(
    data::Lava.LavaArray{UInt8,1},
    ggml_type::Int32,
    kind::Int,
    ne0::Int,
    nrows::Int,
    row_bytes::Int,
)
    u32 = (data.offset & 3) == 0 && (length(data) & 3) == 0 && length(data) >= 4 ?
        Lava.GPUArrays.derive(UInt32, data, (length(data) >> 2,), 0) : nothing
    return LavaBlockQuant(data, u32, ggml_type, kind, ne0, nrows, row_bytes)
end

Base.size(q::LavaDenseQuant) = (q.nrows, q.ne0)
Base.size(q::LavaDenseQuant, d::Integer) = size(q)[d]
Base.ndims(::LavaDenseQuant) = 2
Base.length(q::LavaDenseQuant) = q.nrows * q.ne0
Base.sizeof(q::LavaBlockQuant) = sizeof(q.data)

# Expert banks take the K-quants Q2_K..Q6_K as well as the IQ and half types.
# The CUDA expert launcher has no Q5_K or Q6_K kernel, so Lava is wider there;
# both decoders are the ones the dense path already uses.
function _lq_expert_kind(t::Int32)
    I = Gesso.Inference
    t == I.GGML_TYPE_F32 && return _LQ_KIND_F32
    t == I.GGML_TYPE_BF16 && return _LQ_KIND_BF16
    t == I.GGML_TYPE_F16 && return _LQ_KIND_F16
    t == I.GGML_TYPE_Q2_K && return _LQ_KIND_Q2_K
    t == I.GGML_TYPE_Q3_K && return _LQ_KIND_Q3_K
    t == I.GGML_TYPE_Q4_K && return _LQ_KIND_Q4_K
    t == I.GGML_TYPE_Q5_K && return _LQ_KIND_Q5_K
    t == I.GGML_TYPE_Q6_K && return _LQ_KIND_Q6_K
    t == I.GGML_TYPE_IQ2_XS && return _LQ_KIND_IQ2_XS
    t == I.GGML_TYPE_IQ3_XXS && return _LQ_KIND_IQ3_XXS
    t == I.GGML_TYPE_IQ4_XS && return _LQ_KIND_IQ4_XS
    t == I.GGML_TYPE_IQ4_NL && return _LQ_KIND_IQ4_NL
    t == I.GGML_TYPE_Q2_0 && return _LQ_KIND_Q2_0
    t == I.GGML_TYPE_IQ2_XXS && return _LQ_KIND_IQ2_XXS
    t == I.GGML_TYPE_IQ2_S && return _LQ_KIND_IQ2_S
    t == I.GGML_TYPE_IQ3_S && return _LQ_KIND_IQ3_S
    t == I.GGML_TYPE_IQ1_M && return _LQ_KIND_IQ1_M
    return nothing
end

# Values per block for each kind: K-quant and IQ2/IQ3 superblocks hold 256,
# Q2_0 blocks 64, Q8_0 and IQ4_NL blocks 32. F32, BF16 and F16 are one value
# per element, so a row of any width is a whole number of blocks.
_lq_block_values(kind::Int) =
    kind == _LQ_KIND_F32 || kind == _LQ_KIND_BF16 || kind == _LQ_KIND_F16 ? 1 :
    kind == _LQ_KIND_Q8_0 || kind == _LQ_KIND_IQ4_NL ? 32 :
    kind == _LQ_KIND_Q2_0 ? 64 : 256

# Same rule as the CUDA side: a row is a whole number of blocks.
function _lq_eligible(s)
    s isa Gesso.Inference.QuantMatrix || return false
    kind = _lq_kind(s.ggml_type)
    kind === nothing && return false
    return s.ne0 % _lq_block_values(kind) == 0
end

# Q8_0 repacked is one int8 per value plus one F32 scale per 32 values: ne0 + ne0/8 bytes a row.
function _lq_device_bytes(s::Gesso.Inference.QuantMatrix)
    if s.ggml_type == Gesso.Inference.GGML_TYPE_Q8_0
        return Int64(s.nrows) * Int64(s.ne0 + s.ne0 ÷ 8)
    end
    return Int64(s.nrows) * Int64(s.row_bytes)
end

function _lq_upload(s::Gesso.Inference.QuantMatrix)
    bytes = collect(Gesso.Inference._quant_bytes(s))
    if s.ggml_type == Gesso.Inference.GGML_TYPE_Q8_0
        qs, d = _lq8_repack(bytes, s.nrows, s.ne0)
        return LavaQ8Quant(
            _lava_upload(UInt32, qs),
            _lava_upload(Float32, d),
            s.ne0,
            s.nrows,
        )
    end
    return LavaBlockQuant(
        _lava_upload(UInt8, bytes),
        s.ggml_type,
        _lq_kind(s.ggml_type),
        s.ne0,
        s.nrows,
        s.row_bytes,
    )
end

# Pure UInt32->Float32 IEEE-754 binary16 decode (zero-loop, avoids i16->double SPIR-V issues).
@inline function _lq_f16_u32_bits(h::UInt32)::Float32
    s = (h & UInt32(0x8000)) << 16
    e = (h >> 10) & UInt32(0x1f)
    m = h & UInt32(0x03ff)
    if e == UInt32(0)
        m == UInt32(0) && return reinterpret(Float32, s)
        sub = Float32(m) * reinterpret(Float32, UInt32(0x33800000)) # 2^-24 exact
        return reinterpret(Float32, s | reinterpret(UInt32, sub))
    elseif e == UInt32(31)
        return reinterpret(Float32, s | UInt32(0x7f800000) | (m << 13))
    end
    return reinterpret(Float32, s | ((e + UInt32(112)) << 23) | (m << 13))
end

# 32-bit word-coalesced readers for even byte offsets `boff` (0-based) on UInt32 buffers W32.
@inline function _lq_u16_even(W32, boff::Int)::UInt32
    w = @inbounds W32[(boff >> 2) + 1]
    return (boff & 2) == 0 ? (w & UInt32(0xffff)) : (w >> 16)
end

@inline _lq_f16_even(W32, boff::Int)::Float32 = _lq_f16_u32_bits(_lq_u16_even(W32, boff))

@inline function _lq_read_u32_even(W32, boff::Int)::UInt32
    w_idx = (boff >> 2) + 1
    (boff & 2) == 0 && return @inbounds W32[w_idx]
    lo = @inbounds W32[w_idx]
    hi = @inbounds W32[w_idx + 1]
    return (lo >> 16) | (hi << 16)
end

@inline function _lq_grid_dec4(db::Float32, gw::UInt32, s4b::UInt32)
    return (
        db * Float32(gw & UInt32(0xff)) * ((s4b & UInt32(1)) != UInt32(0) ? -1.0f0 : 1.0f0),
        db * Float32((gw >> 8) & UInt32(0xff)) * ((s4b & UInt32(2)) != UInt32(0) ? -1.0f0 : 1.0f0),
        db * Float32((gw >> 16) & UInt32(0xff)) * ((s4b & UInt32(4)) != UInt32(0) ? -1.0f0 : 1.0f0),
        db * Float32(gw >> 24) * ((s4b & UInt32(8)) != UInt32(0) ? -1.0f0 : 1.0f0),
    )
end

# Bit-exact 4-elem-per-lane 32-bit word decoders on even superblock offset `b` (c in 0..63).
@inline function _lq_iq4xs_dec4(W32, b::Int, c::Int, kv)
    d = _lq_f16_even(W32, b)
    sh = _lq_u16_even(W32, b + 2)
    ib = c >> 3
    r = (c & 7) << 2
    sl_u16 = _lq_u16_even(W32, b + 4 + ((ib >> 2) << 1))
    ls = ((sl_u16 >> (4 * (ib & 3))) & UInt32(15)) | (((sh >> (2 * ib)) & UInt32(3)) << 4)
    dl = d * Float32(Int32(ls) - Int32(32))
    qword = _lq_read_u32_even(W32, b + 8 + 16 * ib + (r & 15))
    s = r >= 16 ? 4 : 0
    return (
        dl * @inbounds(kv[Int((qword >> s) & UInt32(15)) + 1]),
        dl * @inbounds(kv[Int((qword >> (8 + s)) & UInt32(15)) + 1]),
        dl * @inbounds(kv[Int((qword >> (16 + s)) & UInt32(15)) + 1]),
        dl * @inbounds(kv[Int((qword >> (24 + s)) & UInt32(15)) + 1]),
    )
end

@inline function _lq_iq3s_dec4(W32, b::Int, c::Int, g3)
    k = c >> 3
    l = (c >> 1) & 3
    half = c & 1
    d = _lq_f16_even(W32, b)
    qh_u16 = _lq_u16_even(W32, b + 66 + ((k >> 1) << 1))
    qh = (qh_u16 >> (8 * (k & 1))) & UInt32(0xff)
    qs_u16 = _lq_u16_even(W32, b + 2 + 8 * k + 2 * l)
    qsb = (qs_u16 >> (8 * half)) & UInt32(0xff)
    gi = Int(qsb | ((qh << (8 - 2 * l - half)) & UInt32(256))) + _LQ_G3_S
    sb_u16 = _lq_u16_even(W32, b + 74 + 4 * k + (l & 2))
    s4b = (sb_u16 >> (8 * (l & 1) + 4 * half)) & UInt32(0x0f)
    sc_u16 = _lq_u16_even(W32, b + 106 + ((k >> 2) << 1))
    s4 = (sc_u16 >> (4 * (k & 3))) & UInt32(0x0f)
    db = d * Float32(Int32(2) * Int32(s4) + Int32(1))
    return _lq_grid_dec4(db, @inbounds(g3[gi + 1]), s4b)
end

@inline function _lq_iq2s_dec4(W32, b::Int, c::Int, g2)
    ib32 = c >> 3
    l = (c >> 1) & 3
    half = c & 1
    d = _lq_f16_even(W32, b)
    qh_u16 = _lq_u16_even(W32, b + 66 + ((ib32 >> 1) << 1))
    qh = (qh_u16 >> (8 * (ib32 & 1))) & UInt32(0xff)
    qs_u16 = _lq_u16_even(W32, b + 2 + 4 * ib32 + (l & 2))
    qsb = (qs_u16 >> (8 * (l & 1))) & UInt32(0xff)
    gi = Int(qsb | ((qh << (8 - 2 * l)) & UInt32(0x300))) + _LQ_G2_S
    sb_u16 = _lq_u16_even(W32, b + 34 + 4 * ib32 + (l & 2))
    s4b = (sb_u16 >> (8 * (l & 1) + 4 * half)) & UInt32(0x0f)
    sc_u16 = _lq_u16_even(W32, b + 74 + ((ib32 >> 1) << 1))
    sc = (sc_u16 >> (8 * (ib32 & 1))) & UInt32(0xff)
    s4 = l < 2 ? (sc & UInt32(0x0f)) : (sc >> 4)
    db = d * (0.5f0 + Float32(s4)) * 0.25f0
    gw = half == 0 ? @inbounds(g2[2 * gi + 1]) : @inbounds(g2[2 * gi + 2])
    return _lq_grid_dec4(db, gw, s4b)
end

@inline function _lq_iq3xxs_dec4(W32, b::Int, c::Int, g3, ks)
    ib32 = c >> 3
    l = (c >> 1) & 3
    half = c & 1
    d = _lq_f16_even(W32, b)
    aux = _lq_read_u32_even(W32, b + 66 + 4 * ib32)
    db = d * (0.5f0 + Float32(aux >> 28)) * 0.5f0
    signs = UInt32(@inbounds ks[Int((aux >> (7 * l)) & UInt32(0x7f)) + 1])
    qs_u16 = _lq_u16_even(W32, b + 2 + 8 * ib32 + 2 * l)
    gi = Int((qs_u16 >> (8 * half)) & UInt32(0xff)) + _LQ_G3_XXS
    return _lq_grid_dec4(db, @inbounds(g3[gi + 1]), (signs >> (4 * half)) & UInt32(0x0f))
end

# 8-elem-per-lane 32-bit coalesced unpackers for 32-lane warps (lane in 0..31).
@inline function _lq_iq3s_unpack8_u32(W32, b::Int, lane::Int, g3)
    k = lane >> 2
    l = lane & 3
    d = _lq_f16_even(W32, b)
    qh_u16 = _lq_u16_even(W32, b + 66 + ((k >> 1) << 1))
    qh = (qh_u16 >> (8 * (k & 1))) & UInt32(0xff)
    qs_u16 = _lq_u16_even(W32, b + 2 + 8 * k + 2 * l)
    gi0 = Int((qs_u16 & UInt32(0xff)) | ((qh << (8 - 2 * l)) & UInt32(256))) + _LQ_G3_S
    gi1 = Int((qs_u16 >> 8) | ((qh << (7 - 2 * l)) & UInt32(256))) + _LQ_G3_S
    sb_u16 = _lq_u16_even(W32, b + 74 + 4 * k + (l & 2))
    sb = (sb_u16 >> (8 * (l & 1))) & UInt32(0xff)
    sc_u16 = _lq_u16_even(W32, b + 106 + ((k >> 2) << 1))
    s4 = (sc_u16 >> (4 * (k & 3))) & UInt32(0x0f)
    db = d * Float32(Int32(2) * Int32(s4) + Int32(1))
    return (db, sb, @inbounds(g3[gi0 + 1]), @inbounds(g3[gi1 + 1]))
end

@inline function _lq_iq2s_unpack8_u32(W32, b::Int, lane::Int, g2)
    ib32 = lane >> 2
    l = lane & 3
    d = _lq_f16_even(W32, b)
    qh_u16 = _lq_u16_even(W32, b + 66 + ((ib32 >> 1) << 1))
    qh = (qh_u16 >> (8 * (ib32 & 1))) & UInt32(0xff)
    qs_u16 = _lq_u16_even(W32, b + 2 + 4 * ib32 + (l & 2))
    qsb = (qs_u16 >> (8 * (l & 1))) & UInt32(0xff)
    gi = Int(qsb | ((qh << (8 - 2 * l)) & UInt32(0x300))) + _LQ_G2_S
    sb_u16 = _lq_u16_even(W32, b + 34 + 4 * ib32 + (l & 2))
    sb = (sb_u16 >> (8 * (l & 1))) & UInt32(0xff)
    sc_u16 = _lq_u16_even(W32, b + 74 + ((ib32 >> 1) << 1))
    sc = (sc_u16 >> (8 * (ib32 & 1))) & UInt32(0xff)
    s4 = l < 2 ? (sc & UInt32(0x0f)) : (sc >> 4)
    db = d * (0.5f0 + Float32(s4)) * 0.25f0
    return (db, sb, @inbounds(g2[2 * gi + 1]), @inbounds(g2[2 * gi + 2]))
end

@inline function _lq_iq3xxs_unpack8_u32(W32, b::Int, lane::Int, g3, ks)
    ib32 = lane >> 2
    l = lane & 3
    d = _lq_f16_even(W32, b)
    aux = _lq_read_u32_even(W32, b + 66 + 4 * ib32)
    db = d * (0.5f0 + Float32(aux >> 28)) * 0.5f0
    signs = UInt32(@inbounds ks[Int((aux >> (7 * l)) & UInt32(0x7f)) + 1])
    qs_u16 = _lq_u16_even(W32, b + 2 + 8 * ib32 + 2 * l)
    gi0 = Int(qs_u16 & UInt32(0xff)) + _LQ_G3_XXS
    gi1 = Int(qs_u16 >> 8) + _LQ_G3_XXS
    return (db, signs, @inbounds(g3[gi0 + 1]), @inbounds(g3[gi1 + 1]))
end

@inline _lq_dec4_eligible(kind::Int) =
    kind == _LQ_KIND_IQ4_XS || kind == _LQ_KIND_IQ3_S || kind == _LQ_KIND_IQ2_S || kind == _LQ_KIND_IQ3_XXS
@inline _lq_unpack8_eligible(kind::Int) =
    kind == _LQ_KIND_IQ3_S || kind == _LQ_KIND_IQ2_S || kind == _LQ_KIND_IQ3_XXS

@inline _lq_dec4_bsb(::Val{_LQ_KIND_IQ4_XS}) = 136
@inline _lq_dec4_bsb(::Val{_LQ_KIND_IQ3_S}) = 110
@inline _lq_dec4_bsb(::Val{_LQ_KIND_IQ2_S}) = 82
@inline _lq_dec4_bsb(::Val{_LQ_KIND_IQ3_XXS}) = 98

@inline _lq_dec4_spec(::Val{_LQ_KIND_IQ4_XS}, W32, b::Int, c::Int, kv, g2, g3, ks) =
    _lq_iq4xs_dec4(W32, b, c, kv)
@inline _lq_dec4_spec(::Val{_LQ_KIND_IQ3_S}, W32, b::Int, c::Int, kv, g2, g3, ks) =
    _lq_iq3s_dec4(W32, b, c, g3)
@inline _lq_dec4_spec(::Val{_LQ_KIND_IQ2_S}, W32, b::Int, c::Int, kv, g2, g3, ks) =
    _lq_iq2s_dec4(W32, b, c, g2)
@inline _lq_dec4_spec(::Val{_LQ_KIND_IQ3_XXS}, W32, b::Int, c::Int, kv, g2, g3, ks) =
    _lq_iq3xxs_dec4(W32, b, c, g3, ks)

@inline _lq_unpack8_spec(::Val{_LQ_KIND_IQ3_S}, W32, b::Int, lane::Int, g2, g3, ks) =
    _lq_iq3s_unpack8_u32(W32, b, lane, g3)
@inline _lq_unpack8_spec(::Val{_LQ_KIND_IQ2_S}, W32, b::Int, lane::Int, g2, g3, ks) =
    _lq_iq2s_unpack8_u32(W32, b, lane, g2)
@inline _lq_unpack8_spec(::Val{_LQ_KIND_IQ3_XXS}, W32, b::Int, lane::Int, g2, g3, ks) =
    _lq_iq3xxs_unpack8_u32(W32, b, lane, g3, ks)

# Compile-time specialized element decoders for hot quant kinds (0 falls back to runtime branch).
@inline _lq_elem_spec(::Val{0}, kind::Int, W, kv, g2, g3, ks, rowoff::Int, e::Int) =
    _lq_elem(kind, W, kv, g2, g3, ks, rowoff, e)
@inline _lq_elem_spec(::Val{_LQ_KIND_Q4_K}, ::Int, W, kv, g2, g3, ks, rowoff::Int, e::Int) =
    _lq_q4k(W, rowoff + (e >> 8) * 144, e & 255)
@inline _lq_elem_spec(::Val{_LQ_KIND_Q5_K}, ::Int, W, kv, g2, g3, ks, rowoff::Int, e::Int) =
    _lq_q5k(W, rowoff + (e >> 8) * 176, e & 255)
@inline _lq_elem_spec(::Val{_LQ_KIND_Q6_K}, ::Int, W, kv, g2, g3, ks, rowoff::Int, e::Int) =
    _lq_q6k(W, rowoff + (e >> 8) * 210, e & 255)
@inline _lq_elem_spec(::Val{_LQ_KIND_IQ4_XS}, ::Int, W, kv, g2, g3, ks, rowoff::Int, e::Int) =
    _lq_iq4xs(W, rowoff + (e >> 8) * 136, e & 255, kv)
@inline _lq_elem_spec(::Val{_LQ_KIND_BF16}, ::Int, W, kv, g2, g3, ks, rowoff::Int, e::Int) =
    reinterpret(Float32, _lq_u16(W, rowoff + 2 * e) << 16)
@inline _lq_elem_spec(::Val{_LQ_KIND_F16}, ::Int, W, kv, g2, g3, ks, rowoff::Int, e::Int) =
    _lq_f16(W, rowoff + 2 * e)
@inline _lq_elem_spec(::Val{_LQ_KIND_IQ2_XS}, ::Int, W, kv, g2, g3, ks, rowoff::Int, e::Int) =
    _lq_iq2xs(W, rowoff + (e >> 8) * 74, e & 255, g2, ks)
@inline _lq_elem_spec(::Val{_LQ_KIND_IQ3_XXS}, ::Int, W, kv, g2, g3, ks, rowoff::Int, e::Int) =
    _lq_iq3xxs(W, rowoff + (e >> 8) * 98, e & 255, g3, ks)
@inline _lq_elem_spec(::Val{_LQ_KIND_IQ2_XXS}, ::Int, W, kv, g2, g3, ks, rowoff::Int, e::Int) =
    _lq_iq2xxs(W, rowoff + (e >> 8) * 66, e & 255, g2, ks)
@inline _lq_elem_spec(::Val{_LQ_KIND_IQ2_S}, ::Int, W, kv, g2, g3, ks, rowoff::Int, e::Int) =
    _lq_iq2s(W, rowoff + (e >> 8) * 82, e & 255, g2)
@inline _lq_elem_spec(::Val{_LQ_KIND_IQ3_S}, ::Int, W, kv, g2, g3, ks, rowoff::Int, e::Int) =
    _lq_iq3s(W, rowoff + (e >> 8) * 110, e & 255, g3)
@inline _lq_elem_spec(::Val{_LQ_KIND_IQ1_M}, ::Int, W, kv, g2, g3, ks, rowoff::Int, e::Int) =
    _lq_iq1m(W, rowoff + (e >> 8) * 56, e & 255, g2)

function _lq_spec_val(kind::Int)
    kind == _LQ_KIND_Q4_K && return Val(_LQ_KIND_Q4_K)
    kind == _LQ_KIND_Q5_K && return Val(_LQ_KIND_Q5_K)
    kind == _LQ_KIND_Q6_K && return Val(_LQ_KIND_Q6_K)
    kind == _LQ_KIND_IQ4_XS && return Val(_LQ_KIND_IQ4_XS)
    kind == _LQ_KIND_BF16 && return Val(_LQ_KIND_BF16)
    kind == _LQ_KIND_F16 && return Val(_LQ_KIND_F16)
    kind == _LQ_KIND_IQ2_XS && return Val(_LQ_KIND_IQ2_XS)
    kind == _LQ_KIND_IQ3_XXS && return Val(_LQ_KIND_IQ3_XXS)
    kind == _LQ_KIND_IQ2_XXS && return Val(_LQ_KIND_IQ2_XXS)
    kind == _LQ_KIND_IQ2_S && return Val(_LQ_KIND_IQ2_S)
    kind == _LQ_KIND_IQ3_S && return Val(_LQ_KIND_IQ3_S)
    kind == _LQ_KIND_IQ1_M && return Val(_LQ_KIND_IQ1_M)
    return Val(0)
end

# --- GEMV ----------------------------------------------------------------------
# One workgroup of _LQ_LANES lanes per output row. Lane l accumulates elements
# l, l+64, ... of the row for each token, the partial sums meet in local
# memory, and lane 1 writes Y[t, row]. X and Y are indexed linearly (column
# major, token fastest): reshaped LavaArrays cannot be indexed inside a kernel.
# The row r starts at byte base + (r-1)*row_bytes, so an expert bank passes its
# expert's byte offset as base.

@kernel cpu=false function _lq_gemv_kernel!(
    Y,
    W,
    X,
    kv,
    g2,
    g3,
    ks,
    kind::Int,
    base::Int,
    ntok::Int,
    ne0::Int,
    row_bytes::Int,
    alpha::Float32,
    beta::Float32,
)
    tl = @index(Local, Linear)
    r = @index(Group, Linear)
    # One slot per subgroup; the subgroup size is only known at run time.
    part = @localmem Float32 (_LQ_LANES,)
    sgs = Lava.subgroup_size()
    sgid = (tl - 1) ÷ sgs
    nsg = _LQ_LANES ÷ sgs
    lane0 = Lava.subgroup_lane() == 0
    rowoff = base + (r - 1) * row_bytes
    for t in 1:ntok
        acc = 0.0f0
        e = tl - 1
        while e < ne0
            acc += _lq_elem(kind, W, kv, g2, g3, ks, rowoff, e) * X[e*ntok+t]
            e += _LQ_LANES
        end
        # subgroup_add must run with every lane active, so it sits outside the branch.
        red = Lava.subgroup_add(acc)
        if lane0
            part[sgid+1] = red
        end
        @synchronize
        if tl == 1
            s = 0.0f0
            for i in 1:nsg
                s += part[i]
            end
            idx = (r - 1) * ntok + t
            # beta == 0 must not read Y: the caller may hand over uninitialized memory.
            Y[idx] = beta == 0.0f0 ? alpha * s : alpha * s + beta * Y[idx]
        end
        @synchronize
    end
end

# Compile-time tuple helpers for multi-token kernels: pure functional updates
# over NTuple{B,Float32} avoid closure captures (Core.Box) and dynamic indexing
# that KernelAbstractions/GPUCompiler rejects in GPU IR.
@inline _lq_tzero(::Val{1}) = (0.0f0,)
@inline _lq_tzero(::Val{2}) = (0.0f0, 0.0f0)
@inline _lq_tzero(::Val{4}) = (0.0f0, 0.0f0, 0.0f0, 0.0f0)
@inline _lq_tzero(::Val{8}) = (0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0)
@inline _lq_tzero(::Val{16}) = (
    0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
    0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0,
)

@inline _lq_tfma(a::NTuple{1,Float32}, w::Float32, X, xb::Int) =
    (a[1] + w * X[xb+1],)
@inline _lq_tfma(a::NTuple{2,Float32}, w::Float32, X, xb::Int) =
    (a[1] + w * X[xb+1], a[2] + w * X[xb+2])
@inline _lq_tfma(a::NTuple{4,Float32}, w::Float32, X, xb::Int) = (
    a[1] + w * X[xb+1], a[2] + w * X[xb+2],
    a[3] + w * X[xb+3], a[4] + w * X[xb+4],
)
@inline _lq_tfma(a::NTuple{8,Float32}, w::Float32, X, xb::Int) = (
    a[1] + w * X[xb+1], a[2] + w * X[xb+2], a[3] + w * X[xb+3], a[4] + w * X[xb+4],
    a[5] + w * X[xb+5], a[6] + w * X[xb+6], a[7] + w * X[xb+7], a[8] + w * X[xb+8],
)

@inline _lq_tfma_xt(a::NTuple{1,Float32}, w::Float32, XT, xb::Int, ne0::Int) =
    (a[1] + w * XT[xb],)
@inline _lq_tfma_xt(a::NTuple{2,Float32}, w::Float32, XT, xb::Int, ne0::Int) =
    (a[1] + w * XT[xb], a[2] + w * XT[xb+ne0])
@inline _lq_tfma_xt(a::NTuple{4,Float32}, w::Float32, XT, xb::Int, ne0::Int) = (
    a[1] + w * XT[xb], a[2] + w * XT[xb+ne0],
    a[3] + w * XT[xb+2*ne0], a[4] + w * XT[xb+3*ne0],
)
@inline _lq_tfma_xt(a::NTuple{8,Float32}, w::Float32, XT, xb::Int, ne0::Int) = (
    a[1] + w * XT[xb], a[2] + w * XT[xb+ne0], a[3] + w * XT[xb+2*ne0], a[4] + w * XT[xb+3*ne0],
    a[5] + w * XT[xb+4*ne0], a[6] + w * XT[xb+5*ne0], a[7] + w * XT[xb+6*ne0], a[8] + w * XT[xb+7*ne0],
)
@inline _lq_tfma_xt(a::NTuple{16,Float32}, w::Float32, XT, xb::Int, ne0::Int) = (
    a[1] + w * XT[xb], a[2] + w * XT[xb+ne0], a[3] + w * XT[xb+2*ne0], a[4] + w * XT[xb+3*ne0],
    a[5] + w * XT[xb+4*ne0], a[6] + w * XT[xb+5*ne0], a[7] + w * XT[xb+6*ne0], a[8] + w * XT[xb+7*ne0],
    a[9] + w * XT[xb+8*ne0], a[10] + w * XT[xb+9*ne0], a[11] + w * XT[xb+10*ne0], a[12] + w * XT[xb+11*ne0],
    a[13] + w * XT[xb+12*ne0], a[14] + w * XT[xb+13*ne0], a[15] + w * XT[xb+14*ne0], a[16] + w * XT[xb+15*ne0],
)

@inline _lq_tq8_fma(a::NTuple{1,Float32}, u0::Float32, u1::Float32, u2::Float32, u3::Float32, X, e0::Int, ntok::Int) =
    (a[1] + (u0 * X[e0+1] + u1 * X[e0+ntok+1] + u2 * X[e0+2*ntok+1] + u3 * X[e0+3*ntok+1]),)
@inline _lq_tq8_fma(a::NTuple{2,Float32}, u0::Float32, u1::Float32, u2::Float32, u3::Float32, X, e0::Int, ntok::Int) = (
    a[1] + (u0 * X[e0+1] + u1 * X[e0+ntok+1] + u2 * X[e0+2*ntok+1] + u3 * X[e0+3*ntok+1]),
    a[2] + (u0 * X[e0+2] + u1 * X[e0+ntok+2] + u2 * X[e0+2*ntok+2] + u3 * X[e0+3*ntok+2]),
)
@inline _lq_tq8_fma(a::NTuple{4,Float32}, u0::Float32, u1::Float32, u2::Float32, u3::Float32, X, e0::Int, ntok::Int) = (
    a[1] + (u0 * X[e0+1] + u1 * X[e0+ntok+1] + u2 * X[e0+2*ntok+1] + u3 * X[e0+3*ntok+1]),
    a[2] + (u0 * X[e0+2] + u1 * X[e0+ntok+2] + u2 * X[e0+2*ntok+2] + u3 * X[e0+3*ntok+2]),
    a[3] + (u0 * X[e0+3] + u1 * X[e0+ntok+3] + u2 * X[e0+2*ntok+3] + u3 * X[e0+3*ntok+3]),
    a[4] + (u0 * X[e0+4] + u1 * X[e0+ntok+4] + u2 * X[e0+2*ntok+4] + u3 * X[e0+3*ntok+4]),
)
@inline _lq_tq8_fma(a::NTuple{8,Float32}, u0::Float32, u1::Float32, u2::Float32, u3::Float32, X, e0::Int, ntok::Int) = (
    a[1] + (u0 * X[e0+1] + u1 * X[e0+ntok+1] + u2 * X[e0+2*ntok+1] + u3 * X[e0+3*ntok+1]),
    a[2] + (u0 * X[e0+2] + u1 * X[e0+ntok+2] + u2 * X[e0+2*ntok+2] + u3 * X[e0+3*ntok+2]),
    a[3] + (u0 * X[e0+3] + u1 * X[e0+ntok+3] + u2 * X[e0+2*ntok+3] + u3 * X[e0+3*ntok+3]),
    a[4] + (u0 * X[e0+4] + u1 * X[e0+ntok+4] + u2 * X[e0+2*ntok+4] + u3 * X[e0+3*ntok+4]),
    a[5] + (u0 * X[e0+5] + u1 * X[e0+ntok+5] + u2 * X[e0+2*ntok+5] + u3 * X[e0+3*ntok+5]),
    a[6] + (u0 * X[e0+6] + u1 * X[e0+ntok+6] + u2 * X[e0+2*ntok+6] + u3 * X[e0+3*ntok+6]),
    a[7] + (u0 * X[e0+7] + u1 * X[e0+ntok+7] + u2 * X[e0+2*ntok+7] + u3 * X[e0+3*ntok+7]),
    a[8] + (u0 * X[e0+8] + u1 * X[e0+ntok+8] + u2 * X[e0+2*ntok+8] + u3 * X[e0+3*ntok+8]),
)

@inline _lq_tq8_fma_xt(a::NTuple{1,Float32}, u0::Float32, u1::Float32, u2::Float32, u3::Float32, XT, e::Int, ne0::Int) =
    (a[1] + (u0 * XT[e+1] + u1 * XT[e+2] + u2 * XT[e+3] + u3 * XT[e+4]),)
@inline _lq_tq8_fma_xt(a::NTuple{2,Float32}, u0::Float32, u1::Float32, u2::Float32, u3::Float32, XT, e::Int, ne0::Int) = (
    a[1] + (u0 * XT[e+1] + u1 * XT[e+2] + u2 * XT[e+3] + u3 * XT[e+4]),
    a[2] + (u0 * XT[e+ne0+1] + u1 * XT[e+ne0+2] + u2 * XT[e+ne0+3] + u3 * XT[e+ne0+4]),
)
@inline _lq_tq8_fma_xt(a::NTuple{4,Float32}, u0::Float32, u1::Float32, u2::Float32, u3::Float32, XT, e::Int, ne0::Int) = (
    a[1] + (u0 * XT[e+1] + u1 * XT[e+2] + u2 * XT[e+3] + u3 * XT[e+4]),
    a[2] + (u0 * XT[e+ne0+1] + u1 * XT[e+ne0+2] + u2 * XT[e+ne0+3] + u3 * XT[e+ne0+4]),
    a[3] + (u0 * XT[e+2*ne0+1] + u1 * XT[e+2*ne0+2] + u2 * XT[e+2*ne0+3] + u3 * XT[e+2*ne0+4]),
    a[4] + (u0 * XT[e+3*ne0+1] + u1 * XT[e+3*ne0+2] + u2 * XT[e+3*ne0+3] + u3 * XT[e+3*ne0+4]),
)
@inline _lq_tq8_fma_xt(a::NTuple{8,Float32}, u0::Float32, u1::Float32, u2::Float32, u3::Float32, XT, e::Int, ne0::Int) = (
    a[1] + (u0 * XT[e+1] + u1 * XT[e+2] + u2 * XT[e+3] + u3 * XT[e+4]),
    a[2] + (u0 * XT[e+ne0+1] + u1 * XT[e+ne0+2] + u2 * XT[e+ne0+3] + u3 * XT[e+ne0+4]),
    a[3] + (u0 * XT[e+2*ne0+1] + u1 * XT[e+2*ne0+2] + u2 * XT[e+2*ne0+3] + u3 * XT[e+2*ne0+4]),
    a[4] + (u0 * XT[e+3*ne0+1] + u1 * XT[e+3*ne0+2] + u2 * XT[e+3*ne0+3] + u3 * XT[e+3*ne0+4]),
    a[5] + (u0 * XT[e+4*ne0+1] + u1 * XT[e+4*ne0+2] + u2 * XT[e+4*ne0+3] + u3 * XT[e+4*ne0+4]),
    a[6] + (u0 * XT[e+5*ne0+1] + u1 * XT[e+5*ne0+2] + u2 * XT[e+5*ne0+3] + u3 * XT[e+5*ne0+4]),
    a[7] + (u0 * XT[e+6*ne0+1] + u1 * XT[e+6*ne0+2] + u2 * XT[e+6*ne0+3] + u3 * XT[e+6*ne0+4]),
    a[8] + (u0 * XT[e+7*ne0+1] + u1 * XT[e+7*ne0+2] + u2 * XT[e+7*ne0+3] + u3 * XT[e+7*ne0+4]),
)
@inline _lq_tq8_fma_xt(a::NTuple{16,Float32}, u0::Float32, u1::Float32, u2::Float32, u3::Float32, XT, e::Int, ne0::Int) = (
    a[1] + (u0 * XT[e+1] + u1 * XT[e+2] + u2 * XT[e+3] + u3 * XT[e+4]),
    a[2] + (u0 * XT[e+ne0+1] + u1 * XT[e+ne0+2] + u2 * XT[e+ne0+3] + u3 * XT[e+ne0+4]),
    a[3] + (u0 * XT[e+2*ne0+1] + u1 * XT[e+2*ne0+2] + u2 * XT[e+2*ne0+3] + u3 * XT[e+2*ne0+4]),
    a[4] + (u0 * XT[e+3*ne0+1] + u1 * XT[e+3*ne0+2] + u2 * XT[e+3*ne0+3] + u3 * XT[e+3*ne0+4]),
    a[5] + (u0 * XT[e+4*ne0+1] + u1 * XT[e+4*ne0+2] + u2 * XT[e+4*ne0+3] + u3 * XT[e+4*ne0+4]),
    a[6] + (u0 * XT[e+5*ne0+1] + u1 * XT[e+5*ne0+2] + u2 * XT[e+5*ne0+3] + u3 * XT[e+5*ne0+4]),
    a[7] + (u0 * XT[e+6*ne0+1] + u1 * XT[e+6*ne0+2] + u2 * XT[e+6*ne0+3] + u3 * XT[e+6*ne0+4]),
    a[8] + (u0 * XT[e+7*ne0+1] + u1 * XT[e+7*ne0+2] + u2 * XT[e+7*ne0+3] + u3 * XT[e+7*ne0+4]),
    a[9] + (u0 * XT[e+8*ne0+1] + u1 * XT[e+8*ne0+2] + u2 * XT[e+8*ne0+3] + u3 * XT[e+8*ne0+4]),
    a[10] + (u0 * XT[e+9*ne0+1] + u1 * XT[e+9*ne0+2] + u2 * XT[e+9*ne0+3] + u3 * XT[e+9*ne0+4]),
    a[11] + (u0 * XT[e+10*ne0+1] + u1 * XT[e+10*ne0+2] + u2 * XT[e+10*ne0+3] + u3 * XT[e+10*ne0+4]),
    a[12] + (u0 * XT[e+11*ne0+1] + u1 * XT[e+11*ne0+2] + u2 * XT[e+11*ne0+3] + u3 * XT[e+11*ne0+4]),
    a[13] + (u0 * XT[e+12*ne0+1] + u1 * XT[e+12*ne0+2] + u2 * XT[e+12*ne0+3] + u3 * XT[e+12*ne0+4]),
    a[14] + (u0 * XT[e+13*ne0+1] + u1 * XT[e+13*ne0+2] + u2 * XT[e+13*ne0+3] + u3 * XT[e+13*ne0+4]),
    a[15] + (u0 * XT[e+14*ne0+1] + u1 * XT[e+14*ne0+2] + u2 * XT[e+14*ne0+3] + u3 * XT[e+14*ne0+4]),
    a[16] + (u0 * XT[e+15*ne0+1] + u1 * XT[e+15*ne0+2] + u2 * XT[e+15*ne0+3] + u3 * XT[e+15*ne0+4]),
)

@inline function _lq_tsg_part!(part, sgid::Int, lane0::Bool, a::NTuple{1,Float32})
    r1 = Lava.subgroup_add(a[1])
    lane0 && (part[sgid+1] = r1)
    return nothing
end
@inline function _lq_tsg_part!(part, sgid::Int, lane0::Bool, a::NTuple{2,Float32})
    r1 = Lava.subgroup_add(a[1]); lane0 && (part[sgid+1] = r1)
    r2 = Lava.subgroup_add(a[2]); lane0 && (part[_LQ_LANES+sgid+1] = r2)
    return nothing
end
@inline function _lq_tsg_part!(part, sgid::Int, lane0::Bool, a::NTuple{4,Float32})
    r1 = Lava.subgroup_add(a[1]); lane0 && (part[sgid+1] = r1)
    r2 = Lava.subgroup_add(a[2]); lane0 && (part[_LQ_LANES+sgid+1] = r2)
    r3 = Lava.subgroup_add(a[3]); lane0 && (part[2*_LQ_LANES+sgid+1] = r3)
    r4 = Lava.subgroup_add(a[4]); lane0 && (part[3*_LQ_LANES+sgid+1] = r4)
    return nothing
end
@inline function _lq_tsg_part!(part, sgid::Int, lane0::Bool, a::NTuple{8,Float32})
    r1 = Lava.subgroup_add(a[1]); lane0 && (part[sgid+1] = r1)
    r2 = Lava.subgroup_add(a[2]); lane0 && (part[_LQ_LANES+sgid+1] = r2)
    r3 = Lava.subgroup_add(a[3]); lane0 && (part[2*_LQ_LANES+sgid+1] = r3)
    r4 = Lava.subgroup_add(a[4]); lane0 && (part[3*_LQ_LANES+sgid+1] = r4)
    r5 = Lava.subgroup_add(a[5]); lane0 && (part[4*_LQ_LANES+sgid+1] = r5)
    r6 = Lava.subgroup_add(a[6]); lane0 && (part[5*_LQ_LANES+sgid+1] = r6)
    r7 = Lava.subgroup_add(a[7]); lane0 && (part[6*_LQ_LANES+sgid+1] = r7)
    r8 = Lava.subgroup_add(a[8]); lane0 && (part[7*_LQ_LANES+sgid+1] = r8)
    return nothing
end

@inline function _lq8_tsg_store!(Y, idx0::Int, lane::Int, a0::NTuple{1,Float32}, a1::NTuple{1,Float32})
    r1 = Lava.subgroup_add(a0[1] + a1[1]); lane == 0 && (Y[idx0+1] = r1)
    return nothing
end
@inline function _lq8_tsg_store!(Y, idx0::Int, lane::Int, a0::NTuple{2,Float32}, a1::NTuple{2,Float32})
    r1 = Lava.subgroup_add(a0[1] + a1[1]); lane == 0 && (Y[idx0+1] = r1)
    r2 = Lava.subgroup_add(a0[2] + a1[2]); lane == 0 && (Y[idx0+2] = r2)
    return nothing
end
@inline function _lq8_tsg_store!(Y, idx0::Int, lane::Int, a0::NTuple{4,Float32}, a1::NTuple{4,Float32})
    r1 = Lava.subgroup_add(a0[1] + a1[1]); lane == 0 && (Y[idx0+1] = r1)
    r2 = Lava.subgroup_add(a0[2] + a1[2]); lane == 0 && (Y[idx0+2] = r2)
    r3 = Lava.subgroup_add(a0[3] + a1[3]); lane == 0 && (Y[idx0+3] = r3)
    r4 = Lava.subgroup_add(a0[4] + a1[4]); lane == 0 && (Y[idx0+4] = r4)
    return nothing
end
@inline function _lq8_tsg_store!(Y, idx0::Int, lane::Int, a0::NTuple{8,Float32}, a1::NTuple{8,Float32})
    r1 = Lava.subgroup_add(a0[1] + a1[1]); lane == 0 && (Y[idx0+1] = r1)
    r2 = Lava.subgroup_add(a0[2] + a1[2]); lane == 0 && (Y[idx0+2] = r2)
    r3 = Lava.subgroup_add(a0[3] + a1[3]); lane == 0 && (Y[idx0+3] = r3)
    r4 = Lava.subgroup_add(a0[4] + a1[4]); lane == 0 && (Y[idx0+4] = r4)
    r5 = Lava.subgroup_add(a0[5] + a1[5]); lane == 0 && (Y[idx0+5] = r5)
    r6 = Lava.subgroup_add(a0[6] + a1[6]); lane == 0 && (Y[idx0+6] = r6)
    r7 = Lava.subgroup_add(a0[7] + a1[7]); lane == 0 && (Y[idx0+7] = r7)
    r8 = Lava.subgroup_add(a0[8] + a1[8]); lane == 0 && (Y[idx0+8] = r8)
    return nothing
end

@inline function _lq_warp_store!(Y, idx0::Int, lane::Int, a::NTuple{1,Float32}, alpha::Float32, beta::Float32, ::Int=1)
    r1 = Lava.subgroup_add(a[1])
    lane == 0 && (Y[idx0+1] = beta == 0.0f0 ? alpha * r1 : alpha * r1 + beta * Y[idx0+1])
    return nothing
end
@inline function _lq_warp_store!(Y, idx0::Int, lane::Int, a::NTuple{2,Float32}, alpha::Float32, beta::Float32, ::Int=2)
    r1 = Lava.subgroup_add(a[1]); r2 = Lava.subgroup_add(a[2])
    if lane == 0
        Y[idx0+1] = beta == 0.0f0 ? alpha * r1 : alpha * r1 + beta * Y[idx0+1]
        Y[idx0+2] = beta == 0.0f0 ? alpha * r2 : alpha * r2 + beta * Y[idx0+2]
    end
    return nothing
end
@inline function _lq_warp_store!(Y, idx0::Int, lane::Int, a::NTuple{4,Float32}, alpha::Float32, beta::Float32, ::Int=4)
    r1 = Lava.subgroup_add(a[1]); r2 = Lava.subgroup_add(a[2])
    r3 = Lava.subgroup_add(a[3]); r4 = Lava.subgroup_add(a[4])
    if lane == 0
        Y[idx0+1] = beta == 0.0f0 ? alpha * r1 : alpha * r1 + beta * Y[idx0+1]
        Y[idx0+2] = beta == 0.0f0 ? alpha * r2 : alpha * r2 + beta * Y[idx0+2]
        Y[idx0+3] = beta == 0.0f0 ? alpha * r3 : alpha * r3 + beta * Y[idx0+3]
        Y[idx0+4] = beta == 0.0f0 ? alpha * r4 : alpha * r4 + beta * Y[idx0+4]
    end
    return nothing
end
@inline function _lq_warp_store!(Y, idx0::Int, lane::Int, a::NTuple{8,Float32}, alpha::Float32, beta::Float32, ::Int=8)
    r1 = Lava.subgroup_add(a[1]); r2 = Lava.subgroup_add(a[2])
    r3 = Lava.subgroup_add(a[3]); r4 = Lava.subgroup_add(a[4])
    r5 = Lava.subgroup_add(a[5]); r6 = Lava.subgroup_add(a[6])
    r7 = Lava.subgroup_add(a[7]); r8 = Lava.subgroup_add(a[8])
    if lane == 0
        Y[idx0+1] = beta == 0.0f0 ? alpha * r1 : alpha * r1 + beta * Y[idx0+1]
        Y[idx0+2] = beta == 0.0f0 ? alpha * r2 : alpha * r2 + beta * Y[idx0+2]
        Y[idx0+3] = beta == 0.0f0 ? alpha * r3 : alpha * r3 + beta * Y[idx0+3]
        Y[idx0+4] = beta == 0.0f0 ? alpha * r4 : alpha * r4 + beta * Y[idx0+4]
        Y[idx0+5] = beta == 0.0f0 ? alpha * r5 : alpha * r5 + beta * Y[idx0+5]
        Y[idx0+6] = beta == 0.0f0 ? alpha * r6 : alpha * r6 + beta * Y[idx0+6]
        Y[idx0+7] = beta == 0.0f0 ? alpha * r7 : alpha * r7 + beta * Y[idx0+7]
        Y[idx0+8] = beta == 0.0f0 ? alpha * r8 : alpha * r8 + beta * Y[idx0+8]
    end
    return nothing
end
@inline function _lq_warp_store!(Y, idx0::Int, lane::Int, a::NTuple{16,Float32}, alpha::Float32, beta::Float32, rem::Int=16)
    r1 = Lava.subgroup_add(a[1]);   r2 = Lava.subgroup_add(a[2])
    r3 = Lava.subgroup_add(a[3]);   r4 = Lava.subgroup_add(a[4])
    r5 = Lava.subgroup_add(a[5]);   r6 = Lava.subgroup_add(a[6])
    r7 = Lava.subgroup_add(a[7]);   r8 = Lava.subgroup_add(a[8])
    r9 = Lava.subgroup_add(a[9]);   r10 = Lava.subgroup_add(a[10])
    r11 = Lava.subgroup_add(a[11]); r12 = Lava.subgroup_add(a[12])
    r13 = Lava.subgroup_add(a[13]); r14 = Lava.subgroup_add(a[14])
    r15 = Lava.subgroup_add(a[15]); r16 = Lava.subgroup_add(a[16])
    if lane == 0
        Y[idx0+1] = beta == 0.0f0 ? alpha * r1 : alpha * r1 + beta * Y[idx0+1]
        rem >= 2 && (Y[idx0+2] = beta == 0.0f0 ? alpha * r2 : alpha * r2 + beta * Y[idx0+2])
        rem >= 3 && (Y[idx0+3] = beta == 0.0f0 ? alpha * r3 : alpha * r3 + beta * Y[idx0+3])
        rem >= 4 && (Y[idx0+4] = beta == 0.0f0 ? alpha * r4 : alpha * r4 + beta * Y[idx0+4])
        rem >= 5 && (Y[idx0+5] = beta == 0.0f0 ? alpha * r5 : alpha * r5 + beta * Y[idx0+5])
        rem >= 6 && (Y[idx0+6] = beta == 0.0f0 ? alpha * r6 : alpha * r6 + beta * Y[idx0+6])
        rem >= 7 && (Y[idx0+7] = beta == 0.0f0 ? alpha * r7 : alpha * r7 + beta * Y[idx0+7])
        rem >= 8 && (Y[idx0+8] = beta == 0.0f0 ? alpha * r8 : alpha * r8 + beta * Y[idx0+8])
        rem >= 9 && (Y[idx0+9] = beta == 0.0f0 ? alpha * r9 : alpha * r9 + beta * Y[idx0+9])
        rem >= 10 && (Y[idx0+10] = beta == 0.0f0 ? alpha * r10 : alpha * r10 + beta * Y[idx0+10])
        rem >= 11 && (Y[idx0+11] = beta == 0.0f0 ? alpha * r11 : alpha * r11 + beta * Y[idx0+11])
        rem >= 12 && (Y[idx0+12] = beta == 0.0f0 ? alpha * r12 : alpha * r12 + beta * Y[idx0+12])
        rem >= 13 && (Y[idx0+13] = beta == 0.0f0 ? alpha * r13 : alpha * r13 + beta * Y[idx0+13])
        rem >= 14 && (Y[idx0+14] = beta == 0.0f0 ? alpha * r14 : alpha * r14 + beta * Y[idx0+14])
        rem >= 15 && (Y[idx0+15] = beta == 0.0f0 ? alpha * r15 : alpha * r15 + beta * Y[idx0+15])
        rem >= 16 && (Y[idx0+16] = beta == 0.0f0 ? alpha * r16 : alpha * r16 + beta * Y[idx0+16])
    end
    return nothing
end

@inline function _lq_sk_part!(part, p0::Int, lane::Int, a::NTuple{1,Float32})
    r1 = Lava.subgroup_add(a[1]); lane == 0 && (part[p0+1] = r1)
    return nothing
end
@inline function _lq_sk_part!(part, p0::Int, lane::Int, a::NTuple{2,Float32})
    r1 = Lava.subgroup_add(a[1]); r2 = Lava.subgroup_add(a[2])
    if lane == 0; part[p0+1] = r1; part[p0+2] = r2; end
    return nothing
end
@inline function _lq_sk_part!(part, p0::Int, lane::Int, a::NTuple{4,Float32})
    r1 = Lava.subgroup_add(a[1]); r2 = Lava.subgroup_add(a[2])
    r3 = Lava.subgroup_add(a[3]); r4 = Lava.subgroup_add(a[4])
    if lane == 0; part[p0+1] = r1; part[p0+2] = r2; part[p0+3] = r3; part[p0+4] = r4; end
    return nothing
end
@inline function _lq_sk_part!(part, p0::Int, lane::Int, a::NTuple{8,Float32})
    r1 = Lava.subgroup_add(a[1]); r2 = Lava.subgroup_add(a[2])
    r3 = Lava.subgroup_add(a[3]); r4 = Lava.subgroup_add(a[4])
    r5 = Lava.subgroup_add(a[5]); r6 = Lava.subgroup_add(a[6])
    r7 = Lava.subgroup_add(a[7]); r8 = Lava.subgroup_add(a[8])
    if lane == 0
        part[p0+1] = r1; part[p0+2] = r2; part[p0+3] = r3; part[p0+4] = r4
        part[p0+5] = r5; part[p0+6] = r6; part[p0+7] = r7; part[p0+8] = r8
    end
    return nothing
end
@inline function _lq_sk_part!(part, p0::Int, lane::Int, a::NTuple{16,Float32})
    r1 = Lava.subgroup_add(a[1]);   r2 = Lava.subgroup_add(a[2])
    r3 = Lava.subgroup_add(a[3]);   r4 = Lava.subgroup_add(a[4])
    r5 = Lava.subgroup_add(a[5]);   r6 = Lava.subgroup_add(a[6])
    r7 = Lava.subgroup_add(a[7]);   r8 = Lava.subgroup_add(a[8])
    r9 = Lava.subgroup_add(a[9]);   r10 = Lava.subgroup_add(a[10])
    r11 = Lava.subgroup_add(a[11]); r12 = Lava.subgroup_add(a[12])
    r13 = Lava.subgroup_add(a[13]); r14 = Lava.subgroup_add(a[14])
    r15 = Lava.subgroup_add(a[15]); r16 = Lava.subgroup_add(a[16])
    if lane == 0
        part[p0+1] = r1;   part[p0+2] = r2;   part[p0+3] = r3;   part[p0+4] = r4
        part[p0+5] = r5;   part[p0+6] = r6;   part[p0+7] = r7;   part[p0+8] = r8
        part[p0+9] = r9;   part[p0+10] = r10; part[p0+11] = r11; part[p0+12] = r12
        part[p0+13] = r13; part[p0+14] = r14; part[p0+15] = r15; part[p0+16] = r16
    end
    return nothing
end

@kernel cpu=false function _lq_transpose_x_kernel!(XT, X, ntok::Int, ne0::Int, total::Int)
    i = @index(Global, Linear)
    i <= total || return
    e = (i - 1) % ne0 + 1
    t = (i - 1) ÷ ne0 + 1
    XT[i] = t <= ntok ? X[t+(e-1)*ntok] : 0.0f0
end

# Lock-free one-subgroup-per-row tiled quantized GEMV reading transposed XT (ne0, ntok).
@kernel cpu=false function _lq_gemv_warp_xt_kernel!(
    Y, W, XT, kv, g2, g3, ks,
    kind::Int, base::Int, ntok::Int, t0::Int, ne0::Int, nrows::Int, row_bytes::Int,
    alpha::Float32, beta::Float32, ::Val{B}, ::Val{K},
) where {B,K}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    r = (g - 1) * (128 ÷ sgs) + sgid + 1
    r <= nrows || return
    rowoff = base + (r - 1) * row_bytes
    accs = _lq_tzero(Val(B))
    xb = (t0 - 1) * ne0 + 1
    e = lane
    while e < ne0
        w = _lq_elem_spec(Val(K), kind, W, kv, g2, g3, ks, rowoff, e)
        accs = _lq_tfma_xt(accs, w, XT, xb + e, ne0)
        e += sgs
    end
    idx0 = (r - 1) * ntok + t0 - 1
    _lq_warp_store!(Y, idx0, lane, accs, alpha, beta, ntok - t0 + 1)
end

# Split-K warp quantized GEMV for narrow row counts (e.g. ssm_beta_alpha 64x2048, attn_k/v 512x2048).
@kernel cpu=false function _lq_gemv_sk_xt_kernel!(
    part, W, XT, kv, g2, g3, ks,
    kind::Int, base::Int, t0::Int, ne0::Int, nrows::Int, row_bytes::Int,
    ::Val{B}, ::Val{K}, ::Val{SK},
) where {B,K,SK}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    wid = (g - 1) * (128 ÷ sgs) + sgid + 1
    wid <= nrows * SK || return
    r = (wid - 1) ÷ SK + 1
    k = (wid - 1) % SK
    ce = ne0 ÷ SK
    e0 = k * ce
    e1 = (k + 1) * ce
    rowoff = base + (r - 1) * row_bytes
    accs = _lq_tzero(Val(B))
    xb = (t0 - 1) * ne0 + 1
    e = e0 + lane
    while e < e1
        w = _lq_elem_spec(Val(K), kind, W, kv, g2, g3, ks, rowoff, e)
        accs = _lq_tfma_xt(accs, w, XT, xb + e, ne0)
        e += sgs
    end
    _lq_sk_part!(part, ((r - 1) * SK + k) * B, lane, accs)
end

@kernel cpu=false function _lq_gemv_dec4_warp_xt_kernel!(
    Y, W32, XT, kv, g2, g3, ks,
    base::Int, ntok::Int, t0::Int, ne0::Int, nrows::Int, row_bytes::Int,
    alpha::Float32, beta::Float32, ::Val{B}, ::Val{K},
) where {B,K}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    r = (g - 1) * (128 ÷ sgs) + sgid + 1
    r <= nrows || return
    rowoff = base + (r - 1) * row_bytes
    bsb = _lq_dec4_bsb(Val(K))
    nsb = ne0 >> 8
    accs = _lq_tzero(Val(B))
    xb = (t0 - 1) * ne0
    sb = 0
    while sb < nsb
        b = rowoff + sb * bsb
        e0 = xb + sb * 256
        c = lane
        while c < 64
            w0, w1, w2, w3 = _lq_dec4_spec(Val(K), W32, b, c, kv, g2, g3, ks)
            accs = _lq_tq8_fma_xt(accs, w0, w1, w2, w3, XT, e0 + 4 * c, ne0)
            c += sgs
        end
        sb += 1
    end
    idx0 = (r - 1) * ntok + t0 - 1
    _lq_warp_store!(Y, idx0, lane, accs, alpha, beta, ntok - t0 + 1)
end

@kernel cpu=false function _lq_gemv_dec4_sk_xt_kernel!(
    part, W32, XT, kv, g2, g3, ks,
    base::Int, t0::Int, ne0::Int, nrows::Int, row_bytes::Int,
    ::Val{B}, ::Val{K}, ::Val{SK},
) where {B,K,SK}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    wid = (g - 1) * (128 ÷ sgs) + sgid + 1
    wid <= nrows * SK || return
    r = (wid - 1) ÷ SK + 1
    k = (wid - 1) % SK
    nsb = ne0 >> 8
    csb = nsb ÷ SK
    sb0 = k * csb
    sb1 = (k + 1) * csb
    rowoff = base + (r - 1) * row_bytes
    bsb = _lq_dec4_bsb(Val(K))
    accs = _lq_tzero(Val(B))
    xb = (t0 - 1) * ne0
    sb = sb0
    while sb < sb1
        b = rowoff + sb * bsb
        e0 = xb + sb * 256
        c = lane
        while c < 64
            w0, w1, w2, w3 = _lq_dec4_spec(Val(K), W32, b, c, kv, g2, g3, ks)
            accs = _lq_tq8_fma_xt(accs, w0, w1, w2, w3, XT, e0 + 4 * c, ne0)
            c += sgs
        end
        sb += 1
    end
    _lq_sk_part!(part, ((r - 1) * SK + k) * B, lane, accs)
end

@kernel cpu=false function _lq_sk_reduce_kernel!(
    Y, part, ntok::Int, t0::Int, nrows::Int, alpha::Float32, beta::Float32, ::Val{B}, ::Val{SK}
) where {B,SK}
    i = @index(Global, Linear)
    i <= nrows * B || return
    r = (i - 1) ÷ B + 1
    j = (i - 1) % B + 1
    t0 + j - 1 <= ntok || return
    s = 0.0f0
    p0 = (r - 1) * SK * B + j
    for k in 0:(SK-1)
        s += part[p0+k*B]
    end
    idx = (r - 1) * ntok + t0 - 1 + j
    Y[idx] = beta == 0.0f0 ? alpha * s : alpha * s + beta * Y[idx]
end

# Multi-token tiled quantized GEMV: reads and dequantizes each weight element
# once per tile of B tokens (B = 1, 2, 4, 8), eliminating the B-fold redundant
# VRAM traffic of looping `for t in 1:ntok` around `_lq_elem` on W(2..16).
@kernel cpu=false function _lq_gemv_tile_kernel!(
    Y,
    W,
    X,
    kv,
    g2,
    g3,
    ks,
    kind::Int,
    base::Int,
    ntok::Int,
    t0::Int,
    ne0::Int,
    row_bytes::Int,
    alpha::Float32,
    beta::Float32,
    ::Val{B},
) where {B}
    tl = @index(Local, Linear)
    r = @index(Group, Linear)
    part = @localmem Float32 (8 * _LQ_LANES,)
    sgs = Lava.subgroup_size()
    sgid = (tl - 1) ÷ sgs
    nsg = _LQ_LANES ÷ sgs
    lane0 = Lava.subgroup_lane() == 0
    rowoff = base + (r - 1) * row_bytes
    accs = _lq_tzero(Val(B))
    e = tl - 1
    while e < ne0
        w = _lq_elem(kind, W, kv, g2, g3, ks, rowoff, e)
        xbase = e * ntok + t0 - 1
        accs = _lq_tfma(accs, w, X, xbase)
        e += _LQ_LANES
    end
    _lq_tsg_part!(part, sgid, lane0, accs)
    @synchronize
    if tl == 1
        idx0 = (r - 1) * ntok + t0 - 1
        for j in 1:B
            s = 0.0f0
            off = (j - 1) * _LQ_LANES
            for i in 1:nsg
                s += part[off+i]
            end
            idx = idx0 + j
            Y[idx] = beta == 0.0f0 ? alpha * s : alpha * s + beta * Y[idx]
        end
    end
end

# --- Q8_0 repacked -------------------------------------------------------------
# A Q8_0 block is a 2-byte f16 scale and 32 int8 values, 34 bytes, so the values
# never sit on a 4-byte boundary and the byte-wise kernel reads them one byte at
# a time (~100 GB/s on the decode shapes). At upload the blocks split into
# 4-byte value words and an F32 scale array, and a lane loads whole words:
# 250-330 GB/s on the same shapes. The split costs 1/16 more device bytes.
struct LavaQ8Quant <: LavaDenseQuant
    qs::Lava.LavaArray{UInt32,1} # row r: words (r-1)*ne0/4+1 ... r*ne0/4
    d::Lava.LavaArray{Float32,1} # row r: scales (r-1)*ne0/32+1 ... r*ne0/32
    ne0::Int
    nrows::Int
end

Base.sizeof(q::LavaQ8Quant) = sizeof(q.qs) + sizeof(q.d)

function _lq8_repack(bytes::AbstractVector{UInt8}, nrows::Int, ne0::Int)
    nblk = nrows * (ne0 >> 5)
    length(bytes) == 34 * nblk ||
        error("Q8_0 repack: $(length(bytes)) bytes for $nblk blocks")
    qs = Vector{UInt32}(undef, 8 * nblk)
    d = Vector{Float32}(undef, nblk)
    @inbounds for b in 0:(nblk-1)
        o = 34 * b
        d[b+1] =
            Float32(reinterpret(Float16, UInt16(bytes[o+1]) | (UInt16(bytes[o+2]) << 8)))
        for w in 0:7
            p = o + 2 + 4 * w
            qs[8*b+w+1] =
                UInt32(bytes[p+1]) | (UInt32(bytes[p+2]) << 8) |
                (UInt32(bytes[p+3]) << 16) | (UInt32(bytes[p+4]) << 24)
        end
    end
    return qs, d
end

# Byte k (0..3) of w as a signed value: shift it to the top, then arithmetic-shift down.
@inline _lq8_i8(w::UInt32, k::Int) = Float32(reinterpret(Int32, w << (24 - 8 * k)) >> 24)

# Word w of the row against token t: elements 4w..4w+3, X linear and token fastest.
@inline function _lq8_dot4(q::UInt32, X, w::Int, ntok::Int, t::Int)
    e = 4 * w * ntok + t
    return _lq8_i8(q, 0) * X[e] +
           _lq8_i8(q, 1) * X[e+ntok] +
           _lq8_i8(q, 2) * X[e+2*ntok] +
           _lq8_i8(q, 3) * X[e+3*ntok]
end

# One subgroup per row and the subgroup sum is the row result: no local memory
# and no barrier. Each lane keeps two words in flight a subgroup apart. The
# subgroup width is only known inside the kernel (32 on NVIDIA, 64 by default
# on AMD), so a workgroup always owns _LQ8_ROWS rows and each subgroup walks
# the ones its width leaves it.
const _LQ8_LANES = 128
const _LQ8_ROWS = 4

@kernel cpu=false function _lq8_gemv_kernel!(Y, QS, D, X, ntok::Int, ne0::Int, nrows::Int)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    nsg = _LQ8_LANES ÷ sgs
    lane = Int(Lava.subgroup_lane())
    nw = ne0 >> 2
    rr = sgid
    while rr < _LQ8_ROWS
        r = (g - 1) * _LQ8_ROWS + rr + 1
        if r <= nrows
            qoff = (r - 1) * nw
            doff = (r - 1) * (ne0 >> 5)
            for t in 1:ntok
                a0 = 0.0f0
                a1 = 0.0f0
                w = lane
                while w + sgs < nw
                    w1 = w + sgs
                    a0 += D[doff+(w>>3)+1] * _lq8_dot4(QS[qoff+w+1], X, w, ntok, t)
                    a1 += D[doff+(w1>>3)+1] * _lq8_dot4(QS[qoff+w1+1], X, w1, ntok, t)
                    w += 2 * sgs
                end
                if w < nw
                    a0 += D[doff+(w>>3)+1] * _lq8_dot4(QS[qoff+w+1], X, w, ntok, t)
                end
                # subgroup_add must run with every lane active, so it sits outside the branches.
                red = Lava.subgroup_add(a0 + a1)
                if lane == 0
                    Y[(r-1)*ntok+t] = red
                end
            end
        end
        rr += nsg
    end
end

@kernel cpu=false function _lq8_gemv_tile_kernel!(
    Y, QS, D, X, ntok::Int, t0::Int, ne0::Int, nrows::Int, ::Val{B}
) where {B}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    nsg = _LQ8_LANES ÷ sgs
    lane = Int(Lava.subgroup_lane())
    nw = ne0 >> 2
    rr = sgid
    while rr < _LQ8_ROWS
        r = (g - 1) * _LQ8_ROWS + rr + 1
        if r <= nrows
            qoff = (r - 1) * nw
            doff = (r - 1) * (ne0 >> 5)
            a0 = _lq_tzero(Val(B))
            a1 = _lq_tzero(Val(B))
            w = lane
            while w + sgs < nw
                w1 = w + sgs
                q0 = QS[qoff+w+1]
                d0 = D[doff+(w>>3)+1]
                u0 = d0 * _lq8_i8(q0, 0)
                u1 = d0 * _lq8_i8(q0, 1)
                u2 = d0 * _lq8_i8(q0, 2)
                u3 = d0 * _lq8_i8(q0, 3)
                e0 = 4 * w * ntok + t0 - 1
                a0 = _lq_tq8_fma(a0, u0, u1, u2, u3, X, e0, ntok)

                q1 = QS[qoff+w1+1]
                d1 = D[doff+(w1>>3)+1]
                v0 = d1 * _lq8_i8(q1, 0)
                v1 = d1 * _lq8_i8(q1, 1)
                v2 = d1 * _lq8_i8(q1, 2)
                v3 = d1 * _lq8_i8(q1, 3)
                e1 = 4 * w1 * ntok + t0 - 1
                a1 = _lq_tq8_fma(a1, v0, v1, v2, v3, X, e1, ntok)
                w += 2 * sgs
            end
            if w < nw
                q0 = QS[qoff+w+1]
                d0 = D[doff+(w>>3)+1]
                u0 = d0 * _lq8_i8(q0, 0)
                u1 = d0 * _lq8_i8(q0, 1)
                u2 = d0 * _lq8_i8(q0, 2)
                u3 = d0 * _lq8_i8(q0, 3)
                e0 = 4 * w * ntok + t0 - 1
                a0 = _lq_tq8_fma(a0, u0, u1, u2, u3, X, e0, ntok)
            end
            idx0 = (r - 1) * ntok + t0 - 1
            _lq8_tsg_store!(Y, idx0, lane, a0, a1)
        end
        rr += nsg
    end
end

@kernel cpu=false function _lq8_gemv_warp_xt_kernel!(
    Y, QS, D, XT, ntok::Int, t0::Int, ne0::Int, nrows::Int, ::Val{B}
) where {B}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    r = (g - 1) * (_LQ8_LANES ÷ sgs) + sgid + 1
    r <= nrows || return
    nw = ne0 >> 2
    qoff = (r - 1) * nw
    doff = (r - 1) * (ne0 >> 5)
    accs = _lq_tzero(Val(B))
    xb = (t0 - 1) * ne0
    w = lane
    while w < nw
        q0 = QS[qoff+w+1]
        d0 = D[doff+(w>>3)+1]
        u0 = d0 * _lq8_i8(q0, 0)
        u1 = d0 * _lq8_i8(q0, 1)
        u2 = d0 * _lq8_i8(q0, 2)
        u3 = d0 * _lq8_i8(q0, 3)
        accs = _lq_tq8_fma_xt(accs, u0, u1, u2, u3, XT, xb + 4 * w, ne0)
        w += sgs
    end
    idx0 = (r - 1) * ntok + t0 - 1
    _lq_warp_store!(Y, idx0, lane, accs, 1.0f0, 0.0f0, ntok - t0 + 1)
end

@kernel cpu=false function _lq8_gemv_sk_xt_kernel!(
    part, QS, D, XT, t0::Int, ne0::Int, nrows::Int, ::Val{B}, ::Val{SK}
) where {B,SK}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    wid = (g - 1) * (_LQ8_LANES ÷ sgs) + sgid + 1
    wid <= nrows * SK || return
    r = (wid - 1) ÷ SK + 1
    k = (wid - 1) % SK
    nw = ne0 >> 2
    qoff = (r - 1) * nw
    doff = (r - 1) * (ne0 >> 5)
    cw = nw ÷ SK
    w0 = k * cw
    w1 = (k + 1) * cw
    accs = _lq_tzero(Val(B))
    xb = (t0 - 1) * ne0
    w = w0 + lane
    while w < w1
        q0 = QS[qoff+w+1]
        d0 = D[doff+(w>>3)+1]
        u0 = d0 * _lq8_i8(q0, 0)
        u1 = d0 * _lq8_i8(q0, 1)
        u2 = d0 * _lq8_i8(q0, 2)
        u3 = d0 * _lq8_i8(q0, 3)
        accs = _lq_tq8_fma_xt(accs, u0, u1, u2, u3, XT, xb + 4 * w, ne0)
        w += sgs
    end
    _lq_sk_part!(part, ((r - 1) * SK + k) * B, lane, accs)
end

@kernel cpu=false function _lq8_dequant_f16_kernel!(
    Wt,
    QS,
    D,
    ne0::Int,
    r0::Int,
    total::Int,
)
    idx = @index(Global, Linear)
    if idx <= total
        q = idx - 1
        r = q ÷ ne0
        e = q - r * ne0
        row = r0 + r
        word = QS[row*(ne0>>2)+(e>>2)+1]
        Wt[idx] = Float16(D[row*(ne0>>5)+(e>>5)+1] * _lq8_i8(word, e & 3))
    end
end

# Device-resident lookup tables, uploaded once. g2 holds the 64-bit grid
# entries of IQ2_XS, IQ2_XXS and IQ2_S back to back, each as two UInt32 words
# (low, then high), at the entry offsets _LQ_G2_*. g3 holds the 32-bit IQ3_XXS
# and IQ3_S grids at _LQ_G3_*. ks is the sign table.
const _LQ_TABLES = Ref{Any}(nothing)
function _lq_tables()
    tb = _LQ_TABLES[]
    if tb === nothing
        I = Gesso.Inference
        @assert length(I.IQ2XS_GRID) == _LQ_G2_XXS - _LQ_G2_XS
        @assert length(I.IQ2XXS_GRID) == _LQ_G2_S - _LQ_G2_XXS
        @assert length(I.IQ2S_GRID) == _LQ_G2_IQ1S - _LQ_G2_S
        @assert length(I.IQ1S_GRID) == 2048
        @assert length(I.IQ3XXS_GRID) == _LQ_G3_S - _LQ_G3_XXS
        @assert length(I.IQ3S_GRID) == 512
        grids64 = (I.IQ2XS_GRID, I.IQ2XXS_GRID, I.IQ2S_GRID, I.IQ1S_GRID)
        g2 = Vector{UInt32}(undef, 2 * sum(length, grids64))
        p = 0
        for grid in grids64, v in grid
            g2[p+1] = UInt32(v & 0xffffffff)
            g2[p+2] = UInt32(v >> 32)
            p += 2
        end
        g3 = vcat(collect(UInt32, I.IQ3XXS_GRID), collect(UInt32, I.IQ3S_GRID))
        tb = (
            kv=Lava.LavaArray{Float32}(_LQ_KVALUES_IQ4NL),
            g2=Lava.LavaArray{UInt32}(g2),
            g3=Lava.LavaArray{UInt32}(g3),
            ks=Lava.LavaArray{UInt8}(collect(I.KSIGNS_IQ2XS)),
        )
        _LQ_TABLES[] = tb
    end
    return tb
end

function _lq_launch!(
    Y,
    X,
    W,
    base::Int,
    kind::Int,
    ntok::Int,
    ne0::Int,
    nrows::Int,
    row_bytes::Int,
    alpha::Float32,
    beta::Float32,
)
    tb = _lq_tables()
    kern = _lq_gemv_kernel!(Lava.KernelAbstractions.get_backend(X))
    kern(
        Y,
        W,
        X,
        tb.kv,
        tb.g2,
        tb.g3,
        tb.ks,
        kind,
        base,
        ntok,
        ne0,
        row_bytes,
        alpha,
        beta;
        ndrange=_LQ_LANES * nrows,
        workgroupsize=(_LQ_LANES,),
    )
    return Y
end

function _lq_matmul!(Y, X, q::LavaDenseQuant)
    ntok = size(X, 1)
    size(X, 2) == q.ne0 || throw(
        DimensionMismatch(
            "lava quant GEMV: x has $(size(X, 2)) columns, weight has $(q.ne0)",
        ),
    )
    size(Y) == (ntok, q.nrows) || throw(
        DimensionMismatch("lava quant GEMV: dst is $(size(Y)), want $((ntok, q.nrows))"),
    )
    cpu_order = ntok > 0 && _lq_cpu_order()
    if cpu_order && q isa LavaQ8Quant
        ntok <= _c1_wg_max(8) && return _c1_cpu_q80_matmul_wg!(Y, X, q)
        return _c1_cpu_q80_matmul!(Y, X, q)
    end
    if cpu_order && q isa LavaBlockQuant && q.kind == _LQ_KIND_Q4_K
        ntok <= _c1_wg_max(2) && return _c1_cpu_q4k_matmul_wg!(Y, X, q)
        return _c1_cpu_q4k_matmul!(Y, X, q)
    end
    ntok >= _lq_gemm_min() && return _lq_gemm_prefill!(Y, X, q)
    if !cpu_order && q isa LavaBlockQuant && _lqf_matmul_dispatch!(Y, X, q)
        return Y
    end
    return _lq_gemv!(Y, X, q)
end

# Direct F32-activation quantized matmul for qwen4exp (skips un-admitted Float64
# CPU-order kernels unless GESSO_LAVA_CPU_ORDER_QUANT=1 was explicitly requested).
function _lq_matmul_fast!(Y, X, q::LavaDenseQuant; xt=nothing)
    ntok = size(X, 1)
    size(X, 2) == q.ne0 || throw(
        DimensionMismatch(
            "lava quant GEMV: x has $(size(X, 2)) columns, weight has $(q.ne0)",
        ),
    )
    size(Y) == (ntok, q.nrows) || throw(
        DimensionMismatch("lava quant GEMV: dst is $(size(Y)), want $((ntok, q.nrows))"),
    )
    if ntok > 0 && get(ENV, "GESSO_LAVA_CPU_ORDER_QUANT", "") == "1"
        return _lq_matmul!(Y, X, q)
    end
    ntok >= _lq_gemm_min() && return _lq_gemm_prefill!(Y, X, q)
    return _lq_gemv!(Y, X, q; xt)
end

function _lq_get_xt(X; tag::Symbol=:lq_xt)
    ntok, ne0 = size(X)
    ntok <= 1 && return X
    pad_t = (9 <= ntok <= 16) ? 16 : ntok
    XT = _lq_scratch(Float32, tag, (ne0, pad_t))
    tot = pad_t * ne0
    _lq_transpose_x_kernel!(Lava.KernelAbstractions.get_backend(X))(
        XT, X, ntok, ne0, tot; ndrange=tot, workgroupsize=(256,),
    )
    return XT
end

function _lq_launch_tile!(Y, X, W, base::Int, kind::Int, ntok::Int, t0::Int, ne0::Int,
                          nrows::Int, row_bytes::Int, alpha::Float32, beta::Float32, v::Val)
    tb = _lq_tables()
    kern = _lq_gemv_tile_kernel!(Lava.KernelAbstractions.get_backend(X))
    kern(
        Y, W, X, tb.kv, tb.g2, tb.g3, tb.ks,
        kind, base, ntok, t0, ne0, row_bytes, alpha, beta, v;
        ndrange=_LQ_LANES * nrows,
        workgroupsize=(_LQ_LANES,),
    )
    return Y
end

function _lq_launch_warp_xt!(Y, XT, W, base::Int, kind::Int, ntok::Int, t0::Int, ne0::Int,
                             nrows::Int, row_bytes::Int, alpha::Float32, beta::Float32,
                             vb::Val{B}, vk::Val{K}; w32=nothing) where {B,K}
    tb = _lq_tables()
    be = Lava.KernelAbstractions.get_backend(XT)
    sgs = Int(Lava.device_subgroup_size())
    rpw = _LQ8_LANES ÷ sgs
    sk = (nrows <= 128 && ne0 >= 2048 && (ne0 % (16 * _lq_block_values(kind)) == 0)) ? 16 :
         (nrows <= 512 && ne0 >= 2048 && (ne0 % (4 * _lq_block_values(kind)) == 0)) ? 4 : 1
    use_dec4 = w32 !== nothing && B <= 4 && _lq_dec4_eligible(kind) && (base & 1) == 0 && (row_bytes & 1) == 0 && (ne0 & 255) == 0
    if sk > 1
        vsk = Val(sk)
        part = _lq_scratch(Float32, :lq_sk, (nrows * sk * B,))
        if use_dec4 && ((ne0 >> 8) % sk == 0)
            _lq_gemv_dec4_sk_xt_kernel!(be)(
                part, w32, XT, tb.kv, tb.g2, tb.g3, tb.ks,
                base, t0, ne0, nrows, row_bytes, vb, vk, vsk;
                ndrange=_LQ8_LANES * cld(nrows * sk, rpw),
                workgroupsize=(_LQ8_LANES,),
            )
        else
            _lq_gemv_sk_xt_kernel!(be)(
                part, W, XT, tb.kv, tb.g2, tb.g3, tb.ks,
                kind, base, t0, ne0, nrows, row_bytes, vb, vk, vsk;
                ndrange=_LQ8_LANES * cld(nrows * sk, rpw),
                workgroupsize=(_LQ8_LANES,),
            )
        end
        _lq_sk_reduce_kernel!(be)(
            Y, part, ntok, t0, nrows, alpha, beta, vb, vsk;
            ndrange=nrows * B,
            workgroupsize=(_LQ_LANES,),
        )
    else
        if use_dec4
            _lq_gemv_dec4_warp_xt_kernel!(be)(
                Y, w32, XT, tb.kv, tb.g2, tb.g3, tb.ks,
                base, ntok, t0, ne0, nrows, row_bytes, alpha, beta, vb, vk;
                ndrange=_LQ8_LANES * cld(nrows, rpw),
                workgroupsize=(_LQ8_LANES,),
            )
        else
            _lq_gemv_warp_xt_kernel!(be)(
                Y, W, XT, tb.kv, tb.g2, tb.g3, tb.ks,
                kind, base, ntok, t0, ne0, nrows, row_bytes, alpha, beta, vb, vk;
                ndrange=_LQ8_LANES * cld(nrows, rpw),
                workgroupsize=(_LQ8_LANES,),
            )
        end
    end
    return Y
end

function _lq_gemv!(Y, X, q::LavaBlockQuant; xt=nothing)
    ntok = size(X, 1)
    vk = _lq_spec_val(q.kind)
    if ntok <= 1
        return _lq_launch_warp_xt!(
            Y, X, q.data, 0, q.kind, ntok, 1, q.ne0, q.nrows, q.row_bytes,
            1.0f0, 0.0f0, Val(1), vk; w32=q.data_u32,
        )
    end
    XT = xt === nothing ? _lq_get_xt(X) : xt
    t0 = 1
    while t0 <= ntok
        rem = ntok - t0 + 1
        if rem >= 16 || (rem >= 9 && ntok <= 16 && size(XT, 2) >= t0 + 15)
            _lq_launch_warp_xt!(Y, XT, q.data, 0, q.kind, ntok, t0, q.ne0, q.nrows, q.row_bytes, 1.0f0, 0.0f0, Val(16), vk; w32=q.data_u32)
            t0 += 16
        elseif rem >= 8
            _lq_launch_warp_xt!(Y, XT, q.data, 0, q.kind, ntok, t0, q.ne0, q.nrows, q.row_bytes, 1.0f0, 0.0f0, Val(8), vk; w32=q.data_u32)
            t0 += 8
        elseif rem >= 4
            _lq_launch_warp_xt!(Y, XT, q.data, 0, q.kind, ntok, t0, q.ne0, q.nrows, q.row_bytes, 1.0f0, 0.0f0, Val(4), vk; w32=q.data_u32)
            t0 += 4
        elseif rem >= 2
            _lq_launch_warp_xt!(Y, XT, q.data, 0, q.kind, ntok, t0, q.ne0, q.nrows, q.row_bytes, 1.0f0, 0.0f0, Val(2), vk; w32=q.data_u32)
            t0 += 2
        else
            _lq_launch_warp_xt!(Y, XT, q.data, 0, q.kind, ntok, t0, q.ne0, q.nrows, q.row_bytes, 1.0f0, 0.0f0, Val(1), vk; w32=q.data_u32)
            t0 += 1
        end
    end
    return Y
end

function _lq_launch_q8_xt!(Y, XT, q::LavaQ8Quant, ntok::Int, t0::Int, vb::Val{B}) where {B}
    be = Lava.KernelAbstractions.get_backend(XT)
    sgs = Int(Lava.device_subgroup_size())
    rpw = _LQ8_LANES ÷ sgs
    nw = q.ne0 >> 2
    if q.nrows <= 512 && q.ne0 >= 2048 && nw % 8 == 0
        part = _lq_scratch(Float32, :lq8_sk, (q.nrows * 8 * B,))
        _lq8_gemv_sk_xt_kernel!(be)(
            part, q.qs, q.d, XT, t0, q.ne0, q.nrows, vb, Val(8);
            ndrange=_LQ8_LANES * cld(q.nrows * 8, rpw),
            workgroupsize=(_LQ8_LANES,),
        )
        _lq_sk_reduce_kernel!(be)(
            Y, part, ntok, t0, q.nrows, 1.0f0, 0.0f0, vb, Val(8);
            ndrange=q.nrows * B,
            workgroupsize=(_LQ_LANES,),
        )
    else
        _lq8_gemv_warp_xt_kernel!(be)(
            Y, q.qs, q.d, XT, ntok, t0, q.ne0, q.nrows, vb;
            ndrange=_LQ8_LANES * cld(q.nrows, rpw),
            workgroupsize=(_LQ8_LANES,),
        )
    end
    return Y
end

function _lq_gemv!(Y, X, q::LavaQ8Quant; xt=nothing)
    ntok = size(X, 1)
    if ntok <= 1
        if q.nrows <= 512 && q.ne0 >= 2048 && ((q.ne0 >> 2) % 8 == 0)
            return _lq_launch_q8_xt!(Y, X, q, ntok, 1, Val(1))
        end
        be = Lava.KernelAbstractions.get_backend(X)
        kern = _lq8_gemv_kernel!(be)
        kern(
            Y, q.qs, q.d, X, ntok, q.ne0, q.nrows;
            ndrange=_LQ8_LANES * cld(q.nrows, _LQ8_ROWS),
            workgroupsize=(_LQ8_LANES,),
        )
        return Y
    end
    XT = xt === nothing ? _lq_get_xt(X) : xt
    t0 = 1
    while t0 <= ntok
        rem = ntok - t0 + 1
        if rem >= 16 || (rem >= 9 && ntok <= 16 && size(XT, 2) >= t0 + 15)
            _lq_launch_q8_xt!(Y, XT, q, ntok, t0, Val(16))
            t0 += 16
        elseif rem >= 8
            _lq_launch_q8_xt!(Y, XT, q, ntok, t0, Val(8))
            t0 += 8
        elseif rem >= 4
            _lq_launch_q8_xt!(Y, XT, q, ntok, t0, Val(4))
            t0 += 4
        elseif rem >= 2
            _lq_launch_q8_xt!(Y, XT, q, ntok, t0, Val(2))
            t0 += 2
        else
            _lq_launch_q8_xt!(Y, XT, q, ntok, t0, Val(1))
            t0 += 1
        end
    end
    return Y
end

# --- prefill GEMM ----------------------------------------------------------------
# The GEMV decodes each weight once per token, so a 256-token prefill decodes
# every weight 256 times. From GESSO_TUNE=dq_gemm_min tokens on (the same default as the CUDA path),
# W is dequantized to F16 in row chunks, capped by GESSO_TUNE=dq_gemm_scratch_mib,
# and Lava's mul! multiplies it with an F16 copy of X into an F32 result. That
# is the cooperative-matrix path when the shape tiles, and the staged GEMM
# otherwise.
_lq_gemm_min() = env_tune(:dq_gemm_min, 32)
# Q8_0 and Q4_K go to the CPU-order kernels (ext/lava_quant_cpu_order.jl:
# thread per output row, CPU summation order) unless this is "0", which uses
# the subgroup GEMV and dequant GEMM every other quant kind already takes.
_lq_cpu_order() = get(ENV, "GESSO_LAVA_CPU_ORDER_QUANT", "1") != "0"
_lq_gemm_scratch_mib() = env_tune(:dq_gemm_scratch_mib, 32)

# Element e of row r0 + r goes to Wt[r * ne0 + e + 1], so Wt is the (ne0 x rc)
# column-major matrix whose columns are the chunk's rows.
@kernel cpu=false function _lq_dequant_f16_kernel!(
    Wt,
    W,
    kv,
    g2,
    g3,
    ks,
    kind::Int,
    ne0::Int,
    row_bytes::Int,
    r0::Int,
    total::Int,
)
    idx = @index(Global, Linear)
    if idx <= total
        q = idx - 1
        r = q ÷ ne0
        e = q - r * ne0
        rowoff = (r0 + r) * row_bytes
        Wt[idx] = Float16(_lq_elem(kind, W, kv, g2, g3, ks, rowoff, e))
    end
end

# Copies a chunk's F32 columns into Y at flat offset `off`.
@kernel cpu=false function _lq_scatter_kernel!(Y, C, off::Int, total::Int)
    idx = @index(Global, Linear)
    if idx <= total
        Y[off+idx] = C[idx]
    end
end

# Scratch outlives the call. A LavaArray allocated per call leaves a GC finalizer
# that runs inside a later call's timed region: the composed prefill measured
# 7.2 ms with the GC inside the timer and 1.2 ms with it outside. The cache is
# emptied once it holds _LQ_SCRATCH_MAX shapes, so a run over many prompt
# lengths cannot grow VRAM without bound.
const _LQ_SCRATCH = Dict{Tuple{DataType, Symbol, Tuple{Vararg{Int}}}, Any}()
const _LQ_SCRATCH_MAX = 256

function _lq_scratch(::Type{T}, tag::Symbol, dims::Tuple{Vararg{Int}}) where {T}
    key = (T, tag, dims)
    a = get(_LQ_SCRATCH, key, nothing)
    if a === nothing
        length(_LQ_SCRATCH) >= _LQ_SCRATCH_MAX && empty!(_LQ_SCRATCH)
        a = Lava.LavaArray{T}(undef, dims...)
        _LQ_SCRATCH[key] = a
    end
    return a
end

_lq_dequant_chunk!(wtf, q::LavaBlockQuant, tb, r0::Int, total::Int) =
    _lq_dequant_f16_kernel!(Lava.KernelAbstractions.get_backend(wtf))(
        wtf,
        q.data,
        tb.kv,
        tb.g2,
        tb.g3,
        tb.ks,
        q.kind,
        q.ne0,
        q.row_bytes,
        r0,
        total;
        ndrange=total,
        workgroupsize=(256,),
    )

_lq_dequant_chunk!(wtf, q::LavaQ8Quant, tb, r0::Int, total::Int) =
    _lq8_dequant_f16_kernel!(Lava.KernelAbstractions.get_backend(wtf))(
        wtf,
        q.qs,
        q.d,
        q.ne0,
        r0,
        total;
        ndrange=total,
        workgroupsize=(256,),
    )

function _lq_gemm_prefill!(Y, X, q::LavaDenseQuant)
    ntok = size(X, 1)
    k = q.ne0
    nrows = q.nrows
    backend = Lava.KernelAbstractions.get_backend(X)
    tb = _lq_tables()
    x16 = _lq_scratch(Float16, :x16, (ntok, k))
    x16 .= Float16.(X)
    rc_max = min(nrows, max(1, (_lq_gemm_scratch_mib() << 20) ÷ (2 * k)))
    scatter = _lq_scatter_kernel!(backend)
    r0 = 0
    while r0 < nrows
        rc = min(rc_max, nrows - r0)
        total = k * rc
        # The dequant writes flat indices, so it takes the flat buffer. mul! takes
        # the reshape, which Lava's gemm reads as a dense strided operand.
        wtf = _lq_scratch(Float16, :wt, (total,))
        _lq_dequant_chunk!(wtf, q, tb, r0, total)
        wt = reshape(wtf, k, rc)
        if rc == nrows
            mul!(Y, x16, wt, one(Float32), zero(Float32))
        else
            yc = _lq_scratch(Float32, :yc, (ntok, rc))
            mul!(yc, x16, wt, one(Float32), zero(Float32))
            scatter(Y, yc, r0 * ntok, ntok * rc; ndrange=ntok * rc, workgroupsize=(256,))
        end
        r0 += rc
    end
    return Y
end

# Single-token expert GEMV: y = alpha * W_e * x + beta * y, with W_e the
# expert's (ne1 x ne0) block of the device bank. Same contract as the CUDA
# method in cuda_quant_gemm.jl.
function Gesso.Inference._qgemv_expert!(
    y::Lava.LavaArray{Float32, 1},
    x::Lava.LavaArray{Float32, 1},
    bank::Gesso.Inference.GpuQuantSlice{<:Lava.LavaArray},
    e::Int;
    alpha::Float32=1.0f0,
    beta::Float32=0.0f0,
)
    I = Gesso.Inference
    kind = _lq_expert_kind(bank.ggml_type)
    kind === nothing &&
        error("lava qgemv: no expert kernel for ggml type $(bank.ggml_type)")
    length(x) == bank.ne0 || throw(
        DimensionMismatch(
            "lava expert GEMV: x has $(length(x)) elements, bank has $(bank.ne0) columns",
        ),
    )
    length(y) == bank.ne1 || throw(
        DimensionMismatch(
            "lava expert GEMV: y has $(length(y)) elements, bank has $(bank.ne1) rows",
        ),
    )
    bn = _lq_block_values(kind)
    bank.ne0 % bn == 0 ||
        error("lava expert GEMV: ne0 = $(bank.ne0) is not a multiple of the $bn-value block")
    row_bytes = bank.bytes_per_expert ÷ bank.ne1
    base = I._quant_expert_off0(bank, e)
    _lq_launch!(y, x, bank.data, base, kind, 1, bank.ne0, bank.ne1, row_bytes, alpha, beta)
    return y
end

include("lava_quant_cpu_order.jl")
include("lava_quant_fast.jl")
