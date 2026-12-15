# Batched host MoE for one token over host-resident GgufQuantSlice banks.
#
# `_moe_host_experts!` (gguf_quants.jl) runs three threaded GEMVs per selected
# expert, and every chunk of each GEMV quantizes x again. Here x is quantized to
# Q8_K once per token, gate and up for all selected experts share one pool
# dispatch, and down for all experts shares a second. Each output row is the
# same `_dot_q8k` call the per-expert path makes, and the weighted sum runs in
# k order, so K-quant slabs agree with the per-expert path bit for bit.

"""
    MoeHostScratch(h, ff, n_used)

Buffers for one `(h, ff, n_used)` expert shape. Built once and reused across
tokens and layers, so the token loop allocates nothing. The gate/up columns are
interleaved per expert: column `2k-1` is gate of selected expert `k`, `2k` is up.
`xp` and `hp` are the prepped forms of `xq` and `hq` (they share the Q8_K
data), and `gu1`/`dn1` are `gu`/`dn` as one row, the destination shape of the
K = 1 row kernels.
"""
mutable struct MoeHostScratch
    h::Int
    ff::Int
    n_used::Int
    xq::Q8KVec
    hq::Vector{Q8KVec}
    xp::Q6KPrepVec
    hp::Vector{Q6KPrepVec}
    gu::Matrix{Float32}
    dn::Matrix{Float32}
    gu1::Matrix{Float32}
    dn1::Matrix{Float32}
    hacts::Matrix{Float32}
    hact::Vector{Float32}
    gacc::Vector{Float32}
    uacc::Vector{Float32}
    ybuf::Vector{Float32}
end

function MoeHostScratch(h::Int, ff::Int, n_used::Int)
    xq = Q8KVec(div(h, QK_K))
    hq = [Q8KVec(div(ff, QK_K)) for _ in 1:n_used]
    gu = zeros(Float32, ff, 2 * n_used)
    dn = zeros(Float32, h, n_used)
    return MoeHostScratch(
        h,
        ff,
        n_used,
        xq,
        hq,
        _q6k_prep(xq),
        [_q6k_prep(v) for v in hq],
        gu,
        dn,
        reshape(gu, 1, length(gu)),
        reshape(dn, 1, length(dn)),
        zeros(Float32, ff, n_used),
        zeros(Float32, ff),
        zeros(Float32, ff),
        zeros(Float32, ff),
        zeros(Float32, h),
    )
end

# A single global buffer: every layer of one model shares its expert shape, so
# the cache does not thrash. A shape change rebuilds it. Callers may run fewer
# than n_used experts (the GPU hot-expert path sends only its misses), so a
# larger buffer serves a smaller count.
const _MOE_HOST_SCRATCH = Ref{MoeHostScratch}(MoeHostScratch(0, 0, 0))

function _moe_host_scratch(h::Int, ff::Int, n_used::Int)
    s = _MOE_HOST_SCRATCH[]
    if s.h != h || s.ff != ff || s.n_used < n_used
        s = MoeHostScratch(h, ff, n_used)
        _MOE_HOST_SCRATCH[] = s
    end
    return s
end

# The 32-value block types need a Q8_0 activation, so they stay on the per-expert path.
_moe_host_q8k_type(t::Int32) = _quant_q8k_native(t) && !_q80_act_type(t)

function _moe_host_batchable(
    gate_s::GgufQuantSlice,
    up_s::GgufQuantSlice,
    down_s::GgufQuantSlice,
    h::Int,
    ff::Int,
)
    return _moe_host_q8k_type(gate_s.ggml_type) &&
           _moe_host_q8k_type(up_s.ggml_type) &&
           _moe_host_q8k_type(down_s.ggml_type) &&
           h % QK_K == 0 &&
           ff % QK_K == 0 &&
           gate_s.ne0 == h &&
           gate_s.ne1 == ff &&
           up_s.ne0 == h &&
           up_s.ne1 == ff &&
           down_s.ne0 == ff &&
           down_s.ne1 == h
end

# Prefill also takes the 32-value block types. `_moe_host_prefill!` gives them a
# Q8_0 activation, as the Gemma 4 host route does, so a row only has to be a
# whole number of weight blocks and of activation blocks. The decode scratch
# is Q8_K only, so decode keeps `_moe_host_batchable`.
# Values per weight block, as `_qrow_bytes` counts them.
_moe_weight_block_values(t::Int32) = t == GGML_TYPE_Q2_0 ? 64 : _q8k_block_values(t)

# The types `_qgemv_bytes!` dots against float x rather than a Q8 quantization of
# it. The per-token route keeps them, so the batched prefill skips them to make
# the same dots: a Q8 activation for these moves the logits (rel_rms ~0.06 on
# Flash-Next, whose IQ2_XS and IQ4_NL layers changed).
_qgemv_float_act_type(t::Int32) =
    t in (GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1)

# The float-x types the grouped prefill has a kernel for (`_moe_float_row_multi!`),
# making the same float dots as `_qgemv_bytes!`.
_moe_float_row_ok(t::Int32, n::Int) =
    (t == GGML_TYPE_IQ2_XS && n % QK_K == 0) || (t == GGML_TYPE_IQ4_NL && n % 32 == 0)

_moe_prefill_row_ok(t::Int32, n::Int) =
    _quant_q8k_native(t) && !_qgemv_float_act_type(t) &&
    n % _q8k_block_values(t) == 0 && n % _moe_weight_block_values(t) == 0 ||
    _moe_float_row_ok(t, n)

function _moe_host_prefill_ok(
    gate_s::GgufQuantSlice,
    up_s::GgufQuantSlice,
    down_s::GgufQuantSlice,
    h::Int,
    ff::Int,
)
    return _moe_prefill_row_ok(gate_s.ggml_type, h) &&
           _moe_prefill_row_ok(up_s.ggml_type, h) &&
           _moe_prefill_row_ok(down_s.ggml_type, ff) &&
           _q80_act_type(gate_s.ggml_type) == _q80_act_type(up_s.ggml_type) &&
           _qgemv_float_act_type(gate_s.ggml_type) == _qgemv_float_act_type(up_s.ggml_type) &&
           gate_s.ne0 == h &&
           gate_s.ne1 == ff &&
           up_s.ne0 == h &&
           up_s.ne1 == ff &&
           down_s.ne0 == ff &&
           down_s.ne1 == h
end

_moe_host_nchunks(total::Int) = _qgemv_nchunks(total)

"""
    _moe_host_experts_auto!(yrow, xf, order, weights, n_used, gate_s, up_s, down_s) -> yrow

Top-k SwiGLU for one token on the host. Takes the batched Q8_K path when every
slab has a Q8_K kernel, and the per-expert `_moe_host_experts!` otherwise.
"""
# Block size for `_moe_host_f32_ok` (every type `_ggml_dequant!` decodes).
@inline function _moe_f32_block_values(t::Int32)
    (t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16) && return 1
    (t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_Q5_1 || t == GGML_TYPE_Q4_0 ||
     t == GGML_TYPE_Q4_1 || t == GGML_TYPE_Q5_0 || t == GGML_TYPE_Q8_0) && return 32
    t == GGML_TYPE_Q2_0 && return 64
    return QK_K
end

function _moe_host_f32_ok(
    gate_s::GgufQuantSlice,
    up_s::GgufQuantSlice,
    down_s::GgufQuantSlice,
    h::Int,
    ff::Int,
)
    return h % _moe_f32_block_values(gate_s.ggml_type) == 0 &&
           h % _moe_f32_block_values(up_s.ggml_type) == 0 &&
           ff % _moe_f32_block_values(down_s.ggml_type) == 0 &&
           gate_s.ne0 == h &&
           gate_s.ne1 == ff &&
           up_s.ne0 == h &&
           up_s.ne1 == ff &&
           down_s.ne0 == ff &&
           down_s.ne1 == h
end

# Fused Float32-activation GEMV kernels for the IQ2/IQ3/IQ1_M types whose
# `_qgemv_bytes!` path quantizes activations to Q8_K. Matching `_iqs_dequant_row!`
# weights against Float32 `x` avoids Q8_K rounding discontinuities on hot-expert misses.
function _qgemv_iq2_xxs!(
    y::AbstractVector{Float32},
    x::AbstractVector{Float32},
    q,
    ne0::Int,
    ne1::Int,
    alpha::Float32,
    beta::Float32,
)
    nb = div(ne0, QK_K)
    bsz = 66
    cs = nb * bsz
    @inbounds for j in 1:ne1
        acc = zero(Float32)
        col = (j - 1) * cs
        for ib in 0:(nb-1)
            b = col + ib * bsz
            d = _ld_f16(q, b)
            xoff = ib * QK_K
            for ib32 in 0:7
                qb = b + 2 + 8 * ib32
                aux = _ld_u32(q, qb + 4)
                db = d * (0.5f0 + Float32(aux >> 28)) * 0.25f0
                for l in 0:3
                    grid = IQ2XXS_GRID[Int(_ld_u8(q, qb + l))+1]
                    signs = KSIGNS_IQ2XS[Int((aux>>(7*l))&0x7f)+1]
                    base = xoff + 32 * ib32 + 8 * l
                    for t in 0:7
                        g = Float32((grid >> (8 * t)) & 0xff)
                        sgn = (signs & KMASK_IQ2XS[t+1]) != 0x00 ? -1.0f0 : 1.0f0
                        acc += db * g * sgn * x[base+t+1]
                    end
                end
            end
        end
        y[j] = alpha * acc + (beta == 0.0f0 ? 0.0f0 : beta * y[j])
    end
    return y
end

function _qgemv_iq2_s!(
    y::AbstractVector{Float32},
    x::AbstractVector{Float32},
    q,
    ne0::Int,
    ne1::Int,
    alpha::Float32,
    beta::Float32,
)
    nb = div(ne0, QK_K)
    bsz = 82
    cs = nb * bsz
    @inbounds for j in 1:ne1
        acc = zero(Float32)
        col = (j - 1) * cs
        for ib in 0:(nb-1)
            b = col + ib * bsz
            d = _ld_f16(q, b)
            xoff = ib * QK_K
            for ib32 in 0:7
                sc = _ld_u8(q, b + 74 + ib32)
                db1 = d * (0.5f0 + Float32(sc & 0x0f)) * 0.25f0
                db2 = d * (0.5f0 + Float32(sc >> 4)) * 0.25f0
                qh = Int(_ld_u8(q, b + 66 + ib32))
                for l in 0:3
                    dl = l < 2 ? db1 : db2
                    gi = Int(_ld_u8(q, b + 2 + 4 * ib32 + l)) | ((qh << (8 - 2 * l)) & 0x300)
                    grid = IQ2S_GRID[gi+1]
                    sb = _ld_u8(q, b + 34 + 4 * ib32 + l)
                    base = xoff + 32 * ib32 + 8 * l
                    for t in 0:7
                        g = Float32((grid >> (8 * t)) & 0xff)
                        sgn = (sb & KMASK_IQ2XS[t+1]) != 0x00 ? -1.0f0 : 1.0f0
                        acc += dl * g * sgn * x[base+t+1]
                    end
                end
            end
        end
        y[j] = alpha * acc + (beta == 0.0f0 ? 0.0f0 : beta * y[j])
    end
    return y
end

function _qgemv_iq3_s!(
    y::AbstractVector{Float32},
    x::AbstractVector{Float32},
    q,
    ne0::Int,
    ne1::Int,
    alpha::Float32,
    beta::Float32,
)
    nb = div(ne0, QK_K)
    bsz = 110
    cs = nb * bsz
    @inbounds for j in 1:ne1
        acc = zero(Float32)
        col = (j - 1) * cs
        for ib in 0:(nb-1)
            b = col + ib * bsz
            d = _ld_f16(q, b)
            xoff = ib * QK_K
            for m in 0:3
                scb = _ld_u8(q, b + 106 + m)
                for half in 0:1
                    k = 2 * m + half
                    db = d * Float32(1 + 2 * ((scb >> (4 * half)) & 0x0f))
                    qh = Int(_ld_u8(q, b + 66 + k))
                    for l in 0:3
                        i1 = Int(_ld_u8(q, b + 2 + 8 * k + 2 * l)) | ((qh << (8 - 2 * l)) & 256)
                        i2 = Int(_ld_u8(q, b + 2 + 8 * k + 2 * l + 1)) | ((qh << (7 - 2 * l)) & 256)
                        g1 = IQ3S_GRID[i1+1]
                        g2 = IQ3S_GRID[i2+1]
                        sb = _ld_u8(q, b + 74 + 4 * k + l)
                        base = xoff + 32 * k + 8 * l
                        for t in 0:3
                            s1 = (sb & KMASK_IQ2XS[t+1]) != 0x00 ? -1.0f0 : 1.0f0
                            s2 = (sb & KMASK_IQ2XS[t+5]) != 0x00 ? -1.0f0 : 1.0f0
                            acc += db * Float32((g1 >> (8 * t)) & 0xff) * s1 * x[base+t+1]
                            acc += db * Float32((g2 >> (8 * t)) & 0xff) * s2 * x[base+t+5]
                        end
                    end
                end
            end
        end
        y[j] = alpha * acc + (beta == 0.0f0 ? 0.0f0 : beta * y[j])
    end
    return y
end

function _qgemv_iq1_m!(
    y::AbstractVector{Float32},
    x::AbstractVector{Float32},
    q,
    ne0::Int,
    ne1::Int,
    alpha::Float32,
    beta::Float32,
)
    nb = div(ne0, QK_K)
    bsz = 56
    cs = nb * bsz
    @inbounds for j in 1:ne1
        acc = zero(Float32)
        col = (j - 1) * cs
        for ib in 0:(nb-1)
            b = col + ib * bsz
            dsc = Float32(
                reinterpret(
                    Float16,
                    _iq1m_scale_bits(
                        _ld_u16(q, b + 48),
                        _ld_u16(q, b + 50),
                        _ld_u16(q, b + 52),
                        _ld_u16(q, b + 54),
                    ),
                ),
            )
            xoff = ib * QK_K
            for s in 0:7
                scw = Int(_ld_u16(q, b + 48 + 2 * (s >> 1)))
                dl1 = dsc * Float32(2 * ((scw >> (6 * (s & 1))) & 0x7) + 1)
                dl2 = dsc * Float32(2 * ((scw >> (6 * (s & 1) + 3)) & 0x7) + 1)
                qh0 = Int(_ld_u8(q, b + 32 + 2 * s))
                qh1 = Int(_ld_u8(q, b + 33 + 2 * s))
                for l in 0:3
                    qhv = l < 2 ? qh0 : qh1
                    idx = Int(_ld_u8(q, b + 4 * s + l)) | ((qhv << (8 - 4 * (l & 1))) & 0x700)
                    grid = IQ1S_GRID[idx+1]
                    delta = (qhv & (iseven(l) ? 0x08 : 0x80)) != 0 ? -0.125f0 : 0.125f0
                    dl = l < 2 ? dl1 : dl2
                    base = xoff + 32 * s + 8 * l
                    for t in 0:7
                        gv = Float32(reinterpret(Int8, UInt8((grid >> (8 * t)) & 0xff)))
                        acc += dl * (gv + delta) * x[base+t+1]
                    end
                end
            end
        end
        y[j] = alpha * acc + (beta == 0.0f0 ? 0.0f0 : beta * y[j])
    end
    return y
end

const _MOE_F32_ROWBUFS = Vector{Float32}[]
const _MOE_F32_ROWBUFS_LOCK = ReentrantLock()

function _moe_f32_rowbufs(nc::Int, len::Int)
    return lock(_MOE_F32_ROWBUFS_LOCK) do
        while length(_MOE_F32_ROWBUFS) < nc
            push!(_MOE_F32_ROWBUFS, Float32[])
        end
        for c in 1:nc
            length(_MOE_F32_ROWBUFS[c]) < len && resize!(_MOE_F32_ROWBUFS[c], len)
        end
        _MOE_F32_ROWBUFS
    end
end

function _qgemv_f32act_bytes!(
    y::AbstractVector{Float32},
    x::AbstractVector{Float32},
    q,
    ggml_type::Int32,
    ne0::Int,
    ne1::Int,
    alpha::Float32,
    beta::Float32,
    rowbuf::Vector{Float32},
)
    length(y) == ne1 || error("qgemv_f32: y length $(length(y)) ≠ ne1 $ne1")
    length(x) == ne0 || error("qgemv_f32: x length $(length(x)) ≠ ne0 $ne0")
    if ggml_type == GGML_TYPE_F32
        return _qgemv_f32!(y, x, q, ne0, ne1, alpha, beta)
    elseif ggml_type == GGML_TYPE_IQ2_XS
        return _qgemv_iq2_xs!(y, x, q, ne0, ne1, alpha, beta)
    elseif ggml_type == GGML_TYPE_IQ3_XXS
        return _qgemv_iq3_xxs!(y, x, q, ne0, ne1, alpha, beta)
    elseif ggml_type == GGML_TYPE_IQ4_XS
        return _qgemv_iq4_xs!(y, x, q, ne0, ne1, alpha, beta)
    elseif ggml_type == GGML_TYPE_IQ4_NL
        return _qgemv_iq4_nl!(y, x, q, ne0, ne1, alpha, beta)
    elseif ggml_type == GGML_TYPE_Q5_1
        return _qgemv_q5_1!(y, x, q, ne0, ne1, alpha, beta)
    elseif ggml_type == GGML_TYPE_IQ2_XXS
        return _qgemv_iq2_xxs!(y, x, q, ne0, ne1, alpha, beta)
    elseif ggml_type == GGML_TYPE_IQ2_S
        return _qgemv_iq2_s!(y, x, q, ne0, ne1, alpha, beta)
    elseif ggml_type == GGML_TYPE_IQ3_S
        return _qgemv_iq3_s!(y, x, q, ne0, ne1, alpha, beta)
    elseif ggml_type == GGML_TYPE_IQ1_M
        return _qgemv_iq1_m!(y, x, q, ne0, ne1, alpha, beta)
    end
    rb = _qrow_bytes(ggml_type, ne0)
    rv = view(rowbuf, 1:ne0)
    @inbounds for j in 1:ne1
        _ggml_dequant!(rv, q, (j - 1) * rb, ggml_type, ne0)
        acc = zero(Float32)
        @simd for i in 1:ne0
            acc += rv[i] * x[i]
        end
        y[j] = alpha * acc + (beta == 0.0f0 ? 0.0f0 : beta * y[j])
    end
    return y
end

const _EMPTY_F32_ROW = Float32[]

struct _MoeF32ActChunk{Y <: AbstractVector{Float32}, X <: AbstractVector{Float32}, Q}
    y::Y
    x::X
    q::Q
    ggml_type::Int32
    ne0::Int
    ne1::Int
    alpha::Float32
    beta::Float32
    nc::Int
    rb::Int
    nq::Int
    needs_buf::Bool
    bufs::Vector{Vector{Float32}}
end

function (g::_MoeF32ActChunk)(c::Int)
    j0 = div((c - 1) * g.ne1, g.nc) + 1
    j1 = div(c * g.ne1, g.nc)
    qc = view(g.q, ((j0-1)*g.rb+1):g.nq)
    rowbuf = g.needs_buf ? g.bufs[c] : _EMPTY_F32_ROW
    _qgemv_f32act_bytes!(view(g.y, j0:j1), g.x, qc, g.ggml_type, g.ne0, j1 - j0 + 1, g.alpha, g.beta, rowbuf)
    return nothing
end

function _qgemv_f32act_threaded!(
    y::AbstractVector{Float32},
    x::AbstractVector{Float32},
    q,
    ggml_type::Int32,
    ne0::Int,
    ne1::Int,
    alpha::Float32,
    beta::Float32;
    nchunks::Int=_qgemv_nchunks(ne1),
)
    nc = clamp(nchunks, 1, ne1)
    rb = _qrow_bytes(ggml_type, ne0)
    nq = length(q)
    needs_buf = !(ggml_type in (
        GGML_TYPE_F32, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS,
        GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_1, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S,
        GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_M,
    ))
    bufs = needs_buf ? _moe_f32_rowbufs(nc, ne0) : _MOE_F32_ROWBUFS
    _run_row_chunks!(
        _MoeF32ActChunk(y, x, q, ggml_type, ne0, ne1, alpha, beta, nc, rb, nq, needs_buf, bufs),
        nc, ne1 * ne0,
    )
    return y
end

"""
    _moe_host_experts_f32!(yrow, xf, order, weights, n_used, gate_s, up_s, down_s) -> yrow

Top-k SwiGLU for one token on the host using Float32 activations (no Q8_K
activation quantization), matching the GPU hot-expert dequantized precision.
"""
function _moe_host_experts_f32!(
    yrow::AbstractVector{Float32},
    xf::AbstractVector{Float32},
    order,
    weights,
    n_used::Int,
    gate_s::GgufQuantSlice,
    up_s::GgufQuantSlice,
    down_s::GgufQuantSlice,
)
    h = length(yrow)
    ff = gate_s.ne1
    scr = _moe_host_scratch(h, ff, n_used)
    gacc, uacc, hact, ybuf = scr.gacc, scr.uacc, scr.hact, scr.ybuf
    fill!(yrow, 0.0f0)
    for k in 1:n_used
        e = order[k]
        w = weights[k]
        _qgemv_f32act_threaded!(
            gacc, xf, _quant_expert_bytes(gate_s, e), gate_s.ggml_type,
            gate_s.ne0, gate_s.ne1, 1.0f0, 0.0f0,
        )
        _qgemv_f32act_threaded!(
            uacc, xf, _quant_expert_bytes(up_s, e), up_s.ggml_type,
            up_s.ne0, up_s.ne1, 1.0f0, 0.0f0,
        )
        @inbounds for j in 1:ff
            hact[j] = _cpu_silu(gacc[j]) * uacc[j]
        end
        _qgemv_f32act_threaded!(
            ybuf, hact, _quant_expert_bytes(down_s, e), down_s.ggml_type,
            down_s.ne0, down_s.ne1, w, 0.0f0,
        )
        @inbounds for i in 1:h
            yrow[i] += ybuf[i]
        end
    end
    return yrow
end

function _moe_host_experts_auto!(
    yrow::AbstractVector{Float32},
    xf::AbstractVector{Float32},
    order,
    weights,
    n_used::Int,
    gate_s::GgufQuantSlice,
    up_s::GgufQuantSlice,
    down_s::GgufQuantSlice,
)
    h = length(yrow)
    ff = gate_s.ne1
    scr = _moe_host_scratch(h, ff, n_used)
    if _moe_host_batchable(gate_s, up_s, down_s, h, ff)
        return _moe_host_experts_batched!(
            yrow,
            xf,
            order,
            weights,
            n_used,
            gate_s,
            up_s,
            down_s,
            scr,
        )
    end
    return _moe_host_experts!(
        yrow,
        xf,
        order,
        weights,
        n_used,
        gate_s,
        up_s,
        down_s,
        scr.gacc,
        scr.uacc,
        scr.hact,
        scr.ybuf,
    )
end

function _moe_host_experts_batched!(
    yrow::AbstractVector{Float32},
    xf::AbstractVector{Float32},
    order,
    weights,
    n_used::Int,
    gate_s::GgufQuantSlice,
    up_s::GgufQuantSlice,
    down_s::GgufQuantSlice,
    scr::MoeHostScratch,
)
    h = scr.h
    ff = scr.ff
    length(yrow) == h || error("moe host: yrow length $(length(yrow)) ≠ h $h")
    length(xf) == h || error("moe host: xf length $(length(xf)) ≠ h $h")
    scr.n_used >= n_used ||
        error("moe host: scratch built for $(scr.n_used) experts, got $n_used")
    simd = q8k_simd_enabled()
    pgu = _moe_k1_prep(simd, gate_s.ggml_type) || _moe_k1_prep(simd, up_s.ggml_type)
    pdn = _moe_k1_prep(simd, down_s.ggml_type)

    quantize_q8_K!(scr.xq, xf)
    pgu && _q6k_prep!(scr.xp)

    gu_total = 2 * n_used * ff
    gu_nc = _moe_host_nchunks(gu_total)
    _run_row_chunks!(
        _MoeGateUpChunk(gate_s, up_s, order, scr.gu, scr.gu1, scr.xq, scr.xp, gu_total, gu_nc, ff, simd),
        gu_nc,
        gu_total * length(scr.xq),
    )

    _run_row_chunks!(_MoeSiluQuantChunk(scr.gu, scr.hacts, scr.hq, scr.hp, ff, pdn), n_used, n_used * ff)

    dn_total = n_used * h
    dn_nc = _moe_host_nchunks(dn_total)
    _run_row_chunks!(
        _MoeDownChunk(down_s, order, scr.hq, scr.hp, scr.dn, scr.dn1, h, dn_total, dn_nc, simd),
        dn_nc,
        dn_total * ff,
    )

    fill!(yrow, 0.0f0)
    @inbounds for k in 1:n_used
        w = weights[k]
        for i in 1:h
            yrow[i] += w * scr.dn[i, k]
        end
    end
    return yrow
end

# The slab types that take the K = 1 row kernels of dense decode
# (`_dot_q8k_rows_k1!`): the same predicate as `_decode_group_act`. Those
# kernels run the block loop of the K = 1 multi tile, whose column is bit-equal
# to `_dot_q8k` on the same Q8_K activation, so the expert rows keep their bits;
# the type dispatch, bounds checks and column setup run once per row range
# instead of once per row. GESSO_PREFILL_MULTI=0 turns them off with prefill's.
_moe_k1_prep(simd::Bool, t::Int32) = simd && _prefill_multi_enabled() && _q6k_prep_type(t)

# Expert rows j0:j1 (row j at 0-based byte `off0 + (j - 1) * rb`) into
# dst1[1, o + j0 : o + j1], where dst1 is a scratch matrix viewed as one row and
# `o` the linear offset of the expert's column. The row kernel writes dst[1, i]
# from the row at `base + (i - 1) * rb`, so base shifts back by o rows.
@inline _moe_rows_k1!(dst1, t, data, off0, rb, xp, o, j0, j1) =
    _dot_q8k_rows_k1!(dst1, t, data, off0 - o * rb, rb, xp, o + j0, o + j1)

# One chunk of the gate/up pass. Global rows are numbered slot by slot: slot
# `s` (0-based) is gate of selected expert `s÷2+1` when `s` is even and its up
# when odd, and holds `ff` rows. A chunk's row range can span several slots.
struct _MoeGateUpChunk
    gate::GgufQuantSlice
    up::GgufQuantSlice
    order::Vector{Int}
    gu::Matrix{Float32}
    gu1::Matrix{Float32}
    xq::Q8KVec
    xp::Q6KPrepVec
    total::Int
    nc::Int
    ff::Int
    simd::Bool
end

function (g::_MoeGateUpChunk)(c::Int)
    r0 = div((c - 1) * g.total, g.nc) + 1
    r1 = div(c * g.total, g.nc)
    r = r0
    while r <= r1
        s = (r - 1) ÷ g.ff
        j = (r - 1) % g.ff + 1
        jend = min(g.ff, j + (r1 - r))
        sl = iseven(s) ? g.gate : g.up
        e = g.order[s÷2+1]
        t = sl.ggml_type
        rb = _qrow_bytes(t, sl.ne0)
        off0 = _quant_expert_off0(sl, e)
        col = s + 1
        if _moe_k1_prep(g.simd, t)
            _moe_rows_k1!(g.gu1, t, sl.data, off0, rb, g.xp, (col - 1) * g.ff, j, jend)
        elseif g.simd && t == GGML_TYPE_IQ3_S && Sys.ARCH === :x86_64
            _dot_iq3s_q8k_rows_avx2!(g.gu, (col - 1) * g.ff, sl.data, off0, rb, g.xq, j, jend)
        else
            @inbounds for jj in j:jend
                g.gu[jj, col] =
                    1.0f0 * _dot_q8k(t, sl.data, off0 + (jj - 1) * rb, g.xq, g.simd) + 0.0f0
            end
        end
        r += jend - j + 1
    end
    return nothing
end

# SwiGLU activation and its Q8_K quantization for selected expert `k`. Base
# Float32 `exp` does not vectorize, so this costs about 5 us per expert serially;
# a faster exp would change the values the exact-ids gate checks, so the experts
# run in parallel instead. Each chunk owns column `k` of `hacts`.
struct _MoeSiluQuantChunk
    gu::Matrix{Float32}
    hacts::Matrix{Float32}
    hq::Vector{Q8KVec}
    hp::Vector{Q6KPrepVec}
    ff::Int
    prep::Bool
end

function (g::_MoeSiluQuantChunk)(k::Int)
    @inbounds for j in 1:g.ff
        g.hacts[j, k] = _cpu_silu(g.gu[j, 2k-1]) * g.gu[j, 2k]
    end
    quantize_q8_K!(g.hq[k], view(g.hacts, :, k))
    g.prep && _q6k_prep!(g.hp[k])
    return nothing
end

# One chunk of the down pass. Row `j` of selected expert `k` reads its own
# hidden vector `hq[k]`, so each expert keeps a separate Q8_K input.
struct _MoeDownChunk
    down::GgufQuantSlice
    order::Vector{Int}
    hq::Vector{Q8KVec}
    hp::Vector{Q6KPrepVec}
    dn::Matrix{Float32}
    dn1::Matrix{Float32}
    h::Int
    total::Int
    nc::Int
    simd::Bool
end

function (g::_MoeDownChunk)(c::Int)
    r0 = div((c - 1) * g.total, g.nc) + 1
    r1 = div(c * g.total, g.nc)
    r = r0
    while r <= r1
        k = (r - 1) ÷ g.h + 1
        j = (r - 1) % g.h + 1
        jend = min(g.h, j + (r1 - r))
        e = g.order[k]
        t = g.down.ggml_type
        rb = _qrow_bytes(t, g.down.ne0)
        off0 = _quant_expert_off0(g.down, e)
        if _moe_k1_prep(g.simd, t)
            _moe_rows_k1!(g.dn1, t, g.down.data, off0, rb, g.hp[k], (k - 1) * g.h, j, jend)
        elseif g.simd && t == GGML_TYPE_IQ3_S && Sys.ARCH === :x86_64
            _dot_iq3s_q8k_rows_avx2!(g.dn, (k - 1) * g.h, g.down.data, off0, rb, g.hq[k], j, jend)
        else
            xq = g.hq[k]
            @inbounds for jj in j:jend
                g.dn[jj, k] =
                    1.0f0 * _dot_q8k(t, g.down.data, off0 + (jj - 1) * rb, xq, g.simd) + 0.0f0
            end
        end
        r += jend - j + 1
    end
    return nothing
end

# Prefill: a batch of tokens through one layer's host experts.
#
# Token by token, every token streams its selected experts' slabs from DRAM, so
# a P-token prompt reads each active expert about P * n_used / n_exp times.
# Here the tokens are grouped by expert first, so each weight row is read once
# and dotted against every token that picked it while the row sits in L1. The
# row's tokens go through `_dot_q8k_multi!` in tiles, as dense prefill does, so
# the row's unpacking is shared across a tile; each column of that kernel is
# bit-equal to `_dot_q8k` on the same Q8_K activation (quant_cpu_multi.jl). Each
# token's weighted sum still runs in k order, so the result matches the token
# loop bit for bit. GESSO_DISABLE=prefill_multi restores one `_dot_q8k` per pair.

"""
    MoePrefillScratch

Buffers for a batch of tokens. Pair `p = (t - 1) * n_used + k` is token `t`'s
selected slot `k`. Grow-only, and shared by every layer of one model. `X` and
`H` are the activation blocks (`Q8KVec` or `Q80Vec`) that the gate/up and down
weights dot against.
"""
mutable struct MoePrefillScratch{X, H}
    h::Int
    ff::Int
    xq::Vector{X}               # per token
    hq::Vector{H}               # per pair
    gu::Array{Float32, 3}        # ff x 2 x pairs (gate, up); gate becomes the activation
    dn::Matrix{Float32}         # h x pairs
    cnt::Vector{Int}            # pairs per expert
    start::Vector{Int}          # first index into `pairs` per expert
    pairs::Vector{Int}          # pair ids grouped by expert, token order within one
    active::Vector{Int}         # experts with at least one pair
    cost::Vector{Int}           # prefix dot count over `active` for the current pass
    xg::Vector{X}               # xq of each entry of `pairs`, so one expert's tokens are contiguous
    hg::Vector{H}               # hq of each entry of `pairs`
    cbuf::Vector{Vector{Float32}}  # per chunk, one row's dots over an expert's pairs
    cdec::Vector{Vector{UInt8}}    # per chunk, one decoded IQ2 row
    cwb::Vector{Vector{Float32}}   # per chunk, a block of rows decoded to Float32
    edt::Vector{Vector{Float32}}   # per expert, the d table of its pairs
    eqt::Vector{Vector{Int8}}      # per expert, the packed quants of its pairs
    est::Vector{Vector{Float32}}   # per expert, the s table of its pairs (Q8_0 activations)
end

MoePrefillScratch{X, H}() where {X, H} = MoePrefillScratch{X, H}(
    0,
    0,
    X[],
    H[],
    zeros(Float32, 0, 2, 0),
    zeros(Float32, 0, 0),
    Int[],
    Int[],
    Int[],
    Int[],
    Int[],
    X[],
    H[],
    Vector{Float32}[],
    Vector{UInt8}[],
    Vector{Float32}[],
    Vector{Float32}[],
    Vector{Int8}[],
    Vector{Float32}[],
)
MoePrefillScratch() = MoePrefillScratch{Q8KVec, Q8KVec}()

const _MOE_PREFILL_SCRATCH = Ref{MoePrefillScratch}(MoePrefillScratch())

_act_vec(::Type{Q8KVec}, n::Int) = Q8KVec(div(n, QK_K))
_act_vec(::Type{Q80Vec}, n::Int) = Q80Vec(div(n, 32))
_act_vec(::Type{Q6KPrepVec}, n::Int) = _q6k_prep(Q8KVec(div(n, QK_K)))

_quantize_act!(y::Q8KVec, x) = quantize_q8_K!(y, x)
_quantize_act!(y::Q80Vec, x) = quantize_q8_0!(y, x)
_quantize_act!(y::Q6KPrepVec, x) = (quantize_q8_K!(y.q, x); _q6k_prep!(y))

# Float activations, for the weight types `_qgemv_bytes!` dots against float x.
_act_vec(::Type{Vector{Float32}}, n::Int) = Vector{Float32}(undef, n)
_quantize_act!(y::Vector{Float32}, x) = copyto!(y, x)

_act_len(x::Vector{Float32}) = length(x)
_act_len(x) = length(x.qs)

# The activation block for weights of types `ts` (gate and up share one).
# `floatx` is true only for slabs `_moe_host_batchable` refuses: those match the
# pieces path, which dots float-x types against float x. Batchable slabs match
# the batched Q8_K route, so they keep its activations whatever their type.
_moe_prefill_act(floatx::Bool, simd::Bool, ts::Int32...) =
    floatx && _qgemv_float_act_type(ts[1]) ? Vector{Float32} :
    _q80_act_type(ts[1]) ? Q80Vec : _moe_act_type(simd, ts...)

# The Q8_K activation vector for weights of types `ts`. The K-quant tiles read
# pair-ordered columns, so prepping each token once spares every row of every
# expert the reorder; a mix of types keeps plain Q8_K.
_moe_act_type(simd::Bool, ts::Int32...) =
    simd && _prefill_multi_enabled() && all(_q6k_prep_type, ts) ? Q6KPrepVec : Q8KVec

# Activation vectors per (type, length) for `_moe_prefill_scratch`. Grow-only;
# each entry holds at least as many vectors as the largest batch seen.
const _MOE_ACT_POOL = Dict{Tuple{DataType, Int}, Vector}()
const _MOE_ACT_POOL_LOCK = ReentrantLock()

function _moe_act_pool!(::Type{T}, n::Int, count::Int) where {T}
    v = lock(_MOE_ACT_POOL_LOCK) do
        get!(() -> T[], _MOE_ACT_POOL, (T, n))
    end::Vector{T}
    while length(v) < count
        push!(v, _act_vec(T, n))
    end
    return v
end

function _moe_prefill_scratch(
    h::Int,
    ff::Int,
    seq::Int,
    n_used::Int,
    n_exp::Int,
    ::Type{X}=Q8KVec,
    ::Type{H}=Q8KVec,
) where {X, H}
    s = _MOE_PREFILL_SCRATCH[]
    np = seq * n_used
    same = s isa MoePrefillScratch{X, H} && s.h == h && s.ff == ff
    # gu sets the pair capacity: hq, dn, pairs, xg and hg are at least as long.
    if !same || size(s.gu, 3) < np || length(s.xq) < seq
        # A model whose layers mix weight types switches X and H between layers.
        # The type-free buffers carry over and the activation vectors come from a
        # per-type pool, so a switch does not reallocate the whole batch.
        dims = s.h == h && s.ff == ff
        cap = max(np, dims ? size(s.gu, 3) : 0)
        gu = dims && size(s.gu, 3) >= cap ? s.gu : zeros(Float32, ff, 2, cap)
        dn = dims && size(s.dn, 2) >= cap ? s.dn : zeros(Float32, h, cap)
        pairs = length(s.pairs) >= cap ? s.pairs : Vector{Int}(undef, cap)
        s = MoePrefillScratch{X, H}(
            h,
            ff,
            _moe_act_pool!(X, h, seq),
            _moe_act_pool!(H, ff, cap),
            gu,
            dn,
            s.cnt,
            s.start,
            pairs,
            s.active,
            s.cost,
            Vector{X}(undef, cap),
            Vector{H}(undef, cap),
            s.cbuf,
            s.cdec,
            s.cwb,
            s.edt,
            s.eqt,
            s.est,
        )
        _MOE_PREFILL_SCRATCH[] = s
    end
    resize!(s.cnt, n_exp)
    resize!(s.start, n_exp + 1)
    return s::MoePrefillScratch{X, H}
end

# `cpu` empty means every expert; otherwise only experts with cpu[e] take pairs.
@inline _moe_on_cpu(cpu::Vector{Bool}, e::Int) = isempty(cpu) || @inbounds cpu[e]

function _moe_prefill_group!(
    s::MoePrefillScratch,
    experts::AbstractMatrix{Int},
    live::AbstractVector{Bool},
    seq::Int,
    n_used::Int,
    n_exp::Int,
    cpu::Vector{Bool}=Bool[],
)
    fill!(s.cnt, 0)
    @inbounds for t in 1:seq
        live[t] || continue
        for k in 1:n_used
            e = experts[k, t]
            _moe_on_cpu(cpu, e) && (s.cnt[e] += 1)
        end
    end
    s.start[1] = 1
    @inbounds for e in 1:n_exp
        s.start[e+1] = s.start[e] + s.cnt[e]
    end
    fill!(s.cnt, 0)
    @inbounds for t in 1:seq
        live[t] || continue
        for k in 1:n_used
            e = experts[k, t]
            _moe_on_cpu(cpu, e) || continue
            s.pairs[s.start[e]+s.cnt[e]] = (t - 1) * n_used + k
            s.cnt[e] += 1
        end
    end
    empty!(s.active)
    @inbounds for e in 1:n_exp
        s.cnt[e] > 0 && push!(s.active, e)
    end
    # hq's vectors exist before Silu fills them, so hg can point at them now.
    @inbounds for q in 1:(s.start[n_exp+1]-1)
        p = s.pairs[q]
        s.xg[q] = s.xq[(p-1)÷n_used+1]
        s.hg[q] = s.hq[p]
    end
    return s
end

# Chunk c's row buffer, and with `wlen` > 0 its float decode buffer. Two
# chunks can split one expert's rows, so a buffer shared by expert would race.
function _moe_prefill_bufs!(s::MoePrefillScratch, nc::Int, n::Int, wlen::Int=0)
    while length(s.cbuf) < nc
        push!(s.cbuf, Float32[])
        push!(s.cdec, UInt8[])
        push!(s.cwb, Float32[])
    end
    for c in 1:nc
        length(s.cbuf[c]) < n && resize!(s.cbuf[c], n)
        length(s.cwb[c]) < wlen && resize!(s.cwb[c], wlen)
    end
    return s
end

# Gate/up and down chunks per thread. An expert's rows cost its pair count,
# which varies several-fold, so one chunk per thread left threads idle at the
# end of each pass; four and eight measured the same.
const _MOE_CHUNKS_PER_THREAD = 4

# Raw dots of the weight row at `woff` with xv[1:n], tiled, into buf[1:n]. An
# IQ2_XS, IQ2_XXS or IQ2_S row with a packed table and more than one tile
# decodes once into u.
@inline function _moe_prefill_row_multi!(
    buf::Vector{Float32},
    t::Int32,
    w,
    woff::Int,
    xv,
    n::Int,
    simd::Bool,
    dt=nothing,
    u::Union{Nothing, Vector{UInt8}}=nothing,
)
    u !== nothing && dt isa _MultiPacked && _iq2_decoded_type(t) && n > _MULTI_TILE &&
        return _dot_iq2_decoded_row!(buf, u, t, w, woff, xv, n, dt)
    i0 = 1
    while i0 <= n
        K = min(_MULTI_TILE, n - i0 + 1)
        _dot_q8k_multi!(buf, t, w, woff, xv, i0, K, simd, dt)
        i0 += K
    end
    return buf
end

# The types whose tiles take a packed table, built once per expert piece: the
# f16-d block types and the IQ2 types with a decoded-row path (IQ2_XXS and
# IQ2_S tiles of 8 or fewer columns ignore the table). The K-quant tiles read
# prepped columns instead, which the scratch holds when `_moe_act_type` picks
# Q6KPrepVec.
_moe_prefill_dt(t::Int32, simd::Bool) =
    simd && (_multi_pack_type(t) || (_multi_kernels_ok() && _iq2_decoded_type(t)))

# Expert e's packed table, as `_MoePrefillPack` last built it.
_moe_prefill_table(s::MoePrefillScratch, e::Int) = _MultiPacked(s.edt[e], s.eqt[e], s.est[e])

# Packs each active expert's columns of `cols` (xg or hg) once per pass, so the
# chunks that split an expert's rows share one table. Chunk c packs the experts
# whose first pair falls in its share of the pairs.
struct _MoePrefillPack{S <: MoePrefillScratch, V <: AbstractVector}
    s::S
    cols::V
    nc::Int
end

function (g::_MoePrefillPack)(c::Int)
    s = g.s
    np = s.cost[end]
    w0 = div((c - 1) * np, g.nc)
    w1 = div(c * np, g.nc)
    @inbounds for a in eachindex(s.active)
        w0 <= s.cost[a] < w1 || continue
        e = s.active[a]
        p0 = s.start[e]
        _moe_pack_expert!(s, e, view(g.cols, p0:(p0+s.cnt[e]-1)))
    end
    return nothing
end

_moe_pack_expert!(s::MoePrefillScratch, e::Int, cols) =
    _multi_packed!(s.edt[e], s.eqt[e], cols, s.est[e])
_moe_pack_expert!(s::MoePrefillScratch, e::Int, cols::AbstractVector{Vector{Float32}}) =
    _moe_float_pack!(s.edt[e], cols)

# Float columns per tile of `_moe_float_row_multi!`.
const _MOE_FLOAT_TILE = 8

_moe_float_npad(n::Int) = cld(n, _MOE_FLOAT_TILE) * _MOE_FLOAT_TILE

# An expert's float columns, transposed so one x index of every column is
# contiguous: P[(i - 1) * np + c] = cols[c][i], np = n padded to the tile with
# zero columns.
function _moe_float_pack!(P::Vector{Float32}, cols::AbstractVector{Vector{Float32}})
    n = length(cols)
    len = length(cols[1])
    np = _moe_float_npad(n)
    length(P) < np * len && resize!(P, np * len)
    @inbounds for c in 1:np
        if c <= n
            x = cols[c]
            for i in 1:len
                P[(i-1)*np+c] = x[i]
            end
        else
            for i in 1:len
                P[(i-1)*np+c] = 0.0f0
            end
        end
    end
    return P
end

@inline _mf_load(P, o::Int) = ntuple(i -> @inbounds(P[o+i]), Val(_MOE_FLOAT_TILE))
# acc + w * x per column: the `acc += w * x` of the one-column kernels.
@inline _mf_acc(a, w::Float32, x) = ntuple(i -> a[i] + w * x[i], Val(_MOE_FLOAT_TILE))

# One IQ2_XS row against columns c0+1 .. c0+8, each fed the terms of
# `_qgemv_iq2_xs!` in its order.
function _moe_float_tile_iq2xs(w, woff::Int, P::Vector{Float32}, np::Int, c0::Int, nb::Int)
    a = ntuple(_ -> 0.0f0, Val(_MOE_FLOAT_TILE))
    @inbounds for ib in 0:(nb-1)
        boff = woff + ib * 74
        d = _ld_f16(w, boff)
        for ib32 in 0:7, l in 0:3
            db, g, sg = _iq2xs_term(w, boff, ib32, l, d)
            base = ib * QK_K + ib32 * 32 + l * 8
            for t in 0:7
                a = _mf_acc(a, _iq2xs_lane(db, g, sg, t), _mf_load(P, (base + t) * np + c0))
            end
        end
    end
    return a
end

# One IQ4_NL row against columns c0+1 .. c0+8, in the order of `_qgemv_iq4_nl!`.
function _moe_float_tile_iq4nl(w, woff::Int, P::Vector{Float32}, np::Int, c0::Int, nb::Int)
    a = ntuple(_ -> 0.0f0, Val(_MOE_FLOAT_TILE))
    @inbounds for ib in 0:(nb-1)
        boff = woff + ib * 18
        d = _ld_f16(w, boff)
        xoff = ib * 32
        for t in 0:15
            qs = _ld_u8(w, boff + 2 + t)
            a = _mf_acc(a, d * Float32(KVALUES_IQ4NL[(qs&0x0f)+0x01]), _mf_load(P, (xoff + t) * np + c0))
            a = _mf_acc(a, d * Float32(KVALUES_IQ4NL[(qs>>4)+0x01]), _mf_load(P, (xoff + t + 16) * np + c0))
        end
    end
    return a
end

# Raw float dots of the weight row at `woff` (length `len`) with the n columns
# packed in P, into buf[1:n]. Each weight term is decoded once per tile.
function _moe_float_row_multi!(buf::Vector{Float32}, t::Int32, w, woff::Int, P::Vector{Float32}, n::Int, len::Int)
    np = _moe_float_npad(n)
    t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ4_NL || error("moe float prefill: no kernel for type $t")
    @inbounds for c0 in 0:_MOE_FLOAT_TILE:(n-1)
        a = t == GGML_TYPE_IQ2_XS ? _moe_float_tile_iq2xs(w, woff, P, np, c0, div(len, QK_K)) :
            _moe_float_tile_iq4nl(w, woff, P, np, c0, div(len, 32))
        for i in 1:min(_MOE_FLOAT_TILE, n - c0)
            buf[c0+i] = a[i]
        end
    end
    return buf
end

# IQ2_XS lanes as Float32 tables: grid byte t of grid entry g, and the sign of
# lane t under sign pattern s. db * grid * sign then equals `_iq2xs_lane`.
const _IQ2XS_GRIDF = vec(Float32[Float32((IQ2XS_GRID[g+1] >> (8 * t)) & 0xff) for t in 0:7, g in 0:511])
const _IQ2XS_SGNF = vec(Float32[(KSIGNS_IQ2XS[s+1] & KMASK_IQ2XS[t+1]) != 0x00 ? -1.0f0 : 1.0f0 for t in 0:7, s in 0:127])

# Decodes the IQ2_XS row at `woff` (nb super-blocks) into wb[o+1 : o+nb*QK_K],
# each weight equal to the `_iq2xs_lane` term `_qgemv_iq2_xs!` multiplies.
function _moe_float_decode_iq2xs!(wb::Vector{Float32}, o::Int, w, woff::Int, nb::Int)
    @inbounds for ib in 0:(nb-1)
        boff = woff + ib * 74
        d = _ld_f16(w, boff)
        for ib32 in 0:7
            sc = _ld_u8(w, boff + 66 + ib32)
            for l in 0:3
                db = l < 2 ? d * (0.5f0 + Float32(sc & 0x0f)) * 0.25f0 : d * (0.5f0 + Float32(sc >> 4)) * 0.25f0
                qv = _ld_u16(w, boff + 2 + (4 * ib32 + l) * 2)
                go = Int(qv & 0x01ff) * 8
                so = Int(qv >> 9) * 8
                base = o + ib * QK_K + ib32 * 32 + l * 8
                # @inbounds does not reach into the closure, so it is repeated there.
                ws = ntuple(t -> @inbounds((db * _IQ2XS_GRIDF[go+t]) * _IQ2XS_SGNF[so+t]), Val(8))
                for t in 1:8
                    wb[base+t] = ws[t]
                end
            end
        end
    end
    return wb
end

@inline _mf_acc_rows(a, wb, i::Int, len::Int, x, ::Val{R}) where {R} =
    ntuple(r -> _mf_acc(a[r], @inbounds(wb[(r-1)*len+i+1]), x), Val(R))

# R decoded rows (wb, row r at (r-1)*len) against columns c0+1 .. c0+8 of P.
# Each accumulator takes w * x in increasing x index, the order of the
# one-column kernel, so every dot is bit-identical to `_moe_float_row_multi!`.
function _moe_float_micro(wb::Vector{Float32}, len::Int, P::Vector{Float32}, np::Int, c0::Int, ::Val{R}) where {R}
    a = ntuple(_ -> ntuple(_ -> 0.0f0, Val(_MOE_FLOAT_TILE)), Val(R))
    @inbounds for i in 0:(len-1)
        a = _mf_acc_rows(a, wb, i, len, _mf_load(P, i * np + c0), Val(R))
    end
    return a
end

# R decoded rows (row r at wb[r*len+1 : (r+1)*len]) against the n columns of P,
# into ob[(r - 1) * n + i]: each row is decoded once, then reused by every tile.
function _moe_float_block!(
    ob::Vector{Float32}, wb::Vector{Float32}, t::Int32, w, woff::Int, rb::Int,
    P::Vector{Float32}, n::Int, len::Int, ::Val{R}, ob0::Int=0,
) where {R}
    np = _moe_float_npad(n)
    if t == GGML_TYPE_IQ2_XS
        nb = div(len, QK_K)
        for r in 0:(R-1)
            _moe_float_decode_iq2xs!(wb, r * len, w, woff + r * rb, nb)
        end
    else
        for r in 0:(R-1)
            _ggml_dequant!(view(wb, (r*len+1):(r*len+len)), w, woff + r * rb, t, len)
        end
    end
    @inbounds for c0 in 0:_MOE_FLOAT_TILE:(n-1)
        a = _moe_float_micro(wb, len, P, np, c0, Val(R))
        m = min(_MOE_FLOAT_TILE, n - c0)
        for r in 1:R, i in 1:m
            ob[ob0+(r-1)*n+c0+i] = a[r][i]
        end
    end
    return ob
end

# Rows per decode block of the float-x prefill kernel.
const _MOE_FLOAT_ROWS = 8

# nr rows of type `t` from `woff` (stride rb) against P's n columns into
# ob[(r - 1) * n + i], in blocks of 8, then 4, 2 and 1 rows.
function _moe_float_rows!(
    ob::Vector{Float32}, wb::Vector{Float32}, t::Int32, w, woff::Int, rb::Int, nr::Int,
    P::Vector{Float32}, n::Int, len::Int,
)
    r = 0
    while r < nr
        k = nr - r
        if k >= 8
            _moe_float_block!(ob, wb, t, w, woff + r * rb, rb, P, n, len, Val(8), r * n)
            r += 8
        elseif k >= 4
            _moe_float_block!(ob, wb, t, w, woff + r * rb, rb, P, n, len, Val(4), r * n)
            r += 4
        elseif k >= 2
            _moe_float_block!(ob, wb, t, w, woff + r * rb, rb, P, n, len, Val(2), r * n)
            r += 2
        else
            _moe_float_block!(ob, wb, t, w, woff + r * rb, rb, P, n, len, Val(1), r * n)
            r += 1
        end
    end
    return ob
end

function _moe_prefill_pack!(s::MoePrefillScratch, cols::AbstractVector, n_exp::Int)
    while length(s.edt) < n_exp
        push!(s.edt, Float32[])
        push!(s.eqt, Int8[])
        push!(s.est, Float32[])
    end
    np = _moe_prefill_cost!(s, 1)
    nc = clamp(_MOE_CHUNKS_PER_THREAD * Threads.nthreads(), 1, length(s.active))
    _run_row_chunks!(_MoePrefillPack(s, cols, nc), nc, np * _act_len(cols[1]))
    return s
end

function _moe_prefill_cost!(s::MoePrefillScratch, rows::Int)
    na = length(s.active)
    resize!(s.cost, na + 1)
    s.cost[1] = 0
    @inbounds for a in 1:na
        s.cost[a+1] = s.cost[a] + rows * s.cnt[s.active[a]]
    end
    return s.cost[na+1]
end

# Chunks split the pass into equal dot counts, since a row of expert e costs
# cnt[e] dots and the counts vary several-fold. Dots are numbered from 0;
# chunk c holds [w0, w1), row r of the a-th active expert holds dots from
# cost[a] + (r - 1) * cnt, and a row belongs to the chunk holding its first dot.
# `f(e, r0, r1)` runs rows r0:r1 of expert e.
@inline function _moe_prefill_pieces(f, s::MoePrefillScratch, rows::Int, nc::Int, c::Int)
    tot = s.cost[end]
    w0 = div((c - 1) * tot, nc)
    w1 = div(c * tot, nc)
    na = length(s.active)
    a = max(1, searchsortedlast(s.cost, w0))
    @inbounds while a <= na && s.cost[a] < w1
        e = s.active[a]
        n = s.cnt[e]
        base = s.cost[a]
        r0 = max(1, cld(w0 - base, n) + 1)
        r1 = min(rows, cld(w1 - base, n))
        r0 <= r1 && f(e, r0, r1)
        a += 1
    end
    return nothing
end

struct _MoePrefillQuantX{M <: AbstractMatrix{Float32}, V}
    X::M                         # seq x h, the pinned staging layout
    xrow::Vector{Vector{Float32}}
    xq::Vector{V}
    live::Vector{Bool}
    seq::Int
    nc::Int
end

function (g::_MoePrefillQuantX)(c::Int)
    t0 = div((c - 1) * g.seq, g.nc) + 1
    t1 = div(c * g.seq, g.nc)
    xr = g.xrow[c]
    h = length(xr)
    @inbounds for t in t0:t1
        g.live[t] || continue
        for i in 1:h
            xr[i] = g.X[t, i]
        end
        _quantize_act!(g.xq[t], xr)
    end
    return nothing
end

# `up_row0` is where the up rows start inside `up`'s expert slab: 0 for a
# separate up tensor, ff when gate and up share one fused [gate; up] slab.
struct _MoePrefillGateUp{S <: MoePrefillScratch}
    s::S
    gate::GgufQuantSlice
    up::GgufQuantSlice
    up_row0::Int
    nc::Int
    simd::Bool
    multi::Bool
    packed::Bool
    floatx::Bool
end

function (g::_MoePrefillGateUp)(c::Int)
    s = g.s
    ff = s.ff
    buf = g.multi || g.floatx ? s.cbuf[c] : Float32[]
    u = g.multi ? s.cdec[c] : nothing
    _moe_prefill_pieces(s, 2ff, g.nc, c) do e, r0, r1
        p0 = s.start[e]
        n = s.cnt[e]
        p1 = p0 + n - 1
        xv = view(s.xg, p0:p1)
        dt = g.packed ? _moe_prefill_table(s, e) : nothing
        for (sl, col, lo, hi, row0) in (
            (g.gate, 1, r0, min(r1, ff), 0),
            (g.up, 2, max(r0, ff + 1) - ff, r1 - ff, g.up_row0),
        )
            lo <= hi || continue
            t = sl.ggml_type
            rb = _qrow_bytes(t, sl.ne0)
            off0 = _quant_expert_off0(sl, e)
            if g.floatx && t != GGML_TYPE_IQ4_NL
                _moe_float_gu!(s, buf, s.cwb[c], sl, t, col, lo, hi, off0 + (row0 + lo - 1) * rb, rb, e, p0, n)
                continue
            end
            @inbounds for jj in lo:hi
                woff = off0 + (row0 + jj - 1) * rb
                if g.floatx || g.multi
                    if g.floatx
                        _moe_float_row_multi!(buf, t, sl.data, woff, s.edt[e], n, s.h)
                    else
                        _moe_prefill_row_multi!(buf, t, sl.data, woff, xv, n, g.simd, dt, u)
                    end
                    for i in 1:n
                        # Same expression as the per-pair path, so -0.0 becomes +0.0 identically.
                        s.gu[jj, col, s.pairs[p0+i-1]] = 1.0f0 * buf[i] + 0.0f0
                    end
                else
                    for q in p0:p1
                        s.gu[jj, col, s.pairs[q]] =
                            1.0f0 * _dot_q8k(t, sl.data, woff, s.xg[q], g.simd) + 0.0f0
                    end
                end
            end
        end
    end
    return nothing
end

# Gate/up rows lo:hi of expert e in decode blocks: ob holds _MOE_FLOAT_ROWS
# rows of n dots, written out with the per-pair path's expression.
function _moe_float_gu!(s, ob, wb, sl, t, col, lo, hi, woff, rb, e, p0, n)
    jj = lo
    @inbounds while jj <= hi
        nr = min(_MOE_FLOAT_ROWS, hi - jj + 1)
        _moe_float_rows!(ob, wb, t, sl.data, woff + (jj - lo) * rb, rb, nr, s.edt[e], n, s.h)
        for r in 1:nr, i in 1:n
            s.gu[jj+r-1, col, s.pairs[p0+i-1]] = 1.0f0 * ob[(r-1)*n+i] + 0.0f0
        end
        jj += nr
    end
    return nothing
end

function _moe_float_dn!(s, ob, wb, sl, t, r0, r1, woff, rb, e, p0, n)
    jj = r0
    @inbounds while jj <= r1
        nr = min(_MOE_FLOAT_ROWS, r1 - jj + 1)
        _moe_float_rows!(ob, wb, t, sl.data, woff + (jj - r0) * rb, rb, nr, s.edt[e], n, s.ff)
        for r in 1:nr, i in 1:n
            s.dn[jj+r-1, s.pairs[p0+i-1]] = 1.0f0 * ob[(r-1)*n+i] + 0.0f0
        end
        jj += nr
    end
    return nothing
end

# act(gate) * up for each pair, then the down pass's activation quantization.
struct _MoePrefillGlu{S <: MoePrefillScratch, F}
    s::S
    act::F
    np::Int
    nc::Int
end

function (g::_MoePrefillGlu)(c::Int)
    s = g.s
    q0 = div((c - 1) * g.np, g.nc) + 1
    q1 = div(c * g.np, g.nc)
    @inbounds for q in q0:q1
        p = s.pairs[q]
        for j in 1:s.ff
            s.gu[j, 1, p] = g.act(s.gu[j, 1, p]) * s.gu[j, 2, p]
        end
        _quantize_act!(s.hq[p], view(s.gu, :, 1, p))
    end
    return nothing
end

struct _MoePrefillDown{S <: MoePrefillScratch}
    s::S
    down::GgufQuantSlice
    nc::Int
    simd::Bool
    multi::Bool
    packed::Bool
    floatx::Bool
end

function (g::_MoePrefillDown)(c::Int)
    s = g.s
    sl = g.down
    t = sl.ggml_type
    rb = _qrow_bytes(t, sl.ne0)
    buf = g.multi || g.floatx ? s.cbuf[c] : Float32[]
    _moe_prefill_pieces(s, s.h, g.nc, c) do e, r0, r1
        p0 = s.start[e]
        n = s.cnt[e]
        p1 = p0 + n - 1
        hv = view(s.hg, p0:p1)
        dt = g.packed ? _moe_prefill_table(s, e) : nothing
        off0 = _quant_expert_off0(sl, e)
        if g.floatx && t != GGML_TYPE_IQ4_NL
            _moe_float_dn!(s, buf, s.cwb[c], sl, t, r0, r1, off0 + (r0 - 1) * rb, rb, e, p0, n)
            return nothing
        end
        @inbounds for jj in r0:r1
            woff = off0 + (jj - 1) * rb
            if g.floatx || g.multi
                if g.floatx
                    _moe_float_row_multi!(buf, t, sl.data, woff, s.edt[e], n, s.ff)
                else
                    _moe_prefill_row_multi!(buf, t, sl.data, woff, hv, n, g.simd, dt)
                end
                for i in 1:n
                    s.dn[jj, s.pairs[p0+i-1]] = 1.0f0 * buf[i] + 0.0f0
                end
            else
                for q in p0:p1
                    s.dn[jj, s.pairs[q]] =
                        1.0f0 * _dot_q8k(t, sl.data, woff, s.hg[q], g.simd) + 0.0f0
                end
            end
        end
    end
    return nothing
end

struct _MoePrefillCombine{S <: MoePrefillScratch, M <: AbstractMatrix{Float32}, IE, FW}
    s::S
    Y::M                         # seq x h
    experts::IE
    weights::FW                  # n_used x seq
    cpu::Vector{Bool}
    live::Vector{Bool}
    seq::Int
    n_used::Int
    nc::Int
end

# Tokens per combine tile. Y is seq x h, so a token's row is strided; each tile
# sums its tokens into the chunk's contiguous h x tile buffer, then writes Y one
# h index at a time, a tile of consecutive tokens per write.
const _MOE_COMBINE_TILE = 16

function (g::_MoePrefillCombine)(c::Int)
    s = g.s
    h = s.h
    t0 = div((c - 1) * g.seq, g.nc) + 1
    t1 = div(c * g.seq, g.nc)
    acc = s.cbuf[c]
    # The loop below runs @inbounds; one check here turns a caller that skipped
    # _moe_prefill_bufs! into a BoundsError instead of heap corruption.
    checkbounds(acc, h * _MOE_COMBINE_TILE)
    @inbounds for a0 in t0:_MOE_COMBINE_TILE:t1
        a1 = min(t1, a0 + _MOE_COMBINE_TILE - 1)
        for t in a0:a1
            o = (t - a0) * h
            for i in 1:h
                acc[o+i] = 0.0f0
            end
            g.live[t] || continue
            for k in 1:g.n_used
                _moe_on_cpu(g.cpu, g.experts[k, t]) || continue
                w = g.weights[k, t]
                p = (t - 1) * g.n_used + k
                for i in 1:h
                    acc[o+i] += w * s.dn[i, p]
                end
            end
        end
        for i in 1:h, t in a0:a1
            g.Y[t, i] = acc[(t-a0)*h+i]
        end
    end
    return nothing
end

"""
    _moe_host_prefill!(Y, X, experts, weights, live, gate_s, up_s, down_s; cpu=Bool[]) -> Y

Top-k SwiGLU for `seq` tokens on the host. `X` and `Y` are `seq x h`;
`experts` and `weights` are `n_used x seq` as `_moe_route_row!` fills them;
tokens with `live[t] == false` get a zero row. Callers check
`_moe_host_prefill_ok` (or `_moe_host_batchable`) first. A non-empty `cpu` (length `n_exp`) limits the sum
to the experts it marks, so `Y` holds the host's partial sum and the GPU adds
the rest.
"""
function _moe_host_prefill!(
    Y::Matrix{Float32},
    X::Matrix{Float32},
    experts::Matrix{Int},
    weights::Matrix{Float32},
    live::Vector{Bool},
    n_exp::Int,
    gate_s::GgufQuantSlice,
    up_s::GgufQuantSlice,
    down_s::GgufQuantSlice;
    cpu::Vector{Bool}=Bool[],
)
    simd = q8k_simd_enabled()
    floatx = !_moe_host_batchable(gate_s, up_s, down_s, size(X, 2), gate_s.ne1)
    XT = _moe_prefill_act(floatx, simd, gate_s.ggml_type, up_s.ggml_type)
    HT = _moe_prefill_act(floatx, simd, down_s.ggml_type)
    s = _moe_prefill_scratch(size(X, 2), gate_s.ne1, size(X, 1), size(experts, 1), n_exp, XT, HT)
    return _moe_prefill_run!(s, Y, X, experts, weights, live, n_exp, gate_s, up_s, 0, down_s, _cpu_silu, cpu)
end

"""
    _moe_host_prefill_f32!(Y, X, experts, weights, live, n_exp, gate_s, up_s, down_s; cpu=Bool[]) -> Y

Float32-activation twin of `_moe_host_prefill!`: decodes every weight row to
Float32 and dots against unquantized `X` and `SwiGLU` activations, avoiding
Q8_K rounding discontinuities on hot-expert misses across all quant types.
"""
function _moe_host_prefill_f32!(
    Y::Matrix{Float32},
    X::Matrix{Float32},
    experts::Matrix{Int},
    weights::Matrix{Float32},
    live::Vector{Bool},
    n_exp::Int,
    gate_s::GgufQuantSlice,
    up_s::GgufQuantSlice,
    down_s::GgufQuantSlice;
    cpu::Vector{Bool}=Bool[],
)
    s = _moe_prefill_scratch(
        size(X, 2), gate_s.ne1, size(X, 1), size(experts, 1), n_exp,
        Vector{Float32}, Vector{Float32},
    )
    return _moe_prefill_run!(s, Y, X, experts, weights, live, n_exp, gate_s, up_s, 0, down_s, _cpu_silu, cpu)
end

function _q4x_moe_f32!(
    y::Matrix{Float32},
    x::Matrix{Float32},
    router,
    gate_s::GgufQuantSlice,
    up_s::GgufQuantSlice,
    down_s::GgufQuantSlice,
    n_used::Int,
)
    seq, h = size(x)
    n_exp = size(router, 1)
    fill!(y, 0.0f0)
    experts = Matrix{Int}(undef, n_used, seq)
    wts = Matrix{Float32}(undef, n_used, seq)
    live = fill(false, seq)
    if seq == 1
        logits = Vector{Float32}(undef, n_exp)
        order = Vector{Int}(undef, n_exp)
        live[1] = _moe_route_token!(experts, wts, 1, x, router, logits, order, n_used)
        live[1] || return y
        xf = Float32[x[1, i] for i in 1:h]
        yrow = zeros(Float32, h)
        _moe_host_experts_f32!(
            yrow, xf, view(experts, :, 1), view(wts, :, 1), n_used, gate_s, up_s, down_s,
        )
        @inbounds for i in 1:h
            y[1, i] = yrow[i]
        end
        return y
    end
    _moe_route_tokens!(experts, wts, live, x, router, n_used, Float32)
    return _moe_host_prefill_f32!(y, x, experts, wts, live, n_exp, gate_s, up_s, down_s)
end

# The grouped pass over one batch of tokens, with `s` already sized for it:
# quantize X, group pairs by expert, gate/up rows, act(gate) * up, down rows,
# then each token's weighted sum in k order.
function _moe_prefill_run!(
    s::MoePrefillScratch,
    Y::AbstractMatrix{Float32},
    X::AbstractMatrix{Float32},
    experts::AbstractMatrix{Int},
    weights::AbstractMatrix{Float32},
    live::Vector{Bool},
    n_exp::Int,
    gate_s::GgufQuantSlice,
    up_s::GgufQuantSlice,
    up_row0::Int,
    down_s::GgufQuantSlice,
    act,
    cpu::Vector{Bool},
)
    seq, h = size(X)
    n_used = size(experts, 1)
    ff = s.ff
    simd = q8k_simd_enabled()
    nt = Threads.nthreads()

    tnc = clamp(nt, 1, seq)
    xrow = [Vector{Float32}(undef, h) for _ in 1:tnc]
    _run_row_chunks!(_MoePrefillQuantX(X, xrow, s.xq, live, seq, tnc), tnc, seq * h)

    _moe_prefill_group!(s, experts, live, seq, n_used, n_exp, cpu)
    np = s.start[n_exp+1] - 1
    if np > 0
        # Float activations always take the tiled float kernel over the
        # expert's packed columns.
        xf = eltype(s.xg) === Vector{Float32}
        hf = eltype(s.hg) === Vector{Float32}
        multi = _prefill_multi_enabled()
        cnc = _MOE_CHUNKS_PER_THREAD * nt
        (multi || xf || hf) && _moe_prefill_bufs!(
            s, cnc, _MOE_FLOAT_ROWS * maximum(s.cnt),
            xf || hf ? _MOE_FLOAT_ROWS * max(h, ff) : 0)
        packed =
            !xf && multi && _moe_prefill_dt(gate_s.ggml_type, simd) &&
            _moe_prefill_dt(up_s.ggml_type, simd)
        (packed || xf) && _moe_prefill_pack!(s, s.xg, n_exp)
        tot = _moe_prefill_cost!(s, 2ff)
        nc = clamp(cnc, 1, tot)
        _run_row_chunks!(
            _MoePrefillGateUp(s, gate_s, up_s, up_row0, nc, simd, multi, packed, xf), nc, tot * h)
        snc = clamp(nt, 1, np)
        _run_row_chunks!(_MoePrefillGlu(s, act, np, snc), snc, np * ff)
        packed = !hf && multi && _moe_prefill_dt(down_s.ggml_type, simd)
        (packed || hf) && _moe_prefill_pack!(s, s.hg, n_exp)
        tot = _moe_prefill_cost!(s, h)
        nc = clamp(cnc, 1, tot)
        _run_row_chunks!(_MoePrefillDown(s, down_s, nc, simd, multi, packed, hf), nc, tot * ff)
    end
    _moe_prefill_bufs!(s, tnc, h * _MOE_COMBINE_TILE)
    _run_row_chunks!(
        _MoePrefillCombine(s, Y, experts, weights, cpu, live, seq, n_used, tnc),
        tnc,
        seq * h,
    )
    return Y
end
