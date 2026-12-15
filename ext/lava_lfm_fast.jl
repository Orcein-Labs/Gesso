# Fast Lava-captured runner for LFM2.5 / LFM3 hybrid (shortconv + GQA/SWA + sandwich_norm).
#
# All intermediate activations use (dim, T) ["NT"] column-major layout so every
# kernel (GEMV, RMSNorm, ShortConv, QKNorm+RoPE+KV, Attention, Argmax) runs
# 100% coalesced across threads with zero host allocations and zero transposes.
# Runs inside Lava.capture/replay! with BAR-mapped ctrl_buf for positions/tokens/argmax.

const _LFM_FAST_MAX_T = 16
const _LFM_FAST_CTRL_POS = 1      # 0-based position of token 1
const _LFM_FAST_CTRL_BASE = 2     # 1-based KV cache row of token 1
const _LFM_FAST_CTRL_IN = 3       # 3..18: 0-based input token IDs (1..16)
const _LFM_FAST_CTRL_OUT = 19     # 19..34: 0-based output argmax token IDs (1..16)
const _LFM_FAST_CTRL_STATS = 35   # 35..130: 6 Int32s (24 B) per token: arg1, v1, arg2, v2, ent, nonfin
const _LFM_FAST_STATS_STRIDE = 6
const _LFM_FAST_CTRL_LEN = 160
const _LFM_FAST_ATTN_SPLITS = 8
const _LFM_FAST_ARGMAX_CHUNKS = 256

# ---------------------------------------------------------------------------
# 1. Coalesced (dim, T) Norm + Sandwich Post-Norm + Residual Add Kernels
# ---------------------------------------------------------------------------

@inline function _lfm_wg_inv_rms(ss::Float32, dim::Int, eps::Float32, wid::Int, lane::Int, sbuf)
    ws = Lava.subgroup_add(ss)
    if lane == 0
        @inbounds sbuf[wid + 1] = ws
    end
    @synchronize()

    if wid == 0
        v = lane < 8 ? (@inbounds sbuf[lane + 1]) : 0.0f0
        tot = Lava.subgroup_add(v)
        if lane == 0
            @inbounds sbuf[1] = 1.0f0 / sqrt(tot / Float32(dim) + eps)
        end
    end
    @synchronize()
    return @inbounds sbuf[1]
end

@kernel cpu=false function _lfm_rmsnorm_nt_kernel!(
    dst_nt,
    @Const(src_nt),
    @Const(scale),
    dim::Int,
    T::Int,
    eps::Float32,
)
    tl = @index(Local, Linear)
    t = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    sbuf = @localmem Float32 (8,)

    base = (t - 1) * dim
    ss = 0.0f0
    c = tl
    @inbounds while c <= dim
        v = src_nt[base + c]
        ss += v * v
        c += 256
    end
    inv = _lfm_wg_inv_rms(ss, dim, eps, wid, lane, sbuf)
    c = tl
    @inbounds while c <= dim
        idx = base + c
        dst_nt[idx] = src_nt[idx] * inv * scale[c]
        c += 256
    end
end

@kernel cpu=false function _lfm_post_norm_add_nt_kernel!(
    h_nt,
    @Const(sub_nt),
    @Const(scale),
    dim::Int,
    T::Int,
    eps::Float32,
)
    tl = @index(Local, Linear)
    t = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    sbuf = @localmem Float32 (8,)

    base = (t - 1) * dim
    ss = 0.0f0
    c = tl
    @inbounds while c <= dim
        v = sub_nt[base + c]
        ss += v * v
        c += 256
    end
    inv = _lfm_wg_inv_rms(ss, dim, eps, wid, lane, sbuf)
    c = tl
    @inbounds while c <= dim
        idx = base + c
        h_nt[idx] = h_nt[idx] + sub_nt[idx] * inv * scale[c]
        c += 256
    end
end

@kernel cpu=false function _lfm_add_rmsnorm_nt_kernel!(
    normed_nt,
    h_nt,
    @Const(sub_nt),
    @Const(scale),
    dim::Int,
    T::Int,
    eps::Float32,
)
    tl = @index(Local, Linear)
    t = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    sbuf = @localmem Float32 (8,)

    base = (t - 1) * dim
    ss = 0.0f0
    c = tl
    @inbounds while c <= dim
        idx = base + c
        v = h_nt[idx] + sub_nt[idx]
        h_nt[idx] = v
        ss += v * v
        c += 256
    end
    inv = _lfm_wg_inv_rms(ss, dim, eps, wid, lane, sbuf)
    c = tl
    @inbounds while c <= dim
        idx = base + c
        normed_nt[idx] = h_nt[idx] * inv * scale[c]
        c += 256
    end
end

@kernel cpu=false function _lfm_add_rmsnorm_inplace_nt_kernel!(
    h_nt,
    @Const(sub_nt),
    @Const(scale),
    dim::Int,
    T::Int,
    eps::Float32,
)
    tl = @index(Local, Linear)
    t = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    sbuf = @localmem Float32 (8,)

    base = (t - 1) * dim
    ss = 0.0f0
    c = tl
    @inbounds while c <= dim
        idx = base + c
        v = h_nt[idx] + sub_nt[idx]
        h_nt[idx] = v
        ss += v * v
        c += 256
    end
    inv = _lfm_wg_inv_rms(ss, dim, eps, wid, lane, sbuf)
    c = tl
    @inbounds while c <= dim
        idx = base + c
        h_nt[idx] = h_nt[idx] * inv * scale[c]
        c += 256
    end
end

@kernel cpu=false function _lfm_add_nt_kernel!(h_nt, @Const(sub_nt), total::Int)
    idx = @index(Global, Linear)
    if idx <= total
        @inbounds h_nt[idx] = h_nt[idx] + sub_nt[idx]
    end
end

# ---------------------------------------------------------------------------
# 2. Register-Hoisted Coalesced ShortConv + Snapshot + Rollback Kernels
# ---------------------------------------------------------------------------

@kernel cpu=false function _lfm_shortconv_mix_snap_nt_kernel!(
    mixed_nt,
    @Const(bcx_nt),
    @Const(w),
    hist,
    hist_snap,
    dim::Int,
    T::Int,
    width::Int,
    save_snap::Bool,
)
    c = @index(Global, Linear)
    c <= dim || return
    stride = 3 * dim
    @inbounds if width == 7
        h1 = hist[c, 1]; h2 = hist[c, 2]; h3 = hist[c, 3]
        h4 = hist[c, 4]; h5 = hist[c, 5]; h6 = hist[c, 6]
        if save_snap
            hist_snap[c, 1] = h1; hist_snap[c, 2] = h2; hist_snap[c, 3] = h3
            hist_snap[c, 4] = h4; hist_snap[c, 5] = h5; hist_snap[c, 6] = h6
        end
        w1 = w[c, 1]; w2 = w[c, 2]; w3 = w[c, 3]; w4 = w[c, 4]
        w5 = w[c, 5]; w6 = w[c, 6]; w7 = w[c, 7]
        for t in 1:T
            off = (t - 1) * stride
            bx = bcx_nt[off + c] * bcx_nt[off + 2 * dim + c]
            y = h1 * w1 + h2 * w2 + h3 * w3 + h4 * w4 + h5 * w5 + h6 * w6 + bx * w7
            mixed_nt[(t - 1) * dim + c] = bcx_nt[off + dim + c] * y
            h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = bx
        end
        hist[c, 1] = h1; hist[c, 2] = h2; hist[c, 3] = h3
        hist[c, 4] = h4; hist[c, 5] = h5; hist[c, 6] = h6
    elseif width == 3
        h1 = hist[c, 1]; h2 = hist[c, 2]
        if save_snap
            hist_snap[c, 1] = h1; hist_snap[c, 2] = h2
        end
        w1 = w[c, 1]; w2 = w[c, 2]; w3 = w[c, 3]
        for t in 1:T
            off = (t - 1) * stride
            bx = bcx_nt[off + c] * bcx_nt[off + 2 * dim + c]
            y = h1 * w1 + h2 * w2 + bx * w3
            mixed_nt[(t - 1) * dim + c] = bcx_nt[off + dim + c] * y
            h1 = h2; h2 = bx
        end
        hist[c, 1] = h1; hist[c, 2] = h2
    else
        if save_snap
            for p in 1:(width - 1)
                hist_snap[c, p] = hist[c, p]
            end
        end
        for t in 1:T
            off = (t - 1) * stride
            bx = bcx_nt[off + c] * bcx_nt[off + 2 * dim + c]
            y = 0.0f0
            for p in 1:(width - 1)
                y += hist[c, p] * w[c, p]
            end
            y += bx * w[c, width]
            mixed_nt[(t - 1) * dim + c] = bcx_nt[off + dim + c] * y
            for p in 1:(width - 2)
                hist[c, p] = hist[c, p + 1]
            end
            hist[c, width - 1] = bx
        end
    end
end

@kernel cpu=false function _lfm_shortconv_rollback_nt_kernel!(
    hist,
    @Const(hist_snap),
    @Const(bcx_nt),
    dim::Int,
    m::Int,
    width::Int,
)
    c = @index(Global, Linear)
    c <= dim || return
    stride = 3 * dim
    @inbounds if width == 7
        h1 = hist_snap[c, 1]; h2 = hist_snap[c, 2]; h3 = hist_snap[c, 3]
        h4 = hist_snap[c, 4]; h5 = hist_snap[c, 5]; h6 = hist_snap[c, 6]
        for t in 1:m
            off = (t - 1) * stride
            bx = bcx_nt[off + c] * bcx_nt[off + 2 * dim + c]
            h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = bx
        end
        hist[c, 1] = h1; hist[c, 2] = h2; hist[c, 3] = h3
        hist[c, 4] = h4; hist[c, 5] = h5; hist[c, 6] = h6
    elseif width == 3
        h1 = hist_snap[c, 1]; h2 = hist_snap[c, 2]
        for t in 1:m
            off = (t - 1) * stride
            bx = bcx_nt[off + c] * bcx_nt[off + 2 * dim + c]
            h1 = h2; h2 = bx
        end
        hist[c, 1] = h1; hist[c, 2] = h2
    else
        for p in 1:(width - 1)
            hist[c, p] = hist_snap[c, p]
        end
        for t in 1:m
            off = (t - 1) * stride
            bx = bcx_nt[off + c] * bcx_nt[off + 2 * dim + c]
            for p in 1:(width - 2)
                hist[c, p] = hist[c, p + 1]
            end
            hist[c, width - 1] = bx
        end
    end
end

# ---------------------------------------------------------------------------
# 3. Dense Float32 Warp GEMV (for F32 weights like attn_head_gate)
# ---------------------------------------------------------------------------

# Wt has shape (ne0, nrows) column-major so reads across e are coalesced.
@kernel cpu=false function _lfm_f32_gemv_nt_kernel!(
    Y_nt,
    @Const(Wt),
    @Const(X_nt),
    ne0::Int,
    nrows::Int,
    ::Val{T},
) where {T}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    r = (g - 1) * _LQF_WARPS + wid + 1
    valid = r <= nrows

    acc = ntuple(_ -> 0.0f0, Val(T))
    if valid
        wbase = (r - 1) * ne0
        e = lane
        @inbounds while e < ne0
            w = Wt[wbase + e + 1]
            acc = _lqf_acc_1(acc, X_nt, e, w, ne0, Val(T))
            e += 32
        end
    end
    _lfm_store_nt!(Y_nt, acc, r, lane, valid, nrows, Val(T))
end

@inline function _lqf_acc_1(acc::NTuple{1, Float32}, X_nt, e::Int, w::Float32, ne0::Int, ::Val{1})
    @inbounds return (acc[1] + w * X_nt[e + 1],)
end
@inline function _lqf_acc_1(acc::NTuple{4, Float32}, X_nt, e::Int, w::Float32, ne0::Int, ::Val{4})
    i = e + 1
    @inbounds return (
        acc[1] + w * X_nt[i],
        acc[2] + w * X_nt[i + ne0],
        acc[3] + w * X_nt[i + 2 * ne0],
        acc[4] + w * X_nt[i + 3 * ne0],
    )
end
@inline function _lqf_acc_1(acc::NTuple{8, Float32}, X_nt, e::Int, w::Float32, ne0::Int, ::Val{8})
    i = e + 1
    @inbounds return (
        acc[1] + w * X_nt[i],
        acc[2] + w * X_nt[i + ne0],
        acc[3] + w * X_nt[i + 2 * ne0],
        acc[4] + w * X_nt[i + 3 * ne0],
        acc[5] + w * X_nt[i + 4 * ne0],
        acc[6] + w * X_nt[i + 5 * ne0],
        acc[7] + w * X_nt[i + 6 * ne0],
        acc[8] + w * X_nt[i + 7 * ne0],
    )
end
@inline function _lqf_acc_1(acc::NTuple{16, Float32}, X_nt, e::Int, w::Float32, ne0::Int, ::Val{16})
    i = e + 1
    @inbounds return (
        acc[1] + w * X_nt[i],
        acc[2] + w * X_nt[i + ne0],
        acc[3] + w * X_nt[i + 2 * ne0],
        acc[4] + w * X_nt[i + 3 * ne0],
        acc[5] + w * X_nt[i + 4 * ne0],
        acc[6] + w * X_nt[i + 5 * ne0],
        acc[7] + w * X_nt[i + 6 * ne0],
        acc[8] + w * X_nt[i + 7 * ne0],
        acc[9] + w * X_nt[i + 8 * ne0],
        acc[10] + w * X_nt[i + 9 * ne0],
        acc[11] + w * X_nt[i + 10 * ne0],
        acc[12] + w * X_nt[i + 11 * ne0],
        acc[13] + w * X_nt[i + 12 * ne0],
        acc[14] + w * X_nt[i + 13 * ne0],
        acc[15] + w * X_nt[i + 14 * ne0],
        acc[16] + w * X_nt[i + 15 * ne0],
    )
end

@inline function _lfm_store_nt!(Y_nt, acc::NTuple{1, Float32}, r::Int, lane::Int, valid::Bool, nrows::Int, ::Val{1})
    r1 = Lava.subgroup_add(acc[1])
    if valid && lane == 0; @inbounds Y_nt[r] = r1; end
end
@inline function _lfm_store_nt!(Y_nt, acc::NTuple{4, Float32}, r::Int, lane::Int, valid::Bool, nrows::Int, ::Val{4})
    r1 = Lava.subgroup_add(acc[1]); r2 = Lava.subgroup_add(acc[2])
    r3 = Lava.subgroup_add(acc[3]); r4 = Lava.subgroup_add(acc[4])
    if valid && lane == 0
        @inbounds begin Y_nt[r] = r1; Y_nt[r + nrows] = r2; Y_nt[r + 2 * nrows] = r3; Y_nt[r + 3 * nrows] = r4; end
    end
end
@inline function _lfm_store_nt!(Y_nt, acc::NTuple{8, Float32}, r::Int, lane::Int, valid::Bool, nrows::Int, ::Val{8})
    r1 = Lava.subgroup_add(acc[1]); r2 = Lava.subgroup_add(acc[2])
    r3 = Lava.subgroup_add(acc[3]); r4 = Lava.subgroup_add(acc[4])
    r5 = Lava.subgroup_add(acc[5]); r6 = Lava.subgroup_add(acc[6])
    r7 = Lava.subgroup_add(acc[7]); r8 = Lava.subgroup_add(acc[8])
    if valid && lane == 0
        @inbounds begin
            Y_nt[r] = r1; Y_nt[r + nrows] = r2; Y_nt[r + 2 * nrows] = r3; Y_nt[r + 3 * nrows] = r4
            Y_nt[r + 4 * nrows] = r5; Y_nt[r + 5 * nrows] = r6; Y_nt[r + 6 * nrows] = r7; Y_nt[r + 7 * nrows] = r8
        end
    end
end
@inline function _lfm_store_nt!(Y_nt, acc::NTuple{16, Float32}, r::Int, lane::Int, valid::Bool, nrows::Int, ::Val{16})
    r1 = Lava.subgroup_add(acc[1]); r2 = Lava.subgroup_add(acc[2])
    r3 = Lava.subgroup_add(acc[3]); r4 = Lava.subgroup_add(acc[4])
    r5 = Lava.subgroup_add(acc[5]); r6 = Lava.subgroup_add(acc[6])
    r7 = Lava.subgroup_add(acc[7]); r8 = Lava.subgroup_add(acc[8])
    r9 = Lava.subgroup_add(acc[9]); r10 = Lava.subgroup_add(acc[10])
    r11 = Lava.subgroup_add(acc[11]); r12 = Lava.subgroup_add(acc[12])
    r13 = Lava.subgroup_add(acc[13]); r14 = Lava.subgroup_add(acc[14])
    r15 = Lava.subgroup_add(acc[15]); r16 = Lava.subgroup_add(acc[16])
    if valid && lane == 0
        @inbounds begin
            Y_nt[r] = r1; Y_nt[r + nrows] = r2; Y_nt[r + 2 * nrows] = r3; Y_nt[r + 3 * nrows] = r4
            Y_nt[r + 4 * nrows] = r5; Y_nt[r + 5 * nrows] = r6; Y_nt[r + 6 * nrows] = r7; Y_nt[r + 7 * nrows] = r8
            Y_nt[r + 8 * nrows] = r9; Y_nt[r + 9 * nrows] = r10; Y_nt[r + 10 * nrows] = r11; Y_nt[r + 11 * nrows] = r12
            Y_nt[r + 12 * nrows] = r13; Y_nt[r + 13 * nrows] = r14; Y_nt[r + 14 * nrows] = r15; Y_nt[r + 15 * nrows] = r16
        end
    end
end

# ---------------------------------------------------------------------------
# 4. Fused Q/K RMSNorm + Precomputed Device RoPE + Coalesced KV Cache Append
# ---------------------------------------------------------------------------

# q_nt is (d_head * n_heads, T), k_nt/v_nt are (d_head * n_kv_heads, T).
# kc, vc are (d_head, n_kv_heads, max_ctx) for 100% coalesced head reads.
@kernel cpu=false function _lfm_qknorm_rope_kv_nt_kernel!(
    q_nt,
    @Const(k_nt),
    @Const(v_nt),
    kc,
    vc,
    @Const(q_norm),
    @Const(k_norm),
    @Const(cos_tbl),
    @Const(sin_tbl),
    @Const(ctrl_buf),
    n_heads::Int,
    n_kv_heads::Int,
    d_head::Int,
    eps::Float32,
    interleaved::Bool,
    rd::Int,
    has_qnorm::Bool,
    has_knorm::Bool,
)
    tl = @index(Local, Linear) # 1..64 (2 warps)
    g = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    sbuf = @localmem Float32 (512,)
    sred = @localmem Float32 (4,)

    nh_tot = n_heads + n_kv_heads
    t = (g - 1) ÷ nh_tot + 1
    hid = (g - 1) % nh_tot + 1

    pos0 = Int(@inbounds ctrl_buf[_LFM_FAST_CTRL_POS]) + t - 1
    row1 = Int(@inbounds ctrl_buf[_LFM_FAST_CTRL_BASE]) + t - 1
    half = rd >> 1

    if hid <= n_heads
        # Q head `hid`
        h = hid
        qbase = ((t - 1) * n_heads + (h - 1)) * d_head
        ss = 0.0f0
        j = tl
        @inbounds while j <= d_head
            v = q_nt[qbase + j]
            sbuf[j] = v
            ss += v * v
            j += 64
        end
        if has_qnorm
            ws = Lava.subgroup_add(ss)
            if lane == 0; @inbounds sred[wid + 1] = ws; end
            @synchronize()
            if wid == 0
                v = lane < 2 ? (@inbounds sred[lane + 1]) : 0.0f0
                tot = Lava.subgroup_add(v)
                if lane == 0
                    @inbounds sred[1] = 1.0f0 / sqrt(tot / Float32(d_head) + eps)
                end
            end
            @synchronize()
            inv = @inbounds sred[1]
            j = tl
            @inbounds while j <= d_head
                sbuf[j] = sbuf[j] * inv * q_norm[j]
                j += 64
            end
        end
        @synchronize()

        i = tl
        @inbounds while i <= half
            c = cos_tbl[i, pos0 + 1]
            s = sin_tbl[i, pos0 + 1]
            a = interleaved ? (2 * i - 1) : i
            b = interleaved ? (2 * i) : (i + half)
            x1 = sbuf[a]; x2 = sbuf[b]
            sbuf[a] = x1 * c - x2 * s
            sbuf[b] = x1 * s + x2 * c
            i += 64
        end
        @synchronize()

        j = tl
        @inbounds while j <= d_head
            q_nt[qbase + j] = sbuf[j]
            j += 64
        end
    else
        # KV head `hk`
        hk = hid - n_heads
        kbase = ((t - 1) * n_kv_heads + (hk - 1)) * d_head
        ss = 0.0f0
        j = tl
        @inbounds while j <= d_head
            v = k_nt[kbase + j]
            sbuf[j] = v
            ss += v * v
            j += 64
        end
        if has_knorm
            ws = Lava.subgroup_add(ss)
            if lane == 0; @inbounds sred[wid + 1] = ws; end
            @synchronize()
            if wid == 0
                v = lane < 2 ? (@inbounds sred[lane + 1]) : 0.0f0
                tot = Lava.subgroup_add(v)
                if lane == 0
                    @inbounds sred[1] = 1.0f0 / sqrt(tot / Float32(d_head) + eps)
                end
            end
            @synchronize()
            inv = @inbounds sred[1]
            j = tl
            @inbounds while j <= d_head
                sbuf[j] = sbuf[j] * inv * k_norm[j]
                j += 64
            end
        end
        @synchronize()

        i = tl
        @inbounds while i <= half
            c = cos_tbl[i, pos0 + 1]
            s = sin_tbl[i, pos0 + 1]
            a = interleaved ? (2 * i - 1) : i
            b = interleaved ? (2 * i) : (i + half)
            x1 = sbuf[a]; x2 = sbuf[b]
            sbuf[a] = x1 * c - x2 * s
            sbuf[b] = x1 * s + x2 * c
            i += 64
        end
        @synchronize()

        j = tl
        @inbounds while j <= d_head
            kc[j, hk, row1] = Float16(sbuf[j])
            vc[j, hk, row1] = Float16(v_nt[kbase + j])
            j += 64
        end
    end
end

# ---------------------------------------------------------------------------
# 5. Coalesced Zero-Shmem Subgroup Attention for d_head=128 + Head-Gate Fusion
# ---------------------------------------------------------------------------

@kernel cpu=false function _lfm_attn_split_128_nt_kernel!(
    part,           # (nsplit, n_heads, T, 130): [1]=m, [2]=l, [3:130]=acc[1:128]
    @Const(q_nt),   # (128, n_heads, T)
    @Const(kc),     # (128, n_kv_heads, max_ctx)
    @Const(vc),     # (128, n_kv_heads, max_ctx)
    @Const(ctrl_buf),
    group::Int,
    window::Int,
    scale::Float32,
    n_heads::Int,
    nsplit::Int,
)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    wid = (tl - 1) >> 5 # 4 warps/wg? Or 1 warp/wg (`workgroupsize=(32,)`)! Here 4 warps = 4 (s, h, t) tasks!
    lane = (tl - 1) & 31
    idx_task = (g - 1) * 4 + wid + 1
    total_tasks = nsplit * n_heads * size(part, 3)
    idx_task <= total_tasks || return

    s = (idx_task - 1) % nsplit + 1
    ht = (idx_task - 1) ÷ nsplit
    h = ht % n_heads + 1
    t = ht ÷ n_heads + 1
    hk = (h - 1) ÷ group + 1

    base = Int(@inbounds ctrl_buf[_LFM_FAST_CTRL_BASE])
    K_t = base + t - 1
    k_lo = (window > 0 && window < K_t) ? (K_t - window) : 0

    @inbounds begin
        q0 = q_nt[lane + 1, h, t]
        q1 = q_nt[lane + 33, h, t]
        q2 = q_nt[lane + 65, h, t]
        q3 = q_nt[lane + 97, h, t]
    end

    a0 = 0.0f0; a1 = 0.0f0; a2 = 0.0f0; a3 = 0.0f0
    m = -Inf32
    l = 0.0f0

    u = k_lo + s
    @inbounds while u <= K_t
        k0 = Float32(kc[lane + 1, hk, u])
        k1 = Float32(kc[lane + 33, hk, u])
        k2 = Float32(kc[lane + 65, hk, u])
        k3 = Float32(kc[lane + 97, hk, u])
        dot = Lava.subgroup_add(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * scale

        m_new = max(m, dot)
        alpha = exp(m - m_new)
        p = exp(dot - m_new)
        l = l * alpha + p
        m = m_new

        v0 = Float32(vc[lane + 1, hk, u])
        v1 = Float32(vc[lane + 33, hk, u])
        v2 = Float32(vc[lane + 65, hk, u])
        v3 = Float32(vc[lane + 97, hk, u])
        a0 = a0 * alpha + p * v0
        a1 = a1 * alpha + p * v1
        a2 = a2 * alpha + p * v2
        a3 = a3 * alpha + p * v3
        u += nsplit
    end

    @inbounds begin
        part[s, h, t, 2 + lane + 1] = a0
        part[s, h, t, 2 + lane + 33] = a1
        part[s, h, t, 2 + lane + 65] = a2
        part[s, h, t, 2 + lane + 97] = a3
        if lane == 0
            part[s, h, t, 1] = m
            part[s, h, t, 2] = l
        end
    end
end

@kernel cpu=false function _lfm_attn_combine_128_nt_kernel!(
    a_nt,           # (128, n_heads, T)
    @Const(part),   # (nsplit, n_heads, T, 130)
    @Const(gh_nt),  # (n_heads, T) or dummy
    n_heads::Int,
    nsplit::Int,
    T::Int,
    has_gh::Bool,
)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    ht = (g - 1) * 4 + wid + 1
    ht <= n_heads * T || return

    h = (ht - 1) % n_heads + 1
    t = (ht - 1) ÷ n_heads + 1

    M = -Inf32
    @inbounds for s in 1:nsplit
        M = max(M, part[s, h, t, 1])
    end
    L = 0.0f0
    @inbounds for s in 1:nsplit
        L += exp(part[s, h, t, 1] - M) * part[s, h, t, 2]
    end
    inv = 1.0f0 / L
    if has_gh
        gh = @inbounds gh_nt[h, t]
        inv *= 1.0f0 / (1.0f0 + exp(-gh))
    end

    num0 = 0.0f0; num1 = 0.0f0; num2 = 0.0f0; num3 = 0.0f0
    @inbounds for s in 1:nsplit
        w = exp(part[s, h, t, 1] - M)
        num0 += w * part[s, h, t, 2 + lane + 1]
        num1 += w * part[s, h, t, 2 + lane + 33]
        num2 += w * part[s, h, t, 2 + lane + 65]
        num3 += w * part[s, h, t, 2 + lane + 97]
    end
    @inbounds begin
        a_nt[lane + 1, h, t] = num0 * inv
        a_nt[lane + 33, h, t] = num1 * inv
        a_nt[lane + 65, h, t] = num2 * inv
        a_nt[lane + 97, h, t] = num3 * inv
    end
end

# ---------------------------------------------------------------------------
# 6. Coalesced Two-Stage Device Argmax -> BAR ctrl_buf
# ---------------------------------------------------------------------------

@inline function _lfm_sub_stats_reduce(
    b1v::Float32, b1i::Int32, b2v::Float32, b2i::Int32,
    m_loc::Float32, l_loc::Float32, u_loc::Float32, nf::Int32,
)
    w1v = Lava.subgroup_max(b1v)
    w1i = Lava.subgroup_min(b1v == w1v ? b1i : typemax(Int32))
    c2v = (b1i == w1i) ? b2v : b1v
    c2i = (b1i == w1i) ? b2i : b1i
    w2v = Lava.subgroup_max(c2v)
    w2i = Lava.subgroup_min(c2v == w2v ? c2i : typemax(Int32))
    mw = Lava.subgroup_max(m_loc)
    l_adj = 0.0f0
    u_adj = 0.0f0
    if l_loc > 0.0f0
        dm = m_loc - mw
        a = exp(dm)
        l_adj = l_loc * a
        u_adj = a * (u_loc + dm * l_loc)
    end
    lw = Lava.subgroup_add(l_adj)
    uw = Lava.subgroup_add(u_adj)
    nfw = Lava.subgroup_or(nf)
    return (w1v, w1i, w2v, w2i, mw, lw, uw, nfw)
end

@kernel cpu=false function _lfm_argmax_stage1_kernel!(
    part_val,          # (5, nchunks, T): [v1, v2, m, l, u]
    part_idx,          # (3, nchunks, T): [i1, i2, nonfinite]
    @Const(logits_nt), # (V, T)
    V::Int,
    nchunks::Int,
)
    tl = @index(Local, Linear) # 1..256
    g = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    sf = @localmem Float32 (40,) # 8 warps * 5 floats
    si = @localmem Int32 (24,)   # 8 warps * 3 ints

    ch = (g - 1) % nchunks + 1
    t = (g - 1) ÷ nchunks + 1
    vbase = (t - 1) * V

    b1v = -Inf32
    b1i = typemax(Int32)
    b2v = -Inf32
    b2i = typemax(Int32)
    m_loc = -Inf32
    l_loc = 0.0f0
    u_loc = 0.0f0
    nf = Int32(0)

    i = (ch - 1) * 256 + tl
    stride = nchunks * 256
    @inbounds while i <= V
        val = logits_nt[vbase + i]
        bits = reinterpret(UInt32, val)
        if (bits & UInt32(0x7f800000)) == UInt32(0x7f800000)
            nf = Int32(1)
        else
            ii = Int32(i)
            if val > b1v
                b2v = b1v; b2i = b1i
                b1v = val; b1i = ii
            elseif val > b2v
                b2v = val; b2i = ii
            end
            if val > m_loc
                if l_loc > 0.0f0
                    dm = m_loc - val
                    alpha = exp(dm)
                    u_loc = alpha * u_loc + dm * alpha * l_loc
                    l_loc = l_loc * alpha + 1.0f0
                else
                    l_loc = 1.0f0
                    u_loc = 0.0f0
                end
                m_loc = val
            else
                d = val - m_loc
                p = exp(d)
                l_loc += p
                u_loc += d * p
            end
        end
        i += stride
    end

    b1v, b1i, b2v, b2i, m_loc, l_loc, u_loc, nf = _lfm_sub_stats_reduce(
        b1v, b1i, b2v, b2i, m_loc, l_loc, u_loc, nf,
    )
    if lane == 0
        fb = wid * 5
        ib = wid * 3
        @inbounds begin
            sf[fb + 1] = b1v; sf[fb + 2] = b2v; sf[fb + 3] = m_loc; sf[fb + 4] = l_loc; sf[fb + 5] = u_loc
            si[ib + 1] = b1i; si[ib + 2] = b2i; si[ib + 3] = nf
        end
    end
    @synchronize()

    if wid == 0
        ok = lane < 8
        fb = lane * 5
        ib = lane * 3
        b1v = ok ? (@inbounds sf[fb + 1]) : -Inf32
        b2v = ok ? (@inbounds sf[fb + 2]) : -Inf32
        m_loc = ok ? (@inbounds sf[fb + 3]) : -Inf32
        l_loc = ok ? (@inbounds sf[fb + 4]) : 0.0f0
        u_loc = ok ? (@inbounds sf[fb + 5]) : 0.0f0
        b1i = ok ? (@inbounds si[ib + 1]) : typemax(Int32)
        b2i = ok ? (@inbounds si[ib + 2]) : typemax(Int32)
        nf = ok ? (@inbounds si[ib + 3]) : Int32(0)

        b1v, b1i, b2v, b2i, m_loc, l_loc, u_loc, nf = _lfm_sub_stats_reduce(
            b1v, b1i, b2v, b2i, m_loc, l_loc, u_loc, nf,
        )
        if lane == 0
            @inbounds begin
                part_val[1, ch, t] = b1v
                part_val[2, ch, t] = b2v
                part_val[3, ch, t] = m_loc
                part_val[4, ch, t] = l_loc
                part_val[5, ch, t] = u_loc
                part_idx[1, ch, t] = b1i
                part_idx[2, ch, t] = b2i
                part_idx[3, ch, t] = nf
            end
        end
    end
end

@kernel cpu=false function _lfm_argmax_stage2_kernel!(
    ctrl_buf,
    @Const(part_val),
    @Const(part_idx),
    nchunks::Int,
    out_off::Int,
    stats_off::Int,
)
    tl = @index(Local, Linear) # 1..256
    t = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    sf = @localmem Float32 (40,)
    si = @localmem Int32 (24,)

    ok = tl <= nchunks
    @inbounds begin
        b1v = ok ? part_val[1, tl, t] : -Inf32
        b2v = ok ? part_val[2, tl, t] : -Inf32
        m_loc = ok ? part_val[3, tl, t] : -Inf32
        l_loc = ok ? part_val[4, tl, t] : 0.0f0
        u_loc = ok ? part_val[5, tl, t] : 0.0f0
        b1i = ok ? part_idx[1, tl, t] : typemax(Int32)
        b2i = ok ? part_idx[2, tl, t] : typemax(Int32)
        nf = ok ? part_idx[3, tl, t] : Int32(0)
    end

    b1v, b1i, b2v, b2i, m_loc, l_loc, u_loc, nf = _lfm_sub_stats_reduce(
        b1v, b1i, b2v, b2i, m_loc, l_loc, u_loc, nf,
    )
    if lane == 0
        fb = wid * 5
        ib = wid * 3
        @inbounds begin
            sf[fb + 1] = b1v; sf[fb + 2] = b2v; sf[fb + 3] = m_loc; sf[fb + 4] = l_loc; sf[fb + 5] = u_loc
            si[ib + 1] = b1i; si[ib + 2] = b2i; si[ib + 3] = nf
        end
    end
    @synchronize()

    if wid == 0
        w_ok = lane < 8
        fb = lane * 5
        ib = lane * 3
        b1v = w_ok ? (@inbounds sf[fb + 1]) : -Inf32
        b2v = w_ok ? (@inbounds sf[fb + 2]) : -Inf32
        m_loc = w_ok ? (@inbounds sf[fb + 3]) : -Inf32
        l_loc = w_ok ? (@inbounds sf[fb + 4]) : 0.0f0
        u_loc = w_ok ? (@inbounds sf[fb + 5]) : 0.0f0
        b1i = w_ok ? (@inbounds si[ib + 1]) : typemax(Int32)
        b2i = w_ok ? (@inbounds si[ib + 2]) : typemax(Int32)
        nf = w_ok ? (@inbounds si[ib + 3]) : Int32(0)

        b1v, b1i, b2v, b2i, m_loc, l_loc, u_loc, nf = _lfm_sub_stats_reduce(
            b1v, b1i, b2v, b2i, m_loc, l_loc, u_loc, nf,
        )
        if lane == 0
            ent = (nf == Int32(0) && l_loc > 0.0f0) ? max(0.0f0, log(l_loc) - u_loc / l_loc) : 0.0f0
            soff = stats_off + (t - 1) * _LFM_FAST_STATS_STRIDE
            @inbounds begin
                ctrl_buf[out_off + t] = b1i - Int32(1)
                ctrl_buf[soff + 1] = b1i - Int32(1)
                ctrl_buf[soff + 2] = reinterpret(Int32, b1v)
                ctrl_buf[soff + 3] = b2i - Int32(1)
                ctrl_buf[soff + 4] = reinterpret(Int32, b2v)
                ctrl_buf[soff + 5] = reinterpret(Int32, ent)
                ctrl_buf[soff + 6] = nf
            end
        end
    end
end

# ---------------------------------------------------------------------------
# 7. LavaLFMFastRunner Struct, Weight/RoPE Prep, Capture, Step & Verify API
# ---------------------------------------------------------------------------

mutable struct LavaLFMFastRunner{M, TN}
    model::M
    tensors::TN
    dim::Int
    ff_dim::Int
    n_heads::Int
    n_kv_heads::Int
    d_head::Int
    group::Int
    vocab::Int
    max_ctx::Int
    eps::Float32
    interleaved::Bool
    has_final_rms::Bool
    sandwich_norm::Bool
    n_layers::Int

    # Control BAR slab (`unified=true`) + CPU pointers
    ctrl_buf::Lava.LavaArray{Int32, 1}
    ctrl_ptr::Ptr{Int32}

    # Device KV cache: (d_head, n_kv_heads, max_ctx) Float16 per attention layer (or nothing)
    kc::Vector{Union{Nothing, Lava.LavaArray{Float16, 3}}}
    vc::Vector{Union{Nothing, Lava.LavaArray{Float16, 3}}}
    # ShortConv states + snapshots: (dim, width - 1) per conv layer (or nothing)
    hist::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}}
    hist_snap::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}}
    conv_bcx::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}} # T=16 max saved bcx for partial rollback
    conv_width::Vector{Int}

    # Device F32 copies of small norms/conv weights & pre-transposed head_gate
    attn_rms::Vector{Lava.LavaArray{Float32, 1}}
    ffn_rms::Vector{Lava.LavaArray{Float32, 1}}
    attn_post_rms::Vector{Union{Nothing, Lava.LavaArray{Float32, 1}}}
    ffn_post_rms::Vector{Union{Nothing, Lava.LavaArray{Float32, 1}}}
    q_norm::Vector{Union{Nothing, Lava.LavaArray{Float32, 1}}}
    k_norm::Vector{Union{Nothing, Lava.LavaArray{Float32, 1}}}
    wshort_conv::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}}
    wattn_head_gate_t::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}}
    final_rms::Union{Nothing, Lava.LavaArray{Float32, 1}}
    emb_quant::LavaBlockQuant

    # Precomputed RoPE cos/sin tables (half, max_ctx) per attention layer
    rope_cos::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}}
    rope_sin::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}}
    rope_rd::Vector{Int}
    attn_window::Vector{Int}

    # Scratch buffers sized for Tmax=16 (views used for T=1,4,8,16)
    h_buf::Lava.LavaArray{Float32, 1}
    normed_buf::Lava.LavaArray{Float32, 1}
    q_buf::Lava.LavaArray{Float32, 1}
    k_buf::Lava.LavaArray{Float32, 1}
    v_buf::Lava.LavaArray{Float32, 1}
    a_buf::Lava.LavaArray{Float32, 1}
    gh_buf::Lava.LavaArray{Float32, 1}
    sub_buf::Lava.LavaArray{Float32, 1}
    ffn_act_buf::Lava.LavaArray{Float32, 1}
    ffn_gate_buf::Lava.LavaArray{Float32, 1}
    ffn_up_buf::Lava.LavaArray{Float32, 1}
    mixed_buf::Lava.LavaArray{Float32, 1}
    logits_buf::Lava.LavaArray{Float32, 1}
    attn_part_buf::Lava.LavaArray{Float32, 4}
    argmax_val::Lava.LavaArray{Float32, 3}
    argmax_idx::Lava.LavaArray{Int32, 3}
    q81_q_buf::Lava.LavaArray{UInt32, 1}
    q81_ds_buf::Lava.LavaArray{Float32, 1}
    use_q81::Bool

    # Captured graphs keyed by (T, with_head::Bool)
    captures::Dict{Tuple{Int, Bool}, Lava.CapturedSequence}
    pos::Int
end

_lfm_dev_f32(x::Lava.LavaArray{Float32}) = x
_lfm_dev_f32(x::AbstractArray) = Lava.LavaArray(Float32.(x))
_lfm_dev_f32(x::Gesso.Inference.FrozenParameter) = _lfm_dev_f32(x.storage)

function _lfm_build_rope_tables(bt, spec, d_head::Int, max_ctx::Int)
    rl = haskey(bt, :rope_layer) ? bt.rope_layer : nothing
    rd = rl !== nothing ? (rl.rotary_dim == 0 ? d_head : Int(rl.rotary_dim)) :
         (spec.rope.rotary_dim == 0 ? d_head : Int(spec.rope.rotary_dim))
    inv_freq = if rl !== nothing && rl.inv_freq !== nothing
        Float64.(rl.inv_freq)
    else
        theta = rl !== nothing ? Float64(rl.theta) : Float64(spec.rope.theta)
        Float64[theta^(-2.0 * i / rd) for i in 0:(rd ÷ 2 - 1)]
    end
    half = rd ÷ 2
    C = Matrix{Float32}(undef, half, max_ctx)
    S = Matrix{Float32}(undef, half, max_ctx)
    @inbounds for p in 0:(max_ctx - 1)
        pf = Float64(p)
        for i in 1:half
            ang = pf * inv_freq[i]
            C[i, p + 1] = Float32(cos(ang))
            S[i, p + 1] = Float32(sin(ang))
        end
    end
    return Lava.LavaArray(C), Lava.LavaArray(S), rd
end

function LavaLFMFastRunner(model, tensors; max_ctx::Int=2048)
    spec = tensors.spec
    dim = model.embedding.dim
    ff_dim = model.blocks[1].ffn.hidden
    n_heads = model.blocks[1].attention.n_heads
    n_kv_heads = model.blocks[1].attention.n_kv_heads
    d_head = Int(spec.head_dim)
    d_head == 128 || error("LavaLFMFastRunner requires d_head == 128, got $d_head")
    group = n_heads ÷ n_kv_heads
    vocab = model.vocab_size
    eps = Float32(spec.rms_norm_eps)
    interleaved = Gesso.Inference._tensors_rope_interleaved(tensors)
    has_final_rms = haskey(tensors, :final_rms)
    sandwich_norm = :sandwich_norm in spec.features
    n_layers = length(tensors.blocks)

    ctrl_buf = Lava.LavaArray{Int32, 1}(undef, _LFM_FAST_CTRL_LEN; unified=true)
    ctrl_ptr = Ptr{Int32}(ctrl_buf.buf[].mapped_ptr + ctrl_buf.offset)
    ctrl_ptr != Ptr{Int32}(0) || error("LavaLFMFastRunner: BAR ctrl_buf not host-mapped")

    kc = Union{Nothing, Lava.LavaArray{Float16, 3}}[nothing for _ in 1:n_layers]
    vc = Union{Nothing, Lava.LavaArray{Float16, 3}}[nothing for _ in 1:n_layers]
    hist = Union{Nothing, Lava.LavaArray{Float32, 2}}[nothing for _ in 1:n_layers]
    hist_snap = Union{Nothing, Lava.LavaArray{Float32, 2}}[nothing for _ in 1:n_layers]
    conv_bcx = Union{Nothing, Lava.LavaArray{Float32, 2}}[nothing for _ in 1:n_layers]
    conv_width = zeros(Int, n_layers)

    attn_rms = Vector{Lava.LavaArray{Float32, 1}}(undef, n_layers)
    ffn_rms = Vector{Lava.LavaArray{Float32, 1}}(undef, n_layers)
    attn_post_rms = Union{Nothing, Lava.LavaArray{Float32, 1}}[nothing for _ in 1:n_layers]
    ffn_post_rms = Union{Nothing, Lava.LavaArray{Float32, 1}}[nothing for _ in 1:n_layers]
    q_norm = Union{Nothing, Lava.LavaArray{Float32, 1}}[nothing for _ in 1:n_layers]
    k_norm = Union{Nothing, Lava.LavaArray{Float32, 1}}[nothing for _ in 1:n_layers]
    wshort_conv = Union{Nothing, Lava.LavaArray{Float32, 2}}[nothing for _ in 1:n_layers]
    wattn_head_gate_t = Union{Nothing, Lava.LavaArray{Float32, 2}}[nothing for _ in 1:n_layers]
    rope_cos = Union{Nothing, Lava.LavaArray{Float32, 2}}[nothing for _ in 1:n_layers]
    rope_sin = Union{Nothing, Lava.LavaArray{Float32, 2}}[nothing for _ in 1:n_layers]
    rope_rd = zeros(Int, n_layers)
    attn_window = zeros(Int, n_layers)

    rope_cache = Dict{Any, Tuple{Lava.LavaArray{Float32, 2}, Lava.LavaArray{Float32, 2}, Int}}()
    for (bi, bt) in enumerate(tensors.blocks)
        attn_rms[bi] = _lfm_dev_f32(bt.attn_rms)
        ffn_rms[bi] = _lfm_dev_f32(bt.ffn_rms)
        if haskey(bt, :sandwich_norm)
            attn_post_rms[bi] = _lfm_dev_f32(bt.attn_post_rms)
            ffn_post_rms[bi] = _lfm_dev_f32(bt.ffn_post_rms)
        end
        mx = Gesso.Inference._block_mixer(bt)
        if mx === :short_convolution
            wsc = _lfm_dev_f32(bt.wshort_conv.storage)
            wshort_conv[bi] = wsc
            w = size(wsc, 2)
            conv_width[bi] = w
            hist[bi] = Lava.zeros(Float32, dim, w - 1)
            hist_snap[bi] = Lava.zeros(Float32, dim, w - 1)
            conv_bcx[bi] = Lava.LavaArray{Float32, 2}(undef, 3 * dim, _LFM_FAST_MAX_T)
        else
            kc[bi] = Lava.zeros(Float16, d_head, n_kv_heads, max_ctx + _LFM_FAST_MAX_T)
            vc[bi] = Lava.zeros(Float16, d_head, n_kv_heads, max_ctx + _LFM_FAST_MAX_T)
            haskey(bt, :wq_norm) && (q_norm[bi] = _lfm_dev_f32(bt.wq_norm))
            haskey(bt, :wk_norm) && (k_norm[bi] = _lfm_dev_f32(bt.wk_norm))
            if haskey(bt, :wattn_head_gate)
                hg = bt.wattn_head_gate.storage
                hg_cpu = hg isa Array ? hg : Array(hg)
                wattn_head_gate_t[bi] = Lava.LavaArray(Float32.(permutedims(hg_cpu)))
            end
            attn_window[bi] = Gesso.Inference._block_window(bt)
            rl = haskey(bt, :rope_layer) ? bt.rope_layer : nothing
            rkey = (attn_window[bi] > 0, rl === nothing ? nothing : rl.theta)
            rc, rs, rd = get!(rope_cache, rkey) do
                _lfm_build_rope_tables(bt, spec, d_head, max_ctx)
            end
            rope_cos[bi] = rc
            rope_sin[bi] = rs
            rope_rd[bi] = rd
        end
    end
    final_rms = has_final_rms ? _lfm_dev_f32(tensors.final_rms) : nothing
    emb_quant = if tensors.embedding.storage isa LavaBlockQuant
        tensors.embedding.storage
    elseif spec.tie_word_embeddings && tensors.lm_head.storage isa LavaBlockQuant
        tensors.lm_head.storage
    else
        error("LavaLFMFastRunner: expected LavaBlockQuant embedding/tied lm_head, got $(typeof(tensors.embedding.storage))")
    end

    Tmax = _LFM_FAST_MAX_T
    h_buf = Lava.LavaArray{Float32, 1}(undef, dim * Tmax)
    normed_buf = Lava.LavaArray{Float32, 1}(undef, dim * Tmax)
    q_buf = Lava.LavaArray{Float32, 1}(undef, n_heads * d_head * Tmax)
    k_buf = Lava.LavaArray{Float32, 1}(undef, n_kv_heads * d_head * Tmax)
    v_buf = Lava.LavaArray{Float32, 1}(undef, n_kv_heads * d_head * Tmax)
    a_buf = Lava.LavaArray{Float32, 1}(undef, n_heads * d_head * Tmax)
    gh_buf = Lava.LavaArray{Float32, 1}(undef, n_heads * Tmax)
    sub_buf = Lava.LavaArray{Float32, 1}(undef, dim * Tmax)
    ffn_act_buf = Lava.LavaArray{Float32, 1}(undef, ff_dim * Tmax)
    ffn_gate_buf = Lava.LavaArray{Float32, 1}(undef, ff_dim * Tmax)
    ffn_up_buf = Lava.LavaArray{Float32, 1}(undef, ff_dim * Tmax)
    mixed_buf = Lava.LavaArray{Float32, 1}(undef, dim * Tmax)
    logits_buf = Lava.LavaArray{Float32, 1}(undef, vocab * Tmax)
    attn_part_buf = Lava.LavaArray{Float32, 4}(undef, _LFM_FAST_ATTN_SPLITS, n_heads, Tmax, d_head + 2)
    argmax_val = Lava.LavaArray{Float32, 3}(undef, 5, _LFM_FAST_ARGMAX_CHUNKS, Tmax)
    argmax_idx = Lava.LavaArray{Int32, 3}(undef, 3, _LFM_FAST_ARGMAX_CHUNKS, Tmax)
    max_q81_blk = cld(max(dim, n_heads * d_head, ff_dim), 32)
    q81_q_buf = Lava.LavaArray{UInt32, 1}(undef, 8 * max_q81_blk * Tmax)
    q81_ds_buf = Lava.LavaArray{Float32, 1}(undef, 2 * max_q81_blk * Tmax)
    use_q81 = get(ENV, "GESSO_LAVA_Q81", "1") != "0" && _lqf_can_warp()

    return LavaLFMFastRunner{typeof(model), typeof(tensors)}(
        model, tensors, dim, ff_dim, n_heads, n_kv_heads, d_head, group, vocab, max_ctx,
        eps, interleaved, has_final_rms, sandwich_norm, n_layers,
        ctrl_buf, ctrl_ptr,
        kc, vc, hist, hist_snap, conv_bcx, conv_width,
        attn_rms, ffn_rms, attn_post_rms, ffn_post_rms, q_norm, k_norm,
        wshort_conv, wattn_head_gate_t, final_rms, emb_quant,
        rope_cos, rope_sin, rope_rd, attn_window,
        h_buf, normed_buf, q_buf, k_buf, v_buf, a_buf, gh_buf, sub_buf,
        ffn_act_buf, ffn_gate_buf, ffn_up_buf, mixed_buf, logits_buf,
        attn_part_buf, argmax_val, argmax_idx,
        q81_q_buf, q81_ds_buf, use_q81,
        Dict{Tuple{Int, Bool}, Lava.CapturedSequence}(), 0,
    )
end

function reset!(r::LavaLFMFastRunner)
    for bi in 1:r.n_layers
        r.hist[bi] !== nothing && fill!(r.hist[bi], 0.0f0)
    end
    r.pos = 0
    return r
end

@inline function _lfm_linear_nt!(Y_nt, X_nt, w)
    ws = w.storage
    if ws isa LavaBlockQuant
        _lqf_matmul_nt!(Y_nt, X_nt, ws) || error("LavaLFMFastRunner: unsupported quant kind=$(ws.kind) T=$(size(X_nt, 2))")
    else
        error("LavaLFMFastRunner: expected LavaBlockQuant weight, got $(typeof(ws))")
    end
    return Y_nt
end

@inline function _lfm_linear_q81_nt!(r, Y_nt, X_nt, w; prequantized::Bool=false)
    r.use_q81 || return _lfm_linear_nt!(Y_nt, X_nt, w)
    ws = w.storage
    if ws isa LavaBlockQuant
        _lqf_matmul_q81_nt!(Y_nt, X_nt, r.q81_q_buf, r.q81_ds_buf, ws; prequantized=prequantized) ||
            error("FastRunner: unsupported quant kind=$(ws.kind) T=$(size(X_nt, 2))")
    else
        error("FastRunner: expected LavaBlockQuant weight, got $(typeof(ws))")
    end
    return Y_nt
end

function _lfm_launch_qkv_hg!(be, r::LavaLFMFastRunner, bt, q_nt, k_nt, v_nt, gh_nt, normed_nt, hg_t, dim::Int, n_heads::Int, T::Int)
    if r.use_q81
        _lqf_quantize_q81!(r.q81_q_buf, r.q81_ds_buf, normed_nt)
    end
    Lava.concurrent_dispatch_group() do
        _lfm_linear_q81_nt!(r, q_nt, normed_nt, bt.wq; prequantized=r.use_q81)
        _lfm_linear_q81_nt!(r, k_nt, normed_nt, bt.wk; prequantized=r.use_q81)
        _lfm_linear_q81_nt!(r, v_nt, normed_nt, bt.wv; prequantized=r.use_q81)
        if hg_t !== nothing
            ng_hg = cld(n_heads, _LQF_WARPS)
            _lfm_f32_gemv_nt_kernel!(be)(
                gh_nt, hg_t, normed_nt, dim, n_heads, Val(T);
                ndrange=ng_hg * _LQF_LANES, workgroupsize=(_LQF_LANES,),
            )
        end
    end
end

function _lfm_emit_forward!(r::LavaLFMFastRunner, T::Int, with_head::Bool)
    T in (1, 4, 8, 16) || error("LavaLFMFastRunner: T must be 1, 4, 8, or 16, got $T")
    be = Lava.KernelAbstractions.get_backend(r.h_buf)
    drv = Lava.GPUArrays.derive

    h_nt = drv(Float32, r.h_buf, (r.dim, T), 0)
    normed_nt = drv(Float32, r.normed_buf, (r.dim, T), 0)
    q_nt = drv(Float32, r.q_buf, (r.n_heads * r.d_head, T), 0)
    q3_nt = drv(Float32, r.q_buf, (r.d_head, r.n_heads, T), 0)
    k_nt = drv(Float32, r.k_buf, (r.n_kv_heads * r.d_head, T), 0)
    v_nt = drv(Float32, r.v_buf, (r.n_kv_heads * r.d_head, T), 0)
    a_nt = drv(Float32, r.a_buf, (r.n_heads * r.d_head, T), 0)
    a3_nt = drv(Float32, r.a_buf, (r.d_head, r.n_heads, T), 0)
    gh_nt = drv(Float32, r.gh_buf, (r.n_heads, T), 0)
    sub_nt = drv(Float32, r.sub_buf, (r.dim, T), 0)
    act_nt = drv(Float32, r.ffn_act_buf, (r.ff_dim, T), 0)
    mixed_nt = drv(Float32, r.mixed_buf, (r.dim, T), 0)
    logits_nt = drv(Float32, r.logits_buf, (r.vocab, T), 0)
    part4 = drv(Float32, r.attn_part_buf, (_LFM_FAST_ATTN_SPLITS, r.n_heads, T, r.d_head + 2), 0)
    aval = drv(Float32, r.argmax_val, (5, _LFM_FAST_ARGMAX_CHUNKS, T), 0)
    aidx = drv(Int32, r.argmax_idx, (3, _LFM_FAST_ARGMAX_CHUNKS, T), 0)

    # 1. Token embedding lookup (device-resident quant kernel reading ctrl_buf[CTRL_IN..])
    emb = r.emb_quant
    tb = _lq_tables()
    _lqf_embed_quant_nt_kernel!(be)(
        h_nt, emb.data, r.ctrl_buf, tb.kv, tb.g2, tb.g3, tb.ks,
        emb.kind, emb.ne0, emb.row_bytes, T, _LFM_FAST_CTRL_IN - 1;
        ndrange=T * r.dim, workgroupsize=(256,),
    )

    save_snap = T > 1
    nh_tot = r.n_heads + r.n_kv_heads
    nsplit = _LFM_FAST_ATTN_SPLITS
    scale_attn = Float32(1 / sqrt(r.d_head))
    normed_ready = false

    for bi in 1:r.n_layers
        bt = r.tensors.blocks[bi]
        # Pre-mixer RMSNorm (elided when fused into previous FFN residual add)
        if !normed_ready
            _lfm_rmsnorm_nt_kernel!(be)(
                normed_nt, h_nt, r.attn_rms[bi], r.dim, T, r.eps;
                ndrange=T * 256, workgroupsize=(256,),
            )
        end

        if r.hist[bi] !== nothing
            bcx_nt = drv(Float32, r.conv_bcx[bi], (3 * r.dim, T), 0)
            _lfm_linear_q81_nt!(r, bcx_nt, normed_nt, bt.wshort_in)
            _lfm_shortconv_mix_snap_nt_kernel!(be)(
                mixed_nt, bcx_nt, r.wshort_conv[bi], r.hist[bi], r.hist_snap[bi],
                r.dim, T, r.conv_width[bi], save_snap;
                ndrange=r.dim, workgroupsize=(256,),
            )
            _lfm_linear_q81_nt!(r, sub_nt, mixed_nt, bt.wshort_out)
        else
            # Concurrent Q || K || V || head_gate!
            hg_t = r.wattn_head_gate_t[bi]
            _lfm_launch_qkv_hg!(be, r, bt, q_nt, k_nt, v_nt, gh_nt, normed_nt, hg_t, r.dim, r.n_heads, T)

            qn = r.q_norm[bi]
            kn = r.k_norm[bi]
            _lfm_qknorm_rope_kv_nt_kernel!(be)(
                q_nt, k_nt, v_nt, r.kc[bi], r.vc[bi],
                qn === nothing ? r.attn_rms[bi] : qn,
                kn === nothing ? r.attn_rms[bi] : kn,
                r.rope_cos[bi], r.rope_sin[bi], r.ctrl_buf,
                r.n_heads, r.n_kv_heads, r.d_head, r.eps,
                r.interleaved, r.rope_rd[bi], qn !== nothing, kn !== nothing;
                ndrange=nh_tot * T * 64, workgroupsize=(64,),
            )

            ntasks = nsplit * r.n_heads * T
            _lfm_attn_split_128_nt_kernel!(be)(
                part4, q3_nt, r.kc[bi], r.vc[bi], r.ctrl_buf,
                r.group, r.attn_window[bi], scale_attn, r.n_heads, nsplit;
                ndrange=cld(ntasks, 4) * 128, workgroupsize=(128,),
            )
            ncombine = r.n_heads * T
            _lfm_attn_combine_128_nt_kernel!(be)(
                a3_nt, part4, gh_nt, r.n_heads, nsplit, T, hg_t !== nothing;
                ndrange=cld(ncombine, 4) * 128, workgroupsize=(128,),
            )
            _lfm_linear_q81_nt!(r, sub_nt, a_nt, bt.wo)
        end

        if r.attn_post_rms[bi] !== nothing
            _lfm_post_norm_add_nt_kernel!(be)(
                h_nt, sub_nt, r.attn_post_rms[bi], r.dim, T, r.eps;
                ndrange=T * 256, workgroupsize=(256,),
            )
            _lfm_rmsnorm_nt_kernel!(be)(
                normed_nt, h_nt, r.ffn_rms[bi], r.dim, T, r.eps;
                ndrange=T * 256, workgroupsize=(256,),
            )
        else
            _lfm_add_rmsnorm_nt_kernel!(be)(
                normed_nt, h_nt, sub_nt, r.ffn_rms[bi], r.dim, T, r.eps;
                ndrange=T * 256, workgroupsize=(256,),
            )
        end

        # FFN block: fused GateUpSwiGLU (or fallback) -> Down -> PostNormAdd / fused next-norm
        wgs = bt.wgate.storage; wus = bt.wup.storage
        ok_gu = wgs isa LavaBlockQuant && wus isa LavaBlockQuant &&
            (r.use_q81 ? _lqf_gateup_swiglu_q81_nt!(act_nt, normed_nt, r.q81_q_buf, r.q81_ds_buf, wgs, wus) :
                         _lqf_gateup_swiglu_nt!(act_nt, normed_nt, wgs, wus))
        if !ok_gu
            gate_nt = drv(Float32, r.ffn_gate_buf, (r.ff_dim, T), 0)
            up_nt = drv(Float32, r.ffn_up_buf, (r.ff_dim, T), 0)
            r.use_q81 && _lqf_quantize_q81!(r.q81_q_buf, r.q81_ds_buf, normed_nt)
            Lava.concurrent_dispatch_group() do
                _lfm_linear_q81_nt!(r, gate_nt, normed_nt, bt.wgate; prequantized=r.use_q81)
                _lfm_linear_q81_nt!(r, up_nt, normed_nt, bt.wup; prequantized=r.use_q81)
            end
            _lfm_swiglu_nt_kernel!(be)(act_nt, gate_nt, up_nt, r.ff_dim * T;
                ndrange=r.ff_dim * T, workgroupsize=(256,))
        end
        _lfm_linear_q81_nt!(r, sub_nt, act_nt, bt.wdown)

        if r.ffn_post_rms[bi] !== nothing
            _lfm_post_norm_add_nt_kernel!(be)(
                h_nt, sub_nt, r.ffn_post_rms[bi], r.dim, T, r.eps;
                ndrange=T * 256, workgroupsize=(256,),
            )
            normed_ready = false
        elseif bi < r.n_layers
            _lfm_add_rmsnorm_nt_kernel!(be)(
                normed_nt, h_nt, sub_nt, r.attn_rms[bi + 1], r.dim, T, r.eps;
                ndrange=T * 256, workgroupsize=(256,),
            )
            normed_ready = true
        elseif with_head && r.final_rms !== nothing
            _lfm_add_rmsnorm_nt_kernel!(be)(
                normed_nt, h_nt, sub_nt, r.final_rms, r.dim, T, r.eps;
                ndrange=T * 256, workgroupsize=(256,),
            )
            normed_ready = true
        else
            _lfm_add_nt_kernel!(be)(h_nt, sub_nt, r.dim * T; ndrange=r.dim * T, workgroupsize=(256,))
            normed_ready = false
        end
    end

    with_head || return nothing

    if r.final_rms !== nothing
        if !normed_ready
            _lfm_rmsnorm_nt_kernel!(be)(
                normed_nt, h_nt, r.final_rms, r.dim, T, r.eps;
                ndrange=T * 256, workgroupsize=(256,),
            )
        end
        _lfm_linear_q81_nt!(r, logits_nt, normed_nt, r.tensors.lm_head)
    else
        _lfm_linear_q81_nt!(r, logits_nt, h_nt, r.tensors.lm_head)
    end

    _lfm_argmax_stage1_kernel!(be)(
        aval, aidx, logits_nt, r.vocab, _LFM_FAST_ARGMAX_CHUNKS;
        ndrange=_LFM_FAST_ARGMAX_CHUNKS * T * 256, workgroupsize=(256,),
    )
    _lfm_argmax_stage2_kernel!(be)(
        r.ctrl_buf, aval, aidx, _LFM_FAST_ARGMAX_CHUNKS, _LFM_FAST_CTRL_OUT - 1, _LFM_FAST_CTRL_STATS - 1;
        ndrange=T * 256, workgroupsize=(256,),
    )
    return nothing
end

@kernel cpu=false function _lfm_swiglu_nt_kernel!(act, @Const(g), @Const(u), total::Int)
    idx = @index(Global, Linear)
    if idx <= total
        @inbounds begin
            gv = g[idx]
            act[idx] = (gv / (1.0f0 + exp(-gv))) * u[idx]
        end
    end
end

function _lfm_get_capture!(r::LavaLFMFastRunner, T::Int, with_head::Bool)
    key = (T, with_head)
    hit = get(r.captures, key, nothing)
    hit !== nothing && return hit

    # Ensure tables are initialized before capture and pre-warm outside capture!
    _lq_tables()
    unsafe_store!(r.ctrl_ptr, Int32(0), _LFM_FAST_CTRL_POS)
    unsafe_store!(r.ctrl_ptr, Int32(r.max_ctx + 1), _LFM_FAST_CTRL_BASE)
    for t in 1:T
        unsafe_store!(r.ctrl_ptr, Int32(0), _LFM_FAST_CTRL_IN + t - 1)
    end
    bq = Lava.vk_context().default_bq
    Lava.flush!(bq, bq.device)

    # Warmup once so SPIR-V compilation + descriptor cache populate outside capture
    saved_h = [x === nothing ? nothing : copy(x) for x in r.hist]
    _lfm_emit_forward!(r, T, with_head)
    Lava.flush!(bq, bq.device)

    prev_elide = bq.barrier_elision
    prev_mode = bq.barrier_mode
    bq.barrier_elision = false
    bq.barrier_mode = :memory
    seq = try
        Lava.capture(() -> _lfm_emit_forward!(r, T, with_head), bq)
    finally
        bq.barrier_elision = prev_elide
        bq.barrier_mode = prev_mode
    end
    # Restore conv history modified during warmup/capture trace
    for bi in 1:r.n_layers
        saved_h[bi] !== nothing && copyto!(r.hist[bi], saved_h[bi])
    end
    Lava.flush!(bq, bq.device)
    r.captures[key] = seq
    return seq
end

function _lfm_run_capture!(r::LavaLFMFastRunner, seq, toks, with_head::Bool)
    T = length(toks)
    r.pos + T <= r.max_ctx || error("LavaLFMFastRunner: max_ctx=$(r.max_ctx) exceeded at pos=$(r.pos)+$T")
    unsafe_store!(r.ctrl_ptr, Int32(r.pos), _LFM_FAST_CTRL_POS)
    unsafe_store!(r.ctrl_ptr, Int32(r.pos + 1), _LFM_FAST_CTRL_BASE)
    @inbounds for t in 1:T
        unsafe_store!(r.ctrl_ptr, Int32(toks[t]), _LFM_FAST_CTRL_IN + t - 1)
    end
    bq = Lava.vk_context().default_bq
    Lava.replay!(seq)
    Lava.flush!(bq, bq.device)
    with_head || return Int[]
    preds = Vector{Int}(undef, T)
    @inbounds for t in 1:T
        preds[t] = Int(unsafe_load(r.ctrl_ptr, _LFM_FAST_CTRL_OUT + t - 1))
    end
    return preds
end

function fast_step!(r::LavaLFMFastRunner, tok::Int; with_head::Bool=true)
    seq = _lfm_get_capture!(r, 1, with_head)
    preds = _lfm_run_capture!(r, seq, (tok,), with_head)
    r.pos += 1
    return with_head ? preds[1] : -1
end

# Run speculative verify window of length T in (4, 8, 16):
# toks[1] is the already-selected anchor token, toks[2:T] are T-1 draft tokens.
# Always accepts at least toks[1] and emits verified tokens into `out` until the
# first mismatch (returning the verified correction token at the mismatch or T+1).
function fast_verify_window!(r::LavaLFMFastRunner, toks::AbstractVector{Int})
    T = length(toks)
    T in (1, 4, 8, 16) || error("fast_verify_window!: T must be 1, 4, 8, or 16, got $T")
    seq = _lfm_get_capture!(r, T, true)
    preds = _lfm_run_capture!(r, seq, toks, true)
    m = 1
    while m < T && preds[m] == toks[m + 1]
        m += 1
    end
    if T > 1 && m < T
        be = Lava.KernelAbstractions.get_backend(r.h_buf)
        drv = Lava.GPUArrays.derive
        for bi in 1:r.n_layers
            r.hist[bi] === nothing && continue
            bcx_nt = drv(Float32, r.conv_bcx[bi], (3 * r.dim, T), 0)
            _lfm_shortconv_rollback_nt_kernel!(be)(
                r.hist[bi], r.hist_snap[bi], bcx_nt,
                r.dim, m, r.conv_width[bi];
                ndrange=r.dim, workgroupsize=(256,),
            )
        end
        bq = Lava.vk_context().default_bq
        Lava.flush!(bq, bq.device)
    end
    r.pos += m
    return preds, m, preds[m]
end

function fast_prefill!(r::LavaLFMFastRunner, prompt_toks::AbstractVector{Int})
    reset!(r)
    n = length(prompt_toks)
    n >= 1 || error("fast_prefill!: empty prompt")
    i = 1
    # Feed prompt[1:n-1] headless in W(8), W(4), T=1 chunks
    while i <= n - 8
        seq = _lfm_get_capture!(r, 8, false)
        _lfm_run_capture!(r, seq, view(prompt_toks, i:(i + 7)), false)
        r.pos += 8
        i += 8
    end
    while i <= n - 4
        seq = _lfm_get_capture!(r, 4, false)
        _lfm_run_capture!(r, seq, view(prompt_toks, i:(i + 3)), false)
        r.pos += 4
        i += 4
    end
    while i < n
        fast_step!(r, prompt_toks[i]; with_head=false)
        i += 1
    end
    # Final prompt token computes first predicted token
    return fast_step!(r, prompt_toks[n]; with_head=true)
end

# ---------------------------------------------------------------------------
# 8. 24 B BAR Logit Stats + Device-Resident vkCmdCopyBuffer Prefix Snapshots
# ---------------------------------------------------------------------------

struct FastLogitStats
    arg1_id::Int32
    v1::Float32
    arg2_id::Int32
    v2::Float32
    entropy::Float32
    nonfinite::Bool
end

@inline function _fast_read_stats(r, t::Int=1)::FastLogitStats
    soff = _LFM_FAST_CTRL_STATS + (t - 1) * _LFM_FAST_STATS_STRIDE
    a1 = unsafe_load(r.ctrl_ptr, soff)
    v1 = reinterpret(Float32, unsafe_load(r.ctrl_ptr, soff + 1))
    a2 = unsafe_load(r.ctrl_ptr, soff + 2)
    v2 = reinterpret(Float32, unsafe_load(r.ctrl_ptr, soff + 3))
    ent = reinterpret(Float32, unsafe_load(r.ctrl_ptr, soff + 4))
    nf = unsafe_load(r.ctrl_ptr, soff + 5) != Int32(0)
    return FastLogitStats(a1, v1, a2, v2, ent, nf)
end

function fast_step_stats!(r, tok::Int)::FastLogitStats
    seq = _lfm_get_capture!(r, 1, true)
    _lfm_run_capture!(r, seq, (tok,), true)
    r.pos += 1
    return _fast_read_stats(r, 1)
end

function fast_download_logits!(host_logits::Vector{Float32}, r, t::Int=1)
    n = r.vocab
    length(host_logits) >= n || throw(DimensionMismatch("host_logits length $(length(host_logits)) < $n"))
    off_bytes = r.logits_buf.offset + (t - 1) * n * sizeof(Float32)
    GC.@preserve host_logits Lava.copy_buffer!(
        :download,
        r.logits_buf.buf[],
        Ptr{UInt8}(pointer(host_logits)),
        n * sizeof(Float32);
        offset=off_bytes,
    )
    return host_logits
end

struct FastDeviceSnapshot
    prefix_len::Int
    prefix_ids::Vector{Int}
    kc_snaps::Vector{Union{Nothing, Lava.LavaArray{Float16, 3}}}
    vc_snaps::Vector{Union{Nothing, Lava.LavaArray{Float16, 3}}}
    hist_snaps::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}}
end

function _fast_feed_headless!(r, toks::AbstractVector{Int})
    n = length(toks)
    i = 1
    while i <= n - 15
        seq = _lfm_get_capture!(r, 16, false)
        _lfm_run_capture!(r, seq, @view(toks[i:(i + 15)]), false)
        r.pos += 16
        i += 16
    end
    while i <= n - 7
        seq = _lfm_get_capture!(r, 8, false)
        _lfm_run_capture!(r, seq, @view(toks[i:(i + 7)]), false)
        r.pos += 8
        i += 8
    end
    while i <= n - 3
        seq = _lfm_get_capture!(r, 4, false)
        _lfm_run_capture!(r, seq, @view(toks[i:(i + 3)]), false)
        r.pos += 4
        i += 4
    end
    while i <= n
        fast_step!(r, toks[i]; with_head=false)
        i += 1
    end
    return nothing
end

function capture_device_prefix(r, prefix_toks::AbstractVector{Int})::FastDeviceSnapshot
    plen = length(prefix_toks)
    reset!(r)
    plen > 0 && _fast_feed_headless!(r, prefix_toks)
    kc_s = Union{Nothing, Lava.LavaArray{Float16, 3}}[nothing for _ in 1:r.n_layers]
    vc_s = Union{Nothing, Lava.LavaArray{Float16, 3}}[nothing for _ in 1:r.n_layers]
    h_s = Union{Nothing, Lava.LavaArray{Float32, 2}}[nothing for _ in 1:r.n_layers]
    has_hist = hasproperty(r, :hist) && !isempty(r.hist)
    kv_elems = r.d_head * r.n_kv_heads * plen
    for bi in 1:r.n_layers
        kdev = r.kc[bi]
        vdev = r.vc[bi]
        if kdev !== nothing && vdev !== nothing && plen > 0
            ks = Lava.LavaArray{Float16, 3}(undef, r.d_head, r.n_kv_heads, plen)
            vs = Lava.LavaArray{Float16, 3}(undef, r.d_head, r.n_kv_heads, plen)
            copyto!(ks, 1, kdev, 1, kv_elems)
            copyto!(vs, 1, vdev, 1, kv_elems)
            kc_s[bi] = ks
            vc_s[bi] = vs
        end
        hd = has_hist && bi <= length(r.hist) ? r.hist[bi] : nothing
        if hd !== nothing
            hs = Lava.LavaArray{Float32, 2}(undef, size(hd)...)
            copyto!(hs, 1, hd, 1, length(hd))
            h_s[bi] = hs
        end
    end
    bq = Lava.vk_context().default_bq
    Lava.flush!(bq, bq.device)
    return FastDeviceSnapshot(plen, Vector{Int}(prefix_toks), kc_s, vc_s, h_s)
end

function restore_device_prefix!(r, snap::Union{Nothing, FastDeviceSnapshot})
    if snap === nothing || snap.prefix_len == 0
        reset!(r)
        return nothing
    end
    plen = snap.prefix_len
    has_hist = hasproperty(r, :hist) && !isempty(r.hist)
    kv_elems = r.d_head * r.n_kv_heads * plen
    for bi in 1:r.n_layers
        ks = snap.kc_snaps[bi]
        vs = snap.vc_snaps[bi]
        kdev = r.kc[bi]
        vdev = r.vc[bi]
        if ks !== nothing && vs !== nothing && kdev !== nothing && vdev !== nothing
            copyto!(kdev, 1, ks, 1, kv_elems)
            copyto!(vdev, 1, vs, 1, kv_elems)
        end
        hs = snap.hist_snaps[bi]
        hd = has_hist && bi <= length(r.hist) ? r.hist[bi] : nothing
        if hs !== nothing && hd !== nothing
            copyto!(hd, 1, hs, 1, length(hd))
        elseif hd !== nothing
            fill!(hd, 0.0f0)
        end
    end
    r.pos = plen
    return nothing
end

function free_device_prefix!(snap::Union{Nothing, FastDeviceSnapshot})
    snap === nothing && return nothing
    for x in snap.kc_snaps
        x !== nothing && Lava.unsafe_free!(x)
    end
    for x in snap.vc_snaps
        x !== nothing && Lava.unsafe_free!(x)
    end
    for x in snap.hist_snaps
        x !== nothing && Lava.unsafe_free!(x)
    end
    empty!(snap.kc_snaps)
    empty!(snap.vc_snaps)
    empty!(snap.hist_snaps)
    return nothing
end
