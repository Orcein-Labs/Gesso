# Fused single-query decode attention on Lava, split over key chunks.
#
# Same contract as the CUDA kernel (cuda_attention.jl). The cache rows 1:K are
# read in place with the GQA mapping kv head = div(h-1, group)+1, so the
# per-layer repeat of the whole cache and the per-head loop both go away.
# kc and vc are (rows, n_kv_heads, d_head), column-major.
#
# One workgroup covers one (query head, key chunk) pair, so the grid is
# n_heads * nsplit workgroups instead of n_heads. Each chunk keeps its own
# running max, running sum and unnormalised accumulator (online softmax over
# tiles of _LAVA_ATTN_TILE rows). A second kernel merges the chunks per head
# with the usual rescale by exp(m_s - M), which is exact up to rounding.
#
# Each tile costs three workgroup barriers. The cross-lane max and sum are
# read by every lane from its own slot, so no broadcast barrier is needed.
#
# A q8 cache (QuantKV, see lava_kv_format.jl) is read through the same kernel:
# its Int8 codes go in for kc/vc and its Float16 block scales for ks/vs, and
# _lava_kv_at dequantizes each element in a register. A dense cache passes
# itself as the scale argument, which _lava_kv_at never reads.

const _LAVA_ATTN_LANES = 64
const _LAVA_ATTN_TILE = 512
const _LAVA_ATTN_DMAX = 512

import Gesso.Inference: _attention_decode_device!, _attention_decode_window_device!

@inline _lava_kv_at(c, sc, u, h, j) = c[u, h, j]
@inline _lava_kv_at(c::AbstractArray{Int8}, sc, u, h, j) =
    Float32(c[u, h, j]) * Float32(sc[u, h, ((j-1)>>5)+1])

@kernel cpu=false function _lava_attn_split_kernel!(
    part,
    q,
    kc,
    ks,
    vc,
    vs,
    group::Int,
    K::Int,
    scale::Float32,
    d::Int,
    nsplit::Int,
    k_lo::Int,
)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    s = (g - 1) % nsplit + 1
    h = (g - 1) ÷ nsplit + 1
    hk = div(h - 1, group) + 1
    k0 = (s - 1) * _LAVA_ATTN_TILE
    kn = clamp(K - k0, 0, _LAVA_ATTN_TILE)
    # static sizes: local memory cannot take a run-time dimension, so the
    # launcher declines any d_head above _LAVA_ATTN_DMAX
    sq = @localmem Float32 (_LAVA_ATTN_DMAX,)
    acc = @localmem Float32 (_LAVA_ATTN_DMAX,)
    sp = @localmem Float32 (_LAVA_ATTN_TILE,)
    pmax = @localmem Float32 (_LAVA_ATTN_LANES,)
    psum = @localmem Float32 (_LAVA_ATTN_LANES,)
    for j in tl:_LAVA_ATTN_LANES:d
        sq[j] = q[1, h, j]
        acc[j] = Float32(0)
    end
    @synchronize
    m = Float32(-Inf)
    l = Float32(0)
    for t0 in 0:_LAVA_ATTN_TILE:(kn-1)
        n = min(_LAVA_ATTN_TILE, kn - t0)
        lmax = Float32(-Inf)
        for i in tl:_LAVA_ATTN_LANES:n
            u = k_lo + k0 + t0 + i
            x = Float32(0)
            for j in 1:d
                x += sq[j] * _lava_kv_at(kc, ks, u, hk, j)
            end
            x *= scale
            sp[i] = x
            lmax = max(lmax, x)
        end
        pmax[tl] = lmax
        @synchronize
        tmax = pmax[1]
        for i in 2:_LAVA_ATTN_LANES
            tmax = max(tmax, pmax[i])
        end
        # exp(-Inf - finite) is 0, so the first tile rescales the empty
        # accumulator to zero without a special case
        m_new = max(m, tmax)
        alpha = exp(m - m_new)
        lsum = Float32(0)
        for i in tl:_LAVA_ATTN_LANES:n
            p = exp(sp[i] - m_new)
            sp[i] = p
            lsum += p
        end
        psum[tl] = lsum
        @synchronize
        tsum = psum[1]
        for i in 2:_LAVA_ATTN_LANES
            tsum += psum[i]
        end
        l = l * alpha + tsum
        m = m_new
        for j in tl:_LAVA_ATTN_LANES:d
            piece = Float32(0)
            for i in 1:n
                piece += sp[i] * _lava_kv_at(vc, vs, k_lo + k0 + t0 + i, hk, j)
            end
            acc[j] = acc[j] * alpha + piece
        end
        @synchronize
    end
    for j in tl:_LAVA_ATTN_LANES:d
        part[s, h, 2+j] = acc[j]
    end
    if tl == 1
        part[s, h, 1] = m
        part[s, h, 2] = l
    end
end

@kernel cpu=false function _lava_attn_combine_kernel!(attn, part, nsplit::Int, d::Int)
    tl = @index(Local, Linear)
    h = @index(Group, Linear)
    M = Float32(-Inf)
    for s in 1:nsplit
        M = max(M, part[s, h, 1])
    end
    L = Float32(0)
    for s in 1:nsplit
        L += exp(part[s, h, 1] - M) * part[s, h, 2]
    end
    inv = Float32(1) / L
    for j in tl:_LAVA_ATTN_LANES:d
        num = Float32(0)
        for s in 1:nsplit
            num += exp(part[s, h, 1] - M) * part[s, h, 2+j]
        end
        attn[1, h, j] = num * inv
    end
end

_attention_decode_device!(
    ::LavaBackend,
    attn::Lava.LavaArray,
    q::Lava.LavaArray,
    kc::Lava.LavaArray,
    vc::Lava.LavaArray,
    n_heads::Int,
    d_head::Int,
    group::Int,
    K::Int,
) = _lava_attn_decode!(attn, q, kc, kc, vc, vc, n_heads, d_head, group, K)

function _lava_attn_decode!(
    attn::Lava.LavaArray,
    q::Lava.LavaArray,
    kc::Lava.LavaArray,
    ks::Lava.LavaArray,
    vc::Lava.LavaArray,
    vs::Lava.LavaArray,
    n_heads::Int,
    d_head::Int,
    group::Int,
    K::Int;
    k_lo::Int=0,
)
    K >= 1 ||
        throw(ArgumentError("decode attention needs at least one cache row, got K=$K"))
    0 <= k_lo < K ||
        throw(ArgumentError("decode attention start row k_lo=$k_lo is outside 0:$(K - 1)"))
    d_head <= _LAVA_ATTN_DMAX || return false
    # the split kernel sees only rows k_lo+1:K, so K below is the row count
    Kw = K - k_lo
    nsplit = cld(Kw, _LAVA_ATTN_TILE)
    part = Lava.LavaArray{Float32}(undef, nsplit, n_heads, d_head + 2)
    backend = KA.get_backend(attn)
    scale = Float32(1 / sqrt(d_head))
    kern_s = _lava_attn_split_kernel!(backend)
    kern_s(
        part,
        q,
        kc,
        ks,
        vc,
        vs,
        Int(group),
        Int(Kw),
        scale,
        Int(d_head),
        Int(nsplit),
        Int(k_lo);
        ndrange=n_heads * nsplit * _LAVA_ATTN_LANES,
        workgroupsize=(_LAVA_ATTN_LANES,),
    )
    kern_c = _lava_attn_combine_kernel!(backend)
    kern_c(
        attn,
        part,
        Int(nsplit),
        Int(d_head);
        ndrange=n_heads * _LAVA_ATTN_LANES,
        workgroupsize=(_LAVA_ATTN_LANES,),
    )
    return true
end

# Batched multi-token (head, t) online-softmax split & combine kernels reading Q[t, h, :]
# and writing attn[t, h, :] directly with causal bound K_t = base + t - 1 (and optional SWA).
@kernel cpu=false function _lava_attn_split_multi_kernel!(
    part,
    q,
    kc,
    ks,
    vc,
    vs,
    group::Int,
    base::Int,
    window::Int,
    scale::Float32,
    d::Int,
    n_heads::Int,
    nsplit::Int,
)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    s = (g - 1) % nsplit + 1
    ht = (g - 1) ÷ nsplit
    h = ht % n_heads + 1
    t = ht ÷ n_heads + 1
    hk = div(h - 1, group) + 1
    K_t = base + t - 1
    k_lo = (window > 0 && window < K_t) ? (K_t - window) : 0
    Kw = K_t - k_lo
    k0 = (s - 1) * _LAVA_ATTN_TILE
    kn = clamp(Kw - k0, 0, _LAVA_ATTN_TILE)

    sq = @localmem Float32 (_LAVA_ATTN_DMAX,)
    acc = @localmem Float32 (_LAVA_ATTN_DMAX,)
    sp = @localmem Float32 (_LAVA_ATTN_TILE,)
    pmax = @localmem Float32 (_LAVA_ATTN_LANES,)
    psum = @localmem Float32 (_LAVA_ATTN_LANES,)
    for j in tl:_LAVA_ATTN_LANES:d
        sq[j] = q[t, h, j]
        acc[j] = Float32(0)
    end
    @synchronize
    m = Float32(-Inf)
    l = Float32(0)
    for t0 in 0:_LAVA_ATTN_TILE:(kn-1)
        n = min(_LAVA_ATTN_TILE, kn - t0)
        lmax = Float32(-Inf)
        for i in tl:_LAVA_ATTN_LANES:n
            u = k_lo + k0 + t0 + i
            x = Float32(0)
            for j in 1:d
                x += sq[j] * _lava_kv_at(kc, ks, u, hk, j)
            end
            x *= scale
            sp[i] = x
            lmax = max(lmax, x)
        end
        pmax[tl] = lmax
        @synchronize
        tmax = pmax[1]
        for i in 2:_LAVA_ATTN_LANES
            tmax = max(tmax, pmax[i])
        end
        m_new = max(m, tmax)
        alpha = exp(m - m_new)
        lsum = Float32(0)
        for i in tl:_LAVA_ATTN_LANES:n
            p = exp(sp[i] - m_new)
            sp[i] = p
            lsum += p
        end
        psum[tl] = lsum
        @synchronize
        tsum = psum[1]
        for i in 2:_LAVA_ATTN_LANES
            tsum += psum[i]
        end
        l = l * alpha + tsum
        m = m_new
        for j in tl:_LAVA_ATTN_LANES:d
            piece = Float32(0)
            for i in 1:n
                piece += sp[i] * _lava_kv_at(vc, vs, k_lo + k0 + t0 + i, hk, j)
            end
            acc[j] = acc[j] * alpha + piece
        end
        @synchronize
    end
    for j in tl:_LAVA_ATTN_LANES:d
        part[s, h, t, 2+j] = acc[j]
    end
    if tl == 1
        part[s, h, t, 1] = m
        part[s, h, t, 2] = l
    end
end

@kernel cpu=false function _lava_attn_combine_multi_kernel!(attn, part, nsplit::Int, d::Int, n_heads::Int)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    h = (g - 1) % n_heads + 1
    t = (g - 1) ÷ n_heads + 1
    M = Float32(-Inf)
    for s in 1:nsplit
        M = max(M, part[s, h, t, 1])
    end
    L = Float32(0)
    for s in 1:nsplit
        L += exp(part[s, h, t, 1] - M) * part[s, h, t, 2]
    end
    inv = Float32(1) / L
    for j in tl:_LAVA_ATTN_LANES:d
        num = Float32(0)
        for s in 1:nsplit
            num += exp(part[s, h, t, 1] - M) * part[s, h, t, 2+j]
        end
        attn[t, h, j] = num * inv
    end
end

function _lava_attn_decode_multi!(
    attn::Lava.LavaArray,
    q::Lava.LavaArray,
    kc::Lava.LavaArray,
    vc::Lava.LavaArray,
    n_heads::Int,
    d_head::Int,
    group::Int,
    base::Int,
    T::Int,
    window::Int;
    shared=nothing,
)
    d_head <= _LAVA_ATTN_DMAX || return false
    K_max = base + T - 1
    Kw_max = (window > 0 && window < K_max) ? window : K_max
    Kw_max >= 1 || return false
    nsplit = cld(Kw_max, _LAVA_ATTN_TILE)
    part_shape = (nsplit, n_heads, T, d_head + 2)
    part = if shared === nothing
        Lava.LavaArray{Float32}(undef, part_shape...)
    else
        buf = get(shared, :attn_part_multi, nothing)
        if buf === nothing || size(buf) != part_shape
            buf = Lava.LavaArray{Float32}(undef, part_shape...)
            shared[:attn_part_multi] = buf
        end
        buf
    end
    backend = KA.get_backend(attn)
    scale = Float32(1 / sqrt(d_head))
    _lava_attn_split_multi_kernel!(backend)(
        part, q, kc, kc, vc, vc,
        Int(group), Int(base), Int(window), scale, Int(d_head), Int(n_heads), Int(nsplit);
        ndrange=nsplit * n_heads * T * _LAVA_ATTN_LANES,
        workgroupsize=(_LAVA_ATTN_LANES,),
    )
    _lava_attn_combine_multi_kernel!(backend)(
        attn, part, Int(nsplit), Int(d_head), Int(n_heads);
        ndrange=n_heads * T * _LAVA_ATTN_LANES,
        workgroupsize=(_LAVA_ATTN_LANES,),
    )
    return true
end

# Sliding-window decode: the query at position K reads rows (K-window+1):K, the
# rows the reference `_window_mask!` leaves unmasked. Same kernels, start row
# K-window. GESSO_DISABLE=window_fused restores the reference per-head path.
_lava_window_fused() = !env_disabled(:window_fused)

function _attention_decode_window_device!(
    ::LavaBackend,
    attn::Lava.LavaArray,
    q::Lava.LavaArray,
    kc::Lava.LavaArray,
    vc::Lava.LavaArray,
    n_heads::Int,
    d_head::Int,
    group::Int,
    K::Int,
    window::Int,
)
    (_lava_window_fused() && 0 < window < K) || return false
    return _lava_attn_decode!(
        attn, q, kc, kc, vc, vc, n_heads, d_head, group, K; k_lo=K - window,
    )
end

# --- Verify-window backend capability, row copies, and device attention ------

function Gesso.Inference._window_backend_ok(::LavaBackend, tensors, gdn_conv, gdn_rec)
    blocks = tensors isa NamedTuple && haskey(tensors, :blocks) ? tensors.blocks : ()
    isempty(blocks) && return false
    for (bi, blk) in enumerate(blocks)
        mx = Gesso.Inference._block_mixer(blk)
        haskey(blk, :gemma4_layer) && return false
        haskey(blk, :wrouter) && return false
        if mx === :linear_attention
            conv = gdn_conv[bi]
            rec = gdn_rec[bi]
            (conv isa Lava.LavaArray{Float32, 2} && rec isa Lava.LavaArray{Float32, 3}) ||
                return false
            (haskey(blk, :wgdn_conv) && blk.wgdn_conv.storage isa Lava.LavaArray{Float32}) ||
                return false
            (haskey(blk, :wgdn_A_log) && blk.wgdn_A_log.storage isa Lava.LavaArray{Float32}) ||
                return false
            (haskey(blk, :wgdn_dt_bias) && blk.wgdn_dt_bias.storage isa Lava.LavaArray{Float32}) ||
                return false
            (haskey(blk, :wgdn_norm) && blk.wgdn_norm.storage isa Lava.LavaArray{Float32}) ||
                return false
        end
    end
    return true
end

Gesso.Inference._window_matmul_batched_ok(::LavaBackend) = true
Gesso.Inference._window_head_batched_ok(::LavaBackend) = true
Gesso.Inference._sync_before_release!(::Lava.LavaArray) = (_lava_sync!(); true)

@kernel cpu=false function _lava_win_load_kernel!(dst, src, row::Int, ncols::Int)
    c = @index(Global)
    c <= ncols || return
    dst[1, c] = eltype(dst)(src[row, c])
end

@kernel cpu=false function _lava_win_store_kernel!(dst, row::Int, src, ncols::Int)
    c = @index(Global)
    c <= ncols || return
    dst[row, c] = eltype(dst)(src[1, c])
end

function Gesso.Inference._win_load!(
    dst::Lava.LavaArray{Float32, 2},
    src::Lava.LavaArray{Float32, 2},
    t::Int,
)
    ncols = size(dst, 2)
    kern = _lava_win_load_kernel!(KA.get_backend(dst))
    kern(dst, src, Int(t), ncols; ndrange=ncols, workgroupsize=_LAVA_WG1)
    return dst
end

function Gesso.Inference._win_load!(
    dst::Lava.LavaArray{Float32, 2},
    src::SubArray,
    t::Int,
)
    p = parent(src)
    inds = parentindices(src)
    if p isa Lava.LavaArray{Float32, 2} && inds[2] isa Base.Slice
        row = first(inds[1]) + t - 1
        return Gesso.Inference._win_load!(dst, p, row)
    end
    copyto!(dst, reshape(Float32.(Array(src[t, :])), 1, size(dst, 2)))
    return dst
end

function Gesso.Inference._win_store!(
    dst::Lava.LavaArray{Float32, 2},
    t::Int,
    src::Lava.LavaArray{Float32, 2},
)
    ncols = size(src, 2)
    kern = _lava_win_store_kernel!(KA.get_backend(dst))
    kern(dst, Int(t), src, ncols; ndrange=ncols, workgroupsize=_LAVA_WG1)
    return dst
end

Gesso.Inference._copy_row_to_1d_storage!(
    dst::Lava.LavaArray{Float32, 2},
    src::Lava.LavaArray{Float32, 2},
    row::Int,
) = Gesso.Inference._win_load!(dst, src, row)

@kernel cpu=false function _lava_kv_write_rows_kernel!(
    dst,
    src,
    row0::Int,
    nkv::Int,
    hd::Int,
    total::Int,
)
    i = @index(Global)
    i <= total || return
    stride = nkv * hd
    rem = i - 1
    t = rem ÷ stride + 1
    rem2 = rem - (t - 1) * stride
    h = rem2 ÷ hd + 1
    j = rem2 - (h - 1) * hd + 1
    dst[row0 + t - 1, h, j] = eltype(dst)(src[t, h, j])
end

function Gesso.Inference._kv_write_rows!(
    dst::Lava.LavaArray{T, 3},
    src::Lava.LavaArray{Float32, 3},
    row0::Int,
) where {T}
    n, nkv, hd = size(src)
    total = n * nkv * hd
    total == 0 && return dst
    kern = _lava_kv_write_rows_kernel!(KA.get_backend(dst))
    kern(dst, src, Int(row0), nkv, hd, total; ndrange=total, workgroupsize=_LAVA_WG1)
    return dst
end

@kernel cpu=false function _lava_copy_3d_row_in_kernel!(
    dst1,
    src3,
    row::Int,
    nheads::Int,
    hd::Int,
    total::Int,
)
    i = @index(Global)
    i <= total || return
    h = (i - 1) ÷ hd + 1
    j = (i - 1) % hd + 1
    dst1[1, h, j] = src3[row, h, j]
end

@kernel cpu=false function _lava_copy_3d_row_out_kernel!(
    dst3,
    row::Int,
    src1,
    nheads::Int,
    hd::Int,
    total::Int,
)
    i = @index(Global)
    i <= total || return
    h = (i - 1) ÷ hd + 1
    j = (i - 1) % hd + 1
    dst3[row, h, j] = src1[1, h, j]
end

function Gesso.Inference._window_attn_rows_device!(
    cpu::LavaBackend,
    bt,
    bi::Int,
    kc,
    vc,
    W,
    shared,
    wl,
    tensors,
    zeros_like,
    base::Int;
    n_heads::Int,
    n_kv_heads::Int,
    d_head::Int,
    group::Int,
    eps,
    theta,
    inv_freq,
    rotary_dim::Int,
)
    G = Gesso.Inference
    T = size(W.q, 1)
    Qw = G._window_shared(W.q, shared, :attn_q, (T, n_heads, d_head))
    Kw = G._window_shared(W.q, shared, :attn_k, (T, n_kv_heads, d_head))
    Vw = G._window_shared(W.q, shared, :attn_v, (T, n_kv_heads, d_head))
    Aw = G._window_shared(W.q, shared, :attn_out, (T, n_heads, d_head))
    head_gated = haskey(bt, :wattn_head_gate)
    GH = head_gated ? G._window_shared(W.q, shared, :attn_gh, (T, n_heads)) : nothing
    if head_gated
        G._head_gate_proj!(
            cpu,
            Activation(; shape=(T, n_heads), storage=GH),
            Activation(; shape=size(W.normed), storage=W.normed),
            bt.wattn_head_gate,
            wl,
        )
    end
    _split_heads!(
        Activation(; shape=(T, n_heads, d_head), storage=Qw),
        Activation(; shape=size(W.q), storage=W.q),
        n_heads,
        d_head,
    )
    _split_heads!(
        Activation(; shape=(T, n_kv_heads, d_head), storage=Kw),
        Activation(; shape=size(W.k), storage=W.k),
        n_kv_heads,
        d_head,
    )
    _split_heads!(
        Activation(; shape=(T, n_kv_heads, d_head), storage=Vw),
        Activation(; shape=size(W.v), storage=W.v),
        n_kv_heads,
        d_head,
    )
    haskey(bt, :wq_norm) && rmsnorm!(
        cpu,
        Activation(; shape=(T, n_heads, d_head), storage=Qw),
        Activation(; shape=(T, n_heads, d_head), storage=Qw),
        bt.wq_norm,
        wl;
        eps,
    )
    haskey(bt, :wk_norm) && rmsnorm!(
        cpu,
        Activation(; shape=(T, n_kv_heads, d_head), storage=Kw),
        Activation(; shape=(T, n_kv_heads, d_head), storage=Kw),
        bt.wk_norm,
        wl;
        eps,
    )
    positions = collect((base - 1):(base + T - 2))
    rope!(
        cpu,
        Activation(; shape=(T, n_heads, d_head), storage=Qw),
        Activation(; shape=(T, n_kv_heads, d_head), storage=Kw),
        positions,
        wl;
        theta,
        inv_freq,
        interleaved=G._tensors_rope_interleaved(tensors),
        rotary_dim,
    )
    G._kv_write_rows!(kc[bi].storage, Kw, base)
    G._kv_write_rows!(vc[bi].storage, Vw, base)

    window = G._block_window(bt)
    kb = KA.get_backend(Qw)
    total_qh = n_heads * d_head
    multi_ok = T > 1 && _lava_window_fused() &&
        kc[bi].storage isa Lava.LavaArray && vc[bi].storage isa Lava.LavaArray &&
        _lava_attn_decode_multi!(
            Aw, Qw, kc[bi].storage, vc[bi].storage,
            n_heads, d_head, group, base, T, window; shared,
        )
    if !multi_ok
        qt = T == 1 ? Qw : G._window_shared(W.q, shared, :attn_q1, (1, n_heads, d_head))
        at = T == 1 ? Aw : G._window_shared(W.q, shared, :attn_a1, (1, n_heads, d_head))
        for t in 1:T
            K = base + t - 1
            if T > 1
                _lava_copy_3d_row_in_kernel!(kb)(
                    qt,
                    Qw,
                    Int(t),
                    n_heads,
                    d_head,
                    total_qh;
                    ndrange=total_qh,
                    workgroupsize=_LAVA_WG1,
                )
            end
            ok = if window > 0 && window < K
                _attention_decode_window_device!(
                    cpu,
                    at,
                    qt,
                    kc[bi].storage,
                    vc[bi].storage,
                    n_heads,
                    d_head,
                    group,
                    K,
                    window,
                )
            else
                _attention_decode_device!(
                    cpu,
                    at,
                    qt,
                    kc[bi].storage,
                    vc[bi].storage,
                    n_heads,
                    d_head,
                    group,
                    K,
                )
            end
            if !ok
                kd = G._kv_dense(kc[bi].storage, K)
                vd = G._kv_dense(vc[bi].storage, K)
                k_full = if group == 1
                    Activation(; shape=(K, n_kv_heads, d_head), storage=kd)
                else
                    ks = G._window_shared(W.q, shared, :attn_kf, (K, n_heads, d_head))
                    ka = Activation(; shape=(K, n_heads, d_head), storage=ks)
                    _repeat_heads!(ka, Activation(; shape=(K, n_kv_heads, d_head), storage=kd), group)
                    ka
                end
                v_full = if group == 1
                    Activation(; shape=(K, n_kv_heads, d_head), storage=vd)
                else
                    vs = G._window_shared(W.q, shared, :attn_vf, (K, n_heads, d_head))
                    va = Activation(; shape=(K, n_heads, d_head), storage=vs)
                    _repeat_heads!(va, Activation(; shape=(K, n_kv_heads, d_head), storage=vd), group)
                    va
                end
                sc = zeros_like((1, K))
                sp = zeros_like((1, K))
                _attention_heads!(
                    cpu,
                    at,
                    Activation(; shape=(1, K), storage=sc),
                    Activation(; shape=(1, K), storage=sp),
                    qt,
                    k_full.storage,
                    v_full.storage,
                    n_heads,
                    d_head,
                    1,
                    K,
                    wl;
                    window,
                )
                G._release_storage!(sc)
                G._release_storage!(sp)
                kd === kc[bi].storage || G._release_storage!(kd)
                vd === vc[bi].storage || G._release_storage!(vd)
            end
            if T > 1
                _lava_copy_3d_row_out_kernel!(kb)(
                    Aw,
                    Int(t),
                    at,
                    n_heads,
                    d_head,
                    total_qh;
                    ndrange=total_qh,
                    workgroupsize=_LAVA_WG1,
                )
            end
        end
    end
    _merge_heads!(
        Activation(; shape=size(W.attn_merged), storage=W.attn_merged),
        Activation(; shape=(T, n_heads, d_head), storage=Aw),
        n_heads,
        d_head,
    )
    head_gated && G._head_gate_mul!(cpu, W.attn_merged, GH, d_head)
    return true
end
