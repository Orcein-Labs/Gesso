# Device-resident DFlash2-Q8_0 context encoder, causal block drafter, and
# 2-stage GPU top-k=16 logit reduction for Qwen4exp on Lava.
#
# VRAM discipline on 8 GiB RTX 5060: uploads only the 5-layer Q8_0 transformer,
# fc, norms (~280 MiB) + 5-layer F32 KV cache (~20 MiB); reuses dm.dev["output.weight"]
# for lm_head and keeps selector tables (128.8 MiB) on CPU, downloading only
# t_draft (<= 56 KiB) + topk_out (<= 896 B) per draft block.

struct LavaQ4DFlash2Layer{P, PKV, PC}
    attn_norm::Lava.LavaArray{Float32, 1}
    attn_conv_proj::PC
    attn_conv_base::Lava.LavaArray{Float32, 3}
    wq::P
    wk::PKV
    wv::PKV
    q_norm::Lava.LavaArray{Float32, 1}
    k_norm::Lava.LavaArray{Float32, 1}
    wo::P
    ffn_norm::Lava.LavaArray{Float32, 1}
    ffn_conv_proj::PC
    ffn_conv_base::Lava.LavaArray{Float32, 3}
    gate::P
    up::P
    down::P
end

mutable struct LavaQ4DFlash2{P, PKV, PC, EMB}
    dim::Int
    n_target::Int
    n_layers::Int
    n_heads::Int
    n_kv_heads::Int
    d_head::Int
    group::Int
    ff_dim::Int
    conv_k::Int
    conv_g::Int
    ng::Int
    block_size::Int
    mask_token::Int
    window::Int
    causal::Bool
    top_k::Int
    vocab::Int
    ctx::Int
    eps::Float32
    have::Int

    fc::P
    enc_norm::Lava.LavaArray{Float32, 1}
    output_norm::Lava.LavaArray{Float32, 1}
    layers::Vector{LavaQ4DFlash2Layer{P, PKV, PC}}
    freq::Lava.LavaArray{Float32, 1}
    kc::Vector{Lava.LavaArray{Float32, 2}}
    vc::Vector{Lava.LavaArray{Float32, 2}}

    host_emb::EMB
    mask_dev::Lava.LavaArray{Float32, 1}
    anchor_bar::Lava.LavaArray{Float32, 1}
    anchor_ptr::Ptr{Float32}
    anchor_host::Vector{Float32}

    nchunks::Int
    topk_s1_val::Lava.LavaArray{Float32, 3}
    topk_s1_id::Lava.LavaArray{Int32, 3}
    topk_out_val::Lava.LavaArray{Float32, 2}
    topk_out_id::Lava.LavaArray{Int32, 2}
    topk_val_ptr::Ptr{Float32}
    topk_id_ptr::Ptr{Int32}
    topk_val_host::Matrix{Float32}
    topk_id_host::Matrix{Int32}

    scratch::Dict{Tuple{Symbol, Int, Int}, Lava.LavaArray{Float32, 2}}
end

function _df2_q4_buf(gdf::LavaQ4DFlash2, tag::Symbol, dims::Tuple{Int, Int})
    key = (tag, dims[1], dims[2])
    a = get(gdf.scratch, key, nothing)
    if a === nothing
        a = Lava.LavaArray{Float32}(undef, dims[1], dims[2])
        gdf.scratch[key] = a
    end
    return a
end

function _df2_q4_gemm!(Y::Lava.LavaArray{Float32, 2}, X::Lava.LavaArray{Float32, 2}, w::LavaDenseQuant; xt=nothing)
    return _lq_gemv!(Y, X, w; xt)
end

function _df2_q4_gemm!(Y::Lava.LavaArray{Float32, 2}, X::Lava.LavaArray{Float32, 2}, w::Lava.LavaArray{Float32, 2}; xt=nothing)
    return _q4x_gemm!(Y, X, w; xt)
end

function _df2_stage_anchor!(dst::Vector{Float32}, emb, tok0::Int)
    if emb isa Gesso.Inference.QuantMatrix
        Gesso.Inference._ggml_dequant!(dst, emb.data, emb.offset0 + tok0 * emb.row_bytes, emb.ggml_type, emb.ne0)
    else
        mat = emb::AbstractMatrix
        row = tok0 + 1
        @inbounds for i in eachindex(dst)
            dst[i] = Float32(mat[row, i])
        end
    end
    return dst
end

@kernel cpu=false function _df2_q4_add_kernel!(y, a, b, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    @inbounds y[i] = a[i] + b[i]
end

@kernel cpu=false function _df2_q4_fill_block_emb_kernel!(dst, anchor, mask, B::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    b = (i - 1) % B + 1
    c = (i - 1) ÷ B + 1
    a = @inbounds anchor[c]
    m = @inbounds mask[c]
    @inbounds dst[b, c] = b == 1 ? a : m
end

@kernel cpu=false function _df2_q4_slice_rows_kernel!(dst, src, off_row::Int, T_out::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T_out + 1
    c = (i - 1) ÷ T_out + 1
    @inbounds dst[t, c] = src[off_row + t, c]
end

# Causal per-row dynamic depthwise conv matching dflash_draft.jl:_dflash_conv!.
@kernel cpu=false function _df2_q4_causal_conv_kernel!(
    out,
    hid,
    dyn,
    base,
    side::Int,
    K::Int,
    G::Int,
    ng::Int,
    B::Int,
    n::Int,
)
    i = @index(Global, Linear)
    i <= n || return
    b = (i - 1) % B + 1
    c = (i - 1) ÷ B + 1
    grp = (c - 1) ÷ G
    kmax = min(K, B) - 1
    acc = 0.0f0
    @inbounds for a in 0:kmax
        b - a >= 1 || break
        w = dyn[b, 1 + grp + ng * (a + K * side)] + base[c, a + 1, side + 1]
        acc += w * hid[b - a, c]
    end
    @inbounds out[b, c] = acc
end

# Sliding-window causal/non-causal DFlash block GQA attention for hd == 128.
# One 64-lane workgroup per (block row i, query head h), matching _q4x_attn_sg_kernel!.
@kernel cpu=false function _df2_q4_block_attn_kernel!(
    out,
    q,
    kb,
    vb,
    kc,
    vc,
    scale::Float32,
    grp::Int,
    hd::Int,
    L::Int,
    B::Int,
    win::Int,
    causal::Bool,
)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    i = (g - 1) % B + 1
    h = (g - 1) ÷ B
    kb_off = (h ÷ grp) * hd
    qb_off = h * hd

    qp = L + i - 2
    r_lo = max(1, qp - win + 2)
    j_hi = causal ? i : B

    part = @localmem Float32 (64,)
    sgs = Lava.subgroup_size()
    sgid = (tl - 1) ÷ sgs
    nsg = 64 ÷ sgs
    lane0 = Lava.subgroup_lane() == 0

    d1 = tl
    d2 = tl + 64
    @inbounds begin
        q1 = q[i, qb_off + d1]
        q2 = q[i, qb_off + d2]
    end
    o1 = 0.0f0
    o2 = 0.0f0
    mx = -Inf32
    z = 0.0f0

    @inbounds for u in r_lo:(L - 1)
        k1 = kc[u, kb_off + d1]
        k2 = kc[u, kb_off + d2]
        red = Lava.subgroup_add(q1 * k1 + q2 * k2)
        if lane0
            part[sgid + 1] = red
        end
        @synchronize()
        tot = 0.0f0
        for si in 1:nsg
            tot += part[si]
        end
        sc = tot * scale
        new_mx = max(mx, sc)
        alpha = z == 0.0f0 ? 0.0f0 : exp(mx - new_mx)
        w = exp(sc - new_mx)
        z = z * alpha + w
        mx = new_mx
        v1 = vc[u, kb_off + d1]
        v2 = vc[u, kb_off + d2]
        o1 = o1 * alpha + w * v1
        o2 = o2 * alpha + w * v2
        @synchronize()
    end

    @inbounds for j in 1:j_hi
        k1 = kb[j, kb_off + d1]
        k2 = kb[j, kb_off + d2]
        red = Lava.subgroup_add(q1 * k1 + q2 * k2)
        if lane0
            part[sgid + 1] = red
        end
        @synchronize()
        tot = 0.0f0
        for si in 1:nsg
            tot += part[si]
        end
        sc = tot * scale
        new_mx = max(mx, sc)
        alpha = z == 0.0f0 ? 0.0f0 : exp(mx - new_mx)
        w = exp(sc - new_mx)
        z = z * alpha + w
        mx = new_mx
        v1 = vb[j, kb_off + d1]
        v2 = vb[j, kb_off + d2]
        o1 = o1 * alpha + w * v1
        o2 = o2 * alpha + w * v2
        @synchronize()
    end

    invz = 1.0f0 / z
    @inbounds begin
        out[i, qb_off + d1] = o1 * invz
        out[i, qb_off + d2] = o2 * invz
    end
end

# 2-stage exact GPU top-k reduction (lower 0-based token ID wins ties).
# Workgroup = 256 threads, chunk_sz <= 1024 (4 register slots per thread).
@kernel cpu=false function _df2_topk_stage1_kernel!(
    s1_val,
    s1_id,
    lg,
    vocab::Int,
    chunk_sz::Int,
    nchunks::Int,
    K::Int,
    row_off::Int,
)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    c = (g - 1) % nchunks + 1
    r = (g - 1) ÷ nchunks + 1
    r_lg = row_off + r

    sgs = Int(Lava.subgroup_size())
    wid = (tl - 1) ÷ sgs
    lane = (tl - 1) & (sgs - 1)
    nwarps = 256 ÷ sgs

    sh_v = @localmem Float32 (8,)
    sh_id = @localmem UInt32 (8,)
    sh_bv = @localmem Float32 (1,)
    sh_bid = @localmem UInt32 (1,)

    v_start = (c - 1) * chunk_sz + 1
    v_end = min(vocab, c * chunk_sz)

    i1 = v_start + (tl - 1)
    i2 = i1 + 256
    i3 = i1 + 512
    i4 = i1 + 768

    @inbounds begin
        v1 = i1 <= v_end ? lg[r_lg, i1] : -Inf32
        id1 = i1 <= v_end ? UInt32(i1 - 1) : typemax(UInt32)
        v2 = i2 <= v_end ? lg[r_lg, i2] : -Inf32
        id2 = i2 <= v_end ? UInt32(i2 - 1) : typemax(UInt32)
        v3 = i3 <= v_end ? lg[r_lg, i3] : -Inf32
        id3 = i3 <= v_end ? UInt32(i3 - 1) : typemax(UInt32)
        v4 = i4 <= v_end ? lg[r_lg, i4] : -Inf32
        id4 = i4 <= v_end ? UInt32(i4 - 1) : typemax(UInt32)
    end

    @inbounds for k in 1:K
        tv = v1
        tid = id1
        if v2 > tv || (v2 == tv && id2 < tid)
            tv = v2; tid = id2
        end
        if v3 > tv || (v3 == tv && id3 < tid)
            tv = v3; tid = id3
        end
        if v4 > tv || (v4 == tv && id4 < tid)
            tv = v4; tid = id4
        end

        wv = Lava.subgroup_max(tv)
        wid_id = Lava.subgroup_min(tv == wv ? tid : typemax(UInt32))
        if lane == 0
            sh_v[wid + 1] = wv
            sh_id[wid + 1] = wid_id
        end
        @synchronize()

        if wid == 0
            lv = lane < nwarps ? sh_v[lane + 1] : -Inf32
            lid = lane < nwarps ? sh_id[lane + 1] : typemax(UInt32)
            gv = Lava.subgroup_max(lv)
            gid = Lava.subgroup_min(lv == gv ? lid : typemax(UInt32))
            if lane == 0
                sh_bv[1] = gv
                sh_bid[1] = gid
            end
        end
        @synchronize()

        gv = sh_bv[1]
        gid = sh_bid[1]
        id1 == gid && (v1 = -Inf32; id1 = typemax(UInt32))
        id2 == gid && (v2 = -Inf32; id2 = typemax(UInt32))
        id3 == gid && (v3 = -Inf32; id3 = typemax(UInt32))
        id4 == gid && (v4 = -Inf32; id4 = typemax(UInt32))

        if tl == 1
            s1_val[k, c, r] = gv
            s1_id[k, c, r] = Int32(gid)
        end
    end
end

@kernel cpu=false function _df2_topk_stage2_kernel!(
    out_val,
    out_id,
    s1_val,
    s1_id,
    nchunks::Int,
    K::Int,
)
    tl = @index(Local, Linear)
    r = @index(Group, Linear)

    sgs = Int(Lava.subgroup_size())
    wid = (tl - 1) ÷ sgs
    lane = (tl - 1) & (sgs - 1)
    nwarps = 256 ÷ sgs

    sh_v = @localmem Float32 (8,)
    sh_id = @localmem UInt32 (8,)
    sh_bv = @localmem Float32 (1,)
    sh_bid = @localmem UInt32 (1,)

    ptr = 1
    has_chunk = tl <= nchunks
    @inbounds begin
        cv = has_chunk ? s1_val[1, tl, r] : -Inf32
        cid = has_chunk ? UInt32(s1_id[1, tl, r]) : typemax(UInt32)
    end

    @inbounds for k in 1:K
        wv = Lava.subgroup_max(cv)
        wid_id = Lava.subgroup_min(cv == wv ? cid : typemax(UInt32))
        if lane == 0
            sh_v[wid + 1] = wv
            sh_id[wid + 1] = wid_id
        end
        @synchronize()

        if wid == 0
            lv = lane < nwarps ? sh_v[lane + 1] : -Inf32
            lid = lane < nwarps ? sh_id[lane + 1] : typemax(UInt32)
            gv = Lava.subgroup_max(lv)
            gid = Lava.subgroup_min(lv == gv ? lid : typemax(UInt32))
            if lane == 0
                sh_bv[1] = gv
                sh_bid[1] = gid
            end
        end
        @synchronize()

        gv = sh_bv[1]
        gid = sh_bid[1]
        if cid == gid
            ptr += 1
            if has_chunk && ptr <= K
                cv = s1_val[ptr, tl, r]
                cid = UInt32(s1_id[ptr, tl, r])
            else
                cv = -Inf32
                cid = typemax(UInt32)
            end
        end

        if tl == 1
            out_val[k, r] = gv
            out_id[k, r] = Int32(gid)
        end
    end
end

function _df2_upload_proj(proj::Gesso.ProjectionWeight)
    s = proj.storage
    if s isa Gesso.Inference.QuantMatrix
        _lq_eligible(s) || error("lava_dflash2_qwen4: ineligible ggml quant type $(s.ggml_type)")
        return _lq_upload(s)
    elseif s isa AbstractMatrix
        return Lava.LavaArray(Float32.(s))
    else
        error("lava_dflash2_qwen4: unsupported projection storage $(typeof(s))")
    end
end

_df2_upload_f32(arr::AbstractArray) = Lava.LavaArray(Float32.(arr))

function _df2_free_item!(::Nothing, ::Base.IdSet{Any})
    return nothing
end

function _df2_free_item!(x::Lava.LavaArray, seen::Base.IdSet{Any})
    x in seen && return nothing
    push!(seen, x)
    Lava.unsafe_free!(x)
    return nothing
end

function _df2_free_item!(x::LavaQ8Quant, seen::Base.IdSet{Any})
    _df2_free_item!(x.qs, seen)
    _df2_free_item!(x.d, seen)
    return nothing
end

function _df2_free_item!(x::LavaBlockQuant, seen::Base.IdSet{Any})
    _df2_free_item!(x.data_u32, seen)
    _df2_free_item!(x.data, seen)
    return nothing
end

function _df2_free_item!(x::LavaQ4DFlash2Layer, seen::Base.IdSet{Any})
    for nm in fieldnames(typeof(x))
        _df2_free_item!(getfield(x, nm), seen)
    end
    return nothing
end

function _df2_free_item!(x::AbstractVector, seen::Base.IdSet{Any})
    for el in x
        _df2_free_item!(el, seen)
    end
    return nothing
end

_df2_free_item!(x, ::Base.IdSet{Any}) = error("lava_dflash2_free!: unsupported GPU object type $(typeof(x))")

function lava_dflash2_qwen4(dfr::Gesso.Inference.DFlashDraft, dm::LavaQwen4exp; ctx::Int=dfr.ctx)
    dfr.d_head == 128 || error("lava_dflash2_qwen4: requires d_head == 128, got $(dfr.d_head)")
    dfr.shortlist === nothing || error("lava_dflash2_qwen4: shortlist drafter not supported")
    dim = dfr.fc.shape[1]
    n_target = length(dfr.target_layers)
    n_layers = length(dfr.layers)
    vocab = dfr.target.lm_head.shape[1]
    vocab <= 256 * 1024 || error("lava_dflash2_qwen4: vocab=$vocab exceeds 256*1024 stage1 limit")
    top_k = min(dfr.top_k, 16)
    max_draft = max(1, dfr.block_size - 1)
    owned = Any[]
    track(x) = (push!(owned, x); x)

    try
        fc = track(_df2_upload_proj(dfr.fc))
        P = typeof(fc)
        enc_norm = track(_df2_upload_f32(dfr.enc_norm.storage))
        output_norm = track(_df2_upload_f32(dfr.output_norm.storage))

        n_layers >= 1 || error("lava_dflash2_qwen4: empty DFlash2 layers")
        first_cp = track(_df2_upload_proj(dfr.layers[1].attn_conv_proj))
        first_wk = track(_df2_upload_proj(dfr.layers[1].wk))
        PC = typeof(first_cp)
        PKV = typeof(first_wk)
        layers = Vector{LavaQ4DFlash2Layer{P, PKV, PC}}(undef, n_layers)
        for l in 1:n_layers
            L = dfr.layers[l]
            acp = l == 1 ? first_cp : _df2_upload_proj(L.attn_conv_proj)
            wkp = l == 1 ? first_wk : _df2_upload_proj(L.wk)
            layers[l] = track(LavaQ4DFlash2Layer{P, PKV, PC}(
                _df2_upload_f32(L.attn_norm.storage),
                acp,
                _df2_upload_f32(L.attn_conv_base),
                _df2_upload_proj(L.wq),
                wkp,
                _df2_upload_proj(L.wv),
                _df2_upload_f32(L.q_norm.storage),
                _df2_upload_f32(L.k_norm.storage),
                _df2_upload_proj(L.wo),
                _df2_upload_f32(L.ffn_norm.storage),
                _df2_upload_proj(L.ffn_conv_proj),
                _df2_upload_f32(L.ffn_conv_base),
                _df2_upload_proj(L.gate),
                _df2_upload_proj(L.up),
                _df2_upload_proj(L.down),
            ))
        end

        half = dfr.d_head ÷ 2
        freq_host = Float32[Float64(dfr.theta)^(-2 * i / dfr.d_head) for i in 0:(half - 1)]
        freq = track(_df2_upload_f32(freq_host))
        kv_w = dfr.n_kv_heads * dfr.d_head
        kc = [track(Lava.LavaArray{Float32}(undef, ctx, kv_w)) for _ in 1:n_layers]
        vc = [track(Lava.LavaArray{Float32}(undef, ctx, kv_w)) for _ in 1:n_layers]

        host_emb = dfr.target.embedding.storage
        mask_row = vec(Gesso.Inference._q4x_rows(host_emb, [dfr.mask_token]))
        mask_dev = track(_df2_upload_f32(mask_row))

        anchor_bar = track(Lava.LavaArray{Float32}(undef, dim; unified=true))
        anchor_ptr = Ptr{Float32}(anchor_bar.buf[].mapped_ptr + anchor_bar.offset)
        anchor_ptr != Ptr{Float32}(0) || error("lava_dflash2_qwen4: BAR anchor_bar not host-mapped")

        nchunks = 256
        topk_s1_val = track(Lava.LavaArray{Float32}(undef, top_k, nchunks, max_draft))
        topk_s1_id = track(Lava.LavaArray{Int32}(undef, top_k, nchunks, max_draft))
        topk_out_val = track(Lava.LavaArray{Float32}(undef, top_k, max_draft; unified=true))
        topk_out_id = track(Lava.LavaArray{Int32}(undef, top_k, max_draft; unified=true))
        topk_val_ptr = Ptr{Float32}(topk_out_val.buf[].mapped_ptr + topk_out_val.offset)
        topk_id_ptr = Ptr{Int32}(topk_out_id.buf[].mapped_ptr + topk_out_id.offset)
        (topk_val_ptr != Ptr{Float32}(0) && topk_id_ptr != Ptr{Int32}(0)) ||
            error("lava_dflash2_qwen4: BAR topk_out buffers not host-mapped")

        return LavaQ4DFlash2{P, PKV, PC, typeof(host_emb)}(
            dim,
            n_target,
            n_layers,
            dfr.n_heads,
            dfr.n_kv_heads,
            dfr.d_head,
            dfr.n_heads ÷ dfr.n_kv_heads,
            size(dfr.layers[1].gate.storage, 1),
            dfr.conv_kernel,
            dfr.conv_group,
            div(dim, dfr.conv_group),
            dfr.block_size,
            dfr.mask_token,
            dfr.window,
            dfr.causal,
            top_k,
            vocab,
            ctx,
            Float32(dfr.eps),
            0,
            fc,
            enc_norm,
            output_norm,
            layers,
            freq,
            kc,
            vc,
            host_emb,
            mask_dev,
            anchor_bar,
            anchor_ptr,
            Vector{Float32}(undef, dim),
            nchunks,
            topk_s1_val,
            topk_s1_id,
            topk_out_val,
            topk_out_id,
            topk_val_ptr,
            topk_id_ptr,
            Matrix{Float32}(undef, top_k, max_draft),
            Matrix{Int32}(undef, top_k, max_draft),
            Dict{Tuple{Symbol, Int, Int}, Lava.LavaArray{Float32, 2}}(),
        )
    catch
        seen = Base.IdSet{Any}()
        for item in owned
            _df2_free_item!(item, seen)
        end
        rethrow()
    end
end

function lava_dflash2_reset!(gdf::LavaQ4DFlash2)
    gdf.have = 0
    return gdf
end

function lava_dflash2_rows!(gdf::LavaQ4DFlash2, pos::Int, X_dev::Lava.LavaArray{Float32, 2}, n::Int=size(X_dev, 1))
    n == 0 && return gdf
    pos >= 1 || error("lava_dflash2_rows!: pos=$pos < 1")
    pos <= gdf.have + 1 || error("lava_dflash2_rows!: pos=$pos leaves gap after $(gdf.have)")
    pos + n - 1 <= gdf.ctx || error("lava_dflash2_rows!: $(pos + n - 1) > ctx $(gdf.ctx)")
    n <= size(X_dev, 1) || error("lava_dflash2_rows!: n=$n > rows $(size(X_dev, 1))")
    dim = gdf.dim
    width = gdf.n_target * dim
    size(X_dev, 2) == width || error("lava_dflash2_rows!: width $(size(X_dev, 2)) != $width")

    be = KA.get_backend(X_dev)
    X_use = if n == size(X_dev, 1)
        X_dev
    else
        sub = _df2_q4_buf(gdf, :df2_tap_sub, (n, width))
        _df2_q4_slice_rows_kernel!(be)(sub, X_dev, 0, n, n * width; ndrange=n * width, workgroupsize=_LH_WG)
        sub
    end

    g = _df2_q4_buf(gdf, :df2_ctx_g, (n, dim))
    _df2_q4_gemm!(g, X_use, gdf.fc)
    _q4x_dev_group_rms!(g, g, dim, gdf.enc_norm, gdf.eps)
    xt_g = n >= 2 ? _lq_get_xt(g; tag=:df2_ctx_g_xt) : g

    kv_w = gdf.n_kv_heads * gdf.d_head
    half = gdf.d_head ÷ 2
    p0 = pos - 1
    k_buf = _df2_q4_buf(gdf, :df2_ctx_k, (n, kv_w))
    v_buf = _df2_q4_buf(gdf, :df2_ctx_v, (n, kv_w))

    for l in 1:gdf.n_layers
        L = gdf.layers[l]
        _df2_q4_gemm!(k_buf, g, L.wk; xt=xt_g)
        _df2_q4_gemm!(v_buf, g, L.wv; xt=xt_g)
        _q4x_dev_group_rms!(k_buf, k_buf, gdf.d_head, L.k_norm, gdf.eps)
        _q4x_run!(_q4x_rope_kernel!, k_buf, n * gdf.n_kv_heads * half, k_buf, gdf.freq, gdf.n_kv_heads, gdf.d_head, half, n, p0)
        _q4x_run!(_q4x_kv_write_rows_kernel!, gdf.kc[l], n * kv_w, gdf.kc[l], k_buf, p0, n)
        _q4x_run!(_q4x_kv_write_rows_kernel!, gdf.vc[l], n * kv_w, gdf.vc[l], v_buf, p0, n)
    end
    gdf.have = pos + n - 1
    return gdf
end

function _df2_q4_block_hidden!(gdf::LavaQ4DFlash2, ids::AbstractVector{Int}, n_draft::Int)
    L = length(ids)
    B = n_draft + 1
    dim = gdf.dim
    q_w = gdf.n_heads * gdf.d_head
    kv_w = gdf.n_kv_heads * gdf.d_head
    half = gdf.d_head ÷ 2
    p0 = L - 1
    conv_w = 2 * gdf.conv_k * gdf.ng
    scale = Float32(1 / sqrt(gdf.d_head))
    be = KA.get_backend(gdf.mask_dev)

    # Upload only anchor token's embedding via BAR; mask embedding stays device-resident.
    _df2_stage_anchor!(gdf.anchor_host, gdf.host_emb, ids[L])
    Lava.wait_for_write(gdf.anchor_bar.buf[])
    GC.@preserve gdf unsafe_copyto!(gdf.anchor_ptr, pointer(gdf.anchor_host), dim)

    inpL = _df2_q4_buf(gdf, :df2_inpL, (B, dim))
    _df2_q4_fill_block_emb_kernel!(be)(inpL, gdf.anchor_bar, gdf.mask_dev, B, B * dim; ndrange=B * dim, workgroupsize=_LH_WG)

    nn = _df2_q4_buf(gdf, :df2_nn, (B, dim))
    ad = _df2_q4_buf(gdf, :df2_ad, (B, conv_w))
    conv_out = _df2_q4_buf(gdf, :df2_conv_out, (B, dim))
    qb = _df2_q4_buf(gdf, :df2_q, (B, q_w))
    kb = _df2_q4_buf(gdf, :df2_kb, (B, kv_w))
    vb = _df2_q4_buf(gdf, :df2_vb, (B, kv_w))
    att = _df2_q4_buf(gdf, :df2_att, (B, q_w))
    o = _df2_q4_buf(gdf, :df2_o, (B, dim))
    ffn_inp = _df2_q4_buf(gdf, :df2_ffn_inp, (B, dim))
    gt = _df2_q4_buf(gdf, :df2_gt, (B, gdf.ff_dim))
    up = _df2_q4_buf(gdf, :df2_up, (B, gdf.ff_dim))
    act = _df2_q4_buf(gdf, :df2_act, (B, gdf.ff_dim))
    y = _df2_q4_buf(gdf, :df2_y, (B, dim))

    for l in 1:gdf.n_layers
        lay = gdf.layers[l]
        _q4x_dev_group_rms!(nn, inpL, dim, lay.attn_norm, gdf.eps)
        _df2_q4_gemm!(ad, nn, lay.attn_conv_proj)
        _df2_q4_causal_conv_kernel!(be)(conv_out, nn, ad, lay.attn_conv_base, 0, gdf.conv_k, gdf.conv_g, gdf.ng, B, B * dim;
                                        ndrange=B * dim, workgroupsize=_LH_WG)

        xt_c = _lq_get_xt(conv_out; tag=:df2_c_xt)
        _df2_q4_gemm!(qb, conv_out, lay.wq; xt=xt_c)
        _df2_q4_gemm!(kb, conv_out, lay.wk; xt=xt_c)
        _df2_q4_gemm!(vb, conv_out, lay.wv; xt=xt_c)

        _q4x_dev_group_rms!(qb, qb, gdf.d_head, lay.q_norm, gdf.eps)
        _q4x_dev_group_rms!(kb, kb, gdf.d_head, lay.k_norm, gdf.eps)
        _q4x_run!(_q4x_rope_kernel!, qb, B * gdf.n_heads * half, qb, gdf.freq, gdf.n_heads, gdf.d_head, half, B, p0)
        _q4x_run!(_q4x_rope_kernel!, kb, B * gdf.n_kv_heads * half, kb, gdf.freq, gdf.n_kv_heads, gdf.d_head, half, B, p0)

        _df2_q4_block_attn_kernel!(be)(
            att, qb, kb, vb, gdf.kc[l], gdf.vc[l],
            scale, gdf.group, gdf.d_head, L, B, gdf.window, gdf.causal;
            ndrange=64 * B * gdf.n_heads, workgroupsize=(64,),
        )
        _df2_q4_gemm!(o, att, lay.wo)
        _df2_q4_causal_conv_kernel!(be)(conv_out, o, ad, lay.attn_conv_base, 1, gdf.conv_k, gdf.conv_g, gdf.ng, B, B * dim;
                                        ndrange=B * dim, workgroupsize=_LH_WG)
        _df2_q4_add_kernel!(be)(ffn_inp, conv_out, inpL, B * dim; ndrange=B * dim, workgroupsize=_LH_WG)

        _q4x_dev_group_rms!(nn, ffn_inp, dim, lay.ffn_norm, gdf.eps)
        _df2_q4_gemm!(ad, nn, lay.ffn_conv_proj)
        _df2_q4_causal_conv_kernel!(be)(conv_out, nn, ad, lay.ffn_conv_base, 0, gdf.conv_k, gdf.conv_g, gdf.ng, B, B * dim;
                                        ndrange=B * dim, workgroupsize=_LH_WG)

        xt_f = _lq_get_xt(conv_out; tag=:df2_f_xt)
        _df2_q4_gemm!(gt, conv_out, lay.gate; xt=xt_f)
        _df2_q4_gemm!(up, conv_out, lay.up; xt=xt_f)
        _q4x_run!(_q4x_swiglu_kernel!, act, B * gdf.ff_dim, act, gt, up)
        _df2_q4_gemm!(y, act, lay.down)
        _df2_q4_causal_conv_kernel!(be)(conv_out, y, ad, lay.ffn_conv_base, 1, gdf.conv_k, gdf.conv_g, gdf.ng, B, B * dim;
                                        ndrange=B * dim, workgroupsize=_LH_WG)
        _df2_q4_add_kernel!(be)(inpL, conv_out, ffn_inp, B * dim; ndrange=B * dim, workgroupsize=_LH_WG)
    end

    t_norm = _df2_q4_buf(gdf, :df2_t_norm, (B, dim))
    _q4x_dev_group_rms!(t_norm, inpL, dim, gdf.output_norm, gdf.eps)
    t_draft = _df2_q4_buf(gdf, :df2_t_draft, (n_draft, dim))
    _df2_q4_slice_rows_kernel!(be)(t_draft, t_norm, 1, n_draft, n_draft * dim; ndrange=n_draft * dim, workgroupsize=_LH_WG)
    return t_draft
end

function lava_dflash2_topk!(gdf::LavaQ4DFlash2, lg_dev::Lava.LavaArray{Float32, 2}, n_draft::Int; row_off::Int=0)
    K = gdf.top_k
    chunk_sz = cld(gdf.vocab, gdf.nchunks)
    be = KA.get_backend(lg_dev)
    _df2_topk_stage1_kernel!(be)(
        gdf.topk_s1_val, gdf.topk_s1_id, lg_dev, gdf.vocab, chunk_sz, gdf.nchunks, K, row_off;
        ndrange=gdf.nchunks * n_draft * 256, workgroupsize=(256,),
    )
    _df2_topk_stage2_kernel!(be)(
        gdf.topk_out_val, gdf.topk_out_id, gdf.topk_s1_val, gdf.topk_s1_id, gdf.nchunks, K;
        ndrange=n_draft * 256, workgroupsize=(256,),
    )
    return gdf.topk_out_id, gdf.topk_out_val
end

function lava_dflash2_draft!(
    gdf::LavaQ4DFlash2,
    dfr::Gesso.Inference.DFlashDraft,
    dm::LavaQwen4exp,
    ids::AbstractVector{Int},
    k::Int;
    p_min::Real=0.0,
    n_min::Int=0,
)
    L = length(ids)
    L >= 1 || error("lava_dflash2_draft!: empty ids")
    gdf.have >= L - 1 || error("lava_dflash2_draft!: context ends at $(gdf.have), need $(L - 1)")
    n_draft = min(k, gdf.block_size - 1, gdf.ctx - L)
    n_draft <= 0 && return Int[]

    t_draft_dev = _df2_q4_block_hidden!(gdf, ids, n_draft)
    if n_draft == 7
        t_norm_dev = _df2_q4_buf(gdf, :df2_t_norm, (8, gdf.dim))
        lg_dev = _q4x_dmm(dm, t_norm_dev, "output.weight", :df2_logits8, true)
        lava_dflash2_topk!(gdf, lg_dev, n_draft; row_off=1)
    else
        lg_dev = _q4x_dmm(dm, t_draft_dev, "output.weight", :df2_logits, true)
        lava_dflash2_topk!(gdf, lg_dev, n_draft; row_off=0)
    end

    t_draft_host = Array(t_draft_dev)
    KA.synchronize(KALava())

    K = gdf.top_k
    n_elem = K * n_draft
    GC.@preserve gdf begin
        unsafe_copyto!(pointer(gdf.topk_id_host), gdf.topk_id_ptr, n_elem)
        unsafe_copyto!(pointer(gdf.topk_val_host), gdf.topk_val_ptr, n_elem)
    end
    return Gesso.Inference.dflash_draft_topk!(
        dfr, ids, t_draft_host,
        view(gdf.topk_id_host, 1:K, 1:n_draft),
        view(gdf.topk_val_host, 1:K, 1:n_draft);
        p_min, n_min,
    )
end

function lava_dflash2_free!(gdf::LavaQ4DFlash2)
    KA.synchronize(KALava())
    seen = Base.IdSet{Any}()
    for x in (
        gdf.fc, gdf.enc_norm, gdf.output_norm, gdf.layers,
        gdf.freq, gdf.kc, gdf.vc, gdf.mask_dev, gdf.anchor_bar,
        gdf.topk_s1_val, gdf.topk_s1_id, gdf.topk_out_val, gdf.topk_out_id,
    )
        _df2_free_item!(x, seen)
    end
    for v in values(gdf.scratch)
        _df2_free_item!(v, seen)
    end
    empty!(gdf.scratch)
    return nothing
end
