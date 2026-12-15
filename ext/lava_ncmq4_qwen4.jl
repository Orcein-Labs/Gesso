# Device-resident NCMQ4-S1 Dense Tied-Loop Drafter + Phase-A Inline Capture Kernels.
#
# Layout:
#   - 3 physical layers blk.{0,1,2} (GQA + Q/K-norm + NeoX RoPE + SwiGLU; zero conv/selector)
#   - Persistent context KV in Float16 per physical layer: 3 x 2 x (ctx, nkv*hd) = 6.0 MiB at ctx=2048
#   - Schedule: x = blk0(emb_proj(emb(block)));
#               for k in 1:K: x = blk2(blk1(x + loop_emb[:, k]));
#               h = up_proj(output_norm(x))[2:B, :]
#   - Readout: Step 1a CPU ShortlistHead (<= 56 KiB D2H); optional Step 1b GPU shortlist
#   - Phase-A Inline Capture: GPU int8 + per-(row, layer) F32 scale tap quantizer (10.26 KB/tok)
#     and GPU top-32 teacher logit reducer (192 B/tok).

struct LavaNCMQ4Layer{P, PKV}
    attn_norm::Lava.LavaArray{Float32, 1}
    wq::P
    wk::PKV
    wv::PKV
    q_norm::Lava.LavaArray{Float32, 1}
    k_norm::Lava.LavaArray{Float32, 1}
    wo::P
    ffn_norm::Lava.LavaArray{Float32, 1}
    gate::P
    up::P
    down::P
end

mutable struct LavaNCMQ4{P, PKV, PE, PU, EMB}
    dim::Int
    target_dim::Int
    n_target::Int
    n_heads::Int
    n_kv_heads::Int
    d_head::Int
    group::Int
    ff_dim::Int
    block_size::Int
    mask_token::Int
    window::Int
    causal::Bool
    loops::Int
    top_k::Int
    ctx::Int
    eps::Float32
    have::Int

    fc::P
    enc_norm::Lava.LavaArray{Float32, 1}
    emb_proj::PE
    layers::Vector{LavaNCMQ4Layer{P, PKV}}
    loop_emb::Lava.LavaArray{Float32, 2}
    output_norm::Lava.LavaArray{Float32, 1}
    up_proj::PU
    freq::Lava.LavaArray{Float32, 1}
    kc::Vector{Lava.LavaArray{Float16, 2}}
    vc::Vector{Lava.LavaArray{Float16, 2}}

    host_emb::EMB
    mask_dev::Lava.LavaArray{Float32, 1}
    anchor_bar::Lava.LavaArray{Float32, 1}
    anchor_ptr::Ptr{Float32}
    anchor_host::Vector{Float32}
    h_host::Matrix{Float32}

    scratch::Dict{Tuple{Symbol, Int, Int}, Lava.LavaArray{Float32, 2}}
end

function _ncm_q4_buf(gn::LavaNCMQ4, tag::Symbol, dims::Tuple{Int, Int})
    key = (tag, dims[1], dims[2])
    a = get(gn.scratch, key, nothing)
    if a === nothing
        a = Lava.LavaArray{Float32}(undef, dims[1], dims[2])
        gn.scratch[key] = a
    end
    return a
end

@kernel cpu=false function _ncmq4_kv_write_f16_kernel!(dst, src, p0::Int, n_rows::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    r = (i - 1) % n_rows + 1
    c = (i - 1) ÷ n_rows + 1
    @inbounds dst[p0 + r, c] = Float16(src[r, c])
end

@kernel cpu=false function _ncmq4_add_loop_emb_kernel!(x, le, k::Int, B::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    b = (i - 1) % B + 1
    c = (i - 1) ÷ B + 1
    @inbounds x[b, c] += le[c, k]
end

# Subgroup online-softmax GQA block attention reading Float16 persistent context KV
# and Float32 in-block KV for any even head dim <= 128.
@kernel cpu=false function _ncmq4_block_attn_f16_kernel!(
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
    has1 = d1 <= hd
    has2 = d2 <= hd
    @inbounds begin
        q1 = has1 ? q[i, qb_off + d1] : 0.0f0
        q2 = has2 ? q[i, qb_off + d2] : 0.0f0
    end
    o1 = 0.0f0
    o2 = 0.0f0
    mx = -Inf32
    z = 0.0f0

    @inbounds for u in r_lo:(L - 1)
        k1 = has1 ? Float32(kc[u, kb_off + d1]) : 0.0f0
        k2 = has2 ? Float32(kc[u, kb_off + d2]) : 0.0f0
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
        v1 = has1 ? Float32(vc[u, kb_off + d1]) : 0.0f0
        v2 = has2 ? Float32(vc[u, kb_off + d2]) : 0.0f0
        o1 = o1 * alpha + w * v1
        o2 = o2 * alpha + w * v2
        @synchronize()
    end

    @inbounds for j in 1:j_hi
        k1 = has1 ? kb[j, kb_off + d1] : 0.0f0
        k2 = has2 ? kb[j, kb_off + d2] : 0.0f0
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
        v1 = has1 ? vb[j, kb_off + d1] : 0.0f0
        v2 = has2 ? vb[j, kb_off + d2] : 0.0f0
        o1 = o1 * alpha + w * v1
        o2 = o2 * alpha + w * v2
        @synchronize()
    end

    invz = 1.0f0 / z
    @inbounds begin
        has1 && (out[i, qb_off + d1] = o1 * invz)
        has2 && (out[i, qb_off + d2] = o2 * invz)
    end
end

function _ncmq4_free_item!(x::LavaNCMQ4Layer, seen::Base.IdSet{Any})
    for nm in fieldnames(typeof(x))
        _df2_free_item!(getfield(x, nm), seen)
    end
    return nothing
end

function _ncmq4_free_vec_layers!(layers::Vector{<:LavaNCMQ4Layer}, seen::Base.IdSet{Any})
    for lay in layers
        _ncmq4_free_item!(lay, seen)
    end
    return nothing
end

function _ncmq4_stage_vec!(dst::Vector{Float32}, emb, tok0::Int)
    return _df2_stage_anchor!(dst, emb, tok0)
end

function lava_ncmq4_qwen4(ncm::Gesso.Inference.NCMQ4Draft; ctx::Int=ncm.ctx)
    ncm.d_head <= 128 && iseven(ncm.d_head) ||
        error("lava_ncmq4_qwen4: requires even d_head <= 128, got $(ncm.d_head)")
    dim = ncm.fc.shape[1]
    target_dim = ncm.emb_proj.shape[2]
    n_target = length(ncm.target_layers)
    max_draft = max(1, ncm.block_size - 1)
    owned = Any[]
    track(x) = (push!(owned, x); x)

    try
        fc = track(_df2_upload_proj(ncm.fc))
        P = typeof(fc)
        enc_norm = track(_df2_upload_f32(ncm.enc_norm.storage))
        emb_proj = track(_df2_upload_proj(ncm.emb_proj))
        PE = typeof(emb_proj)
        output_norm = track(_df2_upload_f32(ncm.output_norm.storage))
        up_proj = track(_df2_upload_proj(ncm.up_proj))
        PU = typeof(up_proj)
        loop_emb = track(_df2_upload_f32(ncm.loop_emb))

        first_wk = track(_df2_upload_proj(ncm.layers[1].wk))
        PKV = typeof(first_wk)
        layers = Vector{LavaNCMQ4Layer{P, PKV}}(undef, 3)
        for l in 1:3
            L = ncm.layers[l]
            wkp = l == 1 ? first_wk : _df2_upload_proj(L.wk)
            lay = LavaNCMQ4Layer{P, PKV}(
                _df2_upload_f32(L.attn_norm.storage),
                _df2_upload_proj(L.wq),
                wkp,
                _df2_upload_proj(L.wv),
                _df2_upload_f32(L.q_norm.storage),
                _df2_upload_f32(L.k_norm.storage),
                _df2_upload_proj(L.wo),
                _df2_upload_f32(L.ffn_norm.storage),
                _df2_upload_proj(L.gate),
                _df2_upload_proj(L.up),
                _df2_upload_proj(L.down),
            )
            push!(owned, lay.attn_norm, lay.wq, lay.wk, lay.wv, lay.q_norm, lay.k_norm, lay.wo,
                  lay.ffn_norm, lay.gate, lay.up, lay.down)
            layers[l] = lay
        end

        half = ncm.d_head ÷ 2
        freq_host = Float32[Float64(ncm.theta)^(-2 * i / ncm.d_head) for i in 0:(half - 1)]
        freq = track(_df2_upload_f32(freq_host))

        kv_w = ncm.n_kv_heads * ncm.d_head
        kc = [track(Lava.LavaArray{Float16}(undef, ctx, kv_w)) for _ in 1:3]
        vc = [track(Lava.LavaArray{Float16}(undef, ctx, kv_w)) for _ in 1:3]

        host_emb = ncm.target.embedding.storage
        mask_host = Vector{Float32}(undef, target_dim)
        _ncmq4_stage_vec!(mask_host, host_emb, ncm.mask_token)
        mask_dev = track(_df2_upload_f32(mask_host))

        anchor_bar = track(Lava.LavaArray{Float32}(undef, target_dim; unified=true))
        anchor_ptr = Ptr{Float32}(anchor_bar.buf[].mapped_ptr + anchor_bar.offset)
        anchor_ptr != Ptr{Float32}(0) || error("lava_ncmq4_qwen4: BAR anchor_bar not host-mapped")

        return LavaNCMQ4{P, PKV, PE, PU, typeof(host_emb)}(
            dim,
            target_dim,
            n_target,
            ncm.n_heads,
            ncm.n_kv_heads,
            ncm.d_head,
            ncm.n_heads ÷ ncm.n_kv_heads,
            ncm.layers[1].gate.shape[1],
            ncm.block_size,
            ncm.mask_token,
            ncm.window,
            ncm.causal,
            ncm.loops,
            ncm.top_k,
            ctx,
            Float32(ncm.eps),
            0,
            fc,
            enc_norm,
            emb_proj,
            layers,
            loop_emb,
            output_norm,
            up_proj,
            freq,
            kc,
            vc,
            host_emb,
            mask_dev,
            anchor_bar,
            anchor_ptr,
            Vector{Float32}(undef, target_dim),
            Matrix{Float32}(undef, max_draft, target_dim),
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

_ncmq4_dev_item_bytes(::Nothing, ::Base.IdSet{Any})::Int = 0
function _ncmq4_dev_item_bytes(x::Lava.LavaArray, seen::Base.IdSet{Any})::Int
    x in seen && return 0
    push!(seen, x)
    return length(x) * sizeof(eltype(x))
end
function _ncmq4_dev_item_bytes(x::LavaQ8Quant, seen::Base.IdSet{Any})::Int
    return _ncmq4_dev_item_bytes(x.qs, seen) + _ncmq4_dev_item_bytes(x.d, seen)
end
function _ncmq4_dev_item_bytes(x::LavaBlockQuant, seen::Base.IdSet{Any})::Int
    return _ncmq4_dev_item_bytes(x.data_u32, seen) + _ncmq4_dev_item_bytes(x.data, seen)
end
function _ncmq4_dev_item_bytes(x::LavaNCMQ4Layer, seen::Base.IdSet{Any})::Int
    s = 0
    for nm in fieldnames(typeof(x))
        s += _ncmq4_dev_item_bytes(getfield(x, nm), seen)
    end
    return s
end
function _ncmq4_dev_item_bytes(x::AbstractVector, seen::Base.IdSet{Any})::Int
    s = 0
    for el in x
        s += _ncmq4_dev_item_bytes(el, seen)
    end
    return s
end
_ncmq4_dev_item_bytes(x, ::Base.IdSet{Any}) = error("lava_ncmq4_vram_bytes: unsupported object $(typeof(x))")

function lava_ncmq4_vram_bytes(gn::LavaNCMQ4)::Int
    seen = Base.IdSet{Any}()
    tot = 0
    for x in (
        gn.fc, gn.enc_norm, gn.emb_proj, gn.layers, gn.loop_emb,
        gn.output_norm, gn.up_proj, gn.freq, gn.kc, gn.vc, gn.mask_dev, gn.anchor_bar,
    )
        tot += _ncmq4_dev_item_bytes(x, seen)
    end
    for k in sort!(collect(keys(gn.scratch)); by = string)
        tot += _ncmq4_dev_item_bytes(gn.scratch[k], seen)
    end
    return tot
end

function lava_ncmq4_reset!(gn::LavaNCMQ4)
    gn.have = 0
    return gn
end

function lava_ncmq4_rows!(gn::LavaNCMQ4, pos::Int, X_dev::Lava.LavaArray{Float32, 2}, n::Int=size(X_dev, 1))
    n == 0 && return gn
    pos >= 1 || error("lava_ncmq4_rows!: pos=$pos < 1")
    pos <= gn.have + 1 || error("lava_ncmq4_rows!: pos=$pos leaves gap after $(gn.have)")
    pos + n - 1 <= gn.ctx || error("lava_ncmq4_rows!: $(pos + n - 1) > ctx $(gn.ctx)")
    n <= size(X_dev, 1) || error("lava_ncmq4_rows!: n=$n > rows $(size(X_dev, 1))")
    width = gn.n_target * gn.target_dim
    size(X_dev, 2) == width || error("lava_ncmq4_rows!: width $(size(X_dev, 2)) != $width")

    be = KA.get_backend(X_dev)
    X_use = if n == size(X_dev, 1)
        X_dev
    else
        sub = _ncm_q4_buf(gn, :ncm_tap_sub, (n, width))
        _df2_q4_slice_rows_kernel!(be)(sub, X_dev, 0, n, n * width; ndrange=n * width, workgroupsize=_LH_WG)
        sub
    end

    dim = gn.dim
    g = _ncm_q4_buf(gn, :ncm_ctx_g, (n, dim))
    _df2_q4_gemm!(g, X_use, gn.fc)
    _q4x_dev_group_rms!(g, g, dim, gn.enc_norm, gn.eps)
    xt_g = n >= 2 ? _lq_get_xt(g; tag=:ncm_ctx_g_xt) : g

    kv_w = gn.n_kv_heads * gn.d_head
    half = gn.d_head ÷ 2
    p0 = pos - 1
    k_buf = _ncm_q4_buf(gn, :ncm_ctx_k, (n, kv_w))
    v_buf = _ncm_q4_buf(gn, :ncm_ctx_v, (n, kv_w))

    for l in 1:3
        L = gn.layers[l]
        _df2_q4_gemm!(k_buf, g, L.wk; xt=xt_g)
        _df2_q4_gemm!(v_buf, g, L.wv; xt=xt_g)
        _q4x_dev_group_rms!(k_buf, k_buf, gn.d_head, L.k_norm, gn.eps)
        _q4x_run!(_q4x_rope_kernel!, k_buf, n * gn.n_kv_heads * half, k_buf, gn.freq, gn.n_kv_heads, gn.d_head, half, n, p0)
        _q4x_run!(_ncmq4_kv_write_f16_kernel!, gn.kc[l], n * kv_w, gn.kc[l], k_buf, p0, n)
        _q4x_run!(_ncmq4_kv_write_f16_kernel!, gn.vc[l], n * kv_w, gn.vc[l], v_buf, p0, n)
    end
    gn.have = pos + n - 1
    return gn
end

function _ncmq4_dev_apply_block!(
    gn::LavaNCMQ4,
    x::Lava.LavaArray{Float32, 2},
    l::Int,
    L::Int,
    B::Int,
    nn, q, kb, vb, att, o, ffn_inp, gt, up, act, y,
)
    lay = gn.layers[l]
    dim = gn.dim
    half = gn.d_head ÷ 2
    p0 = L - 1
    scale = Float32(1 / sqrt(gn.d_head))
    be = KA.get_backend(x)

    _q4x_dev_group_rms!(nn, x, dim, lay.attn_norm, gn.eps)
    xt_n = B >= 2 ? _lq_get_xt(nn; tag=:ncm_nn_xt) : nn
    _df2_q4_gemm!(q, nn, lay.wq; xt=xt_n)
    _df2_q4_gemm!(kb, nn, lay.wk; xt=xt_n)
    _df2_q4_gemm!(vb, nn, lay.wv; xt=xt_n)

    _q4x_dev_group_rms!(q, q, gn.d_head, lay.q_norm, gn.eps)
    _q4x_dev_group_rms!(kb, kb, gn.d_head, lay.k_norm, gn.eps)
    _q4x_run!(_q4x_rope_kernel!, q, B * gn.n_heads * half, q, gn.freq, gn.n_heads, gn.d_head, half, B, p0)
    _q4x_run!(_q4x_rope_kernel!, kb, B * gn.n_kv_heads * half, kb, gn.freq, gn.n_kv_heads, gn.d_head, half, B, p0)

    _ncmq4_block_attn_f16_kernel!(be)(
        att, q, kb, vb, gn.kc[l], gn.vc[l],
        scale, gn.group, gn.d_head, L, B, gn.window, gn.causal;
        ndrange=64 * B * gn.n_heads, workgroupsize=(64,),
    )
    _df2_q4_gemm!(o, att, lay.wo)
    _df2_q4_add_kernel!(be)(ffn_inp, o, x, B * dim; ndrange=B * dim, workgroupsize=_LH_WG)

    _q4x_dev_group_rms!(nn, ffn_inp, dim, lay.ffn_norm, gn.eps)
    xt_f = B >= 2 ? _lq_get_xt(nn; tag=:ncm_f_xt) : nn
    _df2_q4_gemm!(gt, nn, lay.gate; xt=xt_f)
    _df2_q4_gemm!(up, nn, lay.up; xt=xt_f)
    _q4x_run!(_q4x_swiglu_kernel!, act, B * gn.ff_dim, act, gt, up)
    _df2_q4_gemm!(y, act, lay.down)
    _df2_q4_add_kernel!(be)(x, y, ffn_inp, B * dim; ndrange=B * dim, workgroupsize=_LH_WG)
    return x
end

function lava_ncmq4_block_hidden!(
    gn::LavaNCMQ4,
    ids::AbstractVector{Int},
    n_draft::Int;
    loops::Int=gn.loops,
)
    1 <= loops <= size(gn.loop_emb, 2) ||
        error("lava_ncmq4_block_hidden!: loops=$loops out of 1:$(size(gn.loop_emb, 2))")
    L = length(ids)
    B = n_draft + 1
    dim = gn.dim
    td = gn.target_dim
    q_w = gn.n_heads * gn.d_head
    kv_w = gn.n_kv_heads * gn.d_head
    be = KA.get_backend(gn.mask_dev)

    _ncmq4_stage_vec!(gn.anchor_host, gn.host_emb, ids[L])
    Lava.wait_for_write(gn.anchor_bar.buf[])
    GC.@preserve gn unsafe_copyto!(gn.anchor_ptr, pointer(gn.anchor_host), td)

    emb_dev = _ncm_q4_buf(gn, :ncm_emb_dev, (B, td))
    _df2_q4_fill_block_emb_kernel!(be)(emb_dev, gn.anchor_bar, gn.mask_dev, B, B * td; ndrange=B * td, workgroupsize=_LH_WG)

    x = _ncm_q4_buf(gn, :ncm_x, (B, dim))
    _df2_q4_gemm!(x, emb_dev, gn.emb_proj)

    nn = _ncm_q4_buf(gn, :ncm_nn, (B, dim))
    q = _ncm_q4_buf(gn, :ncm_q, (B, q_w))
    kb = _ncm_q4_buf(gn, :ncm_kb, (B, kv_w))
    vb = _ncm_q4_buf(gn, :ncm_vb, (B, kv_w))
    att = _ncm_q4_buf(gn, :ncm_att, (B, q_w))
    o = _ncm_q4_buf(gn, :ncm_o, (B, dim))
    ffn_inp = _ncm_q4_buf(gn, :ncm_ffn_inp, (B, dim))
    gt = _ncm_q4_buf(gn, :ncm_gt, (B, gn.ff_dim))
    up = _ncm_q4_buf(gn, :ncm_up, (B, gn.ff_dim))
    act = _ncm_q4_buf(gn, :ncm_act, (B, gn.ff_dim))
    y = _ncm_q4_buf(gn, :ncm_y, (B, dim))

    _ncmq4_dev_apply_block!(gn, x, 1, L, B, nn, q, kb, vb, att, o, ffn_inp, gt, up, act, y)
    for k in 1:loops
        _ncmq4_add_loop_emb_kernel!(be)(x, gn.loop_emb, k, B, B * dim; ndrange=B * dim, workgroupsize=_LH_WG)
        _ncmq4_dev_apply_block!(gn, x, 2, L, B, nn, q, kb, vb, att, o, ffn_inp, gt, up, act, y)
        _ncmq4_dev_apply_block!(gn, x, 3, L, B, nn, q, kb, vb, att, o, ffn_inp, gt, up, act, y)
    end

    t_norm = _ncm_q4_buf(gn, :ncm_t_norm, (B, dim))
    _q4x_dev_group_rms!(t_norm, x, dim, gn.output_norm, gn.eps)
    t_tail = _ncm_q4_buf(gn, :ncm_t_tail, (n_draft, dim))
    _df2_q4_slice_rows_kernel!(be)(t_tail, t_norm, 1, n_draft, n_draft * dim; ndrange=n_draft * dim, workgroupsize=_LH_WG)

    h_dev = _ncm_q4_buf(gn, :ncm_h_dev, (n_draft, td))
    _df2_q4_gemm!(h_dev, t_tail, gn.up_proj)
    return h_dev
end

function lava_ncmq4_draft!(
    gn::LavaNCMQ4,
    ncm::Gesso.Inference.NCMQ4Draft,
    ids::AbstractVector{Int},
    k::Int;
    loops::Int=gn.loops,
)
    L = length(ids)
    L >= 1 || error("lava_ncmq4_draft!: empty ids")
    gn.have >= L - 1 || error("lava_ncmq4_draft!: context ends at $(gn.have), need $(L - 1)")
    n_draft = min(k, gn.block_size - 1, gn.ctx - L)
    n_draft <= 0 && return Int[]

    h_dev = lava_ncmq4_block_hidden!(gn, ids, n_draft; loops)
    h_view = view(gn.h_host, 1:n_draft, 1:gn.target_dim)
    copyto!(h_view, Array(h_dev))

    sh = ncm.shortlist
    if sh !== nothing
        lg = Gesso.Inference._shortlist_logits!(sh, h_view)
        sh_ids = sh.ids
    else
        vocab = ncm.target.lm_head.shape[1]
        sc = ncm.scratch
        if sc.logits_full === nothing || size(sc.logits_full, 1) < n_draft || size(sc.logits_full, 2) != vocab
            sc.logits_full = zeros(Float32, max(ncm.block_size - 1, n_draft), vocab)
        end
        lg = view(sc.logits_full::Matrix{Float32}, 1:n_draft, 1:vocab)
        Gesso.Inference._ncmq4_proj!(ncm, lg, h_view, ncm.target.lm_head)
        sh_ids = nothing
    end

    sc = ncm.scratch
    top_k = min(gn.top_k, size(lg, 2))
    out = Vector{Int}(undef, n_draft)
    for r in 1:n_draft
        t_ids = view(sc.top_ids, 1:top_k, r)
        t_vals = view(sc.top_vals, 1:top_k, r)
        Gesso.Inference._topk_logits_row!(t_ids, t_vals, view(lg, r, :), sh_ids, top_k)
        out[r] = t_ids[1]
    end
    return out
end

function lava_ncmq4_free!(gn::LavaNCMQ4)
    KA.synchronize(KALava())
    seen = Base.IdSet{Any}()
    for x in (
        gn.fc, gn.enc_norm, gn.emb_proj, gn.loop_emb, gn.output_norm,
        gn.up_proj, gn.freq, gn.kc, gn.vc, gn.mask_dev, gn.anchor_bar,
    )
        _df2_free_item!(x, seen)
    end
    _ncmq4_free_vec_layers!(gn.layers, seen)
    for k in sort!(collect(keys(gn.scratch)); by = string)
        _df2_free_item!(gn.scratch[k], seen)
    end
    empty!(gn.scratch)
    gn.have = 0
    return nothing
end

# ------------------------------------------------------------------------------
# Phase-A Inline Capture Kernels:
#   1) GPU per-(row, target_layer) Int8 + F32 scale tap quantizer (10.26 KB/tok)
#   2) GPU Top-32 Teacher Logit Reducer (192 B/tok)
# ------------------------------------------------------------------------------

@kernel cpu=false function _q4x_quant_taps_i8_u32_kernel!(
    out_u32,
    out_scale,
    taps_f32,
    n_target::Int,
    dim::Int,
)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    l = (g - 1) % n_target + 1
    t = (g - 1) ÷ n_target + 1

    sgs = Int(Lava.subgroup_size())
    wid = (tl - 1) ÷ sgs
    lane = (tl - 1) & (sgs - 1)
    nwarps = 256 ÷ sgs

    sh_mx = @localmem Float32 (8,)
    sh_sc = @localmem Float32 (1,)

    nw4 = dim >> 2
    col_base = (l - 1) * dim

    mx = 0.0f0
    u = tl
    @inbounds while u <= nw4
        c0 = col_base + ((u - 1) << 2)
        mx = max(mx, abs(taps_f32[t, c0 + 1]))
        mx = max(mx, abs(taps_f32[t, c0 + 2]))
        mx = max(mx, abs(taps_f32[t, c0 + 3]))
        mx = max(mx, abs(taps_f32[t, c0 + 4]))
        u += 256
    end

    wmx = Lava.subgroup_max(mx)
    if lane == 0
        sh_mx[wid + 1] = wmx
    end
    @synchronize()

    if wid == 0
        lv = lane < nwarps ? sh_mx[lane + 1] : 0.0f0
        gmx = Lava.subgroup_max(lv)
        if lane == 0
            sh_sc[1] = gmx
        end
    end
    @synchronize()

    absmax = sh_sc[1]
    scale = absmax / 127.0f0
    inv_s = absmax > 0.0f0 ? 127.0f0 / absmax : 0.0f0
    if tl == 1
        @inbounds out_scale[l, t] = scale
    end

    u = tl
    @inbounds while u <= nw4
        c0 = col_base + ((u - 1) << 2)
        q0 = clamp(unsafe_trunc(Int32, round(taps_f32[t, c0 + 1] * inv_s)), Int32(-127), Int32(127))
        q1 = clamp(unsafe_trunc(Int32, round(taps_f32[t, c0 + 2] * inv_s)), Int32(-127), Int32(127))
        q2 = clamp(unsafe_trunc(Int32, round(taps_f32[t, c0 + 3] * inv_s)), Int32(-127), Int32(127))
        q3 = clamp(unsafe_trunc(Int32, round(taps_f32[t, c0 + 4] * inv_s)), Int32(-127), Int32(127))
        out_u32[u, l, t] = UInt32(q0 & Int32(0xff)) |
                           (UInt32(q1 & Int32(0xff)) << 8) |
                           (UInt32(q2 & Int32(0xff)) << 16) |
                           (UInt32(q3 & Int32(0xff)) << 24)
        u += 256
    end
end

mutable struct LavaTapCaptureState
    n_target::Int
    dim::Int
    max_rows::Int
    top_k::Int
    vocab::Int
    nchunks::Int
    taps_u32_dev::Lava.LavaArray{UInt32, 3}
    scales_dev::Lava.LavaArray{Float32, 2}
    topk_s1_val::Lava.LavaArray{Float32, 3}
    topk_s1_id::Lava.LavaArray{Int32, 3}
    topk_out_val::Lava.LavaArray{Float32, 2}
    topk_out_id::Lava.LavaArray{Int32, 2}
    taps_u32_ptr::Ptr{UInt32}
    scales_ptr::Ptr{Float32}
    topk_val_ptr::Ptr{Float32}
    topk_id_ptr::Ptr{Int32}
    taps_u32_host::Array{UInt32, 3}
    scales_host::Matrix{Float32}
    topk_val_host::Matrix{Float32}
    topk_id_host::Matrix{Int32}
end

function lava_tap_capture_init(
    n_target::Int=5,
    dim::Int=2048,
    max_rows::Int=16,
    top_k::Int=32,
    vocab::Int=248_320,
)
    (dim & 3) == 0 || error("lava_tap_capture_init: dim=$dim must be divisible by 4")
    nw4 = dim >> 2
    nchunks = 256
    vocab <= nchunks * 1024 || error("lava_tap_capture_init: vocab=$vocab exceeds 256*1024 stage1 limit")
    taps_u32_dev = Lava.LavaArray{UInt32}(undef, nw4, n_target, max_rows; unified=true)
    scales_dev = Lava.LavaArray{Float32}(undef, n_target, max_rows; unified=true)
    topk_s1_val = Lava.LavaArray{Float32}(undef, top_k, nchunks, max_rows)
    topk_s1_id = Lava.LavaArray{Int32}(undef, top_k, nchunks, max_rows)
    topk_out_val = Lava.LavaArray{Float32}(undef, top_k, max_rows; unified=true)
    topk_out_id = Lava.LavaArray{Int32}(undef, top_k, max_rows; unified=true)
    taps_u32_ptr = Ptr{UInt32}(taps_u32_dev.buf[].mapped_ptr + taps_u32_dev.offset)
    scales_ptr = Ptr{Float32}(scales_dev.buf[].mapped_ptr + scales_dev.offset)
    topk_val_ptr = Ptr{Float32}(topk_out_val.buf[].mapped_ptr + topk_out_val.offset)
    topk_id_ptr = Ptr{Int32}(topk_out_id.buf[].mapped_ptr + topk_out_id.offset)
    (taps_u32_ptr != Ptr{UInt32}(0) && scales_ptr != Ptr{Float32}(0) &&
     topk_val_ptr != Ptr{Float32}(0) && topk_id_ptr != Ptr{Int32}(0)) ||
        error("lava_tap_capture_init: BAR capture buffers not host-mapped")
    return LavaTapCaptureState(
        n_target,
        dim,
        max_rows,
        top_k,
        vocab,
        nchunks,
        taps_u32_dev,
        scales_dev,
        topk_s1_val,
        topk_s1_id,
        topk_out_val,
        topk_out_id,
        taps_u32_ptr,
        scales_ptr,
        topk_val_ptr,
        topk_id_ptr,
        Array{UInt32}(undef, nw4, n_target, max_rows),
        Matrix{Float32}(undef, n_target, max_rows),
        Matrix{Float32}(undef, top_k, max_rows),
        Matrix{Int32}(undef, top_k, max_rows),
    )
end

function lava_q4_capture_taps_i8!(cap::LavaTapCaptureState, taps_dev::Lava.LavaArray{Float32, 2}, n_rows::Int)
    n_rows == 0 && return cap
    1 <= n_rows <= cap.max_rows || error("lava_q4_capture_taps_i8!: n_rows=$n_rows out of 1:$(cap.max_rows)")
    size(taps_dev, 1) >= n_rows || error("lava_q4_capture_taps_i8!: taps_dev has $(size(taps_dev, 1)) < $n_rows")
    size(taps_dev, 2) == cap.n_target * cap.dim ||
        error("lava_q4_capture_taps_i8!: width $(size(taps_dev, 2)) != $(cap.n_target * cap.dim)")
    be = KA.get_backend(taps_dev)
    _q4x_quant_taps_i8_u32_kernel!(be)(
        cap.taps_u32_dev, cap.scales_dev, taps_dev, cap.n_target, cap.dim;
        ndrange=256 * cap.n_target * n_rows, workgroupsize=(256,),
    )
    KA.synchronize(KALava())
    nw4 = cap.dim >> 2
    GC.@preserve cap begin
        unsafe_copyto!(pointer(cap.taps_u32_host), cap.taps_u32_ptr, nw4 * cap.n_target * n_rows)
        unsafe_copyto!(pointer(cap.scales_host), cap.scales_ptr, cap.n_target * n_rows)
    end
    return cap
end

function lava_q4_teacher_topk!(cap::LavaTapCaptureState, lg_dev::Lava.LavaArray{Float32, 2}, n_rows::Int; row_off::Int=0)
    n_rows == 0 && return cap
    1 <= n_rows <= cap.max_rows || error("lava_q4_teacher_topk!: n_rows=$n_rows out of 1:$(cap.max_rows)")
    chunk_sz = cld(cap.vocab, cap.nchunks)
    be = KA.get_backend(lg_dev)
    _df2_topk_stage1_kernel!(be)(
        cap.topk_s1_val, cap.topk_s1_id, lg_dev, cap.vocab, chunk_sz, cap.nchunks, cap.top_k, row_off;
        ndrange=cap.nchunks * n_rows * 256, workgroupsize=(256,),
    )
    _df2_topk_stage2_kernel!(be)(
        cap.topk_out_val, cap.topk_out_id, cap.topk_s1_val, cap.topk_s1_id, cap.nchunks, cap.top_k;
        ndrange=n_rows * 256, workgroupsize=(256,),
    )
    KA.synchronize(KALava())
    GC.@preserve cap begin
        unsafe_copyto!(pointer(cap.topk_id_host), cap.topk_id_ptr, cap.top_k * n_rows)
        unsafe_copyto!(pointer(cap.topk_val_host), cap.topk_val_ptr, cap.top_k * n_rows)
    end
    return cap
end

function lava_tap_capture_free!(cap::LavaTapCaptureState)
    KA.synchronize(KALava())
    seen = Base.IdSet{Any}()
    for x in (cap.taps_u32_dev, cap.scales_dev, cap.topk_s1_val, cap.topk_s1_id, cap.topk_out_val, cap.topk_out_id)
        _df2_free_item!(x, seen)
    end
    return nothing
end
