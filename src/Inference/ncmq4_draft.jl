# NCMQ4-S1 Dense Tied-Loop Drafter + ShortlistHead over target tapped residuals.
#
# Layout:
#   - Input: fc [n_target*td -> d], enc.output_norm [d], emb_proj [td -> d]
#   - Body: 3 physical GQA+SwiGLU layers blk.{0,1,2} (no conv, no selector),
#     with persistent Float16 context KV per physical layer (3 x 2 x nkv*dh x ctx).
#   - Loop schedule: x = blk0(emb_proj(emb(block))) ;
#     for k in 1:K: x = blk2(blk1(x + loop_emb[:, k])) ;
#     h = up_proj(output_norm(x))[2:B, :]
#   - Readout: ShortlistHead (16,384-ID frequency-ranked subset of target lm_head).

struct NCMQ4Layer
    attn_norm::FrozenParameter
    wq::ProjectionWeight
    wk::ProjectionWeight
    wv::ProjectionWeight
    q_norm::FrozenParameter
    k_norm::FrozenParameter
    wo::ProjectionWeight
    ffn_norm::FrozenParameter
    gate::ProjectionWeight
    up::ProjectionWeight
    down::ProjectionWeight
end

mutable struct NCMQ4Scratch
    toks::Vector{Int}
    emb_buf::Matrix{Float32}
    x::Matrix{Float32}
    nn::Matrix{Float32}
    q::Matrix{Float32}
    kb::Matrix{Float32}
    vb::Matrix{Float32}
    att::Matrix{Float32}
    o::Matrix{Float32}
    ffn_inp::Matrix{Float32}
    gt::Matrix{Float32}
    up::Matrix{Float32}
    act::Matrix{Float32}
    y::Matrix{Float32}
    t_norm::Matrix{Float32}
    h::Matrix{Float32}
    qt::Array{Float32, 3}
    kt::Array{Float32, 3}
    vt::Array{Float32, 3}
    outt::Array{Float32, 3}
    attn_sc::Matrix{Float64}
    x_row::Matrix{Float32}
    y_row::Matrix{Float32}
    logits_full::Union{Nothing, Matrix{Float32}}
    top_ids::Matrix{Int}
    top_vals::Matrix{Float32}
end

function _ncmq4_scratch(
    d::Int,
    target_dim::Int,
    n_target::Int,
    B_max::Int,
    n_heads::Int,
    n_kv_heads::Int,
    d_head::Int,
    ff_dim::Int,
    ctx::Int,
    top_k::Int,
)
    qdim = n_heads * d_head
    kdim = n_kv_heads * d_head
    in_max = max(n_target * target_dim, target_dim, d, ff_dim, qdim)
    out_max = max(target_dim, d, ff_dim, qdim)
    nmax = max(ctx, 1) + B_max
    jobs = B_max * n_heads
    return NCMQ4Scratch(
        Vector{Int}(undef, B_max),
        zeros(Float32, B_max, target_dim),
        zeros(Float32, B_max, d),
        zeros(Float32, B_max, d),
        zeros(Float32, B_max, qdim),
        zeros(Float32, B_max, kdim),
        zeros(Float32, B_max, kdim),
        zeros(Float32, B_max, qdim),
        zeros(Float32, B_max, d),
        zeros(Float32, B_max, d),
        zeros(Float32, B_max, ff_dim),
        zeros(Float32, B_max, ff_dim),
        zeros(Float32, B_max, ff_dim),
        zeros(Float32, B_max, d),
        zeros(Float32, B_max, d),
        zeros(Float32, max(1, B_max - 1), target_dim),
        zeros(Float32, d_head, n_heads, B_max),
        zeros(Float32, d_head, n_kv_heads, B_max),
        zeros(Float32, d_head, n_kv_heads, B_max),
        zeros(Float32, d_head, n_heads, B_max),
        zeros(Float64, nmax, jobs),
        zeros(Float32, 1, in_max),
        zeros(Float32, 1, out_max),
        nothing,
        zeros(Int, top_k, max(1, B_max - 1)),
        zeros(Float32, top_k, max(1, B_max - 1)),
    )
end

mutable struct NCMQ4Draft{T, S}
    target::T
    layers::Vector{NCMQ4Layer}
    fc::ProjectionWeight
    enc_norm::FrozenParameter
    emb_proj::ProjectionWeight
    loop_emb::Matrix{Float32}       # (d, K_max)
    output_norm::FrozenParameter
    up_proj::ProjectionWeight
    kc::Vector{Array{Float16, 3}}   # 3 x (d_head, n_kv_heads, ctx)
    vc::Vector{Array{Float16, 3}}   # 3 x (d_head, n_kv_heads, ctx)
    ctx::Int
    have::Int
    block_size::Int
    mask_token::Int
    window::Int
    causal::Bool
    loops::Int
    top_k::Int
    eps::Float64
    theta::Float64
    n_heads::Int
    n_kv_heads::Int
    d_head::Int
    target_layers::Vector{Int}
    cpu::CPUBackend
    shortlist::S
    scratch::NCMQ4Scratch
end

function NCMQ4Draft(
    target,
    layers::Vector{NCMQ4Layer},
    fc::ProjectionWeight,
    enc_norm::FrozenParameter,
    emb_proj::ProjectionWeight,
    loop_emb::AbstractMatrix{<:Real},
    output_norm::FrozenParameter,
    up_proj::ProjectionWeight;
    ctx::Int,
    block_size::Int=8,
    mask_token::Int,
    window::Int=ctx,
    causal::Bool=true,
    loops::Int=3,
    top_k::Int=16,
    eps::Real=1.0e-6,
    theta::Real=1.0e6,
    n_heads::Int=8,
    n_kv_heads::Int=2,
    d_head::Int=128,
    target_layers::AbstractVector{<:Integer}=Int[20, 24, 28, 32, 36],
    shortlist::Union{Nothing, ShortlistHead}=nothing,
    shortlist_k::Int=0,
    shortlist_ids::Union{Nothing, AbstractVector{<:Integer}}=nothing,
)
    length(layers) == 3 || error("NCMQ4Draft: expected 3 physical blocks (blk.0..2), got $(length(layers))")
    ctx >= 1 || error("NCMQ4Draft: ctx must be >= 1, got $ctx")
    block_size >= 2 || error("NCMQ4Draft: block_size must be >= 2, got $block_size")
    n_heads >= 1 && n_kv_heads >= 1 && n_heads % n_kv_heads == 0 ||
        error("NCMQ4Draft: invalid head geometry ($n_heads / $n_kv_heads)")
    d_head >= 2 && iseven(d_head) || error("NCMQ4Draft: even d_head >= 2 required, got $d_head")

    d = fc.shape[1]
    target_dim = emb_proj.shape[2]
    emb_proj.shape[1] == d || error("NCMQ4Draft: emb_proj out $(emb_proj.shape[1]) != d=$d")
    up_proj.shape == (target_dim, d) ||
        error("NCMQ4Draft: up_proj shape $(up_proj.shape) != ($target_dim, $d)")
    fc.shape[2] == length(target_layers) * target_dim ||
        error("NCMQ4Draft: fc in-width $(fc.shape[2]) != $(length(target_layers)) * $target_dim")
    length(enc_norm.storage) == d || error("NCMQ4Draft: enc_norm len != $d")
    length(output_norm.storage) == d || error("NCMQ4Draft: output_norm len != $d")

    le = Float32.(loop_emb)
    size(le, 1) == d || error("NCMQ4Draft: loop_emb dim $(size(le, 1)) != d=$d")
    1 <= loops <= size(le, 2) || error("NCMQ4Draft: loops=$loops out of 1:$(size(le, 2))")

    qdim = n_heads * d_head
    kdim = n_kv_heads * d_head
    ff_dim = layers[1].gate.shape[1]
    for (idx, lay) in enumerate(layers)
        lay.wq.shape == (qdim, d) || error("NCMQ4Draft: blk.$(idx-1).wq shape != ($qdim, $d)")
        lay.wk.shape == (kdim, d) || error("NCMQ4Draft: blk.$(idx-1).wk shape != ($kdim, $d)")
        lay.wv.shape == (kdim, d) || error("NCMQ4Draft: blk.$(idx-1).wv shape != ($kdim, $d)")
        lay.wo.shape == (d, qdim) || error("NCMQ4Draft: blk.$(idx-1).wo shape != ($d, $qdim)")
        lay.gate.shape == (ff_dim, d) || error("NCMQ4Draft: blk.$(idx-1).gate shape != ($ff_dim, $d)")
        lay.up.shape == (ff_dim, d) || error("NCMQ4Draft: blk.$(idx-1).up shape != ($ff_dim, $d)")
        lay.down.shape == (d, ff_dim) || error("NCMQ4Draft: blk.$(idx-1).down shape != ($d, $ff_dim)")
    end

    vocab = target.lm_head.shape[1]
    0 <= mask_token < vocab || error("NCMQ4Draft: mask_token $mask_token out of 0:$(vocab - 1)")
    sh = _resolve_shortlist(
        target.lm_head;
        shortlist,
        shortlist_k,
        shortlist_ids,
        max_rows=max(1, block_size - 1),
    )

    kc = [zeros(Float16, d_head, n_kv_heads, ctx) for _ in 1:3]
    vc = [zeros(Float16, d_head, n_kv_heads, ctx) for _ in 1:3]
    sc = _ncmq4_scratch(
        d,
        target_dim,
        length(target_layers),
        block_size,
        n_heads,
        n_kv_heads,
        d_head,
        ff_dim,
        ctx,
        max(1, top_k),
    )
    return NCMQ4Draft(
        target,
        layers,
        fc,
        enc_norm,
        emb_proj,
        le,
        output_norm,
        up_proj,
        kc,
        vc,
        ctx,
        0,
        block_size,
        mask_token,
        window,
        causal,
        loops,
        max(1, top_k),
        Float64(eps),
        Float64(theta),
        n_heads,
        n_kv_heads,
        d_head,
        collect(Int, target_layers),
        CPUBackend(),
        sh,
        sc,
    )
end

function ncmq4_attach_shortlist!(m::NCMQ4Draft, ids::AbstractVector{<:Integer})
    m.shortlist = build_shortlist_head(m.target.lm_head; ids=ids, max_rows=max(1, m.block_size - 1))
    return m
end

function load_ncmq4_draft(
    path::AbstractString;
    ctx::Int,
    target,
    loops::Int=3,
    shortlist::Union{Nothing, ShortlistHead}=nothing,
    shortlist_k::Int=0,
    shortlist_ids::Union{Nothing, AbstractVector{<:Integer}}=nothing,
)
    hdr = gguf_header(path)
    kv = hdr.kv
    arch = String(get(kv, "general.architecture", ""))
    arch == "ncmq4" || error("load_ncmq4_draft: arch $(repr(arch)) is not ncmq4")
    hasproperty(target, :embedding) && hasproperty(target, :lm_head) ||
        error("load_ncmq4_draft: target must carry embedding and lm_head")
    meta(names::String...) = _dflash_meta(kv, names)
    nblk = Int(meta("ncmq4.block_count", "dflash.block_count"))
    nblk == 3 || error("load_ncmq4_draft: expected ncmq4.block_count == 3, got $nblk")
    n_heads = Int(meta("ncmq4.attention.head_count", "dflash.attention.head_count"))
    n_kv = Int(meta("ncmq4.attention.head_count_kv", "dflash.attention.head_count_kv"))
    d_head = Int(meta("ncmq4.attention.key_length", "dflash.attention.key_length"))
    theta = Float64(meta("ncmq4.rope.freq_base", "dflash.rope.freq_base"))
    eps = Float64(meta("ncmq4.attention.layer_norm_rms_epsilon", "dflash.attention.layer_norm_rms_epsilon"))
    block = Int(meta("ncmq4.block_size", "dflash.block_size"))
    tl = meta("ncmq4.target_layers", "dflash.target_layers")
    target_layers = collect(Int, tl)
    window = Int(get(kv, "ncmq4.attention.sliding_window", get(kv, "dflash.attention.sliding_window", ctx)))
    causal = Bool(get(kv, "ncmq4.attention.causal", get(kv, "dflash.attention.causal", true)))
    mask = Int(meta("tokenizer.ggml.mask_token_id", "ncmq4.mask_token_id", "dflash.mask_token_id"))
    top_k = Int(get(kv, "ncmq4.shortlist_top_k", 16))
    s_ids = shortlist_ids
    if s_ids === nothing && haskey(kv, "ncmq4.shortlist_ids")
        s_ids = collect(Int, kv["ncmq4.shortlist_ids"])
    end

    info_by = Dict(info.name => info for info in hdr.tensors)
    need(names::String...) = _dflash_tensor(info_by, names)
    fc = _dflash_proj_load(hdr, need("fc.weight"))
    enc_norm = _dflash_norm_load(hdr, need("enc.output_norm.weight"))
    emb_proj = _dflash_proj_load(hdr, need("emb_proj.weight"))
    output_norm = _dflash_norm_load(hdr, need("output_norm.weight"))
    up_proj = _dflash_proj_load(hdr, need("up_proj.weight"))

    # ggml [d, K_max] -> _gguf_array returns (K_max, d); transpose back to (d, K_max) so columns are contiguous.
    le_raw = _gguf_array(hdr, need("loop_emb.weight"))
    d = fc.shape[1]
    loop_emb = if ndims(le_raw) == 2 && size(le_raw, 2) == d
        permutedims(le_raw)
    elseif ndims(le_raw) == 2 && size(le_raw, 1) == d
        le_raw
    else
        error("load_ncmq4_draft: unexpected loop_emb.weight shape $(size(le_raw)) for d=$d")
    end

    layers = NCMQ4Layer[]
    for i in 0:2
        p = "blk.$i."
        push!(
            layers,
            NCMQ4Layer(
                _dflash_norm_load(hdr, need(p * "attn_norm.weight")),
                _dflash_proj_load(hdr, need(p * "attn_q.weight")),
                _dflash_proj_load(hdr, need(p * "attn_k.weight")),
                _dflash_proj_load(hdr, need(p * "attn_v.weight")),
                _dflash_norm_load(hdr, need(p * "attn_q_norm.weight")),
                _dflash_norm_load(hdr, need(p * "attn_k_norm.weight")),
                _dflash_proj_load(hdr, need(p * "attn_output.weight")),
                _dflash_norm_load(hdr, need(p * "ffn_norm.weight")),
                _dflash_proj_load(hdr, need(p * "ffn_gate.weight")),
                _dflash_proj_load(hdr, need(p * "ffn_up.weight")),
                _dflash_proj_load(hdr, need(p * "ffn_down.weight")),
            ),
        )
    end

    return NCMQ4Draft(
        target,
        layers,
        fc,
        enc_norm,
        emb_proj,
        loop_emb,
        output_norm,
        up_proj;
        ctx,
        block_size=block,
        mask_token=mask,
        window,
        causal,
        loops,
        top_k,
        eps,
        theta,
        n_heads,
        n_kv_heads=n_kv,
        d_head,
        target_layers,
        shortlist,
        shortlist_k,
        shortlist_ids=s_ids,
    )
end

function ncmq4_reset!(m::NCMQ4Draft)
    m.have = 0
    return m
end

function _ncmq4_proj!(m::NCMQ4Draft, dst::AbstractMatrix, X::AbstractMatrix, w::ProjectionWeight)
    q = _window_quant(w)
    if q !== nothing && _quant_native(q.ggml_type)
        _quant_matmul!(dst, X, q)
        return dst
    end
    ws = w.storage
    if _backend_storage_root(ws) isa Array &&
       eltype(dst) === Float32 && eltype(X) === Float32 && eltype(ws) === Float32
        mul!(dst, X, transpose(ws))
        return dst
    end
    nin = size(X, 2)
    nout = size(dst, 2)
    sc = m.scratch
    xr = view(sc.x_row, :, 1:nin)
    yr = view(sc.y_row, :, 1:nout)
    xa = Activation(; shape=(1, nin), storage=xr)
    ya = Activation(; shape=(1, nout), storage=yr)
    wl = DecodeWorkload()
    for t in axes(X, 1)
        _win_load!(xr, X, t)
        matmul!(m.cpu, ya, xa, w, wl)
        _win_store!(dst, t, yr)
    end
    return dst
end

function _ncmq4_table_rows!(m::NCMQ4Draft, E::AbstractMatrix, table::EmbeddingTable, toks::AbstractVector{Int})
    embedding_lookup!(m.cpu, Activation(; shape=size(E), storage=E), table, toks, DecodeWorkload())
    return E
end

struct _NCMQ4AttnRunner{QT, KT, VT, OT}
    qt::QT
    kt::KT
    vt::VT
    outt::OT
    attn_sc::Matrix{Float64}
    kc::Array{Float16, 3}
    vc::Array{Float16, 3}
    L::Int
    B::Int
    d::Int
    nh::Int
    group::Int
    win::Int
    causal::Bool
    scale::Float32
end

function (r::_NCMQ4AttnRunner)(js)
    qt = r.qt
    kt = r.kt
    vt = r.vt
    outt = r.outt
    attn_sc = r.attn_sc
    kc = r.kc
    vc = r.vc
    L = r.L
    B = r.B
    d = r.d
    nh = r.nh
    group = r.group
    win = r.win
    causal = r.causal
    scale = r.scale
    @inbounds for job in js
        i = div(job - 1, nh) + 1
        hd = mod(job - 1, nh) + 1
        kvh = div(hd - 1, group) + 1
        qp = L + i - 2
        r_lo = max(1, qp - win + 2)
        j_hi = causal ? i : B
        nk = 0
        for row in r_lo:(L - 1)
            nk += 1
            s = 0.0f0
            @simd for e in 1:d
                s += qt[e, hd, i] * Float32(kc[e, kvh, row])
            end
            attn_sc[nk, job] = s * scale
        end
        for j in 1:j_hi
            nk += 1
            s = 0.0f0
            @simd for e in 1:d
                s += qt[e, hd, i] * kt[e, kvh, j]
            end
            attn_sc[nk, job] = s * scale
        end
        mx = attn_sc[1, job]
        for z in 2:nk
            v = attn_sc[z, job]
            v > mx && (mx = v)
        end
        tot = 0.0
        for z in 1:nk
            v = exp(attn_sc[z, job] - mx)
            attn_sc[z, job] = v
            tot += v
        end
        invz = 1.0 / tot
        z = 0
        for row in r_lo:(L - 1)
            z += 1
            w = Float32(attn_sc[z, job] * invz)
            @simd for e in 1:d
                outt[e, hd, i] += w * Float32(vc[e, kvh, row])
            end
        end
        for j in 1:j_hi
            z += 1
            w = Float32(attn_sc[z, job] * invz)
            @simd for e in 1:d
                outt[e, hd, i] += w * vt[e, kvh, j]
            end
        end
    end
    return nothing
end

function _ncmq4_block_attn!(
    m::NCMQ4Draft,
    out_mat::AbstractMatrix,
    l::Int,
    q::AbstractMatrix,
    kb::AbstractMatrix,
    vb::AbstractMatrix,
    L::Int,
)
    B = size(q, 1)
    d = m.d_head
    nh = m.n_heads
    nkv = m.n_kv_heads
    group = div(nh, nkv)
    scale = 1.0f0 / sqrt(Float32(d))
    kc = m.kc[l]
    vc = m.vc[l]
    sc = m.scratch
    nmax = max(L - 1, 0) + B
    jobs = B * nh
    B_max = size(sc.qt, 3)
    qt = view(sc.qt, :, :, 1:B)
    kt = view(sc.kt, :, :, 1:B)
    vt = view(sc.vt, :, :, 1:B)
    outt = view(sc.outt, :, :, 1:B)
    if size(sc.attn_sc, 1) < nmax || size(sc.attn_sc, 2) < jobs
        sc.attn_sc = zeros(Float64, max(nmax, size(sc.attn_sc, 1)), max(jobs, size(sc.attn_sc, 2)))
    end
    qt_m = reshape(sc.qt, nh * d, B_max)
    kt_m = reshape(sc.kt, nkv * d, B_max)
    vt_m = reshape(sc.vt, nkv * d, B_max)
    out_m = reshape(sc.outt, nh * d, B_max)
    transpose!(view(qt_m, :, 1:B), q)
    transpose!(view(kt_m, :, 1:B), kb)
    transpose!(view(vt_m, :, 1:B), vb)
    fill!(outt, 0.0f0)
    runner = _NCMQ4AttnRunner(qt, kt, vt, outt, sc.attn_sc, kc, vc, L, B, d, nh, group, m.window, m.causal, scale)
    if _attention_rows_threaded(jobs, nmax * d)
        _attention_rows!(runner, jobs)
    else
        runner(1:jobs)
    end
    transpose!(out_mat, view(out_m, :, 1:B))
    return out_mat
end

function ncmq4_rows!(m::NCMQ4Draft, pos::Int, X::AbstractMatrix)
    n = size(X, 1)
    pos >= 1 || error("ncmq4_rows!: position $pos < 1")
    size(X, 2) == m.fc.shape[2] ||
        error("ncmq4_rows!: width $(size(X, 2)) != $(m.fc.shape[2])")
    pos + n - 1 <= m.ctx || error("ncmq4_rows!: rows to $(pos + n - 1) exceed ctx $(m.ctx)")
    pos <= m.have + 1 || error("ncmq4_rows!: row $pos leaves gap after $(m.have)")
    n == 0 && return m
    d = m.d_head
    dim = m.fc.shape[1]
    kdim = m.n_kv_heads * d
    g = zeros(Float32, n, dim)
    _ncmq4_proj!(m, g, X isa Matrix{Float32} ? X : Float32.(X), m.fc)
    _df_rmsnorm_rows!(g, g, m.enc_norm, m.eps)
    K = zeros(Float32, n, kdim)
    V = zeros(Float32, n, kdim)
    for l in 1:3
        lay = m.layers[l]
        _ncmq4_proj!(m, K, g, lay.wk)
        _ncmq4_proj!(m, V, g, lay.wv)
        _dflash_heads!(K, lay.k_norm, m.n_kv_heads, d, pos - 1, m.eps, m.theta)
        kc_l = m.kc[l]
        vc_l = m.vc[l]
        @inbounds for r in 1:n
            dst = pos + r - 1
            for h in 1:m.n_kv_heads, e in 1:d
                col = (h - 1) * d + e
                kc_l[e, h, dst] = Float16(K[r, col])
                vc_l[e, h, dst] = Float16(V[r, col])
            end
        end
    end
    m.have = pos + n - 1
    return m
end

function _ncmq4_apply_block!(m::NCMQ4Draft, x::AbstractMatrix, l::Int, L::Int, B::Int)
    sc = m.scratch
    dim = m.fc.shape[1]
    qdim = m.n_heads * m.d_head
    kdim = m.n_kv_heads * m.d_head
    ffn = m.layers[l].gate.shape[1]
    lay = m.layers[l]

    nn = view(sc.nn, 1:B, 1:dim)
    q = view(sc.q, 1:B, 1:qdim)
    kb = view(sc.kb, 1:B, 1:kdim)
    vb = view(sc.vb, 1:B, 1:kdim)
    att = view(sc.att, 1:B, 1:qdim)
    o = view(sc.o, 1:B, 1:dim)
    ffn_inp = view(sc.ffn_inp, 1:B, 1:dim)
    gt = view(sc.gt, 1:B, 1:ffn)
    up = view(sc.up, 1:B, 1:ffn)
    act = view(sc.act, 1:B, 1:ffn)
    y = view(sc.y, 1:B, 1:dim)

    _df_rmsnorm_rows!(nn, x, lay.attn_norm, m.eps)
    _ncmq4_proj!(m, q, nn, lay.wq)
    _ncmq4_proj!(m, kb, nn, lay.wk)
    _ncmq4_proj!(m, vb, nn, lay.wv)
    _dflash_heads!(q, lay.q_norm, m.n_heads, m.d_head, L - 1, m.eps, m.theta)
    _dflash_heads!(kb, lay.k_norm, m.n_kv_heads, m.d_head, L - 1, m.eps, m.theta)
    _ncmq4_block_attn!(m, att, l, q, kb, vb, L)
    _ncmq4_proj!(m, o, att, lay.wo)
    @inbounds for j in 1:dim, i in 1:B
        ffn_inp[i, j] = o[i, j] + x[i, j]
    end

    _df_rmsnorm_rows!(nn, ffn_inp, lay.ffn_norm, m.eps)
    _ncmq4_proj!(m, gt, nn, lay.gate)
    _ncmq4_proj!(m, up, nn, lay.up)
    @inbounds for j in 1:ffn, i in 1:B
        gv = gt[i, j]
        act[i, j] = gv * (1.0f0 / (1.0f0 + exp(-gv))) * up[i, j]
    end
    _ncmq4_proj!(m, y, act, lay.down)
    @inbounds for j in 1:dim, i in 1:B
        x[i, j] = y[i, j] + ffn_inp[i, j]
    end
    return x
end

function _ncmq4_block_hidden!(
    m::NCMQ4Draft,
    ids::AbstractVector{Int},
    n_draft::Int;
    loops::Int=m.loops,
)
    1 <= loops <= size(m.loop_emb, 2) ||
        error("_ncmq4_block_hidden!: loops=$loops out of 1:$(size(m.loop_emb, 2))")
    L = length(ids)
    B = n_draft + 1
    d = m.fc.shape[1]
    td = m.emb_proj.shape[2]
    sc = m.scratch

    toks = view(sc.toks, 1:B)
    toks[1] = ids[L]
    @inbounds for i in 2:B
        toks[i] = m.mask_token
    end
    emb_buf = view(sc.emb_buf, 1:B, 1:td)
    _ncmq4_table_rows!(m, emb_buf, m.target.embedding, toks)

    x = view(sc.x, 1:B, 1:d)
    _ncmq4_proj!(m, x, emb_buf, m.emb_proj)
    _ncmq4_apply_block!(m, x, 1, L, B)

    le = m.loop_emb
    for k in 1:loops
        @inbounds for c in 1:d
            ec = le[c, k]
            @simd for b in 1:B
                x[b, c] += ec
            end
        end
        _ncmq4_apply_block!(m, x, 2, L, B)
        _ncmq4_apply_block!(m, x, 3, L, B)
    end

    t_norm = view(sc.t_norm, 1:B, 1:d)
    _df_rmsnorm_rows!(t_norm, x, m.output_norm, m.eps)
    t_tail = view(t_norm, 2:B, 1:d)
    h = view(sc.h, 1:n_draft, 1:td)
    _ncmq4_proj!(m, h, t_tail, m.up_proj)
    return h
end

function ncmq4_draft_logits!(
    m::NCMQ4Draft,
    ids::AbstractVector{Int},
    n_draft::Int;
    loops::Int=m.loops,
    force_full::Bool=false,
)
    h = _ncmq4_block_hidden!(m, ids, n_draft; loops)
    if !force_full && m.shortlist !== nothing
        return h, _shortlist_logits!(m.shortlist, h), m.shortlist.ids
    end
    vocab = m.target.lm_head.shape[1]
    sc = m.scratch
    if sc.logits_full === nothing || size(sc.logits_full, 1) < n_draft || size(sc.logits_full, 2) != vocab
        sc.logits_full = zeros(Float32, max(m.block_size - 1, n_draft), vocab)
    end
    lg = view(sc.logits_full::Matrix{Float32}, 1:n_draft, 1:vocab)
    _ncmq4_proj!(m, lg, h, m.target.lm_head)
    return h, lg, nothing
end

function _ncmq4_pick_topk!(
    out::Vector{Int},
    lg::AbstractMatrix,
    sh_ids::Union{Nothing, Vector{Int32}},
    sc::NCMQ4Scratch,
    top_k::Int,
    n_draft::Int,
)
    for r in 1:n_draft
        t_ids = view(sc.top_ids, 1:top_k, r)
        t_vals = view(sc.top_vals, 1:top_k, r)
        _topk_logits_row!(t_ids, t_vals, view(lg, r, :), sh_ids, top_k)
        out[r] = t_ids[1]
    end
    return out
end

function ncmq4_draft!(
    m::NCMQ4Draft,
    ids::AbstractVector{Int},
    k::Int;
    loops::Int=m.loops,
)
    L = length(ids)
    L >= 1 || error("ncmq4_draft!: empty ids")
    m.have >= L - 1 || error("ncmq4_draft!: context ends at $(m.have), need $(L - 1)")
    n_draft = min(k, m.block_size - 1, m.ctx - L)
    n_draft <= 0 && return Int[]
    h = _ncmq4_block_hidden!(m, ids, n_draft; loops)
    sc = m.scratch
    out = Vector{Int}(undef, n_draft)
    if m.shortlist !== nothing
        lg = _shortlist_logits!(m.shortlist, h)
        top_k = min(m.top_k, size(lg, 2))
        return _ncmq4_pick_topk!(out, lg, m.shortlist.ids, sc, top_k, n_draft)
    end
    vocab = m.target.lm_head.shape[1]
    if sc.logits_full === nothing || size(sc.logits_full, 1) < n_draft || size(sc.logits_full, 2) != vocab
        sc.logits_full = zeros(Float32, max(m.block_size - 1, n_draft), vocab)
    end
    lg_full = view(sc.logits_full::Matrix{Float32}, 1:n_draft, 1:vocab)
    _ncmq4_proj!(m, lg_full, h, m.target.lm_head)
    top_k = min(m.top_k, vocab)
    return _ncmq4_pick_topk!(out, lg_full, nothing, sc, top_k, n_draft)
end
