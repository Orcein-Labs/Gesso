# DFlash block drafter (llama.cpp's "dflash" arch) for speculative decoding of
# a Qwen3.8 target. The drafter reads target features, not token rows.
#
# Context: the target's hidden rows at the drafter's `target_layers` arrive as
# one (n, n_target*dim) matrix per id. `fc` projects them to the model width and
# `enc.output_norm` norms the result into g. Every draft layer keeps K and V
# caches of g: slot p holds rope(k_norm(wk·g)) and wv·g. `dflash_rows!` writes
# them as the target consumes ids. They are the drafter's only persistent state.
#
# A draft is one non-causal block [ids[L], mask, ..., mask]. Each layer runs an
# attention norm, a dynamic depthwise conv (side 0 before attention, side 1
# after), attention over the context plus the whole block, and a SwiGLU FFN with
# the same conv pair. The block's own K and V are temporaries, so the caches
# never hold block rows. The target's lm_head reads block rows 2..B, and a top-k
# selector walks a predecessor/successor chain over those candidates.

mutable struct _DFlashScratch
    toks::Vector{Int}
    inpL::Matrix{Float32}
    nn::Matrix{Float32}
    ad::Matrix{Float32}
    conv_out::Matrix{Float32}
    q::Matrix{Float32}
    kb::Matrix{Float32}
    vb::Matrix{Float32}
    qt::Array{Float32, 3}
    kt::Array{Float32, 3}
    vt::Array{Float32, 3}
    outt::Array{Float32, 3}
    att::Matrix{Float32}
    o::Matrix{Float32}
    ffn_inp::Matrix{Float32}
    gt::Matrix{Float32}
    up::Matrix{Float32}
    act::Matrix{Float32}
    y::Matrix{Float32}
    t_norm::Matrix{Float32}
    attn_sc::Matrix{Float64}
    x_row::Matrix{Float32}
    y_row::Matrix{Float32}
    gate_mat::Matrix{Float32}
    cands::Vector{Vector{Int}}
    unary::Vector{Vector{Float32}}
    cflat::Vector{Int}
    anchor_tok::Vector{Int}
    succ_flat::Matrix{Float32}
    pred_flat::Matrix{Float32}
    anchor_row::Matrix{Float32}
    scores::Vector{Matrix{Float32}}
    out_ids::Vector{Int}
    logits_full::Union{Nothing, Matrix{Float32}}
end

function _dflash_scratch(
    B_max::Int,
    dim::Int,
    qdim::Int,
    kdim::Int,
    conv_dyn_dim::Int,
    ffn_max::Int,
    rank::Int,
    top_k::Int,
    n_heads::Int,
    n_kv_heads::Int,
    d_head::Int,
    vocab::Int,
)
    n_draft_max = B_max - 1
    k_cap = min(top_k, vocab)
    row_max = max(dim, qdim, kdim, conv_dyn_dim, ffn_max, rank)
    cands = [Vector{Int}(undef, k_cap) for _ in 1:n_draft_max]
    unary = [Vector{Float32}(undef, k_cap) for _ in 1:n_draft_max]
    scores = [
        i == 1 ? zeros(Float32, k_cap, 1) : zeros(Float32, k_cap, k_cap) for i in 1:n_draft_max
    ]
    return _DFlashScratch(
        Vector{Int}(undef, B_max),
        zeros(Float32, B_max, dim),
        zeros(Float32, B_max, dim),
        zeros(Float32, B_max, conv_dyn_dim),
        zeros(Float32, B_max, dim),
        zeros(Float32, B_max, qdim),
        zeros(Float32, B_max, kdim),
        zeros(Float32, B_max, kdim),
        zeros(Float32, d_head, n_heads, B_max),
        zeros(Float32, d_head, n_kv_heads, B_max),
        zeros(Float32, d_head, n_kv_heads, B_max),
        zeros(Float32, d_head, n_heads, B_max),
        zeros(Float32, B_max, qdim),
        zeros(Float32, B_max, dim),
        zeros(Float32, B_max, dim),
        zeros(Float32, B_max, ffn_max),
        zeros(Float32, B_max, ffn_max),
        zeros(Float32, B_max, ffn_max),
        zeros(Float32, B_max, dim),
        zeros(Float32, B_max, dim),
        zeros(Float64, 0, n_heads * B_max),
        zeros(Float32, 1, row_max),
        zeros(Float32, 1, row_max),
        zeros(Float32, n_draft_max, rank),
        cands,
        unary,
        Vector{Int}(undef, n_draft_max * k_cap),
        Int[0],
        zeros(Float32, n_draft_max * k_cap, rank),
        zeros(Float32, n_draft_max * k_cap, rank),
        zeros(Float32, 1, rank),
        scores,
        Vector{Int}(undef, n_draft_max),
        nothing,
    )
end

mutable struct DFlashDraft{Tgt, L, FC, EN, ON, SH, SP, SS, C, Z}
    target::Tgt              # target tensors: embedding (EmbeddingTable), lm_head (ProjectionWeight), blocks
    layers::Vector{L}        # per draft block: NamedTuple of norms, projections and conv bases
    fc::FC                   # ProjectionWeight (dim, n_target*dim)
    enc_norm::EN             # FrozenParameter (dim): enc.output_norm, applied to fc's output
    output_norm::ON          # FrozenParameter (dim): applied to the block before the lm_head
    sel_hidden::SH           # ProjectionWeight (rank, dim): selector gate
    sel_pred::SP             # EmbeddingTable (vocab_d, rank): predecessor rows
    sel_succ::SS             # EmbeddingTable (vocab_d, rank): successor rows
    kc::Vector{Array{Float32, 3}}   # per layer (d_head, n_kv, ctx): a cached head vector is contiguous
    vc::Vector{Array{Float32, 3}}
    ctx::Int
    have::Int           # context rows 1..have are injected
    block_size::Int
    mask_token::Int
    conv_kernel::Int
    conv_group::Int
    top_k::Int
    rank::Int
    window::Int
    causal::Bool
    eps::Float64
    theta::Float64
    n_heads::Int
    n_kv_heads::Int
    d_head::Int
    cpu::C
    zeros_like::Z
    target_layers::Vector{Int}  # target block counts whose residual rows feed `fc`, in order
    shortlist::Union{Nothing, ShortlistHead}
    scratch::_DFlashScratch
end

"""
    DFlashDraft(target, layers, fc, enc_norm, output_norm, sel_hidden, sel_pred, sel_succ; ...)

A drafter over built weights. `target` is the target's tensors (its embedding
and lm_head are used). `layers` is a vector of NamedTuples with the fields
`attn_norm, attn_conv_proj, attn_conv_base, wq, wk, wv, q_norm, k_norm, wo,
ffn_norm, ffn_conv_proj, ffn_conv_base, gate, up, down`. The KV caches hold
`ctx` rows.
"""
function DFlashDraft(
    target,
    layers,
    fc,
    enc_norm,
    output_norm,
    sel_hidden,
    sel_pred,
    sel_succ;
    ctx::Int,
    block_size::Int,
    mask_token::Int,
    conv_kernel::Int=2,
    conv_group::Int,
    top_k::Int,
    rank::Int,
    window::Int,
    causal::Bool=false,
    eps::Real=1e-6,
    theta::Real=1e7,
    n_heads::Int,
    n_kv_heads::Int,
    d_head::Int,
    target_layers::AbstractVector{<:Integer}=Int[],
    cpu=CPUBackend(),
    shortlist::Union{Nothing, ShortlistHead}=nothing,
    shortlist_k::Int=0,
    shortlist_ids::Union{Nothing, AbstractVector{<:Integer}}=nothing,
)
    ctx >= 1 || error("DFlashDraft: ctx must be positive, got $ctx")
    block_size >= 2 || error("DFlashDraft: block_size must be at least 2, got $block_size")
    isempty(layers) && error("DFlashDraft: no draft layers")
    dim = fc.shape[1]
    dim % conv_group == 0 ||
        error("DFlashDraft: dim $dim is not a multiple of conv_group $conv_group")
    n_heads % n_kv_heads == 0 ||
        error("DFlashDraft: n_heads $n_heads is not a multiple of n_kv_heads $n_kv_heads")
    qdim = n_heads * d_head
    kdim = n_kv_heads * d_head
    ng = div(dim, conv_group)
    sel_hidden.shape == (rank, dim) ||
        error("DFlashDraft: selector gate $(sel_hidden.shape) ≠ ($rank, $dim)")
    for (l, lay) in enumerate(layers)
        ffn = lay.gate.shape[1]
        lay.attn_conv_proj.shape == (2 * conv_kernel * ng, dim) || error(
            "DFlashDraft: layer $l attn_conv_proj $(lay.attn_conv_proj.shape) ≠ ($(2 * conv_kernel * ng), $dim)",
        )
        lay.ffn_conv_proj.shape == (2 * conv_kernel * ng, dim) || error(
            "DFlashDraft: layer $l ffn_conv_proj $(lay.ffn_conv_proj.shape) ≠ ($(2 * conv_kernel * ng), $dim)",
        )
        size(lay.attn_conv_base) == (dim, conv_kernel, 2) || error(
            "DFlashDraft: layer $l attn_conv_base $(size(lay.attn_conv_base)) ≠ ($dim, $conv_kernel, 2)",
        )
        size(lay.ffn_conv_base) == (dim, conv_kernel, 2) || error(
            "DFlashDraft: layer $l ffn_conv_base $(size(lay.ffn_conv_base)) ≠ ($dim, $conv_kernel, 2)",
        )
        lay.wq.shape == (qdim, dim) ||
            error("DFlashDraft: layer $l wq $(lay.wq.shape) ≠ ($qdim, $dim)")
        lay.wk.shape == (kdim, dim) ||
            error("DFlashDraft: layer $l wk $(lay.wk.shape) ≠ ($kdim, $dim)")
        lay.wv.shape == (kdim, dim) ||
            error("DFlashDraft: layer $l wv $(lay.wv.shape) ≠ ($kdim, $dim)")
        lay.wo.shape == (dim, qdim) ||
            error("DFlashDraft: layer $l wo $(lay.wo.shape) ≠ ($dim, $qdim)")
        lay.gate.shape == (ffn, dim) ||
            error("DFlashDraft: layer $l gate $(lay.gate.shape) ≠ ($ffn, $dim)")
        lay.up.shape == (ffn, dim) ||
            error("DFlashDraft: layer $l up $(lay.up.shape) ≠ ($ffn, $dim)")
        lay.down.shape == (dim, ffn) ||
            error("DFlashDraft: layer $l down $(lay.down.shape) ≠ ($dim, $ffn)")
    end
    # the activation prototype walks `blocks` when the embedding is quantized
    zl = _decode_zeros_like(
        cpu,
        hasproperty(target, :blocks) ? target : merge(target, (; blocks=())),
    )
    kc = [zeros(Float32, d_head, n_kv_heads, ctx) for _ in layers]
    vc = [zeros(Float32, d_head, n_kv_heads, ctx) for _ in layers]
    ffn_max = maximum(lay -> lay.gate.shape[1], layers)
    vocab = target.lm_head.shape[1]
    sh = _resolve_shortlist(
        target.lm_head;
        shortlist,
        shortlist_k,
        shortlist_ids,
        max_rows=max(block_size - 1, 1),
    )
    sc = _dflash_scratch(
        block_size,
        dim,
        qdim,
        kdim,
        2 * conv_kernel * ng,
        ffn_max,
        rank,
        top_k,
        n_heads,
        n_kv_heads,
        d_head,
        vocab,
    )
    return DFlashDraft(
        target,
        collect(layers),
        fc,
        enc_norm,
        output_norm,
        sel_hidden,
        sel_pred,
        sel_succ,
        kc,
        vc,
        ctx,
        0,
        block_size,
        mask_token,
        conv_kernel,
        conv_group,
        top_k,
        rank,
        window,
        causal,
        Float64(eps),
        Float64(theta),
        n_heads,
        n_kv_heads,
        d_head,
        cpu,
        zl,
        collect(Int, target_layers),
        sh,
        sc,
    )
end

# Metadata lookup: the first spelling present wins. Fails listing the keys the
# file does have.
function _dflash_meta(kv, names::Tuple{Vararg{String}})
    for n in names
        haskey(kv, n) && return kv[n]
    end
    error(
        "load_dflash_draft: missing metadata $(join(names, " or ")); keys present: " *
        join(sort!(collect(keys(kv))), ", "),
    )
end

function _dflash_tensor(info_by, names::Tuple{Vararg{String}})
    for n in names
        haskey(info_by, n) && return info_by[n]
    end
    error("load_dflash_draft: missing tensor $(join(names, " or "))")
end

_dflash_proj_load(hdr, info) = (
    w=_quant_resident(info) ? _quant_matrix(hdr, info) : _gguf_array(hdr, info);
    ProjectionWeight(; shape=size(w), storage=w)
)

_dflash_table_load(hdr, info) = (
    w=_quant_resident(info) ? _quant_matrix(hdr, info) : _gguf_array(hdr, info);
    EmbeddingTable(; shape=size(w), storage=w)
)

_dflash_norm_load(hdr, info) =
    (a=_gguf_array(hdr, info); FrozenParameter(; shape=size(a), storage=a))

# Conv bases are 3-D F32. `_gguf_array` reverses the axes, so read the raw
# ggml order: base[c, tap, side], 1-based.
_dflash_conv_load(hdr, info) = reshape(
    _dequant_f32(
        hdr.data,
        Int(hdr.data_start) + Int(info.offset),
        info.ggml_type,
        prod(info.dims),
    ),
    info.dims...,
)

"""
    load_dflash_draft(path; ctx::Int, target) -> DFlashDraft

Loads a dflash drafter GGUF. The drafter has no embedding or lm_head of its
own, so `target` (a `load_gguf` tensors tuple) supplies both.
"""
function load_dflash_draft(
    path::AbstractString;
    ctx::Int,
    target,
    shortlist::Union{Nothing, ShortlistHead}=nothing,
    shortlist_k::Int=0,
    shortlist_ids::Union{Nothing, AbstractVector{<:Integer}}=nothing,
)
    hdr = gguf_header(path)
    kv = hdr.kv
    arch = String(get(kv, "general.architecture", ""))
    arch == "dflash" || error("load_dflash_draft: arch $(repr(arch)) is not dflash")
    hasproperty(target, :embedding) && hasproperty(target, :lm_head) ||
        error("load_dflash_draft: target must carry embedding and lm_head")
    meta(names::String...) = _dflash_meta(kv, names)
    nblk = Int(meta("dflash.block_count"))
    dim = Int(meta("dflash.embedding_length"))
    n_heads = Int(meta("dflash.attention.head_count", "dflash.head_count"))
    n_kv = Int(meta("dflash.attention.head_count_kv", "dflash.head_count_kv"))
    d_head = Int(meta("dflash.attention.key_length", "dflash.head_dim"))
    theta = Float64(meta("dflash.rope.freq_base"))
    eps = Float64(meta("dflash.attention.layer_norm_rms_epsilon"))
    block = Int(meta("dflash.block_size"))
    conv_k = Int(meta("dflash.conv_kernel_size"))
    conv_g = Int(meta("dflash.conv_group_size"))
    rank = Int(meta("dflash.selector_rank"))
    top_k = Int(meta("dflash.selector_top_k"))
    tl = meta("dflash.target_layers")
    tl isa Integer &&
        error("load_dflash_draft: dflash.target_layers is a count, not a layer list")
    target_layers = collect(Int, tl)
    n_target = length(target_layers)
    window = Int(meta("dflash.attention.sliding_window", "dflash.sliding_window"))
    causal = Bool(get(kv, "dflash.attention.causal", false))
    mask = Int(meta("tokenizer.ggml.mask_token_id", "dflash.mask_token_id"))

    info_by = Dict(info.name => info for info in hdr.tensors)
    need(names::String...) = _dflash_tensor(info_by, names)
    fc = _dflash_proj_load(hdr, need("fc.weight"))
    enc_norm = _dflash_norm_load(hdr, need("enc.output_norm.weight"))
    output_norm = _dflash_norm_load(hdr, need("output_norm.weight"))
    sel_hidden = _dflash_proj_load(hdr, need("selector_hidden.weight"))
    sel_pred = _dflash_table_load(hdr, need("selector_predecessor.weight"))
    sel_succ = _dflash_table_load(hdr, need("selector_successor.weight"))
    layers = Any[]
    for i in 0:(nblk-1)
        p = "blk.$i."
        push!(
            layers,
            (
                attn_norm=_dflash_norm_load(hdr, need(p * "attn_norm.weight")),
                attn_conv_proj=_dflash_proj_load(hdr, need(p * "attn_conv_proj.weight")),
                attn_conv_base=_dflash_conv_load(
                    hdr,
                    need(p * "attn_conv_base.weight", p * "attn_conv_base"),
                ),
                wq=_dflash_proj_load(hdr, need(p * "attn_q.weight")),
                wk=_dflash_proj_load(hdr, need(p * "attn_k.weight")),
                wv=_dflash_proj_load(hdr, need(p * "attn_v.weight")),
                q_norm=_dflash_norm_load(hdr, need(p * "attn_q_norm.weight")),
                k_norm=_dflash_norm_load(hdr, need(p * "attn_k_norm.weight")),
                wo=_dflash_proj_load(hdr, need(p * "attn_output.weight")),
                ffn_norm=_dflash_norm_load(hdr, need(p * "ffn_norm.weight")),
                ffn_conv_proj=_dflash_proj_load(hdr, need(p * "ffn_conv_proj.weight")),
                ffn_conv_base=_dflash_conv_load(
                    hdr,
                    need(p * "ffn_conv_base.weight", p * "ffn_conv_base"),
                ),
                gate=_dflash_proj_load(hdr, need(p * "ffn_gate.weight")),
                up=_dflash_proj_load(hdr, need(p * "ffn_up.weight")),
                down=_dflash_proj_load(hdr, need(p * "ffn_down.weight")),
            ),
        )
    end
    length(layers) == nblk || error("load_dflash_draft: expected $nblk blocks")
    # the feature matrix is the target layers' rows side by side
    fc.shape[2] == n_target * dim || error(
        "load_dflash_draft: fc in-width $(fc.shape[2]) ≠ $n_target target layers × $dim",
    )
    return DFlashDraft(
        target,
        layers,
        fc,
        enc_norm,
        output_norm,
        sel_hidden,
        sel_pred,
        sel_succ;
        ctx,
        block_size=block,
        mask_token=mask,
        conv_kernel=conv_k,
        conv_group=conv_g,
        top_k,
        rank,
        window,
        causal,
        eps,
        theta,
        n_heads,
        n_kv_heads=n_kv,
        d_head,
        target_layers,
        shortlist,
        shortlist_k,
        shortlist_ids,
    )
end

# --- per-vector and per-row helpers -----------------------------------------

# y = x / rms(x) * w. In place when y === x.
function _df_rmsnorm!(y::AbstractVector, x::AbstractVector, w::AbstractVector, eps::Real)
    scale = inv(sqrt(sum(abs2, x) / length(x) + eps))
    @inbounds for i in eachindex(x)
        y[i] = x[i] * scale * w[i]
    end
    return y
end

function _df_rmsnorm_rows!(Y::AbstractMatrix, X::AbstractMatrix, w::FrozenParameter, eps::Real)
    for r in axes(X, 1)
        _df_rmsnorm!(view(Y, r, :), view(X, r, :), w.storage, eps)
    end
    return Y
end

function _df_rmsnorm_rows(X::AbstractMatrix, w::FrozenParameter, eps::Real)
    return _df_rmsnorm_rows!(similar(X), X, w, eps)
end

# NeoX (half-split) rotary embedding of one head vector at position `pos`.
function _dflash_rope!(x::AbstractVector, pos::Integer, theta::Real)
    d = length(x)
    half = div(d, 2)
    for i in 1:half
        ang = pos * Float64(theta)^(-2 * (i - 1) / d)
        c = cos(ang)
        s = sin(ang)
        a = x[i]
        b = x[i+half]
        x[i] = a * c - b * s
        x[i+half] = a * s + b * c
    end
    return x
end

# RMS-norms every head of every row of X in place, then ropes it. Row r sits at
# position pos0 + r - 1.
function _dflash_heads!(
    X::AbstractMatrix,
    nrm::FrozenParameter,
    n_h::Int,
    d::Int,
    pos0::Int,
    eps::Real,
    theta::Real,
)
    for r in axes(X, 1), h in 1:n_h
        seg = view(X, r, ((h-1)*d+1):(h*d))
        _df_rmsnorm!(seg, seg, nrm.storage, eps)
        _dflash_rope!(seg, pos0 + r - 1, theta)
    end
    return X
end

# y = X * W' over all rows, writing in place into `dst` without per-call matrix allocs.
function _dflash_proj!(m::DFlashDraft, dst::AbstractMatrix, X::AbstractMatrix, w)
    q = _window_quant(w)
    if q !== nothing && _quant_native(q.ggml_type)
        _quant_matmul!(dst, X, q)
        return dst
    end
    ws = w.storage
    if m.cpu isa CPUBackend && _backend_storage_root(ws) isa Array &&
       eltype(dst) === Float32 && eltype(X) === Float32 && eltype(ws) === Float32
        mul!(dst, X, transpose(ws))
        return dst
    end
    nin = size(X, 2)
    nout = size(dst, 2)
    sc = m.scratch
    if nin <= size(sc.x_row, 2) && nout <= size(sc.y_row, 2)
        xr = view(sc.x_row, :, 1:nin)
        yr = view(sc.y_row, :, 1:nout)
    else
        xr = m.zeros_like((1, nin))
        yr = m.zeros_like((1, nout))
    end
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

# y = X * W' over all rows, with the drafter's workload and zeros.
function _dflash_proj(m::DFlashDraft, X::AbstractMatrix, w)
    dst = zeros(Float32, size(X, 1), w.shape[1])
    return _dflash_proj!(m, dst, X, w)
end

# Rows of an embedding-shaped table for token ids (0-based), written into `E`.
function _dflash_table_rows!(
    m::DFlashDraft,
    E::AbstractMatrix,
    table::EmbeddingTable,
    toks::AbstractVector{Int},
)
    embedding_lookup!(
        m.cpu,
        Activation(; shape=size(E), storage=E),
        table,
        toks,
        DecodeWorkload(),
    )
    return E
end

# Rows of an embedding-shaped table for token ids (0-based).
function _dflash_table_rows(
    m::DFlashDraft,
    table::EmbeddingTable,
    toks::AbstractVector{Int},
)
    E = zeros(Float32, length(toks), table.shape[2])
    return _dflash_table_rows!(m, E, table, collect(Int, toks))
end

# The dynamic depthwise conv of one block, `side` 0 or 1. Channel c of group
# grp = (c-1) ÷ G takes its taps from dyn[i, 1 + grp + n_groups*(a + K*side)]
# plus the static base. Row i reads rows i-a for a in 0:K-1, and rows before
# the block's first row are zero.
function _dflash_conv!(
    out::AbstractMatrix,
    hid::AbstractMatrix,
    dyn::AbstractMatrix,
    base::AbstractArray{<:Any, 3},
    side::Int,
    G::Int,
)
    B, dim = size(hid)
    K = size(base, 2)
    ng = div(dim, G)
    kmax = min(K, B) - 1
    @inbounds for i in 1:B, c in 1:dim
        grp = div(c - 1, G)
        acc = 0.0f0
        for a in 0:kmax
            i - a >= 1 || break
            w = dyn[i, 1+grp+ng*(a+K*side)] + base[c, a+1, side+1]
            acc += w * hid[i-a, c]
        end
        out[i, c] = acc
    end
    return out
end

function _dflash_conv(
    hid::AbstractMatrix,
    dyn::AbstractMatrix,
    base::AbstractArray{<:Any, 3},
    side::Int,
    G::Int,
)
    B, dim = size(hid)
    return _dflash_conv!(zeros(Float32, B, dim), hid, dyn, base, side, G)
end

# Indices (1-based) of the k largest entries, highest first. Ties go to the
# lower index, so the 0-based ids come out in the same order as the logits.
function _dflash_top_k(lg::AbstractVector, k::Int)
    k = min(k, length(lg))
    k <= 0 && return Int[]
    top = Int[]
    for i in eachindex(lg)
        v = lg[i]
        if length(top) == k
            v > lg[top[end]] || continue
            pop!(top)
        end
        p = length(top) + 1
        while p > 1 && lg[top[p-1]] < v
            p -= 1
        end
        insert!(top, p, i)
    end
    return top .- 1
end

# Selector scores for each draft row i: S[k, j] = dot(succ_k, pred_j .* gate_i)
# + unary_k. cand[i] are the row's candidate ids, unary[i] their logits, and
# pred_rows[i] the predecessor rows (one for row 1, the previous row's
# candidates after that).
function _dflash_select(cand, unary, gate, succ_rows, pred_rows)
    scores = Matrix{Float32}[]
    for i in eachindex(cand)
        K = length(cand[i])
        P = size(pred_rows[i], 1)
        S = zeros(Float32, K, P)
        for k in 1:K, j in 1:P
            s = 0.0
            for r in eachindex(gate[i])
                s += succ_rows[i][k, r] * pred_rows[i][j, r] * gate[i][r]
            end
            S[k, j] = s + unary[i][k]
        end
        push!(scores, S)
    end
    return scores
end

# Greedy walk: column j of each row's scores picks the candidate, and the pick
# becomes the next column. With p_min > 0 the walk stops before a pick whose
# softmax probability over the row falls below it. Fewer than n_min picks
# returns nothing.
function _dflash_walk(cands, scores; p_min::Real=0.0, n_min::Int=0)
    out = Int[]
    j = 1
    for i in eachindex(cands)
        s = view(scores[i], :, j)
        kbest = argmax(s)
        if p_min > 0
            hi = maximum(s)
            total = 0.0
            for x in s
                total += exp(Float64(x) - Float64(hi))
            end
            1 / total < p_min && break
        end
        push!(out, cands[i][kbest])
        j = kbest
    end
    return length(out) < n_min ? Int[] : out
end

# Zero-alloc block forward into `m.scratch.t_norm[1:B, :]`.
# Returns `(t_view, logits_view)` where `logits_view` reads `m.shortlist` if set
# or lazily allocated `m.scratch.logits_full` otherwise (unless `force_full=true`).
function _dflash_block_hidden!(
    m::DFlashDraft,
    ids::AbstractVector{Int},
    n_draft::Int,
)
    (; target, eps) = m
    sc = m.scratch
    L = length(ids)
    B = n_draft + 1
    dim = m.fc.shape[1]
    qdim = m.n_heads * m.d_head
    kdim = m.n_kv_heads * m.d_head
    conv_dyn_dim = size(sc.ad, 2)

    toks = view(sc.toks, 1:B)
    toks[1] = ids[L]
    @inbounds for i in 2:B
        toks[i] = m.mask_token
    end
    inpL = view(sc.inpL, 1:B, 1:dim)
    _dflash_table_rows!(m, inpL, target.embedding, toks)

    nn = view(sc.nn, 1:B, 1:dim)
    ad = view(sc.ad, 1:B, 1:conv_dyn_dim)
    conv_out = view(sc.conv_out, 1:B, 1:dim)
    q = view(sc.q, 1:B, 1:qdim)
    kb = view(sc.kb, 1:B, 1:kdim)
    vb = view(sc.vb, 1:B, 1:kdim)
    att = view(sc.att, 1:B, 1:qdim)
    o = view(sc.o, 1:B, 1:dim)
    ffn_inp = view(sc.ffn_inp, 1:B, 1:dim)
    y = view(sc.y, 1:B, 1:dim)

    for (l, lay) in enumerate(m.layers)
        _df_rmsnorm_rows!(nn, inpL, lay.attn_norm, eps)
        _dflash_proj!(m, ad, nn, lay.attn_conv_proj)
        _dflash_conv!(conv_out, nn, ad, lay.attn_conv_base, 0, m.conv_group)
        _dflash_proj!(m, q, conv_out, lay.wq)
        _dflash_proj!(m, kb, conv_out, lay.wk)
        _dflash_proj!(m, vb, conv_out, lay.wv)
        _dflash_heads!(q, lay.q_norm, m.n_heads, m.d_head, L - 1, eps, m.theta)
        _dflash_heads!(kb, lay.k_norm, m.n_kv_heads, m.d_head, L - 1, eps, m.theta)
        _dflash_block_attn!(m, att, l, q, kb, vb, L)
        _dflash_proj!(m, o, att, lay.wo)
        _dflash_conv!(conv_out, o, ad, lay.attn_conv_base, 1, m.conv_group)
        @inbounds for j in 1:dim, i in 1:B
            ffn_inp[i, j] = conv_out[i, j] + inpL[i, j]
        end

        _df_rmsnorm_rows!(nn, ffn_inp, lay.ffn_norm, eps)
        _dflash_proj!(m, ad, nn, lay.ffn_conv_proj)
        _dflash_conv!(conv_out, nn, ad, lay.ffn_conv_base, 0, m.conv_group)
        ffn = lay.gate.shape[1]
        gt = view(sc.gt, 1:B, 1:ffn)
        up = view(sc.up, 1:B, 1:ffn)
        act = view(sc.act, 1:B, 1:ffn)
        _dflash_proj!(m, gt, conv_out, lay.gate)
        _dflash_proj!(m, up, conv_out, lay.up)
        @inbounds for j in 1:ffn, i in 1:B
            g = gt[i, j]
            act[i, j] = g * (1.0f0 / (1.0f0 + exp(-g))) * up[i, j]
        end
        _dflash_proj!(m, y, act, lay.down)
        _dflash_conv!(conv_out, y, ad, lay.ffn_conv_base, 1, m.conv_group)
        @inbounds for j in 1:dim, i in 1:B
            inpL[i, j] = conv_out[i, j] + ffn_inp[i, j]
        end
    end

    t_norm = view(sc.t_norm, 1:B, 1:dim)
    _df_rmsnorm_rows!(t_norm, inpL, m.output_norm, eps)
    return t_norm
end

function _dflash_block!(
    m::DFlashDraft,
    ids::AbstractVector{Int},
    n_draft::Int;
    force_full::Bool=false,
)
    t_norm = _dflash_block_hidden!(m, ids, n_draft)
    B = n_draft + 1
    dim = m.fc.shape[1]
    t_draft = view(t_norm, 2:B, 1:dim)
    if !force_full && m.shortlist !== nothing
        lg = _shortlist_logits!(m.shortlist, t_draft)
        return t_norm, lg
    end
    vocab = m.target.lm_head.shape[1]
    sc = m.scratch
    if sc.logits_full === nothing || size(sc.logits_full, 1) < n_draft || size(sc.logits_full, 2) != vocab
        sc.logits_full = zeros(Float32, max(m.block_size - 1, n_draft), vocab)
    end
    lg = view(sc.logits_full::Matrix{Float32}, 1:n_draft, 1:vocab)
    _dflash_proj!(m, lg, t_draft, m.target.lm_head)
    return t_norm, lg
end

# Block forward. Returns the normed block rows (B, dim) and the logits of block
# rows 2..B (n_draft, vocab). The persistent caches are read, never written.
function _dflash_block(m::DFlashDraft, ids::AbstractVector{Int}, n_draft::Int)
    t_norm, lg = _dflash_block!(m, ids, n_draft; force_full=true)
    return copy(t_norm), copy(lg)
end

# Attention for the block's B query rows over the context rows 1..L-1 and all B
# block rows. Block row i sits at rope position L+i-2, and a context row r at
# r-1. A context row is kept while its distance to the query is below the
# sliding window. The block is not causal. Each (row, head) pair is one job;
# large calls split the jobs across threads.
struct _DFlashAttnRunner{QT, KT, VT, OT}
    qt::QT
    kt::KT
    vt::VT
    outt::OT
    attn_sc::Matrix{Float64}
    kc::Array{Float32, 3}
    vc::Array{Float32, 3}
    L::Int
    B::Int
    d::Int
    nh::Int
    group::Int
    win::Int
    causal::Bool
    scale::Float32
end

function (r::_DFlashAttnRunner)(js)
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
        for row in r_lo:(L-1)
            nk += 1
            s = 0.0f0
            @simd for e in 1:d
                s += qt[e, hd, i] * kc[e, kvh, row]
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
        inv_tot = 1.0 / tot
        z = 0
        for row in r_lo:(L-1)
            z += 1
            w = Float32(attn_sc[z, job] * inv_tot)
            @simd for e in 1:d
                outt[e, hd, i] += w * vc[e, kvh, row]
            end
        end
        for j in 1:j_hi
            z += 1
            w = Float32(attn_sc[z, job] * inv_tot)
            @simd for e in 1:d
                outt[e, hd, i] += w * vt[e, kvh, j]
            end
        end
    end
    return nothing
end

function _dflash_block_attn!(
    m::DFlashDraft,
    out_mat::AbstractMatrix,
    l::Int,
    q::AbstractMatrix,
    kb::AbstractMatrix,
    vb::AbstractMatrix,
    L::Int;
    threaded::Union{Nothing, Bool}=nothing,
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
    B_max = size(sc.qt, 3)
    nmax = max(L - 1, 0) + B
    jobs = B * nh
    if B <= B_max
        qt = view(sc.qt, :, :, 1:B)
        kt = view(sc.kt, :, :, 1:B)
        vt = view(sc.vt, :, :, 1:B)
        outt = view(sc.outt, :, :, 1:B)
        if size(sc.attn_sc, 1) < nmax || size(sc.attn_sc, 2) < jobs
            sc.attn_sc = zeros(Float64, max(nmax, size(sc.attn_sc, 1)), max(jobs, size(sc.attn_sc, 2)))
        end
        attn_sc = sc.attn_sc
        _dflash_attn_exec!(out_mat, qt, kt, vt, outt, attn_sc, kc, vc, q, kb, vb, L, B, d, nh, nkv, group, m.window, m.causal, scale, nmax, jobs, threaded)
    else
        qt = Array{Float32, 3}(undef, d, nh, B)
        kt = Array{Float32, 3}(undef, d, nkv, B)
        vt = Array{Float32, 3}(undef, d, nkv, B)
        outt = Array{Float32, 3}(undef, d, nh, B)
        attn_sc = zeros(Float64, nmax, jobs)
        _dflash_attn_exec!(out_mat, qt, kt, vt, outt, attn_sc, kc, vc, q, kb, vb, L, B, d, nh, nkv, group, m.window, m.causal, scale, nmax, jobs, threaded)
    end
    return out_mat
end

function _dflash_attn_exec!(
    out_mat::AbstractMatrix,
    qt,
    kt,
    vt,
    outt,
    attn_sc::Matrix{Float64},
    kc::Array{Float32, 3},
    vc::Array{Float32, 3},
    q::AbstractMatrix,
    kb::AbstractMatrix,
    vb::AbstractMatrix,
    L::Int,
    B::Int,
    d::Int,
    nh::Int,
    nkv::Int,
    group::Int,
    win::Int,
    causal::Bool,
    scale::Float32,
    nmax::Int,
    jobs::Int,
    threaded::Union{Nothing, Bool},
)
    @inbounds for i in 1:B
        for hd in 1:nh, e in 1:d
            qt[e, hd, i] = Float32(q[i, (hd - 1) * d + e])
        end
        for kvh in 1:nkv, e in 1:d
            col = (kvh - 1) * d + e
            kt[e, kvh, i] = Float32(kb[i, col])
            vt[e, kvh, i] = Float32(vb[i, col])
        end
    end
    fill!(outt, 0.0f0)
    runner = _DFlashAttnRunner(qt, kt, vt, outt, attn_sc, kc, vc, L, B, d, nh, group, win, causal, scale)
    if something(threaded, _attention_rows_threaded(jobs, nmax * d))
        _attention_rows!(runner, jobs)
    else
        runner(1:jobs)
    end
    @inbounds for i in 1:B, hd in 1:nh, e in 1:d
        out_mat[i, (hd - 1) * d + e] = outt[e, hd, i]
    end
    return out_mat
end

function _dflash_block_attn(
    m::DFlashDraft,
    l::Int,
    q::AbstractMatrix,
    kb::AbstractMatrix,
    vb::AbstractMatrix,
    L::Int;
    threaded::Union{Nothing, Bool}=nothing,
)
    B = size(q, 1)
    out_mat = zeros(Float32, B, m.n_heads * m.d_head)
    return _dflash_block_attn!(m, out_mat, l, q, kb, vb, L; threaded)
end

"""
    dflash_rows!(m, pos, X)

Takes target features for ids `pos .. pos+n-1`, with X an (n, n_target*dim)
matrix. Each row is normed into the context and written into every layer's K
and V cache. Same bookkeeping as `mtp_rows!`: gaps and overflow are errors.
"""
function dflash_rows!(m::DFlashDraft, pos::Int, X::AbstractMatrix)
    n = size(X, 1)
    pos >= 1 || error("dflash_rows!: position $pos is below 1")
    size(X, 2) == m.fc.shape[2] || error(
        "dflash_rows!: features are $(size(X, 2)) wide, the drafter takes $(m.fc.shape[2])",
    )
    pos + n - 1 <= m.ctx ||
        error("dflash_rows!: rows to $(pos + n - 1) exceed the drafter's ctx $(m.ctx)")
    pos <= m.have + 1 || error("dflash_rows!: row $pos leaves a gap after row $(m.have)")
    n == 0 && return m
    d = m.d_head
    g = _df_rmsnorm_rows(_dflash_proj(m, Float32.(X), m.fc), m.enc_norm, m.eps)
    for (l, lay) in enumerate(m.layers)
        K = _dflash_proj(m, g, lay.wk)
        V = _dflash_proj(m, g, lay.wv)
        _dflash_heads!(K, lay.k_norm, m.n_kv_heads, d, pos - 1, m.eps, m.theta)
        for r in 1:n
            p = pos + r - 1
            for h in 1:m.n_kv_heads
                seg = ((h-1)*d+1):(h*d)
                m.kc[l][:, h, p] .= view(K, r, seg)
                m.vc[l][:, h, p] .= view(V, r, seg)
            end
        end
    end
    m.have = pos + n - 1
    return m
end

"""
    dflash_draft!(m, ids, k; p_min=0.0, n_min=0) -> Vector{Int}

Up to `k` draft ids after `ids[end]`. The target has consumed `ids[1:end-1]`,
so context rows must cover those. The block is `[ids[end], mask, ...]`, sized
`min(k, block_size-1, ctx-L)`. The block's K and V are temporaries, and the
caches are left as they were. Returns an empty vector if fewer than `n_min`
ids pass the `p_min` gate.
"""
function _dflash_walk_topk!(
    m::DFlashDraft,
    ids::AbstractVector{Int},
    t_draft::AbstractMatrix,
    n_draft::Int,
    K::Int;
    p_min::Real=0.0,
    n_min::Int=0,
)
    L = length(ids)
    sc = m.scratch
    dim = m.fc.shape[1]
    rank = m.rank

    for i in 1:n_draft
        base = (i - 1) * K
        @inbounds for j in 1:K
            sc.cflat[base + j] = sc.cands[i][j]
        end
    end

    G = view(sc.gate_mat, 1:n_draft, 1:rank)
    _dflash_proj!(m, G, view(t_draft, 1:n_draft, 1:dim), m.sel_hidden)
    ntot = n_draft * K
    cflat_view = view(sc.cflat, 1:ntot)
    succ_flat = view(sc.succ_flat, 1:ntot, 1:rank)
    pred_flat = view(sc.pred_flat, 1:ntot, 1:rank)
    _dflash_table_rows!(m, succ_flat, m.sel_succ, cflat_view)
    _dflash_table_rows!(m, pred_flat, m.sel_pred, cflat_view)
    sc.anchor_tok[1] = ids[L]
    _dflash_table_rows!(m, sc.anchor_row, m.sel_pred, sc.anchor_tok)

    j = 1
    n_out = 0
    @inbounds for i in 1:n_draft
        P = i == 1 ? 1 : K
        S = sc.scores[i]
        s0 = (i - 1) * K
        p0 = (i - 2) * K
        for col in 1:P
            for r in 1:K
                acc = 0.0f0
                if i == 1
                    @simd for rr in 1:rank
                        acc += succ_flat[s0 + r, rr] * sc.anchor_row[1, rr] * G[1, rr]
                    end
                else
                    @simd for rr in 1:rank
                        acc += succ_flat[s0 + r, rr] * pred_flat[p0 + col, rr] * G[i, rr]
                    end
                end
                S[r, col] = acc + sc.unary[i][r]
            end
        end
        kbest = 1
        best_v = S[1, j]
        for r in 2:K
            v = S[r, j]
            if v > best_v
                best_v = v
                kbest = r
            end
        end
        if p_min > 0
            total = 0.0
            for r in 1:K
                total += exp(Float64(S[r, j]) - Float64(best_v))
            end
            1.0 / total < p_min && break
        end
        n_out += 1
        sc.out_ids[n_out] = sc.cands[i][kbest]
        j = kbest
    end
    n_out < n_min && return Int[]
    return sc.out_ids[1:n_out]
end

function dflash_draft_logits!(
    m::DFlashDraft,
    ids::AbstractVector{Int},
    t_norm::AbstractMatrix,
    lg::AbstractMatrix;
    p_min::Real=0.0,
    n_min::Int=0,
)
    n_draft = size(lg, 1)
    n_draft <= 0 && return Int[]
    sc = m.scratch
    vocab_ids = m.shortlist === nothing ? nothing : m.shortlist.ids
    K = min(m.top_k, size(lg, 2))
    K <= 0 && return Int[]
    dim = m.fc.shape[1]

    for i in 1:n_draft
        _topk_logits_row!(sc.cands[i], sc.unary[i], view(lg, i, :), vocab_ids, K)
    end
    return _dflash_walk_topk!(m, ids, view(t_norm, 2:(n_draft + 1), 1:dim), n_draft, K; p_min, n_min)
end

function dflash_draft_topk!(
    m::DFlashDraft,
    ids::AbstractVector{Int},
    t_draft::AbstractMatrix,
    topk_ids::AbstractMatrix{<:Integer},
    topk_vals::AbstractMatrix{Float32};
    p_min::Real=0.0,
    n_min::Int=0,
)
    n_draft = size(t_draft, 1)
    n_draft <= 0 && return Int[]
    K = min(m.top_k, size(topk_ids, 1))
    K <= 0 && return Int[]
    size(topk_ids, 2) >= n_draft && size(topk_vals, 1) >= K && size(topk_vals, 2) >= n_draft ||
        error("dflash_draft_topk!: topk buffers too small for ($K, $n_draft)")
    sc = m.scratch
    @inbounds for i in 1:n_draft
        ci = sc.cands[i]
        ui = sc.unary[i]
        for j in 1:K
            ci[j] = Int(topk_ids[j, i])
            ui[j] = topk_vals[j, i]
        end
    end
    return _dflash_walk_topk!(m, ids, t_draft, n_draft, K; p_min, n_min)
end

function dflash_draft!(
    m::DFlashDraft,
    ids::AbstractVector{Int},
    k::Int;
    p_min::Real=0.0,
    n_min::Int=0,
)
    L = length(ids)
    L >= 1 || error("dflash_draft!: no ids")
    m.have >= L - 1 || error("dflash_draft!: context rows end at $(m.have), need $(L - 1)")
    n_draft = min(k, m.block_size - 1, m.ctx - L)
    n_draft <= 0 && return Int[]
    t_norm, lg = _dflash_block!(m, ids, n_draft)
    return dflash_draft_logits!(m, ids, t_norm, lg; p_min, n_min)
end

"""
    reset!(m::DFlashDraft)

Forgets every context row, for a new conversation.
"""
function reset!(m::DFlashDraft)
    m.have = 0
    return m
end
