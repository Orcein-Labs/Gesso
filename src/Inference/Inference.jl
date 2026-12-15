# Inference — engine (§XXIX, §XXX; Phase 5) + Phase 2 reference interpreter.
#
# Phase 2 slice (§LXXV): the reference PREFILL interpreter. This is the CPU
# oracle that makes `toy2` executable and produces the known logits — it is
# NOT the serving engine (scheduler, batching, sessions are Phase 5).
#
# Laws:
#   * Uses CPUBackend + PrefillWorkload only (§LXXV).
#   * All math goes through the operator surface (rmsnorm!, matmul!, rope!,
#     softmax!, swiglu!, embedding_lookup!) — the interpreter composes; it
#     does not reimplement operator math.
#   * Residuals are interpreter-level `storage` addition (§LXXV: no `add!`).
#   * The tied output head reuses the embedding table's materialized bytes
#     (the definition of a tied head); no second table is created.
#   * Float64 end to end. Deterministic: same inputs ⇒ bit-identical outputs
#     in-process.
#
# Phase 3 slice (§LXXVI item A): GQA (repeat KV heads for the score/value
# contraction only; the cache stays at n_kv_heads), an optional `final_rms`
# in `tensors` (applied before the tied head; absent ⇒ toy2 path untouched),
# and `eps` / `theta` threaded as keyword defaults — never hardcoded config
# constants.
#
# Phase 4 slice (§LXXVII items B/C): the interpreter is backend-generic.
# `backend` defaults to CPUBackend so every CPU path is bit-identical; with
# a GPU backend (`LavaBackend()`, or the optional `CUDABackend()`) the tensors
# MUST already be on device (to_device
# is the explicit transfer — the interpreter never copies, and host Array
# storage under a non-CPU backend is ERR_INVALID_PLAN). All buffers are
# allocated with `similar` off the tensors' storage, so device memory lands
# on the device. CPU keeps its scalar contraction loops bit-for-bit; other
# backends use the same math expressed as range broadcasts + CUBLAS.

module Inference

using ..Gesso:
    env_disabled,
    env_profile,
    env_profile_on,
    env_tune,
    AbstractGessoBackend,
    CPUBackend,
    Activation,
    EmbeddingTable,
    ProjectionWeight,
    FrozenParameter,
    TemporaryWorkspace,
    backend_name,
    _backend_storage_root,
    gesso_error,
    LoweringNotImplemented,
    ERR_INVALID_PLAN,
    ERR_RESOURCE_LIMIT,
    ERR_NUMERICAL_INSTABILITY,
    ERR_RUNTIME,
    ReceiptSink,
    default_receipt_sink,
    emit!,
    new_receipt,
    embedding_lookup!,
    rmsnorm!,
    rope!,
    matmul!,
    softmax!,
    swiglu!,
    _cpu_gated_delta_rule!,
    _cpu_causal_conv1d_silu!,
    _cpu_sigmoid_mul!,
    _cpu_geglu!,
    _cpu_swiglu_range!,
    _cpu_rethrow_task_error,
    _cpu_split_rows!,
    _cpu_f32_scratch,
    _cpu_f32_scratch_release!,
    _cpu_f32_tile,
    _cpu_silu,
    _cpu_sigmoid,
    _cpu_exp,
    _cpu_softplus,
    _cpu_router_logits!,
    _cpu_moe_topk_swiglu!
using ..Semantics: PrefillWorkload, DecodeWorkload
using ..Parameters: KVCache, SemanticTensor, ExpertWeight

# Phase 3 (§LXXVI item B): the importer composes ModelIR primitives — same
# vocabulary, a new composition (§VIII: no LlamaModel type)
using ..ModelIR: Embedding, RMSNorm, RoPE, Attention, SwiGLU, Block, Model

"""
    reference_prefill(model, tensors, tokens) -> Matrix{Float64}

Run the toy reference model's forward pass over `tokens` (0-based ids) and
return logits with shape `(vocab_size, seq_len)` — column `t` holds the
next-token logits after consuming tokens `1..t`.

`model` is a `Gesso.Model`; `tensors` is the materialized tensor set
(weight walk per the fixture protocol — see test/fixtures/toy/README.md):

    (embedding, blocks, lm_head)

with `blocks` a vector of per-block named tuples
`(wq, wk, wv, wo, wgate, wup, wdown, attn_rms, ffn_rms)`.

Block recipe (pre-norm, §LXXV): rmsnorm → q/k/v projections → split heads
→ rope → scaled scores → causal softmax → attention @ v → merge heads →
output projection → residual; then rmsnorm → gate/up → swiglu → down →
residual. Tied embedding head: `logits = h * transpose(E)`.

Phase 3 (§LXXVI item A): `eps` (default 1e-6) and `theta` (default
10000.0) thread into `rmsnorm!` / `rope!` — toy2's values, unchanged. If
`tensors` carries a non-`nothing` `final_rms::FrozenParameter`, a final
RMSNorm is applied after the last block, before the tied head (Llama's
`model.norm`; toy2 omits it). `hidden=true` returns those final-normed states, `(dim, seq_len)`, and skips the head.GQA supported (`n_kv_heads < n_heads`): K/V cached at `n_kv_heads` and
repeated per query head only inside the attention contraction.

Pass `backend=LavaBackend()` (the GPU default) to run on any Vulkan GPU, or
`backend=CUDABackend()` for the optional NVIDIA path (§LXXVII). The
`tensors` must already be on device (`to_device`); the interpreter never
copies host memory, and host Array storage under a non-CPU backend is
`ERR_INVALID_PLAN`.
"""

_block_mixer(bt) = haskey(bt, :mixer) ? bt.mixer : :full_attention

include("decode_profile.jl")       # GESSO_PROFILE=decode stage profiler
include("kv_format.jl")            # GESSO_KV_FORMAT cache storage: f32, f16, q8, q4h
include("kv_tier.jl")              # exact row-split attention partials + log-sum-exp merge (CPU)
include("generate_state.jl")       # KV and GDN state carried between generate calls

const _T_GDN_NS = Ref(Int64(0))
const _T_ATTN_NS = Ref(Int64(0))
const _T_FFN_NS = Ref(Int64(0))

function _gdn_states(tensors, zeros_like)
    n = length(tensors.blocks)
    conv = Vector{Any}(undef, n)
    rec = Vector{Any}(undef, n)
    spec = haskey(tensors, :spec) ? tensors.spec : nothing
    mx = spec === nothing ? nothing : spec.mixer
    for bi in 1:n
        if mx !== nothing && _block_mixer(tensors.blocks[bi]) === :linear_attention
            key_dim = mx.num_key_heads * mx.key_head_dim
            value_dim = mx.num_value_heads * mx.value_head_dim
            conv_dim = 2 * key_dim + value_dim
            conv[bi] = zeros_like((conv_dim, mx.conv_kernel_dim - 1))
            rec[bi] = zeros_like((mx.num_value_heads, mx.key_head_dim, mx.value_head_dim))
        elseif mx isa ShortConvSpec && _block_mixer(tensors.blocks[bi]) === :short_convolution
            conv[bi] = zeros_like((spec.hidden_size, mx.conv_kernel_dim - 1))
            rec[bi] = nothing
        else
            conv[bi] = nothing
            rec[bi] = nothing
        end
    end
    return conv, rec
end

function _tensor_head_dim(model, tensors)
    if tensors isa NamedTuple && haskey(tensors, :spec) && tensors.spec !== nothing
        return tensors.spec.head_dim
    end
    n_heads = model.blocks[1].attention.n_heads
    dim = model.embedding.dim
    dim % n_heads == 0 || error("dim $dim is not divisible by n_heads $n_heads")
    return div(dim, n_heads)
end

function _spec_has_feature(tensors, feature::Symbol)
    haskey(tensors, :spec) || return false
    spec = tensors.spec
    return spec !== nothing && hasproperty(spec, :features) && feature in spec.features
end

function _tensor_rotary_dim(tensors)
    policy = tensors isa NamedTuple && haskey(tensors, :rope) ? tensors.rope : nothing
    return policy === nothing ? 0 : Int(policy.rotary_dim)
end

function reference_prefill(
    model,
    tensors,
    tokens::AbstractVector{Int};
    backend::AbstractGessoBackend=CPUBackend(),
    eps::Real=1e-6,
    theta=nothing,
    hidden::Bool=false,
)
    isempty(tokens) && error("reference_prefill: token sequence is empty")
    theta=_resolved_rope_theta(tensors, theta)
    _infer_device_storage!(:reference_prefill, backend, tensors)
    cpu = backend
    wl = PrefillWorkload()
    seq = length(tokens)
    _backend_prefill_pass!(cpu, seq)
    dim = model.embedding.dim
    n_heads = model.blocks[1].attention.n_heads
    n_kv_heads = model.blocks[1].attention.n_kv_heads
    d_head = _tensor_head_dim(model, tensors)
    qdim = n_heads * d_head
    group = div(n_heads, n_kv_heads)
    n_heads == n_kv_heads * group ||
        error("reference_prefill: n_kv_heads $n_kv_heads does not divide n_heads $n_heads")
    all(
        b -> b.attention.n_heads == n_heads && b.attention.n_kv_heads == n_kv_heads,
        model.blocks,
    ) || error(
        "reference_prefill: uniform head counts across blocks required (toy2 is uniform)",
    )

    positions = collect(0:(seq-1))            # 0-based (§LXXV)
    # BREADTH-0 Pass D: the positional policy TRAVELS WITH the imported model.
    # `nothing` for every unscaled model ⇒ the oracle evaluates its original
    # expression ⇒ Llama is bit-identical (regression law §XIII).
    inv_freq = tensors_rope_inv_freq(tensors, d_head; theta)
    rotary_dim = _tensor_rotary_dim(tensors)
    on_cpu = backend_name(cpu) === :cpu
    zeros_like = _zeros_like_factory(cpu, tensors)

    # hidden states: (seq, dim)
    h = Activation(; shape=(seq, dim), storage=zeros_like((seq, dim)))
    embedding_lookup!(cpu, h, tensors.embedding, tokens, wl)
    if _spec_has_feature(tensors, :embedding_scale)
        _apply_embedding_scale!(cpu, h, tensors)
    end

    # scratch — allocated once per forward, written in place
    normed = Activation(; shape=(seq, dim), storage=zeros_like((seq, dim)))
    q = Activation(; shape=(seq, qdim), storage=zeros_like((seq, qdim)))
    gate_attn = Activation(; shape=(seq, qdim), storage=zeros_like((seq, qdim)))
    gate_head = Activation(; shape=(seq, n_heads), storage=zeros_like((seq, n_heads)))
    kdim = n_kv_heads * d_head
    k = Activation(; shape=(seq, kdim), storage=zeros_like((seq, kdim)))
    v = Activation(; shape=(seq, kdim), storage=zeros_like((seq, kdim)))
    qh = Activation(;
        shape=(seq, n_heads, d_head),
        storage=zeros_like((seq, n_heads, d_head)),
    )
    kh = Activation(;
        shape=(seq, n_kv_heads, d_head),
        storage=zeros_like((seq, n_kv_heads, d_head)),
    )
    vh = Activation(;
        shape=(seq, n_kv_heads, d_head),
        storage=zeros_like((seq, n_kv_heads, d_head)),
    )
    attn = Activation(;
        shape=(seq, n_heads, d_head),
        storage=zeros_like((seq, n_heads, d_head)),
    )
    merged = Activation(; shape=(seq, qdim), storage=zeros_like((seq, qdim)))
    sub = Activation(; shape=(seq, dim), storage=zeros_like((seq, dim)))
    normed2 = Activation(; shape=(seq, dim), storage=zeros_like((seq, dim)))
    gate = Activation(;
        shape=(seq, model.blocks[1].ffn.hidden),
        storage=zeros_like((seq, model.blocks[1].ffn.hidden)),
    )
    up = Activation(;
        shape=(seq, model.blocks[1].ffn.hidden),
        storage=zeros_like((seq, model.blocks[1].ffn.hidden)),
    )
    act = Activation(;
        shape=(seq, model.blocks[1].ffn.hidden),
        storage=zeros_like((seq, model.blocks[1].ffn.hidden)),
    )
    down = Activation(; shape=(seq, dim), storage=zeros_like((seq, dim)))
    scores = TemporaryWorkspace(; shape=(seq, seq), storage=zeros_like((seq, seq)))
    scores_out = TemporaryWorkspace(; shape=(seq, seq), storage=zeros_like((seq, seq)))
    g4_scratch = _Gemma4Scratch()

    for (bi, blk) in enumerate(model.blocks)
        bt = tensors.blocks[bi]

        if haskey(bt, :gemma4_layer)
            _gemma4_prefill_block!(cpu, h, bt, tensors, positions, wl, eps, zeros_like; scratch=g4_scratch)
            continue
        end

        # --- attention sublayer (pre-norm) -----------------------------------
        if _block_mixer(bt) === :short_convolution
            _short_convolution_block!(cpu, h, normed, sub, bt, wl, eps, zeros_like)
            _sandwich_post!(cpu, sub, bt, :attn_post_rms, wl, eps, zeros_like)
            h.storage .+= sub.storage
        elseif _block_mixer(bt) === :linear_attention
            _hybrid_linear_block!(
                cpu,
                h,
                normed,
                sub,
                bt,
                tensors.spec,
                wl,
                eps,
                zeros_like,
            )
            h.storage .+= sub.storage
        else
            rmsnorm!(cpu, normed, h, bt.attn_rms, wl; eps)
            matmul!(cpu, q, normed, bt.wq, wl)
            matmul!(cpu, k, normed, bt.wk, wl)
            matmul!(cpu, v, normed, bt.wv, wl)

            # split heads: feature f (0-based) = head * d_head + j (head-major
            # packing, matching the packed Wk/Wv rows of the weight walk)
            _split_heads!(qh, q, n_heads, d_head)
            _split_heads!(kh, k, n_kv_heads, d_head)
            _split_heads!(vh, v, n_kv_heads, d_head)
            if haskey(bt, :wq_norm)
                rmsnorm!(cpu, qh, qh, bt.wq_norm, wl; eps)
                rmsnorm!(cpu, kh, kh, bt.wk_norm, wl; eps)
            end

            br = _block_rope(bt, theta, inv_freq, rotary_dim)
            rope!(
                cpu,
                qh,
                kh,
                positions,
                wl;
                theta=br.theta,
                inv_freq=br.inv_freq,
                interleaved=_tensors_rope_interleaved(tensors),
                rotary_dim=br.rotary_dim,
            )

            # repeat KV heads for the contraction only (identity when MHA)
            kx = _repeat_heads(kh, group)
            vx = _repeat_heads(vh, group)

            _attention_heads!(
                cpu,
                attn.storage,
                scores,
                scores_out,
                qh.storage,
                kx.storage,
                vx.storage,
                n_heads,
                d_head,
                seq,
                seq,
                wl;
                window=_block_window(bt),
            )

            _merge_heads!(merged, attn, n_heads, d_head)
            if haskey(bt, :wattn_gate)
                matmul!(cpu, gate_attn, normed, bt.wattn_gate, wl)
                _sigmoid_mul!(cpu, merged.storage, merged.storage, gate_attn.storage)
            end
            if haskey(bt, :wattn_head_gate)
                _head_gate_proj!(cpu, gate_head, normed, bt.wattn_head_gate, wl)
                _head_gate_mul!(cpu, merged.storage, gate_head.storage, d_head)
            end
            matmul!(cpu, sub, merged, bt.wo, wl)
            _sandwich_post!(cpu, sub, bt, :attn_post_rms, wl, eps, zeros_like)
            h.storage .+= sub.storage               # residual (interpreter add)
        end

        # --- ffn sublayer (pre-norm) -----------------------------------------
        rmsnorm!(cpu, normed2, h, bt.ffn_rms, wl; eps)
        _ffn_block!(cpu, down, gate, up, act, normed2, bt, wl, zeros_like)
        _sandwich_post!(cpu, down, bt, :ffn_post_rms, wl, eps, zeros_like)
        h.storage .+= down.storage              # residual
        _maybe_loop_end_rms!(cpu, h, normed2, bt, tensors, wl, eps)
    end

    # Llama applies a final RMSNorm before the head (§LXXVI); toy2 has none
    # and skips this branch entirely.
    final_rms = haskey(tensors, :final_rms) ? tensors.final_rms : nothing
    hhead = h
    if final_rms !== nothing
        finaln = Activation(; shape=(seq, dim), storage=zeros_like((seq, dim)))
        rmsnorm!(cpu, finaln, h, final_rms, wl; eps)
        hhead = finaln
    end
    # `hidden=true`: the final-normed states the head would read, (dim, seq).
    hidden && return permutedims(hhead.storage)

    # tied embedding head: logits(t, :) = hhead(t, :) * Eᵀ → (seq, vocab).
    # The head's weight IS the embedding table (tied) — same bytes, viewed
    # as the lm_head projection; no second table is materialized.
    lm_head = tensors.lm_head
    seqvocab = Activation(;
        shape=(seq, size(lm_head.storage, 1)),
        storage=zeros_like((seq, size(lm_head.storage, 1))),
    )
    matmul!(cpu, seqvocab, hhead, lm_head, wl)
    if _spec_has_feature(tensors, :logit_softcap)
        _apply_logit_softcap!(cpu, seqvocab, tensors)
    end
    return _logits_transpose(seqvocab.storage)  # (vocab, seq)
end

# `permutedims` of the (seq, vocab) logits. A 256-token prompt on Spark's
# 131k-token vocabulary is a 268 MB Float64 copy, so prefill-sized ones split
# the vocab across threads. It is a copy either way.
function _logits_transpose(x)
    x isa Matrix && Threads.nthreads() > 1 && length(x) >= 1 << 20 || return permutedims(x)
    seq, n = size(x)
    out = similar(x, n, seq)
    nc = Threads.nthreads()
    @sync for c in 1:nc
        lo = div((c - 1) * n, nc) + 1
        hi = div(c * n, nc)
        Threads.@spawn permutedims!(
            view(out, ($lo):($hi), :),
            view(x, :, ($lo):($hi)),
            (2, 1),
        )
    end
    return out
end

# Hybrid extras as Inference-internal dispatch (Phase 10F pattern). Default
# bodies are the CPU oracle; CUDA/Lava extensions add more-specific methods
# on their backend tag. These are not public `op!` stubs — planners still
# see :linear_attention via `supports`, and the engine composes.
function _gated_delta_rule!(
    backend,
    out,
    q,
    k,
    v,
    g,
    beta,
    state;
    l2norm::Bool=true,
    v_head_tiled::Bool=false,
)
    return _cpu_gated_delta_rule!(out, q, k, v, g, beta, state; l2norm, v_head_tiled)
end

function _causal_conv1d_silu!(backend, dst, x, weight, conv_state)
    return _cpu_causal_conv1d_silu!(dst, x, weight, conv_state)
end

# dst = src .* sigmoid(gate), elementwise. Prefill-sized arrays split contiguous
# ranges over the shared CPU pool; each element is the same product either way.
# Decode-sized ones keep the plain loop. Qwen3.5-2B pp512 on 16 threads: prefill
# 2.271 -> 2.215 s, same ids.
function _sigmoid_mul!(backend, dst, src, gate)
    n = length(dst)
    if dst isa Array && src isa Array && gate isa Array && Threads.nthreads() > 1 &&
       n >= 1 << 18 && length(src) == n && length(gate) == n
        nc = Threads.nthreads()
        _pool_run_chunks!(nc) do c
            lo = div((c - 1) * n, nc) + 1
            hi = div(c * n, nc)
            _cpu_sigmoid_mul!(view(dst, lo:hi), view(src, lo:hi), view(gate, lo:hi))
        end
        return dst
    end
    return _cpu_sigmoid_mul!(dst, src, gate)
end

# GEGLU FFN activation, act = gelu(gate) .* up with the exact (erf) GELU.
# The erf series is costly, so prefill-sized arrays split contiguous ranges
# across threads; decode-sized ones keep the plain, allocation-free loop.
function _geglu!(backend, act, gate, up)
    d, g, u = act.storage, gate.storage, up.storage
    n = length(d)
    if d isa Array && Threads.nthreads() > 1 && n >= 1 << 18
        nc = Threads.nthreads()
        @sync for c in 1:nc
            lo = div((c - 1) * n, nc) + 1
            hi = div(c * n, nc)
            Threads.@spawn _cpu_geglu!(
                view(d, ($lo):($hi)),
                view(g, ($lo):($hi)),
                view(u, ($lo):($hi)),
            )
        end
    else
        _cpu_geglu!(d, g, u)
    end
    return act
end

# Per-head attention output gate: head h of row t of the merged attention
# output is scaled by sigmoid(g[t, h]). `merged` is (L, n_heads * d_head),
# head-major as `_merge_heads!` writes it; `g` is (L, n_heads).
# Prefill-sized arrays walk column-major across threads, with each (t, h)
# gate computed once. Each element gets the same Float64 product either way;
# decode-sized ones keep the allocation-free row loop.
function _head_gate_mul!(backend, merged::Array, g::Array, d_head::Int)
    seq, ncol = size(merged)
    if Threads.nthreads() == 1 || seq * ncol < 1 << 18
        for h in axes(g, 2), t in axes(g, 1)
            s = _cpu_sigmoid(Float64(g[t, h]))
            for j in ((h-1)*d_head+1):(h*d_head)
                merged[t, j] *= s
            end
        end
        return merged
    end
    sg = Matrix{Float64}(undef, size(g))
    @inbounds for i in eachindex(g)
        sg[i] = _cpu_sigmoid(Float64(g[i]))
    end
    nc = min(Threads.nthreads(), ncol)
    @sync for c in 1:nc
        js = (div((c - 1) * ncol, nc)+1):div(c * ncol, nc)
        Threads.@spawn _head_gate_cols!(merged, sg, $js, d_head)
    end
    return merged
end
function _head_gate_cols!(merged, sg, js, d_head)
    seq = size(merged, 1)
    @inbounds for j in js
        h = cld(j, d_head)
        @simd for t in 1:seq
            merged[t, j] *= sg[t, h]
        end
    end
    return merged
end
function _head_gate_mul!(backend, merged, g, d_head::Int)
    m3 = reshape(merged, size(merged, 1), d_head, size(g, 2))
    m3 .*=
        reshape(one(eltype(g)) ./ (one(eltype(g)) .+ exp.(-g)), size(g, 1), 1, size(g, 2))
    return merged
end

# The per-head gate projection g = x * transpose(W), W the small (n_heads, in)
# F32 weight. On host arrays each output is one left fold over the input in
# Float64, where the product of two Float32s is exact, so its bits do not
# depend on the row count, the thread count or the machine. OpenBLAS SGEMM's
# do, and its threads keep spinning after the call and slow the next pooled
# matmul. Other storage goes through `matmul!`.
_head_gate_host(a) =
    a isa AbstractMatrix{<:Union{Float32,Float64}} && _backend_storage_root(a) isa Array

function _head_gate_proj!(cpu, dst::Activation, x::Activation, w, wl)
    if _head_gate_host(w.storage) && _head_gate_host(x.storage) && _head_gate_host(dst.storage)
        _head_gate_proj!(dst.storage, x.storage, w.storage)
        return dst
    end
    return matmul!(cpu, dst, x, w, wl)
end

function _head_gate_proj!(Y::AbstractMatrix, X::AbstractMatrix, W::AbstractMatrix)
    L = size(X, 1)
    (size(X, 2) == size(W, 2) && size(Y) == (L, size(W, 1))) ||
        error("head gate: x $(size(X)), weight $(size(W)), dst $(size(Y)) do not line up")
    if L * length(W) < 1 << 18
        _head_gate_rows!(Y, X, W, 1:L)
    else
        _cpu_split_rows!(L) do rows
            _head_gate_block!(Y, X, W, rows, Matrix{Float64}(undef, 32, size(W, 1)))
        end
    end
    return Y
end

# Decode-sized calls: four outputs per pass over the row, no scratch.
function _head_gate_rows!(Y, X, W, rows)
    nout, nin = size(W)
    @inbounds for r in rows
        o = 1
        while o + 3 <= nout
            s1 = s2 = s3 = s4 = 0.0
            for k in 1:nin
                xk = Float64(X[r, k])
                s1 += xk * Float64(W[o, k])
                s2 += xk * Float64(W[o+1, k])
                s3 += xk * Float64(W[o+2, k])
                s4 += xk * Float64(W[o+3, k])
            end
            Y[r, o], Y[r, o+1], Y[r, o+2], Y[r, o+3] = s1, s2, s3, s4
            o += 4
        end
        while o <= nout
            s = 0.0
            for k in 1:nin
                s += Float64(X[r, k]) * Float64(W[o, k])
            end
            Y[r, o] = s
            o += 1
        end
    end
    return Y
end

# Prefill-sized calls: blocks of rows read down the columns of X. acc[i, o]
# runs the same fold in input order as `_head_gate_rows!`, so the bits match.
function _head_gate_block!(Y, X, W, rows, acc)
    nout, nin = size(W)
    rb = size(acc, 1)
    @inbounds for r0 in first(rows):rb:last(rows)
        nr = min(rb, last(rows) - r0 + 1)
        fill!(acc, 0.0)
        for k in 1:nin, o in 1:nout
            w = Float64(W[o, k])
            for i in 1:nr
                acc[i, o] += Float64(X[r0+i-1, k]) * w
            end
        end
        for o in 1:nout, i in 1:nr
            Y[r0+i-1, o] = acc[i, o]
        end
    end
    return Y
end

function _silu_mul!(backend, dst, src, gate)
    @inbounds for i in eachindex(dst, src, gate)
        dst[i] = src[i] * _cpu_silu(gate[i])
    end
    return dst
end

# Fused gated RMSNorm * silu(z) of every value head, written straight into the
# merged (seq, value_dim) layout. Returns false when the backend has none and
# the per-head loop must run instead.
_gdn_gnorm_merge!(backend, merged, core, z, scale, eps) = false

function _gdn_gate_params!(backend, g, beta, a, b, A_log, dt_bias)
    seq, nv = size(beta)
    @inbounds for t in 1:seq, hh in 1:nv
        beta[t, hh] = _cpu_sigmoid(b[t, hh])
        g[t, hh] = -exp(A_log[hh]) * _cpu_softplus(a[t, hh] + dt_bias[hh])
    end
    return g, beta
end

# Fused single-token GDN decode is a backend capability. Only a backend that
# defines `_gdn_decode_core!` (the device extension) turns it on; the
# unfused multi-token path stays the reference for every other case.
_gdn_fused_decode(::AbstractGessoBackend) = false

function _gdn_decode_core!(backend, scratch, bt, spec, eps, conv_state, rec_state)
    error("_gdn_decode_core!: no fused GDN decode kernel for $(backend_name(backend))")
end

# Preallocated per-token GDN temporaries (shape (1, n) each), created once per
# generation and reused by every linear-attention layer. Layers share shapes.
function _gdn_decode_scratch(zeros_like, tensors)
    spec = haskey(tensors, :spec) ? tensors.spec : nothing
    mx = spec === nothing ? nothing : spec.mixer
    if mx === nothing || mx isa ShortConvSpec
        return nothing
    end
    key_dim = mx.num_key_heads * mx.key_head_dim
    value_dim = mx.num_value_heads * mx.value_head_dim
    conv_dim = 2 * key_dim + value_dim
    nv = mx.num_value_heads
    return (
        mixed=zeros_like((1, conv_dim)),
        conv=zeros_like((1, conv_dim)),
        z=zeros_like((1, value_dim)),
        a=zeros_like((1, nv)),
        b=zeros_like((1, nv)),
        core=zeros_like((1, value_dim)),
        merged=zeros_like((1, value_dim)),
    )
end

function _hybrid_linear_block!(
    cpu,
    h::Activation,
    normed::Activation,
    sub::Activation,
    bt,
    spec,
    wl,
    eps,
    zeros_like;
    conv_state=nothing,
    rec_state=nothing,
    gdn_scratch=nothing,
    gdn_fused::Bool=true,
    cpu_scratch=nothing,
)
    mx = spec.mixer
    seq = size(h.storage, 1)
    key_dim = mx.num_key_heads * mx.key_head_dim
    value_dim = mx.num_value_heads * mx.value_head_dim
    conv_dim = 2 * key_dim + value_dim
    nk, nv = mx.num_key_heads, mx.num_value_heads
    dk, dv = mx.key_head_dim, mx.value_head_dim
    ksz = mx.conv_kernel_dim

    if seq == 1 &&
       gdn_fused &&
       gdn_scratch !== nothing &&
       conv_state !== nothing &&
       rec_state !== nothing &&
       _gdn_fused_decode(cpu)
        # single-token decode: same ops, preallocated buffers, fused GDN kernels
        @decode_sub :gdn_norm cpu rmsnorm!(cpu, normed, h, bt.attn_rms, wl; eps)
        s = gdn_scratch
        mixed = Activation(; shape=(1, conv_dim), storage=s.mixed)
        z = Activation(; shape=(1, value_dim), storage=s.z)
        a = Activation(; shape=(1, nv), storage=s.a)
        b = Activation(; shape=(1, nv), storage=s.b)
        @decode_sub :gdn_proj cpu _dec_matmul_group!(
            cpu,
            (mixed, z, a, b),
            nothing,
            normed,
            (bt.wgdn_qkv, bt.wgdn_z, bt.wgdn_a, bt.wgdn_b),
            wl,
        )
        # conv+SiLU+state, gates, q/k L2norm, delta rule, gated norm: device kernels
        _gdn_decode_core!(cpu, s, bt, spec, eps, conv_state, rec_state)
        @decode_sub :gdn_outproj cpu begin
            merged_act = Activation(; shape=(1, value_dim), storage=s.merged)
            matmul!(cpu, sub, merged_act, bt.wgdn_o, wl)
        end
        return sub
    end

    if seq == 1 && cpu_scratch !== nothing && _cpu_gdn_fast_ok(bt, conv_state, rec_state, h)
        # CPU single-token decode: preallocated F32 mixer (cpu_decode.jl)
        return _gdn_decode_cpu!(
            cpu,
            h,
            normed,
            sub,
            bt,
            spec,
            wl,
            eps,
            conv_state,
            rec_state,
            cpu_scratch,
        )
    end

    @decode_sub :gdn_norm cpu rmsnorm!(cpu, normed, h, bt.attn_rms, wl; eps)
    mixed = Activation(; shape=(seq, conv_dim), storage=zeros_like((seq, conv_dim)))
    z = Activation(; shape=(seq, value_dim), storage=zeros_like((seq, value_dim)))
    a = Activation(; shape=(seq, nv), storage=zeros_like((seq, nv)))
    b = Activation(; shape=(seq, nv), storage=zeros_like((seq, nv)))
    @decode_sub :gdn_proj cpu begin
        matmul!(cpu, mixed, normed, bt.wgdn_qkv, wl)
        matmul!(cpu, z, normed, bt.wgdn_z, wl)
        matmul!(cpu, a, normed, bt.wgdn_a, wl)
        matmul!(cpu, b, normed, bt.wgdn_b, wl)
    end

    conv_out = zeros_like((seq, conv_dim))
    if conv_state === nothing
        conv_state = zeros_like((conv_dim, ksz - 1))
    end
    @decode_sub :gdn_conv cpu _causal_conv1d_silu!(
        cpu,
        conv_out,
        mixed.storage,
        bt.wgdn_conv.storage,
        conv_state,
    )

    q = zeros_like((seq, nk, dk))
    k = zeros_like((seq, nk, dk))
    v = zeros_like((seq, nv, dv))
    @decode_sub :gdn_split cpu begin
        # contiguous column views of a device array keep their own reference
        # to its memory; drop them so the block arena can free conv_out
        cols = (
            view(conv_out, :, 1:key_dim),
            view(conv_out, :, (key_dim+1):(2*key_dim)),
            view(conv_out, :, (2*key_dim+1):conv_dim),
        )
        _split_heads!(q, cols[1], nk, dk)
        _split_heads!(k, cols[2], nk, dk)
        _split_heads!(v, cols[3], nv, dv)
        foreach(_release_storage!, cols)
    end

    g = zeros_like((seq, nv))
    beta = zeros_like((seq, nv))
    A_log = bt.wgdn_A_log.storage
    dt_bias = bt.wgdn_dt_bias.storage
    @decode_sub :gdn_gates cpu _gdn_gate_params!(
        cpu,
        g,
        beta,
        a.storage,
        b.storage,
        A_log,
        dt_bias,
    )

    core = zeros_like((seq, nv, dv))
    if rec_state === nothing
        rec_state = zeros_like((nv, dk, dv))
    end
    # CPU: the whole call (q/k repeat + L2 norm + delta rule) is :gdn_recur;
    # :gdn_qk stays 0 here. The CUDA backend times its own split inside.
    @decode_sub :gdn_recur cpu _gated_delta_rule!(
        cpu,
        core,
        q,
        k,
        v,
        g,
        beta,
        rec_state;
        v_head_tiled=mx.v_head_tiled,
    )

    merged = zeros_like((seq, value_dim))
    @decode_sub :gdn_gnorm cpu if !_gdn_gnorm_merge!(
        cpu,
        merged,
        core,
        z.storage,
        bt.wgdn_norm,
        eps,
    )
        z_h = zeros_like((seq, nv, dv))
        _split_heads!(z_h, z.storage, nv, dv)
        nrm = zeros_like((seq, dv))
        xh = zeros_like((seq, dv))
        scale = bt.wgdn_norm
        for hh in 1:nv
            xh .= view(core, :, hh, :)
            xh_act = Activation(; shape=(seq, dv), storage=xh)
            nrm_act = Activation(; shape=(seq, dv), storage=nrm)
            rmsnorm!(cpu, nrm_act, xh_act, scale, wl; eps)
            xh .= view(z_h, :, hh, :)
            _silu_mul!(cpu, nrm, nrm, xh)
            @views core[:, hh, :] .= nrm
        end
        _merge_heads!(merged, core, nv, dv)
    end
    @decode_sub :gdn_outproj cpu begin
        merged_act = Activation(; shape=(seq, value_dim), storage=merged)
        matmul!(cpu, sub, merged_act, bt.wgdn_o, wl)
    end
    return sub
end

# Hidden width of a dense FFN block, 0 for a model without one. Sizes the
# decode scratch's FFN-hidden quantization.
function _dense_ffn_hidden(model)
    ffn = model.blocks[1].ffn
    return hasproperty(ffn, :hidden) ? Int(ffn.hidden) : 0
end

# `xq_in` / `xq_ff` are the decode scratch's Q8_K buffers for the residual and
# FFN-hidden inputs. Prefill passes nothing and keeps the per-weight matmuls.
function _ffn_block!(
    cpu,
    down,
    gate,
    up,
    act,
    normed2,
    bt,
    wl,
    zeros_like;
    xq_in=nothing,
    xq_ff=nothing,
)
    if haskey(bt, :wrouter)
        return _moe_ffn!(
            cpu,
            down,
            normed2,
            bt,
            wl,
            zeros_like;
            xq_in,
            xq_ff,
            ffn_bufs=xq_in === nothing ? nothing : (gate, up, act),
        )
    end
    @decode_stage :dense_ffn cpu begin
        @decode_sub :ffn_gateup cpu begin
            _dec_matmul_group!(cpu, (gate, up), xq_in, normed2, (bt.wgate, bt.wup), wl)
        end
        @decode_sub :ffn_act cpu _dec_ffn_act!(cpu, act, gate, up, haskey(bt, :ffn_geglu), wl)
        @decode_sub :ffn_down cpu _dec_matmul_group!(
            cpu,
            (down,),
            xq_ff,
            act,
            (bt.wdown,),
            wl,
        )
    end
    return down
end

# `xq_in` / `xq_ff` and `ffn_bufs` (the decode scratch's FFN gate, up and act
# rows) come from the CPU decode scratch; the shared expert reuses them. Prefill
# and device backends pass nothing and keep the per-weight route.
function _moe_ffn!(
    cpu,
    down,
    normed2,
    bt,
    wl,
    zeros_like;
    xq_in=nothing,
    xq_ff=nothing,
    ffn_bufs=nothing,
)
    if haskey(bt, :wrouter_bias) || (haskey(bt, :router_gating) && bt.router_gating === :sigmoid)
        # Device backends time this call themselves, around their host fallback.
        backend_name(cpu) === :cpu || return _biased_moe_ffn!(cpu, down, normed2, bt)
        return @decode_stage :moe_host cpu _biased_moe_ffn!(cpu, down, normed2, bt)
    end
    x = normed2.storage
    y = down.storage
    n_used =
        haskey(bt, :n_expert_used) ? Int(bt.n_expert_used) : size(bt.wrouter.storage, 1)
    shared = haskey(bt, :wshared_gate)
    sd = shared ? Activation(; shape=size(x), storage=zeros_like(size(x))) : nothing
    shared_ffn =
        shared ?
        _shared_expert_thunk(cpu, sd, normed2, bt, wl, zeros_like; xq_in, xq_ff, ffn_bufs) :
        nothing
    _moe_topk_swiglu!(
        cpu,
        y,
        x,
        bt.wrouter.storage,
        bt.wexp_gate.storage,
        bt.wexp_up.storage,
        bt.wexp_down.storage,
        n_used;
        overlap=shared_ffn,
    )
    if shared
        @decode_stage :shared_expert cpu begin
            if haskey(bt, :wshared_gate_inp)
                _shared_gate_add!(cpu, y, x, sd.storage, bt.wshared_gate_inp.storage)
            else
                y .+= sd.storage
            end
        end
    end
    return down
end

# The shared expert reads only `normed2` and writes only `sd`, so it is handed
# to `_moe_topk_swiglu!` as `overlap` and queued wherever it hides best behind
# the routed experts.
#
# At decode on the CPU, the thunk takes the dense FFN's route: gate and up as
# one group over the prepped Q8_K residual column `xq_in`, the pooled
# activation, and down over `xq_ff`. The per-weight `matmul!` quantizes the
# same row to Q8_K for every weight, so one shared quantization gives the same
# bits (`_dec_matmul_group!`), and `_dec_ffn_act!` is the same scalar swiglu.
# `ffn_bufs` (gate, up, act) are reused when they have the shared width; the
# dense FFN that owns them does not run in a MoE layer. A weight or width the
# group does not take falls back inside `_dec_matmul_group!`.
function _shared_expert_thunk(
    cpu,
    sd,
    normed2,
    bt,
    wl,
    zeros_like;
    xq_in=nothing,
    xq_ff=nothing,
    ffn_bufs=nothing,
)
    seq = size(normed2.storage, 1)
    ff = size(bt.wshared_gate.storage, 1)
    if xq_in !== nothing && ffn_bufs !== nothing &&
       all(b -> size(b.storage) == (seq, ff), ffn_bufs)
        # Distinct names: the fallback closure below assigns `sg`/`su`/`sa`, and
        # sharing those names would make Julia box them for both closures.
        bg, bu, ba = ffn_bufs
        return () -> @decode_stage :shared_expert cpu begin
            _dec_matmul_group!(
                cpu,
                (bg, bu),
                xq_in,
                normed2,
                (bt.wshared_gate, bt.wshared_up),
                wl,
            )
            _dec_ffn_act!(cpu, ba, bg, bu, false, wl)
            _dec_matmul_group!(cpu, (sd,), xq_ff, ba, (bt.wshared_down,), wl)
            nothing
        end
    end
    return () -> @decode_stage :shared_expert cpu begin
        sg = Activation(; shape=(seq, ff), storage=zeros_like((seq, ff)))
        su = Activation(; shape=(seq, ff), storage=zeros_like((seq, ff)))
        sa = Activation(; shape=(seq, ff), storage=zeros_like((seq, ff)))
        _dec_matmul_group!(
            cpu,
            (sg, su),
            nothing,
            normed2,
            (bt.wshared_gate, bt.wshared_up),
            wl,
        )
        swiglu!(cpu, sa, sg, su, wl)
        matmul!(cpu, sd, sa, bt.wshared_down, wl)
        nothing
    end
end

# HostOffload unwraps in gguf_import.jl; this generic keeps dense Array /
# CuArray / LavaArray banks pass-through for any MoE config.
_offload_host_array(s) = s

# `overlap`, when given, is work that touches neither `y` nor the experts; it
# runs exactly once before this returns.
function _moe_topk_swiglu!(backend, y, x, router, gate, up, down, n_used; overlap=nothing)
    gate isa CachedExpertBank && error(
        "_moe_topk_swiglu!: CachedExpertBank needs a device backend, got $(typeof(backend))",
    )
    overlap === nothing || overlap()
    if gate isa GgufQuantSlice || gate isa GpuQuantSlice
        return _cpu_moe_topk_swiglu_gguf!(y, x, router, gate, up, down, n_used)
    end
    return _cpu_moe_topk_swiglu!(
        y,
        x,
        _offload_host_array(router),
        _offload_host_array(gate),
        _offload_host_array(up),
        _offload_host_array(down),
        n_used,
    )
end

function _shared_gate_add!(backend, y, x, sd, gvec)
    g = _offload_host_array(gvec)
    seq, h = size(x)
    @inbounds for t in 1:seq
        acc = zero(eltype(x))
        for i in 1:h
            acc += x[t, i] * g[i]
        end
        s = _cpu_sigmoid(acc)
        for i in 1:h
            y[t, i] += s * sd[t, i]
        end
    end
    return y
end

"""
Copy expert `e` (1-based) from a 3-D bank into contiguous `(out, in)` `W`.
Geometry comes from the bank: `(n_experts, out, in)` for any MoE config.
The CUDA method dequants a `GgufQuantSlice` on the host and H2Ds, or
gathers a device bank.
"""
function _fetch_expert!(backend, W::AbstractMatrix, bank, e::Int)
    if bank isa GgufQuantSlice
        raw = Vector{Float32}(undef, bank.ne0 * bank.ne1)
        return _gguf_dequant_expert_into!(W, raw, bank, e)
    end
    src = _offload_host_array(bank)
    @inbounds for b in axes(W, 2), a in axes(W, 1)
        W[a, b] = src[e, a, b]
    end
    return W
end

# Each query head owns its softmax distribution. The 2D score workspace
# is reused head by head; reducing across heads before softmax changes the
# model. GQA repetition has already mapped each query head to its KV head.
function _attention_heads!(
    backend,
    attn::AbstractArray,
    scores,
    scores_out,
    q::AbstractArray,
    k::AbstractArray,
    v::AbstractArray,
    n_heads::Int,
    d_head::Int,
    L::Int,
    K::Int,
    workload;
    window::Int=0,
    kv_group::Int=1,
)
    sc, probs = scores.storage, scores_out.storage
    if _attention_rows_path(backend, L, K, d_head)
        return _attention_heads_rows!(
            attn,
            q,
            k,
            v,
            n_heads,
            d_head,
            L,
            K,
            window,
            eltype(sc),
            eltype(probs);
            group=kv_group,
        )
    end
    kv_group == 1 || throw(ArgumentError("_attention_heads!: kv_group > 1 needs the rows path"))
    on_cpu = backend_name(backend) === :cpu
    on_cpu && fill!(attn, zero(eltype(attn)))
    for hh in 1:n_heads
        if on_cpu
            fill!(sc, zero(eltype(sc)))
            _attention_scores_cpu!(sc, q, k, hh, d_head, L, K, true, window)
        else
            # Ordinary per-head GEMM over explicit device slices. No host
            # transfer, no cross-head contraction, no padded keys.
            _attention_scores_device!(backend, sc, q, k, hh, d_head, K)
        end
        window > 0 && _window_mask!(sc, L, K, window)
        softmax!(backend, scores_out, scores, workload)
        if on_cpu
            _attention_values_cpu!(attn, probs, v, hh, d_head, L, K, true, window)
        else
            _attention_values_device!(backend, attn, probs, v, hh, K)
        end
    end
    return attn
end

# Sliding-window mask, applied to the scores before the causal softmax. Rows
# align to the last K keys as in `_cpu_softmax_storage!`: query row i sits at
# key index K - L + i and sees only the `window` keys ending there, so key j is
# masked when (K - L + i) - j >= window (Hugging Face's `q - k >= window`).
function _window_mask!(sc, L::Int, K::Int, window::Int)
    offset = K - L
    for i in 1:L
        hi = min(offset + i - window, K)
        hi >= 1 && fill!(view(sc, i, 1:hi), eltype(sc)(-Inf))
    end
    return sc
end

# A block's attention window: 0 (full causal attention) unless the family
# declares a per-layer window.
@inline _block_window(bt) = haskey(bt, :attn_window) ? Int(bt.attn_window) : 0

# A block's RoPE arguments. A family with per-layer RoPE carries its own in
# the block; every other block uses the model-wide policy.
@inline _block_rope(bt, theta, inv_freq, rotary_dim) =
    haskey(bt, :rope_layer) ? bt.rope_layer : (; theta, inv_freq, rotary_dim)

# Backend-specific in-place realizations may replace these ordinary slice
# contractions without altering the shared attention/softmax semantics.
function _attention_scores_device!(
    backend,
    sc,
    q::AbstractArray,
    k::AbstractArray,
    hh,
    d_head,
    K,
)
    qh, kh = q[:, hh, :], k[1:K, hh, :]
    sc .= (qh * transpose(kh)) ./ sqrt(d_head)
    return sc
end
function _attention_values_device!(
    backend,
    attn::AbstractArray,
    probs,
    v::AbstractArray,
    hh,
    K,
)
    vh = v[1:K, hh, :]
    @views attn[:, hh, :] .= probs * vh
    return attn
end

# Single-query decode attention over cache rows 1:K, read in place with the GQA
# mapping (query head h reads KV head div(h-1, group)+1). The generic method
# declines by returning false, and the caller runs the reference repeat +
# per-head path, so every other backend keeps its arithmetic unchanged. A
# backend extension returns true after it has written `attn`.
_attention_decode_device!(backend, attn, q, kc, vc, n_heads, d_head, group, K) = false

# The same over the sliding window only: a query at position K reads cache rows
# (K-window+1):K, exactly the rows `_window_mask!` leaves unmasked. Declines by
# default; a backend whose fused kernel takes a start row returns true.
_attention_decode_window_device!(backend, attn, q, kc, vc, n_heads, d_head, group, K, window) =
    false

# Prefill attention of L query rows over K keys with the same in-place GQA
# mapping and its own scratch. The reference path needs the KV heads repeated
# (8*K*n_heads*d_head bytes, 1 GiB at 32k keys on a 16-head model) and two
# (L, K) score buffers; a backend that tiles the keys needs neither. Declining
# keeps the reference repeat + per-head path.
_attention_prefill_device!(backend, attn, q, k, v, n_heads, d_head, group, L, K) = false

# The CPU reference attention. Each score accumulates over the head dim in
# order and each output over the keys in order; the decode path in
# cpu_decode.jl is pinned bit-for-bit to that order. The loops below keep it
# per element. A query row's scores run the head dim outer and the keys inner
# (keys are contiguous in `k`). Its outputs run the keys outer over a
# transposed copy of the head's values. Rows are independent, so they split
# across threads.
#
# With `masked`, a row reads only the keys the causal (and sliding window) mask
# keeps, as the decode path does. The softmax sets the others to -Inf before
# its max, so their scores are never read, and their probabilities are exact
# zeros, so they add nothing to the outputs.
#
# Each term is (q * k) / sqrt(d_head) with the divide in Float64, since
# sqrt(d_head) is a Float64. When sqrt(d_head) is a power of two, multiplying
# by its inverse is the same exact scaling, without the slow divide. Otherwise
# a Float32 product takes the reciprocal with one fma correction, which gives
# the same correctly rounded quotient at a fraction of the divide's cost.
@inline _attention_keys(t::Int, L::Int, K::Int, masked::Bool, window::Int) =
    masked ? ((window>0 ? max(1, K-L+t-window+1) : 1):(K-L+t)) : (1:K)

struct _ScoreDiv
    s::Float64
end
struct _ScoreMul
    r::Float64
end
struct _ScoreRecip
    s::Float64
    r::Float64
end
@inline (o::_ScoreDiv)(p) = p / o.s
@inline (o::_ScoreMul)(p) = p * o.r
@inline (o::_ScoreRecip)(p) = p / o.s

# q = x·r is within an ulp of x/s, e = x - q·s is exact under fma, and q + e·r
# rounds to x/s. That holds for every Float32 x and every d_head the selector
# below allows: checked exhaustively over all 2^32 inputs per d_head. Zeros,
# infinities and NaNs skip the correction, which would turn -0 into +0 and an
# infinity into NaN.
@inline function (o::_ScoreRecip)(p::Float32)
    x = Float64(p)
    q = x * o.r
    return ifelse(isfinite(q) & (q != 0), fma(o.r, fma(-q, o.s, x), q), q)
end

# acc + scale(p), rounded to acc's type. For Float32 and a power-of-two scale
# the scaled product is exact in either type, and a Float32 sum rounded through
# Float64 equals the Float32 sum (53 ≥ 2·24 + 2 makes the double rounding
# harmless), so that pair stays in Float32 and vectorizes. (They part only if
# the scaled product is a Float32 subnormal, |q·k| < 2^-122 for d_head = 256.)
@inline _score_add(acc, p, o) = acc + o(p)
@inline _score_add(acc::Float32, p::Float32, o::_ScoreMul) = acc + p * Float32(o.r)

# Head dims up to _SCORE_RECIP_MAX_D are the ones the reciprocal was checked on.
const _SCORE_RECIP_MAX_D = 1024

function _attention_score_scale(d_head::Int)
    s = sqrt(d_head)
    significand(s) == 1.0 && return _ScoreMul(inv(s))
    return d_head <= _SCORE_RECIP_MAX_D ? _ScoreRecip(s, inv(s)) : _ScoreDiv(s)
end

# The keyword forms wrap positional methods: decode calls the positional ones,
# because a keyword call with a runtime `window` heap-allocates its NamedTuple.
_attention_scores_cpu!(sc, q, k, hh, d_head, L, K; masked::Bool=false, window::Int=0) =
    _attention_scores_cpu!(sc, q, k, hh, d_head, L, K, masked, window)

function _attention_scores_cpu!(sc, q, k, hh, d_head, L, K, masked::Bool, window::Int)
    _attention_scores_rows!(
        sc,
        q,
        k,
        hh,
        d_head,
        L,
        K,
        masked,
        window,
        _attention_score_scale(d_head),
    )
    return sc
end

function _attention_scores_rows!(
    sc,
    q,
    k,
    hh,
    d_head,
    L,
    K,
    masked,
    window,
    scale::F,
) where {F}
    if !_attention_rows_threaded(L, K * d_head)
        for t in 1:L, u in _attention_keys(t, L, K, masked, window), j in 1:d_head
            sc[t, u] = _score_add(sc[t, u], q[t, hh, j] * k[u, hh, j], scale)
        end
        return sc
    end
    _attention_rows!(L) do rows
        acc = Vector{eltype(sc)}(undef, K)
        for t in rows
            keys = _attention_keys(t, L, K, masked, window)
            @inbounds for u in keys
                acc[u] = sc[t, u]
            end
            for j in 1:d_head
                qv = q[t, hh, j]
                @inbounds for u in keys
                    acc[u] = _score_add(acc[u], qv * k[u, hh, j], scale)
                end
            end
            @inbounds for u in keys
                sc[t, u] = acc[u]
            end
        end
    end
    return sc
end

_attention_values_cpu!(
    attn,
    probs,
    v,
    hh,
    d_head,
    L,
    K;
    masked::Bool=false,
    window::Int=0,
) = _attention_values_cpu!(attn, probs, v, hh, d_head, L, K, masked, window)

function _attention_values_cpu!(attn, probs, v, hh, d_head, L, K, masked::Bool, window::Int)
    if !_attention_rows_threaded(L, K * d_head)
        for t in 1:L, j in 1:d_head, u in _attention_keys(t, L, K, masked, window)
            attn[t, hh, j] += probs[t, u] * v[u, hh, j]
        end
        return attn
    end
    vt = Matrix{eltype(v)}(undef, d_head, K)
    @inbounds for u in 1:K, j in 1:d_head
        vt[j, u] = v[u, hh, j]
    end
    _attention_rows!(L) do rows
        acc = Vector{eltype(attn)}(undef, d_head)
        for t in rows
            @inbounds for j in 1:d_head
                acc[j] = attn[t, hh, j]
            end
            for u in _attention_keys(t, L, K, masked, window)
                p = probs[t, u]
                @inbounds for j in 1:d_head
                    acc[j] += p * vt[j, u]
                end
            end
            @inbounds for j in 1:d_head
                attn[t, hh, j] = acc[j]
            end
        end
    end
    return attn
end

# The threaded CPU form of `_attention_heads!`. A query row's scores, causal
# softmax and outputs depend only on that row, so one pass over the rows does
# all three for every head, where the per-head form ran the softmax and the
# value transpose on one thread between two parallel passes. The arithmetic is
# the per-head form's, element for element: scores accumulate from zero in
# eltype `S` as in `_attention_scores_rows!`, the softmax is
# `_cpu_softmax_storage!` with its copy into eltype `P` (the keys a row skips
# hold -Inf there, which adds nothing to its max and exact zeros to its sum),
# and outputs accumulate from zero over the kept keys as in
# `_attention_values_cpu!`.
function _attention_heads_rows!(
    attn,
    q,
    k,
    v,
    n_heads::Int,
    d_head::Int,
    L::Int,
    K::Int,
    window::Int,
    ::Type{S},
    ::Type{P};
    group::Int=1,
) where {S, P}
    scale = _attention_score_scale(d_head)
    n_kv = size(v, 2)
    vt = Array{eltype(v)}(undef, d_head, K, n_kv)
    _attention_rows!(n_kv) do heads
        @inbounds for kh in heads, u in 1:K, j in 1:d_head
            vt[j, u, kh] = v[u, kh, j]
        end
    end
    T = eltype(attn)
    B = _ATTN_ROW_BLOCK
    nfull = L ÷ B
    _attention_rows!(nfull + L % B) do blks
        s = Matrix{S}(undef, K, B)
        acc = Matrix{T}(undef, d_head, B)
        for blk in blks
            if blk > nfull
                t = B * nfull + (blk - nfull)
                for hh in 1:n_heads
                    _attention_row_head!(
                        attn, q, k, vt, view(s, :, 1), view(acc, :, 1),
                        t, hh, cld(hh, group), d_head, L, K, window, scale, S, P,
                    )
                end
            else
                _attention_block_heads!(
                    attn, q, k, vt, s, acc, (blk - 1) * B,
                    n_heads, group, d_head, L, K, window, scale, S, P,
                )
            end
        end
    end
    return attn
end

# Softmax over one row's kept keys, in place: Float64 total, as
# `_cpu_softmax_storage!` computes it.
@inline function _attention_softmax_keys!(s, keys)
    row_max = maximum(view(s, keys))
    isfinite(row_max) || throw(
        gesso_error(ERR_NUMERICAL_INSTABILITY, "softmax!: no finite unmasked maximum"),
    )
    total = 0.0
    @inbounds for u in keys
        s[u] = _cpu_exp(s[u] - row_max)
    end
    @inbounds for u in keys
        total += s[u]
    end
    @inbounds for u in keys
        s[u] /= total
    end
    return s
end

# One query row of query head `hh`, which reads kv head `kh`: scores, softmax
# and outputs.
function _attention_row_head!(
    attn, q, k, vt, s, acc, t, hh, kh, d_head, L, K, window, scale, ::Type{S}, ::Type{P},
) where {S, P}
    keys = _attention_keys(t, L, K, true, window)
    @inbounds for u in keys
        s[u] = zero(S)
    end
    for j in 1:d_head
        qv = q[t, hh, j]
        @inbounds for u in keys
            s[u] = _score_add(s[u], qv * k[u, kh, j], scale)
        end
    end
    _attention_softmax_keys!(s, keys)
    fill!(acc, zero(eltype(acc)))
    for u in keys
        p = P(s[u])
        @inbounds for j in 1:d_head
            acc[j] += p * vt[j, u, kh]
        end
    end
    @inbounds for j in 1:d_head
        attn[t, hh, j] = acc[j]
    end
    return attn
end

# Query rows per block in `_attention_heads_rows!`.
const _ATTN_ROW_BLOCK = 4

# Rows t0+1:t0+4 of every head together, so each k and vt element loaded
# serves four rows. Every row gets `_attention_row_head!`'s arithmetic element
# for element. Scores run over the union of the rows' key ranges, and a row
# never reads its entries outside its own keys. Outputs add each row's keys in
# ascending order: the keys all four rows keep go through a joint loop, and
# the ones only some rows keep go through a per-row check before and after it.
function _attention_block_heads!(
    attn, q, k, vt, s, acc, t0, n_heads, group, d_head, L, K, window, scale,
    ::Type{S}, ::Type{P},
) where {S, P}
    Base.Cartesian.@nexprs 4 b -> (keys_b = _attention_keys(t0 + b, L, K, true, window))
    ulo, uhi = first(keys_1), last(keys_4)
    mlo, mhi = first(keys_4), last(keys_1)
    for hh in 1:n_heads
        kh = cld(hh, group)
        @inbounds for b in 1:4, u in ulo:uhi
            s[u, b] = zero(S)
        end
        for j in 1:d_head
            Base.Cartesian.@nexprs 4 b -> (qv_b = q[t0 + b, hh, j])
            @inbounds @simd for u in ulo:uhi
                kv = k[u, kh, j]
                Base.Cartesian.@nexprs 4 b -> (s[u, b] = _score_add(s[u, b], qv_b * kv, scale))
            end
        end
        Base.Cartesian.@nexprs 4 b -> _attention_softmax_keys!(view(s, :, b), keys_b)
        fill!(acc, zero(eltype(acc)))
        for u in ulo:min(mlo - 1, uhi)
            for b in 1:4
                u in _attention_keys(t0 + b, L, K, true, window) || continue
                p = P(s[u, b])
                @inbounds @simd for j in 1:d_head
                    acc[j, b] += p * vt[j, u, kh]
                end
            end
        end
        for u in mlo:mhi
            Base.Cartesian.@nexprs 4 b -> (p_b = @inbounds P(s[u, b]))
            @inbounds @simd for j in 1:d_head
                vj = vt[j, u, kh]
                Base.Cartesian.@nexprs 4 b -> (acc[j, b] += p_b * vj)
            end
        end
        for u in max(mhi + 1, mlo):uhi
            for b in 1:4
                u in _attention_keys(t0 + b, L, K, true, window) || continue
                p = P(s[u, b])
                @inbounds @simd for j in 1:d_head
                    acc[j, b] += p * vt[j, u, kh]
                end
            end
        end
        @inbounds for b in 1:4, j in 1:d_head
            attn[t0 + b, hh, j] = acc[j, b]
        end
    end
    return attn
end

# Small calls (decode, short drafts) keep the plain loops above: they do not
# allocate, which the warmed-decode allocation caps in test_decode_scratch.jl
# rely on. Larger calls split their rows across threads.
_attention_rows_threaded(L::Int, work::Int) =
    Threads.nthreads() > 1 && L > 1 && L * work >= 1 << 20

# Whether `_attention_heads!` takes `_attention_heads_rows!`, which reads GQA
# kv heads in place, so callers can skip `_repeat_heads`. Every CPU call with
# more than one query row does, at any size and thread count: the rows form is
# faster than the per-head loops even at 16 rows on one thread. Decode (one
# row) keeps the per-head loops, which do not allocate.
_attention_rows_path(backend, L::Int, K::Int, d_head::Int) =
    backend isa CPUBackend && L > 1

function _attention_rows!(f, L::Int)
    nc = min(Threads.nthreads(), L)
    # Causal rows grow with t, so each task takes every nc-th row. A task's
    # error (the softmax's no-finite-maximum check) is rethrown as itself.
    try
        @sync for c in 1:nc
            Threads.@spawn f(($c):($nc):($L))
        end
    catch e
        _cpu_rethrow_task_error(e)
    end
    return nothing
end

# head-major split/merge between (seq, dim) and (seq, n_heads, d_head).
#
# Phase 10E: the bodies below take STORAGE ARRAYS and the Activation forms
# forward to them. `Activation.storage` is `::Any` by §CIX (packet P-1), so a
# hot-path loop that reads `dst.storage[i]` dispatches dynamically and BOXES
# every element (measured: 16 B per element on the decode loops). Specializing
# on the storage type as a FUNCTION ARGUMENT is ordinary Julia dispatch — it
# adds no type to the §CIX hierarchy, does not parameterize Session, and does
# not make `decode!` infer (P-1 stays packeted). Values are untouched: same
# slices, same copy, same order.
# Head-major layout maps head hh's feature block to a contiguous slice, so
# the split/merge is a plain elementwise copy per head — same values as the
# old scalar loops on ANY storage (identical on CPU, pinned by atol=0).
# Phase 10F: the three head-layout copies below are the ones the 10E receipt
# measured at 2.48 MB of HOST allocation per warmed SmolLM2 CUDA `decode!` —
# a `Broadcasted` wrapper per head, per layer, per token, to move 64 floats.
# The bodies below stay EXACTLY as they were (the CPU/Lava/oracle path, whose
# values the toy2 fingerprint pins at atol=0). A backend extension may add a
# MORE SPECIFIC method on its own storage type to replace the broadcast with a
# kernel — that is ordinary dispatch on the storage argument, the same form
# 10E already uses; it adds no type to the §CIX hierarchy (P-1 stays
# packeted).
function _split_heads!(
    dst_storage::AbstractArray,
    src_storage::AbstractArray,
    n_heads,
    d_head,
)
    for hh in 1:n_heads
        @views dst_storage[:, hh, :] .= src_storage[:, ((hh-1)*d_head+1):(hh*d_head)]
    end
    return dst_storage
end

# Prefill-sized CPU Arrays: the same element copy, split over (head, feature)
# columns on the CPU pool with t innermost. A copy is exact, so the values are
# the broadcast's. Small (decode) copies and aliased arguments keep the broadcast.
_heads_copy_pooled(a::Array, b::Array) =
    Threads.nthreads() > 1 && length(a) >= 1 << 18 && !Base.mightalias(a, b)

function _split_heads!(dst_storage::Array{<:Any,3}, src_storage::Matrix, n_heads, d_head)
    _heads_copy_pooled(dst_storage, src_storage) &&
        size(dst_storage) == (size(src_storage, 1), n_heads, d_head) &&
        size(src_storage, 2) >= n_heads * d_head ||
        return invoke(_split_heads!, Tuple{AbstractArray,AbstractArray,Any,Any},
            dst_storage, src_storage, n_heads, d_head)
    T = size(src_storage, 1)
    _cpu_split_rows!(n_heads * d_head) do cols
        for c in cols
            hh = (c - 1) ÷ d_head + 1
            f = c - (hh - 1) * d_head
            @inbounds @simd for t in 1:T
                dst_storage[t, hh, f] = src_storage[t, c]
            end
        end
    end
    return dst_storage
end

_split_heads!(dst::Activation, src::Activation, n_heads, d_head) =
    _split_heads!(dst.storage, src.storage, n_heads, d_head)

function _merge_heads!(
    dst_storage::AbstractArray,
    src_storage::AbstractArray,
    n_heads,
    d_head,
)
    for hh in 1:n_heads
        @views dst_storage[:, ((hh-1)*d_head+1):(hh*d_head)] .= src_storage[:, hh, :]
    end
    return dst_storage
end

function _merge_heads!(dst_storage::Matrix, src_storage::Array{<:Any,3}, n_heads, d_head)
    _heads_copy_pooled(dst_storage, src_storage) &&
        size(src_storage) == (size(dst_storage, 1), n_heads, d_head) &&
        size(dst_storage, 2) >= n_heads * d_head ||
        return invoke(_merge_heads!, Tuple{AbstractArray,AbstractArray,Any,Any},
            dst_storage, src_storage, n_heads, d_head)
    T = size(dst_storage, 1)
    _cpu_split_rows!(n_heads * d_head) do cols
        for c in cols
            hh = (c - 1) ÷ d_head + 1
            f = c - (hh - 1) * d_head
            @inbounds @simd for t in 1:T
                dst_storage[t, c] = src_storage[t, hh, f]
            end
        end
    end
    return dst_storage
end

_merge_heads!(dst::Activation, src::Activation, n_heads, d_head) =
    _merge_heads!(dst.storage, src.storage, n_heads, d_head)

# --- backend / storage discipline (§LXXVII) -----------------------------------

"""
    _gpu_budget_bytes() -> Int64

Device-resident weight budget for `to_device`. `GESSO_GPU_BUDGET_MIB`
(default 4800) leaves an 8 GB card room for 1024-row prefill passes and the
hot-expert pool. Larger budgets leave the pass sizer only 128-row passes.
Float32 weights fill the budget first; remaining bytes upload
`GgufQuantSlice` expert slabs as `GpuQuantSlice`.
"""
function _gpu_budget_bytes()
    raw = get(ENV, "GESSO_GPU_BUDGET_MIB", "4800")
    mib = something(tryparse(Int, raw), 4800)
    return Int64(max(0, mib)) * Int64(1024 * 1024)
end

# Activations follow a live Array (CuArray / LavaArray / host Array), not a
# HostOffload embedding table. When every weight is offloaded, the backend
# extension supplies the device zeros factory.
function _first_array_storage(tensors)
    # F16 device weights are never the activation prototype: activations stay F32.
    hit(s) = s isa AbstractArray && eltype(s) !== Float16 ? s : nothing
    s = hit(tensors.embedding.storage)
    s !== nothing && return s
    if tensors.lm_head !== tensors.embedding
        s = hit(tensors.lm_head.storage)
        s !== nothing && return s
    end
    for b in tensors.blocks
        for v in values(b)
            hasproperty(v, :storage) || continue
            s = hit(v.storage)
            s !== nothing && return s
        end
    end
    fr = haskey(tensors, :final_rms) ? tensors.final_rms : nothing
    fr === nothing && return nothing
    return hit(fr.storage)
end

# Activations for one decode step. A device backend may serve every step from
# the buffers of the previous one (the CUDA extension does), so nothing taken
# from this factory may outlive the step that asked for it.
_decode_zeros_like(backend, tensors) = _zeros_like_factory(backend, tensors)

struct _ZerosLike{S, T}
    proto::S
end
(z::_ZerosLike{S, T})(dims::NTuple{N, Int}) where {S, T, N} =
    _fill_zero!(similar(z.proto, T, dims))

@inline function _zeros_like_factory(backend, tensors)
    es = tensors.embedding.storage
    if es isa AbstractArray && eltype(es) !== Float16
        return _ZerosLike{typeof(es), eltype(es)}(es)
    end
    s = _first_array_storage(tensors)
    if s !== nothing
        return _ZerosLike{typeof(s), eltype(s)}(s)
    end
    return _fallback_zeros_factory(backend)
end

# Element-wise work over a large host array goes across the CPU pool in
# contiguous linear ranges. Each element's value is the same whichever thread
# writes it. A window prefill's buffers are T rows wide (512 x 6144 on the
# Qwen3.5-2B FFN), and one thread zeroing them, page faults included, was
# about a third of the prefill's single-thread time.
const _POOL_ELEMWISE_MIN = 1 << 18

_pool_elemwise_chunks(n::Int) =
    n >= _POOL_ELEMWISE_MIN && Threads.nthreads() > 1 ?
    min(Threads.nthreads(), cld(n, 1 << 16)) : 1

_fill_zero!(x::AbstractArray) = fill!(x, zero(eltype(x)))
function _fill_zero!(x::Array{T}) where {T}
    n = length(x)
    nc = _pool_elemwise_chunks(n)
    nc == 1 && return fill!(x, zero(T))
    _pool_run_chunks!(nc) do c
        fill!(view(x, (div((c - 1) * n, nc) + 1):div(c * n, nc)), zero(T))
    end
    return x
end

# Returns `x`'s memory now instead of at its finalizer. Host arrays leave it to
# the GC; the device extension frees.
_release_storage!(x) = nothing

# Rows the next prefill pass takes: `left` prompt rows remain, `done` are cached
# already, so the pass attends done + n keys. The host has the memory for
# `chunk`; a device backend shrinks the pass to what it holds.
_prefill_pass_rows(backend, left::Int, done::Int, chunk::Int, qdim::Int, group::Int) =
    min(chunk, left)

# Called after a prompt's last pass, before decode: a backend hands back the
# buffers only prefill uses.
_prefill_end!(backend) = nothing

# Called before a generation allocates `bytes` of KV cache: a backend that
# fills spare device memory with caches of its own gives the room back first.
_device_make_room!(backend, bytes::Int) = nothing

# A zeros factory that remembers what it handed out so `_arena_release!` can
# free all of it at once. Prefill and generation state go through one: the
# host side of a generation allocates too little to trigger a Julia GC, so
# device garbage left to finalizers piles up until an allocation fails, and
# CUDA's retry then runs a full collection (hundreds of ms) mid-decode.
struct _ZerosArena{F}
    zeros_like::F
    held::Vector{Any}
end
_ZerosArena(zeros_like) = _ZerosArena(zeros_like, Any[])

function (a::_ZerosArena)(dims::Tuple{Vararg{Int}})
    x = a.zeros_like(dims)
    push!(a.held, x)
    return x
end

function _arena_release!(a::_ZerosArena)
    foreach(_release_storage!, a.held)
    empty!(a.held)
    return nothing
end

# Prompt tokens per prefill pass. A pass's activations grow with its length
# (~0.75 MiB a token on the 35B MoE), so an unbounded pass over a long prompt
# runs an 8 GB device out of memory next to the resident weights; passes carry
# the KV cache and the GDN states. GESSO_PREFILL_CHUNK=0 is one pass.
function _prefill_chunk(P::Int)
    raw = get(ENV, "GESSO_PREFILL_CHUNK", "1024")
    c = something(tryparse(Int, raw), 1024)
    return c <= 0 ? P : min(c, P)
end

# Called before each prefill pass with its row count. A backend that keeps
# decode-only device state (the Lava hot-experts pools) gives the memory back
# here, so a pass has the device to itself.
_backend_prefill_pass!(::AbstractGessoBackend, ::Int) = nothing

# GESSO_DISABLE=prefill_window keeps the per-row prefill for A/B timing and oracle checks.
_prefill_window_enabled() = !env_disabled(:prefill_window)

# The window's GDN blocks run only on the CPU Float32 fast path; any other state
# keeps the per-row prefill. A dense model has no GDN block to window, and its
# per-row prefill is the reference the dense decode is checked against, so it
# stays on that path even though it now has a decode scratch.
_window_backend_ok(::Any, tensors, gdn_conv, gdn_rec) = false
_window_matmul_batched_ok(::Any) = false
_window_head_batched_ok(::Any) = false
_window_attn_rows_device!(args...; kw...) = false
_window_gdn_device!(args...; kw...) = false
_commit_window_device!(rec, m::Int, gdn_conv, gdn_rec, bi::Int) = false

function _prefill_window_ok(
    tensors,
    gdn_conv,
    gdn_rec,
    h,
    cpu_scratch;
    cpu=nothing,
    on_taps=nothing,
)
    _prefill_window_enabled() || return false
    if cpu_scratch === nothing
        return on_taps !== nothing &&
               cpu !== nothing &&
               _window_backend_ok(cpu, tensors, gdn_conv, gdn_rec)
    end
    any(bt -> _block_mixer(bt) === :linear_attention, tensors.blocks) || return false
    for (bi, bt) in enumerate(tensors.blocks)
        _block_mixer(bt) === :linear_attention || continue
        _cpu_gdn_fast_ok(bt, gdn_conv[bi], gdn_rec[bi], h) || return false
    end
    return true
end

_fallback_zeros_factory(::CPUBackend) = (dims::Tuple{Vararg{Int}}) -> zeros(Float32, dims)
function _fallback_zeros_factory(backend)
    error("$(backend_name(backend)): to_device left no device array to seed activations")
end

# the interpreter never copies: a non-CPU backend REQUIRES device storage
# (to_device is the explicit transfer). Host Array storage under CUDA is
# ERR_INVALID_PLAN, not a silent transfer (§LXX). HostOffload and
# GgufQuantSlice are the explicit offload markers and are legal on device
# backends — a forgotten raw Array still fails.
function _infer_device_storage!(where::Symbol, backend::AbstractGessoBackend, tensors)
    _check_device_storage(where, backend, tensors.embedding)
    tensors.lm_head === tensors.embedding ||
        _check_device_storage(where, backend, tensors.lm_head)
    for bt in tensors.blocks
        for name in propertynames(bt)
            t = getproperty(bt, name)
            t isa SemanticTensor || continue
            _check_device_storage(where, backend, t)
        end
    end
    fr = haskey(tensors, :final_rms) ? tensors.final_rms : nothing
    fr === nothing || _check_device_storage(where, backend, fr)
    return nothing
end

# Inspect wrappers without copying: CPU views and another device are not
# interchangeable with the explicitly requested backend.
_storage_root(s) = _backend_storage_root(s)

_is_host_float_storage(s) = _storage_root(s) isa Array && eltype(s) in (Float32, Float64)

function _check_device_storage(where::Symbol, backend, t)
    throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "$where: unsupported backend storage";
            backend=backend_name(backend),
            storage_type=string(typeof(t.storage)),
        ),
    )
end
function _check_device_storage(where::Symbol, backend::CPUBackend, t)
    _is_host_float_storage(t.storage) && return nothing
    throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "$where: CPUBackend requires materialized host Array float storage";
            backend=:cpu,
            storage_type=string(typeof(t.storage)),
        ),
    )
end

# GQA (§LXXVI): query head h attends kv head div(h-1, group) + 1 — repeat
# each kv head `group` times for the score/value contraction ONLY. RoPE and
# the KV cache stay at n_kv_heads. `group == 1` (MHA) returns the input
# unchanged, so toy2's arithmetic and allocation profile are untouched.
function _repeat_heads(kv::Activation, group::Int)
    group == 1 && return kv
    seq, nk, d = size(kv.storage)
    out = Activation(;
        shape=(seq, nk * group, d),
        storage=similar(kv.storage, seq, nk * group, d),
    )
    # repeat = each kv head fills its group of CONSECUTIVE query-head slots
    # (q head h attends kv head div(h-1, group)+1, §LXXVI) — same values as
    # the old scalar loops on any storage
    for h in 1:nk
        @views out.storage[:, ((h-1)*group+1):(h*group), :] .= kv.storage[:, h:h, :]
    end
    return out
end

# Phase 10E item C: the IN-PLACE GQA repeat, engine decode only. The
# allocating `_repeat_heads` above stays — it is the oracle/interpreter
# contract and returns an Activation.
#
#   * `group == 1` (MHA): NO COPY. `dst` may be `src` (the engine passes the
#     gathered buffer itself), so toy2's allocation profile cannot grow here.
#   * `group > 1`: rows 1:K of the preallocated `(context_length,
#     n_heads, d_head)` destination are filled. Only the filled PREFIX is
#     touched — per-token work is O(K), never O(context_length).
#
# The copy itself is byte-for-byte the same layout as `_repeat_heads` (each kv
# head fills its group of consecutive query-head slots), so ids and logits do
# not move. Like the head split/merge above, the body takes STORAGE ARRAYS so
# the copy does not box element-by-element through `storage::Any` (P-1).
function _repeat_heads!(
    dst_storage::AbstractArray,
    src_storage::AbstractArray,
    group::Int,
    K::Int,
)
    group == 1 && return dst_storage
    nk = size(src_storage, 2)
    for h in 1:nk
        @views dst_storage[1:K, ((h-1)*group+1):(h*group), :] .= src_storage[1:K, h:h, :]
    end
    return dst_storage
end

_repeat_heads!(dst::Activation, src::Activation, group::Int, K::Int) =
    _repeat_heads!(dst.storage, src.storage, group, K)

# --- Phase 10F: storage-level residual add + score scale + row write ----------
#
# The interpreter adds the residual in STORAGE (§LXXV: no `add!` operator
# exists, and this does not introduce one), scales the attention scores by
# 1/sqrt(d_head), and writes the new hidden row. All three were inline
# `@views`/`./=` broadcasts at every call site; naming them lets a device
# backend specialize on its storage type. The generic bodies below ARE the
# previous expressions, unchanged, so CPU, Lava and the oracle keep the exact
# arithmetic they had (Phase 10F, item A: the CUDA path stops building a
# `Broadcasted` wrapper per head per layer per token; these are the seams
# that makes it possible).

_add_storage!(dst_storage::AbstractArray, src_storage::AbstractArray) =
    (@views dst_storage .+= src_storage)

# The window prefill's residual adds are T x dim; same sums, split by range.
function _add_storage!(dst::Array{Float32, N}, src::Array{Float32, N}) where {N}
    n = length(dst)
    nc = size(dst) == size(src) ? _pool_elemwise_chunks(n) : 1
    nc == 1 && return (@views dst .+= src)
    _pool_run_chunks!(nc) do c
        @inbounds @simd for i in (div((c - 1) * n, nc) + 1):div(c * n, nc)
            dst[i] += src[i]
        end
    end
    return dst
end

_scale_storage!(dst_storage::AbstractArray, s) = (@views dst_storage ./= s)

# A residual add whose sum feeds straight into the next norm. A device
# backend can do the add in the norm's first pass and drop a launch; this
# body is the add followed by the norm.
function _add_rmsnorm!(backend, dst, h, src_storage, scale, wl; eps)
    _add_storage!(h.storage, src_storage)
    return rmsnorm!(backend, dst, h, scale, wl; eps)
end

# Decode appends one K row and one V row per attention layer. Both are in
# one seam so a device backend can write them with a single launch.
function _kv_append_storage!(
    kc::AbstractArray,
    vc::AbstractArray,
    kh::AbstractArray,
    vh::AbstractArray,
    row::Int,
)
    @views kc[row, :, :] .= kh[1, :, :]
    @views vc[row, :, :] .= vh[1, :, :]
    return nothing
end

# zero a TAIL of a buffer in place. `fill!` on a view is a single kernel and
# allocates 144 B where the `.=` broadcast allocated 2,112 B (measured on the
# RTX 5060, 2026-10-04), with identical results.
_zero_tail_storage!(dst_storage::AbstractArray, from::Int) = (
    from > size(dst_storage, 2) && return dst_storage;
    fill!(view(dst_storage, :, from:size(dst_storage, 2)), zero(eltype(dst_storage)))
)

# write ONE row of `src` into row `row` of `dst`. The engine's hidden row
# write is the same shape as the KV row copies in kv_manager.jl, so it gets
# the same named seam and the same chance to be a kernel on device.
_write_hidden_row_storage!(
    dst_storage::AbstractArray,
    src_storage::AbstractArray,
    row::Int,
) = (@views dst_storage[row, :] .= src_storage[1, :])

export reference_prefill

# --- Phase 2 item C: greedy generation with a real KV append (§LXXV) --------

# EOS token id — the loader pins the tokenizer contract (PAD=0, BOS=1, EOS=2).
const TOY_EOS = 2

# A caller's hook, held untyped. Each closure has its own type, so passing hooks
# through as they are compiles the whole generation body again for every call
# site. Boxed, the body compiles once; the call costs one dynamic dispatch.
struct _Hook
    f::Any
end
(h::_Hook)(args...) = h.f(args...)
_hook(f) = f === nothing ? nothing : _Hook(f)

"""
    reference_generate(model, tensors, prompt; max_new_tokens=8, info=nothing) -> Vector{Int}

Greedy (argmax) generation on `CPUBackend`. Prefills `prompt` (0-based ids)
while filling the per-layer KV cache, then decodes one token at a time on
the `DecodeWorkload` path — each step appends exactly one K/V row per layer
and attends over the whole cache; the prompt is NEVER re-prefilled.

Returns the full 0-based id sequence (prompt + new tokens). Stops at EOS
(token 2) or `max_new_tokens`, whichever comes first.

`info`: pass a `Ref{Any}` to receive `(kv_len, steps, reused)` — the
diagnostic channel the KV-length invariant is tested through. KV length
equals prefix length: `kv_len == length(prompt) + steps`. `reused` is the
count of prompt tokens a `state` already held, which were not prefilled.

`state`: a `GenerateState` that keeps the KV cache and GDN states after the
call. Pass the whole conversation as `prompt` each turn; only the tokens past
what the state holds are prefilled. Without one, buffers live for the call.

`on_token`: called with each generated id right after it joins the output,
EOS included. Returning `false` stops generation there, and that id is the
last one returned. Any other return value, `nothing` included, continues.

`stop_ids`: generation stops after emitting one of these ids, which is
returned like EOS. The defaults (`on_token=nothing`, `stop_ids=()`) leave the
output and the state unchanged.

`on_hidden`: called before each argmax step as `on_hidden(pos, v)`, where `v`
is a fresh `Float32` copy of the final-normed row the head reads and `pos` is
the 1-based index in the returned ids of the token that row came from, so the
argmax of the head on `v` is `ids[pos + 1]`. It is exclusive with `draft`.

`on_rows`: called as `on_rows(pos, M)` each time the target consumes input
rows, where `M` is a fresh `(n, dim)` `Float32` matrix of the final-normed rows
for ids `pos .. pos+n-1`: the prompt rows after prefill, one row per plain
decode step, and the committed rows of each verify window. Every consumed
position is delivered once, in order; rows a resumed state already held are
not. It may be combined with `draft` (an MTP draft head reads it).

`on_taps` with `taps`: `taps` lists block counts `b`, `0 <= b <= length(model.blocks)`,
and `on_taps(pos, X)` gets a fresh `(n, dim * length(taps))` `Float32` matrix for
ids `pos .. pos+n-1`, where row `t` is the rows of the taps in `taps` order, side
by side. Tap `b` is the residual stream after the first `b` blocks (`b = 0` is the
embedding output), the same as llama.cpp's input of 0-based layer `b`. The rows are
raw, not final-normed. Delivery follows `on_rows` exactly, and it may be combined
with `draft` and `on_rows`. Both arguments come together, and the window prefill
path must run (CPU hybrid models).

`draft`: a `Speculation.DraftSource` that proposes ids for each verify window,
capped at `max_draft` (default 8) per window and at `max_new_tokens`. The
target checks the proposals in one window and keeps the greedy-agreeing prefix.
`info[].speculation` then reports `(windows, drafted, accepted)`.

`eos_ids`: the ids that end generation. The default is the toy contract's
EOS (id 2). A real vocabulary must pass its own: in a GPT-2 byte-level vocab,
id 2 is `#`, and generation would end at the first markdown heading.

An early stop, from either hook, takes the EOS path: the stopping id is in the
returned ids but its K/V rows are not written. The state holds every id before
it, so the next call on the same conversation prefills just that one id.

Phase 3 (§LXXVI item A): `eps` / `theta` thread through as in
`reference_prefill`; `tensors.final_rms` (when present) is applied before
the tied head on every argmax step; GQA models cache K/V at `n_kv_heads`
and repeat per query head only inside the attention contraction.

Pass `backend=LavaBackend()` (the GPU default) or `backend=CUDABackend()`
(optional) for device execution (§LXXVII): `tensors` on device via
`to_device`, argmax computed per step (device-safe), ids on host.
"""
function reference_generate(
    model,
    tensors,
    prompt::AbstractVector{Int};
    on_token=nothing,
    on_hidden=nothing,
    on_rows=nothing,
    on_taps=nothing,
    kwargs...,
)
    return _reference_generate(
        model,
        tensors,
        prompt;
        on_token=_hook(on_token),
        on_hidden=_hook(on_hidden),
        on_rows=_hook(on_rows),
        on_taps=_hook(on_taps),
        kwargs...,
    )
end

function _reference_generate(
    model,
    tensors,
    prompt::AbstractVector{Int};
    backend::AbstractGessoBackend=CPUBackend(),
    max_new_tokens::Int=8,
    info=nothing,
    eps::Real=1e-6,
    theta=nothing,
    state::Union{Nothing, GenerateState}=nothing,
    on_token=nothing,
    on_hidden=nothing,
    on_rows=nothing,
    on_taps=nothing,
    taps::AbstractVector{Int}=Int[],
    stop_ids=(),
    eos_ids=(TOY_EOS,),
    draft=nothing,
    max_draft::Int=8,
    sampler=nothing,
    checkpoint_at::Integer=0,
)
    isempty(prompt) && error("reference_generate: prompt is empty")
    (sampler === nothing || draft === nothing) || throw(
        ArgumentError(
            "reference_generate: a sampler and a speculative draft are exclusive; speculation verifies greedily",
        ),
    )
    (on_hidden === nothing || draft === nothing) || throw(
        ArgumentError(
            "reference_generate: on_hidden and a speculative draft are exclusive; the window skips per-token hidden states",
        ),
    )
    (isempty(taps) == (on_taps === nothing)) || throw(
        ArgumentError(
            "reference_generate: on_taps and taps come together: pass both or neither",
        ),
    )
    all(b -> 0 <= b <= length(model.blocks), taps) || throw(
        ArgumentError(
            "reference_generate: taps must be block counts in 0:$(length(model.blocks))",
        ),
    )
    theta=_resolved_rope_theta(tensors, theta)
    _infer_device_storage!(:reference_generate, backend, tensors)
    cpu = backend
    wp, wd = PrefillWorkload(), DecodeWorkload()
    dim = model.embedding.dim
    n_heads = model.blocks[1].attention.n_heads
    n_kv_heads = model.blocks[1].attention.n_kv_heads
    d_head = _tensor_head_dim(model, tensors)
    rotary_dim = _tensor_rotary_dim(tensors)
    n_heads * d_head > 0 ||
        error("reference_generate: n_heads $n_heads × d_head $d_head is empty")
    group = div(n_heads, n_kv_heads)
    n_heads == n_kv_heads * group ||
        error("reference_generate: n_kv_heads $n_kv_heads does not divide n_heads $n_heads")
    P = length(prompt)
    cap = max(max_new_tokens, 0)
    vocab = size(tensors.embedding.storage, 1)
    on_cpu = backend_name(cpu) === :cpu
    st = state === nothing ? GenerateState(P + cap) : state
    kv_fmt = _kv_format(_kv_auto_format(cpu, tensors, d_head, st.ctx))
    key = (objectid(tensors.embedding.storage), backend_name(cpu), kv_fmt)
    st.key === nothing ||
        st.key == key ||
        throw(
            gesso_error(
                ERR_INVALID_PLAN,
                "reference_generate: state was built for another model, backend or KV format",
            ),
        )
    P + cap <= st.ctx || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "reference_generate: prompt $P + max_new_tokens $cap exceed the state's ctx $(st.ctx)",
        ),
    )
    fresh = st.arena === nothing
    fresh && state !== nothing && _bind_state!(st, tensors, kv_fmt)
    fresh && (st.arena = _ZerosArena(_zeros_like_factory(cpu, tensors)))
    zeros_like = st.arena
    # a prefill block's temporaries, dead once the block returns
    block_tmp = _ZerosArena(zeros_like.zeros_like)
    # a pass's scratch, freed before the next pass and before decode
    pass_tmp = _ZerosArena(zeros_like.zeros_like)
    ok = false
    try

        # per-layer KV caches: preallocated ctx rows, filled progressively
        # (the cache is runtime state, not a weight — no fixture-walk entries)
        # (linear-attention blocks keep no cache: a zero-row placeholder)
        kv_rows(bt) = _block_mixer(bt) !== :full_attention ? 0 : st.ctx
        kv_like = fresh ? zeros_like((0, 0, 0)) : nothing
        layer_nkv(bt) = haskey(bt, :n_kv_heads_layer) ? bt.n_kv_heads_layer : n_kv_heads
        layer_hd(bt) = haskey(bt, :d_head_layer) ? bt.d_head_layer : d_head
        function kv_cache(bt, kind::Symbol)
            rows = kv_rows(bt)
            nkv = layer_nkv(bt)
            hd = layer_hd(bt)
            # Gemma 4 on the CPU decodes from tiled K / blocked V caches
            if on_cpu && kv_fmt === :f32 && rows > 0 && haskey(bt, :gemma4_layer) && hd % 32 == 0 && _G4_KV_TILED[]
                return kind === :k ? G4KeyTiles(rows, nkv, hd) : G4ValBlocks(rows, nkv, hd)
            end
            rows == 0 && return zeros_like((rows, nkv, hd))
            # storage rows padded to a multiple of 4: the CUDA decode reads 4
            # consecutive rows per load and needs every column 4-row aligned.
            # Readers take K rows explicitly, so the tail rows stay unread.
            # f32 rows stay unpadded. Every format goes through _kv_alloc so a
            # backend can place the cache itself (Lava: dedicated buffers).
            x = _kv_alloc(kv_fmt, kv_like, kv_fmt === :f32 ? rows : cld(rows, 4) * 4, nkv, hd)
            push!(zeros_like.held, x)
            return x
        end
        if fresh
            st.key = key
            attn = count(bt -> kv_rows(bt) > 0, tensors.blocks)
            _device_make_room!(
                cpu,
                2 * attn * cld(st.ctx, 4) * 4 * n_kv_heads * _kv_head_bytes(d_head, kv_fmt),
            )
            st.kc = [
                Activation(; shape=(kv_rows(bt), layer_nkv(bt), layer_hd(bt)), storage=kv_cache(bt, :k)) for bt in tensors.blocks
            ]
            st.vc = [
                Activation(; shape=(kv_rows(bt), layer_nkv(bt), layer_hd(bt)), storage=kv_cache(bt, :v)) for bt in tensors.blocks
            ]
            # the newest hidden row: the head reads it and each decode step
            # overwrites it in place (Activation fields are immutable, §CIX;
            # storage CONTENT is what the interpreter owns). No row before it is
            # read again, and keeping them all was 8 KiB a token, 256 MiB at 32k
            # on the 35B.
            st.h = Activation(; shape=(1, dim), storage=zeros_like((1, dim)))
            st.gdn_conv, st.gdn_rec = _gdn_states(tensors, zeros_like)
            st.gdn_scratch = _gdn_decode_scratch(zeros_like, tensors)
            mx =
                haskey(tensors, :spec) && tensors.spec !== nothing ? tensors.spec.mixer :
                nothing
            st.cpu_scratch =
                on_cpu ?
                _cpu_decode_scratch(
                    mx,
                    dim;
                    qdim=n_heads * d_head,
                    ff=_dense_ffn_hidden(model),
                    kdim=n_kv_heads * d_head,
                    n_heads,
                    n_kv_heads,
                    d_head,
                    vocab,
                    ctx=st.ctx,
                    row=_decode_row_type(mx, tensors),
                ) : nothing
            _backend_window_release!(st.win_scratch)
            st.win_scratch = on_cpu ? nothing : _BackendWindowScratch()
            st.pending === nothing || _restore_pending!(st)
        end
        kc, vc, h = st.kc, st.vc, st.h
        g4_scratch = _Gemma4Scratch()
        all_g4 = all(bt -> haskey(bt, :gemma4_layer), tensors.blocks)
        gdn_conv, gdn_rec, gdn_scratch, cpu_scratch, win_scratch =
            st.gdn_conv, st.gdn_rec, st.gdn_scratch, st.cpu_scratch, st.win_scratch
        kdim = n_kv_heads * d_head
        qdim = n_heads * d_head
        hidden_ffn = model.blocks[1].ffn.hidden
        hybrid = any(bt -> _block_mixer(bt) !== :full_attention, tensors.blocks)
        draft === nothing || !any(bt -> _block_mixer(bt) === :short_convolution, tensors.blocks) ||
            error("reference_generate: speculative verification does not support short convolution")
        n0 = _generate_resume!(st, prompt, hybrid)
        # a call without a state keeps nothing, so it takes no interior checkpoints
        # and its end-of-prompt snapshot is skipped
        ckpt_on = hybrid && state !== nothing
        ckpt_slots = ckpt_on ? _ctx_checkpoint_slots() : 0
        ckpt_every = ckpt_slots > 0 ? _ctx_checkpoint_stride() : 0
        ckpt_on && _ckpt_fit!(st, max(ckpt_slots, 1))
        # the system-prompt boundary, a pinned checkpoint: a later session that
        # shares the system prompt resumes there even when the stride has moved on
        ckpt_at =
            ckpt_on && ckpt_slots > 0 && n0 < checkpoint_at < P ? Int(checkpoint_at) : 0

        # BREADTH-0 Pass D — see reference_prefill. `nothing` = unscaled model.
        inv_freq = tensors_rope_inv_freq(tensors, d_head; theta)
        t_prefill = time_ns()
        chunk = _prefill_chunk(P)
        win_ok = _prefill_window_ok(tensors, gdn_conv, gdn_rec, h, cpu_scratch; cpu, on_taps)
        on_taps === nothing ||
            win_ok ||
            throw(
                ArgumentError(
                    "reference_generate: taps need a supported window prefill path",
                ),
            )
        s1 = n0
        while s1 < P
            s0 = s1 + 1
            # a pass ends at the next stride boundary, so the GDN state there is
            # the state after exactly those rows
            lim = ckpt_every > 0 ? min(P, (s1 ÷ ckpt_every + 1) * ckpt_every) : P
            ckpt_at > s1 && (lim = min(lim, ckpt_at))
            s1 += _prefill_pass_rows(cpu, lim - s1, s1, chunk, qdim, group)
            n = s1 - s0 + 1
            _backend_prefill_pass!(cpu, n)
            ptok = _prefill_pass_begin(cpu, s0, n, P)
            if win_ok
                # CPU hybrid prefill is the verify window's T-row forward: one
                # weight pass per block and the fused Float32 GDN slab, so the
                # prompt state is built by the arithmetic decode uses.
                win = _decode_window!(
                    model,
                    tensors,
                    kc,
                    vc,
                    collect(prompt[s0:s1]),
                    s0,
                    cpu,
                    wd,
                    gdn_conv,
                    gdn_rec,
                    cpu_scratch;
                    vocab,
                    n_heads,
                    n_kv_heads,
                    d_head,
                    group,
                    eps,
                    theta,
                    inv_freq,
                    rotary_dim,
                    head=false,
                    taps,
                    commit=true,
                    win_scratch,
                )
                _commit_window!(win, n, gdn_conv, gdn_rec, h)
                on_rows === nothing ||
                    on_rows(s0, _final_normed_rows(tensors, win.hwin, cpu, wd; eps))
                _window_taps!(on_taps, win, s0, n)
                _window_release!(win)
                at_boundary = ckpt_at > 0 && s1 == ckpt_at
                if s1 < P && (at_boundary || (ckpt_every > 0 && s1 % ckpt_every == 0))
                    _generate_checkpoint!(st, s1, ckpt_slots; pinned=at_boundary)
                end
                _prefill_pass_end(ptok)
                continue
            end
            K = s1                                   # keys: every cached row so far
            positions = collect((s0-1):(s1-1))
            tmp = pass_tmp
            # Gemma4 blocks keep their own scratch and touch only hp: when every
            # block is one, the generic buffers get no rows (~160 MB a pp512).
            nr = all_g4 ? 0 : n
            normed = Activation(; shape=(nr, dim), storage=tmp((nr, dim)))
            q = Activation(; shape=(nr, qdim), storage=tmp((nr, qdim)))
            gate_attn = Activation(; shape=(nr, qdim), storage=tmp((nr, qdim)))
            gate_head = Activation(; shape=(nr, n_heads), storage=tmp((nr, n_heads)))
            k = Activation(; shape=(nr, kdim), storage=tmp((nr, kdim)))
            v = Activation(; shape=(nr, kdim), storage=tmp((nr, kdim)))
            qh = Activation(; shape=(nr, n_heads, d_head), storage=tmp((nr, n_heads, d_head)))
            kh = Activation(;
                shape=(nr, n_kv_heads, d_head),
                storage=tmp((nr, n_kv_heads, d_head)),
            )
            vh = Activation(;
                shape=(nr, n_kv_heads, d_head),
                storage=tmp((nr, n_kv_heads, d_head)),
            )
            attn =
                Activation(; shape=(nr, n_heads, d_head), storage=tmp((nr, n_heads, d_head)))
            merged = Activation(; shape=(nr, qdim), storage=tmp((nr, qdim)))
            sub = Activation(; shape=(nr, dim), storage=tmp((nr, dim)))
            normed2 = Activation(; shape=(nr, dim), storage=tmp((nr, dim)))
            gate = Activation(; shape=(nr, hidden_ffn), storage=tmp((nr, hidden_ffn)))
            up = Activation(; shape=(nr, hidden_ffn), storage=tmp((nr, hidden_ffn)))
            act = Activation(; shape=(nr, hidden_ffn), storage=tmp((nr, hidden_ffn)))
            down = Activation(; shape=(nr, dim), storage=tmp((nr, dim)))
            # (n, K) score buffers, made on the first layer that needs them:
            # each query row masks the keys after its own position, the
            # softmax's K - L offset
            scores = scores_out = nothing
            # the pass's hidden rows s0..s1; the last pass hands its final row to h
            hp = Activation(; shape=(n, dim), storage=tmp((n, dim)))
            embedding_lookup!(cpu, hp, tensors.embedding, prompt[s0:s1], wp)
            if _spec_has_feature(tensors, :embedding_scale)
                _apply_embedding_scale!(cpu, hp, tensors)
            end
            for (bi, blk) in enumerate(model.blocks)
                bt = tensors.blocks[bi]
                if haskey(bt, :gemma4_layer)
                    _gemma4_generate_block!(cpu, hp, kc[bi], vc[bi], bt, tensors, s0, s1, wp, eps, block_tmp; scratch=g4_scratch)
                    _arena_release!(block_tmp)
                    continue
                end
                if _block_mixer(bt) === :short_convolution
                    @decode_stage :conv_mixer cpu _short_convolution_block!(cpu, hp, normed, sub, bt, wp, eps, block_tmp; state=gdn_conv[bi])
                    _sandwich_post!(cpu, sub, bt, :attn_post_rms, wp, eps, block_tmp)
                    hp.storage .+= sub.storage
                elseif _block_mixer(bt) === :linear_attention
                    @decode_stage :gdn_mixer cpu _hybrid_linear_block!(
                        cpu,
                        hp,
                        normed,
                        sub,
                        bt,
                        tensors.spec,
                        wp,
                        eps,
                        block_tmp;
                        conv_state=gdn_conv[bi],
                        rec_state=gdn_rec[bi],
                    )
                    hp.storage .+= sub.storage
                else
                    @decode_stage :attn_mixer cpu begin
                        @decode_sub :attn_proj cpu begin
                            rmsnorm!(cpu, normed, hp, bt.attn_rms, wp; eps)
                            matmul!(cpu, q, normed, bt.wq, wp)
                            matmul!(cpu, k, normed, bt.wk, wp)
                            matmul!(cpu, v, normed, bt.wv, wp)
                        end
                        @decode_sub :attn_rows cpu begin
                            _split_heads!(qh, q, n_heads, d_head)
                            _split_heads!(kh, k, n_kv_heads, d_head)
                            _split_heads!(vh, v, n_kv_heads, d_head)
                        end
                        @decode_sub :attn_headnorm_rope cpu if haskey(bt, :wq_norm)
                            rmsnorm!(cpu, qh, qh, bt.wq_norm, wp; eps)
                            rmsnorm!(cpu, kh, kh, bt.wk_norm, wp; eps)
                        end
                        br = _block_rope(bt, theta, inv_freq, rotary_dim)
                        @decode_sub :attn_headnorm_rope cpu rope!(
                            cpu,
                            qh,
                            kh,
                            positions,
                            wp;
                            theta=br.theta,
                            inv_freq=br.inv_freq,
                            interleaved=_tensors_rope_interleaved(tensors),
                            rotary_dim=br.rotary_dim,
                        )
                        # KV APPEND: the pass's post-rope K/V become cache rows s0..s1,
                        # stored at n_kv_heads (GQA caches the small side, §LXXVI)
                        @decode_sub :attn_kv_append cpu begin
                        _kv_write_rows!(kc[bi].storage, kh.storage, s0)
                        _kv_write_rows!(vc[bi].storage, vh.storage, s0)
                        end
                        # a later pass attends the cached rows before it as well. A
                        # cache in another format is read back on the first pass too,
                        # so prefill attends the same keys decode will.
                        ks, vs =
                            s0 == 1 && kv_fmt === :f32 ? (kh, vh) :
                            (
                                Activation(;
                                    shape=(K, n_kv_heads, d_head),
                                    storage=_kv_dense(@view(kc[bi].storage[1:K, :, :]), K)
                                ),
                                Activation(;
                                    shape=(K, n_kv_heads, d_head),
                                    storage=_kv_dense(@view(vc[bi].storage[1:K, :, :]), K)
                                ),
                            )
                        kv_rot = _kv_rotated(kc[bi].storage)
                        kv_rot && _kv_rotate!(qh.storage, true)
                        # a window that masks keys takes the reference path,
                        # which applies it; the device kernels are full-causal
                        window = _block_window(bt)
                        if (window > 0 && K > window) ||
                           !_attention_prefill_device!(
                            cpu,
                            attn.storage,
                            qh.storage,
                            ks.storage,
                            vs.storage,
                            n_heads,
                            d_head,
                            group,
                            n,
                            K,
                        )
                            if scores === nothing
                                scores =
                                    TemporaryWorkspace(; shape=(n, K), storage=tmp((n, K)))
                                scores_out =
                                    TemporaryWorkspace(; shape=(n, K), storage=tmp((n, K)))
                            end
                            # the rows path reads kv heads in place; the others
                            # repeat them for the contraction (identity when MHA)
                            grouped = _attention_rows_path(cpu, n, K, d_head)
                            kx, vx =
                                grouped ? (ks, vs) :
                                (_repeat_heads(ks, group), _repeat_heads(vs, group))
                            @decode_sub :attn_core cpu _attention_heads!(
                                cpu,
                                attn.storage,
                                scores,
                                scores_out,
                                qh.storage,
                                kx.storage,
                                vx.storage,
                                n_heads,
                                d_head,
                                n,
                                K,
                                wp;
                                window,
                                # only the CPU rows path takes kv_group; device
                                # backends keep their own signature
                                (grouped ? (; kv_group=group) : (;))...,
                            )
                            kx === ks || (
                                _release_storage!(kx.storage);
                                _release_storage!(vx.storage)
                            )
                        end
                        kv_rot && _kv_rotate!(attn.storage, false)

                        @decode_sub :attn_outproj cpu begin
                        _merge_heads!(merged, attn, n_heads, d_head)
                        if haskey(bt, :wattn_gate)
                            matmul!(cpu, gate_attn, normed, bt.wattn_gate, wp)
                            _sigmoid_mul!(
                                cpu,
                                merged.storage,
                                merged.storage,
                                gate_attn.storage,
                            )
                        end
                        if haskey(bt, :wattn_head_gate)
                            _head_gate_proj!(cpu, gate_head, normed, bt.wattn_head_gate, wp)
                            _head_gate_mul!(cpu, merged.storage, gate_head.storage, d_head)
                        end
                        matmul!(cpu, sub, merged, bt.wo, wp)
                        end
                        _sandwich_post!(cpu, sub, bt, :attn_post_rms, wp, eps, block_tmp)
                        hp.storage .+= sub.storage
                    end
                end
                rmsnorm!(cpu, normed2, hp, bt.ffn_rms, wp; eps)
                _ffn_block!(cpu, down, gate, up, act, normed2, bt, wp, block_tmp)
                _sandwich_post!(cpu, down, bt, :ffn_post_rms, wp, eps, block_tmp)
                hp.storage .+= down.storage
                _maybe_loop_end_rms!(cpu, hp, normed2, bt, tensors, wp, eps)
                _arena_release!(block_tmp)
            end
            # every pass, not only the last: a stride checkpoint copies h at its boundary
            h.storage .= @view hp.storage[n:n, :]
            on_rows === nothing ||
                on_rows(s0, _final_normed_rows(tensors, hp.storage, cpu, wd; eps))
            at_boundary = ckpt_at > 0 && s1 == ckpt_at
            if s1 < P && (at_boundary || (ckpt_every > 0 && s1 % ckpt_every == 0))
                _generate_checkpoint!(st, s1, ckpt_slots; pinned=at_boundary)
            end
            _arena_release!(pass_tmp)
            _prefill_pass_end(ptok)
        end
        _prefill_end!(cpu)
        append!(st.ids, @view prompt[(n0+1):P])
        ckpt_on && _generate_snapshot!(st, P, max(ckpt_slots, 1))

        ids = collect(prompt)
        steps = 0
        spec_windows = spec_drafted = spec_accepted = 0
        timing = env_profile_on(:timing)
        if timing
            println(
                "gesso_timing prefill_ms=$(round((time_ns() - t_prefill) / 1e6; digits=1))",
            )
            flush(stdout)
        end
        # the correction a verify window already computed for the row in `h`
        pending = -1
        while steps < cap
            tok_t0 = _profile_token_begin()
            # the row the head below reads belongs to ids[P + steps], the last input
            on_hidden === nothing ||
                on_hidden(P + steps, _final_normed_host(tensors, h, cpu, wd; eps))
            # greedy argmax at the current last position (row P + steps); the
            # argmax may run over device storage — only the scalar id crosses
            # back to the host. After a window the argmax is already known.
            t_head = time_ns()
            next = if pending >= 0
                pending
            else
                logits_row = @decode_stage :lm_head cpu _last_logits(
                    model,
                    tensors,
                    h,
                    cpu,
                    wd,
                    vocab,
                    1;
                    eps,
                    buf=cpu_scratch,
                )
                @decode_stage :sample cpu (
                    sampler === nothing ? _greedy_id(logits_row) :
                    _sample_id(sampler, logits_row)
                )
            end      # 0-based id
            pending = -1
            head_ms = (time_ns() - t_head) / 1e6
            push!(ids, next)
            steps += 1
            if timing
                println(
                    "gesso_timing token=$(steps) id=$(next) head_ms=$(round(head_ms; digits=1))",
                )
                flush(stdout)
            end
            stop = steps >= cap || next in eos_ids || next in stop_ids
            if on_token !== nothing && on_token(next) === false
                stop = true
            end
            if stop
                _profile_token_end(tok_t0, false)
                break
            end
            if draft !== nothing
                # the window consumes the anchor and the accepted drafts and
                # returns the correction the next top-of-loop argmax would give.
                # An empty draft falls through to the plain step.
                Spec = getproperty(parentmodule(@__MODULE__), :Speculation)
                d = Spec.propose(
                    draft,
                    Spec.DraftContext(ids, nothing, vocab);
                    max_tokens=min(max_draft, cap - steps),
                )
                if !isempty(d.ids)
                    steps, accepted, stopped, pending = _verify_window_round!(
                        model,
                        tensors,
                        kc,
                        vc,
                        cpu,
                        wd,
                        h,
                        gdn_conv,
                        gdn_rec,
                        cpu_scratch,
                        ids,
                        st.ids,
                        d.ids,
                        P + steps,
                        steps,
                        cap,
                        on_token,
                        stop_ids,
                        eos_ids;
                        on_rows,
                        on_taps,
                        taps,
                        vocab,
                        n_heads,
                        n_kv_heads,
                        d_head,
                        group,
                        eps,
                        theta,
                        inv_freq,
                        rotary_dim,
                        win_scratch,
                    )
                    Spec.observe!(draft, d, accepted)
                    spec_windows += 1
                    spec_drafted += length(d.ids)
                    spec_accepted += accepted
                    _profile_token_end(tok_t0, !stopped)
                    stopped && break
                    continue
                end
            end
            t_dec = time_ns()
            # with taps the step is a one-row window: _decode_step! keeps no per-block rows
            tap_win =
                on_taps === nothing ? nothing :
                _decode_window!(
                    model,
                    tensors,
                    kc,
                    vc,
                    [next],
                    P + steps,
                    cpu,
                    wd,
                    gdn_conv,
                    gdn_rec,
                    cpu_scratch;
                    vocab,
                    n_heads,
                    n_kv_heads,
                    d_head,
                    group,
                    eps,
                    theta,
                    inv_freq,
                    rotary_dim,
                    head=false,
                    taps,
                    win_scratch,
                )
            tap_win === nothing || _commit_window!(tap_win, 1, gdn_conv, gdn_rec, h)
            tap_win === nothing && _decode_step!(
                model,
                tensors,
                kc,
                vc,
                next,
                P + steps,
                cpu,
                wd,
                h;
                on_cpu,
                n_heads,
                n_kv_heads,
                d_head,
                group,
                eps,
                theta,
                inv_freq,
                rotary_dim,
                gdn_conv,
                gdn_rec,
                gdn_scratch,
                cpu_scratch,
                hrow=1,
                gemma4_scratch=g4_scratch,
            )
            push!(st.ids, next)
            on_rows === nothing ||
                on_rows(P + steps, _final_normed_rows(tensors, h.storage, cpu, wd; eps))
            _window_taps!(on_taps, tap_win, P + steps, 1)
            tap_win === nothing || _window_release!(tap_win)
            _profile_token_end(tok_t0, true)
            if timing
                println(
                    "gesso_timing token=$(steps) decode_ms=$(round((time_ns() - t_dec) / 1e6; digits=1)) gdn_ms=$(round(_T_GDN_NS[] / 1e6; digits=1)) attn_ms=$(round(_T_ATTN_NS[] / 1e6; digits=1)) ffn_ms=$(round(_T_FFN_NS[] / 1e6; digits=1))",
                )
                flush(stdout)
            end
        end

        if info isa Ref{Any}
            info[] =
                draft === nothing ? (kv_len=P + steps, steps=steps, reused=n0) :
                (
                    kv_len=P + steps,
                    steps=steps,
                    reused=n0,
                    speculation=(
                        windows=spec_windows,
                        drafted=spec_drafted,
                        accepted=spec_accepted,
                    ),
                )
        end
        ok = true
        return ids
    finally
        # a generation that fails returns its device memory too; left to the GC,
        # the next long prompt runs out next to it
        _arena_release!(pass_tmp)
        _arena_release!(block_tmp)
        state === nothing ? close(st) : ok || _generate_invalidate!(st)
    end
end

# Head buffers for `_last_logits` when the caller passes none: `nothing` means
# allocate per call. A backend that returns buffers (fields `lastrow`,
# `final_normed`, `logits`, `xq_dim`) gets back a logits row that the next call
# overwrites.
_head_scratch(backend, dim::Int, vocab::Int) = nothing

# tied head over hidden row `row`: returns the (vocab,) logits row. Applies
# the final RMSNorm first when `tensors` carries one (§LXXVI).
function _last_logits(
    model,
    tensors,
    h,
    cpu,
    wl,
    vocab,
    row::Int;
    eps::Real=1e-6,
    buf=nothing,
)
    dim = size(h.storage, 2)
    T = typeof(h.storage)
    # CPU decode passes its scratch: the row, the normed row and the logits
    # are reused, so the head allocates nothing per token. A device backend may
    # keep its own (`_head_scratch`).
    buf === nothing && (buf = _head_scratch(cpu, dim, vocab))
    lastrow = if buf === nothing
        Activation(; shape=(1, dim), storage=reshape(h.storage[row, :], (1, dim)))
    else
        _copy_row!(buf.lastrow, h.storage, row)
        Activation(; shape=(1, dim), storage=buf.lastrow)
    end
    final_rms = haskey(tensors, :final_rms) ? tensors.final_rms : nothing
    if final_rms !== nothing
        normed = Activation(;
            shape=(1, dim),
            storage=buf === nothing ?
                    fill!(
                similar(h.storage, eltype(T), (1, dim)),
                zero(eltype(h.storage)),
            ) : fill!(buf.final_normed, zero(eltype(h.storage))),
        )
        rmsnorm!(cpu, normed, lastrow, final_rms, wl; eps)
        lastrow = normed
    end
    out = Activation(;
        shape=(1, vocab),
        storage=buf === nothing ?
                fill!(similar(h.storage, eltype(T), (1, vocab)), zero(eltype(h.storage))) : fill!(buf.logits, zero(eltype(h.storage))),
    )
    _dec_matmul_group!(
        cpu,
        (out,),
        _decode_xq(buf, Val(:xq_dim)),
        lastrow,
        (tensors.lm_head,),
        wl,
    )
    if _spec_has_feature(tensors, :logit_softcap)
        _apply_logit_softcap!(cpu, out, tensors)
    end
    return vec(out.storage)
end

# Host copies of the final-normed rows of `X` (n, dim), one row at a time through
# the same (1, dim) norm the head runs, so each row is the bits `_final_normed_host`
# gives for it. Without a final RMSNorm the rows are copied as they are.
function _final_normed_rows(tensors, X::AbstractMatrix, cpu, wl; eps::Real=1e-6)
    n, dim = size(X)
    final_rms = haskey(tensors, :final_rms) ? tensors.final_rms : nothing
    if final_rms === nothing && !(X isa Array)
        return Float32.(Array(X))
    end
    out = Matrix{Float32}(undef, n, dim)
    T = eltype(X)
    row = Activation(; shape=(1, dim), storage=fill!(similar(X, T, (1, dim)), zero(T)))
    normed = Activation(; shape=(1, dim), storage=fill!(similar(X, T, (1, dim)), zero(T)))
    for t in 1:n
        _win_load!(row.storage, X, t)
        final_rms === nothing || rmsnorm!(cpu, normed, row, final_rms, wl; eps)
        src = final_rms === nothing ? row.storage : normed.storage
        @views out[t, :] .= Array(src)[1, :]
    end
    return out
end

# Host copy of the row the head reads: the residual row `h` of the current last
# position, final-normed when `tensors` carries a final RMSNorm. Every buffer is
# fresh, so the caller keeps the vector and the decode scratch is not touched.
function _final_normed_host(tensors, h, cpu, wl; eps::Real=1e-6)
    dim = size(h.storage, 2)
    T = eltype(h.storage)
    row = Activation(;
        shape=(1, dim),
        storage=fill!(similar(h.storage, T, (1, dim)), zero(T)),
    )
    row.storage .= h.storage[1:1, :]
    final_rms = haskey(tensors, :final_rms) ? tensors.final_rms : nothing
    if final_rms !== nothing
        normed = Activation(;
            shape=(1, dim),
            storage=fill!(similar(h.storage, T, (1, dim)), zero(T)),
        )
        rmsnorm!(cpu, normed, row, final_rms, wl; eps)
        row = normed
    end
    return Vector{Float32}(vec(Array(row.storage)))
end

# Row buffers for one single-token decode or one verify-window row: the residual
# stream, the normed inputs, the projection outputs and the attention heads. CPU
# decode reads them from the preallocated scratch; the other backends allocate
# them per call, as before.
function _decode_row_buffers(
    cpu_scratch,
    zeros_like,
    dim::Int,
    kdim::Int,
    qdim::Int,
    n_heads::Int,
    n_kv_heads::Int,
    d_head::Int,
    hidden_ffn::Int,
)
    hp = Activation(;
        shape=(1, dim),
        storage=_decode_buf(cpu_scratch, Val(:hp), zeros_like, (1, dim)),
    )
    normed = Activation(;
        shape=(1, dim),
        storage=_decode_buf(cpu_scratch, Val(:normed), zeros_like, (1, dim)),
    )
    q = Activation(;
        shape=(1, qdim),
        storage=_decode_buf(cpu_scratch, Val(:q), zeros_like, (1, qdim)),
    )
    gate_attn = Activation(;
        shape=(1, qdim),
        storage=_decode_buf(cpu_scratch, Val(:gate_attn), zeros_like, (1, qdim)),
    )
    gate_head = Activation(;
        shape=(1, n_heads),
        storage=_decode_buf(cpu_scratch, Val(:gate_head), zeros_like, (1, n_heads)),
    )
    k = Activation(;
        shape=(1, kdim),
        storage=_decode_buf(cpu_scratch, Val(:k), zeros_like, (1, kdim)),
    )
    v = Activation(;
        shape=(1, kdim),
        storage=_decode_buf(cpu_scratch, Val(:v), zeros_like, (1, kdim)),
    )
    qh = Activation(;
        shape=(1, n_heads, d_head),
        storage=_decode_buf(cpu_scratch, Val(:qh), zeros_like, (1, n_heads, d_head)),
    )
    kh = Activation(;
        shape=(1, n_kv_heads, d_head),
        storage=_decode_buf(cpu_scratch, Val(:kh), zeros_like, (1, n_kv_heads, d_head)),
    )
    vh = Activation(;
        shape=(1, n_kv_heads, d_head),
        storage=_decode_buf(cpu_scratch, Val(:vh), zeros_like, (1, n_kv_heads, d_head)),
    )
    attn = Activation(;
        shape=(1, n_heads, d_head),
        storage=_decode_buf(cpu_scratch, Val(:attn), zeros_like, (1, n_heads, d_head)),
    )
    merged = Activation(;
        shape=(1, qdim),
        storage=_decode_buf(cpu_scratch, Val(:merged_attn), zeros_like, (1, qdim)),
    )
    sub = Activation(;
        shape=(1, dim),
        storage=_decode_buf(cpu_scratch, Val(:sub), zeros_like, (1, dim)),
    )
    normed2 = Activation(;
        shape=(1, dim),
        storage=_decode_buf(cpu_scratch, Val(:normed2), zeros_like, (1, dim)),
    )
    gate = Activation(;
        shape=(1, hidden_ffn),
        storage=_decode_buf(cpu_scratch, Val(:gate), zeros_like, (1, hidden_ffn)),
    )
    up = Activation(;
        shape=(1, hidden_ffn),
        storage=_decode_buf(cpu_scratch, Val(:up), zeros_like, (1, hidden_ffn)),
    )
    act = Activation(;
        shape=(1, hidden_ffn),
        storage=_decode_buf(cpu_scratch, Val(:act), zeros_like, (1, hidden_ffn)),
    )
    down = Activation(;
        shape=(1, dim),
        storage=_decode_buf(cpu_scratch, Val(:down), zeros_like, (1, dim)),
    )
    xq_dim = _decode_xq(cpu_scratch, Val(:xq_dim))
    xq_qdim = _decode_xq(cpu_scratch, Val(:xq_qdim))
    xq_ff = _decode_xq(cpu_scratch, Val(:xq_ff))
    return (;
        hp,
        normed,
        q,
        gate_attn,
        gate_head,
        k,
        v,
        qh,
        kh,
        vh,
        attn,
        merged,
        sub,
        normed2,
        gate,
        up,
        act,
        down,
        xq_dim,
        xq_qdim,
        xq_ff,
    )
end

# Attention half of one decode block for layer `bi`: norm, QKV projections, the
# per-row core (RoPE, KV append, attention), and the output projection into
# `bufs.sub`. The residual add is in `_decode_ffn_block!`. The single-token step
# and the verify window both run the core per row, so its arithmetic exists once.
function _decode_attn_block!(
    bt,
    bi::Int,
    kc,
    vc,
    bufs,
    cpu,
    wl,
    tensors,
    zeros_like,
    cpu_scratch,
    pos0::Int;
    n_heads,
    n_kv_heads,
    d_head,
    group,
    eps,
    theta,
    inv_freq,
    rotary_dim=0,
)
    (; hp, normed, q, gate_attn, k, v, sub, xq_dim, xq_qdim) = bufs
    @decode_stage :norm cpu rmsnorm!(cpu, normed, hp, bt.attn_rms, wl; eps)
    @decode_stage :attn_mixer cpu begin
        @decode_sub :attn_proj cpu begin
            # q, k, v and the attention gate read the same normed row:
            # one quantization, one threaded pass over all their rows.
            if haskey(bt, :wattn_gate)
                _dec_matmul_group!(
                    cpu,
                    (q, k, v, gate_attn),
                    xq_dim,
                    normed,
                    (bt.wq, bt.wk, bt.wv, bt.wattn_gate),
                    wl,
                )
            else
                _dec_matmul_group!(
                    cpu,
                    (q, k, v),
                    xq_dim,
                    normed,
                    (bt.wq, bt.wk, bt.wv),
                    wl,
                )
            end
            # the per-head gate is a small F32 projection of the same row
            haskey(bt, :wattn_head_gate) &&
                _head_gate_proj!(cpu, bufs.gate_head, normed, bt.wattn_head_gate, wl)
        end
        _decode_attn_core!(
            bt,
            bi,
            kc,
            vc,
            bufs,
            cpu,
            wl,
            tensors,
            zeros_like,
            cpu_scratch,
            pos0;
            n_heads,
            n_kv_heads,
            d_head,
            group,
            eps,
            theta,
            inv_freq,
            rotary_dim,
        )
        @decode_sub :attn_outproj cpu begin
            _attn_merge_gate!(bt, bufs, cpu, n_heads, d_head)
            _dec_matmul_group!(cpu, (sub,), xq_qdim, bufs.merged, (bt.wo,), wl)
        end
    end
    return sub
end

# The per-row attention core: head split and norm, RoPE at the row's position,
# the KV append at 1-based cache row `pos0`, and attention over rows 1:pos0.
# Reads the projected q, k, v in `bufs` and leaves the heads in `bufs.attn`.
function _decode_attn_core!(
    bt,
    bi::Int,
    kc,
    vc,
    bufs,
    cpu,
    wl,
    tensors,
    zeros_like,
    cpu_scratch,
    pos0::Int;
    n_heads,
    n_kv_heads,
    d_head,
    group,
    eps,
    theta,
    inv_freq,
    rotary_dim=0,
)
    (; qh, attn) = bufs
    K = pos0                                    # cache rows now: P + steps
    kv_rot = _decode_attn_qkv!(
        bt,
        bi,
        kc,
        vc,
        bufs,
        cpu,
        wl,
        tensors,
        cpu_scratch,
        pos0;
        n_heads,
        n_kv_heads,
        d_head,
        eps,
        theta,
        inv_freq,
        rotary_dim,
    )
    window = _block_window(bt)
    if cpu_scratch === nothing
        # the query is the LAST position: it attends to the whole cache.
        # A device backend that fuses the decode attention reads the
        # cache rows in place; otherwise the CACHE rows are repeated per
        # query head (kh above is the single new row; it was consumed by
        # the append) and the reference per-head loop runs. The fused
        # kernels are full-causal, so a window that masks rows takes the
        # windowed entry point, which only a backend with a start-row kernel
        # accepts.
        fused = if window > 0 && K > window
            @decode_sub :attn_core cpu _attention_decode_window_device!(
                cpu,
                attn.storage,
                qh.storage,
                kc[bi].storage,
                vc[bi].storage,
                n_heads,
                d_head,
                group,
                K,
                window,
            )
        else
            @decode_sub :attn_core cpu _attention_decode_device!(
                cpu,
                attn.storage,
                qh.storage,
                kc[bi].storage,
                vc[bi].storage,
                n_heads,
                d_head,
                group,
                K,
            )
        end
        if !fused
            # the reference attention needs (1, K) workspaces; the fused
            # path allocates none
            scores = TemporaryWorkspace(; shape=(1, K), storage=zeros_like((1, K)))
            scores_out = TemporaryWorkspace(; shape=(1, K), storage=zeros_like((1, K)))
            @decode_sub :attn_kv_append cpu begin
                kx = _repeat_heads(_kv_readable(kc[bi].storage, K), group)
                vx = _repeat_heads(_kv_readable(vc[bi].storage, K), group)
            end
            @decode_sub :attn_core cpu _attention_heads!(
                cpu,
                attn.storage,
                scores,
                scores_out,
                qh.storage,
                kx.storage,
                vx.storage,
                n_heads,
                d_head,
                1,
                K,
                wl;
                window,
            )
        end
    else
        # fused: reads the cache rows 1:K in place, no repeat copy
        @decode_sub :attn_core cpu _attention_decode_cpu!(
            attn.storage,
            qh.storage,
            kc[bi].storage,
            vc[bi].storage,
            cpu_scratch.probs,
            n_heads,
            d_head,
            group,
            K;
            window,
        )
    end
    kv_rot && _kv_rotate!(attn.storage, false)
    return attn
end

# The query/key half of one decode attention row: split heads, head norms and
# RoPE, then the row's KV appended at cache row `pos0`. The query is left
# rotated when the cache is, and the result says whether it was.
function _decode_attn_qkv!(
    bt,
    bi::Int,
    kc,
    vc,
    bufs,
    cpu,
    wl,
    tensors,
    cpu_scratch,
    pos0::Int;
    n_heads,
    n_kv_heads,
    d_head,
    eps,
    theta,
    inv_freq,
    rotary_dim=0,
)
    (; q, k, v, qh, kh, vh) = bufs
    @decode_sub :attn_headnorm_rope cpu begin
        _split_heads!(qh, q, n_heads, d_head)
        _split_heads!(kh, k, n_kv_heads, d_head)
        _split_heads!(vh, v, n_kv_heads, d_head)
        if haskey(bt, :wq_norm)
            rmsnorm!(cpu, qh, qh, bt.wq_norm, wl; eps)
            rmsnorm!(cpu, kh, kh, bt.wk_norm, wl; eps)
        end
        br = _block_rope(bt, theta, inv_freq, rotary_dim)
        rope!(
            cpu,
            qh,
            kh,
            _decode_pos(cpu_scratch, pos0 - 1),
            wl;
            theta=br.theta,
            inv_freq=br.inv_freq,
            interleaved=_tensors_rope_interleaved(tensors),
            rotary_dim=br.rotary_dim,
        )  # 0-based position
    end
    @decode_sub :attn_kv_append cpu begin
        # KV APPEND: exactly one row per layer per step, at n_kv_heads
        _kv_append_storage!(kc[bi].storage, vc[bi].storage, kh.storage, vh.storage, pos0)
    end
    kv_rot = _kv_rotated(kc[bi].storage)
    kv_rot && _kv_rotate!(qh.storage, true)
    return kv_rot
end

# Heads back to the merged (1, qdim) row, with the attention output gate applied.
function _attn_merge_gate!(bt, bufs, cpu, n_heads::Int, d_head::Int)
    _merge_heads!(bufs.merged, bufs.attn, n_heads, d_head)
    if haskey(bt, :wattn_gate)
        _sigmoid_mul!(cpu, bufs.merged.storage, bufs.merged.storage, bufs.gate_attn.storage)
    end
    if haskey(bt, :wattn_head_gate)
        _head_gate_mul!(cpu, bufs.merged.storage, bufs.gate_head.storage, d_head)
    end
    return bufs.merged
end

@inline function _maybe_loop_end_rms!(cpu, hp, scratch, bt, tensors, wl, eps)
    if haskey(bt, :loop_end_rms) && bt.loop_end_rms &&
       haskey(tensors, :final_rms) && tensors.final_rms !== nothing
        rmsnorm!(cpu, scratch, hp, tensors.final_rms, wl; eps)
        copyto!(hp.storage, scratch.storage)
    end
    return nothing
end

# FFN half of one decode block: residual add of the mixer output `bufs.sub`, the
# FFN norm, the gated FFN, and the second residual add. Leaves the block's output
# in `bufs.hp`.
function _decode_ffn_block!(bt, bufs, cpu, wl, zeros_like; eps)
    (; hp, sub, normed2, down, gate, up, act, xq_dim, xq_ff) = bufs
    # both mixers leave their output in `sub`: sandwich norm, residual add, then norm
    _sandwich_post!(cpu, sub, bt, :attn_post_rms, wl, eps, zeros_like)
    @decode_stage :norm cpu _add_rmsnorm!(
        cpu,
        normed2,
        hp,
        sub.storage,
        bt.ffn_rms,
        wl;
        eps,
    )
    _ffn_block!(
        cpu,
        down,
        gate,
        up,
        act,
        normed2,
        bt,
        wl,
        zeros_like;
        xq_in=xq_dim,
        xq_ff=xq_ff,
    )
    _sandwich_post!(cpu, down, bt, :ffn_post_rms, wl, eps, zeros_like)
    _add_storage!(hp.storage, down.storage)  # residual
    return hp
end

# one DecodeWorkload step: embed `tok` at 0-based `pos0`, append K/V per
# layer at n_kv_heads, attend over the WHOLE cache with KV heads repeated
# per query head (no re-prefill), residual + FFN, and leave the new
# last-position hidden state in `h`'s single row slot
function _decode_step!(
    model,
    tensors,
    kc,
    vc,
    tok::Int,
    pos0::Int,
    cpu,
    wl,
    h;
    on_cpu,
    n_heads,
    n_kv_heads,
    d_head,
    group,
    eps,
    theta,
    inv_freq,
    rotary_dim=0,
    gdn_conv=nothing,
    gdn_rec=nothing,
    gdn_scratch=nothing,
    cpu_scratch=nothing,
    hrow::Int=pos0,
    gemma4_scratch=nothing,
)
    dim = model.embedding.dim
    kdim = n_kv_heads * d_head
    qdim = n_heads * d_head
    zeros_like = _decode_zeros_like(cpu, tensors)
    hidden_ffn = model.blocks[1].ffn.hidden
    bufs = _decode_row_buffers(
        cpu_scratch,
        zeros_like,
        dim,
        kdim,
        qdim,
        n_heads,
        n_kv_heads,
        d_head,
        hidden_ffn,
    )
    hp = bufs.hp
    @decode_stage :embed cpu embedding_lookup!(cpu, hp, tensors.embedding, [tok], wl)
    if _spec_has_feature(tensors, :embedding_scale)
        _apply_embedding_scale!(cpu, hp, tensors)
    end
    _T_GDN_NS[] = 0
    _T_ATTN_NS[] = 0
    _T_FFN_NS[] = 0
    g4_scratch = gemma4_scratch === nothing ? _Gemma4Scratch() : gemma4_scratch

    for (bi, blk) in enumerate(model.blocks)
        bt = tensors.blocks[bi]
        if haskey(bt, :gemma4_layer)
            _gemma4_generate_block!(cpu, hp, kc[bi], vc[bi], bt, tensors, pos0, pos0, wl, eps, zeros_like; scratch=g4_scratch)
            continue
        end
        if _block_mixer(bt) === :short_convolution
            _short_convolution_block!(cpu, hp, bufs.normed, bufs.sub, bt, wl, eps, zeros_like;
                state=gdn_conv === nothing ? nothing : gdn_conv[bi], xq=_decode_xq(cpu_scratch, Val(:xq_dim)))
        elseif _block_mixer(bt) === :linear_attention
            t0 = time_ns()
            @decode_stage :gdn_mixer cpu _hybrid_linear_block!(
                cpu,
                hp,
                bufs.normed,
                bufs.sub,
                bt,
                tensors.spec,
                wl,
                eps,
                zeros_like;
                conv_state=gdn_conv === nothing ? nothing : gdn_conv[bi],
                rec_state=gdn_rec === nothing ? nothing : gdn_rec[bi],
                gdn_scratch=gdn_scratch,
                cpu_scratch=cpu_scratch,
            )
            # the residual add of `sub` happens in the FFN norm below
            _T_GDN_NS[] += time_ns() - t0
        else
            t0 = time_ns()
            _decode_attn_block!(
                bt,
                bi,
                kc,
                vc,
                bufs,
                cpu,
                wl,
                tensors,
                zeros_like,
                cpu_scratch,
                pos0;
                n_heads,
                n_kv_heads,
                d_head,
                group,
                eps,
                theta,
                inv_freq,
                rotary_dim,
            )
            _T_ATTN_NS[] += time_ns() - t0
        end
        t1 = time_ns()
        _decode_ffn_block!(bt, bufs, cpu, wl, zeros_like; eps)
        _maybe_loop_end_rms!(cpu, hp, bufs.normed2, bt, tensors, wl, eps)
        _T_FFN_NS[] += time_ns() - t1
    end
    # write the new hidden state into its row slot — storage CONTENT, not a
    # field reassignment (Activation is immutable, §CIX)
    _write_hidden_row_storage!(h.storage, hp.storage, hrow)
    return h
end

export reference_generate, GenerateState, save_state, load_state

# Phase 3 (§LXXVI item B): Llama-family checkpoint import — config,
# safetensors reader, name map. Transport, not architecture (§VIII).
include("llama_import.jl")

# Phase 5 (§LXXVIII item A): paged KV manager — Magenta §9.5 step 1. Pages
# are the cache; attention gathers into contiguous scratch and reuses the
# existing operators (the manager owns storage and append, not a kernel).
include("kv_manager.jl")

# Phase 5 (§LXXVIII items B/C): the Session engine — prefill!/decode!/generate
# over the paged manager. The oracle (reference_prefill/reference_generate)
# stays untouched; this path must match it (ids equal, CPU logits atol=0).
#
# Phase 7 (§LXXX item B): fork — DECLARED identity prefix share (Magenta
# §9.5 step 3). The declaration is the function call; sharing is never
# discovered by token match. CoW lives in kv_manager.jl (item A).
include("session.jl")

# Phase 3 (§LXXVI item C): GPT-2 byte-level BPE — the tokenizer path, in
# Gesso (no Tokenizers.jl; JSON is already the sanctioned dependency).
include("tokenizer_abstract.jl")  # Pass C: the protocol, BEFORE its implementors
include("gpt2_tokenizer.jl")

# --- BREADTH-0: the universal model doorway -------------------------------------
#
# Loaded AFTER llama_import.jl so the legacy strict Llama surface stays exactly
# where it was (regression law §XIII) and the generic doorway sits beside it.
# The generic path is what new families use; `load_llama` still works.
include("architecture_spec.jl")      # Pass A/F: canonical description + capabilities
include("context_budget.jl")       # KV bytes per token, ceilings, compaction policy (CPU only)
include("gpu_budget.jl")           # weight budget: probed free bytes less the post-placement reserve
export kv_bytes_per_token,
    memory_ceiling_tokens,
    CostModel,
    prefill_seconds,
    decode_seconds,
    ContextBudget,
    latency_ceiling_tokens,
    CompactionPolicy,
    CompactionTracker,
    reset!,
    decide_compaction
include("semantic_params.jl")        # Pass B/E: canonical parameter identity
include("arch_adapters.jl")          # Pass A/B: the family boundary
include("materialize_architecture.jl") # Pass B/E: the generic binder
include("gguf_import.jl")          # qwen35moe GGUF mmap + lazy experts
include("lfm2.jl")
include("gemma4.jl")
include("gguf_quants.jl")          # IQ2_XS / IQ3_XXS / IQ4_XS fused expert GEMV
include("expert_residency.jl")     # per-expert device residency, profile, routing trace
include("quant_q8k.jl")            # Q8_K activation quantization (ggml block_q8_K)
include("quant_cpu_simd.jl")       # native Q8_K x IQ dot products: scalar ref + AVX2
include("quant_cpu_kquants.jl")    # native Q8_K / Q8_0 x K-quant dot products: scalar ref + AVX2
include("quant_cpu_multi.jl")      # multi-column Q8_K dots for prefill (K activation columns per row pass)
include("gguf_quant_matrix.jl")    # quantized dense 2-D weights (QuantMatrix) + CPU matmul
include("gguf_dequant.jl")         # native F32 dequant for every ggml type Gesso reads
include("moe_host.jl")              # batched Q8_K top-k SwiGLU for host-resident expert slabs
include("gemma4_moe_host.jl")       # batched top-k GELU experts for Gemma 4 host slabs
include("gemma4_kv_layout.jl")      # tiled K / blocked V caches for Gemma 4 CPU decode
include("gemma4_attn_tile.jl")      # eight-row SIMD attention tiles for Gemma 4 prefill
include("cpu_decode.jl")           # CPU seq = 1 GDN decode: preallocated F32 mixer
include("cpu_attn_decode.jl")      # Float32 decode attention: SIMD tiles, kv-head groups
include("sampling.jl")             # opt-in temperature/top-p sampler for reference_generate
include("verify_window.jl")        # speculative verify window: layer-major rows, fused GDN, commit
include("shortlist_head.jl")       # zero-alloc Int8 shortlist lm_head for drafters
include("mtp_draft.jl")           # MTP (nextn) draft head over the target's hidden rows
include("dflash_draft.jl")        # DFlash2 block drafter over the target's tapped residual rows
include("ncmq4_draft.jl")         # NCMQ4-S1 dense tied-loop drafter + ShortlistHead over taps
include("tokenizer_protocol.jl")   # Pass C: the tokenizer PROTOCOL
include("gguf_tokenizer.jl")       # GGUF tokenizer section: qwen35 BPE, streaming decode
include("chat_template.jl")         # Qwen3.5 XML chat template renderer (no Jinja)
include("lfm2_chat.jl")
include("gemma4_chat.jl")
include("spark_chat.jl")
include("qwen4exp.jl")              # Flash-Next (qwen4exp) CPU forward
include("deepseek41.jl")             # DeepSeek-V4.1-Flash (text) CPU forward
include("import_report.jl")      # Passes I/J: report + generated matrix

end # module Inference
