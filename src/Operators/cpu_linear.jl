# CPU Gated DeltaNet + the hybrid full-attention extras (qk_norm is rmsnorm
# on the head axis; attn_output_gate is a sigmoid multiply). These are the
# PORTABLE_CORRECTNESS bodies for Qwen3.5 / Ornith. They live next to cpu.jl
# so the interpreter can compose them without a second operator vocabulary.

function _cpu_silu(x::T) where {T <: AbstractFloat}
    return x / (one(T) + _cpu_exp(-x))
end

function _cpu_sigmoid(x::T) where {T <: AbstractFloat}
    return one(T) / (one(T) + _cpu_exp(-x))
end

# erf and erfc in Float64 without a special-functions dependency (Gesso takes
# only stdlibs): openlibm's fdlibm versions, under 1 ulp, from the libm Julia's
# Base already links. They replaced a Maclaurin series and a 120-step continued
# fraction, the costliest part of a Spark prefill GEGLU.
_cpu_erf(x::Float64) = ccall((:erf, Base.Math.libm), Float64, (Float64,), x)
_cpu_erfc(x::Float64) = ccall((:erfc, Base.Math.libm), Float64, (Float64,), x)

# Exact (erf) GELU, the form Hugging Face's `gelu` activation computes. Far
# left, 1 + erf cancels, so that tail uses erfc(z), z = -x/√2. z is rounded,
# and erfc's relative slope there is about 2z, so the rounding alone would cost
# ~2z²·eps. The tail adds the first-order term for it: z_true² - z² = x²/2 - z²
# is exact from two fma products (the halves are within 2× of each other).
function _cpu_gelu_erf(x::Float64)
    z = -x / sqrt(2.0)
    z >= 1.25 || return 0.5 * x * (1.0 + _cpu_erf(-z))
    xx = x * x
    zz = z * z
    dz = ((0.5 * xx - zz) + (0.5 * fma(x, x, -xx) - fma(z, z, -zz))) / (2 * z)
    return 0.5 * x * (_cpu_erfc(z) - dz * (2 / sqrt(pi)) * exp(-zz))
end

# GEGLU over storage: dst = gelu(gate) .* up, in Float64 like the SwiGLU kernel.
function _cpu_geglu!(dst::AbstractArray, gate::AbstractArray, up::AbstractArray)
    for i in eachindex(dst, gate, up)
        dst[i] = _cpu_gelu_erf(Float64(gate[i])) * up[i]
    end
    return dst
end

function _cpu_softplus(x::T) where {T <: AbstractFloat}
    # log(1+exp(x)) with the usual split so large |x| stays finite
    return x > T(20) ? x : log1p(exp(x))
end

function _cpu_l2norm!(x::AbstractArray{T, N}, dim::Int, eps::Float64=1e-6) where {T, N}
    # Normalize along `dim` (1-based) using linear stride math (zero allocation for runtime `dim`).
    1 <= dim <= N || throw(BoundsError(size(x), dim))
    n = size(x, dim)
    inner = 1
    for j in 1:(dim - 1)
        inner *= size(x, j)
    end
    outer = 1
    for j in (dim + 1):N
        outer *= size(x, j)
    end
    stride_outer = inner * n
    @inbounds for o in 0:(outer - 1)
        base_o = o * stride_outer
        for i in 1:inner
            base = base_o + i
            acc = 0.0
            for k in 0:(n - 1)
                acc += abs2(x[base + k * inner])
            end
            inv = 1.0 / sqrt(acc + eps)
            for k in 0:(n - 1)
                x[base + k * inner] *= inv
            end
        end
    end
    return x
end

function _cpu_sigmoid_mul!(dst::AbstractArray, src::AbstractArray, gate::AbstractArray)
    for i in eachindex(dst, src, gate)
        dst[i] = src[i] * _cpu_sigmoid(gate[i])
    end
    return dst
end

"""
Causal depthwise conv1d + SiLU.

`x` is (seq, channels), `weight` is (channels, 1, kernel) as stored by the
safetensors loader. `conv_state` is (channels, kernel-1): the left-pad for
decode, or zeros for a fresh prefill. Mutates `conv_state` to the last
`kernel-1` inputs (post-concat, pre-activation).
"""
function _cpu_causal_conv1d_silu!(
    dst::AbstractArray,
    x::AbstractArray,
    weight::AbstractArray,
    conv_state::AbstractArray,
)
    seq, channels = size(x)
    k = size(weight, 3)
    size(weight, 1) == channels ||
        error("causal_conv1d: weight channels $(size(weight,1)) ≠ $channels")
    size(conv_state, 1) == channels && size(conv_state, 2) == k - 1 || error(
        "causal_conv1d: conv_state must be (channels, kernel-1) = ($channels, $(k-1)), got $(size(conv_state))",
    )
    # padded[t] for t=1:(k-1) is conv_state; t=k:(k-1+seq) is x
    for t in 1:seq, c in 1:channels
        acc = 0.0
        for p in 1:k
            src = t - (k - p)
            v = if src <= 0
                conv_state[c, src+(k-1)]
            else
                x[src, c]
            end
            acc += weight[c, 1, p] * v
        end
        dst[t, c] = _cpu_silu(acc)
    end
    # update conv state: last k-1 inputs of the concatenated stream
    if seq >= k - 1
        for p in 1:(k-1), c in 1:channels
            conv_state[c, p] = x[seq-(k-1)+p, c]
        end
    else
        # shift old state left by seq, append x
        keep = (k - 1) - seq
        for p in 1:keep, c in 1:channels
            conv_state[c, p] = conv_state[c, p+seq]
        end
        for p in 1:seq, c in 1:channels
            conv_state[c, keep+p] = x[p, c]
        end
    end
    return dst
end

"""
Recurrent gated delta rule (HF `torch_recurrent_gated_delta_rule`).

Q/K: (seq, n_k_heads, k_dim); V/out: (seq, n_v_heads, v_dim);
g, beta: (seq, n_v_heads); state: (n_v_heads, k_dim, v_dim) mutated in place.
When n_v_heads > n_k_heads, Q/K are repeated (GQA-style) to n_v_heads.
`v_head_tiled=false` groups V heads by K head (HuggingFace `[K0,K0,K1,K1]`);
`v_head_tiled=true` tiles them (llama.cpp GGUF `[K0,K1,K0,K1]`). Equal head
counts make the two pairings identical.
"""
function _cpu_gated_delta_rule!(
    out::AbstractArray,
    q::AbstractArray,
    k::AbstractArray,
    v::AbstractArray,
    g::AbstractArray,
    beta::AbstractArray,
    state::AbstractArray;
    l2norm::Bool=true,
    v_head_tiled::Bool=false,
)
    seq = size(q, 1)
    nk, dk = size(q, 2), size(q, 3)
    nv, dv = size(v, 2), size(v, 3)
    nv % nk == 0 || error("gated_delta_rule: n_v_heads $nv not divisible by n_k_heads $nk")
    group = div(nv, nk)
    size(state) == (nv, dk, dv) ||
        error("gated_delta_rule: state $(size(state)) ≠ ($nv, $dk, $dv)")
    heads! = hs -> _cpu_gdn_heads!(out, q, k, v, g, beta, state, hs, nk, group,
        l2norm, v_head_tiled)
    if Threads.nthreads() > 1 && nv > 1 && seq * nv * dk * dv >= 1 << 16
        _cpu_split_rows!(heads!, nv)
    else
        heads!(1:nv)
    end
    return out
end

# Value heads `hs` of the recurrence. Heads never interact, so a range runs on
# its own thread. Each head's state is copied into a (dv, dk) block (state[hh,
# i, j] -> S[j, i]) so the sums over i walk contiguous memory and vectorize
# across j. Every value is formed by the same expressions in the same order as
# the plain triple loop (each kv_mem[j] and out[j] still sums i = 1..dk left to
# right), so the result is bit-identical; only the memory order changed.
function _cpu_gdn_heads!(out, q, k, v, g, beta, state, hs::UnitRange{Int}, nk::Int,
    group::Int, l2norm::Bool, v_head_tiled::Bool)
    seq, dk = size(q, 1), size(q, 3)
    dv = size(v, 3)
    S = Matrix{eltype(state)}(undef, dv, dk)
    qv = Vector{Float64}(undef, dk)
    kv = Vector{Float64}(undef, dk)
    mem = Vector{Float64}(undef, dv)
    delta = Vector{promote_type(eltype(v), Float64, eltype(beta))}(undef, dv)
    acc = Vector{Float64}(undef, dv)
    scale = 1.0 / sqrt(Float64(dk))
    @inbounds for hh in hs
        h = v_head_tiled ? mod1(hh, nk) : div(hh - 1, group) + 1
        for i in 1:dk, j in 1:dv
            S[j, i] = state[hh, i, j]
        end
        for t in 1:seq
            for d in 1:dk
                qv[d] = q[t, h, d]
                kv[d] = k[t, h, d]
            end
            if l2norm
                _cpu_l2norm_vec!(qv)
                _cpu_l2norm_vec!(kv)
            end
            for d in 1:dk
                qv[d] *= scale
            end
            decay = exp(g[t, hh])
            bt = beta[t, hh]
            fill!(mem, 0.0)
            for i in 1:dk
                ki = kv[i]
                for j in 1:dv
                    S[j, i] *= decay
                    mem[j] += S[j, i] * ki
                end
            end
            for j in 1:dv
                delta[j] = (v[t, hh, j] - mem[j]) * bt
            end
            fill!(acc, 0.0)
            for i in 1:dk
                ki, qi = kv[i], qv[i]
                for j in 1:dv
                    S[j, i] += ki * delta[j]
                    acc[j] += S[j, i] * qi
                end
            end
            for j in 1:dv
                out[t, hh, j] = acc[j]
            end
        end
        for i in 1:dk, j in 1:dv
            state[hh, i, j] = S[j, i]
        end
    end
    return nothing
end

# `_cpu_l2norm!` on one Float64 vector: the same left-fold sum of squares,
# eps and reciprocal multiply.
@inline function _cpu_l2norm_vec!(x::Vector{Float64}, eps::Float64=1e-6)
    acc = 0.0
    @inbounds for d in eachindex(x)
        acc += abs2(x[d])
    end
    inv = 1.0 / sqrt(acc + eps)
    @inbounds for d in eachindex(x)
        x[d] *= inv
    end
    return x
end

# Router logits for token t; returns their max. The router is (n_exp, h)
# column-major, so walking e innermost reads it contiguously and vectorizes
# across experts. Each logit still sums over i in order, so the result is
# bit-identical to the per-expert dot product: on the 35B (256 x 2048, 40
# layers) that strided form cost 60 ms per token against 6.5 ms for this one.
function _cpu_router_logits!(
    logits::AbstractVector{T},
    x::AbstractMatrix,
    t::Int,
    router::AbstractMatrix,
) where {T}
    n_exp, h = size(router)
    fill!(logits, zero(T))
    @inbounds for i in 1:h
        xi = T(x[t, i])
        @simd for e in 1:n_exp
            logits[e] += xi * router[e, i]
        end
    end
    return maximum(logits)
end

"""
Softmax router, top-`n_used` (renormalized), SwiGLU experts.

`x`/`y` are (seq, hidden). `router` is (n_experts, hidden). `gate3`/`up3`
are (n_experts, expert_ff, hidden). `down3` is (n_experts, hidden, expert_ff).
Matches llama.cpp `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX` with top-k
renormalize (`norm=true` in `build_moe_ffn`).
"""
function _cpu_moe_topk_swiglu!(
    y::AbstractMatrix,
    x::AbstractMatrix,
    router::AbstractMatrix,
    gate3::AbstractArray,
    up3::AbstractArray,
    down3::AbstractArray,
    n_used::Int,
)
    seq, h = size(x)
    n_exp = size(router, 1)
    ff = size(gate3, 2)
    0 < n_used <= n_exp || error("_cpu_moe_topk_swiglu!: n_used $n_used out of 1..$n_exp")
    size(y) == (seq, h) || error("_cpu_moe_topk_swiglu!: y shape $(size(y)) ≠ ($seq, $h)")
    size(router) == (n_exp, h) ||
        error("_cpu_moe_topk_swiglu!: router $(size(router)) ≠ ($n_exp, $h)")
    size(gate3) == (n_exp, ff, h) ||
        error("_cpu_moe_topk_swiglu!: gate3 $(size(gate3)) ≠ ($n_exp, $ff, $h)")
    size(up3) == (n_exp, ff, h) ||
        error("_cpu_moe_topk_swiglu!: up3 $(size(up3)) ≠ ($n_exp, $ff, $h)")
    size(down3) == (n_exp, h, ff) ||
        error("_cpu_moe_topk_swiglu!: down3 $(size(down3)) ≠ ($n_exp, $h, $ff)")
    T = eltype(y)
    fill!(y, zero(T))
    logits = Vector{T}(undef, n_exp)
    order = Vector{Int}(undef, n_exp)
    for t in 1:seq
        m = _cpu_router_logits!(logits, x, t, router)
        s = zero(T)
        for e in 1:n_exp
            v = exp(logits[e] - m)
            logits[e] = v
            s += v
        end
        invs = one(T) / s
        for e in 1:n_exp
            logits[e] *= invs
            order[e] = e
        end
        # highest weight first; ties keep the lower expert index (stable)
        sort!(order; by=e -> (-logits[e], e))
        wsum = zero(T)
        for k in 1:n_used
            wsum += logits[order[k]]
        end
        wsum > 0 || continue
        invw = one(T) / wsum
        for k in 1:n_used
            e = order[k]
            w = logits[e] * invw
            for j in 1:ff
                gacc = zero(T)
                uacc = zero(T)
                @inbounds for i in 1:h
                    gacc += gate3[e, j, i] * x[t, i]
                    uacc += up3[e, j, i] * x[t, i]
                end
                hact = _cpu_silu(gacc) * uacc
                @inbounds for i in 1:h
                    y[t, i] += w * down3[e, i, j] * hact
                end
            end
        end
    end
    return y
end
