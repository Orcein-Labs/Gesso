# CPU reference operator methods: the math every other backend is checked against.
#
# Laws:
#   * CPU math is dense Array{Float32 or Float64} in `storage` (`shape ==
#     size(storage)`). The oracle fixtures stay Float64; GGUF qwen35moe
#     materializes Float32 because F64 cannot hold a 35B-class MoE. No
#     Float16/BFloat16 path exists.
#   * These are MORE SPECIFIC METHODS on the same functions the stubs own
#     (§CIX: no second vocabulary). The Phase-1 generic methods remain the
#     decline for non-CPU backends; 3-arg un-typed calls still hit the stub.
#   * `quantize!` / `dequantize!` have NO CPU method: they decline (their
#     math is a Representation-phase concern).
#   * Prefill and Decode share bodies via the `_cpu_*` internals — the goal
#     fixes decode math as identical elementwise/matmul work. KV append is
#     the interpreter's job (item C), never matmul!'s.
#
# Phase 3 (§LXXVI): `rmsnorm!` and `rope!` gained keyword knobs — `eps` and
# `theta`. Defaults are exactly the Phase 2 constants, so toy2 arithmetic is
# bit-identical; real checkpoints thread their config values through the
# interpreter. No SmolLM2 constant is hardcoded here. RoPE also rotates K
# over K's OWN head axis (GQA: fewer K heads than Q heads) — for MHA the
# counts are equal and the arithmetic is unchanged.
#
# Residuals are interpreter-level storage addition; there is no `add!`.

using LinearAlgebra: mul!
using ..Gesso: CPUBackend, gesso_error, ERR_INVALID_PLAN, ERR_NUMERICAL_INSTABILITY
using ..Parameters:
    Activation, EmbeddingTable, FrozenParameter, ProjectionWeight, TemporaryWorkspace

# Quantized GGUF weight storage (`Inference.QuantMatrix`) is defined after this
# file, so the CPU methods reach it through these hooks. Inference adds the
# methods; any other storage is "not quantized".
_is_quant_storage(::Any) = false
function _quant_matmul! end
function _quant_embedding_rows! end

function _cpu_storage!(op::Symbol, tensors...)
    for t in tensors
        s=t.storage
        s===nothing && continue
        _backend_storage_root(s) isa Array && eltype(s) in (Float32, Float64) && continue
        throw(
            gesso_error(
                ERR_INVALID_PLAN,
                "$op: CPUBackend requires host Float32 or Float64 storage; unsupported native arithmetic is rejected";
                storage_type=string(typeof(s)),
            ),
        )
    end
    return nothing
end

_unmaterialized(op::Symbol, what::Symbol) = error(
    "$op: $what.storage is unset — CPU math needs materialized " *
    "Array{<:AbstractFloat} storage; nothing means the caller " *
    "skipped materialization",
)

# --- Phase 10E fence expansion: STORAGE-level bodies -------------------------
#
# `SemanticTensor.storage` is `::Any` (P-1 stays packeted), so an operator body
# that reaches its numbers through `dst.storage` / `scale.storage` pays a
# dynamic `getindex` per element and a broadcast temporary per intermediate.
# Measured with `Profile.Allocs` on a warmed toy2 CPU `decode!`, the RoPE body
# alone was ~9 KB of boxing per token, and the rmsnorm/swiglu/softmax
# broadcast chains another ~6 KB of (1, d) temporaries.
#
# The bodies below therefore take the STORAGE ARRAYS directly. The public
# operator methods stay the surface and stay MORE SPECIFIC on CPUBackend
# (§LXXV); they resolve their `.storage` fields once and hand them over, so the
# arithmetic inside is inferred and every dispatch happens ONCE per call
# instead of once per element. Julia specializes on the concrete storage type,
# so the same body serves Array / CuArray / LavaArray. This is the same
# expansion BREADTH-0 applied to `_split_heads!` / `_merge_heads!` /
# `_repeat_heads!` / `_add_storage!` in Inference.jl.
#
# The arithmetic is unchanged, statement for statement: every rewrite below
# evaluates the SAME operations in the SAME order on the SAME operands, so
# the toy2 / llama fingerprints still hold at atol=0 (§XIII). Nothing here
# resolves P-1: no field type moves, no type is added to the §CIX hierarchy,
# and the P-1 `@test_broken` gates in test/test_type_stability.jl stay broken.

# embedding lookup over storage. `enumerate` order is unchanged.
function _cpu_embedding_lookup_storage!(dsts::AbstractArray, tabs::AbstractArray, tokens)
    @inbounds for (t, tok) in enumerate(tokens)
        @views dsts[t, :] .= tabs[tok+1, :]   # tokens are 0-based fixture ids
    end
    return dsts
end

# Rows (the leading axis) are independent, so prefill-sized arrays split
# contiguous row ranges across threads; decode-sized ones keep the plain,
# allocation-free loop. The pool rethrows a chunk's exception as itself, so
# callers see the same error either way.
_cpu_rows_threaded(xs, rows::Int) =
    xs isa Array && Threads.nthreads() > 1 && rows > 1 && length(xs) >= 1 << 18

# The row ranges run on the shared CPU pool, not Threads.@spawn. After a pool
# matmul the workers spin on their threads, so spawned tasks mostly ran on the
# caller alone until the spin ended (Qwen3.5-2B pp512 on 16 threads: prefill
# 2.334 -> 2.175 s, same ids). The ranges are the same either way.
function _cpu_split_rows!(f, rows::Int)
    nc = min(Threads.nthreads(), rows)
    Runtime.pool_run!(nc) do c
        f((div((c - 1) * rows, nc) + 1):div(c * rows, nc))
    end
    return nothing
end

function _cpu_rethrow_task_error(e)
    e isa CompositeException && !isempty(e.exceptions) && (e = first(e.exceptions))
    e isa TaskFailedException && throw(e.task.exception)
    rethrow()
end

# RMS norm over storage, feature axis LAST (as before). The per-row sum of
# squares is a sequential left fold, which is exactly what
# `sum(abs2, xs; dims=ndims(xs))` performs for a reduction over the leading
# axis, so the row rms is bit-identical; the broadcast chain
# `sqrt.(./d .+ eps)` then `(xs ./ rms) .* stail` becomes scalar stores, which
# is the same value per element.
function _cpu_rmsnorm_storage!(
    dsts::AbstractArray,
    xs::AbstractArray,
    ss::AbstractArray,
    eps,
)
    nd = ndims(xs)
    d = size(xs, nd)                     # last dim is the feature dim
    length(ss) == d || error("rmsnorm!: scale length $(length(ss)) ≠ feature dim $d")
    # decode (one row) keeps the row loop: the lead kernel's block scratch
    # would be a per-token allocation
    L = length(xs) ÷ d
    if nd >= 2 && L > 1 && xs isa Array && dsts isa Array && size(dsts) == size(xs)
        X, D = reshape(xs, L, d), reshape(dsts, L, d)
        if _cpu_rows_threaded(xs, L)
            # A block per thread when 64-row blocks would leave threads idle
            # (pp512 on 16 threads made 8). Blocks stay whole tiles, so the
            # same rows take the tile path and the tail; the bits don't move.
            blk = clamp(cld(cld(L, Threads.nthreads()), _CPU_NORM_TILE) * _CPU_NORM_TILE,
                _CPU_NORM_TILE, _CPU_LEAD_BLOCK)
            _cpu_split_rows!(cld(L, blk)) do bs
                lo = (first(bs) - 1) * blk + 1
                _cpu_rmsnorm_lead!(D, X, ss, eps, d, lo:min(last(bs) * blk, L))
            end
        else
            _cpu_rmsnorm_lead!(D, X, ss, eps, d, 1:L)
        end
        return dsts
    end
    stail = reshape(ss, (ntuple(_ -> 1, nd - 1)..., d))
    if nd >= 2 && _cpu_rows_threaded(xs, size(xs, 1))
        _cpu_split_rows!(size(xs, 1)) do rows
            _cpu_rmsnorm_rows!(
                dsts,
                xs,
                stail,
                eps,
                d,
                CartesianIndices((rows, size(xs)[2:(nd-1)]...)),
            )
        end
    else
        _cpu_rmsnorm_rows!(dsts, xs, stail, eps, d, CartesianIndices(size(xs)[1:(nd-1)]))
    end
    return dsts
end

# Rows per block in the lead-major kernels below.
const _CPU_LEAD_BLOCK = 64

# `_cpu_rmsnorm_rows!` with the row index innermost. Its feature loop strides
# by the row count, so a prefill-sized array misses cache on every element.
# Here a block of rows walks each feature column together. Every row keeps its
# own left fold over the features in the same order, so each value matches the
# row loop bit for bit. X and D are (rows, d) views of the same memory layout.
#
# Full 16-row tiles copy the rows into a contiguous tile on the summing pass and
# scale from the tile. X's feature columns sit a power-of-two stride apart
# (T * n_heads for the per-head norm), so re-reading X missed cache on every
# column; the tile also gives the j loops a constant trip count, so they
# vectorize. A partial tail (and decode's few rows) keeps the plain loop.
const _CPU_NORM_TILE = 16

# Float32 scratch that lives for one call, kept across calls. Prefill asks
# for tiles once per thread per norm or matmul; fresh ones were ~120 MB of a
# Qwen3.5-2B pp512's 327 MB of allocations. Each thread id has one slot that
# holds at most one block of up to _CPU_F32_SCRATCH_BYTES. A call swaps the
# block out of its slot and swaps it back on release, so no lock is taken:
# a global locked pool cost ~5% of prefill wall time on 16 threads, because a
# contended ReentrantLock parks the pool worker. The swap is atomic, so a task
# that migrated threads, or two tasks sharing an id, can only miss the slot and
# allocate; they never share a block. Scratch is overwritten before it is read,
# so which block a call gets changes no value.
mutable struct _CPUF32Slot
    @atomic m::Union{Nothing,Memory{Float32}}
end

const _CPU_F32_SLOTS = [_CPUF32Slot(nothing) for _ in 1:256]
const _CPU_F32_SCRATCH_BYTES = 1 << 20

_cpu_f32_slot() = @inbounds _CPU_F32_SLOTS[mod1(Threads.threadid(), length(_CPU_F32_SLOTS))]

function _cpu_f32_scratch(n::Int)
    m = @atomicswap _cpu_f32_slot().m = nothing
    m !== nothing && length(m) >= n && return m
    return Memory{Float32}(undef, n)
end

function _cpu_f32_scratch_release!(m::Memory{Float32})
    sizeof(m) > _CPU_F32_SCRATCH_BYTES && return nothing
    slot = _cpu_f32_slot()
    old = @atomicswap slot.m = m
    # Keep the larger block if another call filled the slot meanwhile.
    old !== nothing && length(old) > length(m) && @atomic slot.m = old
    return nothing
end

# A rows x cols Matrix over the front of pooled scratch m.
_cpu_f32_tile(m::Memory{Float32}, rows::Int, cols::Int) =
    Base.wrap(Array, memoryref(m), (rows, cols))

function _cpu_rmsnorm_lead!(D, X, ss, eps, d, rows)
    acc = Vector{Float64}(undef, _CPU_LEAD_BLOCK)
    lo = first(rows)
    if length(rows) >= _CPU_NORM_TILE
        if eltype(X) === Float32
            m = _cpu_f32_scratch(_CPU_NORM_TILE * d)
            buf = _cpu_f32_tile(m, _CPU_NORM_TILE, d)
        else
            m, buf = nothing, Matrix{eltype(X)}(undef, _CPU_NORM_TILE, d)
        end
        while lo + _CPU_NORM_TILE - 1 <= last(rows)
            _cpu_rmsnorm_tile!(D, X, ss, eps, d, lo, buf, acc)
            lo += _CPU_NORM_TILE
        end
        m === nothing || _cpu_f32_scratch_release!(m)
    end
    lo <= last(rows) || return nothing
    for lo in lo:_CPU_LEAD_BLOCK:last(rows)
        n = min(_CPU_LEAD_BLOCK, last(rows) - lo + 1)
        fill!(acc, 0.0)
        for f in 1:d, j in 1:n
            @inbounds acc[j] += abs2(X[lo+j-1, f])
        end
        for j in 1:n
            acc[j] = _cpu_rms_denominator(acc[j], d, eps)
        end
        for f in 1:d
            s = ss[f]
            for j in 1:n
                @inbounds D[lo+j-1, f] = (X[lo+j-1, f] / acc[j]) * s
            end
        end
    end
    return nothing
end

function _cpu_rms_denominator(acc, d, eps)
    r = sqrt(acc / d + eps)
    isfinite(r) && r > 0 || throw(
        gesso_error(ERR_NUMERICAL_INSTABILITY, "rmsnorm!: nonfinite normalization denominator"),
    )
    return r
end

# Rows lo:lo+15. The j lanes are independent rows, and each row's fold over f
# keeps its order, so `ivdep` changes no value.
function _cpu_rmsnorm_tile!(D, X, ss, eps, d, lo, buf, acc)
    @inbounds for j in 1:_CPU_NORM_TILE
        acc[j] = 0.0
    end
    @inbounds for f in 1:d
        @simd ivdep for j in 1:_CPU_NORM_TILE
            x = X[lo+j-1, f]
            buf[j, f] = x
            acc[j] += abs2(x)
        end
    end
    for j in 1:_CPU_NORM_TILE
        @inbounds acc[j] = _cpu_rms_denominator(acc[j], d, eps)
    end
    @inbounds for f in 1:d
        s = ss[f]
        @simd ivdep for j in 1:_CPU_NORM_TILE
            D[lo+j-1, f] = (buf[j, f] / acc[j]) * s
        end
    end
    return nothing
end

function _cpu_rmsnorm_rows!(dsts, xs, stail, eps, d, lead)
    nd = ndims(xs)
    for I in lead
        acc = 0.0
        for f in axes(xs, nd)
            acc += abs2(xs[I, f])
        end
        r = sqrt(acc / d + eps)
        isfinite(r) && r > 0 || throw(
            gesso_error(
                ERR_NUMERICAL_INSTABILITY,
                "rmsnorm!: nonfinite normalization denominator",
            ),
        )
        for f in axes(xs, nd)
            dsts[I, f] = (xs[I, f] / r) * stail[f]
        end
    end
    return nothing
end

# RoPE over storage. Called once for Q and once for K, in that order, so the
# rotation order is the same as the old `for x in (q, k)` loop.
#
# BREADTH-0 Pass D: `inv_freq` carries an EXPLICIT positional policy.
# `inv_freq === nothing` is the unscaled policy and MUST stay the literal
# expression — it is what the Llama/CPU-oracle fingerprints pin at atol=0, so
# the default path is bit-identical by construction (regression law §XIII).
function _cpu_rope_storage!(
    storage::AbstractArray,
    positions::AbstractVector{Int},
    tθ,
    inv_freq,
    interleaved::Bool=true,
    rotary_dim::Int=0;
    table=nothing,
)
    T = size(storage, 1)
    if storage isa Array && ndims(storage) == 3 && T > 1
        rd = rotary_dim == 0 ? size(storage, 3) : rotary_dim
        cs, sn = table === nothing ?
            _cpu_rope_table(storage, positions, tθ, inv_freq, rd) : table
        _cpu_rope_apply!(storage, cs, sn, interleaved, rd)
    elseif _cpu_rows_threaded(storage, size(storage, 1))
        _cpu_split_rows!(size(storage, 1)) do rows
            _cpu_rope_rows!(storage, positions, tθ, inv_freq, interleaved, rotary_dim, rows)
        end
    else
        _cpu_rope_rows!(
            storage,
            positions,
            tθ,
            inv_freq,
            interleaved,
            rotary_dim,
            axes(storage, 1),
        )
    end
    return storage
end

# The angle depends on the position and the pair, not the head, so each
# (t, i) angle is computed once and applied to every head. Each element still
# gets the same c and s from the same expression.
function _cpu_rope_rows!(storage, positions, tθ, inv_freq, interleaved, rotary_dim, rows)
    for t in rows
        m = Float64(positions[t])           # 0-based position
        d = size(storage, 3)                # d_head, even by contract
        rd = rotary_dim == 0 ? d : rotary_dim
        for i in 0:(rd÷2-1)
            θ = inv_freq === nothing ? m * tθ^(-2i / rd) : m * inv_freq[i+1]
            c, s = cos(θ), sin(θ)
            a, b = interleaved ? (2i + 1, 2i + 2) : (i + 1, i + 1 + rd ÷ 2)
            for h in axes(storage, 2)
                x1, x2 = storage[t, h, a], storage[t, h, b]
                storage[t, h, a] = x1 * c - x2 * s
                storage[t, h, b] = x1 * s + x2 * c
            end
        end
    end
    return nothing
end

# Prefill RoPE for a 3-D Array. The (position, pair) angle table is built once
# (and shared by Q and K through `table`): w = tθ^(-2i/rd) per pair, then
# θ = m * w, which is the same product the row loop forms, so cos and sin are the
# same values. The rotation then runs over (pair, head) columns with t innermost.
function _cpu_rope_table(storage, positions, tθ, inv_freq, rd)
    T = size(storage, 1)
    np = rd ÷ 2
    cs = Matrix{Float64}(undef, T, np)
    sn = Matrix{Float64}(undef, T, np)
    fill_pairs! = pairs -> begin
        for p in pairs
            i = p - 1
            w = inv_freq === nothing ? tθ^(-2i / rd) : inv_freq[i+1]
            @inbounds for t in 1:T
                θ = Float64(positions[t]) * w
                cs[t, p] = cos(θ)
                sn[t, p] = sin(θ)
            end
        end
    end
    if _cpu_rows_threaded(storage, T) && np > 1
        _cpu_split_rows!(fill_pairs!, np)
    else
        fill_pairs!(1:np)
    end
    return cs, sn
end

function _cpu_rope_apply!(storage, cs, sn, interleaved, rd)
    T, nh = size(storage, 1), size(storage, 2)
    np = rd ÷ 2
    apply_cols! = cols -> begin
        for c in cols
            i = (c - 1) ÷ nh
            h = c - i * nh
            a, b = interleaved ? (2i + 1, 2i + 2) : (i + 1, i + 1 + np)
            @inbounds @simd ivdep for t in 1:T
                x1, x2 = storage[t, h, a], storage[t, h, b]
                c_, s_ = cs[t, i+1], sn[t, i+1]
                storage[t, h, a] = x1 * c_ - x2 * s_
                storage[t, h, b] = x1 * s_ + x2 * c_
            end
        end
    end
    if _cpu_rows_threaded(storage, T)
        _cpu_split_rows!(apply_cols!, np * nh)
    else
        apply_cols!(1:(np*nh))
    end
    return nothing
end

# swiglu over storage: dst = (g / (1 + exp(-g))) .* up, elementwise, so the
# scalar loop stores the same value the broadcast chain did. Prefill-sized
# arrays split contiguous ranges across threads.
function _cpu_swiglu_storage!(dsts::AbstractArray, gs::AbstractArray, ups::AbstractArray)
    n = length(dsts)
    if dsts isa Array && gs isa Array && ups isa Array && Threads.nthreads() > 1 && n >= 1 << 18
        size(gs) == size(ups) == size(dsts) ||
            throw(DimensionMismatch("swiglu!: sizes $(size(dsts)), $(size(gs)), $(size(ups))"))
        _cpu_split_rows!(n) do r
            _cpu_swiglu_range!(dsts, gs, ups, r)
        end
    else
        _cpu_swiglu_range!(dsts, gs, ups, eachindex(dsts, gs, ups))
    end
    return dsts
end

# Base's Float32 `exp` is `@noinline` around `exp_impl`, so a loop calling it
# makes one call per element and cannot vectorize. The inlined `exp_impl` is
# the same arithmetic; on all 2^32 Float32 inputs its vectorized results are
# bit-identical to `exp` (Xeon E5-2699 v3), and it runs 6.5x faster.
_swiglu_exp(x::Float32) = Base.Math.exp_impl(x, Val(:ℯ))
_swiglu_exp(x) = exp(x)

# `exp_impl` for Float32 with its early returns and branches turned into
# selects, so plain loops (no @simd) vectorize it too. Same operations in the
# same order: on all 2^32 Float32 inputs it is bit-identical to `exp`. It reads
# Base.Math internals; a Julia without them falls back to `exp`, and
# test_cpu_exp.jl checks the bits on each version.
if all(n -> isdefined(Base.Math, n), (:LogBINV, :LogBU, :LogBL, :expb_kernel, :SUBNORM_EXP, :MIN_EXP, :MAX_EXP))
@inline function _cpu_exp(x::Float32)
    M = Base.Math
    b = Val(:ℯ)
    N_float = round(x * M.LogBINV(b, Float32))
    N = unsafe_trunc(Int32, N_float)
    r = muladd(N_float, M.LogBU(b, Float32), x)
    r = muladd(N_float, M.LogBL(b, Float32), r)
    small = M.expb_kernel(b, r)
    power = N + Int32(127)
    sub = x <= -M.SUBNORM_EXP(b, Float32)
    power = ifelse(sub, power + Int32(24), power)
    small = ifelse(sub, small * Float32(0x1p-24), small)
    top = N == Int32(128)
    power = ifelse(top, power - Int32(1), power)
    small = ifelse(top, small * 2.0f0, small)
    y = small * reinterpret(Float32, power << Int32(23))
    y = ifelse(x < M.MIN_EXP(b, Float32), 0.0f0, y)
    return ifelse(x > M.MAX_EXP(b, Float32), Inf32, y)
end
else
_cpu_exp(x::Float32) = exp(x)
end
_cpu_exp(x) = exp(x)

function _cpu_swiglu_range!(dsts, gs, ups, r)
    @inbounds @simd for i in r
        g = gs[i]
        dsts[i] = (g / (1.0 + _swiglu_exp(-g))) * ups[i]
    end
    return nothing
end

# softmax over storage, mutating the score row in place exactly as before
# (causal mask, max-subtract, normalize, then copy into dst).
function _cpu_softmax_storage!(dsts::AbstractArray, s::AbstractArray)
    L = size(s, 1)                              # seq_q
    K = size(s, 2)                              # seq_k
    # causal mask BEFORE softmax (§LXXV). Rows align to the LAST K keys:
    # key offset = K - L (keys that precede the query block). For prefill
    # (L == K) the offset is 0 and this is exactly "position i may attend
    # to j ≤ i". For a decode step (L == 1, K = cached + 1) the single
    # query is the last position and legitimately attends to the whole
    # cache — nothing is masked.
    offset = K - L
    for i in 1:L
        for j in (offset+i+1):K
            s[i, j] = -Inf
        end
        # max-subtract for stability; a fully-masked row is a caller bug
        # (a causal row always attends to at least the first key) and
        # NaNs out loudly rather than silently passing
        row_max = maximum(view(s, i, 1:K))
        isfinite(row_max) || throw(
            gesso_error(ERR_NUMERICAL_INSTABILITY, "softmax!: no finite unmasked maximum"),
        )
        acc = 0.0
        for j in 1:K
            s[i, j] = exp(s[i, j] - row_max)
            acc += s[i, j]
        end
        for j in 1:K
            s[i, j] /= acc
        end
    end
    dsts .= s
    return dsts
end

# --- internals (shared by both workload cuts) -------------------------------

function _cpu_embedding_lookup!(dst, table, tokens)
    if _is_quant_storage(table.storage)
        _cpu_storage!(:embedding_lookup!, dst)
        dst.storage === nothing && _unmaterialized(:embedding_lookup!, :dst)
        _validate_embedding_inputs(dst, table, tokens)
        _quant_embedding_rows!(dst.storage, table.storage, tokens)
        return dst
    end
    _cpu_storage!(:embedding_lookup!, dst, table)
    tstorage, tab = dst.storage, table.storage
    tstorage === nothing && _unmaterialized(:embedding_lookup!, :dst)
    tab === nothing && _unmaterialized(:embedding_lookup!, :table)
    _validate_embedding_inputs(dst, table, tokens)
    _cpu_embedding_lookup_storage!(tstorage, tab, tokens)
    return dst
end

function _cpu_rmsnorm!(dst, x, scale; eps=1e-6)
    _cpu_storage!(:rmsnorm!, dst, x, scale)
    isfinite(eps) && eps > 0 ||
        throw(gesso_error(ERR_INVALID_PLAN, "rmsnorm!: eps must be finite and positive"))
    xs = x.storage
    d = size(xs, ndims(xs))                     # last dim is the feature dim
    scale.storage === nothing && _unmaterialized(:rmsnorm!, :scale)
    length(scale.storage) == d ||
        error("rmsnorm!: scale length $(length(scale.storage)) ≠ feature dim $d")
    _cpu_rmsnorm_storage!(dst.storage, xs, scale.storage, Float64(eps))
    return dst
end

function _validate_rope_inputs(q, k, positions, theta, inv_freq, rotary_dim=0)
    qs, ks=q.storage, k.storage
    ndims(qs)==3 && ndims(ks)==3 || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "rope!: expected (sequence, heads, features) storage",
        ),
    )
    d=size(qs, 3)
    d>0 && iseven(d) && size(ks, 3)==d && size(qs, 1)==size(ks, 1) ||
        throw(gesso_error(ERR_INVALID_PLAN, "rope!: invalid head/sequence geometry"))
    rd = rotary_dim == 0 ? d : Int(rotary_dim)
    0 < rd <= d && iseven(rd) ||
        throw(gesso_error(ERR_INVALID_PLAN, "rope!: rotary_dim $rd is not in 2..$d even"))
    (_backend_storage_root(positions) isa Array || positions isa AbstractRange) &&
    length(positions)==size(qs, 1) &&
    all(>=(0), positions) || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "rope!: positions must match sequence and be nonnegative",
        ),
    )
    isfinite(theta) && theta>0 ||
        throw(gesso_error(ERR_INVALID_PLAN, "rope!: theta must be finite and positive"))
    if inv_freq!==nothing
        inv_freq isa AbstractVector &&
        (_backend_storage_root(inv_freq) isa Array || inv_freq isa AbstractRange) &&
        length(inv_freq)==rd÷2 &&
        all(x->isfinite(x) && x>0, inv_freq) ||
            throw(gesso_error(ERR_INVALID_PLAN, "rope!: invalid inverse frequencies"))
    end
    return nothing
end

function _cpu_rope!(
    q,
    k,
    positions;
    theta=10000.0,
    inv_freq=nothing,
    interleaved=true,
    rotary_dim=0,
)
    _cpu_storage!(:rope!, q, k)
    _validate_rope_inputs(q, k, positions, theta, inv_freq, rotary_dim)
    tθ = Float64(theta)
    size(q.storage, 3) == size(k.storage, 3) ||
        error("rope!: q d_head $(size(q.storage, 3)) ≠ k d_head $(size(k.storage, 3))")
    # Q rotates over Q's head axis, K over K's own — under GQA, K has fewer
    # heads than Q; the old shared loop silently skipped K heads (MHA never
    # noticed because the counts are equal). Q is rotated first, then K, as
    # before.
    rd = Int(rotary_dim)
    qs, ks = q.storage, k.storage
    table = if qs isa Array && ks isa Array && ndims(qs) == 3 && size(qs, 1) > 1
        _cpu_rope_table(qs, positions, tθ, inv_freq, rd == 0 ? size(qs, 3) : rd)
    else
        nothing
    end
    _cpu_rope_storage!(qs, positions, tθ, inv_freq, interleaved, rd; table)
    _cpu_rope_storage!(ks, positions, tθ, inv_freq, interleaved, rd; table)
    return q
end

function _cpu_matmul!(dst, x, w)
    if _is_quant_storage(w.storage)
        _cpu_storage!(:matmul!, dst, x)
        _quant_matmul!(dst.storage, x.storage, w.storage)
        return dst
    end
    _cpu_storage!(:matmul!, dst, x, w)
    # W is (out, in): dst = x * transpose(W)
    mul!(dst.storage, x.storage, transpose(w.storage))
    return dst
end

function _cpu_softmax!(dst, scores)
    _cpu_storage!(:softmax!, dst, scores)
    _cpu_softmax_storage!(dst.storage, scores.storage)
    return dst
end

function _cpu_swiglu!(dst, gate, up)
    _cpu_storage!(:swiglu!, dst, gate, up)
    _cpu_swiglu_storage!(dst.storage, gate.storage, up.storage)
    return dst
end

# --- dispatch surface: CPUBackend × families × workload ----------------------
#
# More specific than the Phase-1 generic methods, so these win on CPU while
# other backends keep the explicit decline.

for wl in (:PrefillWorkload, :DecodeWorkload)
    @eval begin
        function embedding_lookup!(
            ::CPUBackend,
            dst::Activation,
            table::EmbeddingTable,
            tokens::AbstractVector{Int},
            ::Semantics.$wl,
        )
            return _cpu_embedding_lookup!(dst, table, tokens)
        end

        function rmsnorm!(
            ::CPUBackend,
            dst::Activation,
            x::Activation,
            scale::FrozenParameter,
            ::Semantics.$wl;
            eps::Real=1e-6,
        )
            return _cpu_rmsnorm!(dst, x, scale; eps)
        end

        function rope!(
            ::CPUBackend,
            q::Activation,
            k::Activation,
            positions::AbstractVector{Int},
            ::Semantics.$wl;
            theta::Real=10000.0,
            inv_freq=nothing,
            interleaved::Bool=true,
            rotary_dim::Integer=0,
        )
            return _cpu_rope!(q, k, positions; theta, inv_freq, interleaved, rotary_dim)
        end

        function matmul!(
            ::CPUBackend,
            dst::Activation,
            x::Activation,
            w::ProjectionWeight,
            ::Semantics.$wl,
        )
            return _cpu_matmul!(dst, x, w)
        end

        # tied output head (§LXXV): the embedding table IS the lm_head —
        # its (vocab, dim) bytes viewed as a (out, in) projection. Same
        # function, no second vocabulary, no second table.
        function matmul!(
            ::CPUBackend,
            dst::Activation,
            x::Activation,
            w::EmbeddingTable,
            ::Semantics.$wl,
        )
            return _cpu_matmul!(dst, x, w)
        end

        function softmax!(
            ::CPUBackend,
            dst::TemporaryWorkspace,
            scores::TemporaryWorkspace,
            ::Semantics.$wl,
        )
            return _cpu_softmax!(dst, scores)
        end

        function swiglu!(
            ::CPUBackend,
            dst::Activation,
            gate::Activation,
            up::Activation,
            ::Semantics.$wl,
        )
            return _cpu_swiglu!(dst, gate, up)
        end
    end
end
