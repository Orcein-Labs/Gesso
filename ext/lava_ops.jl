# Lava operator methods + device transfer (§LXXXI item B).
#
# Same operators, more-specific methods (§CIX): these extend the EXISTING
# op! functions from src/backends.jl, dispatching on Gesso's LavaBackend ×
# semantic families × workload — exactly the CPU reference's and the CUDA
# extension's shape, on Lava.LavaArray{Float32} storage (§LXXXI math law:
# F32 on device; the CPU oracle stays F64 and parity is the declared
# atol=1e-3 for the micro models, not bit-identity).
#
# Implementation is GPUArrays broadcasting + Lava's `mul!` (Lava
# array/gemm.jl) ONLY — no KernelAbstractions kernels were needed: RoPE is
# strided views over the pairwise feature planes with a small angle table,
# causal softmax is an index-comparison mask plus dims-mapreduce max/sum.
# Fewer moving parts than the CUDA path (which needed two raw kernels) and
# no handwritten SPIR-V, no coopmat, no graphics (§LXXXI "not this sprint").
#
# Prefill still waits after every public op (host-visible logits). Decode
# submits without a per-op wait; `_engine_boundary!` waits once. Logits
# finite-check stays in `_greedy_id`. Host D2H (argmax, collect) still
# implicit-syncs inside Lava download.

using LinearAlgebra: mul!
using Gesso: ERR_NUMERICAL_INSTABILITY

const KA = Lava.KernelAbstractions
const KALava = Lava.LavaBackend   # the KA backend instance type (§LXXXI alias)
using Lava.KernelAbstractions: @kernel, @index

# Lava bakes SPIR-V LocalSize from workgroupsize. KA's default is
# `min(prod(ndrange), 64)`, so decode kernels whose ndrange grows with K
# (batched scores (H,K), GQA repeat (K, n_kv)) compiled a new pipeline
# every token until 9K ≥ 64 (spiral 3 Q1: 50 MB host alloc + 26 SPIR-V
# jobs on the first decode after prefill). Pin 64 threads. Kernels
# bound-check extra lanes.
const _LAVA_WG1 = (64,)
# Match Lava's default once prod(ndrange) ≥ 64: 64 threads on dim 1.
# Pinning it for small K too shares that SPIR-V instead of compiling
# (18,1), (27,1), … per token. (8,8) tiling lost ~17% on live fox.
const _LAVA_WG2 = (64, 1)

# Regime II arm 1: decode attribution. Disabled unless a probe enables it.
# Counts and nanosecond totals are host-visible; they do not change op math.
mutable struct LavaDecodeAudit
    enabled::Bool
    syncs::Int
    finites::Int
    sync_ns::UInt64
    finite_ns::UInt64
    embed_n::Int
    rms_n::Int
    rope_n::Int
    matmul_n::Int
    softmax_n::Int
    swiglu_n::Int
    embed_ns::UInt64
    rms_ns::UInt64
    rope_ns::UInt64
    matmul_ns::UInt64
    softmax_ns::UInt64
    swiglu_ns::UInt64
end
const _LAVA_DECODE_AUDIT = LavaDecodeAudit(
    false,
    0,
    0,
    UInt64(0),
    UInt64(0),
    0,
    0,
    0,
    0,
    0,
    0,
    UInt64(0),
    UInt64(0),
    UInt64(0),
    UInt64(0),
    UInt64(0),
    UInt64(0),
)

function _lava_audit_reset!()
    a = _LAVA_DECODE_AUDIT
    a.syncs = 0
    a.finites = 0
    a.sync_ns = UInt64(0)
    a.finite_ns = UInt64(0)
    a.embed_n = 0
    a.rms_n = 0
    a.rope_n = 0
    a.matmul_n = 0
    a.softmax_n = 0
    a.swiglu_n = 0
    a.embed_ns = UInt64(0)
    a.rms_ns = UInt64(0)
    a.rope_ns = UInt64(0)
    a.matmul_ns = UInt64(0)
    a.softmax_ns = UInt64(0)
    a.swiglu_ns = UInt64(0)
    return a
end

function _lava_audit_enable!(on::Bool=true)
    _LAVA_DECODE_AUDIT.enabled = on
    on && _lava_audit_reset!()
    return _LAVA_DECODE_AUDIT
end

function _lava_audit_snapshot()
    a = _LAVA_DECODE_AUDIT
    return (;
        enabled=a.enabled,
        syncs=a.syncs,
        finites=a.finites,
        sync_ns=a.sync_ns,
        finite_ns=a.finite_ns,
        embed_n=a.embed_n,
        rms_n=a.rms_n,
        rope_n=a.rope_n,
        matmul_n=a.matmul_n,
        softmax_n=a.softmax_n,
        swiglu_n=a.swiglu_n,
        embed_ns=a.embed_ns,
        rms_ns=a.rms_ns,
        rope_ns=a.rope_ns,
        matmul_ns=a.matmul_ns,
        softmax_ns=a.softmax_ns,
        swiglu_ns=a.swiglu_ns,
    )
end

function _lava_note_op!(op::Symbol, dt::UInt64)
    a = _LAVA_DECODE_AUDIT
    a.enabled || return
    if op === :embed
        a.embed_n += 1
        a.embed_ns += dt
    elseif op === :rmsnorm
        a.rms_n += 1
        a.rms_ns += dt
    elseif op === :rope
        a.rope_n += 1
        a.rope_ns += dt
    elseif op === :matmul
        a.matmul_n += 1
        a.matmul_ns += dt
    elseif op === :softmax
        a.softmax_n += 1
        a.softmax_ns += dt
    elseif op === :swiglu
        a.swiglu_n += 1
        a.swiglu_ns += dt
    end
    return
end

const _LAVA_DEFERRED_FREES = Lava.LavaArray[]

function _lava_drain_deferred_frees!()
    isempty(_LAVA_DEFERRED_FREES) && return nothing
    for x in _LAVA_DEFERRED_FREES
        Lava.unsafe_free!(x)
    end
    empty!(_LAVA_DEFERRED_FREES)
    return nothing
end

function _lava_sync!()
    a = _LAVA_DEFERRED_FREES
    audit = _LAVA_DECODE_AUDIT
    if audit.enabled
        t = time_ns()
        KA.synchronize(KALava())
        audit.sync_ns += time_ns() - t
        audit.syncs += 1
    else
        KA.synchronize(KALava())
    end
    isempty(a) || _lava_drain_deferred_frees!()
    return
end

# Prefill keeps the Phase 8 per-op wait (host-visible logits). Decode
# submits and waits once at the engine boundary — CUDA never waited per op.
# Arm 1 receipt: 605 waits/token, but KA.synchronize was 11% of decode wall.
_lava_after_op!(::Gesso.PrefillWorkload) = _lava_sync!()
_lava_after_op!(::Gesso.DecodeWorkload) = nothing

# Decode never waits per op, so without this a stage timer reads only the
# submit cost and the queued work is charged to the next stage that blocks.
Gesso.Inference._profile_sync(::LavaBackend) = _lava_sync!()

# The block arena, a closed GenerateState and the prefill's dropped KV copies
# hand their device arrays back here. Deferring while a batch is open avoids
# draining default_bq mid-layer when _arena_release! frees temporaries.
function Gesso.Inference._release_storage!(x::Lava.LavaArray)
    bq = Lava.vk_context().default_bq
    if bq.active_batch !== nothing
        push!(_LAVA_DEFERRED_FREES, x)
        length(_LAVA_DEFERRED_FREES) >= 64 && _lava_sync!()
    else
        Lava.unsafe_free!(x)
    end
    return nothing
end

# A completed engine action leaves all primary device work synchronized.
function Gesso.Inference._engine_boundary!(::LavaBackend)
    _lava_sync!()
    return nothing
end

function Gesso.Inference._engine_failure(err::Lava.LavaError)
    code=err.operation in ("memory allocation", "pool block allocation") ?
         Gesso.ERR_ALLOCATION : Gesso.ERR_RUNTIME
    return gesso_error(
        code,
        "primary Lava operation failed";
        cause=sprint(showerror, err),
        cause_type=string(typeof(err)),
        interrupted=false,
        backend=:lava,
    )
end

# --- device guard (the interpreter does not copy) -----------------------------

# every op first checks that storage actually lives on the device: handing
# Lava ops CPU memory is ERR_INVALID_PLAN — the caller skipped to_device
# (§LXXXI: "the interpreter does not copy"; §LXX: loud, typed failure).
# Mirrors the CUDA extension's guard: only the host/device BOUNDARY matters;
# device-side views are legal (the interpreter legitimately slices device
# buffers — generate's prefill rows).
function _lava_device_storage!(op::Symbol, t)
    s = t.storage
    Gesso.Inference._storage_root(s) isa Lava.LavaArray && eltype(s) === Float32 && return s
    # Quantized dense weights keep their bytes in device LavaArrays (lava_quant.jl);
    # both layouts type their fields that way, so the type alone is the check.
    s isa LavaDenseQuant && return s
    throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "$op: LavaBackend requires its own device storage (Float32 or LavaDenseQuant); host Array, " *
            "host views, other devices and unsupported arithmetic are rejected; call to_device explicitly";
            op=op,
            storage_type=string(typeof(s)),
        ),
    )
end
# Expert banks stay host-resident GgufQuantSlice storage: the MoE route runs
# them on the host (the default; GESSO_DISABLE=moe_host_experts is CUDA only), the same split as CUDA. Only
# expert banks are exempt; a dense weight still on the host fails the guard.
# A device expert bank is refused where it would be used (_moe_topk_swiglu!).
function Gesso.Inference._check_device_storage(op::Symbol, backend::LavaBackend, t)
    t isa Gesso.ExpertWeight &&
        t.storage isa Gesso.Inference.GgufQuantSlice &&
        return nothing
    # Untied GGUF embedding tables stay on the host (_lava_host_quant_embed!).
    t isa Gesso.EmbeddingTable &&
        t.storage isa Gesso.Inference.QuantMatrix &&
        return nothing
    return _lava_device_storage!(op, t)
end

# On the tested Vulkan compiler path, the floating `isfinite` predicate
# reports NaN and Inf as finite. Classify their IEEE exponent bits instead;
# all data stays on-device and only the UInt32 reduction result is read.
_lava_nonfinite_flag(x::Float32) =
    UInt32((reinterpret(UInt32, x) & 0x7f800000) == 0x7f800000)
_lava_nonfinite_flag(x::Float64) =
    UInt32((reinterpret(UInt64, x) & 0x7ff0000000000000) == 0x7ff0000000000000)
function Gesso.Inference._all_finite(
    a::Lava.AnyLavaArray{T},
) where {T <: Union{Float32, Float64}}
    # Explicit ordinary device temporary avoids KA's tiny BAR allocation.
    a_audit = _LAVA_DECODE_AUDIT
    t0 = a_audit.enabled ? time_ns() : UInt64(0)
    temp=Lava.LavaArray{UInt32}(undef, (max(2, 2*cld(length(a), 128)),))
    ok =
        Lava.AK.mapreduce(
            _lava_nonfinite_flag,
            max,
            a,
            KA.get_backend(a);
            init=UInt32(0),
            neutral=UInt32(0),
            temp,
            block_size=64,
            switch_below=0,
        )==UInt32(0)
    if a_audit.enabled
        a_audit.finite_ns += time_ns() - t0
        a_audit.finites += 1
    end
    return ok
end

function _lava_dimreduce(f, op, a, dim, init)
    shape=ntuple(i -> i==dim ? 1 : size(a, i), ndims(a))
    prod(shape)>1 && return mapreduce(f, op, a; dims=dim)
    # Keep scalar reductions on the fixed tree too. Lava's native Float32
    # sum combines subgroup partials with atomic adds: their arrival order
    # can change a one-row attention denominator between identical calls.
    result=Lava.LavaArray{typeof(init)}(undef, shape)
    temp=Lava.LavaArray{typeof(init)}(undef, (max(2, 2*cld(length(a), 128)),))
    value=Lava.AK.mapreduce(
        f,
        op,
        a,
        KA.get_backend(a);
        init,
        neutral=init,
        temp,
        block_size=64,
        switch_below=0,
    )
    copyto!(result, 1, [value], 1, 1)
    return result
end

# --- op bodies -----------------------------------------------------------------

function _lava_embedding_lookup!(dst, table, tokens)
    a = _LAVA_DECODE_AUDIT
    t0 = a.enabled ? time_ns() : UInt64(0)
    Gesso._validate_embedding_inputs(dst, table, tokens)
    tab = table.storage
    # 0-based token ids (§LXXV) → 1-based rows on the HOST (cheap), then one
    # broadcast gather on device: rows land in dst in token order.
    tok = Lava.LavaArray{Int64}(collect(Int64, tokens) .+ 1)
    dst.storage .= tab[tok, :]
    a.enabled && _lava_note_op!(:embed, time_ns() - t0)
    return dst
end

# Untied GGUF embedding: the table stays as quant bytes on the host and only the
# looked-up rows are dequantized and uploaded. Device F32 would be vocab x dim x 4
# bytes (4 GB on Ornith 9B, more than the 8 GB card can spare next to the weights).
function _lava_host_quant_embed!(dst, table, tokens)
    a = _LAVA_DECODE_AUDIT
    t0 = a.enabled ? time_ns() : UInt64(0)
    Gesso._validate_embedding_inputs(dst, table, tokens)
    q = table.storage
    host = Matrix{Float32}(undef, length(tokens), q.ne0)
    Gesso.Inference._quant_embedding_rows!(host, q, tokens)
    staged = _lava_upload(Float32, host)
    dst.storage .= staged
    Lava.unsafe_free!(staged)
    a.enabled && _lava_note_op!(:embed, time_ns() - t0)
    return dst
end

function _lava_embed_dispatch!(dst, table, tokens, workload)
    _lava_device_storage!(:embedding_lookup!, dst)
    r = if table.storage isa Gesso.Inference.QuantMatrix
        _lava_host_quant_embed!(dst, table, tokens)
    else
        _lava_device_storage!(:embedding_lookup!, table)
        _lava_embedding_lookup!(dst, table, tokens)
    end
    _lava_after_op!(workload)
    return r
end

# Float32 RMS rows use the CPU contract: round each square in Float32, sum
# lane-local partials and their workgroup fold in Float64, finish in Float64,
# then store Float32. A workgroup owns one flattened leading-axis row, so this
# covers both ordinary 2D rows and 3D token/head rows without a host loop.
const _LAVA_RMS_LANES = 64

# Retain the existing internal non-Float32 row/head routes.
@kernel cpu=false function _lava_rmsnorm_row_kernel!(dst, xs, scales, eps, d::Int)
    tl = @index(Local, Linear)
    part = @localmem Float32 (_LAVA_RMS_LANES,)
    acc = Float32(0)
    for j in tl:_LAVA_RMS_LANES:d
        acc += abs2(xs[1, j])
    end
    part[tl] = acc
    # every lane reads all partials after this barrier, so no lane can see a stale slot
    @synchronize
    total = Float32(0)
    for i in 1:_LAVA_RMS_LANES
        total += part[i]
    end
    rms = sqrt(Float64(total) / d + Float64(eps))
    for j in tl:_LAVA_RMS_LANES:d
        dst[1, j] = Float32((Float64(xs[1, j]) / rms) * Float64(scales[j]))
    end
end

# Single-token per-head normalization for (1, heads, d_head) inputs (QK-norm in
# decode). One workgroup per head runs the same lane-split reduction as the row
# kernel, so each head gets the row kernel's arithmetic without a host loop.
@kernel cpu=false function _lava_rmsnorm_head_kernel!(dst, xs, scales, eps, d::Int)
    g = @index(Group, Linear)
    tl = @index(Local, Linear)
    part = @localmem Float32 (_LAVA_RMS_LANES,)
    acc = Float32(0)
    for j in tl:_LAVA_RMS_LANES:d
        acc += abs2(xs[1, g, j])
    end
    part[tl] = acc
    @synchronize
    total = Float32(0)
    for i in 1:_LAVA_RMS_LANES
        total += part[i]
    end
    rms = sqrt(Float64(total) / d + Float64(eps))
    for j in tl:_LAVA_RMS_LANES:d
        dst[1, g, j] = Float32((Float64(xs[1, g, j]) / rms) * Float64(scales[j]))
    end
end

@kernel cpu=false function _lava_rmsnorm_f32_rows_kernel!(
    dst,
    xs,
    scales,
    eps64::Float64,
    d::Int,
    lead::Int,
)
    g = @index(Group, Linear)
    lane = @index(Local, Linear)
    partials = @localmem Float64 (_LAVA_RMS_LANES,)
    acc = 0.0
    for j in lane:_LAVA_RMS_LANES:d
        idx = g + (j - 1) * lead
        square::Float32 = abs2(xs[idx])
        acc += Float64(square)
    end
    partials[lane] = acc
    @synchronize
    total = 0.0
    for i in 1:_LAVA_RMS_LANES
        total += partials[i]
    end
    invalid = _lava_nonfinite_flag(total) != UInt32(0) || total < 0.0
    rms = sqrt(total / Float64(d) + eps64)
    for j in lane:_LAVA_RMS_LANES:d
        idx = g + (j - 1) * lead
        normalized = Float32((Float64(xs[idx]) / rms) * Float64(scales[j]))
        dst[idx] = ifelse(invalid, Float32(NaN), normalized)
    end
end

function _lava_rmsnorm!(dst, x, scale; eps=1e-6, check_finite=true)
    a = _LAVA_DECODE_AUDIT
    t0 = a.enabled ? time_ns() : UInt64(0)
    isfinite(eps) && eps > 0 ||
        throw(gesso_error(ERR_INVALID_PLAN, "rmsnorm!: eps must be finite and positive"))
    xs = x.storage
    native_eps=eltype(xs)(eps)
    isfinite(native_eps) && native_eps>0 || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "rmsnorm!: eps must be representable, finite and positive in storage dtype",
        ),
    )
    nd = ndims(xs)
    nd > 0 || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "rmsnorm!: input must have a nonempty feature dimension";
            op=:rmsnorm!,
        ),
    )
    all(n -> n > 0, size(xs)) || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "rmsnorm!: input dimensions must be positive";
            op=:rmsnorm!,
        ),
    )
    size(dst.storage) == size(xs) || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "rmsnorm!: destination and input shapes must match";
            op=:rmsnorm!,
        ),
    )
    d = size(xs, nd)                               # last dim is the feature dim
    length(scale.storage) == d || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "rmsnorm!: scale length $(length(scale.storage)) ≠ feature dim $d";
            op=:rmsnorm!,
        ),
    )
    if eltype(xs) === Float32 && nd in (2, 3)
        lead = div(length(xs), d)
        kern = _lava_rmsnorm_f32_rows_kernel!(KA.get_backend(xs))
        # IEEE total classification and the invalid-row NaN marker require
        # preservation here; unrelated Lava kernels keep their default modes.
        kern = Lava.with_float_controls(kern, (32, 64))
        kern(
            dst.storage,
            xs,
            scale.storage,
            Float64(eps),
            Int(d),
            Int(lead);
            ndrange=_LAVA_RMS_LANES * lead,
            workgroupsize=(_LAVA_RMS_LANES,),
        )
        if check_finite
            Gesso.Inference._all_finite(dst.storage) || throw(
                gesso_error(
                    ERR_NUMERICAL_INSTABILITY,
                    "rmsnorm!: nonfinite normalization denominator",
                ),
            )
        end
        a.enabled && _lava_note_op!(:rmsnorm, time_ns() - t0)
        return dst
    end
    if ndims(xs) == 2 && size(xs, 1) == 1
        kern = _lava_rmsnorm_row_kernel!(KA.get_backend(xs))
        kern(
            dst.storage,
            xs,
            scale.storage,
            Float64(eps),
            Int(d);
            ndrange=_LAVA_RMS_LANES,
            workgroupsize=(_LAVA_RMS_LANES,),
        )
        if check_finite
            Gesso.Inference._all_finite(dst.storage) || throw(
                gesso_error(
                    ERR_NUMERICAL_INSTABILITY,
                    "rmsnorm!: nonfinite normalization denominator",
                ),
            )
        end
        a.enabled && _lava_note_op!(:rmsnorm, time_ns() - t0)
        return dst
    end
    if ndims(xs) == 3 && size(xs, 1) == 1
        nheads = size(xs, 2)
        kern = _lava_rmsnorm_head_kernel!(KA.get_backend(xs))
        kern(
            dst.storage,
            xs,
            scale.storage,
            Float64(eps),
            Int(d);
            ndrange=_LAVA_RMS_LANES * nheads,
            workgroupsize=(_LAVA_RMS_LANES,),
        )
        if check_finite
            Gesso.Inference._all_finite(dst.storage) || throw(
                gesso_error(
                    ERR_NUMERICAL_INSTABILITY,
                    "rmsnorm!: nonfinite normalization denominator",
                ),
            )
        end
        a.enabled && _lava_note_op!(:rmsnorm, time_ns() - t0)
        return dst
    end
    rms = sqrt.(
        _lava_dimreduce(abs2, +, xs, ndims(xs), zero(eltype(xs))) ./ eltype(xs)(d) .+
        native_eps,
    )
    if check_finite
        Gesso.Inference._all_finite(rms) || throw(
            gesso_error(
                ERR_NUMERICAL_INSTABILITY,
                "rmsnorm!: nonfinite normalization denominator",
            ),
        )
    end
    # scale indexes the LAST axis: trailing 1s so it broadcasts on device too
    stail = reshape(scale.storage, (ntuple(_ -> 1, ndims(xs) - 1)..., d))
    dst.storage .= (xs ./ rms) .* stail
    a.enabled && _lava_note_op!(:rmsnorm, time_ns() - t0)
    return dst
end

# RoPE: adjacent pairs by default; imported HF policy selects half-split
# law), Q over its head axis and K over its own (GQA-safe, Phase 3 fix).
# Broadcast cannot express the PAIR COUPLING with a single fused statement,
# but strided views over the odd/even feature planes express it exactly:
# rotate by an angle table that depends on (position, feature pair) — never
# on the head — so it broadcasts across heads (GQA for free).
#
# x1/x2 are views into the SAME array; both outputs read the ORIGINAL
# values, so the second result is staged in a temporary before either view
# is written. Angles are computed in F32 (the declared device math, §LXXXI;
# the F64 CPU oracle differs by ~1e-7 relative here, far inside atol=1e-3).
# On-device RoPE: one (seq, head) thread, angles from theta like
# `_cuda_rope_kernel!`. Scaled `inv_freq` policies keep the host table.
# `rd` is the rotary width: only the first rd features rotate, and the rest
# pass through unchanged, as in `_cpu_rope_storage!`. rd == d is the full-head
# case and reproduces the previous kernels exactly.
@kernel cpu=false function _lava_rope_kernel!(
    x,
    positions,
    theta,
    interleaved::Bool,
    rd::Int,
)
    idx = @index(Global, Cartesian)
    t = idx[1]
    h = idx[2]
    seq, nheads, _ = size(x)
    (t > seq || h > nheads) && return
    m = Float32(positions[t])
    half = rd ÷ 2
    for i in 0:(half-1)
        θv = m * (theta ^ (-2 * i / rd))
        c = cos(θv)
        s = sin(θv)
        a = interleaved ? (2 * i + 1) : (i + 1)
        b = interleaved ? (2 * i + 2) : (i + 1 + half)
        x1 = x[t, h, a]
        x2 = x[t, h, b]
        x[t, h, a] = x1 * c - x2 * s
        x[t, h, b] = x1 * s + x2 * c
    end
end

# Decode seq=1: position is a kernel scalar so we do not allocate a 4-byte
# device buffer 30 times per token (arm 5c: that upload ate the kernel win).
@kernel cpu=false function _lava_rope_decode_kernel!(
    x,
    pos::Int32,
    theta,
    interleaved::Bool,
    rd::Int,
)
    h = @index(Global)
    _, nheads, _ = size(x)
    h > nheads && return
    m = Float32(pos)
    half = rd ÷ 2
    for i in 0:(half-1)
        θv = m * (theta ^ (-2 * i / rd))
        c = cos(θv)
        s = sin(θv)
        a = interleaved ? (2 * i + 1) : (i + 1)
        b = interleaved ? (2 * i + 2) : (i + 1 + half)
        x1 = x[1, h, a]
        x2 = x[1, h, b]
        x[1, h, a] = x1 * c - x2 * s
        x[1, h, b] = x1 * s + x2 * c
    end
end

include("lava_rope_reference.jl")
include("lava_softmax_reference.jl")

function _lava_rope!(
    q,
    k,
    positions;
    theta=10000.0,
    inv_freq=nothing,
    interleaved=true,
    rotary_dim=0,
)
    a = _LAVA_DECODE_AUDIT
    t0 = a.enabled ? time_ns() : UInt64(0)
    size(q.storage, 3) == size(k.storage, 3) ||
        throw(gesso_error(ERR_INVALID_PLAN, "rope!: q d_head ≠ k d_head"; op=:rope!))
    Gesso._validate_rope_inputs(q, k, positions, theta, inv_freq, rotary_dim)
    tθ = Float64(theta)
    d = size(q.storage, 3)
    rd = rotary_dim == 0 ? d : Int(rotary_dim)
    if inv_freq !== nothing &&
       eltype(inv_freq) === Float64 &&
       eltype(q.storage) === Float32 &&
       eltype(k.storage) === Float32
        _lava_rope_reference!(q.storage, k.storage, positions, inv_freq, rd, interleaved)
        a.enabled && _lava_note_op!(:rope, time_ns() - t0)
        return q
    end
    if inv_freq === nothing && length(positions) == 1 && size(q.storage, 1) == 1
        pos = Int32(positions[1])
        for x in (q.storage, k.storage)
            nheads = size(x, 2)
            kern = _lava_rope_decode_kernel!(KA.get_backend(x))
            kern(x, pos, tθ, interleaved, rd; ndrange=nheads, workgroupsize=_LAVA_WG1)
        end
        a.enabled && _lava_note_op!(:rope, time_ns() - t0)
        return q
    end
    if inv_freq === nothing
        pos = Lava.LavaArray{Int32}(Int32.(positions))
        for x in (q.storage, k.storage)
            seq, nheads, _ = size(x)
            kern = _lava_rope_kernel!(KA.get_backend(x))
            kern(
                x,
                pos,
                tθ,
                interleaved,
                rd;
                ndrange=(seq, nheads),
                workgroupsize=_LAVA_WG2,
            )
        end
        a.enabled && _lava_note_op!(:rope, time_ns() - t0)
        return q
    end
    if length(positions) == 1 && size(q.storage, 1) == 1
        row = Int32(Int(positions[1]) + 1)
        cs, sn = _lava_rope_table(Float32.(inv_freq), rd, Int(row))
        for x in (q.storage, k.storage)
            nheads = size(x, 2)
            kern = _lava_rope_table_kernel!(KA.get_backend(x))
            kern(x, cs, sn, row, interleaved, rd; ndrange=nheads, workgroupsize=_LAVA_WG1)
        end
        a.enabled && _lava_note_op!(:rope, time_ns() - t0)
        return q
    end
    seq = size(q.storage, 1)
    half = rd ÷ 2
    freq = Float32.(inv_freq)
    # Match the native Float32 phase, then reduce metadata angles accurately.
    # Only derived constants are uploaded; Q/K and their rotations stay GPU.
    phase = reshape(Float32.(positions), seq, 1) .* reshape(freq, 1, half)
    reduced = Float32.(rem.(Float64.(phase), 2π))
    ang = Lava.LavaArray{Float32}(reshape(reduced, seq, 1, half))
    c = cos.(ang)
    s = sin.(ang)
    for x in (q.storage, k.storage)
        x1 = view(x, :, :, interleaved ? (1:2:rd) : (1:half))          # odd features  (2i+1)
        x2 = view(x, :, :, interleaved ? (2:2:rd) : ((half+1):rd))     # even features (2i+2)
        n2 = x1 .* s .+ x2 .* c                                        # staged: reads ORIGINAL x1, x2
        x1 .= x1 .* c .- x2 .* s
        x2 .= n2
    end
    a.enabled && _lava_note_op!(:rope, time_ns() - t0)
    return q
end

# Scaled inv_freq policies on single-token decode. The general path below
# uploads a per-call angle table; decode instead reads one row of a device
# cos/sin table keyed by (rotary width, inv_freq). Rows are built with the
# same F32 phase and F64 reduction as the general path, so both agree to
# rounding. The table grows by doubling, so steady-state decode uploads
# nothing and allocates nothing.
@kernel cpu=false function _lava_rope_table_kernel!(
    x,
    cos_t,
    sin_t,
    row::Int32,
    interleaved::Bool,
    rd::Int,
)
    h = @index(Global)
    _, nheads, _ = size(x)
    h > nheads && return
    half = rd ÷ 2
    for i in 1:half
        c = cos_t[row, i]
        s = sin_t[row, i]
        a = interleaved ? (2 * i - 1) : i
        b = interleaved ? (2 * i) : (i + half)
        x1 = x[1, h, a]
        x2 = x[1, h, b]
        x[1, h, a] = x1 * c - x2 * s
        x[1, h, b] = x1 * s + x2 * c
    end
end

const _LAVA_ROPE_TABLES = Dict{Tuple{Int, Vector{Float32}}, Any}()

function _lava_rope_table(freq::Vector{Float32}, rd::Int, row::Int)
    key = (rd, freq)
    ent = get(_LAVA_ROPE_TABLES, key, nothing)
    if ent === nothing || ent.cap < row
        cap = max(row, ent === nothing ? 256 : 2 * ent.cap)
        half = length(freq)
        cosm = Matrix{Float32}(undef, cap, half)
        sinm = Matrix{Float32}(undef, cap, half)
        for p in 0:(cap-1), i in 1:half
            phase = Float32(p) * freq[i]
            r = Float32(rem(Float64(phase), 2π))
            cosm[p+1, i] = cos(r)
            sinm[p+1, i] = sin(r)
        end
        if ent !== nothing
            Lava.unsafe_free!(ent.cos)
            Lava.unsafe_free!(ent.sin)
        end
        ent =
            (cap=cap, cos=Lava.LavaArray{Float32}(cosm), sin=Lava.LavaArray{Float32}(sinm))
        _LAVA_ROPE_TABLES[key] = ent
    end
    return ent.cos, ent.sin
end

# Causal softmax over (L, K) score rows, rows aligned to the LAST K keys
# (key offset = K − L; prefill L==K masks the upper triangle, a decode row
# attends to everything) — same contract as the CPU kernel, §LXXV.
# max-subtract for stability; exp(−Inf) = 0 makes the mask implicit in the
# exponential; every row has at least one unmasked key (its own), so the
# denominator is never zero.
# One thread per query row. Mask, max, exp, sum, write dst — CUDA's
# `_cuda_softmax_kernel!` contract, on Lava storage. Decode (L=1) is the
# measured 62% wall; the kernel also covers prefill L>1.
@kernel cpu=false function _lava_softmax_row_kernel!(dst, scores, L::Int, K::Int)
    i = @index(Global)
    i > L && return
    offset = K - L
    j0 = offset + i
    row_max = Float32(-Inf)
    for j in 1:K
        v = j > j0 ? Float32(-Inf) : scores[i, j]
        row_max = ifelse(v > row_max, v, row_max)
    end
    acc = Float32(0)
    for j in 1:K
        v = j > j0 ? Float32(-Inf) : scores[i, j]
        e = exp(v - row_max)
        scores[i, j] = e
        acc += e
    end
    inv = acc == Float32(0) ? Float32(0) : (Float32(1) / acc)
    for j in 1:K
        p = scores[i, j] * inv
        scores[i, j] = p
        dst[i, j] = p
    end
end

function _lava_softmax_fused!(dst, scores)
    s = scores.storage
    d = dst.storage
    L, K = size(s)
    L == 0 && return dst
    kern = _lava_softmax_row_kernel!(KA.get_backend(s))
    kern(d, s, Int(L), Int(K); ndrange=L, workgroupsize=_LAVA_WG1)
    return dst
end

const _LAVA_SOFTMAX_BAD_FLAG_LOCK = ReentrantLock()
const _LAVA_SOFTMAX_BAD_FLAG = Ref{Union{Nothing, Lava.LavaArray{UInt32, 1}}}(nothing)
const _LAVA_SOFTMAX_BAD_HOST = UInt32[0]

function _lava_softmax_bad_flag()::Lava.LavaArray{UInt32, 1}
    return lock(_LAVA_SOFTMAX_BAD_FLAG_LOCK) do
        ctx = Lava.vk_context()
        cur = _LAVA_SOFTMAX_BAD_FLAG[]
        if cur === nothing || cur.buf.freed || cur.buf[].ctx !== ctx
            cur = Lava.LavaArray{UInt32, 1}(undef, 1)
            _LAVA_SOFTMAX_BAD_FLAG[] = cur
        end
        return cur::Lava.LavaArray{UInt32, 1}
    end
end

function _lava_softmax_begin_check!()::Lava.LavaArray{UInt32, 1}
    flag = _lava_softmax_bad_flag()
    fill!(flag, UInt32(0))
    return flag
end

function _lava_softmax_finish_check!(flag::Lava.LavaArray{UInt32, 1})
    _LAVA_SOFTMAX_BAD_HOST[1] = UInt32(0)
    GC.@preserve _LAVA_SOFTMAX_BAD_HOST Lava.copy_buffer!(
        :download,
        flag.buf[],
        Ptr{UInt8}(pointer(_LAVA_SOFTMAX_BAD_HOST)),
        sizeof(UInt32);
        offset=flag.offset,
    )
    _LAVA_SOFTMAX_BAD_HOST[1] == UInt32(0) || throw(
        gesso_error(ERR_NUMERICAL_INSTABILITY, "softmax!: no finite unmasked maximum"),
    )
    return nothing
end

# Non-mutating fused causal softmax + IEEE exponent-bit finiteness guard (does not overwrite `scores`;
# avoids Lava's broken floating `isfinite` predicate and allows `-Inf32` sliding-window entries as long
# as each row retains a finite unmasked maximum and non-zero finite sum).
@kernel cpu=false function _lava_softmax_row_checked_kernel!(dst, scores, bad_flag, L::Int, K::Int)
    i = @index(Global)
    i > L && return
    offset = K - L
    j0 = offset + i
    row_max = Float32(-Inf)
    bad = UInt32(0)
    for j in 1:K
        if j <= j0
            v = Float32(scores[i, j])
            u = reinterpret(UInt32, v)
            # Flag NaN or +Inf individually; -Inf32 (0xff800000) is valid from window masking unless whole row is -Inf32.
            if u != 0xff800000 && (u & 0x7f800000) == 0x7f800000
                bad = UInt32(1)
            end
            row_max = ifelse(v > row_max, v, row_max)
        end
    end
    if (reinterpret(UInt32, row_max) & 0x7f800000) == 0x7f800000
        bad = UInt32(1)
    end
    acc = Float32(0)
    for j in 1:K
        v = j > j0 ? Float32(-Inf) : Float32(scores[i, j])
        e = exp(v - row_max)
        dst[i, j] = e
        acc += e
    end
    if (reinterpret(UInt32, acc) & 0x7f800000) == 0x7f800000 || acc <= Float32(0)
        bad = UInt32(1)
    end
    if bad != UInt32(0)
        bad_flag[1] = UInt32(1)
    end
    inv = acc == Float32(0) ? Float32(0) : (Float32(1) / acc)
    for j in 1:K
        dst[i, j] = dst[i, j] * inv
    end
end

function _lava_softmax!(dst, scores; check_finite=true, sync_flag::Bool=true)
    a = _LAVA_DECODE_AUDIT
    t0 = a.enabled ? time_ns() : UInt64(0)
    if !check_finite
        _lava_softmax_fused!(dst, scores)
        a.enabled && _lava_note_op!(:softmax, time_ns() - t0)
        return dst
    end
    s = scores.storage
    d = dst.storage
    L, K = size(s)
    if L > 0
        flag = sync_flag ? _lava_softmax_begin_check!() : _lava_softmax_bad_flag()
        kern = _lava_softmax_row_checked_kernel!(KA.get_backend(s))
        kern(d, s, flag, Int(L), Int(K); ndrange=L, workgroupsize=_LAVA_WG1)
        sync_flag && _lava_softmax_finish_check!(flag)
    end
    a.enabled && _lava_note_op!(:softmax, time_ns() - t0)
    return dst
end

function _lava_swiglu!(dst, gate, up)
    a = _LAVA_DECODE_AUDIT
    t0 = a.enabled ? time_ns() : UInt64(0)
    g = gate.storage
    dst.storage .= (g ./ (1.0f0 .+ exp.(-g))) .* up.storage
    a.enabled && _lava_note_op!(:swiglu, time_ns() - t0)
    return dst
end

# Exact (erf) GELU in Float32 for the device. gelu(x) = 0.5 x (1 + erf(x/√2)).
# The erf is SpecialFunctions' Float32 Remez fit: a short polynomial on
# [0, 0.5], and erfc polynomials on [0.5, 1.25), [1.25, 2.5), [2.5, 5), which
# approximate erfc directly so the left tail (1 + erf(z) = erfc(-z)) is not a
# cancellation. Scalar Horner with muladd: device code cannot call a
# constant-tuple evalpoly. Measured against the Float64 CPU GELU on a grid:
# 3.8e-7 absolute, and the GEGLU stays within 1e-5 relative for |up| <= 100.
@inline function _lava_gelu_erf32(x::Float32)
    z = x * 0.70710678118654752f0
    t = abs(z)
    if t < 0.5f0
        s = z * z
        p = muladd(s, -0.0008394848f0, 0.005218856f0)
        p = muladd(s, p, -0.026865287f0)
        p = muladd(s, p, 0.11283784f0)
        p = muladd(s, p, -0.37612638f0)
        p = muladd(s, p, 0.12837917f0)
        one_plus = 1.0f0 + muladd(z, p, z)
    else
        if t < 1.25f0
            u = t - 0.5f0
            q = -0.0003758171f0
            q = muladd(u, q, 0.00073027064f0)
            q = muladd(u, q, 0.003422347f0)
            q = muladd(u, q, -0.011067663f0)
            q = muladd(u, q, -0.0048868246f0)
            q = muladd(u, q, 0.04987047f0)
            q = muladd(u, q, -0.007286422f0)
            q = muladd(u, q, -0.18308467f0)
            q = muladd(u, q, 0.14646415f0)
            q = muladd(u, q, 0.4393913f0)
            q = muladd(u, q, -0.8787826f0)
            ec = muladd(u, q, 0.47950011f0)
        elseif t < 2.5f0
            u = t - 1.25f0
            p = 7.4290696f-6
            p = muladd(p, u, -7.185403f-5)
            p = muladd(p, u, 0.00035109207f0)
            p = muladd(p, u, -0.0012127459f0)
            p = muladd(p, u, 0.0034827239f0)
            p = muladd(p, u, -0.0090524733f0)
            p = muladd(p, u, 0.022003610f0)
            p = muladd(p, u, -0.050217031f0)
            p = muladd(p, u, 0.10679546f0)
            p = muladd(p, u, -0.20882187f0)
            p = muladd(p, u, 0.36782292f0)
            ec = exp(-t * t) * p
        elseif t < 5.0f0
            u = t - 2.5f0
            p = 2.4104783f-9
            p = muladd(p, u, -4.8156740f-8)
            p = muladd(p, u, 4.6148624f-7)
            p = muladd(p, u, -2.8993439f-6)
            p = muladd(p, u, 1.3911895f-5)
            p = muladd(p, u, -5.6550075f-5)
            p = muladd(p, u, 0.00020915569f0)
            p = muladd(p, u, -0.00073255685f0)
            p = muladd(p, u, 0.0024666584f0)
            p = muladd(p, u, -0.0080014843f0)
            p = muladd(p, u, 0.024937987f0)
            p = muladd(p, u, -0.074347346f0)
            p = muladd(p, u, 0.21080636f0)
            ec = exp(-t * t) * p
        else
            ec = 0.0f0
        end
        one_plus = z < 0.0f0 ? ec : 2.0f0 - ec
    end
    return 0.5f0 * x * one_plus
end

@kernel cpu=false function _lava_geglu_kernel!(dst, gate, up)
    i = @index(Global, Linear)
    if i <= length(dst)
        dst[i] = _lava_gelu_erf32(gate[i]) * up[i]
    end
end

# GEGLU FFN activation on the device: act = gelu(gate) .* up.
function Gesso.Inference._geglu!(::LavaBackend, act, gate, up)
    _lava_device_storage!(:geglu!, act)
    _lava_device_storage!(:geglu!, gate)
    _lava_device_storage!(:geglu!, up)
    d = act.storage
    n = length(d)
    n == 0 && return act
    kern = _lava_geglu_kernel!(KA.get_backend(d))
    kern(d, gate.storage, up.storage; ndrange=n, workgroupsize=_LAVA_WG1)
    return act
end

function _lava_matmul!(dst, x, w)
    a = _LAVA_DECODE_AUDIT
    t0 = a.enabled ? time_ns() : UInt64(0)
    if w.storage isa LavaDenseQuant
        _lq_matmul!(dst.storage, x.storage, w.storage)
        a.enabled && _lava_note_op!(:matmul, time_ns() - t0)
        return dst
    end
    T = eltype(dst.storage)
    mul!(dst.storage, x.storage, transpose(w.storage), one(T), zero(T))
    a.enabled && _lava_note_op!(:matmul, time_ns() - t0)
    return dst
end

# --- dispatch surface: LavaBackend × families × workload ------------------------

function embedding_lookup!(
    ::LavaBackend,
    dst::Activation,
    table::EmbeddingTable,
    tokens::AbstractVector{Int},
    workload::Gesso.PrefillWorkload,
)
    return _lava_embed_dispatch!(dst, table, tokens, workload)
end

function embedding_lookup!(
    ::LavaBackend,
    dst::Activation,
    table::EmbeddingTable,
    tokens::AbstractVector{Int},
    workload::Gesso.DecodeWorkload,
)
    return _lava_embed_dispatch!(dst, table, tokens, workload)
end

function rmsnorm!(
    ::LavaBackend,
    dst::Activation,
    x::Activation,
    scale::FrozenParameter,
    workload::Gesso.PrefillWorkload;
    eps::Real=1e-6,
)
    _lava_device_storage!(:rmsnorm!, dst)
    _lava_device_storage!(:rmsnorm!, x)
    r = _lava_rmsnorm!(dst, x, scale; eps)
    _lava_after_op!(workload)
    return r
end

function rmsnorm!(
    ::LavaBackend,
    dst::Activation,
    x::Activation,
    scale::FrozenParameter,
    workload::Gesso.DecodeWorkload;
    eps::Real=1e-6,
)
    _lava_device_storage!(:rmsnorm!, dst)
    _lava_device_storage!(:rmsnorm!, x)
    r = _lava_rmsnorm!(dst, x, scale; eps, check_finite=false)
    _lava_after_op!(workload)
    return r
end

function rope!(
    ::LavaBackend,
    q::Activation,
    k::Activation,
    positions::AbstractVector{Int},
    workload::Gesso.PrefillWorkload;
    theta::Real=10000.0,
    inv_freq=nothing,
    interleaved::Bool=true,
    rotary_dim::Integer=0,
)
    # Imported default, linear and Llama3 frequency metadata travels with Q/K.
    # Validate and rotate on the requested Lava storage (§LXX: no silent
    # representation change).
    _lava_device_storage!(:rope!, q)
    _lava_device_storage!(:rope!, k)
    r = _lava_rope!(q, k, positions; theta, inv_freq, interleaved, rotary_dim)
    _lava_after_op!(workload)
    return r
end

function rope!(
    ::LavaBackend,
    q::Activation,
    k::Activation,
    positions::AbstractVector{Int},
    workload::Gesso.DecodeWorkload;
    theta::Real=10000.0,
    inv_freq=nothing,
    interleaved::Bool=true,
    rotary_dim::Integer=0,
)
    # Imported default, linear and Llama3 frequency metadata travels with Q/K.
    # Validate and rotate on the requested Lava storage (§LXX: no silent
    # representation change).
    _lava_device_storage!(:rope!, q)
    _lava_device_storage!(:rope!, k)
    r = _lava_rope!(q, k, positions; theta, inv_freq, interleaved, rotary_dim)
    _lava_after_op!(workload)
    return r
end

function matmul!(
    ::LavaBackend,
    dst::Activation,
    x::Activation,
    w::ProjectionWeight,
    workload::Gesso.PrefillWorkload,
)
    _lava_device_storage!(:matmul!, dst)
    _lava_device_storage!(:matmul!, x)
    r = _lava_matmul!(dst, x, w)
    _lava_after_op!(workload)
    return r
end

function matmul!(
    ::LavaBackend,
    dst::Activation,
    x::Activation,
    w::ProjectionWeight,
    workload::Gesso.DecodeWorkload,
)
    _lava_device_storage!(:matmul!, dst)
    _lava_device_storage!(:matmul!, x)
    r = _lava_matmul!(dst, x, w)
    _lava_after_op!(workload)
    return r
end

# tied head (§LXXV): the embedding table IS the lm_head — same function,
# no second vocabulary, no second table
function matmul!(
    ::LavaBackend,
    dst::Activation,
    x::Activation,
    w::EmbeddingTable,
    workload::Gesso.PrefillWorkload,
)
    _lava_device_storage!(:matmul!, dst)
    _lava_device_storage!(:matmul!, x)
    r = _lava_matmul!(dst, x, w)
    _lava_after_op!(workload)
    return r
end

function matmul!(
    ::LavaBackend,
    dst::Activation,
    x::Activation,
    w::EmbeddingTable,
    workload::Gesso.DecodeWorkload,
)
    _lava_device_storage!(:matmul!, dst)
    _lava_device_storage!(:matmul!, x)
    r = _lava_matmul!(dst, x, w)
    _lava_after_op!(workload)
    return r
end

function softmax!(
    ::LavaBackend,
    dst::TemporaryWorkspace,
    scores::TemporaryWorkspace,
    workload::Gesso.PrefillWorkload,
)
    _lava_device_storage!(:softmax!, dst)
    _lava_device_storage!(:softmax!, scores)
    r = _lava_softmax!(dst, scores)
    _lava_after_op!(workload)
    return r
end

function softmax!(
    ::LavaBackend,
    dst::TemporaryWorkspace,
    scores::TemporaryWorkspace,
    workload::Gesso.DecodeWorkload,
)
    _lava_device_storage!(:softmax!, dst)
    _lava_device_storage!(:softmax!, scores)
    r = _lava_softmax!(dst, scores; check_finite=false)
    _lava_after_op!(workload)
    return r
end

function swiglu!(
    ::LavaBackend,
    dst::Activation,
    gate::Activation,
    up::Activation,
    workload::Gesso.PrefillWorkload,
)
    _lava_device_storage!(:swiglu!, dst)
    _lava_device_storage!(:swiglu!, gate)
    _lava_device_storage!(:swiglu!, up)
    r = _lava_swiglu!(dst, gate, up)
    _lava_after_op!(workload)
    return r
end

function swiglu!(
    ::LavaBackend,
    dst::Activation,
    gate::Activation,
    up::Activation,
    workload::Gesso.DecodeWorkload,
)
    _lava_device_storage!(:swiglu!, dst)
    _lava_device_storage!(:swiglu!, gate)
    _lava_device_storage!(:swiglu!, up)
    r = _lava_swiglu!(dst, gate, up)
    _lava_after_op!(workload)
    return r
end

# --- 10F storage seams: LavaArray methods (CUDA already had these) ------------
# Generic AbstractArray bodies in Inference.jl still serve CPU. These
# replace per-head broadcasts and copied slices on Lava decode.

@kernel cpu=false function _lava_split_kernel!(dst, src, d_head::Int)
    idx = @index(Global, Cartesian)
    r = idx[1]
    h = idx[2]
    (r > size(dst, 1) || h > size(dst, 2)) && return
    coloff = (h - 1) * d_head
    for f in 1:d_head
        dst[r, h, f] = src[r, coloff+f]
    end
end

function _split_heads!(dst::Lava.LavaArray, src::Lava.LavaArray, n_heads, d_head)
    rows = size(dst, 1)
    rows == 0 && return dst
    kern = _lava_split_kernel!(KA.get_backend(dst))
    kern(dst, src, Int(d_head); ndrange=(rows, Int(n_heads)), workgroupsize=_LAVA_WG2)
    return dst
end

@kernel cpu=false function _lava_merge_kernel!(dst, src, d_head::Int)
    idx = @index(Global, Cartesian)
    r = idx[1]
    h = idx[2]
    (r > size(dst, 1) || h > size(dst, 2)) && return
    coloff = (h - 1) * d_head
    for f in 1:d_head
        dst[r, coloff+f] = src[r, h, f]
    end
end

function _merge_heads!(dst::Lava.LavaArray, src::Lava.LavaArray, n_heads, d_head)
    rows = size(dst, 1)
    rows == 0 && return dst
    kern = _lava_merge_kernel!(KA.get_backend(dst))
    kern(dst, src, Int(d_head); ndrange=(rows, Int(n_heads)), workgroupsize=_LAVA_WG2)
    return dst
end

@kernel cpu=false function _lava_repeat_kernel!(dst, src, group::Int, K::Int)
    idx = @index(Global, Cartesian)
    r = idx[1]
    sh = idx[2]
    (r > K || sh > size(src, 2)) && return
    Dh = size(dst, 3)
    for g in 1:group, f in 1:Dh
        dst[r, (sh-1)*group+g, f] = src[r, sh, f]
    end
end

function _repeat_heads!(dst::Lava.LavaArray, src::Lava.LavaArray, group::Int, K::Int)
    group == 1 && return dst
    K == 0 && return dst
    nkv = size(src, 2)
    kern = _lava_repeat_kernel!(KA.get_backend(dst))
    kern(dst, src, group, K; ndrange=(K, nkv), workgroupsize=_LAVA_WG2)
    return dst
end

@kernel cpu=false function _lava_add_kernel!(dst, src, n::Int)
    i = @index(Global)
    i > n && return
    dst[i] += src[i]
end

function _add_storage!(dst::Lava.LavaArray, src::Lava.LavaArray)
    n = length(dst)
    n == 0 && return dst
    kern = _lava_add_kernel!(KA.get_backend(dst))
    kern(dst, src, n; ndrange=n, workgroupsize=_LAVA_WG1)
    return dst
end

# Per-head attention without copied slices. Decode L=1 is (K, Dh) · q.
@kernel cpu=false function _lava_attn_scores_kernel!(
    sc,
    q,
    k,
    hh,
    scale,
    L::Int,
    K::Int,
    Dh::Int,
)
    idx = @index(Global, Cartesian)
    t = idx[1]
    j = idx[2]
    (t > L || j > K) && return
    acc = Float32(0)
    for d in 1:Dh
        acc += q[t, hh, d] * k[j, hh, d]
    end
    sc[t, j] = acc * scale
end

function _attention_scores_device!(
    ::LavaBackend,
    sc,
    q::AbstractArray,
    k::AbstractArray,
    hh,
    d_head,
    K,
)
    L = size(q, 1)
    L == 0 && return sc
    scale = Float32(1 / sqrt(d_head))
    kern = _lava_attn_scores_kernel!(KA.get_backend(q))
    kern(
        sc,
        q,
        k,
        Int(hh),
        scale,
        Int(L),
        Int(K),
        Int(d_head);
        ndrange=(L, K),
        workgroupsize=_LAVA_WG2,
    )
    return sc
end

@kernel cpu=false function _lava_attn_values_kernel!(
    attn,
    probs,
    v,
    hh,
    L::Int,
    K::Int,
    Dh::Int,
)
    idx = @index(Global, Cartesian)
    t = idx[1]
    d = idx[2]
    (t > L || d > Dh) && return
    acc = Float32(0)
    for j in 1:K
        acc += probs[t, j] * v[j, hh, d]
    end
    attn[t, hh, d] = acc
end

function _attention_values_device!(
    ::LavaBackend,
    attn::AbstractArray,
    probs,
    v::AbstractArray,
    hh,
    K,
)
    L = size(attn, 1)
    Dh = size(attn, 3)
    L == 0 && return attn
    kern = _lava_attn_values_kernel!(KA.get_backend(attn))
    kern(
        attn,
        probs,
        v,
        Int(hh),
        Int(L),
        Int(K),
        Int(Dh);
        ndrange=(L, Dh),
        workgroupsize=_LAVA_WG2,
    )
    return attn
end

# Decode L=1: one scores kernel, one softmax, one values kernel per layer.
# Each score row is a full key prefix (no causal offset — K already is the
# filled cache). Prefill keeps the per-head loop in `_attention_heads!`.
@kernel cpu=false function _lava_attn_scores_batched_kernel!(
    sc,
    q,
    k,
    scale,
    H::Int,
    K::Int,
    Dh::Int,
)
    idx = @index(Global, Cartesian)
    h = idx[1]
    j = idx[2]
    (h > H || j > K) && return
    acc = Float32(0)
    for d in 1:Dh
        acc += q[1, h, d] * k[j, h, d]
    end
    sc[h, j] = acc * scale
end

@kernel cpu=false function _lava_softmax_heads_kernel!(dst, scores, H::Int, K::Int)
    h = @index(Global)
    h > H && return
    row_max = Float32(-Inf)
    for j in 1:K
        v = scores[h, j]
        row_max = ifelse(v > row_max, v, row_max)
    end
    acc = Float32(0)
    for j in 1:K
        e = exp(scores[h, j] - row_max)
        scores[h, j] = e
        acc += e
    end
    inv = acc == Float32(0) ? Float32(0) : (Float32(1) / acc)
    for j in 1:K
        p = scores[h, j] * inv
        scores[h, j] = p
        dst[h, j] = p
    end
end

@kernel cpu=false function _lava_attn_values_batched_kernel!(
    attn,
    probs,
    v,
    H::Int,
    K::Int,
    Dh::Int,
)
    idx = @index(Global, Cartesian)
    h = idx[1]
    d = idx[2]
    (h > H || d > Dh) && return
    acc = Float32(0)
    for j in 1:K
        acc += probs[h, j] * v[j, h, d]
    end
    attn[1, h, d] = acc
end

# Sliding-window mask on device, the same rule as `_window_mask!`: query row i
# sits at key K - L + i and key j is masked when (K - L + i) - j >= window.
@kernel cpu=false function _lava_window_mask_kernel!(sc, L::Int, K::Int, window::Int, neg)
    idx = @index(Global, Cartesian)
    i = idx[1]
    j = idx[2]
    (i > L || j > K) && return
    if (K - L + i) - j >= window
        sc[i, j] = neg
    end
end

function _lava_window_mask!(sc, L::Int, K::Int, window::Int)
    L == 0 && return sc
    kern = _lava_window_mask_kernel!(KA.get_backend(sc))
    kern(sc, Int(L), Int(K), Int(window), eltype(sc)(-Inf); ndrange=(L, K), workgroupsize=_LAVA_WG2)
    return sc
end

function _attention_heads!(
    ::LavaBackend,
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
)
    sc, probs = scores.storage, scores_out.storage
    # The batched decode kernel is full-causal: a window that masks keys
    # takes the per-head path below.
    if L == 1 && (window == 0 || K <= window) && ndims(sc) == 2 && size(sc, 1) == n_heads && size(sc, 2) == K
        a = _LAVA_DECODE_AUDIT
        t0 = a.enabled ? time_ns() : UInt64(0)
        scale = Float32(1 / sqrt(d_head))
        backend = KA.get_backend(q)
        kern_s = _lava_attn_scores_batched_kernel!(backend)
        kern_s(
            sc,
            q,
            k,
            scale,
            n_heads,
            Int(K),
            Int(d_head);
            ndrange=(n_heads, K),
            workgroupsize=_LAVA_WG2,
        )
        kern_m = _lava_softmax_heads_kernel!(backend)
        kern_m(probs, sc, n_heads, Int(K); ndrange=n_heads, workgroupsize=_LAVA_WG1)
        kern_v = _lava_attn_values_batched_kernel!(backend)
        kern_v(
            attn,
            probs,
            v,
            n_heads,
            Int(K),
            Int(d_head);
            ndrange=(n_heads, d_head),
            workgroupsize=_LAVA_WG2,
        )
        if a.enabled
            _lava_note_op!(:softmax, time_ns() - t0)
        end
        return attn
    end
    check_finite = workload isa Gesso.PrefillWorkload
    bad_flag = check_finite ? _lava_softmax_begin_check!() : nothing
    for hh in 1:n_heads
        _attention_scores_device!(LavaBackend(), sc, q, k, hh, d_head, K)
        window > 0 && _lava_window_mask!(sc, L, K, window)
        if check_finite
            _lava_device_storage!(:softmax!, scores_out)
            _lava_device_storage!(:softmax!, scores)
            _lava_softmax!(scores_out, scores; check_finite=true, sync_flag=false)
            _lava_after_op!(workload)
        else
            softmax!(LavaBackend(), scores_out, scores, workload)
        end
        _attention_values_device!(LavaBackend(), attn, probs, v, hh, K)
    end
    bad_flag !== nothing && _lava_softmax_finish_check!(bad_flag)
    return attn
end

# quantize! / dequantize!: NO Lava method — the generic decline still fires
# (their math is a Representation-phase concern, §LXXXI).

# --- explicit transfer (§LXXXI: "the interpreter does not copy") ---------------

const _LAVA_PREFILL_TILE_BYTES = Int64(16) << 20   # attention tile, as on CUDA

# The attention tile one prefill pass allocates. Gemma 4 runs its own attention,
# whose score tile is up to 16x the CUDA-sized one.
function _lava_attention_tile_bytes(tensors, geo, ctx::Int, rows::Int)
    blocks = tensors isa NamedTuple && haskey(tensors, :blocks) ? tensors.blocks : ()
    any(bt -> haskey(bt, :gemma4_layer), blocks) || return _LAVA_PREFILL_TILE_BYTES
    return max(_LAVA_PREFILL_TILE_BYTES, _g4l_score_tile_bytes(geo.spec.n_heads, ctx, rows))
end

# Bytes Lava keeps beside the weights for a `ctx`-row cache in `fmt`: the KV,
# one prefill pass, the hot-pool floor, the driver's share and slack. Lava has
# no pass-size override, so the pass is the chunk.
function _lava_reserve(tensors, ctx::Integer, fmt::Symbol)
    G = Gesso.Inference
    geo = G._gpu_geometry(tensors)
    ctx = Int(ctx)
    rows = G._gpu_budget_pass_rows(ctx)
    floor = Int64(_lhot_env_int("GESSO_GPU_RESERVE_MIB", _LHOT_RESERVE_MIB)) << 20
    return G._gpu_reserve(;
        kv_per_token=G._gpu_kv_per_token(geo, :lava, ctx; fmt),
        ctx,
        prefill=geo.spec === nothing ? 0 :
            G._gpu_prefill_row_bytes(geo) * rows + _lava_attention_tile_bytes(tensors, geo, ctx, rows),
        floor,
        blas=0,
        driver=Int64(_LAVA_DRIVER_RESERVE_MIB) << 20,
    )
end

# Free device-local bytes less the reserve for the budget context, and the free
# bytes it started from (nothing when GESSO_GPU_BUDGET_MIB sets the budget).
function _lava_weight_budget(tensors)
    G = Gesso.Inference
    ctx = G._gpu_budget_ctx()
    fmt = G._kv_format(G._kv_default_format(:lava, G._gpu_geometry(tensors).head_dim, ctx))
    free = haskey(ENV, "GESSO_GPU_BUDGET_MIB") ? nothing : _lava_device_free_bytes()
    return G._gpu_budget_resolve(:lava, free, _lava_reserve(tensors, ctx, fmt)), free
end

# What a default KV format is checked against, per uploaded model: the device
# bytes free before the upload and the bytes the weights took. Keyed on the
# device block vector, which every generation over that upload passes back; the
# entry holds it weakly and checks identity, since an objectid can be reused.
const _LAVA_KV_FIT = Dict{UInt,Any}()
const _LAVA_KV_FIT_LOCK = ReentrantLock()

function _lava_kv_fit(tensors)
    tensors isa NamedTuple && haskey(tensors, :blocks) || return nothing
    fit = lock(() -> get(_LAVA_KV_FIT, objectid(tensors.blocks), nothing), _LAVA_KV_FIT_LOCK)
    return fit !== nothing && fit.blocks.value === tensors.blocks ? fit : nothing
end

# Lava's default is f32 KV from 512 rows. When an f32 cache of `ctx` rows does
# not fit beside the weights this upload holds, the default steps down to f16,
# then q8, and warns once per model and format: without it the cache allocation
# runs the device out of memory. An explicit GESSO_KV_FORMAT is used as given.
function _lava_kv_fit_format(fit, tensors, ctx::Integer, fmt::Symbol)
    fmt === :f32 || return fmt
    fits(f) = fit.weights + _lava_reserve(tensors, ctx, f).total <= fit.free
    fits(:f32) && return :f32
    pick = fits(:f16) ? :f16 : :q8
    if !(pick in fit.warned)
        push!(fit.warned, pick)
        mib(x) = div(Int64(x), Int64(1) << 20)
        @warn "lava: an f32 KV cache does not fit beside the weights; using $pick (set GESSO_KV_FORMAT to choose)" ctx weights_mib =
            mib(fit.weights) free_mib = mib(fit.free) f32_reserve_mib = mib(_lava_reserve(tensors, ctx, :f32).total)
    end
    return pick
end

function Gesso.Inference._kv_auto_format(::LavaBackend, tensors, d_head::Int, ctx::Integer)
    fmt = Gesso.Inference._kv_default_format(:lava, d_head, ctx)
    haskey(ENV, "GESSO_KV_FORMAT") && return fmt
    fit = _lava_kv_fit(tensors)
    fit === nothing && return fmt
    return lock(() -> _lava_kv_fit_format(fit, tensors, ctx, fmt), _LAVA_KV_FIT_LOCK)
end

# Lava uploads through one pinned staging buffer per queue that grows to the
# largest transfer and is never freed, after copying the source into a new byte
# vector. One whole-weight upload, such as a 3 GB F32 lm_head, leaves 4 GiB of
# pinned host memory for the life of the process. Chunks cap both at 64 MiB.
const _LAVA_UPLOAD_CHUNK_BYTES = 64 << 20

function _lava_upload(::Type{T}, host::AbstractArray) where {T}
    src = host isa Array{T} ? host : Array{T}(host)
    dst = Lava.LavaArray{T}(undef, size(src))
    nbytes = length(src) * sizeof(T)
    GC.@preserve src dst for off in 0:_LAVA_UPLOAD_CHUNK_BYTES:nbytes-1
        Lava.copy_buffer!(:upload, dst.buf[], Ptr{UInt8}(pointer(src)) + off,
                          min(_LAVA_UPLOAD_CHUNK_BYTES, nbytes - off); offset=dst.offset + off)
    end
    _lava_trim_above_weights!()
    return dst
end

# Lava trims its pool once more than `trim_threshold` bytes are live, at most every
# 5 s, and a trim that finds an empty block drains the queue and runs a full GC.
# The 1 GiB default treats the live set as scratch, but resident weights alone
# exceed it, so every run trimmed on that clock; with an 11 GB host heap the full
# GCs took 43% of a Gemma4 prefill. The threshold now sits 1 GiB above the weights.
function _lava_trim_above_weights!()
    p = Lava.pool(Lava.vk_context())
    p.trim_threshold = max(p.trim_threshold, p.live_bytes[] + (1 << 30))
    return nothing
end

"""
    to_device(::LavaBackend, tensors) -> tensors'

Copy `Array` storage to `LavaArray{Float32}` (F64→F32 conversion is part of
the lowering) and return a new named tuple of the same shape — `embedding`,
`blocks`, `lm_head`, and `final_rms` when present. NEVER mutates the CPU
tensors. A tied F32 head stays tied on device (`lm_head === embedding`). A tied
quant table that the Lava quant kernels accept is split: the embedding keeps its
host GGUF bytes for row lookup and the head gets a device quant copy
(`GESSO_DISABLE=lava_quant_head` restores the device F32 copy).
"""
function _lava_to_device(tensors)
    # GGUF quant matrices dequantize to F32 here (embedding rows are gathered
    # from F32 storage). Eligible projection weights always stay as GGUF bytes.
    # On CUDA an over-budget weight stays on the host; Lava has no host dense
    # path, so its only alternative is device F32, which is larger than the
    # quant bytes and turned a tight budget into an out-of-memory. The budget
    # now only reports how far the weights eat into the KV reserve.
    budget, free0 = _lava_weight_budget(tensors)
    used = Ref(Int64(0))
    live0 = Lava.gpu_live_bytes()
    _to_f32(s) =
        s isa Lava.LavaArray ? s :
        s isa Gesso.Inference.QuantMatrix ?
        _lava_upload(Float32, Gesso.Inference._quant_host_f32(s)) :
        _lava_upload(Float32, s)
    _to_proj(s) = begin
        if s isa Gesso.Inference.QuantMatrix && _lq_eligible(s)
            used[] += _lq_device_bytes(s)
            return _lq_upload(s)
        end
        return _to_f32(s)
    end
    # tensors in the map carry (shape, storage); blocks are NAMED TUPLES of
    # tensors, so their fields convert field-wise. Memoizing by storage identity
    # ensures looped architectures share physical device tensors across passes
    # without duplicating VRAM.
    seen_st = Dict{Tuple{UInt, Bool}, Any}()
    keep_refs = Any[]
    _conv_t(t; proj::Bool=false) = begin
        hasproperty(t, :storage) || return t         # mixer tags and other metadata
        t.storage === nothing && return t            # unset storage stays unset
        key = (objectid(t.storage), proj)
        cached = get(seen_st, key, nothing)
        cached !== nothing && return cached
        push!(keep_refs, t.storage)
        st =
            proj && t isa Gesso.ProjectionWeight ? _to_proj(t.storage) : _to_f32(t.storage)
        res = typeof(t)(; shape=t.shape, storage=st)
        seen_st[key] = res
        return res
    end
    # Routed expert banks stay on the host (the CUDA moe_host_experts
    # split): a GGUF slab is never dequantized to device F32 here. The host
    # MoE route in lava_hybrid.jl reads these banks in place.
    _host_expert_key(k) = k in (:wexp_gate, :wexp_up, :wexp_gate_up, :wexp_down)
    _host_expert_t(t) =
        hasproperty(t, :storage) && t.storage isa Gesso.Inference.GgufQuantSlice
    _conv_blk(b) = NamedTuple{keys(b)}(
        map(keys(b)) do k
            t = getproperty(b, k)
            _host_expert_key(k) && _host_expert_t(t) ? t : _conv_t(t; proj=true)
        end,
    )
    # An untied GGUF embedding is a row-gather table only: it stays as host
    # quant bytes. A tied quant table is split: lookups gather from the host
    # bytes and the head is a device copy of the same quant bytes. Device F32
    # would be vocab x dim x 4 bytes: 2816 MiB on Gemma 4 26B against 484 MiB
    # of Q5_K, room the KV cache and the hot-expert pool need on an 8 GB card.
    # GESSO_DISABLE=lava_quant_head keeps the F32 table for A/B runs.
    tied = tensors.lm_head === tensors.embedding
    emb_q = tensors.embedding.storage
    tied_quant =
        tied && emb_q isa Gesso.Inference.QuantMatrix && _lq_eligible(emb_q) &&
        !env_disabled(:lava_quant_head)
    embedding =
        (!tied || tied_quant) && emb_q isa Gesso.Inference.QuantMatrix ?
        tensors.embedding : _conv_t(tensors.embedding)
    blocks = [_conv_blk(b) for b in tensors.blocks]
    lm_head = if tied_quant
        used[] += _lq_device_bytes(emb_q)
        typeof(tensors.embedding)(; shape=tensors.embedding.shape, storage=_lq_upload(emb_q))
    elseif tied
        embedding
    else
        _conv_t(tensors.lm_head; proj=true)
    end
    fr = haskey(tensors, :final_rms) ? tensors.final_rms : nothing
    final_rms = fr === nothing ? nothing : _conv_t(fr)
    Gesso.Inference._prefault_host_experts!(blocks)
    _lhot_register!(blocks)
    _lava_sync!()
    # Every device byte the upload holds, not only the quant projections: F32
    # norms, routers, ineligible matrices dequantized to F32 and a tied head
    # are resident too, so the live delta across the upload is measured. The
    # trim collects upload temporaries first so they do not count.
    Lava.trim_gpu_pool!()
    weights = max(used[], Int64(Lava.gpu_live_bytes() - live0))
    mib(x) = div(x, Int64(1) << 20)
    @info "lava device weights" weights_mib = mib(weights) quant_mib = mib(used[])
    if weights > budget
        @warn "lava: device weights exceed the weight budget; the reserved context may not fit" weights_mib =
            mib(weights) quant_mib = mib(used[]) budget_mib = mib(budget) ctx = Gesso.Inference._gpu_budget_ctx()
    end
    free0 === nothing ||
        lock(_LAVA_KV_FIT_LOCK) do
            _LAVA_KV_FIT[objectid(blocks)] = (; blocks=WeakRef(blocks), free=Int64(free0), weights, warned=Set{Symbol}())
        end
    result = (; embedding, blocks, lm_head, final_rms)
    return merge(result, _keep_tensor_meta(tensors))
end

# ArchitectureSpec, RoPEPolicy, mixer tags — anything without .storage.
const _TO_DEVICE_STORAGE_KEYS = (:embedding, :blocks, :lm_head, :final_rms)

function _keep_tensor_meta(tensors)
    ks = Symbol[]
    vs = Any[]
    for k in keys(tensors)
        k in _TO_DEVICE_STORAGE_KEYS && continue
        push!(ks, k)
        push!(vs, getproperty(tensors, k))
    end
    isempty(ks) && return (;)
    return NamedTuple{Tuple(ks)}(Tuple(vs))
end

# ext-local dispatch wrapper (bound as Gesso.to_device when this extension is
# the first backend extension to load; otherwise __init__ attaches the worker
# to the already-installed function object)
function to_device(::LavaBackend, tensors)
    return _lava_to_device(tensors)
end

# --- decode activation arena ---------------------------------------------------
# A decode step asks for the same sequence of activation shapes every token, so
# the n-th request is served from the n-th view the previous step laid out.
# The views are slices of one slab, so the step's zeroing is one fill! instead
# of one allocation and one fill per buffer. Without this, ~185 fresh device
# buffers per 35B token leave the pool under pressure and maybe_collect runs
# GC.gc on the decode path. Requests within a step never share a view, and a
# step whose requests differ from the layout gets fresh buffers for the ones
# that do not fit; the next step lays the slab out again.
#
# A request the slab cannot hold (rank above four, or empty) keeps its place in
# the layout with no slab space and a `nothing` view. It is served loose, and
# because its slot is kept, one such request does not drop the layout for the
# other requests in the step.
mutable struct LavaArenaSlab
    slab::Union{Nothing, Lava.LavaArray{Float32, 1}}
    views::Vector{Any}
    layout::Vector{NTuple{5, Int}}
    requested::Vector{NTuple{5, Int}}
    loose::Vector{Any}
end

struct LavaDecodeArena
    s::LavaArenaSlab
    next::Base.RefValue{Int}
end

# (ndims, dims padded to four). Rank above four or an empty buffer gets key 0:
# a request the slab cannot hold.
function _lava_arena_key(dims::NTuple{N, Int}) where {N}
    (N <= 4 && prod(dims) > 0) || return (0, 0, 0, 0, 0)
    return (N, ntuple(k -> k <= N ? dims[k] : 0, 4)...)
end

# 64 Float32s: views start on 256-byte boundaries, as separate allocations would.
_lava_arena_round(n::Int) = cld(n, 64) * 64

function _lava_arena_relayout!(s::LavaArenaSlab)
    for v in s.views
        v === nothing || Lava.unsafe_free!(v)
    end
    s.slab === nothing || Lava.unsafe_free!(s.slab)
    empty!(s.views)
    copy!(s.layout, s.requested)
    total = 0
    for key in s.layout
        key[1] == 0 || (total += _lava_arena_round(prod(key[2:(key[1]+1)])))
    end
    s.slab = Lava.LavaArray{Float32}(undef, max(total, 1))
    off = 0
    for key in s.layout
        if key[1] == 0
            push!(s.views, nothing)
            continue
        end
        dims = key[2:(key[1]+1)]
        n = prod(dims)
        push!(s.views, reshape(view(s.slab, (off+1):(off+n)), dims))
        off += _lava_arena_round(n)
    end
    return s
end

function (a::LavaDecodeArena)(dims::NTuple{N, Int}) where {N}
    s = a.s
    i = (a.next[] += 1)
    key = _lava_arena_key(dims)
    push!(s.requested, key)
    if key[1] != 0 && i <= length(s.layout) && s.layout[i] == key
        return s.views[i]::Lava.LavaArray{Float32, N}
    end
    buf = fill!(Lava.LavaArray{Float32}(undef, dims...), 0.0f0)
    push!(s.loose, buf)
    return buf
end

const _LAVA_DECODE_ARENA =
    LavaArenaSlab(nothing, Any[], NTuple{5, Int}[], NTuple{5, Int}[], Any[])

# Mirrors the CUDA arena's step protocol (ext/cuda_ops.jl). Freeing the previous
# step's views and slab is safe only because nothing taken from this factory
# outlives its step (the decode contract in Inference.jl).
function Gesso.Inference._decode_zeros_like(be::LavaBackend, tensors)
    proto = Gesso.Inference._first_array_storage(tensors)
    proto isa Lava.LavaArray{Float32} ||
        return Gesso.Inference._zeros_like_factory(be, tensors)
    s = _LAVA_DECODE_ARENA
    # `loose` holds only the previous step's overflow buffers, so it is always
    # released here; the layout is rebuilt only when the requests changed.
    for b in s.loose
        Lava.unsafe_free!(b)
    end
    empty!(s.loose)
    if !isempty(s.requested) && s.requested != s.layout
        _lava_arena_relayout!(s)
    end
    empty!(s.requested)
    s.slab === nothing || fill!(s.slab, 0.0f0)
    return LavaDecodeArena(s, Ref(0))
end
