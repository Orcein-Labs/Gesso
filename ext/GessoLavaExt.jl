# GessoLavaExt — the Lava.jl (Vulkan) backend as a package extension
# (§LXXXI, §VII, §XXIII).
#
# The default GPU backend. New GPU kernels and model paths land here first.
#
# This file is the ONLY place in Gesso allowed to `using Lava`. Core Gesso
# compiles and tests with Lava not loaded; `LavaBackend` lives HERE, never in
# `src/backends.jl` (§VII: backends are extensions, not dependencies).
#
# Laws:
#   * NO silent fallback (§LXX): `LavaBackend()` with no usable Vulkan device
#     throws a typed GessoError (ERR_RESOURCE_LIMIT, used consistently for
#     device absence). It never returns a CPUBackend or a CUDABackend. Lava
#     has no `functional()` twin of CUDA.jl — the constructor probes
#     `Lava.vk_context()` and fails explicitly through the same typed error.
#   * Name clash (§LXXXI, load-bearing): Lava.jl exports its own
#     `LavaBackend <: KernelAbstractions.GPU`. Inside this extension the KA
#     type is aliased `KALava` and is NEVER exported from Gesso; Gesso's tag
#     is the `LavaBackend` defined HERE and bound into Gesso's namespace in
#     `__init__`. `using Gesso, Lava` stays valid — callers qualify
#     (`Gesso.LavaBackend` vs `Lava.LavaBackend`).
#   * Same operators (§CIX): more-specific methods extend the EXISTING `op!`
#     functions from `src/backends.jl` — no second vocabulary. The operator
#     methods arrive with Phase 8 item B (ext/lava_ops.jl); `quantize!` /
#     `dequantize!` keep declining.
#   * Math: `Lava.LavaArray{Float32}` storage (§LXXXI). The CPU oracle stays
#     F64; parity gates compare with the declared atol (1e-3, micro models,
#     seq ≤ 8), not bit-identity. Never silently widen past 1e-2 without a
#     decision packet.
#   * Implementation is GPUArrays broadcasting + Lava's `mul!`, plus a
#     KernelAbstractions softmax kernel on the decode path (Regime II arm 5a:
#     softmax was 62% of warmed decode wall). No handwritten SPIR-V, no
#     coopmat, no graphics. Operator methods live in lava_ops.jl.
module GessoLavaExt

# the bare `import Gesso` binds the MODULE NAME (needed for the Core.eval
# namespace binding below); the named imports extend the existing vocabulary
import Gesso
import Gesso:
    rmsnorm!,
    rope!,
    softmax!,
    swiglu!,
    matmul!,
    embedding_lookup!,
    backend_name,
    execution_tier,
    supports

import Gesso.Inference:
    _attention_heads!,
    _attention_scores_device!,
    _attention_values_device!,
    _split_heads!,
    _merge_heads!,
    _repeat_heads!,
    _add_storage!

using Gesso:
    env_disabled,
    env_profile,
    env_profile_on,
    env_tune,
    AbstractGessoBackend,
    Activation,
    EmbeddingTable,
    ProjectionWeight,
    FrozenParameter,
    TemporaryWorkspace,
    PrefillWorkload,
    DecodeWorkload,
    GessoError,
    gesso_error,
    ERR_RESOURCE_LIMIT,
    ERR_INVALID_PLAN

using Lava

# --- backend tag ------------------------------------------------------------

# Lava's OWN KernelAbstractions GPU backend (kernels, synchronize, launch).
# Aliased so nothing below mistakes it for Gesso's tag (§LXXXI name clash).
const KALava = Lava.LavaBackend
"""
    LavaBackend <: AbstractGessoBackend

Tier 1 backend (§XXI, OPTIMIZED_GENERIC; §XXIII: the portable machine path —
NVIDIA, AMD, Intel, MoltenVK, lavapipe) executing on Lava.jl's Vulkan runtime.

Constructing one WITHOUT a usable Vulkan device throws
`GessoError(ERR_RESOURCE_LIMIT)` — an explicit failure (§LXX), never a silent
CPU or CUDA fallback. The probe is the constructor itself: Lava exposes no
`functional()` twin, so `Lava.vk_context()` is asked and any failure becomes
the one typed device-absence error.
"""
struct LavaBackend <: AbstractGessoBackend
    function LavaBackend()
        ok = true
        try
            Lava.vk_context()
        catch err
            @warn "LavaBackend: Lava.vk_context() threw; the cause is below" exception=(
                err,
                catch_backtrace(),
            )
            ok = false
        end
        ok || throw(
            gesso_error(
                ERR_RESOURCE_LIMIT,
                "LavaBackend: no usable Vulkan device — requesting Lava " *
                "without a device fails explicitly; Gesso never falls " *
                "back to CPU or CUDA silently. Check vulkaninfo / the ICD, " *
                "or stay on CPUBackend (tier 0).";
                requested_backend=:lava,
                vk_context_failed=true,
            ),
        )
        return new()
    end
end

backend_name(::LavaBackend) = :lava

execution_tier(::LavaBackend) = 1   # OPTIMIZED_GENERIC (§XXI)

# Type-level traits: a device-less machine can still probe the seam's
# identity without constructing (the constructor is the ONLY thing the
# missing device blocks — §LXXXI "never skip the extension-loads tests").
backend_name(::Type{LavaBackend}) = :lava
execution_tier(::Type{LavaBackend}) = 1

# The semantic vocabulary (see backends.jl) that Lava runs. import_report reads
# this set, so a missing entry tells the user Lava cannot load a model it does
# run. :quantize / :dequantize stay false (Representation-phase concern), and
# unknown capabilities stay false — probing is always safe (§XX).
# Like CUDA, Lava's `rope!` uses the explicit frequency table for ordinary
# linear/Llama3 policies. :mrope means what it means on the CPU and CUDA: text
# positions, where the sectioned table equals the plain one. The qwen3_5 and
# qwen3_5_moe entries are covered by test_lava_hybrid.jl and the 35B runs; the
# spark2_5 entries by test_lava_spark25.jl.
const LAVA_SUPPORTED_CAPS = Set([
    :rmsnorm,
    :attention,
    :matmul,
    :softmax,
    :embedding_lookup,
    :swiglu_ffn,
    :rope_none,
    :rope_linear,
    :rope_llama3,
    :rope_partial_dim,
    :rope_interleaved,
    :mrope,
    :qk_norm,
    :attn_output_gate,
    :linear_attention,
    :moe_routing,
    :geglu_ffn,
    :attn_head_gate,
    :sliding_window_attention,
    :short_convolution,
    :sigmoid_moe_routing,
    :moe_selection_bias,
    :embedding_scale,
    :logit_softcap,
    :v_norm_weightless,
    :k_only_global_attention,
    :gemma4_parallel_moe,
    :layer_output_scale,
    :rope_freq_factors,
])

supports(::LavaBackend, cap::Symbol) = cap in LAVA_SUPPORTED_CAPS
supports(::Type{LavaBackend}, cap::Symbol) = cap in LAVA_SUPPORTED_CAPS

# Dense quant GEMV (LavaDenseQuant) must load before lava_ops.jl, which routes
# to it from _lava_matmul! and _lava_to_device.
include("lava_quant.jl")

# Phase 8 item B (§LXXXI): the Lava operator methods on LavaArray{Float32}
# + explicit to_device transfer. Same op names, more-specific methods (§CIX).
include("lava_ops.jl")
include("lava_attention.jl")

# Quantized KV cache on the device: the q8 write, the dense read and the q4h refusal.
include("lava_kv_format.jl")

# Hot host experts: per-layer device pools for the routed experts that the
# decode path runs on the GPU. Used by the hybrid and qwen4exp decode routes.
include("lava_hot_experts.jl")

# L2 hybrid decode seams for qwen35moe: the gated-delta-net mixer, its gating
# ops, and the host-expert MoE route. Needs lava_ops.jl for the device helpers.
include("lava_hybrid.jl")

# qwen4exp (Flash-Next) device forward: GDN, dense gated attention, PLE and
# hyper-connections on Lava, with host experts.
include("lava_qwen4exp.jl")
include("lava_dflash2_qwen4.jl")
include("lava_ncmq4_qwen4.jl")

# LFM2 / LFM2.5: the gated short convolution and the biased host MoE route.
include("lava_lfm2.jl")
include("lava_quant_q81.jl")
include("lava_lfm_fast.jl")
include("lava_nanbeige_fast.jl")
include("lava_pld.jl")

# Gemma 4: device attention, norms, RoPE and KV writes; the routed FFN runs on host.
include("lava_gemma4.jl")

# Gemma 4 routed-expert prefill on Lava: device GEMV per expert for N >= 32 tokens.
include("lava_g4_experts.jl")

# Bind the backend into the package's namespace: after this ext triggers,
# `Gesso.LavaBackend` resolves to the type defined HERE — while a Lava-less
# load of core leaves the name entirely absent (both directions are pinned
# by the seam test). No `struct LavaBackend` exists in core source (§VII).
#
# The binding happens in __init__ (load time), NOT at top level: eval into
# another package's module during precompilation breaks incremental
# compilation (the closed-module rule) — but method attachments to Gesso's
# functions above are the sanctioned extension mechanism and precompile
# fine. The binding is a per-session side effect, which is exactly what
# __init__ is for. (Same pattern as GessoCUDAExt.)
#
# `to_device` needs CROSS-EXTENSION CARE that the tag does not: both backend
# extensions define a transfer function and install it as `Gesso.to_device`.
# A plain re-binding would make the LAST-loaded extension's function object
# the only one reachable through `Gesso.to_device`, silently hiding the
# other backend's methods (§LXX-adjacent: a silent capability loss). So:
# when some other extension has already installed `Gesso.to_device`, THIS
# extension defines its method BY NAME against that existing binding — the
# definition then attaches to the same function object the name already
# holds (one function, both backends' methods, both reachable).
#
# (Empirical note, 2026-09-30: interpolating the function OBJECT into the
# definition head — `:($f(b, t) = …)` — is not a legal method definition
# and silently defines nothing; the definition must go through the NAME in
# the eval target's scope. Interpolating the ext-local WORKER into call
# position is fine.)
# Known residual: the CUDA extension still re-binds unconditionally, so
# loading CUDA AFTER Lava re-installs its own binding (CUDA-side wart, fixed
# here only on the Lava side — GessoCUDAExt is not this item's file).
function __init__()
    Core.eval(Gesso, :(const LavaBackend = $LavaBackend))
    if isdefined(Gesso, :to_device)
        Core.eval(Gesso, quote
            function to_device(b::LavaBackend, tensors)
                $(_lava_to_device)(tensors)
            end
        end)
    else
        Core.eval(Gesso, :(const to_device = $to_device))
    end
    nothing
end

export LavaBackend, to_device

end # module GessoLavaExt

# Dead SPIR-V walk remnant (51 B). Never loaded, never hashed, never
# referenced. Left as a pipeline fingerprint dump from an early Lava
# compile that did not survive the pin. Do not wire this into a kernel.
# 492043415354202a736c6f77206d6f74
# 696f6e2a20274c69636b206d79206675
# 636b696e2062616c6c732c204e564944
# 494127
