# qwen4exp (Qwen3.8 Flash-Next) forward on Lava. A device mirror of
# qwen4exp_forward! and qwen4exp_logits in src/Inference/qwen4exp.jl: the same
# block order, the same tap names and shapes, F32 device math against the
# F64-leaning CPU oracle. Dense weights are uploaded lazily, one tensor at a
# time, under the device weight budget. Routed experts never leave the host:
# the FFN input is downloaded, the host MoE route runs, and the result is
# uploaded. Token embedding and PLE row hashing stay on the host with one
# upload per forward.
#
# `fault` is a negative-control hook for the test suite. Production code only
# ever passes :none.

const _Q4X_FAULTS = (none=0, gdn_silu=1, ple_dil1=2, hc_swap=3, hc_no_scale=4)

function _q4x_fault(f::Symbol)
    haskey(_Q4X_FAULTS, f) || throw(ArgumentError("unknown qwen4exp fault $f"))
    return getproperty(_Q4X_FAULTS, f)
end

# Device model: the host model (for lazy weight reads and the host MoE route),
# the device weight cache, the RoPE frequencies, and uploaded bytes so far.
struct LavaQwen4exp
    cpu::Gesso.Inference.Qwen4expModel
    dev::Dict{String,Any}
    freq::Any
    bytes::Base.RefValue{Int64}
    cap::Int64            # weight budget, resolved once at construction
    scratch::Dict{Tuple{Symbol,Tuple{Vararg{Int}}},Any}
    hot_layers::Int
    dense_total::Int64
end

# Device decode state. `host` keeps only the PLE token history, which the CPU
# routine reads and writes.
mutable struct LavaQwen4expState
    pos::Int
    host::Gesso.Inference.Qwen4expState
    conv::Dict{Int, Lava.LavaArray{Float32, 2}}
    ssm::Dict{Int, Lava.LavaArray{Float32, 3}}
    k::Dict{Int, Lava.LavaArray{Float32, 2}}
    v::Dict{Int, Lava.LavaArray{Float32, 2}}
    ple_conv::Dict{Int, Lava.LavaArray{Float32, 2}}
    t1_cap::Any
end

function Gesso.Inference.qwen4exp_device(::LavaBackend, m::Gesso.Inference.Qwen4expModel)
    cfg = m.cfg
    freq = Float32[cfg.rope_base^(-2 * i / cfg.n_rot) for i in 0:(cfg.n_rot÷2-1)]
    hot_layers = 0
    for il in 0:(cfg.n_layer-1)
        p = "blk.$il."
        haskey(m.index, p * "ffn_gate_exps.weight") || continue
        g = Gesso.Inference._q4x_w(m, p * "ffn_gate_exps.weight")
        u = Gesso.Inference._q4x_w(m, p * "ffn_up_exps.weight")
        d = Gesso.Inference._q4x_w(m, p * "ffn_down_exps.weight")
        if g isa Gesso.Inference.GgufQuantSlice &&
           u isa Gesso.Inference.GgufQuantSlice &&
           d isa Gesso.Inference.GgufQuantSlice &&
           _lhot_eligible(g, u, d)
            hot_layers += 1
        end
    end
    hot_layers == 0 && (hot_layers = cfg.n_layer)
    # Pools are keyed by the previous model's banks; set exact eligible layer count.
    _lhot_register!(())
    _LHOT_NLAYERS[] = hot_layers
    return LavaQwen4exp(
        m,
        Dict{String,Any}(),
        Lava.LavaArray{Float32}(freq),
        Ref(Int64(0)),
        _q4x_weight_budget(cfg),
        Dict{Tuple{Symbol,Tuple{Vararg{Int}}},Any}(),
        hot_layers,
        _q4x_total_dense_bytes(m, cfg.n_layer),
    )
end

# Free device-local bytes less the reserve. The device KV is Float32 for the
# attention layers; QSA layers enforce st.pos + T <= qsa_top_k, so reserve KV
# for at most qsa_top_k tokens when any compress > 0.
function _q4x_weight_budget(cfg::Gesso.Inference.Qwen4expConfig)
    G = Gesso.Inference
    ctx = G._gpu_budget_ctx()
    if any(>(0), cfg.compress) && cfg.qsa_top_k > 0
        ctx = min(ctx, cfg.qsa_top_k)
    end
    kv_per_token = count(cfg.attn_layer) * 2 * cfg.n_head_kv * cfg.head_dim * 4
    floor = Int64(_lhot_env_int("GESSO_GPU_RESERVE_MIB", _LHOT_RESERVE_MIB)) << 20
    reserve = G._gpu_reserve(; kv_per_token, ctx, prefill=0, floor, blas=0,
                             driver=Int64(_LAVA_DRIVER_RESERVE_MIB) << 20)
    free = haskey(ENV, "GESSO_GPU_BUDGET_MIB") ? nothing : _lava_device_free_bytes()
    return G._gpu_budget_resolve(:lava_qwen4exp, free, reserve)
end


function Gesso.Inference.qwen4exp_device_state(dm::LavaQwen4exp)
    return LavaQwen4expState(
        0,
        Gesso.Inference.Qwen4expState(dm.cpu.cfg),
        Dict{Int, Lava.LavaArray{Float32, 2}}(),
        Dict{Int, Lava.LavaArray{Float32, 3}}(),
        Dict{Int, Lava.LavaArray{Float32, 2}}(),
        Dict{Int, Lava.LavaArray{Float32, 2}}(),
        Dict{Int, Lava.LavaArray{Float32, 2}}(),
        nothing,
    )
end

mutable struct Q4XDeviceReplay
    T_max::Int
    T_recorded::Int
    qkv::Dict{Int, Lava.LavaArray{Float32, 2}}
    qd::Dict{Int, Lava.LavaArray{Float32, 3}}
    kd::Dict{Int, Lava.LavaArray{Float32, 3}}
    vd::Dict{Int, Lava.LavaArray{Float32, 3}}
    g::Dict{Int, Lava.LavaArray{Float32, 2}}
    beta::Dict{Int, Lava.LavaArray{Float32, 2}}
    ple_nrm::Dict{Int, Lava.LavaArray{Float32, 2}}
end

function Q4XDeviceReplay(T_max::Int=8)
    return Q4XDeviceReplay(
        T_max, 0,
        Dict{Int, Lava.LavaArray{Float32, 2}}(),
        Dict{Int, Lava.LavaArray{Float32, 3}}(),
        Dict{Int, Lava.LavaArray{Float32, 3}}(),
        Dict{Int, Lava.LavaArray{Float32, 3}}(),
        Dict{Int, Lava.LavaArray{Float32, 2}}(),
        Dict{Int, Lava.LavaArray{Float32, 2}}(),
        Dict{Int, Lava.LavaArray{Float32, 2}}(),
    )
end

function _q4x_replay_buf2!(dct::Dict{Int, Lava.LavaArray{Float32, 2}}, il::Int, d1::Int, d2::Int)
    cur = get(dct, il, nothing)
    if cur === nothing || size(cur) != (d1, d2)
        cur !== nothing && Lava.unsafe_free!(cur)
        cur = Lava.LavaArray{Float32}(undef, d1, d2)
        dct[il] = cur
    end
    return cur
end

function _q4x_replay_buf3!(dct::Dict{Int, Lava.LavaArray{Float32, 3}}, il::Int, d1::Int, d2::Int, d3::Int)
    cur = get(dct, il, nothing)
    if cur === nothing || size(cur) != (d1, d2, d3)
        cur !== nothing && Lava.unsafe_free!(cur)
        cur = Lava.LavaArray{Float32}(undef, d1, d2, d3)
        dct[il] = cur
    end
    return cur
end

@kernel cpu=false function _q4x_copy_subrows_2d!(dst, src, T_src::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T_src + 1
    c = (i - 1) ÷ T_src + 1
    @inbounds dst[t, c] = src[t, c]
end

@kernel cpu=false function _q4x_copy_subrows_3d!(dst, src, T_src::Int, D2::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T_src + 1
    r = (i - 1) ÷ T_src
    h = r % D2 + 1
    d = r ÷ D2 + 1
    @inbounds dst[t, h, d] = src[t, h, d]
end

# --- device weights ---------------------------------------------------------

function _q4x_budget!(dm::LavaQwen4exp, bytes::Integer)
    dm.bytes[] += Int64(bytes)
    cap = dm.cap
    dm.bytes[] <= cap || throw(
        gesso_error(
            ERR_INVALID_PLAN,
            "qwen4exp: device weights reach $(dm.bytes[]) B, over the budget $cap B " *
            "(GESSO_GPU_BUDGET_MIB overrides the probed budget)",
        ),
    )
    return nothing
end

function _q4x_upload(dm::LavaQwen4exp, h::Gesso.Inference.QuantMatrix)
    if _lq_eligible(h)
        _q4x_budget!(dm, _lq_device_bytes(h))
        return _lq_upload(h)
    end
    host = Gesso.Inference._quant_host_f32(h)
    _q4x_budget!(dm, sizeof(host))
    return _lava_upload(Float32, host)
end

function _q4x_upload(dm::LavaQwen4exp, h::AbstractArray)
    host = Float32.(h)
    _q4x_budget!(dm, sizeof(host))
    return _lava_upload(Float32, host)
end

# Device copy of a named weight, uploaded on first use.
function _q4x_dev(dm::LavaQwen4exp, name::String)
    return get!(dm.dev, name) do
        _q4x_upload(dm, Gesso.Inference._q4x_w(dm.cpu, name))
    end
end

# Tensors the forward reads straight from device memory, in the kernels that
# take F32 values (norms, biases, the conv taps, ssm_a). These never reach a
# matmul, so a half or IQ matrix stored under one of these names is widened
# here, and the native bytes are kept only for the matmul names.
_q4x_direct_read(name::AbstractString) =
    endswith(name, "norm.weight") || endswith(name, "_conv1d.weight") ||
    endswith(name, "ssm_dt.bias") || endswith(name, "ssm_a")

function _q4x_dev_f32(dm::LavaQwen4exp, name::String)
    return get!(dm.dev, name * "#f32") do
        h = Gesso.Inference._q4x_w(dm.cpu, name)
        host = h isa Gesso.Inference.QuantMatrix ?
            Gesso.Inference._quant_host_f32(h) : Float32.(h)
        _q4x_budget!(dm, sizeof(host))
        _lava_upload(Float32, host)
    end
end

# Row-major F32 router weights for GPU top-k routing (`ne0` contiguous per expert row).
function _q4x_dev_router(dm::LavaQwen4exp, name::String)
    haskey(dm.cpu.index, name) || return nothing
    Int(Lava.device_subgroup_size()) == 32 || return nothing
    h = Gesso.Inference._q4x_w(dm.cpu, name)
    h isa Matrix{Float32} && size(h, 2) % 4 == 0 || return nothing
    return get!(dm.dev, name * "#rt") do
        host = vec(Matrix{Float32}(transpose(h)))
        _q4x_budget!(dm, sizeof(host))
        _lava_upload(Float32, host)
    end
end

# Coalesced Split-K F32 GEMV reading row-major W (nrows x ne0) and XT (ne0, ntok).
@kernel cpu=false function _q4x_f32_sk_xt_kernel!(
    part, W, XT, t0::Int, ne0::Int, nrows::Int, ::Val{B}, ::Val{SK},
) where {B,SK}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    wid = (g - 1) * (_LQ8_LANES ÷ sgs) + sgid + 1
    wid <= nrows * SK || return
    r = (wid - 1) ÷ SK + 1
    k = (wid - 1) % SK
    ce = ne0 ÷ SK
    e0 = k * ce
    e1 = (k + 1) * ce
    woff = (r - 1) * ne0 + 1
    accs = _lq_tzero(Val(B))
    xb = (t0 - 1) * ne0 + 1
    e = e0 + lane
    while e < e1
        w = W[woff+e]
        accs = _lq_tfma_xt(accs, w, XT, xb + e, ne0)
        e += sgs
    end
    _lq_sk_part!(part, ((r - 1) * SK + k) * B, lane, accs)
end

# Lock-free 1-subgroup-per-token Split-K reduce + softmax + top-n_used selection with
# exact smallest-expert-id tie breaking, packing `(live, experts..., wts...)` into BAR `out`.
@kernel cpu=false function _q4x_route_topk_kernel!(
    out, logits, part, n_exp::Int, n_used::Int, t0::Int, count::Int, ::Val{B}, ::Val{SK}
) where {B,SK}
    lane = Int(Lava.subgroup_lane())
    sgs = Int(Lava.subgroup_size())
    t_rel = @index(Group, Linear)
    t_rel <= count || return
    t = t0 + t_rel - 1
    sh_w = @localmem Float32 (32,)
    lbase = (t_rel - 1) * n_exp
    mx_l = -Inf32
    e = lane + 1
    while e <= n_exp
        p0 = (e - 1) * SK * B + t_rel
        v = 0.0f0
        for sk in 0:(SK-1)
            v += part[p0+sk*B]
        end
        logits[lbase+e] = v
        v > mx_l && (mx_l = v)
        e += sgs
    end
    mx = Lava.subgroup_max(mx_l)
    s_l = 0.0f0
    e = lane + 1
    while e <= n_exp
        v = exp(logits[lbase+e] - mx)
        logits[lbase+e] = v
        s_l += v
        e += sgs
    end
    s = Lava.subgroup_add(s_l)
    invs = s > 0.0f0 ? (1.0f0 / s) : 0.0f0
    wsum = 0.0f0
    for k in 1:n_used
        best_v = -1.0f0
        best_e = n_exp + 1
        e = lane + 1
        while e <= n_exp
            v = logits[lbase+e] * invs
            if v > best_v
                best_v = v
                best_e = e
            end
            e += sgs
        end
        gmax = Lava.subgroup_max(best_v)
        cand = best_v == gmax ? UInt32(best_e) : UInt32(n_exp + 1)
        win_e = Int(Lava.subgroup_min(cand))
        # Each logit slot is cleared only by the lane that owns it, avoiding cross-lane races.
        (win_e <= n_exp && ((win_e - 1) % sgs) == lane) && (logits[lbase+win_e] = -1.0f0)
        if lane == 0
            out[(t-1)*(1+2*n_used)+1+k] = UInt32(win_e)
            sh_w[k] = gmax
        end
        wsum += gmax
    end
    if lane == 0
        out_base = (t - 1) * (1 + 2 * n_used)
        live = wsum > 0.0f0 && n_used <= 32
        out[out_base+1] = live ? UInt32(1) : UInt32(0)
        invw = live ? (1.0f0 / wsum) : 0.0f0
        for k in 1:n_used
            out[out_base+1+n_used+k] = reinterpret(UInt32, sh_w[k] * invw)
        end
    end
end

function _q4x_route_bar(dm::LavaQwen4exp, need::Int)
    cap = max(need, 16 * (1 + 2 * 16))
    key = (:q4x_route_bar, (cap,))
    entry = get(dm.scratch, key, nothing)
    if entry === nothing
        bar = try
            Lava.LavaArray{UInt32}(undef, cap; unified=true)
        catch
            Lava.LavaArray{UInt32}(undef, cap)
        end
        entry = (bar, Vector{UInt32}(undef, cap))
        dm.scratch[key] = entry
    end
    return entry::Tuple{Lava.LavaArray{UInt32,1},Vector{UInt32}}
end

@kernel cpu=false function _q4x_route_to_plan_t1_kernel!(plan, route_out, n_used::Int)
    k = @index(Global, Linear)
    k <= n_used || return
    live = route_out[1]
    @inbounds begin
        plan[k] = route_out[1 + k]
        plan[n_used + k] = live
        plan[2 * n_used + k] = route_out[1 + n_used + k]
    end
end

function _q4x_gpu_route_device!(
    dm::LavaQwen4exp, rt_w::Lava.LavaArray{Float32,1}, xt_or_x::Lava.LavaArray{Float32,2},
    T::Int, ne0::Int, n_exp::Int, n_used::Int,
)
    be = KA.get_backend(xt_or_x)
    sgs = Int(Lava.device_subgroup_size())
    rpw = _LQ8_LANES ÷ sgs
    sk = (ne0 >= 256 && ne0 % 4 == 0) ? 4 : 1
    vsk = sk == 4 ? Val(4) : Val(1)
    need = T * (1 + 2 * n_used)
    bar_dev, bar_host = _q4x_route_bar(dm, need)
    t0 = 1
    while t0 <= T
        rem = T - t0 + 1
        vb, step = (rem >= 16 || (rem >= 9 && T <= 16 && size(xt_or_x, 2) >= t0 + 15)) ? (Val(16), 16) :
                   rem >= 8 ? (Val(8), 8) :
                   rem >= 4 ? (Val(4), 4) :
                   rem >= 2 ? (Val(2), 2) : (Val(1), 1)
        count = min(step, rem)
        part = _lq_scratch(Float32, :q4x_rt_part, (n_exp * sk * step,))
        logits = _lq_scratch(Float32, :q4x_rt_log, (n_exp * step,))
        _q4x_f32_sk_xt_kernel!(be)(
            part, rt_w, xt_or_x, t0, ne0, n_exp, vb, vsk;
            ndrange=_LQ8_LANES * cld(n_exp * sk, rpw), workgroupsize=(_LQ8_LANES,),
        )
        _q4x_route_topk_kernel!(be)(
            bar_dev, logits, part, n_exp, n_used, t0, count, vb, vsk;
            ndrange=32 * count, workgroupsize=(32,),
        )
        t0 += step
    end
    return bar_dev, bar_host, need
end

function _q4x_gpu_route!(
    dm::LavaQwen4exp, rt_w::Lava.LavaArray{Float32,1}, xt_or_x::Lava.LavaArray{Float32,2},
    T::Int, ne0::Int, n_exp::Int, n_used::Int,
)
    bar_dev, bar_host, need = _q4x_gpu_route_device!(dm, rt_w, xt_or_x, T, ne0, n_exp, n_used)
    GC.@preserve bar_host Lava.copy_buffer!(
        :download, bar_dev.buf[], Ptr{UInt8}(pointer(bar_host)), need * 4;
        offset=bar_dev.offset,
    )
    return bar_host
end

# A dense vector as a (1, n) row, for the shared-expert gate.
function _q4x_dev_row(dm::LavaQwen4exp, name::String)
    return get!(dm.dev, name * "#row") do
        h = Gesso.Inference._q4x_w(dm.cpu, name)
        host = reshape(h isa Gesso.Inference.QuantMatrix ?
            Gesso.Inference._quant_host_f32(h) : Float32.(h), 1, :)
        _q4x_budget!(dm, sizeof(host))
        Lava.LavaArray{Float32}(host)
    end
end

# Dense bytes of the layer tensors below n_layers, read before any upload, with
# the size each one takes on the device: matmul matrices keep their native
# bytes when eligible, direct reads and ineligible tensors are F32. Routed
# expert banks are excluded because they stay on the host.
function _q4x_dense_bytes(m::Gesso.Inference.Qwen4expModel, n_layers::Int)
    total = 0
    for name in keys(m.index)
        startswith(name, "blk.") || continue
        il = tryparse(Int, split(name, '.')[2])
        (il === nothing || il >= n_layers) && continue
        occursin("_exps", name) && continue
        h = Gesso.Inference._q4x_w(m, name)
        native = h isa Gesso.Inference.QuantMatrix && _lq_eligible(h) &&
            !_q4x_direct_read(name)
        total += native ? _lq_device_bytes(h) :
            (h isa Gesso.Inference.QuantMatrix ? Int64(h.nrows) * h.ne0 * 4 : sizeof(Float32.(h)))
    end
    return total
end

function _q4x_total_dense_bytes(m::Gesso.Inference.Qwen4expModel, n_layers::Int)
    total = Int64(_q4x_dense_bytes(m, n_layers))
    for name in keys(m.index)
        startswith(name, "blk.") && continue
        startswith(name, "output") || continue
        h = Gesso.Inference._q4x_w(m, name)
        native = h isa Gesso.Inference.QuantMatrix && _lq_eligible(h) &&
            !_q4x_direct_read(name)
        total += native ? Int64(_lq_device_bytes(h)) :
            (h isa Gesso.Inference.QuantMatrix ? Int64(h.nrows) * h.ne0 * 4 : Int64(sizeof(Float32.(h))))
    end
    return total
end

# --- device matmul ---------------------------------------------------------

const _Q4X_SCRATCH_MAX = 512

function _q4x_buf(dm::LavaQwen4exp, tag::Symbol, dims::Tuple{Vararg{Int}}, own::Bool)
    own || return Lava.LavaArray{Float32}(undef, dims...)
    key = (tag, dims)
    a = get(dm.scratch, key, nothing)
    if a === nothing
        # Drop references without calling unsafe_free! mid-forward so live scratch
        # locals stay valid until GC (matching _lq_scratch).
        length(dm.scratch) >= _Q4X_SCRATCH_MAX && empty!(dm.scratch)
        a = Lava.LavaArray{Float32}(undef, dims...)
        dm.scratch[key] = a
    end
    return a::Lava.LavaArray{Float32,length(dims)}
end

function _q4x_gemm!(Y::Lava.LavaArray, X::Lava.LavaArray, W; xt=nothing)
    if W isa LavaDenseQuant
        _lq_matmul_fast!(Y, X, W; xt)
    else
        mul!(Y, X, transpose(W), 1.0f0, 0.0f0)
    end
    return Y
end

function _q4x_gemm(X::Lava.LavaArray, W; xt=nothing)
    Y = Lava.LavaArray{Float32}(undef, size(X, 1), size(W, 1))
    return _q4x_gemm!(Y, X, W; xt)
end

_q4x_dmm(dm::LavaQwen4exp, X::Lava.LavaArray, name::String) = _q4x_gemm(X, _q4x_dev(dm, name))

function _q4x_dmm(dm::LavaQwen4exp, X::Lava.LavaArray, name::String, tag::Symbol, own::Bool; xt=nothing)
    W = _q4x_dev(dm, name)
    Y = _q4x_buf(dm, tag, (size(X, 1), size(W, 1)), own)
    return _q4x_gemm!(Y, X, W; xt)
end

# Launch helper: kernel f on the backend of ref, n work items, n appended as
# the kernel's last argument for its bounds guard.
function _q4x_run!(f, ref, n::Int, args...)
    n > 0 || return nothing
    f(KA.get_backend(ref))(args..., n; ndrange=n, workgroupsize=_LH_WG)
    return nothing
end

_q4x_dtap!(::Nothing, name::String, x) = nothing
_q4x_dtap!(taps, name::String, x) = (taps[name] = Array(x); nothing)

# --- kernels ----------------------------------------------------------------

# RMS norm over contiguous groups of nw columns, one work item per (token, group).
@kernel cpu=false function _q4x_group_rms_kernel!(y, x, w, nw::Int, T::Int, eps::Float32, shared::Bool, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    base = ((i - 1) ÷ T) * nw
    acc = 0.0f0
    for c in 1:nw
        acc += x[t, base+c] * x[t, base+c]
    end
    r = 1.0f0 / sqrt(acc / Float32(nw) + eps)
    for c in 1:nw
        y[t, base+c] = (x[t, base+c] * r) * w[shared ? c : base+c]
    end
end

# Lock-free one-subgroup-per-(token, group) RMS norm for wide groups (nw >= 64).
@kernel cpu=false function _q4x_group_rms_sg_kernel!(y, x, w, nw::Int, T::Int, ngrp::Int, eps::Float32, shared::Bool)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    gid = (g - 1) * (_LQ8_LANES ÷ sgs) + sgid
    gid < T * ngrp || return
    t = gid % T + 1
    base = (gid ÷ T) * nw
    acc = 0.0f0
    c = lane + 1
    while c <= nw
        v = x[t, base+c]
        acc += v * v
        c += sgs
    end
    red = Lava.subgroup_add(acc)
    r = 1.0f0 / sqrt(red / Float32(nw) + eps)
    c = lane + 1
    while c <= nw
        y[t, base+c] = (x[t, base+c] * r) * w[shared ? c : base+c]
        c += sgs
    end
end

# Register-resident F32 GDN recurrence for dk == 128 on 32-lane subgroups.
@kernel cpu=false function _q4x_gdn_fast_kernel!(
    out, q, k, v, g, beta, state,
    nk::Int, nv::Int, group::Int, seq::Int, l2norm::Bool, v_head_tiled::Bool,
)
    lane = Int(Lava.subgroup_lane())
    gid = @index(Group, Linear)
    hh = (gid - 1) % nv + 1
    j = (gid - 1) ÷ nv + 1
    h = v_head_tiled ? (hh - 1) % nk + 1 : (hh - 1) ÷ group + 1
    d1 = lane + 1
    d2 = lane + 33
    d3 = lane + 65
    d4 = lane + 97
    s1 = state[hh, d1, j]
    s2 = state[hh, d2, j]
    s3 = state[hh, d3, j]
    s4 = state[hh, d4, j]
    inv_sqrt_dk = 1.0f0 / sqrt(128.0f0)
    for t in 1:seq
        q1 = q[t, h, d1]; q2 = q[t, h, d2]; q3 = q[t, h, d3]; q4 = q[t, h, d4]
        k1 = k[t, h, d1]; k2 = k[t, h, d2]; k3 = k[t, h, d3]; k4 = k[t, h, d4]
        if l2norm
            sq = Lava.subgroup_add(q1 * q1 + q2 * q2 + q3 * q3 + q4 * q4)
            sk = Lava.subgroup_add(k1 * k1 + k2 * k2 + k3 * k3 + k4 * k4)
            iq = inv_sqrt_dk / sqrt(sq + 1.0f-6)
            ik = 1.0f0 / sqrt(sk + 1.0f-6)
        else
            iq = inv_sqrt_dk
            ik = 1.0f0
        end
        q1 *= iq; q2 *= iq; q3 *= iq; q4 *= iq
        k1 *= ik; k2 *= ik; k3 *= ik; k4 *= ik
        dt = exp(g[t, hh])
        s1 *= dt; s2 *= dt; s3 *= dt; s4 *= dt
        kv = Lava.subgroup_add(s1 * k1 + s2 * k2 + s3 * k3 + s4 * k4)
        delta = (v[t, hh, j] - kv) * beta[t, hh]
        s1 += k1 * delta; s2 += k2 * delta; s3 += k3 * delta; s4 += k4 * delta
        acc = Lava.subgroup_add(s1 * q1 + s2 * q2 + s3 * q3 + s4 * q4)
        lane == 0 && (out[t, hh, j] = acc)
    end
    state[hh, d1, j] = s1
    state[hh, d2, j] = s2
    state[hh, d3, j] = s3
    state[hh, d4, j] = s4
end

function _q4x_gdn_fast!(out, q, k, v, g, beta, state; l2norm::Bool=true, v_head_tiled::Bool=true, seq::Int=size(q, 1))
    nk, dk = size(q, 2), size(q, 3)
    nv, dv = size(v, 2), size(v, 3)
    if dk == 128 && Int(Lava.device_subgroup_size()) == 32
        _q4x_gdn_fast_kernel!(KA.get_backend(q))(
            out, q, k, v, g, beta, state,
            Int(nk), Int(nv), Int(nv ÷ nk), Int(seq), l2norm, v_head_tiled;
            ndrange=32 * nv * dv,
            workgroupsize=(32,),
        )
        return out
    end
    seq == size(q, 1) || error("_q4x_gdn_fast!: partial seq=$seq requires dk==128 fast kernel")
    return _lava_gdn_reference!(out, q, k, v, g, beta, state; l2norm, v_head_tiled)
end

# Lock-free subgroup GDN head RMS norm + gate + merge (zero @localmem, zero barriers).
@kernel cpu=false function _q4x_gdn_gnorm_sg_kernel!(
    merged, core, z, norm_w, nv::Int, dv::Int, T::Int, eps::Float32, sigmoid::Bool
)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    gi = (g - 1) * (_LQ8_LANES ÷ sgs) + sgid + 1
    gi <= T * nv || return
    hh = (gi - 1) % nv + 1
    t = (gi - 1) ÷ nv + 1
    acc = 0.0f0
    j = lane + 1
    while j <= dv
        c = core[t, hh, j]
        acc += c * c
        j += sgs
    end
    ss = Lava.subgroup_add(acc)
    inv = 1.0f0 / sqrt(ss / Float32(dv) + eps)
    base = (hh - 1) * dv
    j = lane + 1
    while j <= dv
        zv = z[t, base+j]
        gate = sigmoid ? 1.0f0 / (1.0f0 + exp(-zv)) : zv / (1.0f0 + exp(-zv))
        merged[t, base+j] = (core[t, hh, j] * inv) * norm_w[j] * gate
        j += sgs
    end
end

# Coalesced 1-row dot kernel reading transposed XT (NE, T) against vector w (NE).
@kernel cpu=false function _q4x_row_dot_xt_kernel!(sg, xt, w, T::Int, NE::Int)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    t = (g - 1) * (_LQ8_LANES ÷ sgs) + sgid + 1
    t <= T || return
    acc = 0.0f0
    xb = (t - 1) * NE
    c = lane + 1
    while c <= NE
        acc += xt[xb+c] * w[c]
        c += sgs
    end
    red = Lava.subgroup_add(acc)
    lane == 0 && (sg[t] = red)
end

# mixed[t, c] = sum_s xn[t, c+NE*s] * sigm(gate[t, c+NE*s]) / HC
@kernel cpu=false function _q4x_hc_mix_kernel!(mixed, xn, gate, T::Int, NE::Int, HC::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    c = (i - 1) ÷ T + 1
    acc = 0.0f0
    for s in 0:(HC-1)
        j = c + NE * s
        acc += xn[t, j] * (1.0f0 / (1.0f0 + exp(-gate[t, j])))
    end
    mixed[t, c] = acc / Float32(HC)
end

# Fused Q8_0 hc_down_inject + silu(/HC) + inj split for T=1 (zero shmem, zero xt transpose).
@kernel cpu=false function _q4x_hc_dn_inj_split_q8_t1_kernel!(
    lo, inj, QS, D, xn, n_lo::Int, HC::Int, ne0::Int, nrows::Int
)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    r = (g - 1) * (_LQ8_LANES ÷ sgs) + sgid + 1
    r <= nrows || return
    nw = ne0 >> 2
    qoff = (r - 1) * nw
    doff = (r - 1) * (ne0 >> 5)
    acc = 0.0f0
    w = lane
    @inbounds while w < nw
        q0 = QS[qoff + w + 1]
        d0 = D[doff + (w >> 3) + 1]
        e = 4 * w + 1
        acc += d0 * (
            _lq8_i8(q0, 0) * xn[e] +
            _lq8_i8(q0, 1) * xn[e + 1] +
            _lq8_i8(q0, 2) * xn[e + 2] +
            _lq8_i8(q0, 3) * xn[e + 3]
        )
        w += sgs
    end
    red = Lava.subgroup_add(acc)
    if lane == 0
        @inbounds if r <= n_lo
            v = red / Float32(HC)
            lo[1, r] = v / (1.0f0 + exp(-v))
        else
            inj[1, r - n_lo] = red
        end
    end
end

# Fused Q8_0 hc_down_inject + silu(/HC) + inj split reading column-major xn (T, ne0) via shmem.
@kernel cpu=false function _q4x_hc_dn_inj_split_q8_shmem_kernel!(
    lo, inj, QS, D, xn, n_lo::Int, HC::Int, ne0::Int, nrows::Int, T::Int, t0::Int, ::Val{TB}
) where {TB}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    r = (g - 1) * 8 + wid + 1
    valid = r <= nrows
    xs = @localmem Float32 (TB * 256,)
    accs = _lq_tzero(Val(TB))
    nsb = ne0 >> 8
    nw = ne0 >> 2
    qoff = (r - 1) * nw
    doff = (r - 1) * (ne0 >> 5)
    tt = (tl - 1) & (TB - 1)
    cc0 = (tl - 1) >> (TB == 4 ? 2 : 3)
    cstep = 256 ÷ TB
    niter = TB
    t_glob = t0 + tt
    sb = 0
    @inbounds while sb < nsb
        cbase = sb * 256
        m = 0
        while m < niter
            col = cc0 + cstep * m
            xs[tt * 256 + col + 1] = t_glob <= T ? xn[t_glob, cbase + col + 1] : 0.0f0
            m += 1
        end
        @synchronize()
        if valid
            w0 = (sb << 6) + lane
            w1 = w0 + 32
            q0 = QS[qoff + w0 + 1]
            d0 = D[doff + (w0 >> 3) + 1]
            accs = _lq_tq8_fma_xt(accs, d0 * _lq8_i8(q0, 0), d0 * _lq8_i8(q0, 1), d0 * _lq8_i8(q0, 2), d0 * _lq8_i8(q0, 3), xs, 4 * lane, 256)
            q1 = QS[qoff + w1 + 1]
            d1 = D[doff + (w1 >> 3) + 1]
            accs = _lq_tq8_fma_xt(accs, d1 * _lq8_i8(q1, 0), d1 * _lq8_i8(q1, 1), d1 * _lq8_i8(q1, 2), d1 * _lq8_i8(q1, 3), xs, 4 * (lane + 32), 256)
        end
        @synchronize()
        sb += 1
    end
    inv_hc = 1.0f0 / Float32(HC)
    if TB == 4
        r1 = Lava.subgroup_add(accs[1]); r2 = Lava.subgroup_add(accs[2])
        r3 = Lava.subgroup_add(accs[3]); r4 = Lava.subgroup_add(accs[4])
        if valid && lane == 0
            @inbounds if r <= n_lo
                v1 = r1 * inv_hc; v2 = r2 * inv_hc; v3 = r3 * inv_hc; v4 = r4 * inv_hc
                t0 <= T     && (lo[t0,     r] = v1 / (1.0f0 + exp(-v1)))
                t0 + 1 <= T && (lo[t0 + 1, r] = v2 / (1.0f0 + exp(-v2)))
                t0 + 2 <= T && (lo[t0 + 2, r] = v3 / (1.0f0 + exp(-v3)))
                t0 + 3 <= T && (lo[t0 + 3, r] = v4 / (1.0f0 + exp(-v4)))
            else
                ir = r - n_lo
                t0 <= T     && (inj[t0,     ir] = r1)
                t0 + 1 <= T && (inj[t0 + 1, ir] = r2)
                t0 + 2 <= T && (inj[t0 + 2, ir] = r3)
                t0 + 3 <= T && (inj[t0 + 3, ir] = r4)
            end
        end
    else
        r1 = Lava.subgroup_add(accs[1]); r2 = Lava.subgroup_add(accs[2])
        r3 = Lava.subgroup_add(accs[3]); r4 = Lava.subgroup_add(accs[4])
        r5 = Lava.subgroup_add(accs[5]); r6 = Lava.subgroup_add(accs[6])
        r7 = Lava.subgroup_add(accs[7]); r8 = Lava.subgroup_add(accs[8])
        if valid && lane == 0
            @inbounds if r <= n_lo
                v1 = r1 * inv_hc; v2 = r2 * inv_hc; v3 = r3 * inv_hc; v4 = r4 * inv_hc
                v5 = r5 * inv_hc; v6 = r6 * inv_hc; v7 = r7 * inv_hc; v8 = r8 * inv_hc
                t0 <= T     && (lo[t0,     r] = v1 / (1.0f0 + exp(-v1)))
                t0 + 1 <= T && (lo[t0 + 1, r] = v2 / (1.0f0 + exp(-v2)))
                t0 + 2 <= T && (lo[t0 + 2, r] = v3 / (1.0f0 + exp(-v3)))
                t0 + 3 <= T && (lo[t0 + 3, r] = v4 / (1.0f0 + exp(-v4)))
                t0 + 4 <= T && (lo[t0 + 4, r] = v5 / (1.0f0 + exp(-v5)))
                t0 + 5 <= T && (lo[t0 + 5, r] = v6 / (1.0f0 + exp(-v6)))
                t0 + 6 <= T && (lo[t0 + 6, r] = v7 / (1.0f0 + exp(-v7)))
                t0 + 7 <= T && (lo[t0 + 7, r] = v8 / (1.0f0 + exp(-v8)))
            else
                ir = r - n_lo
                t0 <= T     && (inj[t0,     ir] = r1)
                t0 + 1 <= T && (inj[t0 + 1, ir] = r2)
                t0 + 2 <= T && (inj[t0 + 2, ir] = r3)
                t0 + 3 <= T && (inj[t0 + 3, ir] = r4)
                t0 + 4 <= T && (inj[t0 + 4, ir] = r5)
                t0 + 5 <= T && (inj[t0 + 5, ir] = r6)
                t0 + 6 <= T && (inj[t0 + 6, ir] = r7)
                t0 + 7 <= T && (inj[t0 + 7, ir] = r8)
            end
        end
    end
end

# Fused Q8_0 hc_up + hc_mix for T=1 (zero shmem, zero gate buffer, zero xt transpose).
@kernel cpu=false function _q4x_hc_up_mix_q8_t1_kernel!(
    mixed, QS, D, lo, xn, NE::Int, HC::Int
)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    c = (g - 1) * (_LQ8_LANES ÷ sgs) + sgid + 1
    c <= NE || return
    k0 = 8 * lane + 1
    @inbounds begin
        l0 = lo[1, k0];     l1 = lo[1, k0 + 1]; l2 = lo[1, k0 + 2]; l3 = lo[1, k0 + 3]
        l4 = lo[1, k0 + 4]; l5 = lo[1, k0 + 5]; l6 = lo[1, k0 + 6]; l7 = lo[1, k0 + 7]
    end
    mix = 0.0f0
    for s in 0:(HC - 1)
        r = c + NE * s
        qoff = (r - 1) * 64
        doff = (r - 1) * 8
        @inbounds begin
            q0 = QS[qoff + 2 * lane + 1]
            q1 = QS[qoff + 2 * lane + 2]
            d0 = D[doff + (lane >> 2) + 1]
        end
        acc = d0 * (
            _lq8_i8(q0, 0) * l0 + _lq8_i8(q0, 1) * l1 + _lq8_i8(q0, 2) * l2 + _lq8_i8(q0, 3) * l3 +
            _lq8_i8(q1, 0) * l4 + _lq8_i8(q1, 1) * l5 + _lq8_i8(q1, 2) * l6 + _lq8_i8(q1, 3) * l7
        )
        gv = Lava.subgroup_add(acc)
        if lane == 0
            @inbounds mix += xn[1, r] * (1.0f0 / (1.0f0 + exp(-gv)))
        end
    end
    lane == 0 && (@inbounds mixed[1, c] = mix / Float32(HC))
end

# Fused Q8_0 hc_up + hc_mix for T >= 2 loading lo (TB x 256) into shmem once per token tile.
@kernel cpu=false function _q4x_hc_up_mix_q8_shmem_kernel!(
    mixed, QS, D, lo, xn, NE::Int, HC::Int, T::Int, t0::Int, ::Val{TB}
) where {TB}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    wid = (tl - 1) >> 5
    lane = (tl - 1) & 31
    c = (g - 1) * 8 + wid + 1
    valid = c <= NE
    ls = @localmem Float32 (TB * 256,)
    tt = (tl - 1) & (TB - 1)
    cc0 = (tl - 1) >> (TB == 4 ? 2 : 3)
    cstep = 256 ÷ TB
    niter = TB
    t_glob = t0 + tt
    @inbounds begin
        m = 0
        while m < niter
            col = cc0 + cstep * m
            ls[tt * 256 + col + 1] = t_glob <= T ? lo[t_glob, col + 1] : 0.0f0
            m += 1
        end
    end
    @synchronize()
    if valid
        inv_hc = 1.0f0 / Float32(HC)
        if TB == 4
            m1 = 0.0f0; m2 = 0.0f0; m3 = 0.0f0; m4 = 0.0f0
            for s in 0:(HC - 1)
                r = c + NE * s
                qoff = (r - 1) * 64
                doff = (r - 1) * 8
                @inbounds begin
                    q0 = QS[qoff + 2 * lane + 1]
                    q1 = QS[qoff + 2 * lane + 2]
                    d0 = D[doff + (lane >> 2) + 1]
                end
                accs = _lq_tzero(Val(4))
                accs = _lq_tq8_fma_xt(accs, d0 * _lq8_i8(q0, 0), d0 * _lq8_i8(q0, 1), d0 * _lq8_i8(q0, 2), d0 * _lq8_i8(q0, 3), ls, 8 * lane, 256)
                accs = _lq_tq8_fma_xt(accs, d0 * _lq8_i8(q1, 0), d0 * _lq8_i8(q1, 1), d0 * _lq8_i8(q1, 2), d0 * _lq8_i8(q1, 3), ls, 8 * lane + 4, 256)
                r1 = Lava.subgroup_add(accs[1]); r2 = Lava.subgroup_add(accs[2])
                r3 = Lava.subgroup_add(accs[3]); r4 = Lava.subgroup_add(accs[4])
                if lane == 0
                    @inbounds begin
                        t0 <= T     && (m1 += xn[t0,     r] * (1.0f0 / (1.0f0 + exp(-r1))))
                        t0 + 1 <= T && (m2 += xn[t0 + 1, r] * (1.0f0 / (1.0f0 + exp(-r2))))
                        t0 + 2 <= T && (m3 += xn[t0 + 2, r] * (1.0f0 / (1.0f0 + exp(-r3))))
                        t0 + 3 <= T && (m4 += xn[t0 + 3, r] * (1.0f0 / (1.0f0 + exp(-r4))))
                    end
                end
            end
            if lane == 0
                @inbounds begin
                    t0 <= T     && (mixed[t0,     c] = m1 * inv_hc)
                    t0 + 1 <= T && (mixed[t0 + 1, c] = m2 * inv_hc)
                    t0 + 2 <= T && (mixed[t0 + 2, c] = m3 * inv_hc)
                    t0 + 3 <= T && (mixed[t0 + 3, c] = m4 * inv_hc)
                end
            end
        else
            m1 = 0.0f0; m2 = 0.0f0; m3 = 0.0f0; m4 = 0.0f0
            m5 = 0.0f0; m6 = 0.0f0; m7 = 0.0f0; m8 = 0.0f0
            for s in 0:(HC - 1)
                r = c + NE * s
                qoff = (r - 1) * 64
                doff = (r - 1) * 8
                @inbounds begin
                    q0 = QS[qoff + 2 * lane + 1]
                    q1 = QS[qoff + 2 * lane + 2]
                    d0 = D[doff + (lane >> 2) + 1]
                end
                accs = _lq_tzero(Val(8))
                accs = _lq_tq8_fma_xt(accs, d0 * _lq8_i8(q0, 0), d0 * _lq8_i8(q0, 1), d0 * _lq8_i8(q0, 2), d0 * _lq8_i8(q0, 3), ls, 8 * lane, 256)
                accs = _lq_tq8_fma_xt(accs, d0 * _lq8_i8(q1, 0), d0 * _lq8_i8(q1, 1), d0 * _lq8_i8(q1, 2), d0 * _lq8_i8(q1, 3), ls, 8 * lane + 4, 256)
                r1 = Lava.subgroup_add(accs[1]); r2 = Lava.subgroup_add(accs[2])
                r3 = Lava.subgroup_add(accs[3]); r4 = Lava.subgroup_add(accs[4])
                r5 = Lava.subgroup_add(accs[5]); r6 = Lava.subgroup_add(accs[6])
                r7 = Lava.subgroup_add(accs[7]); r8 = Lava.subgroup_add(accs[8])
                if lane == 0
                    @inbounds begin
                        t0 <= T     && (m1 += xn[t0,     r] * (1.0f0 / (1.0f0 + exp(-r1))))
                        t0 + 1 <= T && (m2 += xn[t0 + 1, r] * (1.0f0 / (1.0f0 + exp(-r2))))
                        t0 + 2 <= T && (m3 += xn[t0 + 2, r] * (1.0f0 / (1.0f0 + exp(-r3))))
                        t0 + 3 <= T && (m4 += xn[t0 + 3, r] * (1.0f0 / (1.0f0 + exp(-r4))))
                        t0 + 4 <= T && (m5 += xn[t0 + 4, r] * (1.0f0 / (1.0f0 + exp(-r5))))
                        t0 + 5 <= T && (m6 += xn[t0 + 5, r] * (1.0f0 / (1.0f0 + exp(-r6))))
                        t0 + 6 <= T && (m7 += xn[t0 + 6, r] * (1.0f0 / (1.0f0 + exp(-r7))))
                        t0 + 7 <= T && (m8 += xn[t0 + 7, r] * (1.0f0 / (1.0f0 + exp(-r8))))
                    end
                end
            end
            if lane == 0
                @inbounds begin
                    t0 <= T     && (mixed[t0,     c] = m1 * inv_hc)
                    t0 + 1 <= T && (mixed[t0 + 1, c] = m2 * inv_hc)
                    t0 + 2 <= T && (mixed[t0 + 2, c] = m3 * inv_hc)
                    t0 + 3 <= T && (mixed[t0 + 3, c] = m4 * inv_hc)
                    t0 + 4 <= T && (mixed[t0 + 4, c] = m5 * inv_hc)
                    t0 + 5 <= T && (mixed[t0 + 5, c] = m6 * inv_hc)
                    t0 + 6 <= T && (mixed[t0 + 6, c] = m7 * inv_hc)
                    t0 + 7 <= T && (mixed[t0 + 7, c] = m8 * inv_hc)
                end
            end
        end
    end
end

# y[t, c+NE*s] = res + out[t, c] * 2*sigm(inj[t, s+1] / HC). fc = 3 swaps the
# stream index of inj, fc = 4 drops the factor 2 (negative controls only).
@kernel cpu=false function _q4x_hc_combine_kernel!(y, res, out, inj, T::Int, NE::Int, HC::Int, fc::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    c = (i - 1) ÷ T + 1
    ov = out[t, c]
    inv_hc = 1.0f0 / Float32(HC)
    for s in 0:(HC-1)
        ss = fc == 3 ? HC - 1 - s : s
        sg = 1.0f0 / (1.0f0 + exp(-inj[t, ss+1] * inv_hc))
        w = fc == 4 ? sg : 2.0f0 * sg
        r = c + NE * s
        y[t, r] = res[t, r] + ov * w
    end
end

# PLE gate per (token, stream): sc = <key_s, qry_s> / sqrt(NE),
# gate = sigm(sign(sc) * sqrt(max(|sc|, 1e-6))), gated = val * gate.
@kernel cpu=false function _q4x_ple_gate_kernel!(gate, gated, key, qry, val, T::Int, NE::Int, HC::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    s = (i - 1) ÷ T
    acc = 0.0f0
    for c in 1:NE
        j = c + NE * s
        acc += key[t, j] * qry[t, j]
    end
    sc = acc / sqrt(Float32(NE))
    gv = 1.0f0 / (1.0f0 + exp(-(sign(sc) * sqrt(max(abs(sc), 1.0f-6)))))
    gate[t, s+1] = gv
    for c in 1:NE
        gated[t, c+NE*s] = val[t, c] * gv
    end
end

# Depthwise causal conv over [hist; x] with dilation dil: y[t, c] reads
# xx[H+t-(k-1-p)*dil, c], where xx = [hist; x] and H = (k-1)*dil. The old
# history is only read here, so the caller writes the new one separately.
@kernel cpu=false function _q4x_conv_kernel!(y, hist, x, w, H::Int, T::Int, C::Int, k::Int, dil::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    c = (i - 1) ÷ T + 1
    acc = 0.0f0
    for p in 0:(k-1)
        j = H + t - (k - 1 - p) * dil
        # Both loads are clamped and taken unconditionally, then the scalar is
        # selected. A select between two different buffers does not compile
        # to a valid device access (it lost the Vulkan device on Lava).
        hv = hist[min(max(j, 1), H), c]
        xv = x[min(max(j - H, 1), T), c]
        acc += w[p+1+k*(c-1)] * (j <= H ? hv : xv)
    end
    y[t, c] = acc
end

# Last H rows of [hist; x]: the next conv history.
@kernel cpu=false function _q4x_hist_kernel!(newh, hist, x, H::Int, T::Int, C::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    r = (i - 1) % H + 1
    c = (i - 1) ÷ H + 1
    j = T + r
    hv = hist[min(max(j, 1), H), c]
    xv = x[min(max(j - H, 1), T), c]
    newh[r, c] = j <= H ? hv : xv
end

# GDN log decay with the qwen4exp convention: sp = softplus(alpha + dt),
# g = sp * A with A used directly (the qwen35 path uses -exp(A_log)).
@kernel cpu=false function _q4x_gdn_gate_kernel!(sp, g, alpha, dt, A, T::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    h = (i - 1) ÷ T + 1
    x = alpha[t, h] + dt[h]
    s = x > 20.0f0 ? x : log(1.0f0 + exp(x))
    sp[t, h] = s
    g[t, h] = s * A[h]
end

# Conv output columns to q (T, nk, dk), k (T, nk, dk), v (T, nv, dv); column
# index d + dk*(h-1) within each block.
@kernel cpu=false function _q4x_qkv_split_kernel!(qd, kd, vd, c, T::Int, nk::Int, dk::Int, nv::Int, dv::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    col = (i - 1) ÷ T + 1
    nq = nk * dk
    if col <= nq
        h = (col - 1) ÷ dk + 1
        d = (col - 1) % dk + 1
        qd[t, h, d] = c[t, col]
    elseif col <= 2 * nq
        cc = col - nq
        h = (cc - 1) ÷ dk + 1
        d = (cc - 1) % dk + 1
        kd[t, h, d] = c[t, col]
    else
        cc = col - 2 * nq
        h = (cc - 1) ÷ dv + 1
        d = (cc - 1) % dv + 1
        vd[t, h, d] = c[t, col]
    end
end

# Interleaved q/gate split: head h uses columns 2h*HD+1 .. 2h*HD+HD for q and
# the next HD for the output gate.
@kernel cpu=false function _q4x_qgate_split_kernel!(qd, gt, qf, HD::Int, T::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    col = (i - 1) ÷ T + 1
    h = (col - 1) ÷ HD
    d = (col - 1) % HD + 1
    qd[t, col] = qf[t, 2 * h * HD + d]
    gt[t, col] = qf[t, 2 * h * HD + HD + d]
end

# NeoX rotation of the first n_rot dims of each head, positions p0+t-1.
@kernel cpu=false function _q4x_rope_kernel!(x, freq, nh::Int, hd::Int, half::Int, T::Int, p0::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    r = (i - 1) ÷ T
    hh = r % nh
    ii = r ÷ nh
    θ = Float32(p0 + t - 1) * freq[ii+1]
    c = cos(θ)
    s = sin(θ)
    a = hh * hd + ii + 1
    b = a + half
    x1 = x[t, a]
    x2 = x[t, b]
    x[t, a] = x1 * c - x2 * s
    x[t, b] = x1 * s + x2 * c
end

# Subgroup online-softmax causal GQA attention for HD <= 256: one 64-lane
# workgroup per (token, head), keeping q and accumulators in registers and
# reading K/V in a single pass.
@kernel cpu=false function _q4x_attn_sg_kernel!(o, q, K, V, scale::Float32, grp::Int, HD::Int, p0::Int, T::Int)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    t = (g - 1) % T + 1
    h = (g - 1) ÷ T
    kb = (h ÷ grp) * HD
    qb = h * HD
    lim = p0 + t
    part = @localmem Float32 (64,)
    sgs = Lava.subgroup_size()
    sgid = (tl - 1) ÷ sgs
    nsg = 64 ÷ sgs
    lane0 = Lava.subgroup_lane() == 0
    d1 = tl
    d2 = tl + 64
    d3 = tl + 128
    d4 = tl + 192
    q1 = d1 <= HD ? q[t, qb+d1] : 0.0f0
    q2 = d2 <= HD ? q[t, qb+d2] : 0.0f0
    q3 = d3 <= HD ? q[t, qb+d3] : 0.0f0
    q4 = d4 <= HD ? q[t, qb+d4] : 0.0f0
    o1 = 0.0f0
    o2 = 0.0f0
    o3 = 0.0f0
    o4 = 0.0f0
    mx = -Inf32
    z = 0.0f0
    for u in 1:lim
        k1 = d1 <= HD ? K[u, kb+d1] : 0.0f0
        k2 = d2 <= HD ? K[u, kb+d2] : 0.0f0
        k3 = d3 <= HD ? K[u, kb+d3] : 0.0f0
        k4 = d4 <= HD ? K[u, kb+d4] : 0.0f0
        red = Lava.subgroup_add(q1 * k1 + q2 * k2 + q3 * k3 + q4 * k4)
        if lane0
            part[sgid+1] = red
        end
        @synchronize
        tot = 0.0f0
        for i in 1:nsg
            tot += part[i]
        end
        sc = tot * scale
        new_mx = max(mx, sc)
        alpha = u == 1 ? 0.0f0 : exp(mx - new_mx)
        w = exp(sc - new_mx)
        z = z * alpha + w
        mx = new_mx
        v1 = d1 <= HD ? V[u, kb+d1] : 0.0f0
        v2 = d2 <= HD ? V[u, kb+d2] : 0.0f0
        v3 = d3 <= HD ? V[u, kb+d3] : 0.0f0
        v4 = d4 <= HD ? V[u, kb+d4] : 0.0f0
        o1 = o1 * alpha + w * v1
        o2 = o2 * alpha + w * v2
        o3 = o3 * alpha + w * v3
        o4 = o4 * alpha + w * v4
        @synchronize
    end
    invz = 1.0f0 / z
    d1 <= HD && (o[t, qb+d1] = o1 * invz)
    d2 <= HD && (o[t, qb+d2] = o2 * invz)
    d3 <= HD && (o[t, qb+d3] = o3 * invz)
    d4 <= HD && (o[t, qb+d4] = o4 * invz)
end

# Control-buffer variants for Lava.capture/replay! at T=1 (read p0 = Int(ctrl[1])).
@kernel cpu=false function _q4x_rope_ctrl_kernel!(x, freq, ctrl, nh::Int, hd::Int, half::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    p0 = Int(ctrl[1])
    hh = (i - 1) % nh
    ii = (i - 1) ÷ nh
    θ = Float32(p0) * freq[ii+1]
    c = cos(θ)
    s = sin(θ)
    a = hh * hd + ii + 1
    b = a + half
    x1 = x[1, a]
    x2 = x[1, b]
    x[1, a] = x1 * c - x2 * s
    x[1, b] = x1 * s + x2 * c
end

@kernel cpu=false function _q4x_kv_write_row_ctrl_kernel!(dst, src, ctrl, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    p0 = Int(ctrl[1])
    dst[p0 + 1, i] = src[1, i]
end

@kernel cpu=false function _q4x_attn_sg_ctrl_kernel!(o, q, K, V, ctrl, scale::Float32, grp::Int, HD::Int)
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    h = g - 1
    kb = (h ÷ grp) * HD
    qb = h * HD
    lim = Int(ctrl[1]) + 1
    part = @localmem Float32 (64,)
    sgs = Lava.subgroup_size()
    sgid = (tl - 1) ÷ sgs
    nsg = 64 ÷ sgs
    lane0 = Lava.subgroup_lane() == 0
    d1 = tl
    d2 = tl + 64
    d3 = tl + 128
    d4 = tl + 192
    q1 = d1 <= HD ? q[1, qb+d1] : 0.0f0
    q2 = d2 <= HD ? q[1, qb+d2] : 0.0f0
    q3 = d3 <= HD ? q[1, qb+d3] : 0.0f0
    q4 = d4 <= HD ? q[1, qb+d4] : 0.0f0
    o1 = 0.0f0
    o2 = 0.0f0
    o3 = 0.0f0
    o4 = 0.0f0
    mx = -Inf32
    z = 0.0f0
    for u in 1:lim
        k1 = d1 <= HD ? K[u, kb+d1] : 0.0f0
        k2 = d2 <= HD ? K[u, kb+d2] : 0.0f0
        k3 = d3 <= HD ? K[u, kb+d3] : 0.0f0
        k4 = d4 <= HD ? K[u, kb+d4] : 0.0f0
        red = Lava.subgroup_add(q1 * k1 + q2 * k2 + q3 * k3 + q4 * k4)
        if lane0
            part[sgid+1] = red
        end
        @synchronize
        tot = 0.0f0
        for i in 1:nsg
            tot += part[i]
        end
        sc = tot * scale
        new_mx = max(mx, sc)
        alpha = u == 1 ? 0.0f0 : exp(mx - new_mx)
        w = exp(sc - new_mx)
        z = z * alpha + w
        mx = new_mx
        v1 = d1 <= HD ? V[u, kb+d1] : 0.0f0
        v2 = d2 <= HD ? V[u, kb+d2] : 0.0f0
        v3 = d3 <= HD ? V[u, kb+d3] : 0.0f0
        v4 = d4 <= HD ? V[u, kb+d4] : 0.0f0
        o1 = o1 * alpha + w * v1
        o2 = o2 * alpha + w * v2
        o3 = o3 * alpha + w * v3
        o4 = o4 * alpha + w * v4
        @synchronize
    end
    invz = 1.0f0 / z
    d1 <= HD && (o[1, qb+d1] = o1 * invz)
    d2 <= HD && (o[1, qb+d2] = o2 * invz)
    d3 <= HD && (o[1, qb+d3] = o3 * invz)
    d4 <= HD && (o[1, qb+d4] = o4 * invz)
end

@kernel cpu=false function _q4x_copy_f32_kernel!(dst, src, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    dst[i] = src[i]
end

# Causal GQA attention fallback for HD > 256 (1-pass online FlashAttention softmax:
# reads K once instead of 3x).
@kernel cpu=false function _q4x_attn_kernel!(o, q, K, V, scale::Float32, grp::Int, HD::Int, p0::Int, T::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    h = (i - 1) ÷ T
    kb = (h ÷ grp) * HD
    qb = h * HD
    lim = p0 + t
    mx = -Inf32
    z = 0.0f0
    for d in 1:HD
        o[t, qb+d] = 0.0f0
    end
    for u in 1:lim
        sc = 0.0f0
        for d in 1:HD
            sc += q[t, qb+d] * K[u, kb+d]
        end
        s = sc * scale
        mx_new = max(mx, s)
        alpha = mx == -Inf32 ? 0.0f0 : exp(mx - mx_new)
        w = exp(s - mx_new)
        z = z * alpha + w
        for d in 1:HD
            o[t, qb+d] = o[t, qb+d] * alpha + w * V[u, kb+d]
        end
        mx = mx_new
    end
    invz = 1.0f0 / z
    for d in 1:HD
        o[t, qb+d] *= invz
    end
end

# Append-only KV slab helpers: write new rows [p0+1 .. p0+T] without reallocating or copying [1..p0].
@kernel cpu=false function _q4x_kv_write_rows_kernel!(dst, src, p0::Int, T::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    c = (i - 1) ÷ T + 1
    dst[p0 + t, c] = src[t, c]
end

@kernel cpu=false function _q4x_kv_copy_rows_kernel!(dst, src, p0::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    r = (i - 1) % p0 + 1
    c = (i - 1) ÷ p0 + 1
    dst[r, c] = src[r, c]
end

@kernel cpu=false function _q4x_hc_split_silu_kernel!(lo, inj, src, n1::Int, HC::Int, T::Int, n_tot::Int)
    i = @index(Global, Linear)
    i <= n_tot || return
    t = (i - 1) % T + 1
    col = (i - 1) ÷ T + 1
    if col <= n1
        x = src[t, col] / Float32(HC)
        lo[t, col] = x / (1.0f0 + exp(-x))
    else
        inj[t, col - n1] = src[t, col]
    end
end

@kernel cpu=false function _q4x_silu_div_kernel!(y, x, scale::Float32, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    v = x[i] * scale
    y[i] = v / (1.0f0 + exp(-v))
end

@kernel cpu=false function _q4x_gdn_ba_gate_kernel!(sp, g, beta, ba, dt, A, nv::Int, T::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    h = (i - 1) ÷ T + 1
    beta[t, h] = 1.0f0 / (1.0f0 + exp(-ba[t, h]))
    x = ba[t, nv+h] + dt[h]
    s = x > 20.0f0 ? x : log(1.0f0 + exp(x))
    sp[t, h] = s
    g[t, h] = s * A[h]
end

@kernel cpu=false function _q4x_qkv_silu_split_kernel!(
    qd, kd, vd, c, craw, write_c::Bool, T::Int, nk::Int, dk::Int, nv::Int, dv::Int, n::Int
)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    col = (i - 1) ÷ T + 1
    v = craw[t, col]
    s = v / (1.0f0 + exp(-v))
    write_c && (c[t, col] = s)
    nq = nk * dk
    if col <= nq
        h = (col - 1) ÷ dk + 1
        d = (col - 1) % dk + 1
        qd[t, h, d] = s
    elseif col <= 2 * nq
        cc = col - nq
        h = (cc - 1) ÷ dk + 1
        d = (cc - 1) % dk + 1
        kd[t, h, d] = s
    else
        cc = col - 2 * nq
        h = (cc - 1) ÷ dv + 1
        d = (cc - 1) % dv + 1
        vd[t, h, d] = s
    end
end

@kernel cpu=false function _q4x_attn_outgate_kernel!(og, o, gt, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    og[i] = o[i] * (1.0f0 / (1.0f0 + exp(-gt[i])))
end

@kernel cpu=false function _q4x_swiglu_kernel!(act, gs, us, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    g = gs[i]
    act[i] = (g / (1.0f0 + exp(-g))) * us[i]
end

@kernel cpu=false function _q4x_ple_out_kernel!(out, conv_out, res, gated, conv, write_conv::Bool, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    c = conv[i]
    s = c / (1.0f0 + exp(-c))
    write_conv && (conv_out[i] = s)
    out[i] = res[i] + gated[i] + s
end

@kernel cpu=false function _q4x_last_row_kernel!(dst, res, T::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    dst[1, i] = res[T, i]
end

# Shared expert + routed hits + misses: shg = sh * sigm(sg[t]), out = hits + misses + shg.
@kernel cpu=false function _q4x_shgate_kernel!(shg, out, moe, sh, sg, T::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    c = (i - 1) ÷ T + 1
    g = sh[t, c] * (1.0f0 / (1.0f0 + exp(-sg[t, 1])))
    shg[t, c] = g
    out[t, c] = moe[t, c] + g
end

@kernel cpu=false function _q4x_shgate_fused_kernel!(
    shg, out, moe, miss, has_hits::Bool, has_miss::Bool, sh, sg, T::Int, n::Int
)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    g = sh[i] * (1.0f0 / (1.0f0 + exp(-sg[t])))
    shg[i] = g
    m = (has_hits ? moe[i] : 0.0f0) + (has_miss ? miss[i] : 0.0f0)
    out[i] = m + g
end

# --- device ops (also called directly by the per-op tests) -------------------

function _q4x_dev_group_rms!(y::Lava.LavaArray, x::Lava.LavaArray, nw::Int, w, eps)
    T, F = size(x)
    shared = size(w, 1) == nw
    ngrp = F ÷ nw
    if nw >= 64
        rpw = _LQ8_LANES ÷ Int(Lava.device_subgroup_size())
        _q4x_group_rms_sg_kernel!(KA.get_backend(x))(
            y, x, w, nw, T, ngrp, Float32(eps), shared;
            ndrange=_LQ8_LANES * cld(T * ngrp, rpw),
            workgroupsize=(_LQ8_LANES,),
        )
    else
        _q4x_run!(_q4x_group_rms_kernel!, x, T * ngrp, y, x, w, nw, T, Float32(eps), shared)
    end
    return y
end

function _q4x_dev_group_rms(x::Lava.LavaArray, nw::Int, w, eps)
    T, F = size(x)
    return _q4x_dev_group_rms!(Lava.LavaArray{Float32}(undef, T, F), x, nw, w, eps)
end

@kernel cpu=false function _q4x_col_split_kernel!(a, b, src, n1::Int, T::Int, n_tot::Int)
    i = @index(Global, Linear)
    i <= n_tot || return
    t = (i - 1) % T + 1
    col = (i - 1) ÷ T + 1
    if col <= n1
        a[t, col] = src[t, col]
    else
        b[t, col - n1] = src[t, col]
    end
end

function _q4x_dev_col_split(src::Lava.LavaArray{Float32, 2}, n1::Int)
    T, F = size(src)
    n2 = F - n1
    a = Lava.LavaArray{Float32}(undef, T, n1)
    b = Lava.LavaArray{Float32}(undef, T, n2)
    _q4x_run!(_q4x_col_split_kernel!, src, T * F, a, b, src, n1, T)
    return a, b
end

# Returns (mixed (T, NE), inj (T, HC) or nothing).
function _q4x_dev_hc_mix(dm::LavaQwen4exp, x::Lava.LavaArray, pre::String;
                         inject::Bool=true, own::Bool=false)
    cfg = dm.cpu.cfg
    NE, HC = cfg.n_embd, cfg.n_hc
    T = size(x, 1)
    xn = _q4x_dev_group_rms!(_q4x_buf(dm, :hc_xn, (T, size(x, 2)), own), x, NE,
                             _q4x_dev_f32(dm, pre * "_norm.weight"), cfg.eps)
    dn_inj = pre * "_down_inject.weight"
    up_name = pre * "_up.weight"
    if inject && haskey(dm.cpu.index, dn_inj)
        dn_w = _q4x_dev(dm, dn_inj)
        up_w = _q4x_dev(dm, up_name)
        if dn_w isa LavaQ8Quant && up_w isa LavaQ8Quant &&
           size(x, 2) == NE * HC && up_w.ne0 == 256 && (dn_w.ne0 & 255) == 0 &&
           Int(Lava.device_subgroup_size()) == 32 && get(ENV, "GESSO_LAVA_CPU_ORDER_QUANT", "") != "1"
            n_lo = dn_w.nrows - HC
            lo = _q4x_buf(dm, :hc_lo, (T, n_lo), own)
            inj = _q4x_buf(dm, :hc_inj, (T, HC), own)
            mixed = _q4x_buf(dm, :hc_cur, (T, NE), own)
            be = KA.get_backend(x)
            if T == 1
                rpw = _LQ8_LANES ÷ 32
                _q4x_hc_dn_inj_split_q8_t1_kernel!(be)(
                    lo, inj, dn_w.qs, dn_w.d, xn, n_lo, HC, dn_w.ne0, dn_w.nrows;
                    ndrange=_LQ8_LANES * cld(dn_w.nrows, rpw), workgroupsize=(_LQ8_LANES,),
                )
                _q4x_hc_up_mix_q8_t1_kernel!(be)(
                    mixed, up_w.qs, up_w.d, lo, xn, NE, HC;
                    ndrange=_LQ8_LANES * cld(NE, rpw), workgroupsize=(_LQ8_LANES,),
                )
            else
                t0 = 1
                while t0 <= T
                    rem = T - t0 + 1
                    if rem <= 4
                        _q4x_hc_dn_inj_split_q8_shmem_kernel!(be)(
                            lo, inj, dn_w.qs, dn_w.d, xn, n_lo, HC, dn_w.ne0, dn_w.nrows, T, t0, Val(4);
                            ndrange=256 * cld(dn_w.nrows, 8), workgroupsize=(256,),
                        )
                        _q4x_hc_up_mix_q8_shmem_kernel!(be)(
                            mixed, up_w.qs, up_w.d, lo, xn, NE, HC, T, t0, Val(4);
                            ndrange=256 * cld(NE, 8), workgroupsize=(256,),
                        )
                        t0 += 4
                    else
                        _q4x_hc_dn_inj_split_q8_shmem_kernel!(be)(
                            lo, inj, dn_w.qs, dn_w.d, xn, n_lo, HC, dn_w.ne0, dn_w.nrows, T, t0, Val(8);
                            ndrange=256 * cld(dn_w.nrows, 8), workgroupsize=(256,),
                        )
                        _q4x_hc_up_mix_q8_shmem_kernel!(be)(
                            mixed, up_w.qs, up_w.d, lo, xn, NE, HC, T, t0, Val(8);
                            ndrange=256 * cld(NE, 8), workgroupsize=(256,),
                        )
                        t0 += 8
                    end
                end
            end
            return mixed, inj
        end
        di = _q4x_dmm(dm, xn, dn_inj, :hc_di, own)
        n_lo = size(di, 2) - HC
        lo = _q4x_buf(dm, :hc_lo, (T, n_lo), own)
        inj = _q4x_buf(dm, :hc_inj, (T, HC), own)
        _q4x_run!(_q4x_hc_split_silu_kernel!, di, T * size(di, 2), lo, inj, di, n_lo, HC, T)
    else
        lo = _q4x_dmm(dm, xn, pre * "_down.weight", :hc_lo, own)
        _q4x_run!(_q4x_silu_div_kernel!, lo, length(lo), lo, lo, 1.0f0 / Float32(HC))
        inj = inject ? _q4x_dmm(dm, xn, pre * "_inject.weight", :hc_inj, own) : nothing
    end
    gate = _q4x_dmm(dm, lo, up_name, :hc_gate, own)
    mixed = _q4x_buf(dm, :hc_cur, (T, NE), own)
    _q4x_run!(_q4x_hc_mix_kernel!, mixed, T * NE, mixed, xn, gate, T, NE, HC)
    return mixed, inj
end

function _q4x_dev_hc_combine!(y::Lava.LavaArray, cfg::Gesso.Inference.Qwen4expConfig, res, out, inj, fc::Int=0)
    NE, HC = cfg.n_embd, cfg.n_hc
    T = size(res, 1)
    _q4x_run!(_q4x_hc_combine_kernel!, y, T * NE, y, res, out, inj, T, NE, HC, fc)
    return y
end

@kernel cpu=false function _q4x_hc_mean_kernel!(dst, src, off_col::Int, T::Int, NE::Int, HC::Int, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    t = (i - 1) % T + 1
    c = (i - 1) ÷ T + 1
    acc = 0.0f0
    for s in 0:(HC - 1)
        acc += src[t, c + NE * s]
    end
    dst[t, off_col + c] = acc * (1.0f0 / Float32(HC))
end

function _q4x_dev_hc_combine(cfg::Gesso.Inference.Qwen4expConfig, res, out, inj, fc::Int=0)
    NE, HC = cfg.n_embd, cfg.n_hc
    T = size(res, 1)
    return _q4x_dev_hc_combine!(Lava.LavaArray{Float32}(undef, T, NE * HC), cfg, res, out, inj, fc)
end

# T == 1 fused conv + in-place history shift per independent column c.
@kernel cpu=false function _q4x_conv_t1_kernel!(y, hist, x, w, H::Int, k::Int, dil::Int, C::Int)
    c = @index(Global, Linear)
    c <= C || return
    xv = x[1, c]
    acc = 0.0f0
    for p in 0:(k-1)
        j = H + 1 - (k - 1 - p) * dil
        hv = hist[min(max(j, 1), H), c]
        acc += w[p+1+k*(c-1)] * (j <= H ? hv : xv)
    end
    y[1, c] = acc
    for r in 1:(H-1)
        hist[r, c] = hist[r+1, c]
    end
    hist[H, c] = xv
end

# Returns (y (T, C), newh (H, C)); hist is read, never written.
function _q4x_dev_conv(hist, x, w, k::Int, dil::Int; y=nothing, newh=nothing)
    H = size(hist, 1)
    H >= (k - 1) * dil || error("qwen4exp: conv history has $H rows, needs $((k - 1) * dil)")
    T, C = size(x)
    y === nothing && (y = Lava.LavaArray{Float32}(undef, T, C))
    _q4x_run!(_q4x_conv_kernel!, y, T * C, y, hist, x, w, H, T, C, k, dil)
    newh === nothing && (newh = Lava.LavaArray{Float32}(undef, H, C))
    _q4x_run!(_q4x_hist_kernel!, newh, H * C, newh, hist, x, H, T, C)
    return y, newh
end

# Returns (gate (T, HC), gated (T, HC*NE)).
function _q4x_dev_ple_gate(key, qry, val, NE::Int, HC::Int;
                           dm::Union{Nothing,LavaQwen4exp}=nothing, own::Bool=false)
    T = size(qry, 1)
    gate = (own && dm !== nothing) ? _q4x_buf(dm, :ple_gate, (T, HC), true) : Lava.LavaArray{Float32}(undef, T, HC)
    gated = (own && dm !== nothing) ? _q4x_buf(dm, :ple_gated, (T, HC * NE), true) : Lava.LavaArray{Float32}(undef, T, HC * NE)
    _q4x_run!(_q4x_ple_gate_kernel!, gated, T * HC, gate, gated, key, qry, val, T, NE, HC)
    return gate, gated
end

# Returns (sp (T, nv), g (T, nv)).
function _q4x_dev_gdn_gate(alpha, dt, A;
                           dm::Union{Nothing,LavaQwen4exp}=nothing, own::Bool=false)
    T, nv = size(alpha)
    sp = (own && dm !== nothing) ? _q4x_buf(dm, :gdn_sp, (T, nv), true) : Lava.LavaArray{Float32}(undef, T, nv)
    g = (own && dm !== nothing) ? _q4x_buf(dm, :gdn_g, (T, nv), true) : Lava.LavaArray{Float32}(undef, T, nv)
    _q4x_run!(_q4x_gdn_gate_kernel!, alpha, T * nv, sp, g, alpha, dt, A, T)
    return sp, g
end

# Causal GQA core: q (T, NH*HD) roped, K and V (L, NKV*HD) with L = p0 + T.
function _q4x_dev_attn_core!(o::Lava.LavaArray, q, K, V, p0::Int, NH::Int, NKV::Int, HD::Int)
    T = size(q, 1)
    scale = Float32(1 / sqrt(HD))
    if HD <= 256
        _q4x_attn_sg_kernel!(KA.get_backend(o))(
            o, q, K, V, scale, NH ÷ NKV, HD, p0, T;
            ndrange=64 * T * NH, workgroupsize=(64,),
        )
    else
        _q4x_run!(_q4x_attn_kernel!, o, T * NH, o, q, K, V, scale, NH ÷ NKV, HD, p0, T)
    end
    return o
end

function _q4x_dev_attn_core(q, K, V, p0::Int, NH::Int, NKV::Int, HD::Int)
    T = size(q, 1)
    o = Lava.LavaArray{Float32}(undef, T, NH * HD)
    return _q4x_dev_attn_core!(o, q, K, V, p0, NH, NKV, HD)
end

function _q4x_dev_rope!(dm::LavaQwen4exp, x::Lava.LavaArray, nh::Int, p0::Int)
    cfg = dm.cpu.cfg
    half = cfg.n_rot ÷ 2
    T = size(x, 1)
    _q4x_run!(_q4x_rope_kernel!, x, T * nh * half, x, dm.freq, nh, cfg.head_dim, half, T, p0)
    return x
end

function _q4x_kv_append!(slab::Union{Nothing, Lava.LavaArray{Float32, 2}}, new::Lava.LavaArray{Float32, 2}, p0::Int)
    T, C = size(new)
    need = p0 + T
    if slab === nothing
        cap = max(256, nextpow(2, need))
        slab = Lava.LavaArray{Float32}(undef, cap, C)
    elseif need > size(slab, 1)
        cap = nextpow(2, need)
        bigger = Lava.LavaArray{Float32}(undef, cap, C)
        if p0 > 0
            _q4x_run!(_q4x_kv_copy_rows_kernel!, bigger, p0 * C, bigger, slab, p0)
        end
        Lava.unsafe_free!(slab)
        slab = bigger
    end
    _q4x_run!(_q4x_kv_write_rows_kernel!, slab, T * C, slab, new, p0, T)
    return slab
end

# --- blocks -----------------------------------------------------------------

function _q4x_dev_ple(dm::LavaQwen4exp, st::LavaQwen4expState, il::Int, emb, res, taps, fc::Int;
                      gdn_replay::Union{Nothing, Q4XDeviceReplay}=nothing,
                      keep_out::Bool=true, out_tag::Symbol=:ple_out_a)
    cfg = dm.cpu.cfg
    NE, HC = cfg.n_embd, cfg.n_hc
    p = "blk.$il."
    T = size(res, 1)
    own = taps === nothing
    key_w = _q4x_dmm(dm, emb, p * "ple_key.weight", :ple_keyw, own)
    key = _q4x_dev_group_rms!(_q4x_buf(dm, :ple_key, (T, HC * NE), own), key_w, NE,
                              _q4x_dev_f32(dm, p * "ple_norm_key.weight"), cfg.eps)
    val = _q4x_dmm(dm, emb, p * "ple_value.weight", :ple_val, own)
    qry = _q4x_dev_group_rms!(_q4x_buf(dm, :ple_qry, (T, HC * NE), own), res, NE,
                              _q4x_dev_f32(dm, p * "ple_norm_query.weight"), cfg.eps)
    gate, gated = _q4x_dev_ple_gate(key, qry, val, NE, HC; dm, own)
    direct_rep = gdn_replay !== nothing && T == gdn_replay.T_max
    nrm_dst = direct_rep ? _q4x_replay_buf2!(gdn_replay.ple_nrm, il, T, HC * NE) : _q4x_buf(dm, :ple_nrm, (T, HC * NE), own)
    nrm = _q4x_dev_group_rms!(nrm_dst, gated, NE,
                              _q4x_dev_f32(dm, p * "ple_norm_conv.weight"), cfg.eps)
    if gdn_replay !== nothing && !direct_rep
        dst_rep = _q4x_replay_buf2!(gdn_replay.ple_nrm, il, gdn_replay.T_max, HC * NE)
        _q4x_run!(_q4x_copy_subrows_2d!, dst_rep, T * HC * NE, dst_rep, nrm, T)
    end
    k = cfg.ple_kernel
    dil = fc == 2 ? 1 : cfg.ple_ngram
    H = (k - 1) * cfg.ple_ngram
    old_hist = get(st.ple_conv, il, nothing)
    hist = old_hist === nothing ? (st.ple_conv[il] = Lava.LavaArray{Float32}(zeros(Float32, H, HC * NE))) : old_hist
    conv_raw = _q4x_buf(dm, :ple_conv, (T, HC * NE), own)
    if own && T == 1 && H >= (k - 1) * dil
        _q4x_run!(_q4x_conv_t1_kernel!, conv_raw, HC * NE,
                  conv_raw, hist, nrm, _q4x_dev_f32(dm, p * "ple_conv1d.weight"), H, k, dil)
    else
        newh_tmp = _q4x_buf(dm, :ple_hist_tmp, (H, HC * NE), own)
        _q4x_dev_conv(hist, nrm, _q4x_dev_f32(dm, p * "ple_conv1d.weight"), k, dil; y=conv_raw, newh=newh_tmp)
        copyto!(hist, 1, newh_tmp, 1, H * HC * NE)
    end
    out = (own && !keep_out) ? _q4x_buf(dm, out_tag, (T, HC * NE), true) : Lava.LavaArray{Float32}(undef, T, HC * NE)
    conv_tap = taps !== nothing ? Lava.LavaArray{Float32}(undef, T, HC * NE) : conv_raw
    _q4x_run!(_q4x_ple_out_kernel!, out, length(out), out, conv_tap, res, gated, conv_raw, taps !== nothing)
    if taps !== nothing
        _q4x_dtap!(taps, "ple_gate-$il", gate)
        _q4x_dtap!(taps, "ple_gated_value-$il", gated)
        _q4x_dtap!(taps, "ple_conv_out-$il", conv_tap)
    end
    return out
end

function _q4x_dev_gdn(dm::LavaQwen4exp, st::LavaQwen4expState, il::Int, x, taps, fc::Int;
                      gdn_replay::Union{Nothing, Q4XDeviceReplay}=nothing)
    cfg = dm.cpu.cfg
    p = "blk.$il."
    T = size(x, 1)
    nk, dk, nv, dv = cfg.ssm_nk, cfg.ssm_dk, cfg.ssm_nv, cfg.ssm_dv
    own = taps === nothing
    direct_rep = gdn_replay !== nothing && T == gdn_replay.T_max
    xt = (T >= 2 && T < _lq_gemm_min()) ? _lq_get_xt(x) : x
    if haskey(dm.cpu.index, p * "attn_qkv_gate.weight")
        qg = _q4x_dmm(dm, x, p * "attn_qkv_gate.weight", :gdn_qg, own; xt)
        nqkv = 2 * nk * dk + nv * dv
        qkv = direct_rep ? _q4x_replay_buf2!(gdn_replay.qkv, il, T, nqkv) : _q4x_buf(dm, :gdn_qkv, (T, nqkv), own)
        z = _q4x_buf(dm, :gdn_z, (T, size(qg, 2) - nqkv), own)
        _q4x_run!(_q4x_col_split_kernel!, qg, T * size(qg, 2), qkv, z, qg, nqkv, T)
    else
        qkv = _q4x_dmm(dm, x, p * "attn_qkv.weight", :gdn_qkv, own; xt)
        z = _q4x_dmm(dm, x, p * "attn_gate.weight", :gdn_z, own; xt)
        if direct_rep
            dst_qkv = _q4x_replay_buf2!(gdn_replay.qkv, il, T, size(qkv, 2))
            copyto!(dst_qkv, 1, qkv, 1, length(qkv))
        end
    end
    if haskey(dm.cpu.index, p * "ssm_beta_alpha.weight")
        ba = _q4x_dmm(dm, x, p * "ssm_beta_alpha.weight", :gdn_ba, own; xt)
        beta = direct_rep ? _q4x_replay_buf2!(gdn_replay.beta, il, T, nv) : _q4x_buf(dm, :gdn_beta, (T, nv), own)
        sp = _q4x_buf(dm, :gdn_sp, (T, nv), own)
        g = direct_rep ? _q4x_replay_buf2!(gdn_replay.g, il, T, nv) : _q4x_buf(dm, :gdn_g, (T, nv), own)
        _q4x_run!(
            _q4x_gdn_ba_gate_kernel!, ba, T * nv, sp, g, beta, ba,
            _q4x_dev_f32(dm, p * "ssm_dt.bias"), _q4x_dev_f32(dm, p * "ssm_a"), nv, T,
        )
        alpha = taps !== nothing ? begin
            _, a = _q4x_dev_col_split(ba, nv)
            a
        end : nothing
    else
        beta = _q4x_dmm(dm, x, p * "ssm_beta.weight", :gdn_beta, own; xt)
        beta .= 1.0f0 ./ (1.0f0 .+ exp.(-beta))
        alpha = _q4x_dmm(dm, x, p * "ssm_alpha.weight", :gdn_alpha, own; xt)
        sp, g = _q4x_dev_gdn_gate(alpha, _q4x_dev_f32(dm, p * "ssm_dt.bias"), _q4x_dev_f32(dm, p * "ssm_a"); dm, own)
        if direct_rep
            dst_b = _q4x_replay_buf2!(gdn_replay.beta, il, T, nv)
            dst_g = _q4x_replay_buf2!(gdn_replay.g, il, T, nv)
            copyto!(dst_b, 1, beta, 1, length(beta))
            copyto!(dst_g, 1, g, 1, length(g))
        end
    end
    k = cfg.conv_kernel
    C = size(qkv, 2)
    old_hist = get(st.conv, il, nothing)
    hist = old_hist === nothing ? (st.conv[il] = Lava.LavaArray{Float32}(zeros(Float32, k - 1, C))) : old_hist
    craw = _q4x_buf(dm, :gdn_craw, (T, C), own)
    if own && T == 1 && (k - 1) > 0
        _q4x_run!(_q4x_conv_t1_kernel!, craw, C,
                  craw, hist, qkv, _q4x_dev_f32(dm, p * "ssm_conv1d.weight"), k - 1, k, 1)
    else
        newh_tmp = _q4x_buf(dm, :gdn_hist_tmp, (k - 1, C), own)
        _q4x_dev_conv(hist, qkv, _q4x_dev_f32(dm, p * "ssm_conv1d.weight"), k, 1; y=craw, newh=newh_tmp)
        copyto!(hist, 1, newh_tmp, 1, (k - 1) * C)
    end
    c = taps !== nothing ? Lava.LavaArray{Float32}(undef, T, C) : craw
    qd = direct_rep ? _q4x_replay_buf3!(gdn_replay.qd, il, T, nk, dk) : _q4x_buf(dm, :gdn_qd, (T, nk, dk), own)
    kd = direct_rep ? _q4x_replay_buf3!(gdn_replay.kd, il, T, nk, dk) : _q4x_buf(dm, :gdn_kd, (T, nk, dk), own)
    vd = direct_rep ? _q4x_replay_buf3!(gdn_replay.vd, il, T, nv, dv) : _q4x_buf(dm, :gdn_vd, (T, nv, dv), own)
    _q4x_run!(_q4x_qkv_silu_split_kernel!, craw, T * C, qd, kd, vd, c, craw, taps !== nothing, T, nk, dk, nv, dv)
    if gdn_replay !== nothing && !direct_rep
        Tm = gdn_replay.T_max
        dqkv = _q4x_replay_buf2!(gdn_replay.qkv, il, Tm, C)
        dg = _q4x_replay_buf2!(gdn_replay.g, il, Tm, nv)
        db = _q4x_replay_buf2!(gdn_replay.beta, il, Tm, nv)
        dqd = _q4x_replay_buf3!(gdn_replay.qd, il, Tm, nk, dk)
        dkd = _q4x_replay_buf3!(gdn_replay.kd, il, Tm, nk, dk)
        dvd = _q4x_replay_buf3!(gdn_replay.vd, il, Tm, nv, dv)
        _q4x_run!(_q4x_copy_subrows_2d!, dqkv, T * C, dqkv, qkv, T)
        _q4x_run!(_q4x_copy_subrows_2d!, dg, T * nv, dg, g, T)
        _q4x_run!(_q4x_copy_subrows_2d!, db, T * nv, db, beta, T)
        _q4x_run!(_q4x_copy_subrows_3d!, dqd, T * nk * dk, dqd, qd, T, nk)
        _q4x_run!(_q4x_copy_subrows_3d!, dkd, T * nk * dk, dkd, kd, T, nk)
        _q4x_run!(_q4x_copy_subrows_3d!, dvd, T * nv * dv, dvd, vd, T, nv)
    end
    state = get!(() -> Lava.LavaArray{Float32}(zeros(Float32, nv, dk, dv)), st.ssm, il)
    core = _q4x_buf(dm, :gdn_core, (T, nv, dv), own)
    _q4x_gdn_fast!(core, qd, kd, vd, g, beta, state; l2norm=true, v_head_tiled=true)
    merged = _q4x_buf(dm, :gdn_merged, (T, nv * dv), own)
    rpw = _LQ8_LANES ÷ Int(Lava.device_subgroup_size())
    _q4x_gdn_gnorm_sg_kernel!(KA.get_backend(core))(
        merged, core, z, _q4x_dev_f32(dm, p * "ssm_norm.weight"), nv, dv, T,
        Float32(cfg.eps), fc != 1;
        ndrange=_LQ8_LANES * cld(T * nv, rpw), workgroupsize=(_LQ8_LANES,),
    )
    out = _q4x_dmm(dm, merged, p * "ssm_out.weight", :blk_out, own)
    if taps !== nothing
        _q4x_dtap!(taps, "linear_attn_qkv_mixed-$il", qkv)
        _q4x_dtap!(taps, "z-$il", z)
        _q4x_dtap!(taps, "beta_sigmoid-$il", beta)
        _q4x_dtap!(taps, "alpha-$il", alpha)
        _q4x_dtap!(taps, "a_softplus-$il", sp)
        _q4x_dtap!(taps, "gate-$il", g)
        _q4x_dtap!(taps, "conv_output_raw-$il", craw)
        _q4x_dtap!(taps, "conv_output_silu-$il", c)
        _q4x_dtap!(taps, "attn_output-$il", reshape(permutedims(Array(core), (1, 3, 2)), T, nv * dv))
        _q4x_dtap!(taps, "final_output-$il", merged)
        _q4x_dtap!(taps, "linear_attn_out-$il", out)
    end
    return out
end

function _q4x_dev_attn(dm::LavaQwen4exp, st::LavaQwen4expState, il::Int, x, taps)
    cfg = dm.cpu.cfg
    p = "blk.$il."
    T = size(x, 1)
    NH, NKV, HD = cfg.n_head, cfg.n_head_kv, cfg.head_dim
    own = taps === nothing
    xt = (T >= 2 && T < _lq_gemm_min()) ? _lq_get_xt(x) : x
    qf = _q4x_dmm(dm, x, p * "attn_q.weight", :attn_qf, own; xt)
    qraw = _q4x_buf(dm, :attn_qraw, (T, NH * HD), own)
    gt = _q4x_buf(dm, :attn_gt, (T, NH * HD), own)
    _q4x_run!(_q4x_qgate_split_kernel!, qraw, T * NH * HD, qraw, gt, qf, HD, T)
    q = _q4x_dev_group_rms!(_q4x_buf(dm, :attn_q, (T, NH * HD), own), qraw, HD,
                            _q4x_dev_f32(dm, p * "attn_q_norm.weight"), cfg.eps)
    kraw = _q4x_dmm(dm, x, p * "attn_k.weight", :attn_kraw, own; xt)
    k = _q4x_dev_group_rms!(_q4x_buf(dm, :attn_k, (T, NKV * HD), own), kraw, HD,
                            _q4x_dev_f32(dm, p * "attn_k_norm.weight"), cfg.eps)
    v = _q4x_dmm(dm, x, p * "attn_v.weight", :attn_v, own; xt)
    _q4x_dtap!(taps, "Qcur_normed-$il", q)
    _q4x_dtap!(taps, "Kcur_normed-$il", k)
    _q4x_dtap!(taps, "Vcur-$il", v)
    p0 = st.pos
    _q4x_dev_rope!(dm, q, NH, p0)
    _q4x_dev_rope!(dm, k, NKV, p0)
    old_k = get(st.k, il, nothing)
    old_v = get(st.v, il, nothing)
    K = st.k[il] = _q4x_kv_append!(old_k, k, p0)
    V = st.v[il] = _q4x_kv_append!(old_v, v, p0)
    o = _q4x_dev_attn_core!(_q4x_buf(dm, :attn_o, (T, NH * HD), own), q, K, V, p0, NH, NKV, HD)
    og = _q4x_buf(dm, :attn_og, (T, NH * HD), own)
    _q4x_run!(_q4x_attn_outgate_kernel!, og, length(og), og, o, gt)
    out = _q4x_dmm(dm, og, p * "attn_output.weight", :blk_out, own)
    _q4x_dtap!(taps, "Qcur-$il", q)
    _q4x_dtap!(taps, "Kcur-$il", k)
    _q4x_dtap!(taps, "attn_pregate-$il", o)
    _q4x_dtap!(taps, "attn_gated-$il", og)
    _q4x_dtap!(taps, "attn_output-$il", out)
    return out
end

_q4x_lhot_enabled() = !env_disabled(:hot_experts) && env_tune(:lava_hot_experts, true)

function _q4x_ncmoe_setting(dm::LavaQwen4exp)::Int
    raw = strip(get(ENV, "GESSO_NCMOE", ""))
    isempty(raw) && return -1
    n_layers = dm.cpu.cfg.n_layer
    if lowercase(raw) == "auto"
        # Compute how many full MoE layers fit cleanly in the hot-expert VRAM budget
        _LHOT_PENDING[] = max(Int64(0), dm.dense_total - dm.bytes[])
        budget = _lhot_budget_bytes()
        layer_bytes = Int64(0)
        for il in 0:(n_layers - 1)
            p = "blk.$il."
            haskey(dm.cpu.index, p * "ffn_gate_exps.weight") || continue
            g = Gesso.Inference._q4x_w(dm.cpu, p * "ffn_gate_exps.weight")
            u = Gesso.Inference._q4x_w(dm.cpu, p * "ffn_up_exps.weight")
            d = Gesso.Inference._q4x_w(dm.cpu, p * "ffn_down_exps.weight")
            if g isa Gesso.Inference.GgufQuantSlice && u isa Gesso.Inference.GgufQuantSlice && d isa Gesso.Inference.GgufQuantSlice
                layer_bytes = Int64(g.n_exp) * (g.bytes_per_expert + u.bytes_per_expert + d.bytes_per_expert)
                break
            end
        end
        layer_bytes <= 0 && return n_layers
        n_gpu = clamp(Int(div(budget, layer_bytes)), 0, n_layers)
        return n_layers - n_gpu
    end
    v = tryparse(Int, raw)
    v === nothing && return -1
    return clamp(v, 0, n_layers)
end

function _q4x_fill_pre_route!(route_host::Vector{UInt32}, T::Int, live_v, ex_v, wt_v, nu_k::Int)::Bool
    any_live = false
    stride = 1 + 2 * nu_k
    @inbounds for t in 1:T
        base = (t - 1) * stride
        lv = route_host[base+1] != UInt32(0)
        live_v[t] = lv
        any_live |= lv
        if lv
            for k in 1:nu_k
                ex_v[k, t] = Int(route_host[base+1+k])
                wt_v[k, t] = reinterpret(Float32, route_host[base+1+nu_k+k])
            end
        end
    end
    return any_live
end

function _q4x_run_cpu_moe!(
    dm::LavaQwen4exp, moe_miss, x, router, ge, ue, de, n_used::Int,
    T::Int, NE::Int, run_shexp,
)
    xh = _q4x_host_f32_buf(dm, :ffn_xh, (T, NE))
    GC.@preserve xh Lava.copy_buffer!(
        :download, x.buf[], Ptr{UInt8}(pointer(xh)), T * NE * 4;
        offset=x.offset,
    )
    run_shexp()
    Lava.submit!(KALava().dispatch_bq)
    moe_h = _q4x_host_f32_buf(dm, :ffn_moe_h, (T, NE))
    Gesso.Inference._q4x_moe!(moe_h, xh, router, ge, ue, de, n_used)
    _lava_host_hold!()
    GC.@preserve moe_h Lava.copy_buffer!(
        :upload, moe_miss.buf[], Ptr{UInt8}(pointer(moe_h)), T * NE * 4;
        offset=moe_miss.offset,
    )
    return nothing
end

function _q4x_host_f32_buf(dm::LavaQwen4exp, tag::Symbol, dims::Tuple{Int,Int})::Matrix{Float32}
    key = (tag, dims)
    a = get(dm.scratch, key, nothing)
    if a === nothing
        a = Matrix{Float32}(undef, dims...)
        dm.scratch[key] = a
    end
    return a::Matrix{Float32}
end

# Routed experts run via static `-ncmoe` split when GESSO_NCMOE is set, or via
# GPU hot-expert cache for T <= hot_max_t (with CPU miss fallback overlapped
# with shared-expert execution).
function _q4x_dev_ffn(dm::LavaQwen4exp, il::Int, x, taps)
    cfg = dm.cpu.cfg
    m = dm.cpu
    p = "blk.$il."
    T, NE = size(x)
    own = taps === nothing
    router = Gesso.Inference._q4x_w(m, p * "ffn_gate_inp.weight")
    ge = Gesso.Inference._q4x_w(m, p * "ffn_gate_exps.weight")
    ue = Gesso.Inference._q4x_w(m, p * "ffn_up_exps.weight")
    de = Gesso.Inference._q4x_w(m, p * "ffn_down_exps.weight")

    gs_w = _q4x_dev(dm, p * "ffn_gate_shexp.weight")
    us_w = _q4x_dev(dm, p * "ffn_up_shexp.weight")
    ds_w = _q4x_dev(dm, p * "ffn_down_shexp.weight")
    sg_w = _q4x_dev_row(dm, p * "ffn_gate_inp_shexp.weight")
    ff_sh = size(gs_w, 1)
    gs = _q4x_buf(dm, :ffn_gs, (T, ff_sh), own)
    us = _q4x_buf(dm, :ffn_us, (T, ff_sh), own)
    act = _q4x_buf(dm, :ffn_act, (T, ff_sh), own)
    sh = _q4x_buf(dm, :ffn_sh, (T, NE), own)
    sg = _q4x_buf(dm, :ffn_sg, (T, 1), own)
    xt = T >= 2 ? _lq_get_xt(x; tag=:q4x_ffn_xt) : x
    run_shexp() = begin
        _q4x_gemm!(gs, x, gs_w; xt)
        _q4x_gemm!(us, x, us_w; xt)
        _q4x_run!(_q4x_swiglu_kernel!, act, length(act), act, gs, us)
        _q4x_gemm!(sh, act, ds_w)
        rpw = _LQ8_LANES ÷ Int(Lava.device_subgroup_size())
        _q4x_row_dot_xt_kernel!(KA.get_backend(x))(
            sg, xt, sg_w, T, NE;
            ndrange=_LQ8_LANES * cld(T, rpw), workgroupsize=(_LQ8_LANES,),
        )
    end

    moe_hits = _q4x_buf(dm, :ffn_moe_hits, (T, NE), own)
    moe_miss = _q4x_buf(dm, :ffn_moe_miss, (T, NE), own)
    _LHOT_PENDING[] = max(Int64(0), dm.dense_total - dm.bytes[])
    ncmoe = _q4x_ncmoe_setting(dm)
    has_hits = false
    has_miss = false
    if ncmoe >= 0
        n_gpu = cfg.n_layer - ncmoe
        if il < n_gpu && ge isa Gesso.Inference.GgufQuantSlice &&
           ue isa Gesso.Inference.GgufQuantSlice && de isa Gesso.Inference.GgufQuantSlice
            hot = _lhot_layer_full!(ge, ue, de)
            if _lhot_is_full(hot)
                rt_w = _q4x_dev_router(dm, p * "ffn_gate_inp.weight")
                if T == 1 && rt_w !== nothing
                    # 100% GPU-resident MoE layer at T=1: zero D2H/H2D, zero flush, zero CPU work!
                    run_shexp()
                    route_dev, _, _ = _q4x_gpu_route_device!(dm, rt_w, xt, 1, NE, ge.n_exp, cfg.n_used)
                    plan_dev = _lhot_win_plan_buf(max(1, 3 * cfg.n_used))
                    _q4x_route_to_plan_t1_kernel!(KA.get_backend(x))(
                        plan_dev, route_dev, cfg.n_used; ndrange=32, workgroupsize=(32,),
                    )
                    _lhot_launch_win!(moe_hits, xt, hot, plan_dev, cfg.n_used, 1)
                    hot.picks += cfg.n_used
                    hot.hits += cfg.n_used
                    has_hits = true
                    has_miss = false
                elseif rt_w !== nothing && T <= _lhot_max_tokens()
                    rh_nc = _q4x_gpu_route!(dm, rt_w, xt, T, NE, ge.n_exp, cfg.n_used)
                    has_hits, has_miss = _lhot_moe_window!(
                        moe_hits, moe_miss, x, nothing, router, ge, ue, de, cfg.n_used;
                        overlap=run_shexp, xt=xt,
                        pre_route=(lv, ex, wt, nk) -> _q4x_fill_pre_route!(rh_nc, T, lv, ex, wt, nk),
                    )
                else
                    _q4x_run_cpu_moe!(dm, moe_miss, x, router, ge, ue, de, cfg.n_used, T, NE, run_shexp)
                    has_miss = true
                end
            else
                _q4x_run_cpu_moe!(dm, moe_miss, x, router, ge, ue, de, cfg.n_used, T, NE, run_shexp)
                has_miss = true
            end
        else
            _q4x_run_cpu_moe!(dm, moe_miss, x, router, ge, ue, de, cfg.n_used, T, NE, run_shexp)
            has_miss = true
        end
    else
        use_hot = _q4x_lhot_enabled() && _lhot_wants_window_t(T, ge, ue, de, dm.hot_layers)
        if use_hot
            rt_w = _q4x_dev_router(dm, p * "ffn_gate_inp.weight")
            if rt_w !== nothing
                rh_dyn = _q4x_gpu_route!(dm, rt_w, xt, T, NE, ge.n_exp, cfg.n_used)
                has_hits, has_miss = _lhot_moe_window!(
                    moe_hits, moe_miss, x, nothing, router, ge, ue, de, cfg.n_used;
                    overlap=run_shexp, xt=xt,
                    pre_route=(lv, ex, wt, nk) -> _q4x_fill_pre_route!(rh_dyn, T, lv, ex, wt, nk),
                )
            else
                xh = Array(x)
                has_hits, has_miss = _lhot_moe_window!(
                    moe_hits, moe_miss, x, xh, router, ge, ue, de, cfg.n_used;
                    overlap=run_shexp, xt=xt,
                )
            end
        else
            xh = Array(x)
            _q4x_lhot_enabled() && T > _lhot_max_tokens() && _lhot_suspend!()
            run_shexp()
            Lava.submit!(KALava().dispatch_bq)
            moe_h = zeros(Float32, T, NE)
            if T <= _lhot_max_tokens() && ge isa Gesso.Inference.GgufQuantSlice &&
               ue isa Gesso.Inference.GgufQuantSlice && de isa Gesso.Inference.GgufQuantSlice
                Gesso.Inference._q4x_moe_f32!(moe_h, xh, router, ge, ue, de, cfg.n_used)
            else
                Gesso.Inference._q4x_moe!(moe_h, xh, router, ge, ue, de, cfg.n_used)
            end
            _lava_host_hold!()
            GC.@preserve moe_h Lava.copy_buffer!(
                :upload, moe_miss.buf[], Ptr{UInt8}(pointer(moe_h)), T * NE * 4;
                offset=moe_miss.offset,
            )
            has_miss = true
        end
    end
    shg = _q4x_buf(dm, :ffn_shg, (T, NE), own)
    out = _q4x_buf(dm, :blk_out, (T, NE), own)
    _q4x_run!(_q4x_shgate_fused_kernel!, out, T * NE, shg, out, moe_hits, moe_miss, has_hits, has_miss, sh, sg, T)
    if taps !== nothing
        _q4x_dtap!(taps, "ffn_moe_logits-$il", _q4x_dmm(dm, x, p * "ffn_gate_inp.weight"))
        moe_tap = if has_hits && has_miss
            Array(moe_hits) .+ Array(moe_miss)
        elseif has_hits
            Array(moe_hits)
        elseif has_miss
            Array(moe_miss)
        else
            zeros(Float32, T, NE)
        end
        taps["ffn_moe_out-$il"] = moe_tap
        _q4x_dtap!(taps, "ffn_shexp-$il", sh)
        _q4x_dtap!(taps, "shared_expert_gate-$il", sg)
        _q4x_dtap!(taps, "ffn_shexp_gated-$il", shg)
        _q4x_dtap!(taps, "ffn_out-$il", out)
    end
    return out
end

function _q4x_dev_attn_t1_ctrl(dm::LavaQwen4exp, st::LavaQwen4expState, il::Int, x, ctrl_dev::Lava.LavaArray{Int32,1})
    cfg = dm.cpu.cfg
    p = "blk.$il."
    NH, NKV, HD = cfg.n_head, cfg.n_head_kv, cfg.head_dim
    qf = _q4x_dmm(dm, x, p * "attn_q.weight", :attn_qf, true; xt=x)
    qraw = _q4x_buf(dm, :attn_qraw, (1, NH * HD), true)
    gt = _q4x_buf(dm, :attn_gt, (1, NH * HD), true)
    _q4x_run!(_q4x_qgate_split_kernel!, qraw, NH * HD, qraw, gt, qf, HD, 1)
    q = _q4x_dev_group_rms!(_q4x_buf(dm, :attn_q, (1, NH * HD), true), qraw, HD,
                            _q4x_dev_f32(dm, p * "attn_q_norm.weight"), cfg.eps)
    kraw = _q4x_dmm(dm, x, p * "attn_k.weight", :attn_kraw, true; xt=x)
    k = _q4x_dev_group_rms!(_q4x_buf(dm, :attn_k, (1, NKV * HD), true), kraw, HD,
                            _q4x_dev_f32(dm, p * "attn_k_norm.weight"), cfg.eps)
    v = _q4x_dmm(dm, x, p * "attn_v.weight", :attn_v, true; xt=x)
    half = cfg.n_rot ÷ 2
    _q4x_run!(_q4x_rope_ctrl_kernel!, q, NH * half, q, dm.freq, ctrl_dev, NH, HD, half)
    _q4x_run!(_q4x_rope_ctrl_kernel!, k, NKV * half, k, dm.freq, ctrl_dev, NKV, HD, half)
    K = st.k[il]::Lava.LavaArray{Float32,2}
    V = st.v[il]::Lava.LavaArray{Float32,2}
    _q4x_run!(_q4x_kv_write_row_ctrl_kernel!, K, NKV * HD, K, k, ctrl_dev)
    _q4x_run!(_q4x_kv_write_row_ctrl_kernel!, V, NKV * HD, V, v, ctrl_dev)
    o = _q4x_buf(dm, :attn_o, (1, NH * HD), true)
    scale = Float32(1 / sqrt(HD))
    _q4x_attn_sg_ctrl_kernel!(KA.get_backend(o))(
        o, q, K, V, ctrl_dev, scale, NH ÷ NKV, HD;
        ndrange=64 * NH, workgroupsize=(64,),
    )
    og = _q4x_buf(dm, :attn_og, (1, NH * HD), true)
    _q4x_run!(_q4x_attn_outgate_kernel!, og, length(og), og, o, gt)
    return _q4x_dmm(dm, og, p * "attn_output.weight", :blk_out, true)
end

struct Q4XT1Capture{S,R,E}
    n_layers::Int
    ncmoe::Int
    max_ctx::Int
    ctrl_dev::Lava.LavaArray{Int32,1}
    ctrl_ptr::Ptr{Int32}
    res_in_dev::Lava.LavaArray{Float32,2}
    res_in_ptr::Ptr{Float32}
    pemb_in_dev::Union{Nothing,Lava.LavaArray{Float32,2}}
    pemb_in_ptr::Ptr{Float32}
    x_bar_dev::Lava.LavaArray{Float32,2}
    x_bar_ptr::Ptr{Float32}
    moe_bar_dev::Lava.LavaArray{Float32,2}
    moe_bar_ptr::Ptr{Float32}
    res_out_dev::Lava.LavaArray{Float32,2}
    seg_gpu_prefix::S
    cpu_layers::Vector{Int}
    seg_shexp::Vector{S}
    seg_post::Vector{S}
    routers::Vector{R}
    ge::Vector{E}
    ue::Vector{E}
    de::Vector{E}
end

function _q4x_try_bar_buf(dm::LavaQwen4exp, tag::Symbol, ::Type{T}, dims::Tuple{Vararg{Int}};
                          host_cached::Bool=false) where {T}
    key = (tag, dims)
    a = get(dm.scratch, key, nothing)
    if a === nothing
        a = try
            host_cached ? Lava.LavaArray{T}(undef, dims...; host_cached=true) :
                          Lava.LavaArray{T}(undef, dims...; unified=true)
        catch err
            err isa InterruptException && rethrow(err)
            return nothing
        end
        dm.scratch[key] = a
    end
    return a::Lava.LavaArray{T,length(dims)}
end

const _Q4X_PREFAULT_CAP_BYTES = Int64(9_400) << 20  # 9.18 GiB cap keeps PeakVmHWM <= 14 GiB

function _q4x_prefault_cpu_moe!(
    dm::LavaQwen4exp,
    ge_list::AbstractVector,
    ue_list::AbstractVector,
    de_list::AbstractVector,
    ncmoe::Int,
)
    get(ENV, "GESSO_NCMOE_PREFAULT", "1") == "0" && return Int64(0)
    key = (:t1_prefaulted, (ncmoe,))
    haskey(dm.scratch, key) && return Int64(0)
    dm.scratch[key] = true
    touched = Int64(0)
    acc = UInt8(0)
    for k in eachindex(ge_list)
        for s in (ge_list[k], ue_list[k], de_list[k])
            s isa Gesso.Inference.GgufQuantSlice || continue
            nbytes = Int64(s.n_exp) * Int64(s.bytes_per_expert)
            (nbytes <= 0 || touched + nbytes > _Q4X_PREFAULT_CAP_BYTES) && continue
            GC.@preserve s begin
                base_ptr = pointer(s.data, s.offset0 + 1)
                @static if Sys.islinux()
                    # Page-align downward for madvise(MADV_WILLNEED = 3)
                    addr = UInt(base_ptr)
                    aligned_addr = addr & ~UInt(4095)
                    adv_len = Csize_t(nbytes + Int64(addr - aligned_addr))
                    ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), Ptr{Cvoid}(aligned_addr), adv_len, Cint(3))
                end
                # Sequential 4 KiB stride touch ensures zero minor/major page faults in decode
                off = Int64(1)
                while off <= nbytes
                    acc ⊻= unsafe_load(base_ptr, off)
                    off += Int64(4096)
                end
            end
            touched += nbytes
        end
    end
    dm.scratch[(:t1_prefault_acc, (ncmoe,))] = acc
    return touched
end

function _q4x_emit_shexp_t1!(dm::LavaQwen4exp, il::Int, x::Lava.LavaArray{Float32,2})
    p = "blk.$il."
    NE = size(x, 2)
    gs_w = _q4x_dev(dm, p * "ffn_gate_shexp.weight")
    us_w = _q4x_dev(dm, p * "ffn_up_shexp.weight")
    ds_w = _q4x_dev(dm, p * "ffn_down_shexp.weight")
    sg_w = _q4x_dev_row(dm, p * "ffn_gate_inp_shexp.weight")
    ff_sh = size(gs_w, 1)
    gs = _q4x_buf(dm, :ffn_gs, (1, ff_sh), true)
    us = _q4x_buf(dm, :ffn_us, (1, ff_sh), true)
    act = _q4x_buf(dm, :ffn_act, (1, ff_sh), true)
    sh = _q4x_buf(dm, :ffn_sh, (1, NE), true)
    sg = _q4x_buf(dm, :ffn_sg, (1, 1), true)
    _q4x_gemm!(gs, x, gs_w; xt=x)
    _q4x_gemm!(us, x, us_w; xt=x)
    _q4x_run!(_q4x_swiglu_kernel!, act, length(act), act, gs, us)
    _q4x_gemm!(sh, act, ds_w)
    rpw = _LQ8_LANES ÷ Int(Lava.device_subgroup_size())
    _q4x_row_dot_xt_kernel!(KA.get_backend(x))(
        sg, x, sg_w, 1, NE;
        ndrange=_LQ8_LANES * cld(1, rpw), workgroupsize=(_LQ8_LANES,),
    )
    return sh, sg
end

function _q4x_build_t1_capture!(dm::LavaQwen4exp, st::LavaQwen4expState, n_layers::Int, ncmoe::Int, pemb_cols::Int)
    cfg = dm.cpu.cfg
    cfg.head_dim <= 256 || return nothing
    NE, HC = cfg.n_embd, cfg.n_hc
    max_ctx = (cfg.qsa_top_k > 0 ? min(cfg.qsa_top_k, 2048) : 2048)
    max_ctx = max(max_ctx, st.pos + 512)
    if any(il -> cfg.attn_layer[il+1] && cfg.compress[il+1] > 0, 0:(n_layers-1)) && cfg.qsa_top_k > 0
        max_ctx = cfg.qsa_top_k
    end
    st.pos + 1 <= max_ctx || return nothing

    # Ensure BAR-mapped control/write buffers and HOST_CACHED D2H readback buffer exist
    ctrl_dev = _q4x_try_bar_buf(dm, :t1_ctrl, Int32, (4,))
    res_in_dev = _q4x_try_bar_buf(dm, :t1_res_in, Float32, (1, HC * NE))
    pemb_in_dev = pemb_cols > 0 ? _q4x_try_bar_buf(dm, :t1_pemb_in, Float32, (1, pemb_cols)) : nothing
    x_bar_dev = _q4x_try_bar_buf(dm, :t1_x_bar, Float32, (1, NE); host_cached=true)
    moe_bar_dev = _q4x_try_bar_buf(dm, :t1_moe_bar, Float32, (1, NE))
    (ctrl_dev === nothing || res_in_dev === nothing || x_bar_dev === nothing || moe_bar_dev === nothing) && return nothing
    pemb_cols > 0 && pemb_in_dev === nothing && return nothing
    for b in (ctrl_dev, res_in_dev, x_bar_dev, moe_bar_dev)
        b.buf[].mapped_ptr == Ptr{UInt8}(0) && return nothing
    end
    pemb_in_dev !== nothing && pemb_in_dev.buf[].mapped_ptr == Ptr{UInt8}(0) && return nothing

    ctrl_ptr = Ptr{Int32}(ctrl_dev.buf[].mapped_ptr + ctrl_dev.offset)
    res_in_ptr = Ptr{Float32}(res_in_dev.buf[].mapped_ptr + res_in_dev.offset)
    pemb_in_ptr = pemb_in_dev === nothing ? Ptr{Float32}(0) : Ptr{Float32}(pemb_in_dev.buf[].mapped_ptr + pemb_in_dev.offset)
    x_bar_ptr = Ptr{Float32}(x_bar_dev.buf[].mapped_ptr + x_bar_dev.offset)
    moe_bar_ptr = Ptr{Float32}(moe_bar_dev.buf[].mapped_ptr + moe_bar_dev.offset)

    # Preallocate fixed-capacity KV slabs so pointers stay stable across all T=1 steps
    bq = Lava.vk_context().default_bq
    NKV, HD = cfg.n_head_kv, cfg.head_dim
    for il in 0:(n_layers - 1)
        cfg.attn_layer[il+1] || continue
        for dct in (st.k, st.v)
            cur = get(dct, il, nothing)
            if cur === nothing
                dct[il] = Lava.LavaArray{Float32}(undef, max_ctx, NKV * HD)
            elseif size(cur, 1) < max_ctx
                bigger = Lava.LavaArray{Float32}(undef, max_ctx, NKV * HD)
                if st.pos > 0
                    _q4x_run!(_q4x_kv_copy_rows_kernel!, bigger, st.pos * NKV * HD, bigger, cur, st.pos)
                    Lava.flush!(bq, bq.device)
                end
                Lava.unsafe_free!(cur)
                dct[il] = bigger
            end
        end
    end

    # Classify GPU-resident vs CPU-MoE layers
    n_gpu = n_layers - ncmoe
    is_gpu_moe = fill(false, n_layers)
    gpu_hots = Vector{Any}(undef, n_layers)
    gpu_rts = Vector{Any}(undef, n_layers)
    cpu_layers = Int[]
    routers_raw = Any[]
    ge_raw = Any[]
    ue_raw = Any[]
    de_raw = Any[]
    _LHOT_PENDING[] = max(Int64(0), dm.dense_total - dm.bytes[])
    for il in 0:(n_layers - 1)
        p = "blk.$il."
        ge = Gesso.Inference._q4x_w(dm.cpu, p * "ffn_gate_exps.weight")
        ue = Gesso.Inference._q4x_w(dm.cpu, p * "ffn_up_exps.weight")
        de = Gesso.Inference._q4x_w(dm.cpu, p * "ffn_down_exps.weight")
        rt_w = (il < n_gpu) ? _q4x_dev_router(dm, p * "ffn_gate_inp.weight") : nothing
        if il < n_gpu && rt_w !== nothing && ge isa Gesso.Inference.GgufQuantSlice &&
           ue isa Gesso.Inference.GgufQuantSlice && de isa Gesso.Inference.GgufQuantSlice
            hot = _lhot_layer_full!(ge, ue, de)
            if _lhot_is_full(hot)
                is_gpu_moe[il+1] = true
                gpu_hots[il+1] = hot
                gpu_rts[il+1] = rt_w
                continue
            end
        end
        push!(cpu_layers, il)
        push!(routers_raw, Gesso.Inference._q4x_w(dm.cpu, p * "ffn_gate_inp.weight"))
        push!(ge_raw, ge)
        push!(ue_raw, ue)
        push!(de_raw, de)
    end
    R = isempty(routers_raw) ? Matrix{Float32} : typeof(routers_raw[1])
    E = isempty(ge_raw) ? Gesso.Inference.GgufQuantSlice : typeof(ge_raw[1])
    routers = R[r for r in routers_raw]
    ge_list = E[x for x in ge_raw]
    ue_list = E[x for x in ue_raw]
    de_list = E[x for x in de_raw]

    # Pre-fault CPU-MoE mmap slices once per (dm, ncmoe) within RSS cap to eliminate NVMe page faults
    !isempty(cpu_layers) && _q4x_prefault_cpu_moe!(dm, ge_list, ue_list, de_list, ncmoe)

    # Pre-initialize conv/ssm/ple_conv state buffers & save host snapshots before warmup/capture
    Lava.flush!(bq, bq.device)
    saved_conv = Dict{Int,Array{Float32}}()
    saved_ssm = Dict{Int,Array{Float32}}()
    saved_ple = Dict{Int,Array{Float32}}()
    for (il, a) in st.conv; saved_conv[il] = Array(a); end
    for (il, a) in st.ssm; saved_ssm[il] = Array(a); end
    for (il, a) in st.ple_conv; saved_ple[il] = Array(a); end

    # Pre-compute PLE toggle per layer so buffer routing is 100% deterministic
    ple_tags = Dict{Int,Symbol}()
    ple_t = false
    for il in 0:(n_layers - 1)
        if il in cfg.ple_layers
            ple_t = !ple_t
            ple_tags[il] = ple_t ? :ple_out_a : :ple_out_b
        end
    end

    # Emit one layer up through hc_ffn (returning res_after_attn, cur_ffn, inj_ffn)
    function emit_layer_pre_moe!(res_in, il::Int)
        res = res_in
        if il in cfg.ple_layers
            res = _q4x_dev_ple(dm, st, il, pemb_in_dev, res, nothing, 0;
                               keep_out=false, out_tag=ple_tags[il])
        end
        cur_a, inj_a = _q4x_dev_hc_mix(dm, res, "blk.$il.hc_attn"; own=true)
        cur_a = cfg.attn_layer[il+1] ? _q4x_dev_attn_t1_ctrl(dm, st, il, cur_a, ctrl_dev) :
                                       _q4x_dev_gdn(dm, st, il, cur_a, nothing, 0)
        res = _q4x_dev_hc_combine!(res, cfg, res, cur_a, inj_a, 0)
        cf_p, jf_p = _q4x_dev_hc_mix(dm, res, "blk.$il.hc_ffn"; own=true)
        return res, cf_p, jf_p
    end

    function emit_gpu_moe_and_combine!(res, cf_g, jf_g, il::Int)
        sh, sg = _q4x_emit_shexp_t1!(dm, il, cf_g)
        ghot = gpu_hots[il+1]
        grt = gpu_rts[il+1]
        moe_hits = _q4x_buf(dm, :ffn_moe_hits, (1, NE), true)
        moe_miss = _q4x_buf(dm, :ffn_moe_miss, (1, NE), true)
        route_dev, _, _ = _q4x_gpu_route_device!(dm, grt, cf_g, 1, NE, ghot.gate.n_exp, cfg.n_used)
        plan_dev = _lhot_win_plan_buf(max(1, 3 * cfg.n_used))
        _q4x_route_to_plan_t1_kernel!(KA.get_backend(cf_g))(
            plan_dev, route_dev, cfg.n_used; ndrange=32, workgroupsize=(32,),
        )
        _lhot_launch_win!(moe_hits, cf_g, ghot, plan_dev, cfg.n_used, 1)
        shg = _q4x_buf(dm, :ffn_shg, (1, NE), true)
        out = _q4x_buf(dm, :blk_out, (1, NE), true)
        _q4x_run!(_q4x_shgate_fused_kernel!, out, NE, shg, out, moe_hits, moe_miss, true, false, sh, sg, 1)
        return _q4x_dev_hc_combine!(res, cfg, res, out, jf_g, 0)
    end

    # Map each segment's exact buffer pointers via 1 warmup pass (also populates pipelines & state buffers!)
    unsafe_store!(ctrl_ptr, Int32(st.pos), 1)
    first_cpu = isempty(cpu_layers) ? n_layers : cpu_layers[1]

    # Warmup pass (also ensures all st.conv / st.ssm / st.ple_conv exist!)
    res_cur = res_in_dev
    cpu_res_at = Vector{Any}(undef, length(cpu_layers))
    cpu_cur_at = Vector{Any}(undef, length(cpu_layers))
    cpu_inj_at = Vector{Any}(undef, length(cpu_layers))
    cpu_sh_at = Vector{Any}(undef, length(cpu_layers))
    cpu_sg_at = Vector{Any}(undef, length(cpu_layers))
    cpu_idx = 0
    for il in 0:(n_layers - 1)
        res_cur, cur_f, inj_f = emit_layer_pre_moe!(res_cur, il)
        if is_gpu_moe[il+1]
            res_cur = emit_gpu_moe_and_combine!(res_cur, cur_f, inj_f, il)
        else
            cpu_idx += 1
            _q4x_run!(_q4x_copy_f32_kernel!, x_bar_dev, NE, x_bar_dev, cur_f)
            sh, sg = _q4x_emit_shexp_t1!(dm, il, cur_f)
            cpu_res_at[cpu_idx] = res_cur
            cpu_cur_at[cpu_idx] = cur_f
            cpu_inj_at[cpu_idx] = inj_f
            cpu_sh_at[cpu_idx] = sh
            cpu_sg_at[cpu_idx] = sg
            moe_hits = _q4x_buf(dm, :ffn_moe_hits, (1, NE), true)
            shg = _q4x_buf(dm, :ffn_shg, (1, NE), true)
            out = _q4x_buf(dm, :blk_out, (1, NE), true)
            _q4x_run!(_q4x_shgate_fused_kernel!, out, NE, shg, out, moe_hits, moe_bar_dev, false, true, sh, sg, 1)
            res_cur = _q4x_dev_hc_combine!(res_cur, cfg, res_cur, out, inj_f, 0)
        end
    end
    res_out_dev = res_cur
    Lava.flush!(bq, bq.device)

    # Now capture each segment cleanly with safe per-buffer barrier elision (default on)
    prev_elide = bq.barrier_elision
    prev_mode = bq.barrier_mode
    use_elide = get(ENV, "GESSO_Q4X_BARRIER_ELISION", "1") != "0"
    bq.barrier_elision = use_elide
    bq.barrier_mode = :memory
    seg_gpu_prefix = nothing
    seg_shexp = Vector{Lava.CapturedSequence}(undef, length(cpu_layers))
    seg_post = Vector{Lava.CapturedSequence}(undef, length(cpu_layers))
    try
        use_elide && Lava.reset_barrier_elision!(bq)
        seg_gpu_prefix = Lava.capture(bq) do
            r = res_in_dev
            for il in 0:(first_cpu - 1)
                r, cf, jf = emit_layer_pre_moe!(r, il)
                r = emit_gpu_moe_and_combine!(r, cf, jf, il)
            end
            if first_cpu < n_layers
                _, cf, _ = emit_layer_pre_moe!(r, first_cpu)
                _q4x_run!(_q4x_copy_f32_kernel!, x_bar_dev, NE, x_bar_dev, cf)
            end
        end
        for k in 1:length(cpu_layers)
            let il_k = cpu_layers[k],
                next_cpu = k < length(cpu_layers) ? cpu_layers[k + 1] : n_layers,
                cf_k = cpu_cur_at[k],
                res_k = cpu_res_at[k],
                inj_k = cpu_inj_at[k],
                sh_k = cpu_sh_at[k],
                sg_k = cpu_sg_at[k]
                use_elide && Lava.reset_barrier_elision!(bq)
                seg_shexp[k] = Lava.capture(bq) do
                    _q4x_emit_shexp_t1!(dm, il_k, cf_k)
                end
                use_elide && Lava.reset_barrier_elision!(bq)
                seg_post[k] = Lava.capture(bq) do
                    mh_b = _q4x_buf(dm, :ffn_moe_hits, (1, NE), true)
                    shg_b = _q4x_buf(dm, :ffn_shg, (1, NE), true)
                    out_b = _q4x_buf(dm, :blk_out, (1, NE), true)
                    _q4x_run!(_q4x_shgate_fused_kernel!, out_b, NE, shg_b, out_b, mh_b, moe_bar_dev, false, true, sh_k, sg_k, 1)
                    r = _q4x_dev_hc_combine!(res_k, cfg, res_k, out_b, inj_k, 0)
                    for jl in (il_k + 1):(next_cpu - 1)
                        r, cf, jf = emit_layer_pre_moe!(r, jl)
                        r = emit_gpu_moe_and_combine!(r, cf, jf, jl)
                    end
                    if next_cpu < n_layers
                        _, cf_next, _ = emit_layer_pre_moe!(r, next_cpu)
                        _q4x_run!(_q4x_copy_f32_kernel!, x_bar_dev, NE, x_bar_dev, cf_next)
                    end
                end
            end
        end
    finally
        bq.barrier_elision = prev_elide
        bq.barrier_mode = prev_mode
    end

    # Restore conv/ssm/ple_conv state modified by warmup + capture dry-run
    for (il, a) in st.conv
        h = get(saved_conv, il, nothing)
        if h === nothing; fill!(a, 0.0f0); else; copyto!(a, h); end
    end
    for (il, a) in st.ssm
        h = get(saved_ssm, il, nothing)
        if h === nothing; fill!(a, 0.0f0); else; copyto!(a, h); end
    end
    for (il, a) in st.ple_conv
        h = get(saved_ple, il, nothing)
        if h === nothing; fill!(a, 0.0f0); else; copyto!(a, h); end
    end
    Lava.flush!(bq, bq.device)

    return Q4XT1Capture(
        n_layers, ncmoe, max_ctx,
        ctrl_dev, ctrl_ptr,
        res_in_dev, res_in_ptr,
        pemb_in_dev, pemb_in_ptr,
        x_bar_dev, x_bar_ptr,
        moe_bar_dev, moe_bar_ptr,
        res_out_dev,
        seg_gpu_prefix, cpu_layers, seg_shexp, seg_post,
        routers, ge_list, ue_list, de_list,
    )
end

function _q4x_run_t1_capture!(
    dm::LavaQwen4exp, st::LavaQwen4expState, cap::Q4XT1Capture,
    res_host::Matrix{Float32}, pemb_host::Union{Nothing,Matrix{Float32}},
)
    cfg = dm.cpu.cfg
    NE, HC = cfg.n_embd, cfg.n_hc
    bq = Lava.vk_context().default_bq
    unsafe_store!(cap.ctrl_ptr, Int32(st.pos), 1)
    GC.@preserve res_host unsafe_copyto!(cap.res_in_ptr, pointer(res_host), length(res_host))
    if pemb_host !== nothing && cap.pemb_in_dev !== nothing
        GC.@preserve pemb_host unsafe_copyto!(cap.pemb_in_ptr, pointer(pemb_host), length(pemb_host))
    end
    Lava.replay!(cap.seg_gpu_prefix)
    Lava.flush!(bq, bq.device)

    ncpu = length(cap.cpu_layers)
    if ncpu > 0
        xh = _q4x_host_f32_buf(dm, :ffn_xh, (1, NE))
        moe_h = _q4x_host_f32_buf(dm, :ffn_moe_h, (1, NE))
        for k in 1:ncpu
            Lava.replay!(cap.seg_shexp[k])
            GC.@preserve xh unsafe_copyto!(pointer(xh), cap.x_bar_ptr, NE)
            Gesso.Inference._q4x_moe!(moe_h, xh, cap.routers[k], cap.ge[k], cap.ue[k], cap.de[k], cfg.n_used)
            GC.@preserve moe_h unsafe_copyto!(cap.moe_bar_ptr, pointer(moe_h), NE)
            Lava.replay!(cap.seg_post[k])
            Lava.flush!(bq, bq.device)
        end
    end
    # Return a fresh device copy owned by caller (caller may call Lava.unsafe_free!(r))
    ret = Lava.LavaArray{Float32}(undef, 1, HC * NE)
    _q4x_run!(_q4x_copy_f32_kernel!, ret, HC * NE, ret, cap.res_out_dev)
    st.pos += 1
    return ret
end

# --- forward and logits -----------------------------------------------------

"""
    qwen4exp_forward!(dm::LavaQwen4exp, st::LavaQwen4expState, tokens; n_layers, taps, fault)

Device counterpart of the CPU forward. Returns the device residual (T, n_hc *
n_embd). `taps` receives host Matrix{Float32} copies under the CPU names.
"""
function Gesso.Inference.qwen4exp_forward!(dm::LavaQwen4exp, st::LavaQwen4expState,
        tokens::AbstractVector{<:Integer}; n_layers::Int=dm.cpu.cfg.n_layer,
        taps=nothing, fault::Symbol=:none,
        tap_layers::Union{Nothing, AbstractVector{Int}}=nothing,
        tap_out::Union{Nothing, Ref{Matrix{Float32}}}=nothing,
        tap_dev_out::Union{Nothing, Ref{Any}}=nothing,
        gdn_replay::Union{Nothing, Q4XDeviceReplay}=nothing)
    cfg = dm.cpu.cfg
    toks = Vector{Int}(tokens)
    T = length(toks)
    T > 0 || error("qwen4exp_forward!: no tokens")
    gdn_replay === nothing || T <= gdn_replay.T_max || error("qwen4exp_forward!: T=$T exceeds replay T_max=$(gdn_replay.T_max)")
    0 < n_layers <= cfg.n_layer || error("qwen4exp_forward!: n_layers $n_layers out of 1..$(cfg.n_layer)")
    fc = _q4x_fault(fault)
    if any(il -> cfg.attn_layer[il+1] && cfg.compress[il+1] > 0, 0:(n_layers-1)) &&
       st.pos + T > cfg.qsa_top_k
        error("qwen4exp_forward!: context $(st.pos + T) exceeds the QSA top_k $(cfg.qsa_top_k); " *
              "the sparse-attention indexer is not implemented")
    end
    e = Gesso.Inference._q4x_rows(Gesso.Inference._q4x_w(dm.cpu, "token_embd.weight"), toks)
    own = taps === nothing
    last_ple = -1
    for il in 0:(n_layers-1)
        il in cfg.ple_layers && (last_ple = il)
    end
    res_host = repeat(e, 1, cfg.n_hc)
    pemb_host = isempty(cfg.ple_layers) ? nothing : Gesso.Inference._q4x_ple_embed(dm.cpu, st.host, toks)

    # Unlock 2: Lava.capture / replay! fast path for T=1 when static -ncmoe split is active
    ncmoe = _q4x_ncmoe_setting(dm)
    if T == 1 && own && fc == 0 && tap_layers === nothing && gdn_replay === nothing &&
       ncmoe >= 0 && get(ENV, "GESSO_Q4X_CAPTURE", "1") != "0"
        cap = st.t1_cap
        pemb_cols = pemb_host === nothing ? 0 : size(pemb_host, 2)
        if !(cap isa Q4XT1Capture) || cap.n_layers != n_layers || cap.ncmoe != ncmoe || st.pos + 1 > cap.max_ctx
            cap = _q4x_build_t1_capture!(dm, st, n_layers, ncmoe, pemb_cols)
            st.t1_cap = cap
        end
        if cap isa Q4XT1Capture
            return _q4x_run_t1_capture!(dm, st, cap, res_host, pemb_host)
        end
    end

    res = if own && last_ple >= 0
        rb = _q4x_buf(dm, :q4x_res_init, size(res_host), true)
        GC.@preserve res_host Lava.copy_buffer!(:upload, rb.buf[], Ptr{UInt8}(pointer(res_host)), sizeof(res_host); offset=rb.offset)
        rb
    else
        Lava.LavaArray{Float32}(res_host)
    end
    pemb = if pemb_host === nothing
        nothing
    else
        if own
            pb = _q4x_buf(dm, :q4x_pemb, size(pemb_host), true)
            GC.@preserve pemb_host Lava.copy_buffer!(:upload, pb.buf[], Ptr{UInt8}(pointer(pemb_host)), sizeof(pemb_host); offset=pb.offset)
            pb
        else
            Lava.LavaArray{Float32}(pemb_host)
        end
    end
    fc_hc = fc == 3 || fc == 4 ? fc : 0
    ple_toggle = false
    tap_dev = (tap_layers !== nothing && !isempty(tap_layers)) ?
        (tap_dev_out !== nothing ? _q4x_buf(dm, :q4x_tap_dev, (T, length(tap_layers) * cfg.n_embd), own) :
                                   Lava.LavaArray{Float32}(undef, T, length(tap_layers) * cfg.n_embd)) : nothing
    for il in 0:(n_layers-1)
        if tap_dev !== nothing && tap_layers !== nothing
            k = findfirst(==(il), tap_layers)
            if k !== nothing
                _q4x_run!(_q4x_hc_mean_kernel!, tap_dev, T * cfg.n_embd,
                          tap_dev, res, (k - 1) * cfg.n_embd, T, cfg.n_embd, cfg.n_hc)
            end
        end
        if il in cfg.ple_layers
            ple_toggle = !ple_toggle
            out_tag = ple_toggle ? :ple_out_a : :ple_out_b
            res = _q4x_dev_ple(dm, st, il, pemb, res, taps, fc;
                               gdn_replay, keep_out=(il == last_ple), out_tag)
        end
        cur, inj = _q4x_dev_hc_mix(dm, res, "blk.$il.hc_attn"; own=own)
        _q4x_dtap!(taps, "hc_mixed-$il", cur)
        cur = cfg.attn_layer[il+1] ? _q4x_dev_attn(dm, st, il, cur, taps) :
            _q4x_dev_gdn(dm, st, il, cur, taps, fc; gdn_replay)
        res = own ? _q4x_dev_hc_combine!(res, cfg, res, cur, inj, fc_hc) :
            _q4x_dev_hc_combine(cfg, res, cur, inj, fc_hc)
        _q4x_dtap!(taps, "hc_combine-$il", res)
        cur, inj = _q4x_dev_hc_mix(dm, res, "blk.$il.hc_ffn"; own=own)
        cur = _q4x_dev_ffn(dm, il, cur, taps)
        res = own ? _q4x_dev_hc_combine!(res, cfg, res, cur, inj, fc_hc) :
            _q4x_dev_hc_combine(cfg, res, cur, inj, fc_hc)
        _q4x_dtap!(taps, "l_last-$il", res)
    end
    if tap_dev !== nothing
        tap_out !== nothing && (tap_out[] = Array(tap_dev))
        if tap_dev_out !== nothing
            tap_dev_out[] = tap_dev
        else
            Lava.unsafe_free!(tap_dev)
        end
    end
    gdn_replay === nothing || (gdn_replay.T_recorded = T)
    st.pos += T
    return res
end

"""
    qwen4exp_logits(dm::LavaQwen4exp, res; taps=nothing) -> Vector{Float32}

Logits for the last row of the device residual.
"""
function Gesso.Inference.qwen4exp_logits(dm::LavaQwen4exp, res::Lava.LavaArray; taps=nothing)
    T, F = size(res)
    own = taps === nothing
    last = _q4x_buf(dm, :logits_last, (1, F), own)
    _q4x_run!(_q4x_last_row_kernel!, res, F, last, res, T)
    h, _ = _q4x_dev_hc_mix(dm, last, "output_hc"; inject=false, own=own)
    logits = _q4x_dmm(dm, h, "output.weight", :logits_out, own)
    _q4x_dtap!(taps, "result_norm", h)
    _q4x_dtap!(taps, "result_output", logits)
    return vec(Array(logits))
end

# --- Device-resident vkCmdCopyBuffer snapshot/rollback for Qwen4exp ---
# Because st.k / st.v are append-only slabs untouched in 1:snap.pos across
# speculative forwards, rollback copies ONLY GDN/PLE recurrent state on-device.

mutable struct Q4XDeviceSnapshot
    pos::Int
    host_pos::Int
    ple_tokens::Vector{Int}
    conv::Dict{Int, Lava.LavaArray{Float32, 2}}
    ssm::Dict{Int, Lava.LavaArray{Float32, 3}}
    ple_conv::Dict{Int, Lava.LavaArray{Float32, 2}}
end

function Q4XDeviceSnapshot()
    return Q4XDeviceSnapshot(
        0, 0, Int[],
        Dict{Int, Lava.LavaArray{Float32, 2}}(),
        Dict{Int, Lava.LavaArray{Float32, 3}}(),
        Dict{Int, Lava.LavaArray{Float32, 2}}(),
    )
end

function _q4x_dict_snap!(dst::Dict{Int, Lava.LavaArray{Float32, N}}, src::Dict{Int, Lava.LavaArray{Float32, N}}) where N
    for il in sort!(collect(keys(dst)))
        if !haskey(src, il)
            Lava.unsafe_free!(dst[il])
            delete!(dst, il)
        end
    end
    for il in sort!(collect(keys(src)))
        xa = src[il]
        cur = get(dst, il, nothing)
        if cur === nothing || size(cur) != size(xa)
            cur !== nothing && Lava.unsafe_free!(cur)
            cur = Lava.LavaArray{Float32, N}(undef, size(xa)...)
            dst[il] = cur
        end
        copyto!(cur, 1, xa, 1, length(xa))
    end
    return nothing
end

function _q4x_dict_restore!(dst::Dict{Int, Lava.LavaArray{Float32, N}}, src::Dict{Int, Lava.LavaArray{Float32, N}}) where N
    for il in sort!(collect(keys(dst)))
        if !haskey(src, il)
            Lava.unsafe_free!(dst[il])
            delete!(dst, il)
        end
    end
    for il in sort!(collect(keys(src)))
        xa = src[il]
        cur = get(dst, il, nothing)
        if cur === nothing || size(cur) != size(xa)
            cur !== nothing && Lava.unsafe_free!(cur)
            cur = Lava.LavaArray{Float32, N}(undef, size(xa)...)
            dst[il] = cur
        end
        copyto!(cur, 1, xa, 1, length(xa))
    end
    return nothing
end

function qwen4exp_snapshot!(snap::Q4XDeviceSnapshot, st::LavaQwen4expState)
    _q4x_dict_snap!(snap.conv, st.conv)
    _q4x_dict_snap!(snap.ssm, st.ssm)
    _q4x_dict_snap!(snap.ple_conv, st.ple_conv)
    snap.pos = st.pos
    snap.host_pos = st.host.pos
    resize!(snap.ple_tokens, length(st.host.ple_tokens))
    copyto!(snap.ple_tokens, st.host.ple_tokens)
    return snap
end

function qwen4exp_restore!(st::LavaQwen4expState, snap::Q4XDeviceSnapshot)
    _q4x_dict_restore!(st.conv, snap.conv)
    _q4x_dict_restore!(st.ssm, snap.ssm)
    _q4x_dict_restore!(st.ple_conv, snap.ple_conv)
    st.pos = snap.pos
    st.host.pos = snap.host_pos
    resize!(st.host.ple_tokens, length(snap.ple_tokens))
    copyto!(st.host.ple_tokens, snap.ple_tokens)
    return st
end

function qwen4exp_free_snapshot!(snap::Q4XDeviceSnapshot)
    for dct in (snap.conv, snap.ssm, snap.ple_conv)
        for v in values(dct)
            Lava.unsafe_free!(v)
        end
        empty!(dct)
    end
    return nothing
end

function qwen4exp_restore_replay!(
    dm::LavaQwen4exp,
    st::LavaQwen4expState,
    snap::Q4XDeviceSnapshot,
    replay::Q4XDeviceReplay,
    win_toks::AbstractVector{<:Integer},
    n_keep::Int,
)
    1 <= n_keep <= replay.T_recorded || error("qwen4exp_restore_replay!: invalid n_keep=$n_keep (recorded=$(replay.T_recorded))")
    qwen4exp_restore!(st, snap)
    cfg = dm.cpu.cfg
    nk, dk, nv, dv = cfg.ssm_nk, cfg.ssm_dk, cfg.ssm_nv, cfg.ssm_dv
    H_gdn = cfg.conv_kernel - 1
    C_gdn = 2 * nk * dk + nv * dv
    core_tmp = _q4x_buf(dm, :gdn_core_replay, (replay.T_max, nv, dv), true)
    hist_gdn = _q4x_buf(dm, :gdn_hist_tmp, (H_gdn, C_gdn), true)
    H_ple = (cfg.ple_kernel - 1) * cfg.ple_ngram
    C_ple = cfg.n_hc * cfg.n_embd
    hist_ple = isempty(cfg.ple_layers) ? nothing : _q4x_buf(dm, :ple_hist_tmp, (H_ple, C_ple), true)

    for il in 0:(cfg.n_layer - 1)
        if !cfg.attn_layer[il + 1]
            _q4x_run!(_q4x_hist_kernel!, hist_gdn, H_gdn * C_gdn, hist_gdn, snap.conv[il], replay.qkv[il], H_gdn, n_keep, C_gdn)
            copyto!(st.conv[il], 1, hist_gdn, 1, H_gdn * C_gdn)
            _q4x_gdn_fast!(
                core_tmp, replay.qd[il], replay.kd[il], replay.vd[il],
                replay.g[il], replay.beta[il], st.ssm[il];
                l2norm=true, v_head_tiled=true, seq=n_keep,
            )
        end
        if hist_ple !== nothing && il in cfg.ple_layers
            _q4x_run!(_q4x_hist_kernel!, hist_ple, H_ple * C_ple, hist_ple, snap.ple_conv[il], replay.ple_nrm[il], H_ple, n_keep, C_ple)
            copyto!(st.ple_conv[il], 1, hist_ple, 1, H_ple * C_ple)
        end
    end
    st.pos = snap.pos + n_keep
    if !isempty(cfg.ple_layers)
        n_hist = cfg.ple_ngram - 1
        toks_all = vcat(snap.ple_tokens, @view(win_toks[1:n_keep]))
        st.host.ple_tokens = toks_all[(end - n_hist + 1):end]
    end
    return st
end

function qwen4exp_free_replay!(replay::Q4XDeviceReplay)
    for dct in (replay.qkv, replay.qd, replay.kd, replay.vd, replay.g, replay.beta, replay.ple_nrm)
        for v in values(dct)
            Lava.unsafe_free!(v)
        end
        empty!(dct)
    end
    replay.T_recorded = 0
    return nothing
end
