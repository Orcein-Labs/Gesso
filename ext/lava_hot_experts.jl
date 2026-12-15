# Hot host experts on Lava: a device pool per host MoE layer.
#
# Host MoE layers run their routed experts on the CPU, and on a single-channel
# host that is bound by memory bandwidth. Routing is local in time, so each
# layer keeps its hottest experts in a device pool. For one decode token the
# hit experts run on the device while the host runs the misses, and the host
# partial sum is added on the device. The policy is the CUDA one
# (ext/cuda_hot_experts.jl): an exponentially decayed pick count per expert, and
# a missed expert that outscores the coldest resident replaces it, at most one
# eviction per layer per token plus fills while slots are empty.
#
# Fills are synchronous. Lava's host-to-device copy flushes the open batch, so a
# swap waits for the device, and the copy allocates a temporary per call. That
# is the v1 cost; the fill count is in the stats so its price can be read off.
#
# Prefill (T > 1) keeps the all-host route: a prompt's experts are spread over
# every row, so the pool would be a small share of the work and the fills would
# cost more than they save. The pool serves decode only, and lives only during
# decode: each multi-row prefill pass frees it so the pass has the device to
# itself, and the next decode token allocates it again against the memory then
# free, refilled with the experts that scored highest.
#
# Hits use the device expert GEMV with F32 activations, misses the host Q8_K
# route, so a pool changes the rounding of the output. Zero slots leave the
# output bit-identical to the all-host route, because the layer then never
# leaves the host path.

const _LHOT_DECAY = 0.99f0
const _LHOT_FILL = 2
const _LHOT_MARGIN = 1.0f0
const _LHOT_WIN_DECAY = 0.997f0
const _LHOT_WIN_MARGIN = 3.0f0
const _LHOT_EVICT_EVERY = 4
const _LHOT_FREEZE_HIT = 0.90f0
const _LHOT_RESERVE_MIB = 1024
const _LHOT_FALLBACK_MIB = 2048

# The NVIDIA driver takes a flat ~650-730 MiB of VRAM on the first real GPU work
# (measured on the 8 GB 5060 with Ornith 9B, Gemma 26B and Ornith 35B). It sits
# outside heap-0 usage, so the free probe taken at load still counts it as free
# and the VK_EXT_memory_budget budget drops by the same amount later. The weight
# budget reserves it up front.
const _LAVA_DRIVER_RESERVE_MIB = 768

# Opt-in on Lava (GESSO_TUNE=lava_hot_experts=1); GESSO_DISABLE=hot_experts
# turns it off on every backend.
_lhot_enabled() = env_tune(:lava_hot_experts, false) && !env_disabled(:hot_experts)

function _lhot_env_int(name::AbstractString, default::Int)
    raw = strip(get(ENV, name, ""))
    isempty(raw) && return default
    v = tryparse(Int, raw)
    v === nothing && error("$name must be an integer, got '$raw'")
    return v
end

mutable struct _LavaHotLayer
    id::Int
    gate::Gesso.Inference.GgufQuantSlice
    up::Gesso.Inference.GgufQuantSlice
    down::Gesso.Inference.GgufQuantSlice
    live::Bool                    # false until the next decode token gives it a pool
    nslots::Int
    pg::Any                       # device GpuQuantSlice per projection, nothing when nslots == 0
    pu::Any
    pd::Any
    pg_u32::Union{Nothing,Lava.LavaArray{UInt32,1}} # UInt32 derived views when 4-byte aligned, else nothing
    pu_u32::Union{Nothing,Lava.LavaArray{UInt32,1}}
    pd_u32::Union{Nothing,Lava.LavaArray{UInt32,1}}
    slot_of::Vector{Int}          # expert -> slot, 0 when not resident
    expert_in::Vector{Int}        # slot -> expert, 0 when empty
    free::Vector{Int}
    score::Vector{Float32}
    seen::Vector{Int}
    t::Int
    fills::Int
    evictions::Int
    hits::Int
    picks::Int
    tokens::Int
    restores::Int                 # pools refilled from scores after a prefill freed them
    experts::Matrix{Int}
    wts::Matrix{Float32}
    logits::Vector{Float32}
    order::Vector{Int}
    hit_s::Vector{Int}
    hit_w::Vector{Float32}
    miss_e::Vector{Int}
    miss_w::Vector{Float32}
    xf::Vector{Float32}
    yrow::Vector{Float32}
    win_count::Int
    win_seen::Vector{Int}
    last_seen_win::Vector{Int}
    last_evict_win::Int
    ema_hit::Float32
end

const _LHOT = IdDict{Any, _LavaHotLayer}()
const _LHOT_BUDGET = Ref{Int64}(-1)     # bytes for all pools, set at the first decode token
const _LHOT_LEFT = Ref{Int64}(0)        # bytes not yet given to a layer
const _LHOT_NLAYERS = Ref(0)            # pool-eligible expert layers of the loaded model
const _LHOT_PENDING = Ref{Int64}(0)     # dense bytes not yet uploaded by caller when probed early
const _LHOT_WARNED = Ref(false)

# Budget minus usage on the largest device-local heap that reports a budget;
# `nothing` when the driver reports none or the probe fails. Device arrays come
# from that heap alone. A second, small device-local heap (NVIDIA's ~246 MiB
# host-visible BAR window) holds none of them, and adding it in overstated the
# free memory by ~208 MiB on the 8 GB card, enough to OOM Gemma at ctx 8192.
function _lava_free_from_heaps(rows)
    best = nothing
    for r in rows
        r.device_local && r.budget > 0 || continue
        (best === nothing || r.size > best.size) && (best = r)
    end
    best === nothing && return nothing
    return max(Int64(0), Int64(best.budget) - Int64(best.usage))
end

function _lava_device_free_bytes()
    rows = try
        Lava.probe_device_memory_budget(Lava.vk_context())
    catch
        return nothing
    end
    return _lava_free_from_heaps(rows)
end

# Pool budget in bytes. GESSO_TUNE=hot_mib=N pins it. Otherwise it is the
# device-local heap budget minus usage, less GESSO_GPU_RESERVE_MIB. When the
# driver reports no budget (VK_EXT_memory_budget missing), a fixed 2048 MiB is
# used: the probe cannot tell a full card from an empty one, and 2048 MiB is
# well inside the 8 GB card.
function _lhot_budget_bytes()
    mib = Int64(1) << 20
    fixed = env_tune(:hot_mib, -1)
    fixed >= 0 && return Int64(fixed) * mib
    rows = try
        Lava.probe_device_memory_budget(Lava.vk_context())
    catch
        nothing
    end
    free = rows === nothing ? Int64(0) : something(_lava_free_from_heaps(rows), Int64(0))
    if free == 0
        if !_LHOT_WARNED[]
            _LHOT_WARNED[] = true
            @warn "lava hot experts: driver reports no memory budget, using a fixed $(_LHOT_FALLBACK_MIB) MiB pool budget"
        end
        return Int64(_LHOT_FALLBACK_MIB) * mib
    end
    # Reserve 25% of the device-local heap (clamped 1..2 GiB) plus any pending
    # dense weights not yet lazily uploaded, so total VRAM stays <= ~6.2 GiB on 8 GiB cards.
    env_res = _lhot_env_int("GESSO_GPU_RESERVE_MIB", -1)
    res_bytes = if env_res >= 0
        Int64(env_res) * mib
    else
        best = nothing
        for r in rows
            r.device_local && r.budget > 0 || continue
            (best === nothing || r.size > best.size) && (best = r)
        end
        q4 = best === nothing ? Int64(0) : div(Int64(best.size), 4)
        max(Int64(_LHOT_RESERVE_MIB) * mib, min(Int64(2048) * mib, q4))
    end
    return max(Int64(0), free - res_bytes - _LHOT_PENDING[])
end

function _lhot_budget_init!()
    _LHOT_BUDGET[] >= 0 && return _LHOT_BUDGET[]
    _LHOT_BUDGET[] = _lhot_budget_bytes()
    _LHOT_LEFT[] = _LHOT_BUDGET[]
    return _LHOT_BUDGET[]
end

# The pool is eligible only for expert types the Lava expert GEMV decodes, and
# only when the three banks share their shape, the way the host route assumes.
function _lhot_eligible(g, u, d)
    all(s -> _lq_expert_kind(s.ggml_type) !== nothing && s.bytes_per_expert > 0, (g, u, d)) ||
        return false
    g.n_exp == u.n_exp == d.n_exp || return false
    g.ne0 == u.ne0 && g.ne1 == u.ne1 || return false
    return d.ne0 == g.ne1 && d.ne1 == g.ne0
end

function _lhot_pool(bank, nslots::Int)
    # Allocate outside DevicePool's 64 MiB PoolBlocks so _lhot_suspend!() /
    # release_lava_hot_experts!() immediately returns pool VRAM to the driver
    # instead of being pinned by co-located dense weights or KV tensors.
    data = Lava.LavaArray{UInt8}(undef, nslots * bank.bytes_per_expert; scratch=true)
    return Gesso.Inference.GpuQuantSlice(
        data,
        bank.ggml_type,
        nslots,
        bank.ne0,
        bank.ne1,
        bank.bytes_per_expert,
        bank.blck_size,
    )
end

# Counts the layers that can take a pool, at to_device time, the way CUDA's
# `_hot_register!` does. Layers are created lazily in decode order, so without
# the count the hybrid's first layers would take the whole budget and the rest
# none. The previous model's pools go first: they are keyed by its gate banks.
function _lhot_register!(blocks)
    release_lava_hot_experts!()
    n = 0
    for bt in blocks
        (haskey(bt, :wexp_gate) && haskey(bt, :wexp_up) && haskey(bt, :wexp_down)) || continue
        g, u, d = bt.wexp_gate.storage, bt.wexp_up.storage, bt.wexp_down.storage
        all(s -> s isa Gesso.Inference.GgufQuantSlice, (g, u, d)) || continue
        _lhot_eligible(g, u, d) && (n += 1)
    end
    _LHOT_NLAYERS[] = n
    return n
end

# Creates a layer's state the first time its gate bank is seen, then gives it
# a pool whenever it has none: on the first decode token, and on the first one
# after a prefill pass freed it. The budget is split evenly over `nlayers` when
# the caller knows the count (qwen4exp), else over the count `_lhot_register!`
# took; with neither, layers take what they need in the order they are first
# seen.
function _lhot_layer!(gate, up, down, nlayers::Int)
    hot = get(_LHOT, gate, nothing)
    if hot === nothing
        hot = _lhot_state(gate, up, down)
        _LHOT[gate] = hot
    end
    hot.live || _lhot_alloc!(hot, nlayers)
    return hot
end

@inline _lhot_is_full(hot::_LavaHotLayer)::Bool = hot.live && hot.nslots == hot.gate.n_exp

# Allocate and upload ALL experts (1..n_exp) with identity slot mapping (`slot_of[e] == e`)
# for static `-ncmoe`-style GPU-resident MoE layers (zero misses, zero miss-slab DMA).
function _lhot_layer_full!(gate, up, down)
    hot = get(_LHOT, gate, nothing)
    if hot === nothing
        hot = _lhot_state(gate, up, down)
        _LHOT[gate] = hot
    end
    _lhot_is_full(hot) && return hot
    bpe = gate.bytes_per_expert + up.bytes_per_expert + down.bytes_per_expert
    if hot.live
        for p in (hot.pg, hot.pu, hot.pd)
            p === nothing || Lava.unsafe_free!(p.data)
        end
        hot.pg = hot.pu = hot.pd = nothing
        hot.pg_u32 = hot.pu_u32 = hot.pd_u32 = nothing
        _LHOT_LEFT[] += Int64(hot.nslots) * bpe
        hot.nslots = 0
        hot.live = false
    end
    _lhot_budget_init!()
    nexp = gate.n_exp
    need = Int64(nexp) * bpe
    max_bank = Int64(nexp) * max(gate.bytes_per_expert, up.bytes_per_expert, down.bytes_per_expert)
    if !_lhot_eligible(gate, up, down) || need > _LHOT_LEFT[] || max_bank > Int64(typemax(Int32))
        hot.nslots = 0
        hot.live = true
        return hot
    end
    pg = pu = pd = nothing
    try
        pg = _lhot_pool(gate, nexp)
        pu = _lhot_pool(up, nexp)
        pd = _lhot_pool(down, nexp)
    catch err
        @warn "lava hot experts: full-layer pool allocation failed, layer stays on host" layer=hot.id nexp exception=err
        for p in (pg, pu, pd)
            p === nothing || Lava.unsafe_free!(p.data)
        end
        hot.nslots = 0
        hot.live = true
        return hot
    end
    es = collect(1:nexp)
    for (pool, bank) in ((pg, gate), (pu, up), (pd, down))
        _lhot_upload_run!(pool, bank, es)
    end
    # Release mmap page-cache RSS for fully GPU-resident banks so CPU VmHWM stays well below 14 GiB
    @static if Sys.islinux()
        for bank in (gate, up, down)
            nb = Int64(bank.n_exp) * Int64(bank.bytes_per_expert)
            nb > 0 || continue
            GC.@preserve bank begin
                base_ptr = pointer(bank.data, bank.offset0 + 1)
                addr = UInt(base_ptr)
                aligned_addr = addr & ~UInt(4095)
                adv_len = Csize_t(nb + Int64(addr - aligned_addr))
                ccall(:madvise, Cint, (Ptr{Cvoid}, Csize_t, Cint), Ptr{Cvoid}(aligned_addr), adv_len, Cint(4))
            end
        end
    end
    hot.nslots = nexp
    hot.pg, hot.pu, hot.pd = pg, pu, pd
    hot.pg_u32 = _lhot_u32_view(pg.data)
    hot.pu_u32 = _lhot_u32_view(pu.data)
    hot.pd_u32 = _lhot_u32_view(pd.data)
    @inbounds for e in 1:nexp
        hot.slot_of[e] = e
    end
    hot.expert_in = es
    hot.free = Int[]
    hot.live = true
    _LHOT_LEFT[] -= need
    return hot
end

function _lhot_u32_view(data::Lava.LavaArray{UInt8,1})
    (data.offset & 3) == 0 && (length(data) & 3) == 0 && length(data) >= 4 || return nothing
    return Lava.GPUArrays.derive(UInt32, data, (length(data) >> 2,), 0)
end

function _lhot_state(gate, up, down)
    nexp = gate.n_exp
    h = gate.ne0
    return _LavaHotLayer(
        length(_LHOT) + 1,
        gate,
        up,
        down,
        false,
        0,
        nothing,
        nothing,
        nothing,
        nothing,
        nothing,
        nothing,
        zeros(Int, nexp),
        Int[],
        Int[],
        zeros(Float32, nexp),
        zeros(Int, nexp),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        Matrix{Int}(undef, 0, 0),
        Matrix{Float32}(undef, 0, 0),
        Vector{Float32}(undef, nexp),
        Vector{Int}(undef, nexp),
        Int[],
        Float32[],
        Int[],
        Float32[],
        Vector{Float32}(undef, h),
        Vector{Float32}(undef, h),
        0,
        zeros(Int, nexp),
        zeros(Int, nexp),
        -_LHOT_EVICT_EVERY,
        0.0f0,
    )
end

function _lhot_alloc!(hot::_LavaHotLayer, nlayers::Int)
    gate, up, down = hot.gate, hot.up, hot.down
    total = _lhot_budget_init!()
    bpe = gate.bytes_per_expert + up.bytes_per_expert + down.bytes_per_expert
    n = nlayers > 0 ? nlayers : _LHOT_NLAYERS[]
    share = n > 0 ? min(_LHOT_LEFT[], div(total, n)) : _LHOT_LEFT[]
    # Slot offsets into a pool stay inside Int32, as in the CUDA pool.
    nslots = _lhot_eligible(gate, up, down) ?
        min(gate.n_exp, div(Int(share), bpe), div(Int(typemax(Int32)), bpe)) : 0
    pg = pu = pd = nothing
    if nslots > 0
        try
            pg = _lhot_pool(gate, nslots)
            pu = _lhot_pool(up, nslots)
            pd = _lhot_pool(down, nslots)
        catch err
            @warn "lava hot experts: pool allocation failed, this layer stays on the host" layer=hot.id nslots exception=err
            for p in (pg, pu, pd)
                p === nothing || Lava.unsafe_free!(p.data)
            end
            nslots = 0
            pg = pu = pd = nothing
        end
    end
    hot.nslots = nslots
    hot.pg, hot.pu, hot.pd = pg, pu, pd
    hot.pg_u32 = pg === nothing ? nothing : _lhot_u32_view(pg.data)
    hot.pu_u32 = pu === nothing ? nothing : _lhot_u32_view(pu.data)
    hot.pd_u32 = pd === nothing ? nothing : _lhot_u32_view(pd.data)
    fill!(hot.slot_of, 0)
    hot.expert_in = zeros(Int, nslots)
    hot.free = collect(nslots:-1:1)
    hot.live = true
    _LHOT_LEFT[] -= Int64(nslots) * bpe
    nslots > 0 && _lhot_restore!(hot)
    return hot
end

# Refills a fresh pool with the experts that scored highest before the last
# prefill freed it, so decode does not start cold. Scores survive a suspend;
# on a layer's first pool every score is zero and nothing is copied.
# The chosen experts take slots 1..k, so each projection goes up as one run of
# consecutive slots, staged on the host in chunks of at most _LHOT_STAGE_MIB.
function _lhot_restore!(hot::_LavaHotLayer)
    nexp = length(hot.score)
    dec = hot.win_count > 0 ? _LHOT_WIN_DECAY : _LHOT_DECAY
    v = Float32[_lhot_score(hot, e; decay=dec) for e in 1:nexp]
    es = Int[]
    for e in partialsortperm(v, 1:min(hot.nslots, nexp); rev=true)
        v[e] > 0.0f0 || break
        push!(es, e)
    end
    k = length(es)
    k == 0 && return 0
    for (pool, bank) in ((hot.pg, hot.gate), (hot.pu, hot.up), (hot.pd, hot.down))
        _lhot_upload_run!(pool, bank, es)
    end
    for (slot, e) in enumerate(es)
        hot.expert_in[slot] = e
        hot.slot_of[e] = slot
    end
    hot.free = collect(hot.nslots:-1:k+1)
    hot.restores += 1
    return k
end

const _LHOT_STAGE_MIB = 64
const _LHOT_STAGE = Ref(UInt8[])

function _lhot_upload_run!(pool, bank, es::Vector{Int};
                           per::Int=max(1, (_LHOT_STAGE_MIB << 20) ÷ bank.bytes_per_expert))
    I = Gesso.Inference
    b = bank.bytes_per_expert
    stage = _LHOT_STAGE[]
    i = 1
    while i <= length(es)
        n = min(per, length(es) - i + 1)
        length(stage) < n * b && resize!(stage, n * b)
        for j in 0:n-1
            copyto!(stage, j * b + 1, bank.data, I._quant_expert_off0(bank, es[i+j]) + 1, b)
        end
        GC.@preserve stage _lhot_upload!(pool, i, pointer(stage), n * b)
        i += n
    end
    return
end

# Host bytes straight into a pool at a slot. Lava's copyto! from an Array
# allocates a host copy of the source first; this goes through its staging
# buffer alone.
_lhot_upload!(pool, slot::Int, src::Ptr{UInt8}, nbytes::Int) =
    Lava.copy_buffer!(:upload, pool.data.buf[], src, nbytes;
                      offset=pool.data.offset + (slot - 1) * pool.bytes_per_expert)

# Frees every layer's pool and gives the empty blocks back to the driver. A
# multi-row prefill pass calls it first: its activations grow with the pass,
# and a pool sized at an earlier decode token, after a shorter prefill, leaves
# a longer one too little room. Scores are kept for the restore.
function _lhot_suspend!()
    any(h -> h.live && h.nslots > 0, values(_LHOT)) || (_LHOT_MISS_SLAB[] === nothing && return false)
    # A decode token's hit GEMVs may still be queued against the pools.
    KA.synchronize(KALava())
    for hot in values(_LHOT)
        for p in (hot.pg, hot.pu, hot.pd)
            p === nothing || Lava.unsafe_free!(p.data)
        end
        for u in (hot.pg_u32, hot.pu_u32, hot.pd_u32)
            u === nothing || Lava.unsafe_free!(u)
        end
        hot.pg = hot.pu = hot.pd = nothing
        hot.pg_u32 = hot.pu_u32 = hot.pd_u32 = nothing
        hot.nslots = 0
        fill!(hot.slot_of, 0)
        hot.expert_in = Int[]
        hot.free = Int[]
        hot.live = false
        hot.ema_hit = 0.0f0
    end
    _lhot_free_miss_slab!()
    _LHOT_BUDGET[] = -1
    _LHOT_LEFT[] = 0
    _LHOT_PENDING[] = 0
    try
        Lava.drain_deferred_frees!(KALava().dispatch_bq)
    catch
    end
    Lava.trim_gpu_pool!()
    return true
end

Gesso.Inference._backend_prefill_pass!(::LavaBackend, n::Int) = (n > 1 && _lhot_suspend!(); nothing)

# Whether this token takes the device pool: decode only, every bank a host
# GgufQuantSlice, and a layer with at least one slot. Creates the layer state.
function _lhot_wants(xh, gate, up, down, nlayers::Int)
    _lhot_enabled() || return false
    size(xh, 1) == 1 || return false
    (gate isa Gesso.Inference.GgufQuantSlice && up isa Gesso.Inference.GgufQuantSlice &&
     down isa Gesso.Inference.GgufQuantSlice) || return false
    return _lhot_layer!(gate, up, down, nlayers).nslots > 0
end

_lhot_score(hot::_LavaHotLayer, e::Int; decay::Float32=_LHOT_DECAY) = begin
    dt = hot.t - hot.seen[e]
    dt == 0 ? hot.score[e] : hot.score[e] * decay ^ dt
end

function _lhot_observe!(hot::_LavaHotLayer, picks, n_used::Int; decay::Float32=_LHOT_DECAY)
    hot.t += 1
    @inbounds for k in 1:n_used
        e = picks[k]
        hot.score[e] = _lhot_score(hot, e; decay) + 1.0f0
        hot.seen[e] = hot.t
    end
    return
end

# Copies one expert's gate, up and down bytes into a slot. The host bank holds
# the bytes at a 0-based offset; the pool's slot s starts at (s - 1) * bpe.
function _lhot_fill!(hot::_LavaHotLayer, slot::Int, e::Int)
    I = Gesso.Inference
    for (pool, bank) in ((hot.pg, hot.gate), (hot.pu, hot.up), (hot.pd, hot.down))
        GC.@preserve bank _lhot_upload!(pool, slot, pointer(bank.data, I._quant_expert_off0(bank, e) + 1),
                                        bank.bytes_per_expert)
    end
    return
end

# Starts at most _LHOT_FILL copies for this token's misses: into empty slots
# first, then at most one eviction of the coldest resident the token did not
# pick. A miss must outscore the victim by the margin, so experts at the edge of
# residency do not trade places every token.
function _lhot_plan!(hot::_LavaHotLayer, picks, n_used::Int)
    evicted = false
    for _ in 1:_LHOT_FILL
        best = 0
        bs = -1.0f0
        @inbounds for k in 1:n_used
            e = picks[k]
            hot.slot_of[e] == 0 || continue
            v = _lhot_score(hot, e)
            if v > bs
                best = e
                bs = v
            end
        end
        best == 0 && break
        if !isempty(hot.free)
            slot = pop!(hot.free)
        elseif !evicted
            slot = 0
            vs = typemax(Float32)
            @inbounds for s in 1:hot.nslots
                e = hot.expert_in[s]
                (e > 0 && hot.seen[e] != hot.t) || continue
                v = _lhot_score(hot, e)
                if v < vs
                    slot = s
                    vs = v
                end
            end
            (slot == 0 || vs + _LHOT_MARGIN >= bs) && break
            hot.slot_of[hot.expert_in[slot]] = 0
            hot.expert_in[slot] = 0
            evicted = true
            hot.evictions += 1
        else
            break
        end
        _lhot_fill!(hot, slot, best)
        hot.expert_in[slot] = best
        hot.slot_of[best] = slot
        hot.fills += 1
    end
    return
end

# A slice nobody registered takes the host route with no pool. It is not
# registered here: registration fixes the layer's slot count, and only
# _lhot_wants is allowed to decide that.
function _lhot_host_decode!(y, xh, router, gate, up, down, n_used::Int)
    I = Gesso.Inference
    h = gate.ne0
    experts = Matrix{Int}(undef, n_used, 1)
    wts = Matrix{Float32}(undef, n_used, 1)
    logits = Vector{Float32}(undef, gate.n_exp)
    order = Vector{Int}(undef, gate.n_exp)
    yrow = zeros(Float32, h)
    xf = Float32[xh[1, i] for i in 1:h]
    if I._moe_route_token!(experts, wts, 1, xh, router, logits, order, n_used)
        I._moe_host_experts_f32!(yrow, xf, view(experts, :, 1), view(wts, :, 1), n_used, gate, up, down)
    end
    copyto!(y, 1, yrow, 1, h)
    return y
end

# --- Batched hits ---------------------------------------------------------------
# A token's hits go to the device as two dispatches per layer, not four per hit:
# recording a dispatch costs about as much as running a small expert GEMV, so
# one launch per projection per hit spent more host time than the hits saved.
# Up to _LHOT_BATCH hits go per launch. Their slots and routing weights travel
# as scalar kernel arguments, so nothing is copied to the device and the open
# batch is not flushed. Each workgroup is _LQ_LANES lanes on one output row, the
# layout of _lq_gemv_kernel!.

const _LHOT_BATCH = 8

@inline _lhot_pick(j, a1, a2, a3, a4, a5, a6, a7, a8) =
    j == 1 ? a1 : j == 2 ? a2 : j == 3 ? a3 : j == 4 ? a4 :
    j == 5 ? a5 : j == 6 ? a6 : j == 7 ? a7 : a8

# A[(j-1)*ff + r] = silu(Wg_j[r, :] x) * (Wu_j[r, :] x) for hit j, row r.
@kernel cpu=false function _lhot_gateup_kernel!(
    A, Wg, Wu, X, kv, g2, g3, ks,
    kind_g::Int, kind_u::Int, ne0::Int, ff::Int,
    bpe_g::Int, bpe_u::Int, rb_g::Int, rb_u::Int,
    s1::Int, s2::Int, s3::Int, s4::Int, s5::Int, s6::Int, s7::Int, s8::Int,
)
    tl = @index(Local, Linear)
    r = @index(Group, Linear)
    part = @localmem Float32 (2 * _LQ_LANES,)
    sgs = Lava.subgroup_size()
    sgid = (tl - 1) ÷ sgs
    nsg = _LQ_LANES ÷ sgs
    lane0 = Lava.subgroup_lane() == 0
    j = (r - 1) ÷ ff + 1
    row = (r - 1) % ff
    s = _lhot_pick(j, s1, s2, s3, s4, s5, s6, s7, s8)
    og = (s - 1) * bpe_g + row * rb_g
    ou = (s - 1) * bpe_u + row * rb_u
    accg = 0.0f0
    accu = 0.0f0
    e = tl - 1
    while e < ne0
        xe = X[e+1]
        accg += _lq_elem(kind_g, Wg, kv, g2, g3, ks, og, e) * xe
        accu += _lq_elem(kind_u, Wu, kv, g2, g3, ks, ou, e) * xe
        e += _LQ_LANES
    end
    redg = Lava.subgroup_add(accg)
    redu = Lava.subgroup_add(accu)
    if lane0
        part[sgid+1] = redg
        part[_LQ_LANES+sgid+1] = redu
    end
    @synchronize
    if tl == 1
        g = 0.0f0
        u = 0.0f0
        for i in 1:nsg
            g += part[i]
            u += part[_LQ_LANES+i]
        end
        A[r] = g / (1.0f0 + exp(-g)) * u
    end
end

# Y[r] = sum_j w_j * (Wd_j[r, :] A_j) + beta * Y[r], over nh hits.
@kernel cpu=false function _lhot_down_kernel!(
    Y, Wd, A, kv, g2, g3, ks,
    kind::Int, ff::Int, bpe::Int, rb::Int, nh::Int, beta::Float32,
    s1::Int, s2::Int, s3::Int, s4::Int, s5::Int, s6::Int, s7::Int, s8::Int,
    w1::Float32, w2::Float32, w3::Float32, w4::Float32,
    w5::Float32, w6::Float32, w7::Float32, w8::Float32,
)
    tl = @index(Local, Linear)
    r = @index(Group, Linear)
    part = @localmem Float32 (_LQ_LANES,)
    sgs = Lava.subgroup_size()
    sgid = (tl - 1) ÷ sgs
    nsg = _LQ_LANES ÷ sgs
    lane0 = Lava.subgroup_lane() == 0
    acc = 0.0f0
    for j in 1:nh
        s = _lhot_pick(j, s1, s2, s3, s4, s5, s6, s7, s8)
        w = _lhot_pick(j, w1, w2, w3, w4, w5, w6, w7, w8)
        off = (s - 1) * bpe + (r - 1) * rb
        a0 = (j - 1) * ff
        part_j = 0.0f0
        e = tl - 1
        while e < ff
            part_j += _lq_elem(kind, Wd, kv, g2, g3, ks, off, e) * A[a0+e+1]
            e += _LQ_LANES
        end
        acc += w * part_j
    end
    red = Lava.subgroup_add(acc)
    if lane0
        part[sgid+1] = red
    end
    @synchronize
    if tl == 1
        t = 0.0f0
        for i in 1:nsg
            t += part[i]
        end
        # beta == 0 must not read Y: the scratch may be uninitialized.
        Y[r] = beta == 0.0f0 ? t : t + beta * Y[r]
    end
end

# Lock-free 1-subgroup-per-(hit, row) u32-coalesced gate+up+SwiGLU for T=1 decode.
@kernel cpu=false function _lhot_gateup_dec4_warp_k!(
    A, Wg32, Wu32, X, kv, g2, g3, ks,
    ne0::Int, ff::Int, bpe_g::Int, bpe_u::Int, rb_g::Int, rb_u::Int, n::Int,
    s1::Int, s2::Int, s3::Int, s4::Int, s5::Int, s6::Int, s7::Int, s8::Int,
    ::Val{KG}, ::Val{KU}, ::Val{U8},
) where {KG,KU,U8}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    r = (g - 1) * (_LQ8_LANES ÷ sgs) + sgid + 1
    r <= ff * n || return
    j = (r - 1) ÷ ff + 1
    row = (r - 1) % ff
    s = _lhot_pick(j, s1, s2, s3, s4, s5, s6, s7, s8)
    og = (s - 1) * bpe_g + row * rb_g
    ou = (s - 1) * bpe_u + row * rb_u
    bsb_g = _lq_dec4_bsb(Val(KG))
    bsb_u = _lq_dec4_bsb(Val(KU))
    nsb = ne0 >> 8
    ag = 0.0f0
    au = 0.0f0
    sb = 0
    if U8
        while sb < nsb
            dbg, sgg, gw0, gw1 = _lq_unpack8_spec(Val(KG), Wg32, og + sb * bsb_g, lane, g2, g3, ks)
            dbu, sgu, uw0, uw1 = _lq_unpack8_spec(Val(KU), Wu32, ou + sb * bsb_u, lane, g2, g3, ks)
            xb = sb * 256 + 8 * lane + 1
            x0 = X[xb]; x1 = X[xb+1]; x2 = X[xb+2]; x3 = X[xb+3]
            g0, g1, g2v, g3v = _lq_grid_dec4(dbg, gw0, sgg & UInt32(0x0f))
            u0, u1, u2, u3 = _lq_grid_dec4(dbu, uw0, sgu & UInt32(0x0f))
            ag += g0 * x0 + g1 * x1 + g2v * x2 + g3v * x3
            au += u0 * x0 + u1 * x1 + u2 * x2 + u3 * x3
            x4 = X[xb+4]; x5 = X[xb+5]; x6 = X[xb+6]; x7 = X[xb+7]
            g4, g5, g6, g7 = _lq_grid_dec4(dbg, gw1, (sgg >> 4) & UInt32(0x0f))
            u4, u5, u6, u7 = _lq_grid_dec4(dbu, uw1, (sgu >> 4) & UInt32(0x0f))
            ag += g4 * x4 + g5 * x5 + g6 * x6 + g7 * x7
            au += u4 * x4 + u5 * x5 + u6 * x6 + u7 * x7
            sb += 1
        end
    else
        while sb < nsb
            bg_sb = og + sb * bsb_g
            bu_sb = ou + sb * bsb_u
            c = lane
            while c < 64
                g0, g1, g2v, g3v = _lq_dec4_spec(Val(KG), Wg32, bg_sb, c, kv, g2, g3, ks)
                u0, u1, u2, u3 = _lq_dec4_spec(Val(KU), Wu32, bu_sb, c, kv, g2, g3, ks)
                xb = sb * 256 + 4 * c + 1
                x0 = X[xb]; x1 = X[xb+1]; x2 = X[xb+2]; x3 = X[xb+3]
                ag += g0 * x0 + g1 * x1 + g2v * x2 + g3v * x3
                au += u0 * x0 + u1 * x1 + u2 * x2 + u3 * x3
                c += sgs
            end
            sb += 1
        end
    end
    rg = Lava.subgroup_add(ag)
    ru = Lava.subgroup_add(au)
    lane == 0 && (A[r] = (rg / (1.0f0 + exp(-rg))) * ru)
end

@kernel cpu=false function _lhot_down_dec4_warp_k!(
    Y, Wd32, A, kv, g2, g3, ks,
    ff::Int, h::Int, bpe::Int, rb::Int, nh::Int, beta::Float32,
    s1::Int, s2::Int, s3::Int, s4::Int, s5::Int, s6::Int, s7::Int, s8::Int,
    w1::Float32, w2::Float32, w3::Float32, w4::Float32,
    w5::Float32, w6::Float32, w7::Float32, w8::Float32,
    ::Val{KD}, ::Val{U8},
) where {KD,U8}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    r = (g - 1) * (_LQ8_LANES ÷ sgs) + sgid + 1
    r <= h || return
    bsb = _lq_dec4_bsb(Val(KD))
    nsb = ff >> 8
    acc = 0.0f0
    for j in 1:nh
        s = _lhot_pick(j, s1, s2, s3, s4, s5, s6, s7, s8)
        w = _lhot_pick(j, w1, w2, w3, w4, w5, w6, w7, w8)
        off = (s - 1) * bpe + (r - 1) * rb
        a0 = (j - 1) * ff
        part_j = 0.0f0
        sb = 0
        if U8
            while sb < nsb
                dbd, sgd, dw0, dw1 = _lq_unpack8_spec(Val(KD), Wd32, off + sb * bsb, lane, g2, g3, ks)
                ab = a0 + sb * 256 + 8 * lane + 1
                d0, d1, d2, d3 = _lq_grid_dec4(dbd, dw0, sgd & UInt32(0x0f))
                part_j += d0 * A[ab] + d1 * A[ab+1] + d2 * A[ab+2] + d3 * A[ab+3]
                d4, d5, d6, d7 = _lq_grid_dec4(dbd, dw1, (sgd >> 4) & UInt32(0x0f))
                part_j += d4 * A[ab+4] + d5 * A[ab+5] + d6 * A[ab+6] + d7 * A[ab+7]
                sb += 1
            end
        else
            while sb < nsb
                bd_sb = off + sb * bsb
                c = lane
                while c < 64
                    d0, d1, d2, d3 = _lq_dec4_spec(Val(KD), Wd32, bd_sb, c, kv, g2, g3, ks)
                    ab = a0 + sb * 256 + 4 * c + 1
                    part_j += d0 * A[ab] + d1 * A[ab+1] + d2 * A[ab+2] + d3 * A[ab+3]
                    c += sgs
                end
                sb += 1
            end
        end
        acc += w * part_j
    end
    red = Lava.subgroup_add(acc)
    if lane == 0
        Y[r] = beta == 0.0f0 ? red : red + beta * Y[r]
    end
end

# acc = sum over the token's hits of w_j * expert_j(xv), on the device.
function _lhot_hits!(acc, xv, hot::_LavaHotLayer, nh::Int)
    pg, pu, pd = hot.pg, hot.pu, hot.pd
    h = pg.ne0
    ff = pg.ne1
    tb = _lq_tables()
    be = Lava.KernelAbstractions.get_backend(xv)
    kg = _lq_expert_kind(pg.ggml_type)
    ku = _lq_expert_kind(pu.ggml_type)
    kd = _lq_expert_kind(pd.ggml_type)
    rb_g, rb_u, rb_d = pg.bytes_per_expert ÷ ff, pu.bytes_per_expert ÷ ff, pd.bytes_per_expert ÷ h
    use_gu_dec4 = hot.pg_u32 !== nothing && hot.pu_u32 !== nothing &&
                  _lq_dec4_eligible(kg) && _lq_dec4_eligible(ku) &&
                  (h & 255) == 0 && (rb_g & 1) == 0 && (rb_u & 1) == 0
    use_dn_dec4 = hot.pd_u32 !== nothing && _lq_dec4_eligible(kd) &&
                  (ff & 255) == 0 && (rb_d & 1) == 0
    sgs = Int(Lava.device_subgroup_size())
    rpw = _LQ8_LANES ÷ sgs
    A = _lq_scratch(Float32, :lhot_a, (ff * _LHOT_BATCH,))
    gateup = use_gu_dec4 ? nothing : _lhot_gateup_kernel!(be)
    down = use_dn_dec4 ? nothing : _lhot_down_kernel!(be)
    vkg, vku, vkd = _lq_spec_val(kg), _lq_spec_val(ku), _lq_spec_val(kd)
    vgu_u8 = (sgs == 32 && _lq_unpack8_eligible(kg) && _lq_unpack8_eligible(ku)) ? Val(true) : Val(false)
    vdn_u8 = (sgs == 32 && _lq_unpack8_eligible(kd)) ? Val(true) : Val(false)
    j0 = 0
    while j0 < nh
        n = min(_LHOT_BATCH, nh - j0)
        base_j = j0
        s = ntuple(k -> k <= n ? hot.hit_s[base_j+k] : 1, _LHOT_BATCH)
        w = ntuple(k -> k <= n ? hot.hit_w[base_j+k] : 0.0f0, _LHOT_BATCH)
        if use_gu_dec4
            _lhot_gateup_dec4_warp_k!(be)(
                A, hot.pg_u32, hot.pu_u32, xv, tb.kv, tb.g2, tb.g3, tb.ks,
                h, ff, pg.bytes_per_expert, pu.bytes_per_expert, rb_g, rb_u, n,
                s..., vkg, vku, vgu_u8;
                ndrange=_LQ8_LANES * cld(ff * n, rpw), workgroupsize=(_LQ8_LANES,),
            )
        else
            gateup(
                A, pg.data, pu.data, xv, tb.kv, tb.g2, tb.g3, tb.ks,
                kg, ku, h, ff,
                pg.bytes_per_expert, pu.bytes_per_expert, rb_g, rb_u,
                s...;
                ndrange=_LQ_LANES * ff * n,
                workgroupsize=(_LQ_LANES,),
            )
        end
        if use_dn_dec4
            _lhot_down_dec4_warp_k!(be)(
                acc, hot.pd_u32, A, tb.kv, tb.g2, tb.g3, tb.ks,
                ff, h, pd.bytes_per_expert, rb_d, n,
                j0 == 0 ? 0.0f0 : 1.0f0,
                s..., w..., vkd, vdn_u8;
                ndrange=_LQ8_LANES * cld(h, rpw), workgroupsize=(_LQ8_LANES,),
            )
        else
            down(
                acc, pd.data, A, tb.kv, tb.g2, tb.g3, tb.ks,
                kd, ff, pd.bytes_per_expert, rb_d, n,
                j0 == 0 ? 0.0f0 : 1.0f0,
                s..., w...;
                ndrange=_LQ_LANES * h,
                workgroupsize=(_LQ_LANES,),
            )
        end
        j0 += n
    end
    return acc
end

# One decode token through a layer's pool. `y` is the device (1, h) output and
# is written in full. The hybrid and qwen4exp routes call `_lhot_wants` first,
# which registers the layer; a slice that was never registered takes the host
# route instead of throwing.
function _lhot_moe_decode!(y, x, xh, router, gate, up, down, n_used::Int)
    I = Gesso.Inference
    hot = get(_LHOT, gate, nothing)
    hot === nothing && return _lhot_host_decode!(y, xh, router, gate, up, down, n_used)
    h = gate.ne0
    ff = gate.ne1
    hot.tokens += 1
    if size(hot.experts, 1) != n_used
        hot.experts = Matrix{Int}(undef, n_used, 1)
        hot.wts = Matrix{Float32}(undef, n_used, 1)
        resize!(hot.hit_s, n_used)
        resize!(hot.hit_w, n_used)
        resize!(hot.miss_e, n_used)
        resize!(hot.miss_w, n_used)
    end
    live = I._moe_route_token!(hot.experts, hot.wts, 1, xh, router, hot.logits, hot.order, n_used)
    fill!(hot.yrow, 0.0f0)
    nh = 0
    nm = 0
    if live
        ex = view(hot.experts, :, 1)
        wt = view(hot.wts, :, 1)
        _lhot_observe!(hot, ex, n_used)
        # Classify before planning: a fill this token cannot serve it, and an
        # eviction only ever takes an expert this token did not pick.
        @inbounds for k in 1:n_used
            e = ex[k]
            s = hot.slot_of[e]
            if s > 0
                nh += 1
                hot.hit_s[nh] = s
                hot.hit_w[nh] = wt[k]
            else
                nm += 1
                hot.miss_e[nm] = e
                hot.miss_w[nm] = wt[k]
            end
        end
        hot.hits += nh
        hot.picks += n_used
        _lhot_plan!(hot, ex, n_used)
    end

    # The hit GEMVs go into the queue first, so the device runs them while the
    # host works through the misses below.
    acc = _lq_scratch(Float32, :lhot_acc, (h,))
    if nh > 0
        xv = _lq_scratch(Float32, :lhot_x, (h,))
        copyto!(xv, 1, x, 1, h)
        _lhot_hits!(acc, xv, hot, nh)
        Lava.submit!(KALava().dispatch_bq)
    end

    if nm > 0
        @inbounds for i in 1:h
            hot.xf[i] = xh[1, i]
        end
        I._moe_host_experts_f32!(
            hot.yrow,
            hot.xf,
            view(hot.miss_e, 1:nm),
            view(hot.miss_w, 1:nm),
            nm,
            gate,
            up,
            down,
        )
    end

    ym = _lq_scratch(Float32, :lhot_ym, (h,))
    copyto!(ym, 1, hot.yrow, 1, h)
    nh > 0 && (ym .+= acc)
    copyto!(y, 1, ym, 1, h)
    return y
end

# Cumulative counters for every layer that has a state, in the order first seen.
function lava_hot_experts_stats()
    layers = sort!(collect(values(_LHOT)); by=l -> l.id)
    return [
        (
            layer=l.id,
            slots=l.nslots,
            tokens=l.tokens,
            picks=l.picks,
            hits=l.hits,
            fills=l.fills,
            evictions=l.evictions,
            restores=l.restores,
            hit_rate=l.picks == 0 ? 0.0 : l.hits / l.picks,
        ) for l in layers
    ]
end

# --- Windowed Hot-Expert Cache (T = 1..16, used by qwen4exp) -------------------

_lhot_max_tokens() = clamp(env_tune(:hot_max_t, 16), 1, 32)

function _lhot_wants_window_t(T::Int, gate, up, down, nlayers::Int; max_tokens::Int=_lhot_max_tokens())
    I = Gesso.Inference
    1 <= T <= max_tokens || return false
    (gate isa I.GgufQuantSlice && up isa I.GgufQuantSlice && down isa I.GgufQuantSlice) || return false
    if T > 1 && !I._moe_host_f32_ok(gate, up, down, gate.ne0, gate.ne1)
        return false
    end
    return _lhot_layer!(gate, up, down, nlayers).nslots > 0
end

_lhot_wants_window(xh, gate, up, down, nlayers::Int; max_tokens::Int=_lhot_max_tokens()) =
    _lhot_wants_window_t(size(xh, 1), gate, up, down, nlayers; max_tokens)

# Preallocated host scratch for windowed classification and miss execution.
mutable struct _LhotWinScratch
    cpu_mask::Vector{Bool}
    live::Vector{Bool}
    slot_uid::Vector{Int}
    u_slots::Vector{Int32}
    u_masks::Vector{UInt32}
    wt_flat::Vector{Float32}
    plan_buf::Vector{UInt32}
    miss_uid::Vector{Int}
    m_experts::Vector{Int}
    m_masks::Vector{UInt32}
    m_wt_flat::Vector{Float32}
    miss_plan_buf::Vector{UInt32}
    fill_slots::Vector{Int}
    fill_experts::Vector{Int}
    miss_y::Dict{Int,Matrix{Float32}}
    ex_buf::Dict{Tuple{Int,Int},Matrix{Int}}
    wt_buf::Dict{Tuple{Int,Int},Matrix{Float32}}
    lv_buf::Dict{Int,Vector{Bool}}
end

const _LHOT_WIN_SCRATCH = _LhotWinScratch(
    Bool[], Bool[], Int[], Int32[], UInt32[], Float32[], UInt32[],
    Int[], Int[], UInt32[], Float32[], UInt32[], Int[], Int[],
    Dict{Int,Matrix{Float32}}(), Dict{Tuple{Int,Int},Matrix{Int}}(),
    Dict{Tuple{Int,Int},Matrix{Float32}}(), Dict{Int,Vector{Bool}}(),
)

const _LHOT_PLAN_BAR = Ref{Any}(nothing)
const _LHOT_MISS_SLOTS = 24

mutable struct _LhotMissSlab
    pg::Lava.LavaArray{UInt8,1}
    pu::Lava.LavaArray{UInt8,1}
    pd::Lava.LavaArray{UInt8,1}
    pg_u32::Union{Nothing,Lava.LavaArray{UInt32,1}}
    pu_u32::Union{Nothing,Lava.LavaArray{UInt32,1}}
    pd_u32::Union{Nothing,Lava.LavaArray{UInt32,1}}
    cap_bg::Int
    cap_bu::Int
    cap_bd::Int
    plan_bar::Lava.LavaArray{UInt32,1}
    plan_cap::Int
    staging_vk::Lava.VkManagedBuffer
    stage_cap::Int
    pg_in_flight::Bool
end
const _LHOT_MISS_SLAB = Ref{Union{Nothing,_LhotMissSlab}}(nothing)

_lhot_slab_u8(n::Int) = Lava.LavaArray{UInt8}(undef, n; scratch=true)
_lhot_slab_u32(n::Int) = Lava.LavaArray{UInt32}(undef, n; unified=true)

function _lhot_free_miss_slab!()
    s = _LHOT_MISS_SLAB[]
    s === nothing && return nothing
    _LHOT_MISS_SLAB[] = nothing
    KA.synchronize(KALava())
    for arr in (s.pg, s.pu, s.pd, s.plan_bar)
        Lava.unsafe_free!(arr)
    end
    for arr in (s.pg_u32, s.pu_u32, s.pd_u32)
        arr === nothing || Lava.unsafe_free!(arr)
    end
    Lava.vk_free!(s.staging_vk)
    return nothing
end

function _lhot_miss_slab(gate, up, down, need_plan::Int)
    bg, bu, bd = gate.bytes_per_expert, up.bytes_per_expert, down.bytes_per_expert
    cur = _LHOT_MISS_SLAB[]
    if cur !== nothing && cur.cap_bg >= bg && cur.cap_bu >= bu && cur.cap_bd >= bd && cur.plan_cap >= need_plan
        return cur
    end
    max_bg, max_bu, max_bd = bg, bu, bd
    for h in values(_LHOT)
        max_bg = max(max_bg, h.gate.bytes_per_expert)
        max_bu = max(max_bu, h.up.bytes_per_expert)
        max_bd = max(max_bd, h.down.bytes_per_expert)
    end
    if cur !== nothing
        max_bg = max(max_bg, cur.cap_bg)
        max_bu = max(max_bu, cur.cap_bu)
        max_bd = max(max_bd, cur.cap_bd)
        need_plan = max(need_plan, cur.plan_cap)
        _lhot_free_miss_slab!()
    end
    plan_cap = max(need_plan, _LHOT_MISS_SLOTS * (2 + 16))
    stage_cap = _LHOT_MISS_SLOTS * (max_bg + max_bu + max_bd)
    ctx = KALava().dispatch_bq.ctx::Lava.VkContext
    bq = ctx.default_bq
    pg = _lhot_slab_u8(_LHOT_MISS_SLOTS * max_bg)
    pu = _lhot_slab_u8(_LHOT_MISS_SLOTS * max_bu)
    pd = _lhot_slab_u8(_LHOT_MISS_SLOTS * max_bd)
    plan_bar = _lhot_slab_u32(plan_cap)
    staging_vk = Lava.host_buffer(bq, stage_cap)
    slab = _LhotMissSlab(
        pg, pu, pd,
        _lhot_u32_view(pg), _lhot_u32_view(pu), _lhot_u32_view(pd),
        max_bg, max_bu, max_bd, plan_bar, plan_cap, staging_vk, stage_cap, false,
    )
    _LHOT_MISS_SLAB[] = slab
    return slab
end

function _lhot_win_plan_buf(need_elems::Int)
    cur = _LHOT_PLAN_BAR[]
    if cur === nothing || length(cur) < need_elems
        if cur !== nothing
            Lava.unsafe_free!(cur)
            _LHOT_PLAN_BAR[] = nothing
        end
        buf = try
            Lava.LavaArray{UInt32}(undef, need_elems; unified=true)
        catch
            Lava.LavaArray{UInt32}(undef, need_elems)
        end
        _LHOT_PLAN_BAR[] = buf
        return buf
    end
    return cur::Lava.LavaArray{UInt32,1}
end

function _lhot_win_scratch(T::Int, h::Int, n_exp::Int, nslots::Int, max_u::Int, max_mu::Int=max_u)
    s = _LHOT_WIN_SCRATCH
    length(s.cpu_mask) < n_exp && resize!(s.cpu_mask, n_exp)
    length(s.live) < T && resize!(s.live, T)
    length(s.slot_uid) < nslots && resize!(s.slot_uid, nslots)
    length(s.u_slots) < max_u && resize!(s.u_slots, max_u)
    length(s.u_masks) < max_u && resize!(s.u_masks, max_u)
    need_wt = max_u * T
    length(s.wt_flat) < need_wt && resize!(s.wt_flat, need_wt)
    need_plan = 2 * max_u + need_wt
    length(s.plan_buf) < need_plan && resize!(s.plan_buf, need_plan)
    length(s.miss_uid) < n_exp && resize!(s.miss_uid, n_exp)
    length(s.m_experts) < max_mu && resize!(s.m_experts, max_mu)
    length(s.m_masks) < max_mu && resize!(s.m_masks, max_mu)
    need_mwt = max_mu * T
    length(s.m_wt_flat) < need_mwt && resize!(s.m_wt_flat, need_mwt)
    need_mplan = min(max_mu, _LHOT_MISS_SLOTS) * (2 + T)
    length(s.miss_plan_buf) < need_mplan && resize!(s.miss_plan_buf, need_mplan)
    max_fill = T * 16
    length(s.fill_slots) < max_fill && resize!(s.fill_slots, max_fill)
    length(s.fill_experts) < max_fill && resize!(s.fill_experts, max_fill)
    return s
end

# Batched DMA upload for all planned slot fills via a single staging allocation
# and one queue flush per 16 MiB chunk (even for nfill == 1: packs gate+up+down
# into 1 staging upload instead of 3 separate sync drains).
function _lhot_fill_batch!(hot::_LavaHotLayer, slots::Vector{Int}, es::Vector{Int}, nfill::Int)
    nfill <= 0 && return nothing
    pg_m = hot.pg.data.buf[]
    pu_m = hot.pu.data.buf[]
    pd_m = hot.pd.data.buf[]
    if pg_m.mapped_ptr != Ptr{UInt8}(0) || pu_m.mapped_ptr != Ptr{UInt8}(0) || pd_m.mapped_ptr != Ptr{UInt8}(0) ||
       pg_m.ctx !== pu_m.ctx || pg_m.ctx !== pd_m.ctx
        for idx in 1:nfill
            _lhot_fill!(hot, slots[idx], es[idx])
        end
        return nothing
    end
    I = Gesso.Inference
    bq = (pg_m.ctx::Lava.VkContext).default_bq
    bg, bu, bd = hot.pg.bytes_per_expert, hot.pu.bytes_per_expert, hot.pd.bytes_per_expert
    bpe_tot = bg + bu + bd
    per = max(1, (16 << 20) ÷ max(1, bpe_tot))
    i = 1
    gbank, ubank, dbank = hot.gate, hot.up, hot.down
    stage = _LHOT_STAGE[]
    GC.@preserve gbank ubank dbank stage begin
        while i <= nfill
            m = min(per, nfill - i + 1)
            total_bytes = m * bpe_tot
            length(stage) < total_bytes && resize!(stage, total_bytes)
            st_off = 0
            for j in 0:(m-1)
                e = es[i+j]
                unsafe_copyto!(pointer(stage, st_off + 1), pointer(gbank.data, I._quant_expert_off0(gbank, e) + 1), bg)
                st_off += bg
                unsafe_copyto!(pointer(stage, st_off + 1), pointer(ubank.data, I._quant_expert_off0(ubank, e) + 1), bu)
                st_off += bu
                unsafe_copyto!(pointer(stage, st_off + 1), pointer(dbank.data, I._quant_expert_off0(dbank, e) + 1), bd)
                st_off += bd
            end
            (bq.active_batch !== nothing || !isempty(bq.in_flight)) && Lava.flush!(bq, bq.device)
            staging_buf, _, mapped_ptr, _ = Lava.get_staging(bq, total_bytes)
            unsafe_copyto!(Ptr{UInt8}(mapped_ptr), pointer(stage), total_bytes)
            st_off = 0
            for j in 0:(m-1)
                slot = slots[i+j]
                Lava.cmd_copy_buffer!(bq, staging_buf, pg_m, bg;
                                      src_off=st_off, dst_off=pg_m.pool_offset + hot.pg.data.offset + (slot - 1) * bg)
                st_off += bg
                Lava.cmd_copy_buffer!(bq, staging_buf, pu_m, bu;
                                      src_off=st_off, dst_off=pu_m.pool_offset + hot.pu.data.offset + (slot - 1) * bu)
                st_off += bu
                Lava.cmd_copy_buffer!(bq, staging_buf, pd_m, bd;
                                      src_off=st_off, dst_off=pd_m.pool_offset + hot.pd.data.offset + (slot - 1) * bd)
                st_off += bd
            end
            Lava.flush!(bq, bq.device)
            i += m
        end
    end
    return nothing
end

# Burst-fill empty slots from the window's missed picks; once full, gate evictions
# with seen_windows >= 2, rolling hit-rate freeze (>= 0.90), 4-window throttle,
# and wider margin (_LHOT_WIN_MARGIN = 3.0) so speculative/cold picks do not thrash.
function _lhot_plan_window!(hot::_LavaHotLayer, ws::_LhotWinScratch, T::Int, n_used::Int)
    picks = hot.experts
    slot_uid = ws.slot_uid
    evicted = false
    can_evict = (hot.ema_hit < _LHOT_FREEZE_HIT) && ((hot.win_count - hot.last_evict_win) >= _LHOT_EVICT_EVERY)
    npass = isempty(hot.free) ? (can_evict ? _LHOT_FILL : 0) : min(length(hot.free) + _LHOT_FILL, T * n_used)
    npass == 0 && return nothing
    length(ws.fill_slots) < npass && resize!(ws.fill_slots, npass)
    length(ws.fill_experts) < npass && resize!(ws.fill_experts, npass)
    nfill = 0
    for _ in 1:npass
        has_free = !isempty(hot.free)
        (has_free || (!evicted && can_evict)) || break
        best = 0
        bs = -1.0f0
        @inbounds for t in 1:T
            ws.live[t] || continue
            for k in 1:n_used
                e = picks[k, t]
                e > 0 && hot.slot_of[e] == 0 || continue
                (!has_free && hot.win_seen[e] < 2) && continue
                v = _lhot_score(hot, e; decay=_LHOT_WIN_DECAY)
                if v > bs
                    best = e
                    bs = v
                end
            end
        end
        best == 0 && break
        if has_free
            slot = pop!(hot.free)
        elseif !evicted && can_evict
            slot = 0
            vs = typemax(Float32)
            @inbounds for s in 1:hot.nslots
                e = hot.expert_in[s]
                (e > 0 && slot_uid[s] == 0) || continue
                v = _lhot_score(hot, e; decay=_LHOT_WIN_DECAY)
                if v < vs
                    slot = s
                    vs = v
                end
            end
            (slot == 0 || vs + _LHOT_WIN_MARGIN >= bs) && break
            hot.slot_of[hot.expert_in[slot]] = 0
            hot.expert_in[slot] = 0
            evicted = true
            hot.evictions += 1
            hot.last_evict_win = hot.win_count
        else
            break
        end
        nfill += 1
        ws.fill_slots[nfill] = slot
        ws.fill_experts[nfill] = best
        hot.expert_in[slot] = best
        hot.slot_of[best] = slot
        hot.fills += 1
    end
    nfill > 0 && _lhot_fill_batch!(hot, ws.fill_slots, ws.fill_experts, nfill)
    return nothing
end

@inline _bit_on(mask::UInt32, k::Int) = ((mask >> UInt32(k)) & UInt32(1)) != UInt32(0)

@inline function _lhot_gu_fma(a::NTuple{1,Float32}, w::Float32, X, xb::Int, cm::UInt32)
    return (_bit_on(cm, 0) ? a[1] + w * X[xb+1] : a[1],)
end
@inline function _lhot_gu_fma(a::NTuple{4,Float32}, w::Float32, X, xb::Int, cm::UInt32)
    return (
        _bit_on(cm, 0) ? a[1] + w * X[xb+1] : a[1],
        _bit_on(cm, 1) ? a[2] + w * X[xb+2] : a[2],
        _bit_on(cm, 2) ? a[3] + w * X[xb+3] : a[3],
        _bit_on(cm, 3) ? a[4] + w * X[xb+4] : a[4],
    )
end
@inline function _lhot_gu_fma(a::NTuple{8,Float32}, w::Float32, X, xb::Int, cm::UInt32)
    return (
        _bit_on(cm, 0) ? a[1] + w * X[xb+1] : a[1],
        _bit_on(cm, 1) ? a[2] + w * X[xb+2] : a[2],
        _bit_on(cm, 2) ? a[3] + w * X[xb+3] : a[3],
        _bit_on(cm, 3) ? a[4] + w * X[xb+4] : a[4],
        _bit_on(cm, 4) ? a[5] + w * X[xb+5] : a[5],
        _bit_on(cm, 5) ? a[6] + w * X[xb+6] : a[6],
        _bit_on(cm, 6) ? a[7] + w * X[xb+7] : a[7],
        _bit_on(cm, 7) ? a[8] + w * X[xb+8] : a[8],
    )
end

@inline function _lhot_gu_sg!(part, sgid::Int, lane0::Bool, ag::NTuple{1,Float32}, au::NTuple{1,Float32})
    rg1 = Lava.subgroup_add(ag[1]); ru1 = Lava.subgroup_add(au[1])
    if lane0; part[sgid+1] = rg1; part[_LQ_LANES+sgid+1] = ru1; end
    return nothing
end
@inline function _lhot_gu_sg!(part, sgid::Int, lane0::Bool, ag::NTuple{4,Float32}, au::NTuple{4,Float32})
    rg1 = Lava.subgroup_add(ag[1]); ru1 = Lava.subgroup_add(au[1])
    rg2 = Lava.subgroup_add(ag[2]); ru2 = Lava.subgroup_add(au[2])
    rg3 = Lava.subgroup_add(ag[3]); ru3 = Lava.subgroup_add(au[3])
    rg4 = Lava.subgroup_add(ag[4]); ru4 = Lava.subgroup_add(au[4])
    if lane0
        part[sgid+1] = rg1; part[_LQ_LANES+sgid+1] = ru1
        part[2*_LQ_LANES+sgid+1] = rg2; part[3*_LQ_LANES+sgid+1] = ru2
        part[4*_LQ_LANES+sgid+1] = rg3; part[5*_LQ_LANES+sgid+1] = ru3
        part[6*_LQ_LANES+sgid+1] = rg4; part[7*_LQ_LANES+sgid+1] = ru4
    end
    return nothing
end
@inline function _lhot_gu_sg!(part, sgid::Int, lane0::Bool, ag::NTuple{8,Float32}, au::NTuple{8,Float32})
    rg1 = Lava.subgroup_add(ag[1]); ru1 = Lava.subgroup_add(au[1])
    rg2 = Lava.subgroup_add(ag[2]); ru2 = Lava.subgroup_add(au[2])
    rg3 = Lava.subgroup_add(ag[3]); ru3 = Lava.subgroup_add(au[3])
    rg4 = Lava.subgroup_add(ag[4]); ru4 = Lava.subgroup_add(au[4])
    rg5 = Lava.subgroup_add(ag[5]); ru5 = Lava.subgroup_add(au[5])
    rg6 = Lava.subgroup_add(ag[6]); ru6 = Lava.subgroup_add(au[6])
    rg7 = Lava.subgroup_add(ag[7]); ru7 = Lava.subgroup_add(au[7])
    rg8 = Lava.subgroup_add(ag[8]); ru8 = Lava.subgroup_add(au[8])
    if lane0
        part[sgid+1] = rg1; part[_LQ_LANES+sgid+1] = ru1
        part[2*_LQ_LANES+sgid+1] = rg2; part[3*_LQ_LANES+sgid+1] = ru2
        part[4*_LQ_LANES+sgid+1] = rg3; part[5*_LQ_LANES+sgid+1] = ru3
        part[6*_LQ_LANES+sgid+1] = rg4; part[7*_LQ_LANES+sgid+1] = ru4
        part[8*_LQ_LANES+sgid+1] = rg5; part[9*_LQ_LANES+sgid+1] = ru5
        part[10*_LQ_LANES+sgid+1] = rg6; part[11*_LQ_LANES+sgid+1] = ru6
        part[12*_LQ_LANES+sgid+1] = rg7; part[13*_LQ_LANES+sgid+1] = ru7
        part[14*_LQ_LANES+sgid+1] = rg8; part[15*_LQ_LANES+sgid+1] = ru8
    end
    return nothing
end

@inline function _lhot_dn_fma(p::NTuple{1,Float32}, wd::Float32, A, a0::Int, ff::Int, cm::UInt32)
    return (_bit_on(cm, 0) ? p[1] + wd * A[a0] : p[1],)
end
@inline function _lhot_dn_fma(p::NTuple{4,Float32}, wd::Float32, A, a0::Int, ff::Int, cm::UInt32)
    return (
        _bit_on(cm, 0) ? p[1] + wd * A[a0] : p[1],
        _bit_on(cm, 1) ? p[2] + wd * A[a0+ff] : p[2],
        _bit_on(cm, 2) ? p[3] + wd * A[a0+2*ff] : p[3],
        _bit_on(cm, 3) ? p[4] + wd * A[a0+3*ff] : p[4],
    )
end
@inline function _lhot_dn_fma(p::NTuple{8,Float32}, wd::Float32, A, a0::Int, ff::Int, cm::UInt32)
    return (
        _bit_on(cm, 0) ? p[1] + wd * A[a0] : p[1],
        _bit_on(cm, 1) ? p[2] + wd * A[a0+ff] : p[2],
        _bit_on(cm, 2) ? p[3] + wd * A[a0+2*ff] : p[3],
        _bit_on(cm, 3) ? p[4] + wd * A[a0+3*ff] : p[4],
        _bit_on(cm, 4) ? p[5] + wd * A[a0+4*ff] : p[5],
        _bit_on(cm, 5) ? p[6] + wd * A[a0+5*ff] : p[6],
        _bit_on(cm, 6) ? p[7] + wd * A[a0+6*ff] : p[7],
        _bit_on(cm, 7) ? p[8] + wd * A[a0+7*ff] : p[8],
    )
end
@inline function _lhot_dn_fma(p::NTuple{16,Float32}, wd::Float32, A, a0::Int, ff::Int, cm::UInt32)
    return (
        _bit_on(cm, 0)  ? p[1]  + wd * A[a0]       : p[1],
        _bit_on(cm, 1)  ? p[2]  + wd * A[a0+ff]    : p[2],
        _bit_on(cm, 2)  ? p[3]  + wd * A[a0+2*ff]  : p[3],
        _bit_on(cm, 3)  ? p[4]  + wd * A[a0+3*ff]  : p[4],
        _bit_on(cm, 4)  ? p[5]  + wd * A[a0+4*ff]  : p[5],
        _bit_on(cm, 5)  ? p[6]  + wd * A[a0+5*ff]  : p[6],
        _bit_on(cm, 6)  ? p[7]  + wd * A[a0+6*ff]  : p[7],
        _bit_on(cm, 7)  ? p[8]  + wd * A[a0+7*ff]  : p[8],
        _bit_on(cm, 8)  ? p[9]  + wd * A[a0+8*ff]  : p[9],
        _bit_on(cm, 9)  ? p[10] + wd * A[a0+9*ff]  : p[10],
        _bit_on(cm, 10) ? p[11] + wd * A[a0+10*ff] : p[11],
        _bit_on(cm, 11) ? p[12] + wd * A[a0+11*ff] : p[12],
        _bit_on(cm, 12) ? p[13] + wd * A[a0+12*ff] : p[13],
        _bit_on(cm, 13) ? p[14] + wd * A[a0+13*ff] : p[14],
        _bit_on(cm, 14) ? p[15] + wd * A[a0+14*ff] : p[15],
        _bit_on(cm, 15) ? p[16] + wd * A[a0+15*ff] : p[16],
    )
end

@inline function _lhot_dn_wadd(accs::NTuple{1,Float32}, p::NTuple{1,Float32}, plan, wb::Int, cm::UInt32)
    return (_bit_on(cm, 0) ? accs[1] + reinterpret(Float32, plan[wb+1]) * p[1] : accs[1],)
end
@inline function _lhot_dn_wadd(accs::NTuple{4,Float32}, p::NTuple{4,Float32}, plan, wb::Int, cm::UInt32)
    return (
        _bit_on(cm, 0) ? accs[1] + reinterpret(Float32, plan[wb+1]) * p[1] : accs[1],
        _bit_on(cm, 1) ? accs[2] + reinterpret(Float32, plan[wb+2]) * p[2] : accs[2],
        _bit_on(cm, 2) ? accs[3] + reinterpret(Float32, plan[wb+3]) * p[3] : accs[3],
        _bit_on(cm, 3) ? accs[4] + reinterpret(Float32, plan[wb+4]) * p[4] : accs[4],
    )
end
@inline function _lhot_dn_wadd(accs::NTuple{8,Float32}, p::NTuple{8,Float32}, plan, wb::Int, cm::UInt32)
    return (
        _bit_on(cm, 0) ? accs[1] + reinterpret(Float32, plan[wb+1]) * p[1] : accs[1],
        _bit_on(cm, 1) ? accs[2] + reinterpret(Float32, plan[wb+2]) * p[2] : accs[2],
        _bit_on(cm, 2) ? accs[3] + reinterpret(Float32, plan[wb+3]) * p[3] : accs[3],
        _bit_on(cm, 3) ? accs[4] + reinterpret(Float32, plan[wb+4]) * p[4] : accs[4],
        _bit_on(cm, 4) ? accs[5] + reinterpret(Float32, plan[wb+5]) * p[5] : accs[5],
        _bit_on(cm, 5) ? accs[6] + reinterpret(Float32, plan[wb+6]) * p[6] : accs[6],
        _bit_on(cm, 6) ? accs[7] + reinterpret(Float32, plan[wb+7]) * p[7] : accs[7],
        _bit_on(cm, 7) ? accs[8] + reinterpret(Float32, plan[wb+8]) * p[8] : accs[8],
    )
end
@inline function _lhot_dn_wadd(accs::NTuple{16,Float32}, p::NTuple{16,Float32}, plan, wb::Int, cm::UInt32)
    return (
        _bit_on(cm, 0)  ? accs[1]  + reinterpret(Float32, plan[wb+1])  * p[1]  : accs[1],
        _bit_on(cm, 1)  ? accs[2]  + reinterpret(Float32, plan[wb+2])  * p[2]  : accs[2],
        _bit_on(cm, 2)  ? accs[3]  + reinterpret(Float32, plan[wb+3])  * p[3]  : accs[3],
        _bit_on(cm, 3)  ? accs[4]  + reinterpret(Float32, plan[wb+4])  * p[4]  : accs[4],
        _bit_on(cm, 4)  ? accs[5]  + reinterpret(Float32, plan[wb+5])  * p[5]  : accs[5],
        _bit_on(cm, 5)  ? accs[6]  + reinterpret(Float32, plan[wb+6])  * p[6]  : accs[6],
        _bit_on(cm, 6)  ? accs[7]  + reinterpret(Float32, plan[wb+7])  * p[7]  : accs[7],
        _bit_on(cm, 7)  ? accs[8]  + reinterpret(Float32, plan[wb+8])  * p[8]  : accs[8],
        _bit_on(cm, 8)  ? accs[9]  + reinterpret(Float32, plan[wb+9])  * p[9]  : accs[9],
        _bit_on(cm, 9)  ? accs[10] + reinterpret(Float32, plan[wb+10]) * p[10] : accs[10],
        _bit_on(cm, 10) ? accs[11] + reinterpret(Float32, plan[wb+11]) * p[11] : accs[11],
        _bit_on(cm, 11) ? accs[12] + reinterpret(Float32, plan[wb+12]) * p[12] : accs[12],
        _bit_on(cm, 12) ? accs[13] + reinterpret(Float32, plan[wb+13]) * p[13] : accs[13],
        _bit_on(cm, 13) ? accs[14] + reinterpret(Float32, plan[wb+14]) * p[14] : accs[14],
        _bit_on(cm, 14) ? accs[15] + reinterpret(Float32, plan[wb+15]) * p[15] : accs[15],
        _bit_on(cm, 15) ? accs[16] + reinterpret(Float32, plan[wb+16]) * p[16] : accs[16],
    )
end

@inline function _lhot_gu_fma_xt(a::NTuple{4,Float32}, w::Float32, XT, xb::Int, ne0::Int, cm::UInt32)
    return (
        _bit_on(cm, 0) ? a[1] + w * XT[xb] : a[1],
        _bit_on(cm, 1) ? a[2] + w * XT[xb+ne0] : a[2],
        _bit_on(cm, 2) ? a[3] + w * XT[xb+2*ne0] : a[3],
        _bit_on(cm, 3) ? a[4] + w * XT[xb+3*ne0] : a[4],
    )
end
@inline function _lhot_gu_fma_xt(a::NTuple{8,Float32}, w::Float32, XT, xb::Int, ne0::Int, cm::UInt32)
    return (
        _bit_on(cm, 0) ? a[1] + w * XT[xb] : a[1],
        _bit_on(cm, 1) ? a[2] + w * XT[xb+ne0] : a[2],
        _bit_on(cm, 2) ? a[3] + w * XT[xb+2*ne0] : a[3],
        _bit_on(cm, 3) ? a[4] + w * XT[xb+3*ne0] : a[4],
        _bit_on(cm, 4) ? a[5] + w * XT[xb+4*ne0] : a[5],
        _bit_on(cm, 5) ? a[6] + w * XT[xb+5*ne0] : a[6],
        _bit_on(cm, 6) ? a[7] + w * XT[xb+6*ne0] : a[7],
        _bit_on(cm, 7) ? a[8] + w * XT[xb+7*ne0] : a[8],
    )
end

@inline function _lhot_gu4_iq4xs_fma(
    a::NTuple{4,Float32}, w0::Float32, w1::Float32, w2::Float32, w3::Float32,
    XT, xb::Int, ne0::Int, cm::UInt32,
)
    return (
        _bit_on(cm, 0) ? a[1] + (w0*XT[xb] + w1*XT[xb+1] + w2*XT[xb+2] + w3*XT[xb+3]) : a[1],
        _bit_on(cm, 1) ? a[2] + (w0*XT[xb+ne0] + w1*XT[xb+ne0+1] + w2*XT[xb+ne0+2] + w3*XT[xb+ne0+3]) : a[2],
        _bit_on(cm, 2) ? a[3] + (w0*XT[xb+2*ne0] + w1*XT[xb+2*ne0+1] + w2*XT[xb+2*ne0+2] + w3*XT[xb+2*ne0+3]) : a[3],
        _bit_on(cm, 3) ? a[4] + (w0*XT[xb+3*ne0] + w1*XT[xb+3*ne0+1] + w2*XT[xb+3*ne0+2] + w3*XT[xb+3*ne0+3]) : a[4],
    )
end
@inline function _lhot_gu4_iq4xs_fma(
    a::NTuple{8,Float32}, w0::Float32, w1::Float32, w2::Float32, w3::Float32,
    XT, xb::Int, ne0::Int, cm::UInt32,
)
    return (
        _bit_on(cm, 0) ? a[1] + (w0*XT[xb] + w1*XT[xb+1] + w2*XT[xb+2] + w3*XT[xb+3]) : a[1],
        _bit_on(cm, 1) ? a[2] + (w0*XT[xb+ne0] + w1*XT[xb+ne0+1] + w2*XT[xb+ne0+2] + w3*XT[xb+ne0+3]) : a[2],
        _bit_on(cm, 2) ? a[3] + (w0*XT[xb+2*ne0] + w1*XT[xb+2*ne0+1] + w2*XT[xb+2*ne0+2] + w3*XT[xb+2*ne0+3]) : a[3],
        _bit_on(cm, 3) ? a[4] + (w0*XT[xb+3*ne0] + w1*XT[xb+3*ne0+1] + w2*XT[xb+3*ne0+2] + w3*XT[xb+3*ne0+3]) : a[4],
        _bit_on(cm, 4) ? a[5] + (w0*XT[xb+4*ne0] + w1*XT[xb+4*ne0+1] + w2*XT[xb+4*ne0+2] + w3*XT[xb+4*ne0+3]) : a[5],
        _bit_on(cm, 5) ? a[6] + (w0*XT[xb+5*ne0] + w1*XT[xb+5*ne0+1] + w2*XT[xb+5*ne0+2] + w3*XT[xb+5*ne0+3]) : a[6],
        _bit_on(cm, 6) ? a[7] + (w0*XT[xb+6*ne0] + w1*XT[xb+6*ne0+1] + w2*XT[xb+6*ne0+2] + w3*XT[xb+6*ne0+3]) : a[7],
        _bit_on(cm, 7) ? a[8] + (w0*XT[xb+7*ne0] + w1*XT[xb+7*ne0+1] + w2*XT[xb+7*ne0+2] + w3*XT[xb+7*ne0+3]) : a[8],
    )
end

@inline function _lhot_gu_warp_store!(
    A, uid::Int, row::Int, t0::Int, T::Int, ff::Int, lane::Int,
    ag::NTuple{4,Float32}, au::NTuple{4,Float32}, cm::UInt32,
)
    rg1 = Lava.subgroup_add(ag[1]); ru1 = Lava.subgroup_add(au[1])
    rg2 = Lava.subgroup_add(ag[2]); ru2 = Lava.subgroup_add(au[2])
    rg3 = Lava.subgroup_add(ag[3]); ru3 = Lava.subgroup_add(au[3])
    rg4 = Lava.subgroup_add(ag[4]); ru4 = Lava.subgroup_add(au[4])
    if lane == 0
        ab = ((uid - 1) * T + (t0 - 1)) * ff + row + 1
        _bit_on(cm, 0) && (A[ab] = (rg1 / (1.0f0 + exp(-rg1))) * ru1)
        _bit_on(cm, 1) && (A[ab+ff] = (rg2 / (1.0f0 + exp(-rg2))) * ru2)
        _bit_on(cm, 2) && (A[ab+2*ff] = (rg3 / (1.0f0 + exp(-rg3))) * ru3)
        _bit_on(cm, 3) && (A[ab+3*ff] = (rg4 / (1.0f0 + exp(-rg4))) * ru4)
    end
    return nothing
end
@inline function _lhot_gu_warp_store!(
    A, uid::Int, row::Int, t0::Int, T::Int, ff::Int, lane::Int,
    ag::NTuple{8,Float32}, au::NTuple{8,Float32}, cm::UInt32,
)
    rg1 = Lava.subgroup_add(ag[1]); ru1 = Lava.subgroup_add(au[1])
    rg2 = Lava.subgroup_add(ag[2]); ru2 = Lava.subgroup_add(au[2])
    rg3 = Lava.subgroup_add(ag[3]); ru3 = Lava.subgroup_add(au[3])
    rg4 = Lava.subgroup_add(ag[4]); ru4 = Lava.subgroup_add(au[4])
    rg5 = Lava.subgroup_add(ag[5]); ru5 = Lava.subgroup_add(au[5])
    rg6 = Lava.subgroup_add(ag[6]); ru6 = Lava.subgroup_add(au[6])
    rg7 = Lava.subgroup_add(ag[7]); ru7 = Lava.subgroup_add(au[7])
    rg8 = Lava.subgroup_add(ag[8]); ru8 = Lava.subgroup_add(au[8])
    if lane == 0
        ab = ((uid - 1) * T + (t0 - 1)) * ff + row + 1
        _bit_on(cm, 0) && (A[ab] = (rg1 / (1.0f0 + exp(-rg1))) * ru1)
        _bit_on(cm, 1) && (A[ab+ff] = (rg2 / (1.0f0 + exp(-rg2))) * ru2)
        _bit_on(cm, 2) && (A[ab+2*ff] = (rg3 / (1.0f0 + exp(-rg3))) * ru3)
        _bit_on(cm, 3) && (A[ab+3*ff] = (rg4 / (1.0f0 + exp(-rg4))) * ru4)
        _bit_on(cm, 4) && (A[ab+4*ff] = (rg5 / (1.0f0 + exp(-rg5))) * ru5)
        _bit_on(cm, 5) && (A[ab+5*ff] = (rg6 / (1.0f0 + exp(-rg6))) * ru6)
        _bit_on(cm, 6) && (A[ab+6*ff] = (rg7 / (1.0f0 + exp(-rg7))) * ru7)
        _bit_on(cm, 7) && (A[ab+7*ff] = (rg8 / (1.0f0 + exp(-rg8))) * ru8)
    end
    return nothing
end

@inline function _lhot_dn_warp_store!(
    Y, idx0::Int, t0::Int, T::Int, lane::Int, accs::NTuple{1,Float32}, write_first::Bool
)
    r1 = Lava.subgroup_add(accs[1])
    if lane == 0 && t0 <= T
        Y[idx0+1] = write_first ? r1 : Y[idx0+1] + r1
    end
    return nothing
end
@inline function _lhot_dn_warp_store!(
    Y, idx0::Int, t0::Int, T::Int, lane::Int, accs::NTuple{4,Float32}, write_first::Bool
)
    r1 = Lava.subgroup_add(accs[1]); r2 = Lava.subgroup_add(accs[2])
    r3 = Lava.subgroup_add(accs[3]); r4 = Lava.subgroup_add(accs[4])
    if lane == 0
        t0 <= T && (Y[idx0+1] = write_first ? r1 : Y[idx0+1] + r1)
        t0 + 1 <= T && (Y[idx0+2] = write_first ? r2 : Y[idx0+2] + r2)
        t0 + 2 <= T && (Y[idx0+3] = write_first ? r3 : Y[idx0+3] + r3)
        t0 + 3 <= T && (Y[idx0+4] = write_first ? r4 : Y[idx0+4] + r4)
    end
    return nothing
end
@inline function _lhot_dn_warp_store!(
    Y, idx0::Int, t0::Int, T::Int, lane::Int, accs::NTuple{8,Float32}, write_first::Bool
)
    r1 = Lava.subgroup_add(accs[1]); r2 = Lava.subgroup_add(accs[2])
    r3 = Lava.subgroup_add(accs[3]); r4 = Lava.subgroup_add(accs[4])
    r5 = Lava.subgroup_add(accs[5]); r6 = Lava.subgroup_add(accs[6])
    r7 = Lava.subgroup_add(accs[7]); r8 = Lava.subgroup_add(accs[8])
    if lane == 0
        t0 <= T && (Y[idx0+1] = write_first ? r1 : Y[idx0+1] + r1)
        t0 + 1 <= T && (Y[idx0+2] = write_first ? r2 : Y[idx0+2] + r2)
        t0 + 2 <= T && (Y[idx0+3] = write_first ? r3 : Y[idx0+3] + r3)
        t0 + 3 <= T && (Y[idx0+4] = write_first ? r4 : Y[idx0+4] + r4)
        t0 + 4 <= T && (Y[idx0+5] = write_first ? r5 : Y[idx0+5] + r5)
        t0 + 5 <= T && (Y[idx0+6] = write_first ? r6 : Y[idx0+6] + r6)
        t0 + 6 <= T && (Y[idx0+7] = write_first ? r7 : Y[idx0+7] + r7)
        t0 + 7 <= T && (Y[idx0+8] = write_first ? r8 : Y[idx0+8] + r8)
    end
    return nothing
end
@inline function _lhot_dn_warp_store!(
    Y, idx0::Int, t0::Int, T::Int, lane::Int, accs::NTuple{16,Float32}, write_first::Bool
)
    r1 = Lava.subgroup_add(accs[1]);   r2 = Lava.subgroup_add(accs[2])
    r3 = Lava.subgroup_add(accs[3]);   r4 = Lava.subgroup_add(accs[4])
    r5 = Lava.subgroup_add(accs[5]);   r6 = Lava.subgroup_add(accs[6])
    r7 = Lava.subgroup_add(accs[7]);   r8 = Lava.subgroup_add(accs[8])
    r9 = Lava.subgroup_add(accs[9]);   r10 = Lava.subgroup_add(accs[10])
    r11 = Lava.subgroup_add(accs[11]); r12 = Lava.subgroup_add(accs[12])
    r13 = Lava.subgroup_add(accs[13]); r14 = Lava.subgroup_add(accs[14])
    r15 = Lava.subgroup_add(accs[15]); r16 = Lava.subgroup_add(accs[16])
    if lane == 0
        t0 <= T      && (Y[idx0+1]  = write_first ? r1  : Y[idx0+1]  + r1)
        t0 + 1 <= T  && (Y[idx0+2]  = write_first ? r2  : Y[idx0+2]  + r2)
        t0 + 2 <= T  && (Y[idx0+3]  = write_first ? r3  : Y[idx0+3]  + r3)
        t0 + 3 <= T  && (Y[idx0+4]  = write_first ? r4  : Y[idx0+4]  + r4)
        t0 + 4 <= T  && (Y[idx0+5]  = write_first ? r5  : Y[idx0+5]  + r5)
        t0 + 5 <= T  && (Y[idx0+6]  = write_first ? r6  : Y[idx0+6]  + r6)
        t0 + 6 <= T  && (Y[idx0+7]  = write_first ? r7  : Y[idx0+7]  + r7)
        t0 + 7 <= T  && (Y[idx0+8]  = write_first ? r8  : Y[idx0+8]  + r8)
        t0 + 8 <= T  && (Y[idx0+9]  = write_first ? r9  : Y[idx0+9]  + r9)
        t0 + 9 <= T  && (Y[idx0+10] = write_first ? r10 : Y[idx0+10] + r10)
        t0 + 10 <= T && (Y[idx0+11] = write_first ? r11 : Y[idx0+11] + r11)
        t0 + 11 <= T && (Y[idx0+12] = write_first ? r12 : Y[idx0+12] + r12)
        t0 + 12 <= T && (Y[idx0+13] = write_first ? r13 : Y[idx0+13] + r13)
        t0 + 13 <= T && (Y[idx0+14] = write_first ? r14 : Y[idx0+14] + r14)
        t0 + 14 <= T && (Y[idx0+15] = write_first ? r15 : Y[idx0+15] + r15)
        t0 + 15 <= T && (Y[idx0+16] = write_first ? r16 : Y[idx0+16] + r16)
    end
    return nothing
end

@inline function _lhot_dn4_iq4xs_fma(
    p::NTuple{1,Float32}, w0::Float32, w1::Float32, w2::Float32, w3::Float32, A, ab::Int, ff::Int, cm::UInt32
)
    return (_bit_on(cm, 0) ? p[1] + (w0*A[ab] + w1*A[ab+1] + w2*A[ab+2] + w3*A[ab+3]) : p[1],)
end
@inline function _lhot_dn4_iq4xs_fma(
    p::NTuple{4,Float32}, w0::Float32, w1::Float32, w2::Float32, w3::Float32, A, ab::Int, ff::Int, cm::UInt32
)
    return (
        _bit_on(cm, 0) ? p[1] + (w0*A[ab] + w1*A[ab+1] + w2*A[ab+2] + w3*A[ab+3]) : p[1],
        _bit_on(cm, 1) ? p[2] + (w0*A[ab+ff] + w1*A[ab+ff+1] + w2*A[ab+ff+2] + w3*A[ab+ff+3]) : p[2],
        _bit_on(cm, 2) ? p[3] + (w0*A[ab+2*ff] + w1*A[ab+2*ff+1] + w2*A[ab+2*ff+2] + w3*A[ab+2*ff+3]) : p[3],
        _bit_on(cm, 3) ? p[4] + (w0*A[ab+3*ff] + w1*A[ab+3*ff+1] + w2*A[ab+3*ff+2] + w3*A[ab+3*ff+3]) : p[4],
    )
end
@inline function _lhot_dn4_iq4xs_fma(
    p::NTuple{8,Float32}, w0::Float32, w1::Float32, w2::Float32, w3::Float32, A, ab::Int, ff::Int, cm::UInt32
)
    return (
        _bit_on(cm, 0) ? p[1] + (w0*A[ab] + w1*A[ab+1] + w2*A[ab+2] + w3*A[ab+3]) : p[1],
        _bit_on(cm, 1) ? p[2] + (w0*A[ab+ff] + w1*A[ab+ff+1] + w2*A[ab+ff+2] + w3*A[ab+ff+3]) : p[2],
        _bit_on(cm, 2) ? p[3] + (w0*A[ab+2*ff] + w1*A[ab+2*ff+1] + w2*A[ab+2*ff+2] + w3*A[ab+2*ff+3]) : p[3],
        _bit_on(cm, 3) ? p[4] + (w0*A[ab+3*ff] + w1*A[ab+3*ff+1] + w2*A[ab+3*ff+2] + w3*A[ab+3*ff+3]) : p[4],
        _bit_on(cm, 4) ? p[5] + (w0*A[ab+4*ff] + w1*A[ab+4*ff+1] + w2*A[ab+4*ff+2] + w3*A[ab+4*ff+3]) : p[5],
        _bit_on(cm, 5) ? p[6] + (w0*A[ab+5*ff] + w1*A[ab+5*ff+1] + w2*A[ab+5*ff+2] + w3*A[ab+5*ff+3]) : p[6],
        _bit_on(cm, 6) ? p[7] + (w0*A[ab+6*ff] + w1*A[ab+6*ff+1] + w2*A[ab+6*ff+2] + w3*A[ab+6*ff+3]) : p[7],
        _bit_on(cm, 7) ? p[8] + (w0*A[ab+7*ff] + w1*A[ab+7*ff+1] + w2*A[ab+7*ff+2] + w3*A[ab+7*ff+3]) : p[8],
    )
end
@inline function _lhot_dn4_iq4xs_fma(
    p::NTuple{16,Float32}, w0::Float32, w1::Float32, w2::Float32, w3::Float32, A, ab::Int, ff::Int, cm::UInt32
)
    return (
        _bit_on(cm, 0)  ? p[1]  + (w0*A[ab]       + w1*A[ab+1]       + w2*A[ab+2]       + w3*A[ab+3])       : p[1],
        _bit_on(cm, 1)  ? p[2]  + (w0*A[ab+ff]    + w1*A[ab+ff+1]    + w2*A[ab+ff+2]    + w3*A[ab+ff+3])    : p[2],
        _bit_on(cm, 2)  ? p[3]  + (w0*A[ab+2*ff]  + w1*A[ab+2*ff+1]  + w2*A[ab+2*ff+2]  + w3*A[ab+2*ff+3])  : p[3],
        _bit_on(cm, 3)  ? p[4]  + (w0*A[ab+3*ff]  + w1*A[ab+3*ff+1]  + w2*A[ab+3*ff+2]  + w3*A[ab+3*ff+3])  : p[4],
        _bit_on(cm, 4)  ? p[5]  + (w0*A[ab+4*ff]  + w1*A[ab+4*ff+1]  + w2*A[ab+4*ff+2]  + w3*A[ab+4*ff+3])  : p[5],
        _bit_on(cm, 5)  ? p[6]  + (w0*A[ab+5*ff]  + w1*A[ab+5*ff+1]  + w2*A[ab+5*ff+2]  + w3*A[ab+5*ff+3])  : p[6],
        _bit_on(cm, 6)  ? p[7]  + (w0*A[ab+6*ff]  + w1*A[ab+6*ff+1]  + w2*A[ab+6*ff+2]  + w3*A[ab+6*ff+3])  : p[7],
        _bit_on(cm, 7)  ? p[8]  + (w0*A[ab+7*ff]  + w1*A[ab+7*ff+1]  + w2*A[ab+7*ff+2]  + w3*A[ab+7*ff+3])  : p[8],
        _bit_on(cm, 8)  ? p[9]  + (w0*A[ab+8*ff]  + w1*A[ab+8*ff+1]  + w2*A[ab+8*ff+2]  + w3*A[ab+8*ff+3])  : p[9],
        _bit_on(cm, 9)  ? p[10] + (w0*A[ab+9*ff]  + w1*A[ab+9*ff+1]  + w2*A[ab+9*ff+2]  + w3*A[ab+9*ff+3])  : p[10],
        _bit_on(cm, 10) ? p[11] + (w0*A[ab+10*ff] + w1*A[ab+10*ff+1] + w2*A[ab+10*ff+2] + w3*A[ab+10*ff+3]) : p[11],
        _bit_on(cm, 11) ? p[12] + (w0*A[ab+11*ff] + w1*A[ab+11*ff+1] + w2*A[ab+11*ff+2] + w3*A[ab+11*ff+3]) : p[12],
        _bit_on(cm, 12) ? p[13] + (w0*A[ab+12*ff] + w1*A[ab+12*ff+1] + w2*A[ab+12*ff+2] + w3*A[ab+12*ff+3]) : p[13],
        _bit_on(cm, 13) ? p[14] + (w0*A[ab+13*ff] + w1*A[ab+13*ff+1] + w2*A[ab+13*ff+2] + w3*A[ab+13*ff+3]) : p[14],
        _bit_on(cm, 14) ? p[15] + (w0*A[ab+14*ff] + w1*A[ab+14*ff+1] + w2*A[ab+14*ff+2] + w3*A[ab+14*ff+3]) : p[15],
        _bit_on(cm, 15) ? p[16] + (w0*A[ab+15*ff] + w1*A[ab+15*ff+1] + w2*A[ab+15*ff+2] + w3*A[ab+15*ff+3]) : p[16],
    )
end

@inline _lhot_iq4xs_dec4(W32::AbstractVector{UInt32}, b::Int, c::Int, kv) =
    _lq_iq4xs_dec4(W32, b, c, kv)

# Lock-free one-subgroup-per-(uid, row) windowed gate+up+SwiGLU reading XT (ne0, T).
# Fast paths for 1-token and 2-token masks perform a single weight sweep across any T,
# and multi-token masks use Val(CB) (4 or 8) chunking to minimize weight reads.
@kernel cpu=false function _lhot_win_gateup_warp_k!(
    A, Wg, Wu, XT, plan, kv, g2, g3, ks,
    kind_g::Int, kind_u::Int, ne0::Int, ff::Int,
    bpe_g::Int, bpe_u::Int, rb_g::Int, rb_u::Int,
    nu::Int, T::Int, ::Val{CB}, ::Val{KG}, ::Val{KU},
) where {CB,KG,KU}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    r = (g - 1) * (_LQ8_LANES ÷ sgs) + sgid + 1
    r <= ff * nu || return
    uid = (r - 1) ÷ ff + 1
    row = (r - 1) % ff
    s = Int(plan[uid])
    mask = plan[nu+uid]
    og = (s - 1) * bpe_g + row * rb_g
    ou = (s - 1) * bpe_u + row * rb_u
    nact = count_ones(mask)
    if nact == 1
        t = trailing_zeros(mask) + 1
        ag = 0.0f0
        au = 0.0f0
        xoff = (t - 1) * ne0 + 1
        e = lane
        while e < ne0
            wg = _lq_elem_spec(Val(KG), kind_g, Wg, kv, g2, g3, ks, og, e)
            wu = _lq_elem_spec(Val(KU), kind_u, Wu, kv, g2, g3, ks, ou, e)
            xv = XT[xoff+e]
            ag += wg * xv
            au += wu * xv
            e += sgs
        end
        rg = Lava.subgroup_add(ag)
        ru = Lava.subgroup_add(au)
        lane == 0 && (A[((uid-1)*T+(t-1))*ff+row+1] = (rg / (1.0f0 + exp(-rg))) * ru)
    elseif nact == 2
        t1 = trailing_zeros(mask) + 1
        t2 = trailing_zeros(mask & (mask - UInt32(1))) + 1
        ag1 = 0.0f0; au1 = 0.0f0
        ag2 = 0.0f0; au2 = 0.0f0
        x1 = (t1 - 1) * ne0 + 1
        x2 = (t2 - 1) * ne0 + 1
        e = lane
        while e < ne0
            wg = _lq_elem_spec(Val(KG), kind_g, Wg, kv, g2, g3, ks, og, e)
            wu = _lq_elem_spec(Val(KU), kind_u, Wu, kv, g2, g3, ks, ou, e)
            v1 = XT[x1+e]; v2 = XT[x2+e]
            ag1 += wg * v1; au1 += wu * v1
            ag2 += wg * v2; au2 += wu * v2
            e += sgs
        end
        rg1 = Lava.subgroup_add(ag1); ru1 = Lava.subgroup_add(au1)
        rg2 = Lava.subgroup_add(ag2); ru2 = Lava.subgroup_add(au2)
        if lane == 0
            A[((uid-1)*T+(t1-1))*ff+row+1] = (rg1 / (1.0f0 + exp(-rg1))) * ru1
            A[((uid-1)*T+(t2-1))*ff+row+1] = (rg2 / (1.0f0 + exp(-rg2))) * ru2
        end
    else
        cshift = UInt32((1 << CB) - 1)
        t0 = 1
        while t0 <= T
            cmask = (mask >> UInt32(t0 - 1)) & cshift
            if cmask != UInt32(0)
                accg = _lq_tzero(Val(CB))
                accu = _lq_tzero(Val(CB))
                xb = (t0 - 1) * ne0 + 1
                e = lane
                while e < ne0
                    wg = _lq_elem_spec(Val(KG), kind_g, Wg, kv, g2, g3, ks, og, e)
                    wu = _lq_elem_spec(Val(KU), kind_u, Wu, kv, g2, g3, ks, ou, e)
                    accg = _lhot_gu_fma_xt(accg, wg, XT, xb + e, ne0, cmask)
                    accu = _lhot_gu_fma_xt(accu, wu, XT, xb + e, ne0, cmask)
                    e += sgs
                end
                _lhot_gu_warp_store!(A, uid, row, t0, T, ff, lane, accg, accu, cmask)
            end
            t0 += CB
        end
    end
end

# Unified 32-bit word-coalesced superblock gate+up+SwiGLU for IQ4_XS/IQ3_S/IQ2_S/IQ3_XXS (ne0 % 256 == 0).
@kernel cpu=false function _lhot_win_gu_dec4_warp_k!(
    A, Wg32, Wu32, XT, plan, kv, g2, g3, ks, ne0::Int, ff::Int,
    bpe_g::Int, bpe_u::Int, rb_g::Int, rb_u::Int,
    nu::Int, T::Int, ::Val{CB}, ::Val{KG}, ::Val{KU}, ::Val{U8},
) where {CB,KG,KU,U8}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    r = (g - 1) * (_LQ8_LANES ÷ sgs) + sgid + 1
    r <= ff * nu || return
    uid = (r - 1) ÷ ff + 1
    row = (r - 1) % ff
    s = Int(plan[uid])
    mask = plan[nu+uid]
    og = (s - 1) * bpe_g + row * rb_g
    ou = (s - 1) * bpe_u + row * rb_u
    bsb_g = _lq_dec4_bsb(Val(KG))
    bsb_u = _lq_dec4_bsb(Val(KU))
    nsb = ne0 >> 8
    nact = count_ones(mask)
    if nact == 1
        t = trailing_zeros(mask) + 1
        ag = 0.0f0
        au = 0.0f0
        xoff = (t - 1) * ne0 + 1
        sb = 0
        if U8
            while sb < nsb
                dbg, sgg, gw0, gw1 = _lq_unpack8_spec(Val(KG), Wg32, og + sb * bsb_g, lane, g2, g3, ks)
                dbu, sgu, uw0, uw1 = _lq_unpack8_spec(Val(KU), Wu32, ou + sb * bsb_u, lane, g2, g3, ks)
                xb = xoff + sb * 256 + 8 * lane
                x0 = XT[xb]; x1 = XT[xb+1]; x2 = XT[xb+2]; x3 = XT[xb+3]
                g0, g1, g2v, g3v = _lq_grid_dec4(dbg, gw0, sgg & UInt32(0x0f))
                u0, u1, u2, u3 = _lq_grid_dec4(dbu, uw0, sgu & UInt32(0x0f))
                ag += g0 * x0 + g1 * x1 + g2v * x2 + g3v * x3
                au += u0 * x0 + u1 * x1 + u2 * x2 + u3 * x3
                x4 = XT[xb+4]; x5 = XT[xb+5]; x6 = XT[xb+6]; x7 = XT[xb+7]
                g4, g5, g6, g7 = _lq_grid_dec4(dbg, gw1, (sgg >> 4) & UInt32(0x0f))
                u4, u5, u6, u7 = _lq_grid_dec4(dbu, uw1, (sgu >> 4) & UInt32(0x0f))
                ag += g4 * x4 + g5 * x5 + g6 * x6 + g7 * x7
                au += u4 * x4 + u5 * x5 + u6 * x6 + u7 * x7
                sb += 1
            end
        else
            while sb < nsb
                bg_sb = og + sb * bsb_g
                bu_sb = ou + sb * bsb_u
                c = lane
                while c < 64
                    g0, g1, g2v, g3v = _lq_dec4_spec(Val(KG), Wg32, bg_sb, c, kv, g2, g3, ks)
                    u0, u1, u2, u3 = _lq_dec4_spec(Val(KU), Wu32, bu_sb, c, kv, g2, g3, ks)
                    xb = xoff + sb * 256 + 4 * c
                    x0 = XT[xb]; x1 = XT[xb+1]; x2 = XT[xb+2]; x3 = XT[xb+3]
                    ag += g0 * x0 + g1 * x1 + g2v * x2 + g3v * x3
                    au += u0 * x0 + u1 * x1 + u2 * x2 + u3 * x3
                    c += sgs
                end
                sb += 1
            end
        end
        rg = Lava.subgroup_add(ag)
        ru = Lava.subgroup_add(au)
        lane == 0 && (A[((uid-1)*T+(t-1))*ff+row+1] = (rg / (1.0f0 + exp(-rg))) * ru)
    elseif nact == 2
        t1 = trailing_zeros(mask) + 1
        t2 = trailing_zeros(mask & (mask - UInt32(1))) + 1
        ag1 = 0.0f0; au1 = 0.0f0
        ag2 = 0.0f0; au2 = 0.0f0
        x1b = (t1 - 1) * ne0 + 1
        x2b = (t2 - 1) * ne0 + 1
        sb = 0
        if U8
            while sb < nsb
                dbg, sgg, gw0, gw1 = _lq_unpack8_spec(Val(KG), Wg32, og + sb * bsb_g, lane, g2, g3, ks)
                dbu, sgu, uw0, uw1 = _lq_unpack8_spec(Val(KU), Wu32, ou + sb * bsb_u, lane, g2, g3, ks)
                off_c = sb * 256 + 8 * lane
                g0, g1, g2v, g3v = _lq_grid_dec4(dbg, gw0, sgg & UInt32(0x0f))
                u0, u1, u2, u3 = _lq_grid_dec4(dbu, uw0, sgu & UInt32(0x0f))
                p1 = x1b + off_c
                y0 = XT[p1]; y1 = XT[p1+1]; y2 = XT[p1+2]; y3 = XT[p1+3]
                ag1 += g0 * y0 + g1 * y1 + g2v * y2 + g3v * y3
                au1 += u0 * y0 + u1 * y1 + u2 * y2 + u3 * y3
                p2 = x2b + off_c
                z0 = XT[p2]; z1 = XT[p2+1]; z2 = XT[p2+2]; z3 = XT[p2+3]
                ag2 += g0 * z0 + g1 * z1 + g2v * z2 + g3v * z3
                au2 += u0 * z0 + u1 * z1 + u2 * z2 + u3 * z3

                g4, g5, g6, g7 = _lq_grid_dec4(dbg, gw1, (sgg >> 4) & UInt32(0x0f))
                u4, u5, u6, u7 = _lq_grid_dec4(dbu, uw1, (sgu >> 4) & UInt32(0x0f))
                y4 = XT[p1+4]; y5 = XT[p1+5]; y6 = XT[p1+6]; y7 = XT[p1+7]
                ag1 += g4 * y4 + g5 * y5 + g6 * y6 + g7 * y7
                au1 += u4 * y4 + u5 * y5 + u6 * y6 + u7 * y7
                z4 = XT[p2+4]; z5 = XT[p2+5]; z6 = XT[p2+6]; z7 = XT[p2+7]
                ag2 += g4 * z4 + g5 * z5 + g6 * z6 + g7 * z7
                au2 += u4 * z4 + u5 * z5 + u6 * z6 + u7 * z7
                sb += 1
            end
        else
            while sb < nsb
                bg_sb = og + sb * bsb_g
                bu_sb = ou + sb * bsb_u
                c = lane
                while c < 64
                    g0, g1, g2v, g3v = _lq_dec4_spec(Val(KG), Wg32, bg_sb, c, kv, g2, g3, ks)
                    u0, u1, u2, u3 = _lq_dec4_spec(Val(KU), Wu32, bu_sb, c, kv, g2, g3, ks)
                    off_c = sb * 256 + 4 * c
                    p1 = x1b + off_c
                    y0 = XT[p1]; y1 = XT[p1+1]; y2 = XT[p1+2]; y3 = XT[p1+3]
                    ag1 += g0 * y0 + g1 * y1 + g2v * y2 + g3v * y3
                    au1 += u0 * y0 + u1 * y1 + u2 * y2 + u3 * y3
                    p2 = x2b + off_c
                    z0 = XT[p2]; z1 = XT[p2+1]; z2 = XT[p2+2]; z3 = XT[p2+3]
                    ag2 += g0 * z0 + g1 * z1 + g2v * z2 + g3v * z3
                    au2 += u0 * z0 + u1 * z1 + u2 * z2 + u3 * z3
                    c += sgs
                end
                sb += 1
            end
        end
        rg1 = Lava.subgroup_add(ag1); ru1 = Lava.subgroup_add(au1)
        rg2 = Lava.subgroup_add(ag2); ru2 = Lava.subgroup_add(au2)
        if lane == 0
            A[((uid-1)*T+(t1-1))*ff+row+1] = (rg1 / (1.0f0 + exp(-rg1))) * ru1
            A[((uid-1)*T+(t2-1))*ff+row+1] = (rg2 / (1.0f0 + exp(-rg2))) * ru2
        end
    else
        cshift = UInt32((1 << CB) - 1)
        t0 = 1
        while t0 <= T
            cmask = (mask >> UInt32(t0 - 1)) & cshift
            if cmask != UInt32(0)
                accg = _lq_tzero(Val(CB))
                accu = _lq_tzero(Val(CB))
                xb0 = (t0 - 1) * ne0 + 1
                sb = 0
                while sb < nsb
                    bg_sb = og + sb * bsb_g
                    bu_sb = ou + sb * bsb_u
                    c = lane
                    while c < 64
                        xb = xb0 + sb * 256 + 4 * c
                        g0, g1, g2v, g3v = _lq_dec4_spec(Val(KG), Wg32, bg_sb, c, kv, g2, g3, ks)
                        accg = _lhot_gu4_iq4xs_fma(accg, g0, g1, g2v, g3v, XT, xb, ne0, cmask)
                        u0, u1, u2, u3 = _lq_dec4_spec(Val(KU), Wu32, bu_sb, c, kv, g2, g3, ks)
                        accu = _lhot_gu4_iq4xs_fma(accu, u0, u1, u2, u3, XT, xb, ne0, cmask)
                        c += sgs
                    end
                    sb += 1
                end
                _lhot_gu_warp_store!(A, uid, row, t0, T, ff, lane, accg, accu, cmask)
            end
            t0 += CB
        end
    end
end

# Unified 32-bit word-coalesced warp-per-row down projection for IQ4_XS/IQ3_S/IQ2_S/IQ3_XXS with Split-U.
@kernel cpu=false function _lhot_win_dn_dec4_warp_k!(
    Y, Wd32, A, plan, kv, g2, g3, ks, ff::Int, h::Int, bpe::Int, rb::Int, nu::Int, T::Int,
    ::Val{TB}, ::Val{KU}, ::Val{KD}, ::Val{U8},
) where {TB,KU,KD,U8}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    wid = (g - 1) * (_LQ8_LANES ÷ sgs) + sgid + 1
    wid <= h * KU || return
    r = (wid - 1) ÷ KU + 1
    ku = (wid - 1) % KU
    u0 = KU == 1 ? 1 : (div(ku * nu, KU) + 1)
    u1 = KU == 1 ? nu : div((ku + 1) * nu, KU)
    cshift = UInt32((1 << TB) - 1)
    bsb = _lq_dec4_bsb(Val(KD))
    nsb = ff >> 8
    t0 = 1
    while t0 <= T
        accs = _lq_tzero(Val(TB))
        for uid in u0:u1
            mask = plan[nu+uid]
            cmask = (mask >> UInt32(t0 - 1)) & cshift
            cmask == UInt32(0) && continue
            s = Int(plan[uid])
            off = (s - 1) * bpe + (r - 1) * rb
            p_acc = _lq_tzero(Val(TB))
            abase = (uid - 1) * T * ff + (t0 - 1) * ff + 1
            sb = 0
            if U8
                while sb < nsb
                    dbd, sgd, dw0, dw1 = _lq_unpack8_spec(Val(KD), Wd32, off + sb * bsb, lane, g2, g3, ks)
                    ab = abase + sb * 256 + 8 * lane
                    w0, w1, w2, w3 = _lq_grid_dec4(dbd, dw0, sgd & UInt32(0x0f))
                    p_acc = _lhot_dn4_iq4xs_fma(p_acc, w0, w1, w2, w3, A, ab, ff, cmask)
                    w4, w5, w6, w7 = _lq_grid_dec4(dbd, dw1, (sgd >> 4) & UInt32(0x0f))
                    p_acc = _lhot_dn4_iq4xs_fma(p_acc, w4, w5, w6, w7, A, ab + 4, ff, cmask)
                    sb += 1
                end
            else
                while sb < nsb
                    bd_sb = off + sb * bsb
                    c = lane
                    while c < 64
                        w0, w1, w2, w3 = _lq_dec4_spec(Val(KD), Wd32, bd_sb, c, kv, g2, g3, ks)
                        p_acc = _lhot_dn4_iq4xs_fma(p_acc, w0, w1, w2, w3, A, abase + sb * 256 + 4 * c, ff, cmask)
                        c += sgs
                    end
                    sb += 1
                end
            end
            wbase = 2 * nu + (uid - 1) * T + t0 - 1
            accs = _lhot_dn_wadd(accs, p_acc, plan, wbase, cmask)
        end
        idx0 = KU == 1 ? ((r - 1) * T + t0 - 1) : (((r - 1) * KU + ku) * T + t0 - 1)
        _lhot_dn_warp_store!(Y, idx0, t0, T, lane, accs, true)
        t0 += TB
    end
end

# Generic lock-free warp-per-row down projection specialized on Val(KD) with Split-U.
@kernel cpu=false function _lhot_win_down_warp_k!(
    Y, Wd, A, plan, kv, g2, g3, ks,
    kind::Int, ff::Int, h::Int, bpe::Int, rb::Int, nu::Int, T::Int, ::Val{TB}, ::Val{KU}, ::Val{KD},
) where {TB,KU,KD}
    tl = @index(Local, Linear)
    g = @index(Group, Linear)
    sgs = Int(Lava.subgroup_size())
    sgid = (tl - 1) ÷ sgs
    lane = Int(Lava.subgroup_lane())
    wid = (g - 1) * (_LQ8_LANES ÷ sgs) + sgid + 1
    wid <= h * KU || return
    r = (wid - 1) ÷ KU + 1
    ku = (wid - 1) % KU
    u0 = KU == 1 ? 1 : (div(ku * nu, KU) + 1)
    u1 = KU == 1 ? nu : div((ku + 1) * nu, KU)
    cshift = UInt32((1 << TB) - 1)
    t0 = 1
    while t0 <= T
        accs = _lq_tzero(Val(TB))
        for uid in u0:u1
            mask = plan[nu+uid]
            cmask = (mask >> UInt32(t0 - 1)) & cshift
            cmask == UInt32(0) && continue
            s = Int(plan[uid])
            off = (s - 1) * bpe + (r - 1) * rb
            p_acc = _lq_tzero(Val(TB))
            abase = (uid - 1) * T * ff + (t0 - 1) * ff + 1
            e = lane
            while e < ff
                wd = _lq_elem_spec(Val(KD), kind, Wd, kv, g2, g3, ks, off, e)
                p_acc = _lhot_dn_fma(p_acc, wd, A, abase + e, ff, cmask)
                e += sgs
            end
            wbase = 2 * nu + (uid - 1) * T + t0 - 1
            accs = _lhot_dn_wadd(accs, p_acc, plan, wbase, cmask)
        end
        idx0 = KU == 1 ? ((r - 1) * T + t0 - 1) : (((r - 1) * KU + ku) * T + t0 - 1)
        _lhot_dn_warp_store!(Y, idx0, t0, T, lane, accs, true)
        t0 += TB
    end
end

@kernel cpu=false function _lhot_dn_reduce_kernel!(Y, part, T::Int, h::Int, ::Val{KU}) where {KU}
    i = @index(Global, Linear)
    i <= T * h || return
    t = (i - 1) % T + 1
    r = (i - 1) ÷ T + 1
    s = 0.0f0
    p0 = (r - 1) * KU * T + t
    for k in 0:(KU-1)
        s += part[p0+k*T]
    end
    Y[i] = s
end

@kernel cpu=false function _lhot_win_gateup_kernel!(
    A, Wg, Wu, X, plan, kv, g2, g3, ks,
    kind_g::Int, kind_u::Int, ne0::Int, ff::Int,
    bpe_g::Int, bpe_u::Int, rb_g::Int, rb_u::Int,
    nu::Int, T::Int, ::Val{CB},
) where {CB}
    tl = @index(Local, Linear)
    r = @index(Group, Linear)
    part = @localmem Float32 (16 * _LQ_LANES,)
    sgs = Lava.subgroup_size()
    sgid = (tl - 1) ÷ sgs
    nsg = _LQ_LANES ÷ sgs
    lane0 = Lava.subgroup_lane() == 0
    uid = (r - 1) ÷ ff + 1
    row = (r - 1) % ff
    s = Int(plan[uid])
    mask = plan[nu+uid]
    og = (s - 1) * bpe_g + row * rb_g
    ou = (s - 1) * bpe_u + row * rb_u
    cshift = UInt32((1 << CB) - 1)
    t0 = 1
    while t0 <= T
        cmask = (mask >> UInt32(t0 - 1)) & cshift
        if cmask != UInt32(0)
            accg = _lq_tzero(Val(CB))
            accu = _lq_tzero(Val(CB))
            e = tl - 1
            while e < ne0
                wg = _lq_elem(kind_g, Wg, kv, g2, g3, ks, og, e)
                wu = _lq_elem(kind_u, Wu, kv, g2, g3, ks, ou, e)
                xbase = e * T + t0 - 1
                accg = _lhot_gu_fma(accg, wg, X, xbase, cmask)
                accu = _lhot_gu_fma(accu, wu, X, xbase, cmask)
                e += _LQ_LANES
            end
            _lhot_gu_sg!(part, sgid, lane0, accg, accu)
            @synchronize
            if tl == 1
                for j in 1:CB
                    t = t0 + j - 1
                    if _bit_on(cmask, j - 1)
                        g = 0.0f0
                        u = 0.0f0
                        og_p = (2 * (j - 1)) * _LQ_LANES
                        ou_p = (2 * (j - 1) + 1) * _LQ_LANES
                        for i in 1:nsg
                            g += part[og_p+i]
                            u += part[ou_p+i]
                        end
                        A[((uid-1)*T+(t-1))*ff+row+1] = (g / (1.0f0 + exp(-g))) * u
                    end
                end
            end
            @synchronize
        end
        t0 += CB
    end
end

@kernel cpu=false function _lhot_win_down_kernel!(
    Y, Wd, A, plan, kv, g2, g3, ks,
    kind::Int, ff::Int, bpe::Int, rb::Int, nu::Int, T::Int, ::Val{TB},
) where {TB}
    tl = @index(Local, Linear)
    r = @index(Group, Linear)
    part = @localmem Float32 (8 * _LQ_LANES,)
    sgs = Lava.subgroup_size()
    sgid = (tl - 1) ÷ sgs
    nsg = _LQ_LANES ÷ sgs
    lane0 = Lava.subgroup_lane() == 0
    cshift = UInt32((1 << TB) - 1)
    t0 = 1
    while t0 <= T
        accs = _lq_tzero(Val(TB))
        for uid in 1:nu
            mask = plan[nu+uid]
            cmask = (mask >> UInt32(t0 - 1)) & cshift
            cmask == UInt32(0) && continue
            s = Int(plan[uid])
            off = (s - 1) * bpe + (r - 1) * rb
            p_acc = _lq_tzero(Val(TB))
            abase = (uid - 1) * T * ff + (t0 - 1) * ff + 1
            e = tl - 1
            while e < ff
                wd = _lq_elem(kind, Wd, kv, g2, g3, ks, off, e)
                p_acc = _lhot_dn_fma(p_acc, wd, A, abase + e, ff, cmask)
                e += _LQ_LANES
            end
            wbase = 2 * nu + (uid - 1) * T + t0 - 1
            accs = _lhot_dn_wadd(accs, p_acc, plan, wbase, cmask)
        end
        _lq_tsg_part!(part, sgid, lane0, accs)
        @synchronize
        if tl == 1
            idx0 = (r - 1) * T + t0 - 1
            for j in 1:TB
                t = t0 + j - 1
                if t <= T
                    tot = 0.0f0
                    poff = (j - 1) * _LQ_LANES
                    for i in 1:nsg
                        tot += part[poff+i]
                    end
                    Y[idx0+j] = tot
                end
            end
        end
        @synchronize
        t0 += TB
    end
end

@kernel cpu=false function _lhot_add_inplace_kernel!(dst, src, n::Int)
    i = @index(Global, Linear)
    i <= n || return
    @inbounds dst[i] += src[i]
end

function _lhot_launch_win_raw!(
    dst_gpu, xt, pg_data, pu_data, pd_data,
    ggml_g::Int32, ggml_u::Int32, ggml_d::Int32,
    h::Int, ff::Int, bpe_g::Int, bpe_u::Int, bpe_d::Int,
    plan_dev, nu::Int, T::Int;
    pg_u32=nothing, pu_u32=nothing, pd_u32=nothing,
)
    tb = _lq_tables()
    be = Lava.KernelAbstractions.get_backend(xt)
    kg = _lq_expert_kind(ggml_g)
    ku = _lq_expert_kind(ggml_u)
    kd = _lq_expert_kind(ggml_d)
    A = _lq_scratch(Float32, :lhot_win_a, (cld(nu, 16) * 16 * T * ff,))
    rb_g, rb_u, rb_d = bpe_g ÷ ff, bpe_u ÷ ff, bpe_d ÷ h
    sgs = Int(Lava.device_subgroup_size())
    rpw = _LQ8_LANES ÷ sgs
    vkg, vku, vkd = _lq_spec_val(kg), _lq_spec_val(ku), _lq_spec_val(kd)
    # Keep nact=1,2 and nact>=3 on uniform dec4 order (faster on IQ3_XXS/nact=2 and zero W(3) vs W(8) associativity drift).
    vgu_u8 = Val(false)
    vdn_u8 = Val(false)
    vcb = Val(4)
    if pg_u32 !== nothing && pu_u32 !== nothing &&
       _lq_dec4_eligible(kg) && _lq_dec4_eligible(ku) &&
       (h & 255) == 0 && (rb_g & 1) == 0 && (rb_u & 1) == 0
        _lhot_win_gu_dec4_warp_k!(be)(
            A, pg_u32, pu_u32, xt, plan_dev, tb.kv, tb.g2, tb.g3, tb.ks,
            h, ff, bpe_g, bpe_u, rb_g, rb_u, nu, T, vcb, vkg, vku, vgu_u8;
            ndrange=_LQ8_LANES * cld(ff * nu, rpw), workgroupsize=(_LQ8_LANES,),
        )
    else
        _lhot_win_gateup_warp_k!(be)(
            A, pg_data, pu_data, xt, plan_dev, tb.kv, tb.g2, tb.g3, tb.ks,
            kg, ku, h, ff, bpe_g, bpe_u, rb_g, rb_u, nu, T, vcb, vkg, vku;
            ndrange=_LQ8_LANES * cld(ff * nu, rpw), workgroupsize=(_LQ8_LANES,),
        )
    end
    vt = T == 1 ? Val(1) : T <= 4 ? Val(4) : T <= 8 ? Val(8) : Val(16)
    nku = T == 1 ? 1 : 4
    vku_split = nku == 4 ? Val(4) : Val(1)
    dn_dst = nku > 1 ? _lq_scratch(Float32, :lhot_dn_sk, (h * nku * T,)) : dst_gpu
    if pd_u32 !== nothing && T <= 8 && _lq_dec4_eligible(kd) && (ff & 255) == 0 && (rb_d & 1) == 0
        _lhot_win_dn_dec4_warp_k!(be)(
            dn_dst, pd_u32, A, plan_dev, tb.kv, tb.g2, tb.g3, tb.ks,
            ff, h, bpe_d, rb_d, nu, T, vt, vku_split, vkd, vdn_u8;
            ndrange=_LQ8_LANES * cld(h * nku, rpw), workgroupsize=(_LQ8_LANES,),
        )
    else
        _lhot_win_down_warp_k!(be)(
            dn_dst, pd_data, A, plan_dev, tb.kv, tb.g2, tb.g3, tb.ks,
            kd, ff, h, bpe_d, rb_d, nu, T, vt, vku_split, vkd;
            ndrange=_LQ8_LANES * cld(h * nku, rpw), workgroupsize=(_LQ8_LANES,),
        )
    end
    if nku > 1
        _lhot_dn_reduce_kernel!(be)(
            dst_gpu, dn_dst, T, h, vku_split;
            ndrange=T * h, workgroupsize=(256,),
        )
    end
    return dst_gpu
end

function _lhot_launch_win!(hits_gpu, xt, hot::_LavaHotLayer, plan_dev, nu::Int, T::Int)
    pg, pu, pd = hot.pg, hot.pu, hot.pd
    return _lhot_launch_win_raw!(
        hits_gpu, xt, pg.data, pu.data, pd.data,
        pg.ggml_type, pu.ggml_type, pd.ggml_type,
        pg.ne0, pg.ne1, pg.bytes_per_expert, pu.bytes_per_expert, pd.bytes_per_expert,
        plan_dev, nu, T;
        pg_u32=hot.pg_u32, pu_u32=hot.pu_u32, pd_u32=hot.pd_u32,
    )
end

"""
    _lhot_moe_window!(hits_gpu, miss_gpu, x, xh, router, gate, up, down, n_used; overlap=nothing, xt=nothing, pre_route=nothing)
        -> (has_hits::Bool, has_misses::Bool)

Run MoE for `T = 1..max_tokens` tokens using the GPU hot-expert pool for hits
(grouped by unique resident slot) and the host CPU for misses, overlapping
`overlap()` (e.g. shared expert) and GPU hit kernels with CPU miss work.
`pre_route` optionally receives `(live, experts, wts, n_used) -> any_live::Bool`
for GPU-computed routing so `xh` is only downloaded when `nm_picks > 0`.
"""
function _lhot_moe_window!(
    hits_gpu,
    miss_gpu,
    x,
    xh::Union{Nothing,Matrix{Float32}},
    router,
    gate,
    up,
    down,
    n_used::Int;
    overlap=nothing,
    xt=nothing,
    pre_route=nothing,
)
    I = Gesso.Inference
    hot = get(_LHOT, gate, nothing)
    T, h = size(x)
    if hot === nothing
        xh_m = xh === nothing ? Array(x) : xh
        miss_h = zeros(Float32, T, h)
        overlap === nothing || overlap()
        Lava.submit!(KALava().dispatch_bq)
        I._q4x_moe!(miss_h, xh_m, router, gate, up, down, n_used)
        _lava_host_hold!()
        GC.@preserve miss_h Lava.copy_buffer!(:upload, miss_gpu.buf[], Ptr{UInt8}(pointer(miss_h)), T * h * 4;
                                             offset=miss_gpu.offset)
        return false, true
    end
    n_exp = gate.n_exp
    max_u = min(T * n_used, hot.nslots)
    max_mu = min(T * n_used, n_exp)
    ws = _lhot_win_scratch(T, h, n_exp, hot.nslots, max(1, max_u), max(1, max_mu))
    if size(hot.experts, 1) != n_used || size(hot.experts, 2) < T
        hot.experts = Matrix{Int}(undef, n_used, max(T, 16))
        hot.wts = Matrix{Float32}(undef, n_used, max(T, 16))
        resize!(hot.hit_s, n_used)
        resize!(hot.hit_w, n_used)
        resize!(hot.miss_e, n_used)
        resize!(hot.miss_w, n_used)
    end
    experts = view(hot.experts, :, 1:T)
    wts = view(hot.wts, :, 1:T)

    any_live = false
    if pre_route !== nothing
        any_live = pre_route(ws.live, experts, wts, n_used)
    else
        xh_r = xh::Matrix{Float32}
        for t in 1:T
            lv = I._moe_route_token!(experts, wts, t, xh_r, router, hot.logits, hot.order, n_used)
            ws.live[t] = lv
            any_live |= lv
        end
    end
    hot.tokens += T

    if !any_live
        overlap === nothing || overlap()
        return false, false
    end

    # Classify hits (by current slot_of BEFORE fills modify residency) & unique misses
    fill!(view(ws.cpu_mask, 1:n_exp), false)
    fill!(view(ws.slot_uid, 1:hot.nslots), 0)
    fill!(view(ws.miss_uid, 1:n_exp), 0)
    nu = 0
    mu = 0
    nh_picks = 0
    nm_picks = 0
    hot.win_count += 1
    w = hot.win_count
    @inbounds for t in 1:T
        ws.live[t] || continue
        _lhot_observe!(hot, view(experts, :, t), n_used; decay=_LHOT_WIN_DECAY)
        for k in 1:n_used
            e = experts[k, t]
            if e > 0 && hot.last_seen_win[e] != w
                hot.last_seen_win[e] = w
                hot.win_seen[e] += 1
            end
            s = hot.slot_of[e]
            if s > 0
                nh_picks += 1
                uid = ws.slot_uid[s]
                if uid == 0
                    nu += 1
                    uid = nu
                    ws.slot_uid[s] = uid
                    ws.u_slots[uid] = Int32(s)
                    ws.u_masks[uid] = UInt32(0)
                    for tt in 1:T
                        ws.wt_flat[(uid-1)*T+tt] = 0.0f0
                    end
                end
                ws.u_masks[uid] |= UInt32(1) << UInt32(t - 1)
                ws.wt_flat[(uid-1)*T+t] = wts[k, t]
            else
                nm_picks += 1
                ws.cpu_mask[e] = true
                uid = ws.miss_uid[e]
                if uid == 0
                    mu += 1
                    uid = mu
                    ws.miss_uid[e] = uid
                    ws.m_experts[uid] = e
                    ws.m_masks[uid] = UInt32(0)
                    for tt in 1:T
                        ws.m_wt_flat[(uid-1)*T+tt] = 0.0f0
                    end
                end
                ws.m_masks[uid] |= UInt32(1) << UInt32(t - 1)
                ws.m_wt_flat[(uid-1)*T+t] = wts[k, t]
            end
        end
    end
    hot.hits += nh_picks
    hot.picks += T * n_used
    win_hr = Float32(nh_picks) / Float32(max(1, nh_picks + nm_picks))
    hot.ema_hit = w == 1 ? win_hr : (0.85f0 * hot.ema_hit + 0.15f0 * win_hr)

    use_gpu_miss = nm_picks > 0 && T >= env_tune(:lava_gpu_miss_min_t, 1) && _lhot_eligible(gate, up, down)

    # Download xh ONLY when CPU fallback misses run (GPU miss keeps x on device).
    xh_m = (nm_picks > 0 && !use_gpu_miss && xh === nothing) ? Array(x) : xh

    # Upload window hit plan to BAR-mapped buffer while queue is idle
    plan_dev = nothing
    xt_dev = nothing
    if nu > 0
        plan_len = 2 * nu + nu * T
        mt = _lhot_max_tokens()
        plan_dev = _lhot_win_plan_buf(max(1, n_used * mt * (2 + mt)))
        @inbounds for uid in 1:nu
            ws.plan_buf[uid] = UInt32(ws.u_slots[uid])
            ws.plan_buf[nu+uid] = ws.u_masks[uid]
        end
        @inbounds for i in 1:(nu * T)
            ws.plan_buf[2*nu+i] = reinterpret(UInt32, ws.wt_flat[i])
        end
        GC.@preserve ws Lava.copy_buffer!(
            :upload, plan_dev.buf[], Ptr{UInt8}(pointer(ws.plan_buf)), plan_len * 4;
            offset=plan_dev.offset,
        )
    end
    if nu > 0 || use_gpu_miss
        if xt === nothing
            if T <= 1
                xt_dev = x
            else
                xt_dev = _lq_scratch(Float32, :lhot_xt, (h, T))
                tot = T * h
                _lq_transpose_x_kernel!(Lava.KernelAbstractions.get_backend(x))(
                    xt_dev, x, T, h, tot; ndrange=tot, workgroupsize=(256,),
                )
            end
        else
            xt_dev = xt
        end
    end

    # Queue shared expert (overlap) + GPU hit experts and flush non-blocking
    overlap === nothing || overlap()
    if nu > 0
        _lhot_launch_win!(hits_gpu, xt_dev, hot, plan_dev, nu, T)
    end
    if overlap !== nothing || nu > 0
        Lava.submit!(KALava().dispatch_bq)
    end

    # Execute miss experts: GPU shared 24-slot scratch slab via _lhot_launch_win_raw!
    if nm_picks > 0 && use_gpu_miss
        slab = _lhot_miss_slab(gate, up, down, min(mu, _LHOT_MISS_SLOTS) * (2 + T))
        bg, bu, bd = gate.bytes_per_expert, up.bytes_per_expert, down.bytes_per_expert
        be_g = KA.get_backend(x)
        bq = (slab.pg.buf[].ctx::Lava.VkContext).default_bq
        isempty(bq.in_flight) && bq.active_batch === nothing && (slab.pg_in_flight = false)
        stage = _LHOT_STAGE[]
        need_stage = min(mu, _LHOT_MISS_SLOTS) * (bg + bu + bd)
        length(stage) < need_stage && resize!(stage, need_stage)
        c0 = 1
        while c0 <= mu
            c1 = min(mu, c0 + _LHOT_MISS_SLOTS - 1)
            chunk = c1 - c0 + 1
            off_u_st = chunk * bg
            off_d_st = off_u_st + chunk * bu
            GC.@preserve gate up down stage begin
                for j in 0:(chunk - 1)
                    e = ws.m_experts[c0 + j]
                    unsafe_copyto!(pointer(stage, j * bg + 1), pointer(gate.data, I._quant_expert_off0(gate, e) + 1), bg)
                    unsafe_copyto!(pointer(stage, off_u_st + j * bu + 1), pointer(up.data, I._quant_expert_off0(up, e) + 1), bu)
                    unsafe_copyto!(pointer(stage, off_d_st + j * bd + 1), pointer(down.data, I._quant_expert_off0(down, e) + 1), bd)
                end
            end
            @inbounds for j in 1:chunk
                uid = c0 + j - 1
                ws.miss_plan_buf[j] = UInt32(j)
                ws.miss_plan_buf[chunk + j] = ws.m_masks[uid]
                base_src = (uid - 1) * T
                base_dst = 2 * chunk + (j - 1) * T
                for tt in 1:T
                    ws.miss_plan_buf[base_dst + tt] = reinterpret(UInt32, ws.m_wt_flat[base_src + tt])
                end
            end
            plan_len = chunk * (2 + T)
            tot_bytes = chunk * (bg + bu + bd)
            if (c0 > 1 || slab.pg_in_flight) && (bq.active_batch !== nothing || !isempty(bq.in_flight))
                Lava.flush!(bq, bq.device)
                slab.pg_in_flight = false
            end
            GC.@preserve ws begin
                if slab.plan_bar.buf[].mapped_ptr != Ptr{UInt8}(0)
                    unsafe_copyto!(Ptr{UInt8}(slab.plan_bar.buf[].mapped_ptr + slab.plan_bar.offset),
                                   Ptr{UInt8}(pointer(ws.miss_plan_buf)), plan_len * 4)
                else
                    Lava.copy_buffer!(:upload, slab.plan_bar.buf[], Ptr{UInt8}(pointer(ws.miss_plan_buf)), plan_len * 4;
                                      offset=slab.plan_bar.offset)
                end
            end
            GC.@preserve stage unsafe_copyto!(slab.staging_vk.mapped_ptr, pointer(stage), tot_bytes)
            pg_m = slab.pg.buf[]; pu_m = slab.pu.buf[]; pd_m = slab.pd.buf[]
            Lava.cmd_copy_buffer!(bq, slab.staging_vk, pg_m, chunk * bg;
                                  src_off=0, dst_off=pg_m.pool_offset + slab.pg.offset)
            Lava.cmd_copy_buffer!(bq, slab.staging_vk, pu_m, chunk * bu;
                                  src_off=off_u_st, dst_off=pu_m.pool_offset + slab.pu.offset)
            Lava.cmd_copy_buffer!(bq, slab.staging_vk, pd_m, chunk * bd;
                                  src_off=off_d_st, dst_off=pd_m.pool_offset + slab.pd.offset)
            dst_chunk = c0 == 1 ? miss_gpu : _lq_scratch(Float32, :lhot_miss_tmp, (T, h))
            _lhot_launch_win_raw!(
                dst_chunk, xt_dev, slab.pg, slab.pu, slab.pd,
                Int32(gate.ggml_type), Int32(up.ggml_type), Int32(down.ggml_type),
                h, gate.ne1, bg, bu, bd, slab.plan_bar, chunk, T;
                pg_u32=(bg & 1) == 0 ? slab.pg_u32 : nothing,
                pu_u32=(bu & 1) == 0 ? slab.pu_u32 : nothing,
                pd_u32=(bd & 1) == 0 ? slab.pd_u32 : nothing,
            )
            slab.pg_in_flight = true
            if c0 > 1
                _lhot_add_inplace_kernel!(be_g)(miss_gpu, dst_chunk, T * h; ndrange=T * h, workgroupsize=(256,))
            end
            c1 < mu && Lava.submit!(bq)
            c0 = c1 + 1
        end
    elseif nm_picks > 0
        xh_use = xh_m::Matrix{Float32}
        if T == 1
            nm1 = 0
            @inbounds for k in 1:n_used
                e = experts[k, 1]
                ws.cpu_mask[e] || continue
                nm1 += 1
                hot.miss_e[nm1] = e
                hot.miss_w[nm1] = wts[k, 1]
            end
            @inbounds for i in 1:h
                hot.xf[i] = xh_use[1, i]
            end
            I._moe_host_experts_f32!(
                hot.yrow, hot.xf, view(hot.miss_e, 1:nm1), view(hot.miss_w, 1:nm1),
                nm1, gate, up, down,
            )
            _lava_host_hold!()
            GC.@preserve hot Lava.copy_buffer!(
                :upload, miss_gpu.buf[], Ptr{UInt8}(pointer(hot.yrow)), h * 4;
                offset=miss_gpu.offset,
            )
        elseif nm_picks > 4 && I._moe_host_f32_ok(gate, up, down, h, gate.ne1)
            miss_mat = get!(() -> Matrix{Float32}(undef, T, h), ws.miss_y, T)
            size(miss_mat, 2) == h || (miss_mat = ws.miss_y[T] = Matrix{Float32}(undef, T, h))
            ex_exact = get!(() -> Matrix{Int}(undef, n_used, T), ws.ex_buf, (n_used, T))
            wt_exact = get!(() -> Matrix{Float32}(undef, n_used, T), ws.wt_buf, (n_used, T))
            lv_vec = get!(() -> Vector{Bool}(undef, T), ws.lv_buf, T)
            copyto!(ex_exact, experts)
            copyto!(wt_exact, wts)
            copyto!(lv_vec, view(ws.live, 1:T))
            I._moe_host_prefill_f32!(
                miss_mat, xh_use, ex_exact, wt_exact, lv_vec, n_exp, gate, up, down;
                cpu=ws.cpu_mask,
            )
            _lava_host_hold!()
            GC.@preserve miss_mat Lava.copy_buffer!(
                :upload, miss_gpu.buf[], Ptr{UInt8}(pointer(miss_mat)), T * h * 4;
                offset=miss_gpu.offset,
            )
        else
            miss_mat = get!(() -> Matrix{Float32}(undef, T, h), ws.miss_y, T)
            size(miss_mat, 2) == h || (miss_mat = ws.miss_y[T] = Matrix{Float32}(undef, T, h))
            fill!(miss_mat, 0.0f0)
            @inbounds for t in 1:T
                ws.live[t] || continue
                nm_t = 0
                for k in 1:n_used
                    e = experts[k, t]
                    ws.cpu_mask[e] || continue
                    nm_t += 1
                    hot.miss_e[nm_t] = e
                    hot.miss_w[nm_t] = wts[k, t]
                end
                nm_t == 0 && continue
                for i in 1:h
                    hot.xf[i] = xh_use[t, i]
                end
                fill!(hot.yrow, 0.0f0)
                I._moe_host_experts_f32!(
                    hot.yrow, hot.xf, view(hot.miss_e, 1:nm_t), view(hot.miss_w, 1:nm_t),
                    nm_t, gate, up, down,
                )
                for i in 1:h
                    miss_mat[t, i] = hot.yrow[i]
                end
            end
            _lava_host_hold!()
            GC.@preserve miss_mat Lava.copy_buffer!(
                :upload, miss_gpu.buf[], Ptr{UInt8}(pointer(miss_mat)), T * h * 4;
                offset=miss_gpu.offset,
            )
        end
    else
        _lava_host_hold!()
    end
    # Plan & DMA-fill missed slots AFTER GPU submit + miss execution so host
    # expert byte gathering never stalls GPU hit/shexp overlap.
    if nm_picks > 0
        use_gpu_miss && Lava.submit!(KALava().dispatch_bq)
        _lhot_plan_window!(hot, ws, T, n_used)
    end
    return nu > 0, nm_picks > 0
end

# Drops every layer's pool. The device memory goes with the last reference;
# the budget is probed again on the next decode token.
function release_lava_hot_experts!()
    if env_profile_on(:hot_stats)
        for s in lava_hot_experts_stats()
            println(stderr, "lava hot experts layer $(s.layer): slots=$(s.slots) tokens=$(s.tokens) " *
                "picks=$(s.picks) hits=$(s.hits) hit_rate=$(round(s.hit_rate; digits=3)) " *
                "fills=$(s.fills) evictions=$(s.evictions) restores=$(s.restores)")
        end
    end
    if !isempty(_LHOT)
        try
            any(h -> h.live && h.nslots > 0, values(_LHOT)) && KA.synchronize(KALava())
        catch
        end
        for hot in values(_LHOT)
            for p in (hot.pg, hot.pu, hot.pd)
                p === nothing || Lava.unsafe_free!(p.data)
            end
            hot.pg = hot.pu = hot.pd = nothing
            hot.nslots = 0
            hot.live = false
        end
    end
    empty!(_LHOT)
    _lhot_free_miss_slab!()
    _LHOT_STAGE[] = UInt8[]
    if _LHOT_PLAN_BAR[] !== nothing
        Lava.unsafe_free!(_LHOT_PLAN_BAR[])
        _LHOT_PLAN_BAR[] = nothing
    end
    _LHOT_BUDGET[] = -1
    _LHOT_LEFT[] = 0
    _LHOT_PENDING[] = 0
    try
        if Lava.VK_CONTEXT_REF[] !== nothing
            Lava.drain_deferred_frees!(Lava.VK_CONTEXT_REF[].default_bq)
            Lava.trim_gpu_pool!()
        end
    catch
    end
    return nothing
end
