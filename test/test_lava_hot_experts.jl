# Lava hot host experts: the per-layer device pool in ext/lava_hot_experts.jl.
# Checks a zero-slot pool and an unregistered slice against the host expert route
# bit for bit, a full pool against an F64 reference, a partial pool against an
# independent model of the residency policy with per-token counts derived by
# hand, slot fills byte for byte, and two negative controls (a hit read from the
# wrong slot, and a routing weight applied twice) that must exceed the tolerance.
# Uses F32 expert banks so the host route and the device GEMV read the same
# numbers. Named skip without a Vulkan device.

using Test: AbstractTestSet, Broken, get_testset, record
using Random: MersenneTwister

if !isdefined(@__MODULE__, :_skip)
    function _skip(msg::AbstractString)
        ts = get_testset()
        ts isa AbstractTestSet && record(ts, Broken(:skipped, String(msg)))
        return true
    end
end

if !LAVA_LOADED || !VULKAN_OK
    _skip("no usable Vulkan device — Lava hot-expert tests skipped")
else
    const _HOT_EXT = Base.get_extension(Gesso, :GessoLavaExt)
    const _HOT_INF = Gesso.Inference
    const _HOT_H = 512
    const _HOT_FF = 256
    const _HOT_NEXP = 6
    const _HOT_NUSED = 2
    # Each expert is 3 banks of 256*512*4 bytes, 1.5 MiB together: a 4 MiB pool
    # holds two experts. The repeated (5, 6) lets its decayed count clear the
    # resident pair by the swap margin, so the two-slot pool evicts; the (3, 4)
    # at position 6 is the miss that has to be refused.
    const _HOT_SCRIPT = [(1, 2), (5, 6), (5, 6), (5, 6), (5, 6), (3, 4), (5, 6), (5, 6), (5, 6)]

    function _hot_pack(A3::Array{Float32,3})
        parts = UInt8[]
        for e in 1:size(A3, 1)
            g = vec(permutedims(A3[e, :, :], (2, 1)))
            append!(parts, reinterpret(UInt8, g))
        end
        return parts
    end

    # A3[e, r, c] is one expert with c innermost, as the GGUF layout has it.
    function _hot_bank(A3::Array{Float32,3})
        n, r, c = size(A3)
        return _HOT_INF.GgufQuantSlice(
            _hot_pack(A3), 0, Int32(0), n, c, r, c * r * 4, Int64(1),
        )
    end

    # Each feature f routes to the pair script[f]: logit 2 for the first expert,
    # 1 for the second, 0 for the rest. A one-hot input at f then picks that pair.
    function _hot_router(script)
        R = zeros(Float32, _HOT_NEXP, _HOT_H)
        for (f, (p1, p2)) in enumerate(script)
            R[p1, f] = 2.0f0
            R[p2, f] = 1.0f0
        end
        return R
    end

    _hot_onehot(f::Int) = (x = zeros(Float32, 1, _HOT_H); x[1, f] = 1.0f0; x)

    function _hot_route_ref(R, xrow)
        l = Float64.(R) * Float64.(vec(xrow))
        p = exp.(l .- maximum(l))
        p ./= sum(p)
        ord = sortperm(p; rev=true)[1:_HOT_NUSED]
        w = p[ord] ./ sum(p[ord])
        return ord, w
    end

    _hot_silu(v) = v ./ (1 .+ exp.(-v))

    function _hot_expert_ref(Wg, Wu, Wd, e, xrow)
        x = Float64.(vec(xrow))
        g = Float64.(Wg[e, :, :]) * x
        u = Float64.(Wu[e, :, :]) * x
        return Float64.(Wd[e, :, :]) * (_hot_silu(g) .* u)
    end

    function _hot_ref(Wg, Wu, Wd, xrow, experts, wts)
        y = zeros(Float64, _HOT_H)
        for (k, e) in enumerate(experts)
            y .+= Float64(wts[k]) .* _hot_expert_ref(Wg, Wu, Wd, e, xrow)
        end
        return y
    end

    _hot_tol(ref) = 1e-4 * max(1.0, maximum(abs, ref))

    # One decode token through the layer, as the hybrid and qwen4exp routes call it.
    function _hot_decode(gate, up, down, R, xrow)
        x = Lava.LavaArray{Float32}(xrow)
        y = Lava.LavaArray{Float32}(zeros(Float32, 1, _HOT_H))
        _HOT_EXT._lhot_moe_decode!(y, x, xrow, R, gate, up, down, _HOT_NUSED)
        return Array(y)
    end

    # The host route the hot path must reproduce with no pool: the same routing
    # and host expert calls that _moe_topk_swiglu! makes for one decode token.
    function _hot_host_ref(gate, up, down, R, xrow)
        experts = Matrix{Int}(undef, _HOT_NUSED, 1)
        wts = Matrix{Float32}(undef, _HOT_NUSED, 1)
        _HOT_INF._moe_route_token!(
            experts, wts, 1, xrow, R, zeros(Float32, _HOT_NEXP), zeros(Int, _HOT_NEXP), _HOT_NUSED,
        )
        yref = zeros(Float32, _HOT_H)
        _HOT_INF._moe_host_experts_auto!(
            yref, vec(xrow), view(experts, :, 1), view(wts, :, 1), _HOT_NUSED, gate, up, down,
        )
        return yref
    end

    # One expert's device output with the given slot and alpha.
    function _hot_expert_dev(layer, slot::Int, xrow; alpha::Float32=1.0f0)
        x = Lava.LavaArray{Float32}(vec(xrow))
        g = Lava.LavaArray{Float32}(zeros(Float32, _HOT_FF))
        u = Lava.LavaArray{Float32}(zeros(Float32, _HOT_FF))
        y = Lava.LavaArray{Float32}(zeros(Float32, _HOT_H))
        _HOT_INF._qgemv_expert!(g, x, layer.pg, slot; alpha=1.0f0, beta=0.0f0)
        _HOT_INF._qgemv_expert!(u, x, layer.pu, slot; alpha=1.0f0, beta=0.0f0)
        a = Lava.LavaArray{Float32}(zeros(Float32, _HOT_FF))
        a .= (g ./ (1.0f0 .+ exp.(-g))) .* u
        _HOT_INF._qgemv_expert!(y, a, layer.pd, slot; alpha=alpha, beta=0.0f0)
        return Array(y)
    end

    # Runs f with a fresh pool budget of mib MiB and the switch on, then drops every pool.
    function _hot_with(f, mib::Int)
        _HOT_EXT.release_lava_hot_experts!()
        # A model loaded by an earlier test file leaves its layer count behind.
        nl = _HOT_EXT._LHOT_NLAYERS[]
        _HOT_EXT._LHOT_NLAYERS[] = 0
        try
            withenv("GESSO_TUNE" => "lava_hot_experts=1,hot_mib=$mib") do
                f()
            end
        finally
            _HOT_EXT.release_lava_hot_experts!()
            _HOT_EXT._LHOT_NLAYERS[] = nl
        end
    end

    # The residency policy as the module states it, with the pool's slot order:
    # free slots fill lowest first, and a tie for the coldest resident goes to the
    # lower slot. Keeping slot order here makes the victim choice reproducible; a
    # Set would leave it to hash order.
    mutable struct _HotModel
        slots::Vector{Int}
        score::Vector{Float64}
        seen::Vector{Int}
        t::Int
        fills::Int
        evictions::Int
    end

    _HotModel(n::Int, nslots::Int) = _HotModel(zeros(Int, nslots), zeros(n), zeros(Int, n), 0, 0, 0)

    # Decayed pick counts, a margin of 1 before a swap, at most one eviction per
    # token, and two fills per token.
    function _hot_model_step!(m::_HotModel, picks)
        m.t += 1
        dec(e) = m.score[e] * 0.99^(m.t - m.seen[e])
        for e in picks
            m.score[e] = dec(e) + 1.0
            m.seen[e] = m.t
        end
        evicted = false
        for _ in 1:2
            best, bs = 0, -1.0
            for e in picks
                e in m.slots && continue
                v = dec(e)
                if v > bs
                    best, bs = e, v
                end
            end
            best == 0 && break
            slot = findfirst(==(0), m.slots)
            if slot === nothing
                evicted && break
                slot, vs = 0, Inf
                for s in eachindex(m.slots)
                    r = m.slots[s]
                    m.seen[r] == m.t && continue
                    v = dec(r)
                    if v < vs
                        slot, vs = s, v
                    end
                end
                (slot == 0 || vs + 1.0 >= bs) && break
                evicted = true
                m.evictions += 1
            end
            m.slots[slot] = best
            m.fills += 1
        end
        return m
    end

    rng = MersenneTwister(20261027)
    Wg = randn(rng, Float32, _HOT_NEXP, _HOT_FF, _HOT_H) .* 0.05f0
    Wu = randn(rng, Float32, _HOT_NEXP, _HOT_FF, _HOT_H) .* 0.05f0
    Wd = randn(rng, Float32, _HOT_NEXP, _HOT_H, _HOT_FF) .* 0.05f0
    gate = _hot_bank(Wg)
    up = _hot_bank(Wu)
    down = _hot_bank(Wd)
    R = _hot_router(_HOT_SCRIPT)

    @testset "zero-slot pool is the host route, bit for bit" begin
        _hot_with(0) do
            layer = _HOT_EXT._lhot_layer!(gate, up, down, 0)
            @test layer.nslots == 0
            for (f, _) in enumerate(_HOT_SCRIPT)
                xrow = _hot_onehot(f)
                # With no slots the hybrid and qwen4exp routes never call the pool.
                @test !_HOT_EXT._lhot_wants(xrow, gate, up, down, 0)
                y = _hot_decode(gate, up, down, R, xrow)
                @test y[1, :] == _hot_host_ref(gate, up, down, R, xrow)
            end
        end
    end

    @testset "unregistered slice takes the host route, bit for bit" begin
        _hot_with(4) do
            gate_u = _hot_bank(Wg)
            up_u = _hot_bank(Wu)
            down_u = _hot_bank(Wd)
            for f in 1:3
                xrow = _hot_onehot(f)
                y = _hot_decode(gate_u, up_u, down_u, R, xrow)
                @test y[1, :] == _hot_host_ref(gate_u, up_u, down_u, R, xrow)
            end
            # The fallback must not register the slice: that would fix its slot count.
            @test !haskey(_HOT_EXT._LHOT, gate_u)
        end
    end

    @testset "full pool matches the F64 reference" begin
        _hot_with(16) do
            layer = _HOT_EXT._lhot_layer!(gate, up, down, 0)
            @test layer.nslots == _HOT_NEXP
            for e in 1:_HOT_NEXP
                _HOT_EXT._lhot_fill!(layer, e, e)
                layer.slot_of[e] = e
                layer.expert_in[e] = e
            end
            layer.free = Int[]
            for (f, (p1, p2)) in enumerate(_HOT_SCRIPT)
                xrow = _hot_onehot(f)
                y = _hot_decode(gate, up, down, R, xrow)
                ord, w = _hot_route_ref(R, xrow)
                @test Set(ord) == Set((p1, p2))
                ref = _hot_ref(Wg, Wu, Wd, xrow, ord, w)
                @test maximum(abs, y[1, :] .- ref) <= _hot_tol(ref)
            end
            @test layer.hits == layer.picks == _HOT_NUSED * length(_HOT_SCRIPT)
            @test layer.fills == 0
        end
    end

    @testset "partial pool: hit, miss, eviction and fill, counts derived by hand" begin
        # Two slots for six experts. dec(e) = score * 0.99^(t - seen). A miss swaps
        # in only when it beats the coldest resident by more than the margin 1.0,
        # at most one swap per token, and free slots fill first.
        #   t1 {1,2}: 2 misses; both fill the free slots.
        #   t2 {5,6}: 2 misses; best 5 (1.00) against coldest 1 (0.99): 1.00 is not
        #             above 0.99 + 1.0, no swap.
        #   t3 {5,6}: 2 misses; best 5 (1.99) against coldest 1 (0.9801, tied with
        #             2, lowest slot wins): 1.99 > 0.9801 + 1.0, so 5 takes slot 1
        #             and 1 is evicted. 6 waits, one swap per token.
        #   t4 {5,6}: 5 is a hit (slot 1), 6 a miss; best 6 (2.9701) against coldest
        #             2 (0.9703): swap, 6 takes slot 2, 2 is evicted.
        #   t5 {5,6}: both hits.
        #   t6 {3,4}: 2 misses; coldest resident 5 or 6 (3.90) is far above 3 (1.00).
        #   t7-t9 {5,6}: both hits each token.
        # Cumulative totals: hits 9, misses 9, fills 4, evictions 2.
        cum_hits = [0, 0, 0, 1, 3, 3, 5, 7, 9]
        cum_misses = [2, 4, 6, 7, 7, 9, 9, 9, 9]
        cum_fills = [2, 2, 3, 4, 4, 4, 4, 4, 4]
        cum_evict = [0, 0, 1, 2, 2, 2, 2, 2, 2]
        _hot_with(4) do
            layer = _HOT_EXT._lhot_layer!(gate, up, down, 0)
            @test layer.nslots == 2
            model = _HotModel(_HOT_NEXP, 2)
            for (f, _) in enumerate(_HOT_SCRIPT)
                xrow = _hot_onehot(f)
                y = _hot_decode(gate, up, down, R, xrow)
                ord, w = _hot_route_ref(R, xrow)
                ref = _hot_ref(Wg, Wu, Wd, xrow, ord, w)
                @test maximum(abs, y[1, :] .- ref) <= _hot_tol(ref)
                _hot_model_step!(model, ord)
                @test Set(e for e in layer.expert_in if e > 0) == Set(e for e in model.slots if e > 0)
                @test layer.hits == cum_hits[f]
                @test layer.picks - layer.hits == cum_misses[f]
                @test layer.fills == cum_fills[f]
                @test layer.evictions == cum_evict[f]
            end
            @test model.fills == layer.fills
            @test model.evictions == layer.evictions
            @test Set(e for e in layer.expert_in if e > 0) == Set((5, 6))

            # Every resident slot holds its expert's bytes exactly.
            for (s, e) in enumerate(layer.expert_in)
                e == 0 && continue
                for (pool, bank) in ((layer.pg, gate), (layer.pu, up), (layer.pd, down))
                    b = bank.bytes_per_expert
                    off = _HOT_INF._quant_expert_off0(bank, e)
                    host = bank.data[(off + 1):(off + b)]
                    dev = Array(pool.data)[((s - 1) * b + 1):(s * b)]
                    @test dev == host
                end
            end
        end
    end

    @testset "negative controls exceed the tolerance" begin
        _hot_with(16) do
            layer = _HOT_EXT._lhot_layer!(gate, up, down, 0)
            for e in 1:_HOT_NEXP
                _HOT_EXT._lhot_fill!(layer, e, e)
            end
            e = 3
            xrow = _hot_onehot(1)
            ref = _hot_expert_ref(Wg, Wu, Wd, e, xrow)
            w = 0.37f0

            good = _hot_expert_dev(layer, e, xrow; alpha=w)
            @test maximum(abs, good .- w .* ref) <= _hot_tol(w .* ref)

            wrong = _hot_expert_dev(layer, e + 1, xrow; alpha=w)
            @test maximum(abs, wrong .- w .* ref) > _hot_tol(w .* ref)

            doubled = _hot_expert_dev(layer, e, xrow; alpha=w * w)
            @test maximum(abs, doubled .- w .* ref) > _hot_tol(w .* ref)
        end
    end
    @testset "free bytes count only the heap device arrays come from" begin
        # The rows the RTX 5060 driver reports: heap 0 holds every device array,
        # heap 2 is the small host-visible BAR window, heap 1 is system memory.
        h0 = (heap=0, device_local=true, size=8546942976, budget=7425753088, usage=10616832)
        h1 = (heap=1, device_local=false, size=33554432000, budget=30000000000, usage=0)
        h2 = (heap=2, device_local=true, size=257949696, budget=238092288, usage=19857408)
        free0 = h0.budget - h0.usage
        @test _HOT_EXT._lava_free_from_heaps([h0, h1, h2]) == free0
        @test _HOT_EXT._lava_free_from_heaps([h2, h1, h0]) == free0
        # Negative control: the sum over device-local heaps overstates it by heap 2.
        summed = sum(r.budget - r.usage for r in (h0, h2))
        @test summed - free0 == h2.budget - h2.usage > 200 * 2^20
        @test _HOT_EXT._lava_free_from_heaps([h0, h1, h2]) != summed
        # No budget reported, or none device-local: unknown, not zero.
        @test _HOT_EXT._lava_free_from_heaps([merge(h0, (; budget=0)), h1]) === nothing
        @test _HOT_EXT._lava_free_from_heaps([h1]) === nothing
        @test _HOT_EXT._lava_free_from_heaps([merge(h0, (; usage=h0.budget + 1))]) == 0
    end

    @testset "registered layers split the budget evenly" begin
        # Three expert layers and a budget of two slots each, plus half a slot.
        # Before the count was taken at load, the first layer seen took every
        # expert and the other two got nothing.
        banks = [(_hot_bank(Wg), _hot_bank(Wu), _hot_bank(Wd)) for _ in 1:3]
        blocks = Any[(wexp_gate=(storage=g,), wexp_up=(storage=u,), wexp_down=(storage=d,)) for (g, u, d) in banks]
        push!(blocks, (wq=(storage=zeros(Float32, 2, 2),),))
        bpe = sum(b.bytes_per_expert for b in banks[1])
        _hot_with(0) do
            @test _HOT_EXT._lhot_register!(blocks) == 3
            _HOT_EXT._LHOT_BUDGET[] = _HOT_EXT._LHOT_LEFT[] = 6 * bpe + div(bpe, 2)
            for (g, u, d) in banks
                @test _HOT_EXT._lhot_layer!(g, u, d, 0).nslots == 2
            end

            # The negative control: the same budget with no count is greedy.
            _HOT_EXT.release_lava_hot_experts!()
            _HOT_EXT._LHOT_NLAYERS[] = 0
            _HOT_EXT._LHOT_BUDGET[] = _HOT_EXT._LHOT_LEFT[] = 6 * bpe + div(bpe, 2)
            @test [_HOT_EXT._lhot_layer!(g, u, d, 0).nslots for (g, u, d) in banks] == [_HOT_NEXP, 0, 0]

            # A new load drops the old pools.
            @test !isempty(_HOT_EXT._LHOT)
            _HOT_EXT._lhot_register!(blocks[1:2])
            @test isempty(_HOT_EXT._LHOT)
            @test _HOT_EXT._LHOT_NLAYERS[] == 2
        end
    end

    @testset "a prefill pass frees the pool and decode restores the hottest experts" begin
        lava = Gesso.LavaBackend()
        _hot_with(4) do
            layer = _HOT_EXT._lhot_layer!(gate, up, down, 0)
            for f in 1:5
                _hot_decode(gate, up, down, R, _hot_onehot(f))
            end
            @test Set(layer.expert_in) == Set((5, 6))
            score = copy(layer.score)

            # A one-row pass is a decode token's shape and keeps the pool.
            _HOT_INF._backend_prefill_pass!(lava, 1)
            @test layer.live && layer.nslots == 2 && layer.pg !== nothing

            _HOT_INF._backend_prefill_pass!(lava, 8)
            @test !layer.live
            @test layer.nslots == 0
            @test layer.pg === nothing && layer.pu === nothing && layer.pd === nothing
            @test all(==(0), layer.slot_of)
            @test _HOT_EXT._LHOT_BUDGET[] == -1
            @test layer.score == score
            @test !_HOT_EXT._lhot_suspend!()

            # The next decode token gets a pool back, holding 5 and 6 byte for byte.
            @test _HOT_EXT._lhot_wants(_hot_onehot(7), gate, up, down, 0)
            @test layer.live && layer.nslots == 2
            @test layer.restores == 1
            @test Set(layer.expert_in) == Set((5, 6))
            for (s, e) in enumerate(layer.expert_in)
                @test layer.slot_of[e] == s
                for (pool, bank) in ((layer.pg, gate), (layer.pu, up), (layer.pd, down))
                    b = bank.bytes_per_expert
                    off = _HOT_INF._quant_expert_off0(bank, e)
                    @test Array(pool.data)[((s - 1) * b + 1):(s * b)] == bank.data[(off + 1):(off + b)]
                end
            end

            @test isempty(layer.free)

            # A run longer than one stage chunk goes up in pieces, each to its own slots.
            pool = _HOT_EXT._lhot_pool(up, 3)
            es = [4, 1, 6]
            _HOT_EXT._lhot_upload_run!(pool, up, es; per=2)
            b = up.bytes_per_expert
            got = Array(pool.data)
            for (s, e) in enumerate(es)
                off = _HOT_INF._quant_expert_off0(up, e)
                @test got[((s - 1) * b + 1):(s * b)] == up.data[(off + 1):(off + b)]
            end

            # Both picks hit at once, with no fill, and the output holds.
            hits, fills = layer.hits, layer.fills
            xrow = _hot_onehot(7)
            y = _hot_decode(gate, up, down, R, xrow)
            ord, w = _hot_route_ref(R, xrow)
            ref = _hot_ref(Wg, Wu, Wd, xrow, ord, w)
            @test maximum(abs, y[1, :] .- ref) <= _hot_tol(ref)
            @test layer.hits == hits + 2
            @test layer.fills == fills
        end
    end

    # Ten hits per token go to the device in a batch of eight and a batch of two,
    # so the second batch accumulates onto the first. Experts sit in a permuted
    # slot order, so reading slot j for hit j would show; swapping two slot
    # entries without moving their bytes must then break the match.
    @testset "batched hits: ten experts per token across two batches" begin
        nexp, nused = 12, 10
        rngb = MersenneTwister(20261028)
        Bg = randn(rngb, Float32, nexp, _HOT_FF, _HOT_H) .* 0.05f0
        Bu = randn(rngb, Float32, nexp, _HOT_FF, _HOT_H) .* 0.05f0
        Bd = randn(rngb, Float32, nexp, _HOT_H, _HOT_FF) .* 0.05f0
        bgate, bup, bdown = _hot_bank(Bg), _hot_bank(Bu), _hot_bank(Bd)
        BR = randn(rngb, Float32, nexp, _HOT_H)
        perm = [7, 3, 11, 1, 9, 5, 12, 2, 8, 4, 10, 6]
        _hot_with(24) do
            layer = _HOT_EXT._lhot_layer!(bgate, bup, bdown, 0)
            @test layer.nslots == nexp
            for e in 1:nexp
                _HOT_EXT._lhot_fill!(layer, perm[e], e)
                layer.slot_of[e] = perm[e]
                layer.expert_in[perm[e]] = e
            end
            layer.free = Int[]
            decode(xrow) = begin
                x = Lava.LavaArray{Float32}(xrow)
                y = Lava.LavaArray{Float32}(zeros(Float32, 1, _HOT_H))
                _HOT_EXT._lhot_moe_decode!(y, x, xrow, BR, bgate, bup, bdown, nused)
                Array(y)[1, :]
            end
            function ref(xrow)
                l = Float64.(BR) * Float64.(vec(xrow))
                p = exp.(l .- maximum(l))
                p ./= sum(p)
                ord = sortperm(p; rev=true)[1:nused]
                w = p[ord] ./ sum(p[ord])
                y = zeros(Float64, _HOT_H)
                x = Float64.(vec(xrow))
                for (k, e) in enumerate(ord)
                    g = Float64.(Bg[e, :, :]) * x
                    u = Float64.(Bu[e, :, :]) * x
                    y .+= w[k] .* (Float64.(Bd[e, :, :]) * (_hot_silu(g) .* u))
                end
                return y, ord
            end
            for t in 1:3
                xrow = randn(rngb, Float32, 1, _HOT_H) .* 0.1f0
                y = decode(xrow)
                r, _ = ref(xrow)
                @test maximum(abs, y .- r) <= _hot_tol(r)
            end
            @test layer.hits == layer.picks == 3 * nused
            @test layer.fills == 0

            xrow = randn(rngb, Float32, 1, _HOT_H) .* 0.1f0
            r, ord = ref(xrow)
            a, b = ord[1], ord[9]
            layer.slot_of[a], layer.slot_of[b] = layer.slot_of[b], layer.slot_of[a]
            @test maximum(abs, decode(xrow) .- r) > _hot_tol(r)
        end
    end

    @testset "windowed pool: mixed hits and misses across T = 1, 2, 8, 12" begin
        rngw = MersenneTwister(20261208)
        _hot_with(6) do
            layer = _HOT_EXT._lhot_layer!(gate, up, down, 0)
            @test layer.nslots == 4
            for s in 1:4
                _HOT_EXT._lhot_fill!(layer, s, s)
                layer.slot_of[s] = s
                layer.expert_in[s] = s
            end
            layer.free = Int[]
            for T in (1, 2, 8, 12)
                xh = randn(rngw, Float32, T, _HOT_H) .* 0.1f0
                x = Lava.LavaArray{Float32}(xh)
                hg = Lava.LavaArray{Float32}(zeros(Float32, T, _HOT_H))
                mg = Lava.LavaArray{Float32}(zeros(Float32, T, _HOT_H))
                hh, hm = _HOT_EXT._lhot_moe_window!(hg, mg, x, xh, R, gate, up, down, _HOT_NUSED)
                Lava.KernelAbstractions.synchronize(_HOT_EXT.KALava())
                got = (hh ? Array(hg) : zeros(Float32, T, _HOT_H)) .+ (hm ? Array(mg) : zeros(Float32, T, _HOT_H))
                ref = zeros(Float32, T, _HOT_H)
                _HOT_INF._q4x_moe!(ref, xh, R, gate, up, down, _HOT_NUSED)
                @test maximum(abs, Float64.(got) .- Float64.(ref)) <= _hot_tol(Float64.(ref))
            end

            # Negative control: corrupting resident slot mapping breaks windowed output.
            xh = randn(rngw, Float32, 4, _HOT_H) .* 0.1f0
            ref = zeros(Float32, 4, _HOT_H)
            _HOT_INF._q4x_moe!(ref, xh, R, gate, up, down, _HOT_NUSED)
            layer.slot_of[1], layer.slot_of[2] = layer.slot_of[2], layer.slot_of[1]
            x = Lava.LavaArray{Float32}(xh)
            hg = Lava.LavaArray{Float32}(zeros(Float32, 4, _HOT_H))
            mg = Lava.LavaArray{Float32}(zeros(Float32, 4, _HOT_H))
            hh, hm = _HOT_EXT._lhot_moe_window!(hg, mg, x, xh, R, gate, up, down, _HOT_NUSED)
            Lava.KernelAbstractions.synchronize(_HOT_EXT.KALava())
            bad = (hh ? Array(hg) : zeros(Float32, 4, _HOT_H)) .+ (hm ? Array(mg) : zeros(Float32, 4, _HOT_H))
            @test maximum(abs, Float64.(bad) .- Float64.(ref)) > _hot_tol(Float64.(ref))
        end
    end

    @testset "windowed IQ1_M + IQ4_XS quantized banks vs dequantized F32 reference" begin
        rngq = MersenneTwister(20261209)
        hq, ffq, nexp_q, nused_q = 512, 256, 4, 2
        bpe_g = div(hq, 256) * ffq * 56
        bpe_d = div(ffq, 256) * hq * 136
        g_raw = rand(rngq, UInt8, nexp_q * bpe_g)
        u_raw = rand(rngq, UInt8, nexp_q * bpe_g)
        d_raw = rand(rngq, UInt8, nexp_q * bpe_d)
        for e in 1:nexp_q, r in 1:ffq, b in 0:(div(hq, 256)-1)
            _HOT_INF._iq1m_write_scale!(g_raw, ((e - 1) * ffq + (r - 1)) * div(hq, 256) * 56 + b * 56, 0.04f0)
            _HOT_INF._iq1m_write_scale!(u_raw, ((e - 1) * ffq + (r - 1)) * div(hq, 256) * 56 + b * 56, 0.04f0)
        end
        for e in 1:nexp_q, r in 1:hq
            off = ((e - 1) * hq + (r - 1)) * 136
            d_raw[(off+1):(off+2)] .= reinterpret(UInt8, [Float16(0.02f0)])
        end
        qgate = _HOT_INF.GgufQuantSlice(g_raw, 0, _HOT_INF.GGML_TYPE_IQ1_M, nexp_q, hq, ffq, bpe_g, Int64(256))
        qup = _HOT_INF.GgufQuantSlice(u_raw, 0, _HOT_INF.GGML_TYPE_IQ1_M, nexp_q, hq, ffq, bpe_g, Int64(256))
        qdown = _HOT_INF.GgufQuantSlice(d_raw, 0, _HOT_INF.GGML_TYPE_IQ4_XS, nexp_q, ffq, hq, bpe_d, Int64(256))
        @test _HOT_EXT._lhot_eligible(qgate, qup, qdown)
        Rq = randn(rngq, Float32, nexp_q, hq)
        _hot_with(8) do
            layer = _HOT_EXT._lhot_layer!(qgate, qup, qdown, 0)
            @test layer.nslots == nexp_q
            for e in 1:nexp_q
                _HOT_EXT._lhot_fill!(layer, e, e)
                layer.slot_of[e] = e
                layer.expert_in[e] = e
            end
            layer.free = Int[]
            for T in (1, 2, 8)
                xh = randn(rngq, Float32, T, hq) .* 0.1f0
                x = Lava.LavaArray{Float32}(xh)
                hg = Lava.LavaArray{Float32}(zeros(Float32, T, hq))
                mg = Lava.LavaArray{Float32}(zeros(Float32, T, hq))
                hh, hm = _HOT_EXT._lhot_moe_window!(hg, mg, x, xh, Rq, qgate, qup, qdown, nused_q)
                Lava.KernelAbstractions.synchronize(_HOT_EXT.KALava())
                @test hh && !hm
                got = Array(hg)
                ref = zeros(Float64, T, hq)
                experts = Matrix{Int}(undef, nused_q, T)
                wts = Matrix{Float32}(undef, nused_q, T)
                logits = Vector{Float32}(undef, nexp_q)
                order = Vector{Int}(undef, nexp_q)
                for t in 1:T
                    _HOT_INF._moe_route_token!(experts, wts, t, xh, Rq, logits, order, nused_q) || continue
                    xt = Float64.(xh[t, :])
                    for k in 1:nused_q
                        e = experts[k, t]
                        Wg = Float64.(_HOT_INF._gguf_dequant_expert_uncached(qgate, e))
                        Wu = Float64.(_HOT_INF._gguf_dequant_expert_uncached(qup, e))
                        Wd = Float64.(_HOT_INF._gguf_dequant_expert_uncached(qdown, e))
                        ref[t, :] .+= Float64(wts[k, t]) .* (Wd * ((Wg * xt ./ (1 .+ exp.(-(Wg * xt)))) .* (Wu * xt)))
                    end
                end
                @test maximum(abs, Float64.(got) .- ref) <= _hot_tol(ref)
            end
        end
    end

    @testset "windowed IQ4_XS both banks + Split-U down across T = 1, 4, 8, 12, 16" begin
        rng4 = MersenneTwister(20261210)
        hq, ffq, nexp_q, nused_q = 512, 256, 12, 4
        bpe_g = div(hq, 256) * ffq * 136
        bpe_d = div(ffq, 256) * hq * 136
        g_raw = rand(rng4, UInt8, nexp_q * bpe_g)
        u_raw = rand(rng4, UInt8, nexp_q * bpe_g)
        d_raw = rand(rng4, UInt8, nexp_q * bpe_d)
        for e in 1:nexp_q, r in 1:ffq, b in 0:(div(hq, 256)-1)
            off = ((e - 1) * ffq + (r - 1)) * div(hq, 256) * 136 + b * 136
            g_raw[(off+1):(off+2)] .= reinterpret(UInt8, [Float16(0.02f0)])
            u_raw[(off+1):(off+2)] .= reinterpret(UInt8, [Float16(0.02f0)])
        end
        for e in 1:nexp_q, r in 1:hq
            off = ((e - 1) * hq + (r - 1)) * 136
            d_raw[(off+1):(off+2)] .= reinterpret(UInt8, [Float16(0.02f0)])
        end
        qgate = _HOT_INF.GgufQuantSlice(g_raw, 0, _HOT_INF.GGML_TYPE_IQ4_XS, nexp_q, hq, ffq, bpe_g, Int64(256))
        qup = _HOT_INF.GgufQuantSlice(u_raw, 0, _HOT_INF.GGML_TYPE_IQ4_XS, nexp_q, hq, ffq, bpe_g, Int64(256))
        qdown = _HOT_INF.GgufQuantSlice(d_raw, 0, _HOT_INF.GGML_TYPE_IQ4_XS, nexp_q, ffq, hq, bpe_d, Int64(256))
        Rq = randn(rng4, Float32, nexp_q, hq) .* 0.5f0
        _hot_with(32) do
            layer = _HOT_EXT._lhot_layer!(qgate, qup, qdown, 0)
            @test layer.nslots == nexp_q
            for e in 1:nexp_q
                _HOT_EXT._lhot_fill!(layer, e, e)
                layer.slot_of[e] = e
                layer.expert_in[e] = e
            end
            layer.free = Int[]
            for T in (1, 4, 8, 12, 16)
                xh = randn(rng4, Float32, T, hq) .* 0.1f0
                x = Lava.LavaArray{Float32}(xh)
                hg = Lava.LavaArray{Float32}(zeros(Float32, T, hq))
                mg = Lava.LavaArray{Float32}(zeros(Float32, T, hq))
                hh, hm = _HOT_EXT._lhot_moe_window!(hg, mg, x, xh, Rq, qgate, qup, qdown, nused_q)
                Lava.KernelAbstractions.synchronize(_HOT_EXT.KALava())
                @test hh && !hm
                got = Array(hg)
                ref = zeros(Float64, T, hq)
                experts = Matrix{Int}(undef, nused_q, T)
                wts = Matrix{Float32}(undef, nused_q, T)
                logits = Vector{Float32}(undef, nexp_q)
                order = Vector{Int}(undef, nexp_q)
                for t in 1:T
                    _HOT_INF._moe_route_token!(experts, wts, t, xh, Rq, logits, order, nused_q) || continue
                    xt = Float64.(xh[t, :])
                    for k in 1:nused_q
                        e = experts[k, t]
                        Wg = Float64.(_HOT_INF._gguf_dequant_expert_uncached(qgate, e))
                        Wu = Float64.(_HOT_INF._gguf_dequant_expert_uncached(qup, e))
                        Wd = Float64.(_HOT_INF._gguf_dequant_expert_uncached(qdown, e))
                        ref[t, :] .+= Float64(wts[k, t]) .* (Wd * ((Wg * xt ./ (1 .+ exp.(-(Wg * xt)))) .* (Wu * xt)))
                    end
                end
                @test maximum(abs, Float64.(got) .- ref) <= _hot_tol(ref)
            end
        end
    end

    function _hot_rand_iq_bank(rng, ty::Int32, nexp::Int, ne0::Int, ne1::Int)
        bsz = _HOT_INF._iq_block_bytes(ty)
        nb = div(ne0, 256)
        bpe = nb * ne1 * bsz
        raw = rand(rng, UInt8, nexp * bpe)
        for blk in 0:(nexp*nb*ne1-1)
            if ty == _HOT_INF.GGML_TYPE_IQ1_M
                _HOT_INF._iq1m_write_scale!(raw, blk * bsz, 0.003f0)
            else
                bits = reinterpret(UInt16, Float16(0.002f0))
                raw[blk*bsz+1] = UInt8(bits & 0xff)
                raw[blk*bsz+2] = UInt8(bits >> 8)
            end
        end
        return _HOT_INF.GgufQuantSlice(raw, 0, ty, nexp, ne0, ne1, bpe, Int64(256))
    end

    @testset "windowed 6 Qwen4 IQ formats (T = 1, 4, 8) + GPU-hit vs CPU-miss F32 parity" begin
        rngiq = MersenneTwister(20261211)
        hq, ffq, nexp_q, nused_q = 512, 256, 6, 3
        iq_types = (
            ("IQ3_S", _HOT_INF.GGML_TYPE_IQ3_S),
            ("IQ2_S", _HOT_INF.GGML_TYPE_IQ2_S),
            ("IQ2_XXS", _HOT_INF.GGML_TYPE_IQ2_XXS),
            ("IQ2_XS", _HOT_INF.GGML_TYPE_IQ2_XS),
            ("IQ3_XXS", _HOT_INF.GGML_TYPE_IQ3_XXS),
            ("IQ1_M", _HOT_INF.GGML_TYPE_IQ1_M),
        )
        for (name, ty) in iq_types
            @testset "$name windowed T=1,4,8 & F32 parity" begin
                qgate = _hot_rand_iq_bank(rngiq, ty, nexp_q, hq, ffq)
                qup = _hot_rand_iq_bank(rngiq, ty, nexp_q, hq, ffq)
                qdown = _hot_rand_iq_bank(rngiq, ty, nexp_q, ffq, hq)
                @test _HOT_EXT._lhot_eligible(qgate, qup, qdown)
                Rq = randn(rngiq, Float32, nexp_q, hq) .* 0.4f0
                _hot_with(16) do
                    layer = _HOT_EXT._lhot_layer!(qgate, qup, qdown, 0)
                    @test layer.nslots == nexp_q
                    for e in 1:nexp_q
                        _HOT_EXT._lhot_fill!(layer, e, e)
                        layer.slot_of[e] = e
                        layer.expert_in[e] = e
                    end
                    layer.free = Int[]
                    # 1. All-hits GPU parity across T = 1, 4, 8 + GPU vs CPU F32 parity (< 1e-4).
                    for T in (1, 4, 8)
                        xh = randn(rngiq, Float32, T, hq) .* 0.1f0
                        x = Lava.LavaArray{Float32}(xh)
                        hg = Lava.LavaArray{Float32}(zeros(Float32, T, hq))
                        mg = Lava.LavaArray{Float32}(zeros(Float32, T, hq))
                        hh, hm = _HOT_EXT._lhot_moe_window!(hg, mg, x, xh, Rq, qgate, qup, qdown, nused_q)
                        Lava.KernelAbstractions.synchronize(_HOT_EXT.KALava())
                        @test hh && !hm
                        got_gpu = Array(hg)
                        got_cpu_f32 = zeros(Float32, T, hq)
                        _HOT_INF._q4x_moe_f32!(got_cpu_f32, xh, Rq, qgate, qup, qdown, nused_q)
                        @test maximum(abs, got_gpu .- got_cpu_f32) < 1.0e-4

                        ref = zeros(Float64, T, hq)
                        experts = Matrix{Int}(undef, nused_q, T)
                        wts = Matrix{Float32}(undef, nused_q, T)
                        logits = Vector{Float32}(undef, nexp_q)
                        order = Vector{Int}(undef, nexp_q)
                        for t in 1:T
                            _HOT_INF._moe_route_token!(experts, wts, t, xh, Rq, logits, order, nused_q) || continue
                            xt = Float64.(xh[t, :])
                            for k in 1:nused_q
                                e = experts[k, t]
                                Wg = Float64.(_HOT_INF._gguf_dequant_expert_uncached(qgate, e))
                                Wu = Float64.(_HOT_INF._gguf_dequant_expert_uncached(qup, e))
                                Wd = Float64.(_HOT_INF._gguf_dequant_expert_uncached(qdown, e))
                                ref[t, :] .+= Float64(wts[k, t]) .* (Wd * ((Wg * xt ./ (1 .+ exp.(-(Wg * xt)))) .* (Wu * xt)))
                            end
                        end
                        @test maximum(abs, Float64.(got_gpu) .- ref) <= _hot_tol(ref)
                    end

                    # 2. Mixed hits + CPU misses (F32 path) at T = 8 matches CPU F32 to < 1e-4.
                    layer.slot_of[5] = 0
                    layer.slot_of[6] = 0
                    layer.expert_in[5] = 0
                    layer.expert_in[6] = 0
                    xh8 = randn(rngiq, Float32, 8, hq) .* 0.1f0
                    x8 = Lava.LavaArray{Float32}(xh8)
                    hg8 = Lava.LavaArray{Float32}(zeros(Float32, 8, hq))
                    mg8 = Lava.LavaArray{Float32}(zeros(Float32, 8, hq))
                    hh8, hm8 = _HOT_EXT._lhot_moe_window!(hg8, mg8, x8, xh8, Rq, qgate, qup, qdown, nused_q)
                    Lava.KernelAbstractions.synchronize(_HOT_EXT.KALava())
                    got_mix = (hh8 ? Array(hg8) : zeros(Float32, 8, hq)) .+ (hm8 ? Array(mg8) : zeros(Float32, 8, hq))
                    got_cpu_f32_8 = zeros(Float32, 8, hq)
                    _HOT_INF._q4x_moe_f32!(got_cpu_f32_8, xh8, Rq, qgate, qup, qdown, nused_q)
                    @test maximum(abs, got_mix .- got_cpu_f32_8) < 1.0e-4

                    # 3. T=1 _lhot_moe_decode! all-hits u32 path matches CPU F32 to < 1e-4.
                    for e in 5:6
                        _HOT_EXT._lhot_fill!(layer, e, e)
                        layer.slot_of[e] = e
                        layer.expert_in[e] = e
                    end
                    x1h = randn(rngiq, Float32, 1, hq) .* 0.1f0
                    y1d = Lava.LavaArray{Float32}(zeros(Float32, 1, hq))
                    _HOT_EXT._lhot_moe_decode!(y1d, Lava.LavaArray{Float32}(x1h), x1h, Rq, qgate, qup, qdown, nused_q)
                    Lava.KernelAbstractions.synchronize(_HOT_EXT.KALava())
                    y1_ref = zeros(Float32, 1, hq)
                    _HOT_INF._q4x_moe_f32!(y1_ref, x1h, Rq, qgate, qup, qdown, nused_q)
                    @test maximum(abs, Array(y1d) .- y1_ref) < 1.0e-4
                end
            end
        end

        @testset "u32 dec4 & unpack8 decoders are 0x0 ULP bit-exact vs _lq_elem" begin
            tb = _HOT_EXT._lq_tables()
            kv_h = Float32.(_HOT_EXT._LQ_KVALUES_IQ4NL)
            g2_h = Array(tb.g2); g3_h = Array(tb.g3); ks_h = Array(tb.ks)
            for (kind, bsz) in (
                (_HOT_EXT._LQ_KIND_IQ4_XS, 136),
                (_HOT_EXT._LQ_KIND_IQ3_S, 110),
                (_HOT_EXT._LQ_KIND_IQ2_S, 82),
                (_HOT_EXT._LQ_KIND_IQ3_XXS, 98),
            )
                raw = rand(rngiq, UInt8, 4 * bsz)
                raw32 = reinterpret(UInt32, raw)
                for sb in 0:3
                    b = sb * bsz
                    for c in 0:63
                        w4 = _HOT_EXT._lq_dec4_spec(Val(kind), raw32, b, c, kv_h, g2_h, g3_h, ks_h)
                        for j in 0:3
                            r = _HOT_EXT._lq_elem(kind, raw, kv_h, g2_h, g3_h, ks_h, b, 4 * c + j)
                            @test reinterpret(UInt32, w4[j+1]) == reinterpret(UInt32, r)
                        end
                    end
                    if _HOT_EXT._lq_unpack8_eligible(kind)
                        for lane in 0:31
                            db, sg, gw0, gw1 = _HOT_EXT._lq_unpack8_spec(Val(kind), raw32, b, lane, g2_h, g3_h, ks_h)
                            u0 = _HOT_EXT._lq_grid_dec4(db, gw0, sg & UInt32(0x0f))
                            u1 = _HOT_EXT._lq_grid_dec4(db, gw1, (sg >> 4) & UInt32(0x0f))
                            for j in 0:3
                                r0 = _HOT_EXT._lq_elem(kind, raw, kv_h, g2_h, g3_h, ks_h, b, 8 * lane + j)
                                r1 = _HOT_EXT._lq_elem(kind, raw, kv_h, g2_h, g3_h, ks_h, b, 8 * lane + 4 + j)
                                @test reinterpret(UInt32, u0[j+1]) == reinterpret(UInt32, r0)
                                @test reinterpret(UInt32, u1[j+1]) == reinterpret(UInt32, r1)
                            end
                        end
                    end
                end
            end
        end

        @testset "_lhot_plan_window! skips dead tokens" begin
            qgate = _hot_rand_iq_bank(rngiq, _HOT_INF.GGML_TYPE_IQ3_S, nexp_q, hq, ffq)
            qup = _hot_rand_iq_bank(rngiq, _HOT_INF.GGML_TYPE_IQ3_S, nexp_q, hq, ffq)
            qdown = _hot_rand_iq_bank(rngiq, _HOT_INF.GGML_TYPE_IQ3_S, nexp_q, ffq, hq)
            _hot_with(8) do
                layer = _HOT_EXT._lhot_layer!(qgate, qup, qdown, 0)
                fill!(layer.slot_of, 0)
                fill!(layer.expert_in, 0)
                layer.free = collect(layer.nslots:-1:1)
                layer.experts = Matrix{Int}(undef, nused_q, 2)
                layer.experts[:, 1] .= [1, 2, 3]
                layer.experts[:, 2] .= [4, 5, 6]
                ws = _HOT_EXT._lhot_win_scratch(2, hq, nexp_q, layer.nslots, nused_q * 2)
                fill!(view(ws.slot_uid, 1:layer.nslots), 0)
                ws.live[1] = true
                ws.live[2] = false
                layer.score .= Float32[1, 1, 1, 100, 100, 100]
                layer.seen .= fill(layer.t, nexp_q)
                _HOT_EXT._lhot_plan_window!(layer, ws, 2, nused_q)
                @test layer.slot_of[4] == 0 && layer.slot_of[5] == 0 && layer.slot_of[6] == 0
                @test layer.slot_of[1] > 0 && layer.slot_of[2] > 0
            end
        end
    end
end
