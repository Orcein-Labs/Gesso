# Lava verify-window (PR-2): speculative multi-token window + non-mutating
# shadow GDN commit/replay + on_taps/on_rows on Vulkan (LavaBackend).
# Named skip without a usable Vulkan device.

using Test: AbstractTestSet, Broken, get_testset, record

if !isdefined(@__MODULE__, :_skip)
    function _skip(msg::AbstractString)
        ts = get_testset()
        ts isa AbstractTestSet && record(ts, Broken(:skipped, String(msg)))
        return true
    end
end

if !LAVA_LOADED || !VULKAN_OK
    _skip("no usable Vulkan device — Lava verify-window tests skipped (§LXXXI skip law)")
else
    function _lv_dev_state_diffs(A::GenerateState, B::GenerateState; atol::Float64=1.0e-4)
        diffs = String[]
        tol_for(ref) = atol * max(1.0, maximum(abs, ref; init=0.0))
        A.ids == B.ids || push!(diffs, "ids")
        ha = Float64.(Array(A.h.storage))
        hb = Float64.(Array(B.h.storage))
        maximum(abs, ha .- hb; init=0.0) <= tol_for(ha) || push!(diffs, "h")
        for bi in eachindex(A.gdn_rec)
            A.gdn_rec[bi] === nothing && continue
            ra = Float64.(Array(A.gdn_rec[bi]))
            rb = Float64.(Array(B.gdn_rec[bi]))
            maximum(abs, ra .- rb; init=0.0) <= tol_for(ra) || push!(diffs, "gdn_rec[$bi]")
            ca = Float64.(Array(A.gdn_conv[bi]))
            cb = Float64.(Array(B.gdn_conv[bi]))
            maximum(abs, ca .- cb; init=0.0) <= tol_for(ca) || push!(diffs, "gdn_conv[$bi]")
        end
        n = length(A.ids)
        for bi in eachindex(A.kc)
            size(A.kc[bi].storage, 1) >= n || continue
            kda = Gesso.Inference._kv_dense(A.kc[bi].storage, n)
            kdb = Gesso.Inference._kv_dense(B.kc[bi].storage, n)
            vda = Gesso.Inference._kv_dense(A.vc[bi].storage, n)
            vdb = Gesso.Inference._kv_dense(B.vc[bi].storage, n)
            is_dense = (kda === A.kc[bi].storage)
            kv_tol(ref) = is_dense ? tol_for(ref) : max(tol_for(ref), 0.01 * max(1.0, maximum(abs, ref; init=0.0)))
            ka = Float64.(Array(kda))[1:n, :, :]
            kb = Float64.(Array(kdb))[1:n, :, :]
            va = Float64.(Array(vda))[1:n, :, :]
            vb = Float64.(Array(vdb))[1:n, :, :]
            if !is_dense
                Gesso.Inference._release_storage!(kda)
                Gesso.Inference._release_storage!(kdb)
                Gesso.Inference._release_storage!(vda)
                Gesso.Inference._release_storage!(vdb)
            end
            maximum(abs, ka .- kb; init=0.0) <= kv_tol(ka) || push!(diffs, "kc[$bi]")
            maximum(abs, va .- vb; init=0.0) <= kv_tol(va) || push!(diffs, "vc[$bi]")
        end
        return diffs
    end

    function _lv_check(
        bk,
        ts_dev;
        prompt::Vector{Int}=Int[1, 3, 4, 5],
        max_new::Int=12,
        eos=(),
        max_draft::Int=8,
        draft=nothing,
        atol::Float64=1.0e-4,
    )
        plen = length(prompt)
        vocab = size(ts_dev.embedding.storage, 1)
        base = GenerateState(64)
        win = GenerateState(64)
        try
            G = reference_generate(
                ts_dev.model,
                ts_dev,
                prompt;
                backend=bk,
                max_new_tokens=max_new,
                eos_ids=eos,
                state=base,
            )
            src = nothing
            if draft !== nothing
                long = reference_generate(
                    ts_dev.model,
                    ts_dev,
                    prompt;
                    backend=bk,
                    max_new_tokens=max_new + 4,
                    eos_ids=eos,
                )
                src = _vw_draft(long[(plen+1):end], plen, vocab; draft...)
            end
            info = Ref{Any}(nothing)
            W = reference_generate(
                ts_dev.model,
                ts_dev,
                prompt;
                backend=bk,
                max_new_tokens=max_new,
                eos_ids=eos,
                state=win,
                draft=src,
                max_draft,
                info,
            )
            diffs = _lv_dev_state_diffs(base, win; atol)
            cold = reference_generate(ts_dev.model, ts_dev, W; backend=bk, max_new_tokens=2)
            nextW = reference_generate(
                ts_dev.model,
                ts_dev,
                W;
                backend=bk,
                max_new_tokens=2,
                state=win,
            )
            @test win.win_scratch !== nothing
            return (; G, W, diffs, cold, nextW, info=info[], src)
        finally
            close(base)
            close(win)
            @test win.win_scratch === nothing
        end
    end

    function _lv_assert(r)
        @test r.W == r.G
        @test isempty(r.diffs)
        @test r.nextW == r.cold
        s = r.info.speculation
        @test s.windows == length(r.src.log)
        @test s.drafted == sum(t -> t[1], r.src.log; init=0)
        @test s.accepted == sum(t -> t[2], r.src.log; init=0)
        return s
    end

    _lv_bk = Gesso.LavaBackend()
    _lv_dense_host = _vw_f32(toy2_tensors())
    _lv_dense_dev = Gesso.to_device(_lv_bk, _lv_dense_host)
    _lv_hybrid_host = _vw_hybrid_f32()
    _lv_hybrid_dev = Gesso.to_device(_lv_bk, _lv_hybrid_host)

    @testset "Lava verify window: dense" begin
        for k in (1, 3, 7)
            r = _lv_check(_lv_bk, _lv_dense_dev; max_new=12, max_draft=k, draft=NamedTuple())
            s = _lv_assert(r)
            @test s.windows >= 1
            @test s.drafted == s.accepted
        end
        for j in (1, 3, 5)
            r = _lv_check(_lv_bk, _lv_dense_dev; max_new=12, max_draft=7, draft=(; wrong=j))
            s = _lv_assert(r)
            @test s.windows >= 1
            @test s.accepted < s.drafted
        end
        r_allwrong = _lv_check(
            _lv_bk,
            _lv_dense_dev;
            max_new=10,
            max_draft=4,
            draft=(; allwrong=true),
        )
        s_aw = _lv_assert(r_allwrong)
        @test s_aw.accepted == 0
    end

    @testset "Lava verify window: hybrid GDN + shadow replay" begin
        for k in (1, 3, 7)
            r = _lv_check(_lv_bk, _lv_hybrid_dev; max_new=12, max_draft=k, draft=NamedTuple())
            s = _lv_assert(r)
            @test s.windows >= 1
            @test s.drafted == s.accepted
        end
        for j in 1:5
            r = _lv_check(_lv_bk, _lv_hybrid_dev; max_new=12, max_draft=6, draft=(; wrong=j))
            s = _lv_assert(r)
            @test s.windows >= 1
            @test s.accepted < s.drafted
        end
        r_allwrong = _lv_check(
            _lv_bk,
            _lv_hybrid_dev;
            max_new=10,
            max_draft=4,
            draft=(; allwrong=true),
        )
        s_aw = _lv_assert(r_allwrong)
        @test s_aw.accepted == 0
    end

    @testset "Lava verify window: red control, skipped GDN replay" begin
        r = try
            Gesso.Inference._VERIFY_WINDOW_SKIP_REPLAY[] = true
            _lv_check(_lv_bk, _lv_hybrid_dev; max_new=12, max_draft=3, draft=(; wrong=2))
        finally
            Gesso.Inference._VERIFY_WINDOW_SKIP_REPLAY[] = false
        end
        @test !isempty(r.diffs)
    end

    @testset "Lava verify window: on_taps + on_rows parity vs CPU" begin
        prompt = Int[1, 3, 4, 5]
        taps = Int[0, 1, 2]
        cpu_taps = Matrix{Float32}[]
        cpu_rows = Matrix{Float32}[]
        dev_taps = Matrix{Float32}[]
        dev_rows = Matrix{Float32}[]

        ids_cpu = reference_generate(
            _lv_hybrid_host.model,
            _lv_hybrid_host,
            prompt;
            max_new_tokens=6,
            taps,
            on_taps=(_, X) -> push!(cpu_taps, copy(X)),
            on_rows=(_, X) -> push!(cpu_rows, copy(X)),
        )
        st_dev = GenerateState(64)
        try
            ids_dev = reference_generate(
                _lv_hybrid_dev.model,
                _lv_hybrid_dev,
                prompt;
                backend=_lv_bk,
                max_new_tokens=6,
                state=st_dev,
                taps,
                on_taps=(_, X) -> push!(dev_taps, copy(X)),
                on_rows=(_, X) -> push!(dev_rows, copy(X)),
            )
            @test ids_dev == ids_cpu
        finally
            close(st_dev)
        end

        X_cpu = reduce(vcat, cpu_taps)
        X_dev = reduce(vcat, dev_taps)
        R_cpu = reduce(vcat, cpu_rows)
        R_dev = reduce(vcat, dev_rows)
        @test size(X_dev) == size(X_cpu)
        @test size(R_dev) == size(R_cpu)
        @test maximum(abs, Float64.(X_dev) .- Float64.(X_cpu); init=0.0) <= 1.0e-4
        @test maximum(abs, Float64.(R_dev) .- Float64.(R_cpu); init=0.0) <= 1.0e-4

        # Speculative round with on_taps on LavaBackend
        spec_taps = Matrix{Float32}[]
        st_spec = GenerateState(64)
        vocab = size(_lv_hybrid_dev.embedding.storage, 1)
        src = _vw_draft(ids_cpu[(length(prompt)+1):end], length(prompt), vocab; wrong=2)
        try
            ids_spec = reference_generate(
                _lv_hybrid_dev.model,
                _lv_hybrid_dev,
                prompt;
                backend=_lv_bk,
                max_new_tokens=6,
                state=st_spec,
                draft=src,
                max_draft=4,
                taps,
                on_taps=(_, X) -> push!(spec_taps, copy(X)),
            )
            @test ids_spec == ids_cpu
        finally
            close(st_spec)
        end
        X_spec = reduce(vcat, spec_taps)
        @test size(X_spec) == size(X_cpu)
        @test maximum(abs, Float64.(X_spec) .- Float64.(X_cpu); init=0.0) <= 1.0e-4
    end

    @testset "Lava verify window: live Qwen3.5 GGUF parity (env-gated)" begin
        gguf = get(ENV, "GESSO_QWEN35_GGUF", "")
        if isempty(gguf) || !isfile(gguf)
            _skip("GESSO_QWEN35_GGUF unset or missing — skipping live GGUF Lava verify-window parity")
        else
            m, ts_cpu, spec = Gesso.load_gguf(gguf)
            ts_dev = Gesso.to_device(_lv_bk, ts_cpu)
            eps = spec.rms_norm_eps
            prompt = Int[9419]
            max_new = 12
            ids_cpu = reference_generate(m, ts_cpu, prompt; max_new_tokens=max_new, eps)
            st_plain = GenerateState(128)
            st_spec = GenerateState(128)
            try
                ids_plain = reference_generate(
                    m,
                    ts_dev,
                    prompt;
                    backend=_lv_bk,
                    max_new_tokens=max_new,
                    eps,
                    state=st_plain,
                )
                @test ids_plain == ids_cpu

                vocab = size(ts_dev.embedding.storage, 1)
                plen = length(prompt)
                src = _vw_draft(ids_cpu[(plen+1):end], plen, vocab; wrong=4)
                info = Ref{Any}(nothing)
                taps = Int[0, 4, 24]
                spec_taps = Matrix{Float32}[]
                ids_spec = reference_generate(
                    m,
                    ts_dev,
                    prompt;
                    backend=_lv_bk,
                    max_new_tokens=max_new,
                    eps,
                    state=st_spec,
                    draft=src,
                    max_draft=6,
                    info,
                    taps,
                    on_taps=(_, X) -> push!(spec_taps, copy(X)),
                )
                @test ids_spec == ids_cpu
                @test info[].speculation.windows >= 1
                @test !isempty(spec_taps)
                @test isempty(_lv_dev_state_diffs(st_plain, st_spec; atol=1.0e-3))
            finally
                close(st_plain)
                close(st_spec)
            end
        end
    end
end
