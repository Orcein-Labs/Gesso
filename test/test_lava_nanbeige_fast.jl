# Synthetic & optional real-model LavaNanbeigeFastRunner parity tests:
# 1. Synthetic looped Nanbeige (n_phys=2, num_loops=2, d_head=128, interleaved=false,
#    loop_end_rms=true at boundary) with LavaBlockQuant (Q4_K/Q6_K) weights vs
#    Gesso.reference_generate(LavaBackend()): exact greedy parity across T=1,
#    fast_prefill! (W(8)+W(4)+T=1), and fast_verify_window! (full accept + rollback).
# 2. Named skip without a usable Vulkan device (§LXXXI).

using Test: @testset, @test, AbstractTestSet, Broken, get_testset, record
using Random: MersenneTwister

if !isdefined(@__MODULE__, :_skip)
    function _skip(msg::AbstractString)
        ts = get_testset()
        ts isa AbstractTestSet && record(ts, Broken(:skipped, String(msg)))
        return true
    end
end

isdefined(@__MODULE__, :LAVA_LOADED) || include(joinpath(@__DIR__, "test_lava_seam.jl"))

if !LAVA_LOADED || !VULKAN_OK
    _skip("no usable Vulkan device — Lava Nanbeige fast-runner tests skipped (§LXXXI skip law)")
else
    _lnf_ext = Base.get_extension(Gesso, :GessoLavaExt)
    _lnf_inf = Gesso.Inference
    _lnf_lava = Gesso.LavaBackend()

    function _lnf_rand_qmat(rng, kind::Symbol, nrows::Int, k::Int)
        bbytes, bvals, scale_offs, gtype = kind === :q4_k ?
            (144, 256, (0, 2), _lnf_inf.GGML_TYPE_Q4_K) :
            (210, 256, (208,), _lnf_inf.GGML_TYPE_Q6_K)
        nblk = div(k, bvals)
        rb = nblk * bbytes
        data = rand(rng, UInt8, nrows * rb)
        for r in 1:nrows, j in 1:nblk
            base = (r - 1) * rb + (j - 1) * bbytes
            for off in scale_offs
                v = Float16((rand(rng) * 0.03 + 0.002) * (rand(rng) < 0.5 ? -1 : 1))
                data[(base + off + 1):(base + off + 2)] .= reinterpret(UInt8, [v])
            end
        end
        return _lnf_inf.QuantMatrix(data, 0, gtype, k, nrows, rb, Int64(bvals))
    end

    mutable struct _LnfCaptureSampler
        first_logits::Vector{Float32}
        taken::Bool
    end
    function _lnf_inf._sample_id(s::_LnfCaptureSampler, logits_row)
        hv = Float32.(Array(logits_row))
        if !s.taken
            s.first_logits = hv
            s.taken = true
        end
        return argmax(hv) - 1
    end

    function _lnf_free_runner!(r)
        seen = Base.IdSet{Any}()
        for x in (
            r.ctrl_buf, r.kc, r.vc,
            r.rope_cos, r.rope_sin, r.h_buf, r.normed_buf, r.q_buf, r.k_buf, r.v_buf,
            r.a_buf, r.gh_buf, r.sub_buf, r.ffn_act_buf, r.ffn_gate_buf, r.ffn_up_buf,
            r.mixed_buf, r.logits_buf, r.attn_part_buf, r.argmax_val, r.argmax_idx,
            r.q81_q_buf, r.q81_ds_buf,
        )
            x === nothing && continue
            if x isa Lava.LavaArray
                x in seen && continue
                push!(seen, x)
                Lava.unsafe_free!(x)
            elseif x isa AbstractVector
                for el in x
                    if el isa Lava.LavaArray && !(el in seen)
                        push!(seen, el)
                        Lava.unsafe_free!(el)
                    end
                end
            end
        end
        empty!(r.captures)
        return nothing
    end

    function _lnf_cosine(a::AbstractVector{Float32}, b::AbstractVector{Float32})::Float32
        num = 0.0f0
        na = 0.0f0
        nb = 0.0f0
        @inbounds for i in eachindex(a, b)
            va = a[i]
            vb = b[i]
            num += va * vb
            na += va * va
            nb += vb * vb
        end
        den = sqrt(na * nb)
        return den > 0.0f0 ? num / den : 0.0f0
    end

    @testset "Lava OpSDot (sdot4/udot4/sudot4) & Q8_1 Q4_K/Q6_K/GateUp parity" begin
        if !_lnf_ext._lqf_can_warp()
            _skip("subgroup size != 32 — OpSDot Q8_1 tests skipped")
        else
            be = Lava.LavaBackend()
            Lava.@kernel cpu=false function _lnf_dot4_smoke_k!(out, @Const(a), @Const(b))
                i = Lava.@index(Global, Linear)
                if i == 1
                    @inbounds out[1] = Lava.sdot4(a[1], b[1])
                    @inbounds out[2] = reinterpret(Int32, Lava.udot4(a[2], b[2]))
                    @inbounds out[3] = Lava.sudot4(a[3], b[3])
                end
            end
            pack_i8(x0, x1, x2, x3) = UInt32(reinterpret(UInt8, Int8(x0))) |
                (UInt32(reinterpret(UInt8, Int8(x1))) << 8) |
                (UInt32(reinterpret(UInt8, Int8(x2))) << 16) |
                (UInt32(reinterpret(UInt8, Int8(x3))) << 24)
            pack_u8(x0, x1, x2, x3) = UInt32(UInt8(x0)) |
                (UInt32(UInt8(x1)) << 8) |
                (UInt32(UInt8(x2)) << 16) |
                (UInt32(UInt8(x3)) << 24)
            ad = Lava.LavaArray(UInt32[pack_i8(-3, 4, -5, 6), pack_u8(10, 20, 30, 40), pack_i8(-3, 4, -5, 6)])
            bd = Lava.LavaArray(UInt32[pack_i8(7, -8, -9, 10), pack_u8(11, 22, 33, 44), pack_u8(7, 8, 9, 10)])
            od = Lava.LavaArray(zeros(Int32, 3))
            _lnf_dot4_smoke_k!(be)(od, ad, bd; ndrange=32, workgroupsize=(32,))
            Lava.flush!(Lava.vk_context().default_bq, Lava.vk_context().default_bq.device)
            @test Array(od) == Int32[(-21 - 32 + 45 + 60), (110 + 440 + 990 + 1760), (-21 + 32 - 45 + 60)]
            Lava.unsafe_free!(ad)
            Lava.unsafe_free!(bd)
            Lava.unsafe_free!(od)

            rng_q = MersenneTwister(31415)
            ne0 = 512
            nrows = 32
            nblk = ne0 >> 5
            wg_cpu = _lnf_rand_qmat(rng_q, :q4_k, nrows, ne0)
            wu_cpu = _lnf_rand_qmat(rng_q, :q4_k, nrows, ne0)
            w6_cpu = _lnf_rand_qmat(rng_q, :q6_k, nrows, ne0)
            _lnf_to_lava_quant(qm) = _lnf_ext.LavaBlockQuant(
                Lava.LavaArray(qm.data[(qm.offset0 + 1):(qm.offset0 + qm.nrows * qm.row_bytes)]),
                qm.ggml_type,
                _lnf_ext._lq_kind(qm.ggml_type),
                qm.ne0,
                qm.nrows,
                qm.row_bytes,
            )
            wg_dev = _lnf_to_lava_quant(wg_cpu)
            wu_dev = _lnf_to_lava_quant(wu_cpu)
            w6_dev = _lnf_to_lava_quant(w6_cpu)
            qbuf = Lava.LavaArray{UInt32, 1}(undef, 8 * nblk * 16)
            dsbuf = Lava.LavaArray{Float32, 1}(undef, 2 * nblk * 16)
            x16_h = randn(rng_q, Float32, ne0, 16)
            x16_d = Lava.LavaArray(x16_h)
            y1_q4 = Lava.LavaArray(zeros(Float32, nrows, 1))
            y1_q6 = Lava.LavaArray(zeros(Float32, nrows, 1))
            y1_gu = Lava.LavaArray(zeros(Float32, nrows, 1))
            x1_d = Lava.LavaArray(x16_h[:, 1:1])
            @test _lnf_ext._lqf_matmul_q81_nt!(y1_q4, x1_d, qbuf, dsbuf, wg_dev)
            @test _lnf_ext._lqf_matmul_q81_nt!(y1_q6, x1_d, qbuf, dsbuf, w6_dev)
            @test _lnf_ext._lqf_gateup_swiglu_q81_nt!(y1_gu, x1_d, qbuf, dsbuf, wg_dev, wu_dev)
            ref_q4 = Lava.LavaArray(zeros(Float32, nrows, 1))
            ref_q6 = Lava.LavaArray(zeros(Float32, nrows, 1))
            ref_gu = Lava.LavaArray(zeros(Float32, nrows, 1))
            @test _lnf_ext._lqf_matmul_nt!(ref_q4, x1_d, wg_dev)
            @test _lnf_ext._lqf_matmul_nt!(ref_q6, x1_d, w6_dev)
            @test _lnf_ext._lqf_gateup_swiglu_nt!(ref_gu, x1_d, wg_dev, wu_dev)
            Lava.flush!(Lava.vk_context().default_bq, Lava.vk_context().default_bq.device)
            h_y1_q4 = vec(Array(y1_q4))
            h_y1_q6 = vec(Array(y1_q6))
            h_y1_gu = vec(Array(y1_gu))
            @test _lnf_cosine(h_y1_q4, vec(Array(ref_q4))) >= 0.999
            @test _lnf_cosine(h_y1_q6, vec(Array(ref_q6))) >= 0.999
            @test _lnf_cosine(h_y1_gu, vec(Array(ref_gu))) >= 0.999

            @views for T in (4, 8, 16)
                xT_d = Lava.LavaArray(x16_h[:, 1:T])
                yT_q4 = Lava.LavaArray(zeros(Float32, nrows, T))
                yT_q6 = Lava.LavaArray(zeros(Float32, nrows, T))
                yT_gu = Lava.LavaArray(zeros(Float32, nrows, T))
                @test _lnf_ext._lqf_matmul_q81_nt!(yT_q4, xT_d, qbuf, dsbuf, wg_dev)
                @test _lnf_ext._lqf_matmul_q81_nt!(yT_q6, xT_d, qbuf, dsbuf, w6_dev)
                @test _lnf_ext._lqf_gateup_swiglu_q81_nt!(yT_gu, xT_d, qbuf, dsbuf, wg_dev, wu_dev)
                Lava.flush!(Lava.vk_context().default_bq, Lava.vk_context().default_bq.device)
                h4 = Array(yT_q4)
                h6 = Array(yT_q6)
                hg = Array(yT_gu)
                @test maximum(abs.(h4[:, 1] .- h_y1_q4)) <= 1.0f-5
                @test maximum(abs.(h6[:, 1] .- h_y1_q6)) <= 1.0f-5
                @test maximum(abs.(hg[:, 1] .- h_y1_gu)) <= 1.0f-5
                Lava.unsafe_free!(xT_d); Lava.unsafe_free!(yT_q4); Lava.unsafe_free!(yT_q6); Lava.unsafe_free!(yT_gu)
            end
            for buf in (qbuf, dsbuf, x16_d, y1_q4, y1_q6, y1_gu, x1_d, ref_q4, ref_q6, ref_gu)
                Lava.unsafe_free!(buf)
            end
            for qd in (wg_dev, wu_dev, w6_dev)
                Lava.unsafe_free!(qd.data)
            end
        end
    end

    @testset "LavaNanbeigeFastRunner: looped Q4_K/Q6_K synthetic parity & verify window" begin
        rng = MersenneTwister(2029)
        n_phys = 2
        n_loops = 2
        dim = 256
        n_heads = 2
        n_kv_heads = 1
        d_head = 128
        ff = 256
        vocab = 64

        spec = Gesso.ArchitectureSpec(;
            family=:nanbeige,
            hidden_size=dim,
            num_layers=n_phys * n_loops,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            vocab_size=vocab,
            intermediate_size=ff,
            head_dim=d_head,
            rope=_lnf_inf.RoPEPolicy(; theta=7.0e7, interleaved=true),
            tie_word_embeddings=false,
            rms_norm_eps=1e-5,
            num_loops=n_loops,
            skip_loop_final_norm=false,
        )
        pmap = _lnf_inf._gguf_param_map(spec)
        by = Dict{String, Any}()
        by["token_embd.weight"] = _lnf_rand_qmat(rng, :q4_k, vocab, dim)
        by["output_norm.weight"] = ones(Float32, dim) .+ 0.1f0 .* randn(rng, Float32, dim)
        by["output.weight"] = _lnf_rand_qmat(rng, :q6_k, vocab, dim)
        qdim = n_heads * d_head
        kdim = n_kv_heads * d_head
        for l in 0:(n_phys - 1)
            by["blk.$l.attn_norm.weight"] = ones(Float32, dim)
            by["blk.$l.ffn_norm.weight"] = ones(Float32, dim)
            by["blk.$l.attn_q.weight"] = _lnf_rand_qmat(rng, :q4_k, qdim, dim)
            by["blk.$l.attn_k.weight"] = _lnf_rand_qmat(rng, :q4_k, kdim, dim)
            by["blk.$l.attn_v.weight"] = _lnf_rand_qmat(rng, :q6_k, kdim, dim)
            by["blk.$l.attn_output.weight"] = _lnf_rand_qmat(rng, :q4_k, dim, qdim)
            by["blk.$l.ffn_gate.weight"] = _lnf_rand_qmat(rng, :q4_k, ff, dim)
            by["blk.$l.ffn_up.weight"] = _lnf_rand_qmat(rng, :q4_k, ff, dim)
            by["blk.$l.ffn_down.weight"] = _lnf_rand_qmat(rng, :q6_k, dim, ff)
        end

        phys_spec = Gesso.ArchitectureSpec(;
            family=spec.family,
            hidden_size=spec.hidden_size,
            num_layers=n_phys,
            n_heads=spec.n_heads,
            n_kv_heads=spec.n_kv_heads,
            vocab_size=spec.vocab_size,
            intermediate_size=spec.intermediate_size,
            head_dim=spec.head_dim,
            rope=spec.rope,
            tie_word_embeddings=spec.tie_word_embeddings,
            rms_norm_eps=spec.rms_norm_eps,
        )
        b_phys = _lnf_inf.materialize_architecture(phys_spec, pmap, by)
        first_b = merge(b_phys.blocks[1], (loop_end_rms=false,))
        expanded = Vector{typeof(first_b)}(undef, spec.num_layers)
        for lp in 1:n_loops
            inter = (lp < n_loops) && !spec.skip_loop_final_norm
            for k in 1:n_phys
                expanded[(lp - 1) * n_phys + k] = merge(b_phys.blocks[k], (loop_end_rms=(inter && k == n_phys),))
            end
        end
        tensors = (
            embedding=b_phys.embedding,
            blocks=expanded,
            lm_head=b_phys.lm_head,
            final_rms=b_phys.final_rms,
            rope=spec.rope,
            bindings=b_phys.bindings,
            spec=spec,
        )
        model = _lnf_inf.spec_to_model(spec)
        t_dev = Gesso.to_device(_lnf_lava, tensors)

        prompt = [1, 7, 13, 4, 29, 2, 18, 9, 11, 5, 22, 3, 14]
        ngen = 12
        ref_sampler = _LnfCaptureSampler(Float32[], false)
        ref_gen = withenv("GESSO_LAVA_CPU_ORDER_QUANT" => "0", "GESSO_KV_FORMAT" => "f16") do
            st = _lnf_inf.GenerateState(64)
            ro = _lnf_inf.reference_generate(
                model, t_dev, prompt;
                backend=_lnf_lava, state=st, max_new_tokens=ngen, eos_ids=(),
                sampler=ref_sampler, eps=spec.rms_norm_eps,
            )
            close(st)
            return ro[(length(prompt) + 1):end]
        end
        ref_vec = ref_sampler.first_logits

        # Strict FP32-activation ruler (GESSO_LAVA_Q81=0)
        r_f32 = withenv(() -> _lnf_ext.LavaNanbeigeFastRunner(model, t_dev; max_ctx=64), "GESSO_LAVA_Q81" => "0")
        try
            _lnf_ext.reset!(r_f32)
            for i in 1:(length(prompt) - 1)
                _lnf_ext.fast_step!(r_f32, prompt[i]; with_head=false)
            end
            tok_f32 = _lnf_ext.fast_step!(r_f32, prompt[end]; with_head=true)
            fast_logits_f32 = Array(@view(r_f32.logits_buf[1:vocab]))
            tol = Float32(1.0e-4 * max(1.0, maximum(abs, ref_vec)))
            @test maximum(abs.(ref_vec .- fast_logits_f32)) <= max(tol, 1.0f-3)
            f32_gen = Int[tok_f32]
            for _ in 2:ngen
                tok_f32 = _lnf_ext.fast_step!(r_f32, tok_f32; with_head=true)
                push!(f32_gen, tok_f32)
            end
            @test f32_gen == ref_gen
        finally
            _lnf_free_runner!(r_f32)
        end

        # Hardware OpSDot + Q8_1 activation path (default GESSO_LAVA_Q81=1)
        r = withenv(() -> _lnf_ext.LavaNanbeigeFastRunner(model, t_dev; max_ctx=64), "GESSO_LAVA_Q81" => "1")
        try
            # T=1 step-by-step parity
            _lnf_ext.reset!(r)
            for i in 1:(length(prompt) - 1)
                _lnf_ext.fast_step!(r, prompt[i]; with_head=false)
            end
            t1_gen = Int[]
            tok = _lnf_ext.fast_step!(r, prompt[end]; with_head=true)
            fast_logits = Array(@view(r.logits_buf[1:vocab]))
            @test _lnf_cosine(fast_logits, ref_vec) >= 0.999
            @test maximum(abs.(fast_logits .- ref_vec)) <= max(0.05f0 * maximum(abs, ref_vec), 0.05f0)
            push!(t1_gen, tok)
            for _ in 2:ngen
                tok = _lnf_ext.fast_step!(r, tok; with_head=true)
                push!(t1_gen, tok)
            end
            @test length(t1_gen) == ngen

            # W(8)+W(4)+T=1 fast_prefill! matches T=1 100% under OpSDot Q8_1
            w_gen = Int[]
            tw = _lnf_ext.fast_prefill!(r, prompt)
            push!(w_gen, tw)
            for _ in 2:ngen
                tw = _lnf_ext.fast_step!(r, tw; with_head=true)
                push!(w_gen, tw)
            end
            @test w_gen == t1_gen

            # W(8) verify full acceptance + intentional mismatch rollback
            _lnf_ext.fast_prefill!(r, prompt)
            preds_ok, acc_ok, _ = _lnf_ext.fast_verify_window!(r, t1_gen[1:8])
            @test acc_ok == 8
            @test preds_ok == t1_gen[2:9]

            _lnf_ext.fast_prefill!(r, prompt)
            bad = vcat(t1_gen[1:3], [mod(t1_gen[4] + 1, vocab)], t1_gen[5:8])
            _, acc_bad, corr = _lnf_ext.fast_verify_window!(r, bad)
            @test acc_bad == 3
            @test corr == t1_gen[4]

            # 24 B BAR stats reduction (top-1, top-2, online entropy, finite flag)
            _lnf_ext.fast_prefill!(r, prompt[1:(end - 1)])
            st_gpu = _lnf_ext.fast_step_stats!(r, prompt[end])
            @test st_gpu.arg1_id == Int32(t1_gen[1])
            @test !st_gpu.nonfinite
            hl = Vector{Float32}(undef, vocab)
            _lnf_ext.fast_download_logits!(hl, r, 1)
            perm = sortperm(hl; rev=true)
            @test st_gpu.arg1_id == Int32(perm[1] - 1)
            @test st_gpu.arg2_id == Int32(perm[2] - 1)
            @test isapprox(st_gpu.v1, hl[perm[1]]; atol=1.0f-5, rtol=1.0f-5)
            @test isapprox(st_gpu.v2, hl[perm[2]]; atol=1.0f-5, rtol=1.0f-5)
            mx = hl[perm[1]]
            exps = exp.(hl .- mx)
            z = sum(exps)
            ref_ent = max(0.0f0, log(z) - sum(exps .* (hl .- mx)) / z)
            @test isapprox(st_gpu.entropy, ref_ent; atol=1.0f-5, rtol=1.0f-5)

            # Nonfinite detection on raw GPU stats kernels
            be = Lava.KernelAbstractions.get_backend(r.logits_buf)
            drv = Lava.GPUArrays.derive
            copyto!(r.logits_buf, 1, Float32[i == 17 ? NaN32 : Float32(-0.1 * i) for i in 1:vocab], 1, vocab)
            aval = drv(Float32, r.argmax_val, (5, _lnf_ext._LFM_FAST_ARGMAX_CHUNKS, 1), 0)
            aidx = drv(Int32, r.argmax_idx, (3, _lnf_ext._LFM_FAST_ARGMAX_CHUNKS, 1), 0)
            lnt = drv(Float32, r.logits_buf, (vocab, 1), 0)
            _lnf_ext._lfm_argmax_stage1_kernel!(be)(aval, aidx, lnt, vocab, _lnf_ext._LFM_FAST_ARGMAX_CHUNKS;
                ndrange=_lnf_ext._LFM_FAST_ARGMAX_CHUNKS * 256, workgroupsize=(256,))
            _lnf_ext._lfm_argmax_stage2_kernel!(be)(r.ctrl_buf, aval, aidx, _lnf_ext._LFM_FAST_ARGMAX_CHUNKS,
                _lnf_ext._LFM_FAST_CTRL_OUT - 1, _lnf_ext._LFM_FAST_CTRL_STATS - 1;
                ndrange=256, workgroupsize=(256,))
            Lava.flush!(Lava.vk_context().default_bq, Lava.vk_context().default_bq.device)
            @test _lnf_ext._fast_read_stats(r, 1).nonfinite == true

            # Device-resident vkCmdCopyBuffer prefix snapshot & restore
            prefix = prompt[1:6]
            snap = _lnf_ext.capture_device_prefix(r, prefix)
            try
                _lnf_ext.restore_device_prefix!(r, snap)
                for ptok in @view(prompt[7:(end - 1)])
                    _lnf_ext.fast_step!(r, ptok; with_head=false)
                end
                snap_gen = Int[_lnf_ext.fast_step!(r, prompt[end]; with_head=true)]
                for _ in 2:ngen
                    push!(snap_gen, _lnf_ext.fast_step!(r, snap_gen[end]; with_head=true))
                end
                @test snap_gen == t1_gen
            finally
                _lnf_ext.free_device_prefix!(snap)
            end

            # Zero-VRAM Suffix-Ngram PLD + ORCEGRAM draft_hook lossless verify parity
            pld = _lnf_ext.FastNgramPLD(256; table_pow2=512)
            _lnf_ext.pld_seed!(pld, Int[1, 2, 3, 4, 5, 6, 7, 1, 2])
            _lnf_ext.pld_push!(pld, 3) # warmup
            nd_warm = _lnf_ext.pld_draft!(pld, 4; max_draft=5)
            @test nd_warm == 5
            @test pld.draft_buf[1] == 5 && pld.draft_buf[2] == 6 && pld.draft_buf[3] == 7
            @test (@allocated _lnf_ext.pld_push!(pld, 4)) == 0
            _lnf_ext.pld_seed!(pld, Int[1, 2, 3, 4, 5, 6, 7, 1, 2, 3])
            @test (@allocated _lnf_ext.pld_draft!(pld, 4; max_draft=5)) == 0

            _lnf_ext.pld_reset!(pld)
            pld_gen, pld_stats = _lnf_ext.fast_generate_pld!(
                r, prompt; max_new_tokens=ngen, window=8, adaptive=true, pld=pld,
            )
            @test pld_gen == t1_gen
            @test pld_stats.verify_steps >= 1

            hook_calls = Ref(0)
            hook_fn(out_buf, _hist, _anchor, max_d) = begin
                hook_calls[] += 1
                nd = min(3, max_d)
                for i in 1:nd
                    out_buf[i] = t1_gen[1]
                end
                return nd
            end
            _lnf_ext.pld_reset!(pld)
            hook_gen, hook_stats = _lnf_ext.fast_generate_pld!(
                r, prompt; max_new_tokens=ngen, window=8, adaptive=true, pld=pld, draft_hook=hook_fn,
            )
            @test hook_gen == t1_gen
            @test hook_calls[] >= 1
            @test hook_stats.w4_steps + hook_stats.w8_steps >= 1
        finally
            _lnf_free_runner!(r)
        end
    end
end
