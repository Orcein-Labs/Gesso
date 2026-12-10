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

        r = _lnf_ext.LavaNanbeigeFastRunner(model, t_dev; max_ctx=64)
        try
            # T=1 step-by-step parity
            _lnf_ext.reset!(r)
            for i in 1:(length(prompt) - 1)
                _lnf_ext.fast_step!(r, prompt[i]; with_head=false)
            end
            t1_gen = Int[]
            tok = _lnf_ext.fast_step!(r, prompt[end]; with_head=true)
            fast_logits = Array(@view(r.logits_buf[1:vocab]))
            tol = Float32(1.0e-4 * max(1.0, maximum(abs, ref_vec)))
            @test maximum(abs.(ref_vec .- fast_logits)) <= max(tol, 1.0f-3)
            push!(t1_gen, tok)
            for _ in 2:ngen
                tok = _lnf_ext.fast_step!(r, tok; with_head=true)
                push!(t1_gen, tok)
            end
            @test t1_gen == ref_gen

            # W(8)+W(4)+T=1 fast_prefill! parity
            w_gen = Int[]
            tw = _lnf_ext.fast_prefill!(r, prompt)
            push!(w_gen, tw)
            for _ in 2:ngen
                tw = _lnf_ext.fast_step!(r, tw; with_head=true)
                push!(w_gen, tw)
            end
            @test w_gen == ref_gen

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
        finally
            seen = Base.IdSet{Any}()
            for x in (
                r.ctrl_buf, r.kc, r.vc, r.attn_rms, r.ffn_rms, r.final_rms,
                r.rope_cos, r.rope_sin, r.h_buf, r.normed_buf, r.q_buf, r.k_buf, r.v_buf,
                r.a_buf, r.gh_buf, r.sub_buf, r.ffn_act_buf, r.ffn_gate_buf, r.ffn_up_buf,
                r.mixed_buf, r.logits_buf, r.attn_part_buf, r.argmax_val, r.argmax_idx,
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
        end
    end
end
