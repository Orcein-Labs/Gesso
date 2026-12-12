# Lava GPU parity & capture-kernel tests for NCMQ4-S1 (`ext/lava_ncmq4_qwen4.jl`).
# Skips cleanly without a usable Vulkan device (§LXXXI skip law).

using Test
using Test: AbstractTestSet, Broken, get_testset, record
using LinearAlgebra

if !isdefined(@__MODULE__, :_skip)
    function _skip(msg::AbstractString)
        ts = get_testset()
        ts isa AbstractTestSet && record(ts, Broken(:skipped, String(msg)))
        return true
    end
end

isdefined(@__MODULE__, :LAVA_LOADED) || include(joinpath(@__DIR__, "test_lava_seam.jl"))

if !LAVA_LOADED || !VULKAN_OK
    _skip("no usable Vulkan device — Lava NCMQ4-S1 tests skipped (§LXXXI skip law)")
else
    _lncm_ext = Base.get_extension(Gesso, :GessoLavaExt)

    @testset "Lava NCMQ4-S1 GPU parity & capture kernels" begin
        # 1) Full d_head=128 + Q8_0 GGUF round-trip CPU vs Lava parity (K=2 and K=3)
        m_f32 = _ncmt_toy(; ctx=32, d=256, td=256, n_target=2, nh=2, nkv=1, hd=128, ffn=512, vocab=256, loops=3)
        mktempdir() do dir
            p = joinpath(dir, "lava_ncmq4_test.gguf")
            _ncmt_write_gguf(p, m_f32)
            s_ids = Int32[3, 11, 27, 45, 79, 112, 155, 201, 239]
            m_cpu = Gesso.Inference.load_ncmq4_draft(p; ctx=32, target=m_f32.target, loops=3, shortlist_ids=s_ids)
            gn = _lncm_ext.lava_ncmq4_qwen4(m_cpu; ctx=32)
            try
                @test _lncm_ext.lava_ncmq4_vram_bytes(gn) <= 150 * 1024 * 1024
                X = _ncmt_x(6, 512)
                Xd1 = Lava.LavaArray(X[1:2, :])
                Xd2 = Lava.LavaArray(X[3:6, :])
                try
                    Gesso.Inference.ncmq4_rows!(m_cpu, 1, X[1:2, :])
                    Gesso.Inference.ncmq4_rows!(m_cpu, 3, X[3:6, :])
                    _lncm_ext.lava_ncmq4_rows!(gn, 1, Xd1, 2)
                    _lncm_ext.lava_ncmq4_rows!(gn, 3, Xd2, 4)
                    for k_loops in (2, 3)
                        ids = [4, 17, 33, 61, 89, 105, 130]
                        h_cpu = Gesso.Inference._ncmq4_block_hidden!(m_cpu, ids, 3; loops=k_loops)
                        h_gpu = Array(_lncm_ext.lava_ncmq4_block_hidden!(gn, ids, 3; loops=k_loops))
                        scale = max(1.0f0, maximum(abs, h_cpu))
                        @test maximum(abs.(h_gpu .- h_cpu)) / scale < 5.0e-4
                        d_cpu = Gesso.Inference.ncmq4_draft!(m_cpu, ids, 3; loops=k_loops)
                        d_gpu = _lncm_ext.lava_ncmq4_draft!(gn, m_cpu, ids, 3; loops=k_loops)
                        @test d_gpu == d_cpu
                    end
                    _lncm_ext.lava_ncmq4_reset!(gn)
                    @test gn.have == 0
                finally
                    Lava.unsafe_free!(Xd1)
                    Lava.unsafe_free!(Xd2)
                end
            finally
                _lncm_ext.lava_ncmq4_free!(gn)
            end
        end

        # 2) Non-128 head_dim (d_head=64) CPU vs Lava parity
        m64 = _ncmt_toy(; ctx=16, d=64, td=64, n_target=2, nh=1, nkv=1, hd=64, ffn=128, vocab=64, loops=2, shortlist_ids=Int32[1, 8, 17, 29, 44, 58])
        gn64 = _lncm_ext.lava_ncmq4_qwen4(m64; ctx=16)
        try
            X64 = _ncmt_x(4, 128)
            Xd64 = Lava.LavaArray(X64)
            try
                Gesso.Inference.ncmq4_rows!(m64, 1, X64)
                _lncm_ext.lava_ncmq4_rows!(gn64, 1, Xd64, 4)
                ids64 = [2, 9, 15, 22, 31]
                h_c = Gesso.Inference._ncmq4_block_hidden!(m64, ids64, 3; loops=2)
                h_g = Array(_lncm_ext.lava_ncmq4_block_hidden!(gn64, ids64, 3; loops=2))
                @test maximum(abs.(h_g .- h_c)) / max(1.0f0, maximum(abs, h_c)) < 5.0e-4
                @test _lncm_ext.lava_ncmq4_draft!(gn64, m64, ids64, 3; loops=2) ==
                      Gesso.Inference.ncmq4_draft!(m64, ids64, 3; loops=2)
            finally
                Lava.unsafe_free!(Xd64)
            end
        finally
            _lncm_ext.lava_ncmq4_free!(gn64)
        end

        # 3) Phase-A inline GPU int8+scale tap quantizer & top-32 teacher logit reducer
        n_rows = 4
        n_target = 5
        dim_t = 2048
        vocab = 2048
        taps_host = Float32.(2.5 .* sin.(0.17 .* reshape(1:(n_rows * n_target * dim_t), n_rows, n_target * dim_t)))
        lg_host = Float32.(4.0 .* cos.(0.23 .* reshape(1:(n_rows * vocab), n_rows, vocab)) .-
                           0.001f0 .* reshape(1:(n_rows * vocab), n_rows, vocab))
        taps_dev = Lava.LavaArray(taps_host)
        lg_dev = Lava.LavaArray(lg_host)
        cap = _lncm_ext.lava_tap_capture_init(n_target, dim_t, 8, 32, vocab)
        try
            _lncm_ext.lava_q4_capture_taps_i8!(cap, taps_dev, n_rows)
            _lncm_ext.lava_q4_teacher_topk!(cap, lg_dev, n_rows)

            raw_i8 = reinterpret(Int8, view(cap.taps_u32_host, :, :, 1:n_rows))
            for r in 1:n_rows, l in 1:n_target
                c0 = (l - 1) * dim_t + 1
                c1 = l * dim_t
                ref_v = vec(view(taps_host, r, c0:c1))
                sc = cap.scales_host[l, r]
                q_v = Float32.(vec(view(raw_i8, :, l, r))) .* sc
                cos_sim = dot(Float64.(ref_v), Float64.(q_v)) / (norm(Float64.(ref_v)) * norm(Float64.(q_v)))
                @test cos_sim >= 0.9999
            end

            for r in 1:n_rows
                ref_ids = Gesso.Inference._dflash_top_k(view(lg_host, r, :), 32)
                gpu_ids = Int.(view(cap.topk_id_host, 1:32, r))
                @test gpu_ids == ref_ids
                @test all(k -> cap.topk_val_host[k, r] == lg_host[r, ref_ids[k] + 1], 1:32)
            end
        finally
            _lncm_ext.lava_tap_capture_free!(cap)
            Lava.unsafe_free!(taps_dev)
            Lava.unsafe_free!(lg_dev)
        end
    end
end
