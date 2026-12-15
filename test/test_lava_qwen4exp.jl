# qwen4exp forward on Lava: the device seams checked one op at a time against
# CPU references, the toy model checked tap by tap over a prefill, decode steps
# and a multi-token chunk, negative controls that must exceed the tolerance,
# and a real-model block gated on GESSO_QWEN4EXP_GGUF. The CPU oracle is
# src/Inference/qwen4exp.jl. Named skip without a usable Vulkan device.
#
# Tolerance. The device runs in F32 and the CPU forward in F32; the per-op
# references are F64. Each output is a short inner product or a row-wise
# reduction of length at most n_embd (16 here), so the F32 error is a small
# multiple of 16 * eps_F32 (about 1e-6 relative). The forward chains a few
# dozen such ops per layer. The bound is 1e-4 * max(1, max|ref|), the same
# bound test_lava_hybrid.jl uses; the measured worst on the toy forward is about
# 4e-6, so the margin is about 25x. The negative controls produce errors of
# 0.8 to 2.5 relative, so the bound separates a correct seam from a broken one.

using Test: AbstractTestSet, Broken, get_testset, record
using Random: MersenneTwister

if !isdefined(@__MODULE__, :_skip)
    function _skip(msg::AbstractString)
        ts = get_testset()
        ts isa AbstractTestSet && record(ts, Broken(:skipped, String(msg)))
        return true
    end
end

isdefined(@__MODULE__, :LAVA_LOADED) || include(joinpath(@__DIR__, "test_lava_seam.jl"))
isdefined(@__MODULE__, :_q4x_toy_model) || include(joinpath(@__DIR__, "qwen4exp_toy.jl"))

if !LAVA_LOADED || !VULKAN_OK
    _skip("no usable Vulkan device — Lava qwen4exp tests skipped (§LXXXI skip law)")
else
    _lq4_lava = Gesso.LavaBackend()
    _lq4_inf = Gesso.Inference
    _lq4_ext = Base.get_extension(Gesso, :GessoLavaExt)
    _LQ4_TOL = 1.0e-4

    _lq4_scale(ref) = max(1.0, maximum(abs, ref; init=0.0))
    _lq4_tol(ref) = _LQ4_TOL * _lq4_scale(ref)
    _lq4_dev(a::AbstractArray) = Lava.LavaArray{Float32}(Float32.(a))

    # A routed expert bank read exactly. The host MoE quantizes its activation
    # to Q8_K for a GgufQuantSlice, and that rounding turns a 1e-6 input
    # difference into ~2e-5 at the MoE output, so a chained comparison through
    # it measures the rounding, not the device. Wrapping the slice sends the
    # host MoE down its per-expert loop with each used expert dequantized to
    # F32 once. Both forwards read the same wrapper.
    struct _Lq4ExactBank
        s::_lq4_inf.GgufQuantSlice
        w::Dict{Int,Matrix{Float32}}
        lock::ReentrantLock
    end
    _Lq4ExactBank(s) = _Lq4ExactBank(s, Dict{Int,Matrix{Float32}}(), ReentrantLock())
    Base.size(b::_Lq4ExactBank) = size(getfield(b, :s))
    Base.getproperty(b::_Lq4ExactBank, f::Symbol) =
        f in (:s, :w, :lock) ? getfield(b, f) : getproperty(getfield(b, :s), f)
    _lq4_expert(b::_Lq4ExactBank, e::Int) = lock(b.lock) do
        get!(() -> _lq4_inf._gguf_dequant_expert_uncached(b.s, e), b.w, e)
    end
    # The MoE over the exact banks, on its own: the routing is the host route's
    # (`_moe_route_token!`), the experts are F32 matrix products. The host
    # dispatcher sends any non-GgufQuantSlice bank down its byte-slice path, which
    # a wrapper cannot serve, so the fixture does not go through it.
    function _lq4_inf._q4x_moe!(y, x, router, g::_Lq4ExactBank, u::_Lq4ExactBank,
            d::_Lq4ExactBank, k::Int)
        seq = size(x, 1)
        n_exp = size(router, 1)
        fill!(y, 0.0f0)
        experts = Matrix{Int}(undef, k, seq)
        wts = Matrix{Float32}(undef, k, seq)
        logits = Vector{Float32}(undef, n_exp)
        order = Vector{Int}(undef, n_exp)
        for t in 1:seq
            _lq4_inf._moe_route_token!(experts, wts, t, x, router, logits, order, k) || continue
            xt = Float32.(x[t, :])
            for j in 1:k
                e = experts[j, t]
                gv = _lq4_expert(g, e) * xt
                uv = _lq4_expert(u, e) * xt
                a = _lq4_inf._cpu_silu.(gv) .* uv
                y[t, :] .+= wts[j, t] .* (_lq4_expert(d, e) * a)
            end
        end
        return y
    end

    # Max abs error of a device result against a CPU reference, and the same
    # error relative to max(1, max|ref|), which is what the bound is stated in.
    function _lq4_err(dev, ref)
        host = Float64.(Array(dev))
        r = Float64.(ref)
        size(host) == size(r) || return (Inf, Inf)
        err = maximum(abs, host .- r; init=0.0)
        return err, err / _lq4_scale(r)
    end

    # Records the relative error in `worst` under `name` and asserts the bound.
    function _lq4_check(worst::Dict{String,Float64}, name::String, dev, ref)
        err, rel = _lq4_err(dev, ref)
        worst[name] = max(get(worst, name, 0.0), rel)
        @test err <= _lq4_tol(Float64.(ref))
        return err
    end

    _lq4_print(worst::Dict{String,Float64}) = for (k, v) in sort(collect(worst); by=last, rev=true)
        println("  ", rpad(k, 28), " worst rel err ", v, " (bound ", _LQ4_TOL, ")")
    end

    @testset "qwen4exp Lava per-op seams vs CPU" begin
        cfg = _lq4_inf.qwen4exp_config(_q4x_toy_kv())
        m = _q4x_toy_model(cfg)
        dm = _lq4_inf.qwen4exp_device(_lq4_lava, m)
        rng = MersenneTwister(0x4e4)
        NE, HC = cfg.n_embd, cfg.n_hc
        T = 5
        worst = Dict{String,Float64}()

        @testset "group RMS, shared and per-column weight" begin
            x = randn(rng, Float32, T, 2NE)
            for w in (1f0 .+ 0.1f0 .* randn(rng, Float32, NE),
                      1f0 .+ 0.1f0 .* randn(rng, Float32, 2NE))
                ref = _lq4_inf._q4x_group_rms(x, NE, w, cfg.eps)
                dev = _lq4_ext._q4x_dev_group_rms(_lq4_dev(x), NE, _lq4_dev(w), cfg.eps)
                _lq4_check(worst, "group_rms w=$(length(w))", dev, ref)
            end
        end

        @testset "HC mix with and without inject" begin
            x = randn(rng, Float32, T, NE * HC)
            mixed_ref, inj_ref = _lq4_inf._q4x_hc_mix(m, x, "blk.0.hc_attn")
            mixed, inj = _lq4_ext._q4x_dev_hc_mix(dm, _lq4_dev(x), "blk.0.hc_attn")
            _lq4_check(worst, "hc_mix mixed", mixed, mixed_ref)
            _lq4_check(worst, "hc_mix inject", inj, inj_ref)
        end

        @testset "HC combine" begin
            res = randn(rng, Float32, T, NE * HC)
            out = randn(rng, Float32, T, NE)
            inj = randn(rng, Float32, T, HC)
            ref = _lq4_inf._q4x_hc_combine(cfg, res, out, inj)
            dev = _lq4_ext._q4x_dev_hc_combine(cfg, _lq4_dev(res), _lq4_dev(out), _lq4_dev(inj))
            _lq4_check(worst, "hc_combine", dev, ref)
        end

        @testset "causal conv, dilation 1 and 2, T below and above history, two chunks" begin
            k, C = 4, 5
            for dil in (1, 2)
                H = (k - 1) * dil
                w = randn(rng, Float32, k * C)
                hist = zeros(Float32, H, C)
                hist_d = _lq4_dev(hist)
                for Tc in (2, 9)    # Tc < H shifts the history, Tc > H replaces it
                    x = randn(rng, Float32, Tc, C)
                    y_ref = _lq4_inf._q4x_causal_conv!(hist, x, w, k, dil)
                    y_dev, newh = _lq4_ext._q4x_dev_conv(hist_d, _lq4_dev(x), _lq4_dev(w), k, dil)
                    _lq4_check(worst, "conv y dil=$dil", y_dev, y_ref)
                    _lq4_check(worst, "conv hist dil=$dil", newh, hist)
                    hist_d = newh
                end
            end
        end

        @testset "PLE gate and gated value" begin
            key = randn(rng, Float32, T, NE * HC)
            qry = randn(rng, Float32, T, NE * HC)
            val = randn(rng, Float32, T, NE)
            gate_ref = zeros(Float64, T, HC)
            gated_ref = zeros(Float64, T, NE * HC)
            for t in 1:T, s in 0:(HC-1)
                acc = 0.0
                for i in 1:NE
                    acc += Float64(key[t, i+NE*s]) * qry[t, i+NE*s]
                end
                sc = acc / sqrt(NE)
                gate_ref[t, s+1] = 1 / (1 + exp(-sign(sc) * sqrt(max(abs(sc), 1e-6))))
                for i in 1:NE
                    gated_ref[t, i+NE*s] = val[t, i] * gate_ref[t, s+1]
                end
            end
            gate, gated = _lq4_ext._q4x_dev_ple_gate(_lq4_dev(key), _lq4_dev(qry), _lq4_dev(val), NE, HC)
            _lq4_check(worst, "ple gate", gate, gate_ref)
            _lq4_check(worst, "ple gated", gated, gated_ref)
        end

        @testset "GDN gate, softplus with the x > 20 branch" begin
            nv = cfg.ssm_nv
            alpha = 3f0 .* randn(rng, Float32, T, nv)
            alpha[1, 1] = 25f0
            dt = randn(rng, Float32, nv)
            A = -(0.5f0 .+ rand(rng, Float32, nv))
            sp_ref = zeros(Float64, T, nv)
            g_ref = zeros(Float64, T, nv)
            for t in 1:T, h in 1:nv
                x = Float64(alpha[t, h]) + Float64(dt[h])
                sp_ref[t, h] = x > 20 ? x : log1p(exp(x))
                g_ref[t, h] = sp_ref[t, h] * Float64(A[h])
            end
            sp, g = _lq4_ext._q4x_dev_gdn_gate(_lq4_dev(alpha), _lq4_dev(dt), _lq4_dev(A))
            _lq4_check(worst, "gdn sp", sp, sp_ref)
            _lq4_check(worst, "gdn g", g, g_ref)
        end

        @testset "causal GQA attention core, prefix p0 > 0" begin
            NH, NKV, HD = cfg.n_head, cfg.n_head_kv, cfg.head_dim
            p0 = 3
            L = p0 + T
            grp = NH ÷ NKV
            q = randn(rng, Float32, T, NH * HD)
            K = randn(rng, Float32, L, NKV * HD)
            V = randn(rng, Float32, L, NKV * HD)
            ref = zeros(Float64, T, NH * HD)
            for h in 0:(NH-1), t in 1:T
                kb = (h ÷ grp) * HD
                lim = p0 + t
                sc = [sum(Float64(q[t, h*HD+d]) * K[u, kb+d] for d in 1:HD) / sqrt(HD) for u in 1:lim]
                wts = exp.(sc .- maximum(sc))
                wts ./= sum(wts)
                for d in 1:HD
                    ref[t, h*HD+d] = sum(wts[u] * V[u, kb+d] for u in 1:lim)
                end
            end
            dev = _lq4_ext._q4x_dev_attn_core(_lq4_dev(q), _lq4_dev(K), _lq4_dev(V), p0, NH, NKV, HD)
            _lq4_check(worst, "attn core", dev, ref)
        end

        @testset "subgroup GQA attention core HD=256 (all 4 lanes)" begin
            NH2, NKV2, HD2, T2, p02 = 4, 2, 256, 4, 5
            L2 = p02 + T2
            grp2 = NH2 ÷ NKV2
            q2 = randn(rng, Float32, T2, NH2 * HD2)
            K2 = randn(rng, Float32, L2, NKV2 * HD2)
            V2 = randn(rng, Float32, L2, NKV2 * HD2)
            ref2 = zeros(Float64, T2, NH2 * HD2)
            for h in 0:(NH2-1), t in 1:T2
                kb = (h ÷ grp2) * HD2
                lim = p02 + t
                sc = [sum(Float64(q2[t, h*HD2+d]) * K2[u, kb+d] for d in 1:HD2) / sqrt(HD2) for u in 1:lim]
                wts = exp.(sc .- maximum(sc))
                wts ./= sum(wts)
                for d in 1:HD2
                    ref2[t, h*HD2+d] = sum(wts[u] * V2[u, kb+d] for u in 1:lim)
                end
            end
            dev2 = _lq4_ext._q4x_dev_attn_core(_lq4_dev(q2), _lq4_dev(K2), _lq4_dev(V2), p02, NH2, NKV2, HD2)
            _lq4_check(worst, "attn core hd256", dev2, ref2)
        end

        @testset "multi-token tiled GEMV fast path (T = 2, 8, 12)" begin
            nrows, ne0 = 32, 256
            nblk = nrows * (ne0 >> 5)
            raw_q8 = rand(rng, UInt8, 34 * nblk)
            for b in 0:(nblk-1)
                d = Float16((rand(rng) * 0.1 + 0.01) * (rand(rng) < 0.5 ? -1 : 1))
                raw_q8[(34*b+1):(34*b+2)] .= reinterpret(UInt8, [d])
            end
            qm8 = _lq4_inf.QuantMatrix(raw_q8, 0, _lq4_inf.GGML_TYPE_Q8_0, ne0, nrows, div(ne0, 32) * 34, Int64(32))
            W64 = Float64.(_lq4_inf._quant_host_f32(qm8))
            dq8 = _lq4_ext._lq_upload(qm8)
            for Tm in (2, 8, 12)
                X = randn(rng, Float32, Tm, ne0) .* 0.1f0
                Y = Lava.LavaArray{Float32}(zeros(Float32, Tm, nrows))
                _lq4_ext._lq_matmul_fast!(Y, _lq4_dev(X), dq8)
                _lq4_check(worst, "q8 tiled T=$Tm", Y, Float64.(X) * transpose(W64))
            end

            # Split-K Q8_0 (nrows=260, ne0=2048) parity
            nr_sk, ne_sk = 260, 2048
            nb_sk = nr_sk * (ne_sk >> 5)
            raw_sk = rand(rng, UInt8, 34 * nb_sk)
            for b in 0:(nb_sk-1)
                d = Float16((rand(rng) * 0.05 + 0.005) * (rand(rng) < 0.5 ? -1 : 1))
                raw_sk[(34*b+1):(34*b+2)] .= reinterpret(UInt8, [d])
            end
            qmsk = _lq4_inf.QuantMatrix(raw_sk, 0, _lq4_inf.GGML_TYPE_Q8_0, ne_sk, nr_sk, div(ne_sk, 32) * 34, Int64(32))
            Wsk64 = Float64.(_lq4_inf._quant_host_f32(qmsk))
            dqsk = _lq4_ext._lq_upload(qmsk)
            for Tm in (1, 8, 12, 16)
                Xs = randn(rng, Float32, Tm, ne_sk) .* 0.1f0
                Ys = Lava.LavaArray{Float32}(zeros(Float32, Tm, nr_sk))
                _lq4_ext._lq_matmul_fast!(Ys, _lq4_dev(Xs), dqsk)
                _lq4_check(worst, "q8 splitk T=$Tm", Ys, Float64.(Xs) * transpose(Wsk64))
            end
        end

        @testset "subgroup RMS (nw=256, 2048), dk=128 GDN fast F32, and subgroup gnorm" begin
            for (nw, ncols) in ((256, 1024), (2048, 8192))
                xr = randn(rng, Float32, 8, ncols)
                for w in (1f0 .+ 0.1f0 .* randn(rng, Float32, nw),
                          1f0 .+ 0.1f0 .* randn(rng, Float32, ncols))
                    ref = _lq4_inf._q4x_group_rms(xr, nw, w, cfg.eps)
                    dev = _lq4_ext._q4x_dev_group_rms(_lq4_dev(xr), nw, _lq4_dev(w), cfg.eps)
                    _lq4_check(worst, "group_rms_sg nw=$nw w=$(length(w))", dev, ref)
                end
            end

            seqg, nkg, nvg, dkg, dvg = 6, 2, 4, 128, 128
            qg = randn(rng, Float32, seqg, nkg, dkg)
            kg = randn(rng, Float32, seqg, nkg, dkg)
            vg = randn(rng, Float32, seqg, nvg, dvg)
            gg = -0.2f0 .* abs.(randn(rng, Float32, seqg, nvg))
            bg = 0.2f0 .+ 0.6f0 .* rand(rng, Float32, seqg, nvg)
            s0 = 0.05f0 .* randn(rng, Float32, nvg, dkg, dvg)
            scpu = copy(s0); sgpu = _lq4_dev(s0)
            ocpu = zeros(Float32, seqg, nvg, dvg); ogpu = Lava.LavaArray{Float32}(zeros(Float32, seqg, nvg, dvg))
            _lq4_inf._cpu_gated_delta_rule!(ocpu, qg, kg, vg, gg, bg, scpu; l2norm=true, v_head_tiled=true)
            _lq4_ext._q4x_gdn_fast!(ogpu, _lq4_dev(qg), _lq4_dev(kg), _lq4_dev(vg), _lq4_dev(gg), _lq4_dev(bg), sgpu;
                                    l2norm=true, v_head_tiled=true)
            _lq4_check(worst, "gdn_fast dk=128 out", ogpu, ocpu)
            _lq4_check(worst, "gdn_fast dk=128 state", sgpu, scpu)

            zg = randn(rng, Float32, seqg, nvg * dvg)
            nwg = 1f0 .+ 0.1f0 .* randn(rng, Float32, dvg)
            mref = _lq4_inf._q4x_group_rms(reshape(permutedims(ocpu, (1, 3, 2)), seqg, nvg * dvg), dvg, nwg, cfg.eps, zg)
            mdev = Lava.LavaArray{Float32}(zeros(Float32, seqg, nvg * dvg))
            rpw = _lq4_ext._LQ8_LANES ÷ Int(Lava.device_subgroup_size())
            _lq4_ext._q4x_gdn_gnorm_sg_kernel!(_lq4_ext.KA.get_backend(ogpu))(
                mdev, ogpu, _lq4_dev(zg), _lq4_dev(nwg), nvg, dvg, seqg, Float32(cfg.eps), true;
                ndrange=_lq4_ext._LQ8_LANES * cld(seqg * nvg, rpw), workgroupsize=(_lq4_ext._LQ8_LANES,),
            )
            _lq4_check(worst, "gdn_gnorm_sg dv=128", mdev, mref)

            # GPU router split-k + top-k parity vs _moe_route_token!
            n_exp_r, ne_r, nu_r = 256, 2048, 8
            Rw = randn(rng, Float32, n_exp_r, ne_r) .* 0.1f0
            rt_dev = Lava.LavaArray{Float32}(vec(Matrix{Float32}(transpose(Rw))))
            for Tr in (1, 4, 8, 12, 16)
                xr = randn(rng, Float32, Tr, ne_r)
                xd = _lq4_dev(xr)
                xt = Tr >= 2 ? _lq4_ext._lq_get_xt(xd) : xd
                be_r = _lq4_ext.KA.get_backend(xd)
                need = Tr * (1 + 2 * nu_r)
                bar = Lava.LavaArray{UInt32}(undef, need; unified=true)
                host = Vector{UInt32}(undef, need)
                t0 = 1
                while t0 <= Tr
                    rem = Tr - t0 + 1
                    vb, step = (rem >= 16 || (rem >= 9 && Tr <= 16 && size(xt, 2) >= t0 + 15)) ? (Val(16), 16) :
                               rem >= 8 ? (Val(8), 8) :
                               rem >= 4 ? (Val(4), 4) :
                               rem >= 2 ? (Val(2), 2) : (Val(1), 1)
                    cnt = min(step, rem)
                    part = _lq4_ext._lq_scratch(Float32, :q4x_rt_part, (n_exp_r * 4 * step,))
                    lgt = _lq4_ext._lq_scratch(Float32, :q4x_rt_log, (n_exp_r * step,))
                    rpw_r = _lq4_ext._LQ8_LANES ÷ Int(Lava.device_subgroup_size())
                    _lq4_ext._q4x_f32_sk_xt_kernel!(be_r)(
                        part, rt_dev, xt, t0, ne_r, n_exp_r, vb, Val(4);
                        ndrange=_lq4_ext._LQ8_LANES * cld(n_exp_r * 4, rpw_r), workgroupsize=(_lq4_ext._LQ8_LANES,),
                    )
                    _lq4_ext._q4x_route_topk_kernel!(be_r)(
                        bar, lgt, part, n_exp_r, nu_r, t0, cnt, vb, Val(4);
                        ndrange=32 * cnt, workgroupsize=(32,),
                    )
                    t0 += step
                end
                Lava.copy_buffer!(:download, bar.buf[], Ptr{UInt8}(pointer(host)), need * 4; offset=bar.offset)
                ex_c = Matrix{Int}(undef, nu_r, Tr); wt_c = Matrix{Float32}(undef, nu_r, Tr)
                lg_c = Vector{Float32}(undef, n_exp_r); ord_c = Vector{Int}(undef, n_exp_r)
                for t in 1:Tr
                    _lq4_inf._moe_route_token!(ex_c, wt_c, t, xr, Rw, lg_c, ord_c, nu_r)
                    b = (t - 1) * (1 + 2 * nu_r)
                    @test host[b+1] == UInt32(1)
                    @test [Int(host[b+1+k]) for k in 1:nu_r] == ex_c[:, t]
                    @test maximum(abs, [reinterpret(Float32, host[b+1+nu_r+k]) for k in 1:nu_r] .- wt_c[:, t]) <= 1.0e-5
                end
            end
        end

        println("per-op worst relative errors:")
        _lq4_print(worst)
    end

    # Toy model on Lava against the CPU oracle: one prefill, decode steps and a
    # multi-token chunk, with state carried across all of them. Every tap the CPU
    # forward records must exist on the device, and each must match.
    @testset "qwen4exp toy forward on Lava vs CPU: all taps, residual, logits" begin
        cfg = _lq4_inf.qwen4exp_config(_q4x_toy_kv())
        m = _q4x_toy_model(cfg)
        dm = _lq4_inf.qwen4exp_device(_lq4_lava, m)
        chunks = ([5, 17, 2, 33, 8], [1], [4], [30, 2, 8, 21])
        cst = _lq4_inf.Qwen4expState(cfg)
        dst = _lq4_inf.qwen4exp_device_state(dm)
        worst = Dict{String,Float64}()
        for (i, toks) in enumerate(chunks)
            tc = Dict{String,Any}()
            td = Dict{String,Any}()
            rc = _lq4_inf.qwen4exp_forward!(m, cst, toks; taps=tc)
            rd = _lq4_inf.qwen4exp_forward!(dm, dst, toks; taps=td)
            missing_taps = setdiff(collect(keys(tc)), collect(keys(td)))
            @test isempty(missing_taps)
            isempty(missing_taps) || println("  chunk $i missing device taps: ", missing_taps)
            for k in keys(tc)
                haskey(td, k) && _lq4_check(worst, k, td[k], tc[k])
            end
            _lq4_check(worst, "residual", rd, rc)
            lc = _lq4_inf.qwen4exp_logits(m, rc; taps=nothing)
            ld = _lq4_inf.qwen4exp_logits(dm, rd; taps=nothing)
            _lq4_check(worst, "logits", reshape(ld, 1, :), reshape(lc, 1, :))
        end
        println("toy forward worst relative errors over ", length(chunks), " chunks:")
        _lq4_print(worst)
    end

    # Each control injects one wrong seam or drops the carried state. Its
    # residual must fall outside the bound, or the bound cannot catch that seam.
    @testset "negative controls must exceed tolerance" begin
        cfg = _lq4_inf.qwen4exp_config(_q4x_toy_kv())
        m = _q4x_toy_model(cfg)
        dm = _lq4_inf.qwen4exp_device(_lq4_lava, m)
        chunks = ([5, 17, 2, 33, 8], [1], [4], [30, 2, 8, 21])
        cst = _lq4_inf.Qwen4expState(cfg)
        refs = [Matrix{Float32}(_lq4_inf.qwen4exp_forward!(m, cst, toks)) for toks in chunks]

        function residual_worst(fault::Symbol; fresh::Bool=false)
            dst = _lq4_inf.qwen4exp_device_state(dm)
            worst = 0.0
            for (i, toks) in enumerate(chunks)
                fresh && (dst = _lq4_inf.qwen4exp_device_state(dm))
                rd = _lq4_inf.qwen4exp_forward!(dm, dst, toks; fault=fault)
                _, rel = _lq4_err(rd, refs[i])
                worst = max(worst, rel)
            end
            return worst
        end

        clean = residual_worst(:none)
        println("  control none: worst rel err ", clean)
        @test clean <= _LQ4_TOL
        for f in (:gdn_silu, :ple_dil1, :hc_swap, :hc_no_scale)
            w = residual_worst(f)
            println("  control ", f, ": worst rel err ", w)
            @test w > _LQ4_TOL
        end
        w = residual_worst(:none; fresh=true)
        println("  control fresh_state: worst rel err ", w)
        @test w > _LQ4_TOL
    end

    # Real model: gated on the environment variable, otherwise a named skip.
    @testset "real qwen4exp GGUF, 4 layers, all taps" begin
        path = get(ENV, "GESSO_QWEN4EXP_GGUF", "")
        if isempty(path) || !isfile(path)
            _skip("GESSO_QWEN4EXP_GGUF not set — real qwen4exp Lava block skipped")
        else
            nl = 4
            m = _lq4_inf.load_qwen4exp(path)
            cfg = m.cfg
            println("  dense-weight bytes before upload (", nl, " layers): ",
                _lq4_ext._q4x_dense_bytes(m, nl))
            # Q4_K and Q8_0 take the cpu-order kernels on Lava, which quantize
            # the activation to Q8_K / Q8_0 the way the CPU does. That rounding
            # turns a 6e-5 input difference into ~3e-3 at the output (measured
            # on blk.2.ssm_out), so a chained forward through them cannot be
            # held to 1e-4 by either side. The kernels are pinned against the
            # CPU on the real tensors instead, with no tolerance to speak of.
            cpu_order = (_lq4_inf.GGML_TYPE_Q4_K, _lq4_inf.GGML_TYPE_Q8_0)
            dense = String[]
            for name in keys(m.index)
                startswith(name, "blk.") || continue
                parse(Int, split(name, '.')[2]) < nl || continue
                occursin("_exps", name) && continue
                push!(dense, name)
            end
            ncpu = 0
            for name in sort(dense)
                h = _lq4_inf._q4x_w(m, name)
                (h isa _lq4_inf.QuantMatrix && h.ggml_type in cpu_order) || continue
                lq = _lq4_ext._lq_upload(h)
                for ntok in (1, 8)
                    x = randn(MersenneTwister(ntok), Float32, ntok, h.ne0)
                    yc = zeros(Float32, ntok, h.nrows)
                    _lq4_inf._quant_matmul!(yc, x, h)
                    yd = Lava.LavaArray{Float32}(zeros(Float32, ntok, h.nrows))
                    _lq4_ext._lq_matmul!(yd, _lq4_dev(x), lq)
                    err = maximum(abs.(Array(yd) .- yc)) / max(1.0f0, maximum(abs, yc))
                    @test err <= 1.0e-6
                    err > 1.0e-6 && println("  cpu-order mismatch ", name, " ntok=", ntok, ": ", err)
                end
                ncpu += 1
            end
            println("  cpu-order kernels checked against the CPU on ", ncpu, " real tensors")
            @test ncpu > 0
            # The chained forward runs exact against exact. The reference is
            # the CPU forward with every dense quantized projection dequantized
            # to F32. The device model dequantizes only the cpu-order kinds and
            # keeps the rest in GGUF bytes, whose Lava kernels take F32
            # activations and so compute the same exact product. Routed expert
            # banks run on the host in both forwards; both read one exact bank.
            # Half-precision matrices are left as loaded: the CPU widens them
            # to F32 exactly, and Lava decodes them in the kernel against F32
            # activations, so both sides compute the exact product.
            ref = _lq4_inf.Qwen4expModel(cfg, m.index, Dict{String,Any}())
            dev = _lq4_inf.Qwen4expModel(cfg, m.index, Dict{String,Any}())
            for name in dense
                h = _lq4_inf._q4x_w(m, name)
                (h isa _lq4_inf.QuantMatrix && !_lq4_inf._quant_half(h.ggml_type)) || continue
                w = _lq4_inf._quant_host_f32(h)
                ref.cache[name] = w
                h.ggml_type in cpu_order && (dev.cache[name] = w)
            end
            nbank = 0
            for name in keys(m.index)
                startswith(name, "blk.") && occursin("_exps", name) || continue
                parse(Int, split(name, '.')[2]) < nl || continue
                h = _lq4_inf._q4x_w(m, name)
                h isa _lq4_inf.GgufQuantSlice || continue
                ref.cache[name] = dev.cache[name] = _Lq4ExactBank(h)
                nbank += 1
            end
            @test nbank == 3nl
            dm = _lq4_inf.qwen4exp_device(_lq4_lava, dev)
            toks = [1 + (7i) % cfg.vocab for i in 0:7]
            cst = _lq4_inf.Qwen4expState(cfg)
            dst = _lq4_inf.qwen4exp_device_state(dm)
            tc = Dict{String,Any}()
            td = Dict{String,Any}()
            rc = _lq4_inf.qwen4exp_forward!(ref, cst, toks; n_layers=nl, taps=tc)
            rq = _lq4_inf.qwen4exp_forward!(m, _lq4_inf.Qwen4expState(cfg), toks; n_layers=nl)
            println("  CPU Q8_K-activation forward vs exact reference, residual rel err: ",
                _lq4_err(rq, rc)[2])
            rd = _lq4_inf.qwen4exp_forward!(dm, dst, toks; n_layers=nl, taps=td)
            worst = Dict{String,Float64}()
            @test isempty(setdiff(collect(keys(tc)), collect(keys(td))))
            for k in keys(tc)
                haskey(td, k) && _lq4_check(worst, k, td[k], tc[k])
            end
            _lq4_check(worst, "residual", rd, rc)
            # One decode step on the carried state: GDN, conv, KV and PLE history.
            for tok in ([toks[end] % cfg.vocab + 1], [3])
                rc = _lq4_inf.qwen4exp_forward!(ref, cst, tok; n_layers=nl)
                rd = _lq4_inf.qwen4exp_forward!(dm, dst, tok; n_layers=nl)
                _lq4_check(worst, "decode residual", rd, rc)
            end
            println("real model worst relative errors:")
            _lq4_print(worst)
        end
    end

    @testset "GESSO_DISABLE=hot_experts T=1 vs T=8 IQ3_XXS & F32 parity" begin
        rng = MersenneTwister(20261212)
        kv = _q4x_toy_kv()
        kv["qwen4exp.block_count"] = 1
        kv["qwen4exp.embedding_length"] = 256
        kv["qwen4exp.expert_count"] = 4
        kv["qwen4exp.expert_used_count"] = 2
        kv["qwen4exp.expert_feed_forward_length"] = 256
        kv["qwen4exp.expert_shared_feed_forward_length"] = 256
        kv["qwen4exp.ple.layers"] = Int[]
        cfg = _lq4_inf.qwen4exp_config(kv)
        NE, FF, NEXP = cfg.n_embd, 256, cfg.n_exp
        ty = _lq4_inf.GGML_TYPE_IQ3_XXS
        bsz = _lq4_inf._iq_block_bytes(ty)
        function mk_iq3xxs(ne0, ne1)
            bpe = div(ne0, 256) * ne1 * bsz
            raw = rand(rng, UInt8, NEXP * bpe)
            for blk in 0:(NEXP*div(ne0, 256)*ne1-1)
                bits = reinterpret(UInt16, Float16(0.002f0))
                raw[blk*bsz+1] = UInt8(bits & 0xff)
                raw[blk*bsz+2] = UInt8(bits >> 8)
            end
            return _lq4_inf.GgufQuantSlice(raw, 0, ty, NEXP, ne0, ne1, bpe, Int64(256))
        end
        cache = Dict{String,Any}(
            "blk.0.ffn_gate_inp.weight" => 0.2f0 .* randn(rng, Float32, NEXP, NE),
            "blk.0.ffn_gate_exps.weight" => mk_iq3xxs(NE, FF),
            "blk.0.ffn_up_exps.weight" => mk_iq3xxs(NE, FF),
            "blk.0.ffn_down_exps.weight" => mk_iq3xxs(FF, NE),
            "blk.0.ffn_gate_shexp.weight" => 0.05f0 .* randn(rng, Float32, FF, NE),
            "blk.0.ffn_up_shexp.weight" => 0.05f0 .* randn(rng, Float32, FF, NE),
            "blk.0.ffn_down_shexp.weight" => 0.05f0 .* randn(rng, Float32, NE, FF),
            "blk.0.ffn_gate_inp_shexp.weight" => 0.1f0 .* randn(rng, Float32, NE),
        )
        m = _lq4_inf.Qwen4expModel(cfg, Dict{String, Tuple{Any, _lq4_inf.GgufTensorInfo}}(), cache)
        dm = _lq4_inf.qwen4exp_device(_lq4_lava, m)
        xh = randn(rng, Float32, 8, NE) .* 0.1f0

        y_cpu_1, y_cpu_8 = withenv("GESSO_DISABLE" => "hot_experts") do
            @test !_lq4_ext._q4x_lhot_enabled()
            o1 = Array(_lq4_ext._q4x_dev_ffn(dm, 0, _lq4_dev(xh[1:1, :]), nothing))
            o8 = Array(_lq4_ext._q4x_dev_ffn(dm, 0, _lq4_dev(xh), nothing))
            o1, o8
        end
        @test maximum(abs, y_cpu_8[1, :] .- y_cpu_1[1, :]) < 1.0e-4

        # Red control: mutating row 1 input exceeds tolerance
        xh_bad = copy(xh); xh_bad[1, 1] += 1.0f0
        y_bad = withenv("GESSO_DISABLE" => "hot_experts") do
            Array(_lq4_ext._q4x_dev_ffn(dm, 0, _lq4_dev(xh_bad[1:1, :]), nothing))
        end
        @test maximum(abs, y_bad[1, :] .- y_cpu_1[1, :]) > 1.0e-4

        # Hot-experts GPU (cold/mixed and warm/hits) vs CPU F32 parity (< 1e-4)
        _lq4_ext.release_lava_hot_experts!()
        y_hot_1 = Array(_lq4_ext._q4x_dev_ffn(dm, 0, _lq4_dev(xh[1:1, :]), nothing))
        y_hot_8 = Array(_lq4_ext._q4x_dev_ffn(dm, 0, _lq4_dev(xh), nothing))
        y_hot_8_warm = Array(_lq4_ext._q4x_dev_ffn(dm, 0, _lq4_dev(xh), nothing))
        @test maximum(abs, y_hot_1[1, :] .- y_cpu_1[1, :]) < 1.0e-4
        @test maximum(abs, y_hot_8 .- y_cpu_8) < 1.0e-4
        @test maximum(abs, y_hot_8_warm .- y_cpu_8) < 1.0e-4
        _lq4_ext.release_lava_hot_experts!()
    end

    @testset "fused Q8_0 hc_mix (T = 1, 2, 4, 8, 12) + dense u32 IQ3_S/IQ2_S/IQ3_XXS GEMV parity" begin
        rng = MersenneTwister(20261213)
        NE, HC = 2048, 4
        function mk_q8_hc(ne0, nrows)
            nb = ne0 >> 5
            raw = rand(rng, UInt8, nrows * nb * 34)
            for blk in 0:(nrows*nb-1)
                off = blk * 34
                bits = reinterpret(UInt16, Float16(0.01f0))
                raw[off+1] = UInt8(bits & 0xff); raw[off+2] = UInt8(bits >> 8)
            end
            qm = _lq4_inf.QuantMatrix(raw, 0, _lq4_inf.GGML_TYPE_Q8_0, ne0, nrows, nb * 34, Int64(32))
            return _lq4_ext._lq_upload(qm)
        end
        dn_w = mk_q8_hc(NE * HC, 260)
        up_w = mk_q8_hc(256, NE * HC)
        nw = _lq4_dev(randn(rng, Float32, NE * HC) .* 0.1f0 .+ 1.0f0)
        be = _lq4_ext.KA.get_backend(nw)
        for Th in (1, 2, 4, 8, 12)
            x = _lq4_dev(randn(rng, Float32, Th, NE * HC) .* 0.2f0)
            xn = Lava.LavaArray{Float32}(undef, Th, NE * HC)
            di = Lava.LavaArray{Float32}(undef, Th, 260)
            lo_ref = Lava.LavaArray{Float32}(undef, Th, 256)
            inj_ref = Lava.LavaArray{Float32}(undef, Th, HC)
            gate = Lava.LavaArray{Float32}(undef, Th, NE * HC)
            mix_ref = Lava.LavaArray{Float32}(undef, Th, NE)
            _lq4_ext._q4x_dev_group_rms!(xn, x, NE, nw, 1.0f-6)
            xt1 = Th >= 2 ? _lq4_ext._lq_get_xt(xn) : xn
            _lq4_ext._q4x_gemm!(di, xn, dn_w; xt=xt1)
            _lq4_ext._q4x_run!(_lq4_ext._q4x_hc_split_silu_kernel!, di, Th * 260, lo_ref, inj_ref, di, 256, HC, Th)
            xt2 = Th >= 2 ? _lq4_ext._lq_get_xt(lo_ref) : lo_ref
            _lq4_ext._q4x_gemm!(gate, lo_ref, up_w; xt=xt2)
            _lq4_ext._q4x_run!(_lq4_ext._q4x_hc_mix_kernel!, mix_ref, Th * NE, mix_ref, xn, gate, Th, NE, HC)

            lo_new = Lava.LavaArray{Float32}(undef, Th, 256)
            inj_new = Lava.LavaArray{Float32}(undef, Th, HC)
            mix_new = Lava.LavaArray{Float32}(undef, Th, NE)
            _lq4_ext._q4x_dev_group_rms!(xn, x, NE, nw, 1.0f-6)
            if Th == 1
                rpw = _lq4_ext._LQ8_LANES ÷ 32
                _lq4_ext._q4x_hc_dn_inj_split_q8_t1_kernel!(be)(lo_new, inj_new, dn_w.qs, dn_w.d, xn, 256, HC, NE * HC, 260;
                    ndrange=_lq4_ext._LQ8_LANES * cld(260, rpw), workgroupsize=(_lq4_ext._LQ8_LANES,))
                _lq4_ext._q4x_hc_up_mix_q8_t1_kernel!(be)(mix_new, up_w.qs, up_w.d, lo_new, xn, NE, HC;
                    ndrange=_lq4_ext._LQ8_LANES * cld(NE, rpw), workgroupsize=(_lq4_ext._LQ8_LANES,))
            else
                t0 = 1
                while t0 <= Th
                    rem = Th - t0 + 1
                    tb = rem <= 4 ? Val(4) : Val(8)
                    step = rem <= 4 ? 4 : 8
                    _lq4_ext._q4x_hc_dn_inj_split_q8_shmem_kernel!(be)(lo_new, inj_new, dn_w.qs, dn_w.d, xn, 256, HC, NE * HC, 260, Th, t0, tb;
                        ndrange=256 * cld(260, 8), workgroupsize=(256,))
                    _lq4_ext._q4x_hc_up_mix_q8_shmem_kernel!(be)(mix_new, up_w.qs, up_w.d, lo_new, xn, NE, HC, Th, t0, tb;
                        ndrange=256 * cld(NE, 8), workgroupsize=(256,))
                    t0 += step
                end
            end
            Lava.KernelAbstractions.synchronize(_lq4_ext.KALava())
            @test maximum(abs, Array(lo_new) .- Array(lo_ref)) < 1.0e-4
            @test maximum(abs, Array(inj_new) .- Array(inj_ref)) < 1.0e-4
            @test maximum(abs, Array(mix_new) .- Array(mix_ref)) < 1.0e-4
        end

        for (ty, bsz) in ((_lq4_inf.GGML_TYPE_IQ3_S, 110), (_lq4_inf.GGML_TYPE_IQ2_S, 82), (_lq4_inf.GGML_TYPE_IQ3_XXS, 98))
            ne0, nrows = 512, 64
            rb = (ne0 >> 8) * bsz
            raw = rand(rng, UInt8, nrows * rb)
            for blk in 0:(nrows*(ne0>>8)-1)
                bits = reinterpret(UInt16, Float16(0.01f0))
                raw[blk*bsz+1] = UInt8(bits & 0xff); raw[blk*bsz+2] = UInt8(bits >> 8)
            end
            qm = _lq4_inf.QuantMatrix(raw, 0, ty, ne0, nrows, rb, Int64(256))
            W64 = Float64.(_lq4_inf._quant_host_f32(qm))
            dq = _lq4_ext._lq_upload(qm)
            @test dq.data_u32 !== nothing
            for Td in (1, 4, 8)
                X = randn(rng, Float32, Td, ne0) .* 0.1f0
                Y = Lava.LavaArray{Float32}(zeros(Float32, Td, nrows))
                _lq4_ext._lq_matmul_fast!(Y, _lq4_dev(X), dq)
                Lava.KernelAbstractions.synchronize(_lq4_ext.KALava())
                ref = Float64.(X) * transpose(W64)
                @test maximum(abs, Float64.(Array(Y)) .- ref) <= 1.0e-3 * max(1.0, maximum(abs, ref))
            end
        end
    end

    @testset "Unlock 1+2: GESSO_NCMOE static split + Lava.capture T=1 parity & submit/flush counters" begin
        cfg = _lq4_inf.qwen4exp_config(_q4x_toy_kv())
        m = _q4x_toy_model(cfg)
        dm = _lq4_inf.qwen4exp_device(_lq4_lava, m)
        cst = _lq4_inf.Qwen4expState(cfg)
        dst = _lq4_inf.qwen4exp_device_state(dm)

        # Prefill 3 tokens, then decode 4 T=1 tokens under GESSO_NCMOE + Lava.capture
        old_ncmoe = get(ENV, "GESSO_NCMOE", nothing)
        old_cap = get(ENV, "GESSO_Q4X_CAPTURE", nothing)
        try
            ENV["GESSO_NCMOE"] = "2"
            ENV["GESSO_Q4X_CAPTURE"] = "1"
            prefill = [5, 17, 2]
            rc0 = _lq4_inf.qwen4exp_forward!(m, cst, prefill)
            rd0 = _lq4_inf.qwen4exp_forward!(dm, dst, prefill)
            _, rel0 = _lq4_err(rd0, rc0)
            @test rel0 <= 1.0e-4

            ctx = Lava.vk_context()
            for (step, tok) in enumerate((1, 4, 30, 8))
                sub0 = ctx.diag.submit_counter[]
                fl0 = ctx.diag.flush_counter[]
                dp0 = ctx.diag.total_dispatches[]
                rc = _lq4_inf.qwen4exp_forward!(m, cst, [tok])
                rd = _lq4_inf.qwen4exp_forward!(dm, dst, [tok])
                lc = _lq4_inf.qwen4exp_logits(m, rc)
                ld = _lq4_inf.qwen4exp_logits(dm, rd)
                _, rel_r = _lq4_err(rd, rc)
                _, rel_l = _lq4_err(reshape(ld, 1, :), reshape(lc, 1, :))
                @test rel_r <= 1.0e-4
                @test rel_l <= 1.0e-4
                @test argmax(ld) == argmax(lc)
                if step >= 2
                    # Captured replay emits 0 layer dispatches (only 1 copy + logits!)
                    @test dst.t1_cap isa _lq4_ext.Q4XT1Capture
                    @test ctx.diag.flush_counter[] > fl0
                    @test ctx.diag.submit_counter[] >= sub0
                    @test (ctx.diag.total_dispatches[] - dp0) <= 16
                end
            end

            # Goblin P1 guard: when st.pos >= max_ctx (qsa_top_k), _q4x_build_t1_capture! returns nothing cleanly
            dst_oob = _lq4_inf.qwen4exp_device_state(dm)
            dst_oob.pos = max(cfg.qsa_top_k, 2048)
            @test _lq4_ext._q4x_build_t1_capture!(dm, dst_oob, cfg.n_layer, 2, 0) === nothing
        finally
            old_ncmoe === nothing ? delete!(ENV, "GESSO_NCMOE") : (ENV["GESSO_NCMOE"] = old_ncmoe)
            old_cap === nothing ? delete!(ENV, "GESSO_Q4X_CAPTURE") : (ENV["GESSO_Q4X_CAPTURE"] = old_cap)
        end
    end
end
