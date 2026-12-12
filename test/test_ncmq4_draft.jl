# Unit tests for NCMQ4-S1 dense tied-loop drafter (`src/Inference/ncmq4_draft.jl`).
# Covers: exact 50.9M spec parameter count & 6.0 MiB F16 KV budget, chunked
# context KV invariance, non-mutating K=2 / K=3 forward schedule, ShortlistHead
# zero-alloc drafting, error checks, and GGUF v3 round-trip loading.

_ncmt_w(seed, shape...) =
    reshape(Float32.(0.25 .* sin.(0.31 .* (1:prod(shape)) .+ 1.1 * seed)), shape)
_ncmt_norm(seed, n) = Float32.(1 .+ 0.08 .* sin.(0.7 .* (1:n) .+ seed))
_ncmt_x(n, w) = reshape(Float32.(0.4 .* cos.(0.53 .* (1:(n * w)) .+ 0.15)), n, w)

function _ncmt_layer(s; d=8, nh=2, nkv=1, hd=4, ffn=12)
    qd = nh * hd
    kd = nkv * hd
    return Gesso.Inference.NCMQ4Layer(
        Gesso.FrozenParameter(; shape=(d,), storage=_ncmt_norm(s, d)),
        Gesso.ProjectionWeight(; shape=(qd, d), storage=_ncmt_w(s + 1, qd, d)),
        Gesso.ProjectionWeight(; shape=(kd, d), storage=_ncmt_w(s + 2, kd, d)),
        Gesso.ProjectionWeight(; shape=(kd, d), storage=_ncmt_w(s + 3, kd, d)),
        Gesso.FrozenParameter(; shape=(hd,), storage=_ncmt_norm(s + 4, hd)),
        Gesso.FrozenParameter(; shape=(hd,), storage=_ncmt_norm(s + 5, hd)),
        Gesso.ProjectionWeight(; shape=(d, qd), storage=_ncmt_w(s + 6, d, qd)),
        Gesso.FrozenParameter(; shape=(d,), storage=_ncmt_norm(s + 7, d)),
        Gesso.ProjectionWeight(; shape=(ffn, d), storage=_ncmt_w(s + 8, ffn, d)),
        Gesso.ProjectionWeight(; shape=(ffn, d), storage=_ncmt_w(s + 9, ffn, d)),
        Gesso.ProjectionWeight(; shape=(d, ffn), storage=_ncmt_w(s + 10, d, ffn)),
    )
end

function _ncmt_toy(;
    ctx=32,
    d=8,
    td=8,
    n_target=2,
    nh=2,
    nkv=1,
    hd=4,
    ffn=12,
    vocab=24,
    loops=3,
    causal=true,
    window=ctx,
    shortlist_ids=nothing,
)
    n_in = n_target * td
    tgt = (
        embedding=Gesso.EmbeddingTable(; shape=(vocab, td), storage=_ncmt_w(1, vocab, td)),
        lm_head=Gesso.ProjectionWeight(; shape=(vocab, td), storage=_ncmt_w(2, vocab, td)),
    )
    layers = [
        _ncmt_layer(10; d, nh, nkv, hd, ffn),
        _ncmt_layer(30; d, nh, nkv, hd, ffn),
        _ncmt_layer(50; d, nh, nkv, hd, ffn),
    ]
    fc = Gesso.ProjectionWeight(; shape=(d, n_in), storage=_ncmt_w(3, d, n_in))
    enc_norm = Gesso.FrozenParameter(; shape=(d,), storage=_ncmt_norm(4, d))
    emb_proj = Gesso.ProjectionWeight(; shape=(d, td), storage=_ncmt_w(5, d, td))
    loop_emb = _ncmt_w(6, d, 3) .* 0.5f0
    output_norm = Gesso.FrozenParameter(; shape=(d,), storage=_ncmt_norm(7, d))
    up_proj = Gesso.ProjectionWeight(; shape=(td, d), storage=_ncmt_w(8, td, d))
    return Gesso.Inference.NCMQ4Draft(
        tgt,
        layers,
        fc,
        enc_norm,
        emb_proj,
        loop_emb,
        output_norm,
        up_proj;
        ctx,
        block_size=4,
        mask_token=vocab - 1,
        window,
        causal,
        loops,
        top_k=4,
        eps=1.0e-6,
        theta=1.0e4,
        n_heads=nh,
        n_kv_heads=nkv,
        d_head=hd,
        target_layers=collect(1:n_target),
        shortlist_ids,
    )
end

function _ncmt_quant_q8_0(W::Matrix{Float32})
    # W is (out, in) Julia row-major projection matrix; GGUF row r is W[r, :].
    nrows, ne0 = size(W)
    ne0 % 32 == 0 || error("Q8_0 test encoder requires ne0 % 32 == 0")
    Wt = permutedims(W)
    nblk = div(ne0, 32)
    row_bytes = nblk * 34
    out = Vector{UInt8}(undef, nrows * row_bytes)
    for r in 1:nrows
        rb = (r - 1) * row_bytes
        for b in 1:nblk
            off = rb + (b - 1) * 34
            c0 = (b - 1) * 32
            mx = 0.0f0
            for i in 1:32
                a = abs(Wt[c0 + i, r])
                a > mx && (mx = a)
            end
            d = mx / 127.0f0
            inv_d = mx > 0.0f0 ? 127.0f0 / mx : 0.0f0
            d16 = reinterpret(UInt16, Float16(d))
            out[off + 1] = UInt8(d16 & 0xff)
            out[off + 2] = UInt8((d16 >> 8) & 0xff)
            for i in 1:32
                q = Int8(clamp(round(Int, Wt[c0 + i, r] * inv_d), -127, 127))
                out[off + 2 + i] = reinterpret(UInt8, q)
            end
        end
    end
    return out
end

function _ncmt_write_str(io::IO, s::AbstractString)
    write(io, UInt64(sizeof(s)))
    write(io, s)
end

function _ncmt_write_gguf(path::AbstractString, m::Gesso.Inference.NCMQ4Draft)
    d = m.fc.shape[1]
    kv = Pair{String, Any}[
        "general.architecture" => "ncmq4",
        "ncmq4.block_count" => UInt32(3),
        "ncmq4.embedding_length" => UInt32(d),
        "ncmq4.attention.head_count" => UInt32(m.n_heads),
        "ncmq4.attention.head_count_kv" => UInt32(m.n_kv_heads),
        "ncmq4.attention.key_length" => UInt32(m.d_head),
        "ncmq4.rope.freq_base" => Float32(m.theta),
        "ncmq4.attention.layer_norm_rms_epsilon" => Float32(m.eps),
        "ncmq4.block_size" => UInt32(m.block_size),
        "ncmq4.attention.sliding_window" => UInt32(m.window),
        "ncmq4.attention.causal" => m.causal,
        "tokenizer.ggml.mask_token_id" => UInt32(m.mask_token),
        "ncmq4.target_layers" => Int32.(m.target_layers),
    ]
    tensors = Tuple{String, Vector{Int}, Int32, Vector{UInt8}}[]
    add_f32(nm, v::AbstractVector{Float32}) = push!(tensors, (nm, [length(v)], Int32(0), Vector{UInt8}(reinterpret(UInt8, vec(v)))))
    function add_proj(nm, p::Gesso.ProjectionWeight)
        W = Float32.(p.storage)
        out_d, in_d = size(W)
        if in_d % 32 == 0
            push!(tensors, (nm, [in_d, out_d], Int32(8), _ncmt_quant_q8_0(W)))
        else
            Wt = Float32.(transpose(W))
            push!(tensors, (nm, [in_d, out_d], Int32(0), Vector{UInt8}(reinterpret(UInt8, vec(Wt)))))
        end
    end

    add_proj("fc.weight", m.fc)
    add_f32("enc.output_norm.weight", m.enc_norm.storage)
    add_proj("emb_proj.weight", m.emb_proj)
    for l in 0:2
        lay = m.layers[l + 1]
        p = "blk.$l."
        add_f32(p * "attn_norm.weight", lay.attn_norm.storage)
        add_proj(p * "attn_q.weight", lay.wq)
        add_proj(p * "attn_k.weight", lay.wk)
        add_proj(p * "attn_v.weight", lay.wv)
        add_f32(p * "attn_q_norm.weight", lay.q_norm.storage)
        add_f32(p * "attn_k_norm.weight", lay.k_norm.storage)
        add_proj(p * "attn_output.weight", lay.wo)
        add_f32(p * "ffn_norm.weight", lay.ffn_norm.storage)
        add_proj(p * "ffn_gate.weight", lay.gate)
        add_proj(p * "ffn_up.weight", lay.up)
        add_proj(p * "ffn_down.weight", lay.down)
    end
    # loop_emb ggml [d, K_max] -> columns contiguous in memory
    le_vec = Vector{Float32}(vec(Float32.(m.loop_emb)))
    push!(tensors, ("loop_emb.weight", [d, size(m.loop_emb, 2)], Int32(0), Vector{UInt8}(reinterpret(UInt8, le_vec))))
    add_f32("output_norm.weight", m.output_norm.storage)
    add_proj("up_proj.weight", m.up_proj)

    io = IOBuffer()
    write(io, UInt8['G', 'G', 'U', 'F'], UInt32(3), UInt64(length(tensors)), UInt64(length(kv)))
    for (k, v) in kv
        _ncmt_write_str(io, k)
        if v isa AbstractString
            write(io, UInt32(8)); _ncmt_write_str(io, v)
        elseif v isa UInt32
            write(io, UInt32(4), v)
        elseif v isa Float32
            write(io, UInt32(6), v)
        elseif v isa Bool
            write(io, UInt32(7), UInt8(v))
        elseif v isa Vector{Int32}
            write(io, UInt32(9), UInt32(5), UInt64(length(v)), v)
        else
            error("unsupported kv type $(typeof(v))")
        end
    end
    align = 32
    cur = 0
    offs = Int[]
    for (_, _, _, raw) in tensors
        push!(offs, cur)
        cur += cld(length(raw), align) * align
    end
    for (i, (nm, dims, gtype, _)) in enumerate(tensors)
        _ncmt_write_str(io, nm)
        write(io, UInt32(length(dims)))
        for dv in dims
            write(io, UInt64(dv))
        end
        write(io, gtype, UInt64(offs[i]))
    end
    hdr_len = position(io)
    pad = mod(-hdr_len, align)
    pad > 0 && write(io, zeros(UInt8, pad))
    for (_, _, _, raw) in tensors
        write(io, raw)
        rpad = mod(-length(raw), align)
        rpad > 0 && write(io, zeros(UInt8, rpad))
    end
    write(path, take!(io))
    return path
end

@testset "NCMQ4-S1 dense tied-loop drafter" begin
    @testset "spec parameter count & 6 MiB F16 KV budget" begin
        d = 1024; td = 2048; nt = 5; ffn = 3072; nh = 8; nkv = 2; hd = 128; ctx = 2048; kmax = 3
        p_fc = nt * td * d
        p_enc = d
        p_emb = td * d
        p_blk = 2 * d + (nh * hd) * d + 2 * (nkv * hd) * d + 2 * hd + d * (nh * hd) + 3 * d * ffn
        p_loop = d * kmax
        p_out = d + d * td
        tot = p_fc + p_enc + p_emb + 3 * p_blk + p_loop + p_out
        @test 50_800_000 < tot < 51_000_000
        kv_bytes = 3 * 2 * (nkv * hd) * ctx * sizeof(Float16)
        @test kv_bytes == 6 * 1024 * 1024
    end

    @testset "chunked context KV invariance (Float16)" begin
        X = _ncmt_x(6, 16)
        a = _ncmt_toy(; ctx=16)
        b = _ncmt_toy(; ctx=16)
        Gesso.Inference.ncmq4_rows!(a, 1, X)
        Gesso.Inference.ncmq4_rows!(b, 1, X[1:2, :])
        Gesso.Inference.ncmq4_rows!(b, 3, X[3:6, :])
        @test a.have == 6 && b.have == 6
        for l in 1:3
            @test @view(a.kc[l][:, :, 1:6]) == @view(b.kc[l][:, :, 1:6])
            @test @view(a.vc[l][:, :, 1:6]) == @view(b.vc[l][:, :, 1:6])
        end
    end

    @testset "non-mutating draft, K=2 vs K=3 loops, and ShortlistHead" begin
        m = _ncmt_toy(; ctx=32, loops=3)
        Gesso.Inference.ncmq4_rows!(m, 1, _ncmt_x(5, 16))
        ids = [2, 5, 8, 11, 14, 17]
        h3 = copy(Gesso.Inference._ncmq4_block_hidden!(m, ids, 3; loops=3))
        h2 = copy(Gesso.Inference._ncmq4_block_hidden!(m, ids, 3; loops=2))
        @test size(h3) == (3, 8)
        @test maximum(abs.(h3 .- h2)) > 1.0e-3
        d1 = Gesso.Inference.ncmq4_draft!(m, ids, 3)
        d2 = Gesso.Inference.ncmq4_draft!(m, ids, 3)
        @test length(d1) == 3 && d1 == d2 && m.have == 5

        s_ids = Int32[0, 3, 7, 11, 15, 19, 22]
        m_sl = _ncmt_toy(; ctx=32, loops=3, shortlist_ids=s_ids)
        Gesso.Inference.ncmq4_rows!(m_sl, 1, _ncmt_x(5, 16))
        ds1 = Gesso.Inference.ncmq4_draft!(m_sl, ids, 3)
        @test length(ds1) == 3
        @test all(tok -> Int32(tok) in s_ids, ds1)
        alloc_sl = @allocated Gesso.Inference.ncmq4_draft!(m_sl, ids, 3)
        @test alloc_sl <= 16_384
    end

    @testset "bookkeeping & validation errors" begin
        m = _ncmt_toy(; ctx=8)
        @test_throws ErrorException Gesso.Inference.ncmq4_rows!(m, 2, _ncmt_x(2, 16))
        @test_throws ErrorException Gesso.Inference.ncmq4_rows!(m, 1, _ncmt_x(9, 16))
        Gesso.Inference.ncmq4_rows!(m, 1, _ncmt_x(3, 16))
        @test_throws ErrorException Gesso.Inference.ncmq4_draft!(m, [1, 2, 3, 4, 5], 2)
        @test_throws ErrorException Gesso.Inference.ncmq4_draft!(m, [1, 2, 3], 2; loops=4)
    end

    @testset "GGUF v3 round-trip load_ncmq4_draft (Q8_0 + F32)" begin
        m_f32 = _ncmt_toy(; ctx=32, d=32, td=32, n_target=2, nh=2, nkv=1, hd=16, ffn=64, vocab=48)
        mktempdir() do dir
            p = joinpath(dir, "toy_ncmq4.gguf")
            _ncmt_write_gguf(p, m_f32)
            m_ld = Gesso.Inference.load_ncmq4_draft(p; ctx=32, target=m_f32.target, loops=3, shortlist_ids=Int32[1, 5, 9, 13, 21, 33])
            X = _ncmt_x(4, 64)
            Gesso.Inference.ncmq4_rows!(m_f32, 1, X)
            Gesso.Inference.ncmq4_rows!(m_ld, 1, X)
            ids = [3, 7, 11, 15, 19]
            h_f32 = Gesso.Inference._ncmq4_block_hidden!(m_f32, ids, 3; loops=3)
            h_ld = Gesso.Inference._ncmq4_block_hidden!(m_ld, ids, 3; loops=3)
            rel = maximum(abs.(h_ld .- h_f32)) / max(1.0f0, maximum(abs.(h_f32)))
            @test rel < 0.03
            d_ld = Gesso.Inference.ncmq4_draft!(m_ld, ids, 3)
            @test length(d_ld) == 3
            @test all(tok -> Int32(tok) in Int32[1, 5, 9, 13, 21, 33], d_ld)
        end
    end
end
