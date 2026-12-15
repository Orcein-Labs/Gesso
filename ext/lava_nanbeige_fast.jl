# Fast Lava-captured runner for Nanbeige looped GQA (RMSNorm + GQA + SwiGLU + NEOX RoPE + num_loops).
#
# Uses the same (dim, T) ["NT"] column-major layout and BAR-mapped ctrl_buf as
# LavaLFMFastRunner so every kernel (GEMV, GateUpSwiGLU, RMSNorm, RoPE+KV,
# Split-Attn, Argmax) runs coalesced inside Lava.capture/replay! with zero host
# allocations during decode and zero per-op vkWaitSemaphores.
#
# When token embeddings stay on host (untied GGUF QuantMatrix), `_nanbeige_run_capture!`
# dequantizes only the `T` requested rows directly into BAR-mapped `mixed_buf`
# (`unified=true`) before replay, saving ~350 MiB of VRAM with zero extra fields.

@kernel cpu=false function _nb_copy_nt_kernel!(dst, @Const(src), total::Int)
    idx = @index(Global, Linear)
    if idx <= total
        @inbounds dst[idx] = src[idx]
    end
end

mutable struct LavaNanbeigeFastRunner{M, TN, EH}
    model::M
    tensors::TN
    dim::Int
    ff_dim::Int
    n_heads::Int
    n_kv_heads::Int
    d_head::Int
    group::Int
    vocab::Int
    max_ctx::Int
    eps::Float32
    interleaved::Bool
    has_final_rms::Bool
    sandwich_norm::Bool
    n_layers::Int

    # Control BAR slab (`unified=true`) + CPU pointers
    ctrl_buf::Lava.LavaArray{Int32, 1}
    ctrl_ptr::Ptr{Int32}

    # Device KV cache: (d_head, n_kv_heads, max_ctx + Tmax) Float16 per logical layer
    kc::Vector{Union{Nothing, Lava.LavaArray{Float16, 3}}}
    vc::Vector{Union{Nothing, Lava.LavaArray{Float16, 3}}}

    # Compatibility fields matching LavaLFMFastRunner caller/cleanup protocol
    hist::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}}
    hist_snap::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}}
    conv_bcx::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}}
    attn_rms::Vector{Lava.LavaArray{Float32, 1}}
    ffn_rms::Vector{Lava.LavaArray{Float32, 1}}
    attn_post_rms::Vector{Union{Nothing, Lava.LavaArray{Float32, 1}}}
    ffn_post_rms::Vector{Union{Nothing, Lava.LavaArray{Float32, 1}}}
    q_norm::Vector{Union{Nothing, Lava.LavaArray{Float32, 1}}}
    k_norm::Vector{Union{Nothing, Lava.LavaArray{Float32, 1}}}
    wshort_conv::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}}
    wattn_head_gate_t::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}}
    final_rms::Union{Nothing, Lava.LavaArray{Float32, 1}}
    loop_end_rms::Vector{Bool}

    # Embedding source: device LavaBlockQuant OR host QuantMatrix/transposed F32 via BAR mixed_buf
    emb_quant::Union{Nothing, LavaBlockQuant}
    emb_host::EH
    emb_ptr::Ptr{Float32}

    # Precomputed RoPE cos/sin tables (half, max_ctx)
    rope_cos::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}}
    rope_sin::Vector{Union{Nothing, Lava.LavaArray{Float32, 2}}}
    rope_rd::Vector{Int}
    attn_window::Vector{Int}

    # Scratch buffers sized for Tmax=_LFM_FAST_MAX_T (16)
    h_buf::Lava.LavaArray{Float32, 1}
    normed_buf::Lava.LavaArray{Float32, 1}
    q_buf::Lava.LavaArray{Float32, 1}
    k_buf::Lava.LavaArray{Float32, 1}
    v_buf::Lava.LavaArray{Float32, 1}
    a_buf::Lava.LavaArray{Float32, 1}
    gh_buf::Lava.LavaArray{Float32, 1}
    sub_buf::Lava.LavaArray{Float32, 1}
    ffn_act_buf::Lava.LavaArray{Float32, 1}
    ffn_gate_buf::Lava.LavaArray{Float32, 1}
    ffn_up_buf::Lava.LavaArray{Float32, 1}
    mixed_buf::Lava.LavaArray{Float32, 1} # unified=true BAR staging buffer for host embeddings
    logits_buf::Lava.LavaArray{Float32, 1}
    attn_part_buf::Lava.LavaArray{Float32, 4}
    argmax_val::Lava.LavaArray{Float32, 3}
    argmax_idx::Lava.LavaArray{Int32, 3}
    q81_q_buf::Lava.LavaArray{UInt32, 1}
    q81_ds_buf::Lava.LavaArray{Float32, 1}
    use_q81::Bool

    captures::Dict{Tuple{Int, Bool}, Lava.CapturedSequence}
    pos::Int
end

function LavaNanbeigeFastRunner(model, tensors; max_ctx::Int=2048)
    spec = tensors.spec
    spec.attention_bias && error("LavaNanbeigeFastRunner: attention_bias is not supported")
    spec.mlp_bias && error("LavaNanbeigeFastRunner: mlp_bias is not supported")
    Gesso.Inference._spec_has_feature(tensors, :embedding_scale) &&
        error("LavaNanbeigeFastRunner: embedding_scale is not supported")

    dim = model.embedding.dim
    ff_dim = model.blocks[1].ffn.hidden
    n_heads = model.blocks[1].attention.n_heads
    n_kv_heads = model.blocks[1].attention.n_kv_heads
    d_head = Int(spec.head_dim)
    d_head == 128 || error("LavaNanbeigeFastRunner requires d_head == 128, got $d_head")
    group = n_heads ÷ n_kv_heads
    vocab = model.vocab_size
    eps = Float32(spec.rms_norm_eps)
    interleaved = Gesso.Inference._tensors_rope_interleaved(tensors)
    has_final_rms = haskey(tensors, :final_rms) && tensors.final_rms !== nothing
    n_layers = length(tensors.blocks)

    ctrl_buf = Lava.LavaArray{Int32, 1}(undef, _LFM_FAST_CTRL_LEN; unified=true)
    ctrl_ptr = Ptr{Int32}(ctrl_buf.buf[].mapped_ptr + ctrl_buf.offset)
    ctrl_ptr != Ptr{Int32}(0) || error("LavaNanbeigeFastRunner: BAR ctrl_buf not host-mapped")

    kc = Union{Nothing, Lava.LavaArray{Float16, 3}}[nothing for _ in 1:n_layers]
    vc = Union{Nothing, Lava.LavaArray{Float16, 3}}[nothing for _ in 1:n_layers]
    hist = Union{Nothing, Lava.LavaArray{Float32, 2}}[nothing for _ in 1:n_layers]
    hist_snap = Union{Nothing, Lava.LavaArray{Float32, 2}}[]
    conv_bcx = Union{Nothing, Lava.LavaArray{Float32, 2}}[]

    attn_rms = Vector{Lava.LavaArray{Float32, 1}}(undef, n_layers)
    ffn_rms = Vector{Lava.LavaArray{Float32, 1}}(undef, n_layers)
    attn_post_rms = Union{Nothing, Lava.LavaArray{Float32, 1}}[]
    ffn_post_rms = Union{Nothing, Lava.LavaArray{Float32, 1}}[]
    q_norm = Union{Nothing, Lava.LavaArray{Float32, 1}}[nothing for _ in 1:n_layers]
    k_norm = Union{Nothing, Lava.LavaArray{Float32, 1}}[nothing for _ in 1:n_layers]
    wshort_conv = Union{Nothing, Lava.LavaArray{Float32, 2}}[]
    wattn_head_gate_t = Union{Nothing, Lava.LavaArray{Float32, 2}}[nothing for _ in 1:n_layers]
    loop_end_rms = falses(n_layers)

    rope_cos = Union{Nothing, Lava.LavaArray{Float32, 2}}[nothing for _ in 1:n_layers]
    rope_sin = Union{Nothing, Lava.LavaArray{Float32, 2}}[nothing for _ in 1:n_layers]
    rope_rd = zeros(Int, n_layers)
    attn_window = zeros(Int, n_layers)

    rope_cache = Dict{Any, Tuple{Lava.LavaArray{Float32, 2}, Lava.LavaArray{Float32, 2}, Int}}()
    for (bi, bt) in enumerate(tensors.blocks)
        Gesso.Inference._block_mixer(bt) === :short_convolution &&
            error("LavaNanbeigeFastRunner: unexpected short_convolution block at $bi")
        haskey(bt, :sandwich_norm) &&
            error("LavaNanbeigeFastRunner: sandwich_norm is not supported")
        haskey(bt, :wattn_head_gate) &&
            error("LavaNanbeigeFastRunner: wattn_head_gate is not supported")

        attn_rms[bi] = _lfm_dev_f32(bt.attn_rms)
        ffn_rms[bi] = _lfm_dev_f32(bt.ffn_rms)
        kc[bi] = Lava.zeros(Float16, d_head, n_kv_heads, max_ctx + _LFM_FAST_MAX_T)
        vc[bi] = Lava.zeros(Float16, d_head, n_kv_heads, max_ctx + _LFM_FAST_MAX_T)
        haskey(bt, :wq_norm) && (q_norm[bi] = _lfm_dev_f32(bt.wq_norm))
        haskey(bt, :wk_norm) && (k_norm[bi] = _lfm_dev_f32(bt.wk_norm))
        haskey(bt, :loop_end_rms) && (loop_end_rms[bi] = Bool(bt.loop_end_rms))

        attn_window[bi] = Gesso.Inference._block_window(bt)
        rl = haskey(bt, :rope_layer) ? bt.rope_layer : nothing
        rkey = (attn_window[bi] > 0, rl === nothing ? nothing : rl.theta)
        rc, rs, rd = get!(rope_cache, rkey) do
            _lfm_build_rope_tables(bt, spec, d_head, max_ctx)
        end
        rope_cos[bi] = rc
        rope_sin[bi] = rs
        rope_rd[bi] = rd
    end
    final_rms = has_final_rms ? _lfm_dev_f32(tensors.final_rms) : nothing

    est = tensors.embedding.storage
    emb_quant = if est isa LavaBlockQuant
        est
    elseif spec.tie_word_embeddings && tensors.lm_head.storage isa LavaBlockQuant
        tensors.lm_head.storage
    else
        nothing
    end
    emb_host = if emb_quant !== nothing
        nothing
    elseif est isa Gesso.Inference.QuantMatrix
        est
    elseif est isa Lava.LavaArray
        permutedims(Float32.(Array(est)))
    elseif est isa AbstractMatrix
        permutedims(Float32.(est))
    else
        error("LavaNanbeigeFastRunner: unsupported embedding storage $(typeof(est))")
    end

    Tmax = _LFM_FAST_MAX_T
    h_buf = Lava.LavaArray{Float32, 1}(undef, dim * Tmax)
    normed_buf = Lava.LavaArray{Float32, 1}(undef, dim * Tmax)
    q_buf = Lava.LavaArray{Float32, 1}(undef, n_heads * d_head * Tmax)
    k_buf = Lava.LavaArray{Float32, 1}(undef, n_kv_heads * d_head * Tmax)
    v_buf = Lava.LavaArray{Float32, 1}(undef, n_kv_heads * d_head * Tmax)
    a_buf = Lava.LavaArray{Float32, 1}(undef, n_heads * d_head * Tmax)
    gh_buf = Lava.LavaArray{Float32, 1}(undef, n_heads * Tmax)
    sub_buf = Lava.LavaArray{Float32, 1}(undef, dim * Tmax)
    ffn_act_buf = Lava.LavaArray{Float32, 1}(undef, ff_dim * Tmax)
    ffn_gate_buf = Lava.LavaArray{Float32, 1}(undef, ff_dim * Tmax)
    ffn_up_buf = Lava.LavaArray{Float32, 1}(undef, ff_dim * Tmax)
    mixed_buf = Lava.LavaArray{Float32, 1}(undef, dim * Tmax; unified=true)
    emb_ptr = Ptr{Float32}(mixed_buf.buf[].mapped_ptr + mixed_buf.offset)
    emb_ptr != Ptr{Float32}(0) || error("LavaNanbeigeFastRunner: BAR mixed_buf not host-mapped")
    logits_buf = Lava.LavaArray{Float32, 1}(undef, vocab * Tmax)
    attn_part_buf = Lava.LavaArray{Float32, 4}(undef, _LFM_FAST_ATTN_SPLITS, n_heads, Tmax, d_head + 2)
    argmax_val = Lava.LavaArray{Float32, 3}(undef, 5, _LFM_FAST_ARGMAX_CHUNKS, Tmax)
    argmax_idx = Lava.LavaArray{Int32, 3}(undef, 3, _LFM_FAST_ARGMAX_CHUNKS, Tmax)
    max_q81_blk = cld(max(dim, n_heads * d_head, ff_dim), 32)
    q81_q_buf = Lava.LavaArray{UInt32, 1}(undef, 8 * max_q81_blk * Tmax)
    q81_ds_buf = Lava.LavaArray{Float32, 1}(undef, 2 * max_q81_blk * Tmax)
    use_q81 = get(ENV, "GESSO_LAVA_Q81", "1") != "0" && _lqf_can_warp()

    return LavaNanbeigeFastRunner{typeof(model), typeof(tensors), typeof(emb_host)}(
        model, tensors, dim, ff_dim, n_heads, n_kv_heads, d_head, group, vocab, max_ctx,
        eps, interleaved, has_final_rms, false, n_layers,
        ctrl_buf, ctrl_ptr,
        kc, vc, hist, hist_snap, conv_bcx,
        attn_rms, ffn_rms, attn_post_rms, ffn_post_rms, q_norm, k_norm,
        wshort_conv, wattn_head_gate_t, final_rms, loop_end_rms,
        emb_quant, emb_host, emb_ptr,
        rope_cos, rope_sin, rope_rd, attn_window,
        h_buf, normed_buf, q_buf, k_buf, v_buf, a_buf, gh_buf, sub_buf,
        ffn_act_buf, ffn_gate_buf, ffn_up_buf, mixed_buf, logits_buf,
        attn_part_buf, argmax_val, argmax_idx,
        q81_q_buf, q81_ds_buf, use_q81,
        Dict{Tuple{Int, Bool}, Lava.CapturedSequence}(), 0,
    )
end

function reset!(r::LavaNanbeigeFastRunner)
    r.pos = 0
    return r
end

function _nanbeige_emit_forward!(r::LavaNanbeigeFastRunner, T::Int, with_head::Bool)
    T in (1, 4, 8, 16) || error("LavaNanbeigeFastRunner: T must be 1, 4, 8, or 16, got $T")
    be = Lava.KernelAbstractions.get_backend(r.h_buf)
    drv = Lava.GPUArrays.derive

    h_nt = drv(Float32, r.h_buf, (r.dim, T), 0)
    normed_nt = drv(Float32, r.normed_buf, (r.dim, T), 0)
    q_nt = drv(Float32, r.q_buf, (r.n_heads * r.d_head, T), 0)
    q3_nt = drv(Float32, r.q_buf, (r.d_head, r.n_heads, T), 0)
    k_nt = drv(Float32, r.k_buf, (r.n_kv_heads * r.d_head, T), 0)
    v_nt = drv(Float32, r.v_buf, (r.n_kv_heads * r.d_head, T), 0)
    a_nt = drv(Float32, r.a_buf, (r.n_heads * r.d_head, T), 0)
    a3_nt = drv(Float32, r.a_buf, (r.d_head, r.n_heads, T), 0)
    gh_nt = drv(Float32, r.gh_buf, (r.n_heads, T), 0)
    sub_nt = drv(Float32, r.sub_buf, (r.dim, T), 0)
    act_nt = drv(Float32, r.ffn_act_buf, (r.ff_dim, T), 0)
    logits_nt = drv(Float32, r.logits_buf, (r.vocab, T), 0)
    part4 = drv(Float32, r.attn_part_buf, (_LFM_FAST_ATTN_SPLITS, r.n_heads, T, r.d_head + 2), 0)
    aval = drv(Float32, r.argmax_val, (5, _LFM_FAST_ARGMAX_CHUNKS, T), 0)
    aidx = drv(Int32, r.argmax_idx, (3, _LFM_FAST_ARGMAX_CHUNKS, T), 0)

    # 1. Token embedding lookup (device quant kernel OR BAR-staged host QuantMatrix)
    emb = r.emb_quant
    if emb !== nothing
        tb = _lq_tables()
        _lqf_embed_quant_nt_kernel!(be)(
            h_nt, emb.data, r.ctrl_buf, tb.kv, tb.g2, tb.g3, tb.ks,
            emb.kind, emb.ne0, emb.row_bytes, T, _LFM_FAST_CTRL_IN - 1;
            ndrange=T * r.dim, workgroupsize=(256,),
        )
    else
        _nb_copy_nt_kernel!(be)(
            h_nt, r.mixed_buf, r.dim * T;
            ndrange=r.dim * T, workgroupsize=(256,),
        )
    end

    nh_tot = r.n_heads + r.n_kv_heads
    nsplit = _LFM_FAST_ATTN_SPLITS
    scale_attn = Float32(1 / sqrt(r.d_head))
    normed_ready = false

    for bi in 1:r.n_layers
        bt = r.tensors.blocks[bi]
        # Pre-attention RMSNorm (elided when fused into previous FFN residual add)
        if !normed_ready
            _lfm_rmsnorm_nt_kernel!(be)(
                normed_nt, h_nt, r.attn_rms[bi], r.dim, T, r.eps;
                ndrange=T * 256, workgroupsize=(256,),
            )
        end

        # Concurrent Q || K || V (quantize normed_nt once when OpSDot Q8_1 active)
        r.use_q81 && _lqf_quantize_q81!(r.q81_q_buf, r.q81_ds_buf, normed_nt)
        Lava.concurrent_dispatch_group() do
            _lfm_linear_q81_nt!(r, q_nt, normed_nt, bt.wq; prequantized=r.use_q81)
            _lfm_linear_q81_nt!(r, k_nt, normed_nt, bt.wk; prequantized=r.use_q81)
            _lfm_linear_q81_nt!(r, v_nt, normed_nt, bt.wv; prequantized=r.use_q81)
        end

        qn = r.q_norm[bi]
        kn = r.k_norm[bi]
        _lfm_qknorm_rope_kv_nt_kernel!(be)(
            q_nt, k_nt, v_nt, r.kc[bi], r.vc[bi],
            qn === nothing ? r.attn_rms[bi] : qn,
            kn === nothing ? r.attn_rms[bi] : kn,
            r.rope_cos[bi], r.rope_sin[bi], r.ctrl_buf,
            r.n_heads, r.n_kv_heads, r.d_head, r.eps,
            r.interleaved, r.rope_rd[bi], qn !== nothing, kn !== nothing;
            ndrange=nh_tot * T * 64, workgroupsize=(64,),
        )

        ntasks = nsplit * r.n_heads * T
        _lfm_attn_split_128_nt_kernel!(be)(
            part4, q3_nt, r.kc[bi], r.vc[bi], r.ctrl_buf,
            r.group, r.attn_window[bi], scale_attn, r.n_heads, nsplit;
            ndrange=cld(ntasks, 4) * 128, workgroupsize=(128,),
        )
        ncombine = r.n_heads * T
        _lfm_attn_combine_128_nt_kernel!(be)(
            a3_nt, part4, gh_nt, r.n_heads, nsplit, T, false;
            ndrange=cld(ncombine, 4) * 128, workgroupsize=(128,),
        )
        _lfm_linear_q81_nt!(r, sub_nt, a_nt, bt.wo)

        # Fused attention residual add + FFN pre-norm
        _lfm_add_rmsnorm_nt_kernel!(be)(
            normed_nt, h_nt, sub_nt, r.ffn_rms[bi], r.dim, T, r.eps;
            ndrange=T * 256, workgroupsize=(256,),
        )

        # FFN block: fused GateUpSwiGLU -> Down -> fused residual add + next norm
        wgs = bt.wgate.storage
        wus = bt.wup.storage
        ok_gu = wgs isa LavaBlockQuant && wus isa LavaBlockQuant &&
            (r.use_q81 ? _lqf_gateup_swiglu_q81_nt!(act_nt, normed_nt, r.q81_q_buf, r.q81_ds_buf, wgs, wus) :
                         _lqf_gateup_swiglu_nt!(act_nt, normed_nt, wgs, wus))
        if !ok_gu
            gate_nt = drv(Float32, r.ffn_gate_buf, (r.ff_dim, T), 0)
            up_nt = drv(Float32, r.ffn_up_buf, (r.ff_dim, T), 0)
            r.use_q81 && _lqf_quantize_q81!(r.q81_q_buf, r.q81_ds_buf, normed_nt)
            Lava.concurrent_dispatch_group() do
                _lfm_linear_q81_nt!(r, gate_nt, normed_nt, bt.wgate; prequantized=r.use_q81)
                _lfm_linear_q81_nt!(r, up_nt, normed_nt, bt.wup; prequantized=r.use_q81)
            end
            _lfm_swiglu_nt_kernel!(be)(act_nt, gate_nt, up_nt, r.ff_dim * T;
                ndrange=r.ff_dim * T, workgroupsize=(256,))
        end
        _lfm_linear_q81_nt!(r, sub_nt, act_nt, bt.wdown)

        # Fuse FFN residual add with inter-loop RMSNorm, next block's attn_rms, or final_rms
        if r.loop_end_rms[bi] && r.final_rms !== nothing
            _lfm_add_rmsnorm_inplace_nt_kernel!(be)(
                h_nt, sub_nt, r.final_rms, r.dim, T, r.eps;
                ndrange=T * 256, workgroupsize=(256,),
            )
            normed_ready = false
        elseif bi < r.n_layers
            _lfm_add_rmsnorm_nt_kernel!(be)(
                normed_nt, h_nt, sub_nt, r.attn_rms[bi + 1], r.dim, T, r.eps;
                ndrange=T * 256, workgroupsize=(256,),
            )
            normed_ready = true
        elseif with_head && r.final_rms !== nothing
            _lfm_add_rmsnorm_nt_kernel!(be)(
                normed_nt, h_nt, sub_nt, r.final_rms, r.dim, T, r.eps;
                ndrange=T * 256, workgroupsize=(256,),
            )
            normed_ready = true
        else
            _lfm_add_nt_kernel!(be)(h_nt, sub_nt, r.dim * T; ndrange=r.dim * T, workgroupsize=(256,))
            normed_ready = false
        end
    end

    with_head || return nothing

    if r.final_rms !== nothing
        if !normed_ready
            _lfm_rmsnorm_nt_kernel!(be)(
                normed_nt, h_nt, r.final_rms, r.dim, T, r.eps;
                ndrange=T * 256, workgroupsize=(256,),
            )
        end
        _lfm_linear_q81_nt!(r, logits_nt, normed_nt, r.tensors.lm_head)
    else
        _lfm_linear_q81_nt!(r, logits_nt, h_nt, r.tensors.lm_head)
    end

    _lfm_argmax_stage1_kernel!(be)(
        aval, aidx, logits_nt, r.vocab, _LFM_FAST_ARGMAX_CHUNKS;
        ndrange=_LFM_FAST_ARGMAX_CHUNKS * T * 256, workgroupsize=(256,),
    )
    _lfm_argmax_stage2_kernel!(be)(
        r.ctrl_buf, aval, aidx, _LFM_FAST_ARGMAX_CHUNKS, _LFM_FAST_CTRL_OUT - 1, _LFM_FAST_CTRL_STATS - 1;
        ndrange=T * 256, workgroupsize=(256,),
    )
    return nothing
end

function _nanbeige_get_capture!(r::LavaNanbeigeFastRunner, T::Int, with_head::Bool)
    key = (T, with_head)
    hit = get(r.captures, key, nothing)
    hit !== nothing && return hit

    _lq_tables()
    unsafe_store!(r.ctrl_ptr, Int32(0), _LFM_FAST_CTRL_POS)
    unsafe_store!(r.ctrl_ptr, Int32(r.max_ctx + 1), _LFM_FAST_CTRL_BASE)
    for t in 1:T
        unsafe_store!(r.ctrl_ptr, Int32(0), _LFM_FAST_CTRL_IN + t - 1)
    end
    bq = Lava.vk_context().default_bq
    Lava.flush!(bq, bq.device)

    # Warmup outside capture so SPIR-V compilation + descriptor cache populate cleanly
    r.emb_quant === nothing && _nanbeige_stage_host_emb!(r, ntuple(_ -> 0, T), T)
    _nanbeige_emit_forward!(r, T, with_head)
    Lava.flush!(bq, bq.device)

    prev_elide = bq.barrier_elision
    prev_mode = bq.barrier_mode
    bq.barrier_elision = false
    bq.barrier_mode = :memory
    seq = try
        Lava.capture(() -> _nanbeige_emit_forward!(r, T, with_head), bq)
    finally
        bq.barrier_elision = prev_elide
        bq.barrier_mode = prev_mode
    end
    Lava.flush!(bq, bq.device)
    r.captures[key] = seq
    return seq
end

function _nanbeige_stage_host_emb!(r::LavaNanbeigeFastRunner, toks, T::Int)
    emb = r.emb_host
    emb === nothing && return nothing
    GC.@preserve r begin
        emb_mat = unsafe_wrap(Matrix{Float32}, r.emb_ptr, (r.dim, _LFM_FAST_MAX_T); own=false)
        if emb isa Gesso.Inference.QuantMatrix
            rb = emb.row_bytes
            ne0 = emb.ne0
            off0 = emb.offset0
            gt = emb.ggml_type
            dat = emb.data
            @inbounds for t in 1:T
                Gesso.Inference._ggml_dequant!(@view(emb_mat[:, t]), dat, off0 + Int(toks[t]) * rb, gt, ne0)
            end
        else
            emb_t = emb::Matrix{Float32}
            @inbounds for t in 1:T
                row = Int(toks[t]) + 1
                for i in 1:r.dim
                    emb_mat[i, t] = emb_t[i, row]
                end
            end
        end
    end
    return nothing
end

function _nanbeige_run_capture!(r::LavaNanbeigeFastRunner, seq, toks, with_head::Bool)
    T = length(toks)
    r.pos + T <= r.max_ctx || error("LavaNanbeigeFastRunner: max_ctx=$(r.max_ctx) exceeded at pos=$(r.pos)+$T")
    unsafe_store!(r.ctrl_ptr, Int32(r.pos), _LFM_FAST_CTRL_POS)
    unsafe_store!(r.ctrl_ptr, Int32(r.pos + 1), _LFM_FAST_CTRL_BASE)
    @inbounds for t in 1:T
        unsafe_store!(r.ctrl_ptr, Int32(toks[t]), _LFM_FAST_CTRL_IN + t - 1)
    end
    r.emb_quant === nothing && _nanbeige_stage_host_emb!(r, toks, T)
    bq = Lava.vk_context().default_bq
    Lava.replay!(seq)
    Lava.flush!(bq, bq.device)
    with_head || return Int[]
    preds = Vector{Int}(undef, T)
    @inbounds for t in 1:T
        preds[t] = Int(unsafe_load(r.ctrl_ptr, _LFM_FAST_CTRL_OUT + t - 1))
    end
    return preds
end

_lfm_get_capture!(r::LavaNanbeigeFastRunner, T::Int, with_head::Bool) =
    _nanbeige_get_capture!(r, T, with_head)

_lfm_run_capture!(r::LavaNanbeigeFastRunner, seq, toks, with_head::Bool) =
    _nanbeige_run_capture!(r, seq, toks, with_head)

function fast_step!(r::LavaNanbeigeFastRunner, tok::Int; with_head::Bool=true)
    seq = _nanbeige_get_capture!(r, 1, with_head)
    preds = _nanbeige_run_capture!(r, seq, (tok,), with_head)
    r.pos += 1
    return with_head ? preds[1] : -1
end

function fast_verify_window!(r::LavaNanbeigeFastRunner, toks::AbstractVector{Int})
    T = length(toks)
    T in (1, 4, 8, 16) || error("fast_verify_window!: T must be 1, 4, 8, or 16, got $T")
    seq = _nanbeige_get_capture!(r, T, true)
    preds = _nanbeige_run_capture!(r, seq, toks, true)
    m = 1
    while m < T && preds[m] == toks[m + 1]
        m += 1
    end
    # Pure KV cache architecture: rejected positions >= pos + m are overwritten next step
    r.pos += m
    return preds, m, preds[m]
end

function fast_prefill!(r::LavaNanbeigeFastRunner, prompt_toks::AbstractVector{Int})
    reset!(r)
    n = length(prompt_toks)
    n >= 1 || error("fast_prefill!: empty prompt")
    i = 1
    while i <= n - 8
        seq = _nanbeige_get_capture!(r, 8, false)
        _nanbeige_run_capture!(r, seq, view(prompt_toks, i:(i + 7)), false)
        r.pos += 8
        i += 8
    end
    while i <= n - 4
        seq = _nanbeige_get_capture!(r, 4, false)
        _nanbeige_run_capture!(r, seq, view(prompt_toks, i:(i + 3)), false)
        r.pos += 4
        i += 4
    end
    while i < n
        fast_step!(r, prompt_toks[i]; with_head=false)
        i += 1
    end
    return fast_step!(r, prompt_toks[n]; with_head=true)
end
