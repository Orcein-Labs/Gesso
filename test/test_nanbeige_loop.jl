using Test
using Random
using Gesso

const _NB = Gesso.Inference

@testset "Nanbeige looped architecture & Llama SPM tokenizer" begin
    @testset "GGUFLlamaSPM synthetic score-merge & byte fallback" begin
        tokens = String[
            "<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>",
            "▁hello", "▁world", "▁h", "▁he", "▁hel", "▁hell",
            "▁w", "▁wo", "▁wor", "▁worl",
            "▁", "h", "e", "l", "o", "w", "r", "d",
        ]
        # Append full <0x00>..<0xFF> byte tokens
        for b in 0:255
            push!(tokens, string("<0x", uppercase(string(b; base=16, pad=2)), ">"))
        end
        n_tok = length(tokens)
        types = fill(_NB._GGUF_TOK_NORMAL, n_tok)
        types[1] = _NB._GGUF_TOK_UNKNOWN
        types[2] = _NB._GGUF_TOK_CONTROL
        types[3] = _NB._GGUF_TOK_CONTROL
        types[4] = _NB._GGUF_TOK_USER
        types[5] = _NB._GGUF_TOK_USER
        first_byte_idx = n_tok - 256 + 1
        for b in 0:255
            types[first_byte_idx + b] = _NB._GGUF_TOK_BYTE
        end
        scores = fill(-100.0f0, n_tok)
        scores[6]  = -1.0f0   # ▁hello
        scores[7]  = -1.0f0   # ▁world
        scores[8]  = -2.0f0   # ▁h
        scores[9]  = -2.0f0   # ▁he
        scores[10] = -2.0f0   # ▁hel
        scores[11] = -2.0f0   # ▁hell
        scores[12] = -2.0f0   # ▁w
        scores[13] = -2.0f0   # ▁wo
        scores[14] = -2.0f0   # ▁wor
        scores[15] = -2.0f0   # ▁worl

        vocab = _NB._gguf_spm_vocab(tokens, types)
        specials = _NB._gguf_specials(tokens, types)
        byte_id = [vocab[string("<0x", uppercase(string(b; base=16, pad=2)), ">")] for b in 0:255]
        tk = _NB.GGUFLlamaSPM(
            tokens, scores, types, vocab, byte_id, specials,
            3, 4, 0, nothing, nothing, true, true,
        )
        ids = _NB.encode(tk, "<|im_start|>hello world!<|im_end|>")
        @test ids[1] == 3
        @test ids[end] == 4
        @test 5 in ids  # ▁hello (merged step-by-step via score heap)
        @test 6 in ids  # ▁world (merged step-by-step via score heap)
        @test _NB.decode(tk, ids) == "<|im_start|> hello world!<|im_end|>"

        dec = _NB.StreamDetokenizer(tk)
        streamed = join([push!(dec, id) for id in ids]) * _NB.finish!(dec)
        @test streamed == "<|im_start|> hello world!<|im_end|>"
        @test _NB.tokenizer_metadata(tk).kind === :gguf_llama_spm

        tk_noprefix = _NB.GGUFLlamaSPM(
            tokens, scores, types, vocab, byte_id, specials,
            3, 4, 0, nothing, nothing, false, false,
        )
        ids_np = _NB.encode(tk_noprefix, "<|im_start|> hello world!<|im_end|>")
        @test _NB.decode(tk_noprefix, ids_np) == "<|im_start|> hello world!<|im_end|>"
    end

    @testset "Synthetic 2-layer x 2-loop CPU forward & independent KV cache" begin
        rng = MersenneTwister(42)
        n_phys = 2
        n_loops = 2
        dim = 16
        n_heads = 2
        n_kv_heads = 1
        head_dim = 8
        ff = 24
        vocab = 32
        spec = Gesso.ArchitectureSpec(;
            family=:nanbeige,
            hidden_size=dim,
            num_layers=n_phys * n_loops,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            vocab_size=vocab,
            intermediate_size=ff,
            head_dim=head_dim,
            rope=_NB.RoPEPolicy(; theta=7.0e7, interleaved=false),
            tie_word_embeddings=false,
            rms_norm_eps=1e-5,
            num_loops=n_loops,
            skip_loop_final_norm=false,
        )
        @test _NB.physical_layers(spec) == n_phys
        @test spec.num_loops == 2
        @test spec.skip_loop_final_norm == false

        pmap = _NB._gguf_param_map(spec)
        by = Dict{String, Any}()
        scale = 0.05f0
        by["token_embd.weight"] = randn(rng, Float32, vocab, dim) .* scale
        by["output_norm.weight"] = ones(Float32, dim) .+ 0.1f0 .* randn(rng, Float32, dim)
        by["output.weight"] = randn(rng, Float32, vocab, dim) .* scale
        qdim = n_heads * head_dim
        kdim = n_kv_heads * head_dim
        for l in 0:(n_phys - 1)
            by["blk.$l.attn_norm.weight"] = ones(Float32, dim)
            by["blk.$l.ffn_norm.weight"] = ones(Float32, dim)
            by["blk.$l.attn_q.weight"] = randn(rng, Float32, qdim, dim) .* scale
            by["blk.$l.attn_k.weight"] = randn(rng, Float32, kdim, dim) .* scale
            by["blk.$l.attn_v.weight"] = randn(rng, Float32, kdim, dim) .* scale
            by["blk.$l.attn_output.weight"] = randn(rng, Float32, dim, qdim) .* scale
            by["blk.$l.ffn_gate.weight"] = randn(rng, Float32, ff, dim) .* scale
            by["blk.$l.ffn_up.weight"] = randn(rng, Float32, ff, dim) .* scale
            by["blk.$l.ffn_down.weight"] = randn(rng, Float32, dim, ff) .* scale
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
        b_phys = _NB.materialize_architecture(phys_spec, pmap, by)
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
        model = _NB.spec_to_model(spec)

        # Weights are aliased across loops; only loop_end_rms flag differs at boundary
        @test tensors.blocks[1].wq === tensors.blocks[3].wq
        @test tensors.blocks[2].wdown === tensors.blocks[4].wdown
        @test tensors.blocks[2].loop_end_rms == true
        @test tensors.blocks[4].loop_end_rms == false

        prompt = [1, 5, 9, 3]
        logits1 = _NB.reference_prefill(model, tensors, prompt; backend=Gesso.CPUBackend(), eps=spec.rms_norm_eps)
        logits2 = _NB.reference_prefill(model, tensors, prompt; backend=Gesso.CPUBackend(), eps=spec.rms_norm_eps)
        @test size(logits1) == (vocab, length(prompt))
        @test all(isfinite, logits1)
        @test logits1 == logits2  # strict CPU determinism

        st = _NB.GenerateState(16)
        out_ids = _NB.reference_generate(
            model, tensors, prompt;
            backend=Gesso.CPUBackend(), state=st, max_new_tokens=3, eps=spec.rms_norm_eps,
        )
        @test length(out_ids) == length(prompt) + 3
        @test out_ids[length(prompt) + 1] == argmax(@view(logits1[:, end])) - 1

        # Loop 1 and Loop 2 must hold distinct KV cache tensors & non-identical K/V values
        @test length(st.kc) == 4
        @test st.kc[1].storage !== st.kc[3].storage
        @test st.kc[2].storage !== st.kc[4].storage
        @test !isapprox(st.kc[1].storage[1:4, :, :], st.kc[3].storage[1:4, :, :]; atol=1e-6)

        # Session paged KV engine matches reference_generate bit-exact across loop boundary
        unused_eos = first(setdiff(0:(vocab - 1), Set(out_ids)))
        sess = Gesso.Session(model, tensors; context_length=16, eos_token_id=unused_eos, eps=spec.rms_norm_eps)
        @test Gesso.generate(sess, prompt; max_new_tokens=3) == out_ids

        # Verify skip_loop_final_norm=true produces measurably different logits
        expanded_skip = [merge(b, (loop_end_rms=false,)) for b in expanded]
        tensors_skip = merge(tensors, (blocks=expanded_skip,))
        logits_skip = _NB.reference_prefill(model, tensors_skip, prompt; backend=Gesso.CPUBackend(), eps=spec.rms_norm_eps)
        @test maximum(abs.(logits1 .- logits_skip)) > 1e-3
    end

    gguf_path = get(ENV, "GESSO_NANBEIGE_GGUF", "")
    @testset "Real nanbeige4.2-3b-Q4_K_M.gguf spec & SPM tokenizer" begin
        if !isfile(gguf_path)
            @info "skipping real nanbeige GGUF test: missing $gguf_path"
            @test_skip false
        else
            spec = _NB.gguf_architecture_spec(gguf_path)
            @test spec.family === :nanbeige
            @test spec.num_layers == 44
            @test _NB.physical_layers(spec) == 22
            @test spec.num_loops == 2
            @test spec.skip_loop_final_norm == false
            @test spec.hidden_size == 3072
            @test spec.intermediate_size == 10752
            @test spec.n_heads == 48
            @test spec.n_kv_heads == 8
            @test spec.head_dim == 128
            @test spec.vocab_size == 166144
            @test spec.tie_word_embeddings == false
            @test spec.rope.interleaved == false
            @test isapprox(spec.rope.theta, 7.0e7; rtol=1e-6)

            hdr = _NB.gguf_header(gguf_path)
            pmap = _NB._gguf_param_map(spec)
            req = _NB._required_gguf_names(pmap, spec)
            @test length(req) == 201
            @test !any(n -> startswith(n, "blk.22."), req)
            @test hdr.kv["general.architecture"] == "nanbeige"

            tk = _NB.load_gguf_tokenizer(gguf_path)
            @test tk isa _NB.GGUFLlamaSPM
            @test _NB.vocab_size(tk) == 166144
            @test tk.bos_token_id == 166100
            @test tk.eos_token_id == 166101
            @test tk.add_bos == true
            @test tk.add_space_prefix == true
            @test _NB.encode(tk, "<|im_start|>") == [166100]
            @test _NB.encode(tk, "<|im_end|>") == [166101]
            @test _NB.encode(tk, "<think>") == [166103]
            @test _NB.encode(tk, "</think>") == [166104]
            @test _NB.encode(tk, "<tool_call>") == [166105]
            @test _NB.encode(tk, "</tool_call>") == [166106]

            sample = "<|im_start|>user\nSolve 2+2 in Julia: `x = 1 + 2`<|im_end|>\n<|im_start|>assistant\n<think>\n"
            ids = _NB.encode(tk, sample; parse_special=true)
            expected_spm_dec = "<|im_start|> user\nSolve 2+2 in Julia: `x = 1 + 2`<|im_end|> \n<|im_start|> assistant\n<think> \n"
            @test _NB.decode(tk, ids) == expected_spm_dec
            dec = _NB.StreamDetokenizer(tk)
            @test join([push!(dec, id) for id in ids]) * _NB.finish!(dec) == expected_spm_dec
        end
    end
end
