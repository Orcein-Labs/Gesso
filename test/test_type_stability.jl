# test_type_stability.jl — Phase 10D item C + Packet P-1: the hot path is idiomatic Julia.
#
# The oracle gates (10D RPDO law) only say the engine is CORRECT; this file
# says it is also TYPE-STABLE on the fixtures. Three required gates
# (10D item C), CPU, toy2 + llama_micro, always-on:
#
#   @inferred reference_prefill(toy2, ts, prompt)   → GREEN (Packet P-1)
#   @inferred decode!(session)                      → GREEN (Packet P-1)
#   @inferred unique_kv_bytes(mgr)                  → GREEN (Win 1)
#
# Packet P-1 parameterized `storage::S` across the 11 §XI `SemanticTensor`
# structs (keeping `shape` as a runtime field per §CIX) as well as `KVPage`,
# `PagedKVManager`, `DecodeWorkspace`, `Session`, and `DFlashDraft`, flipping
# all three previously `@test_broken` inference gates to hard `@inferred` passes.

using Test

const STAB_PROMPT = [1, 3, 4, 5]   # toy2: BOS + 3, 4, 5 (0-based), own const — no coupling

@testset "10D item C: byte counters are type-stable (Win 1)" begin
    ts = toy2_tensors()
    m = ts.model

    s = Gesso.Session(m, ts; context_length=128, eos_token_id=2)
    Gesso.prefill!(s, STAB_PROMPT)
    n = @inferred Gesso.Profiling.unique_kv_bytes(s.mgr)
    fp = @inferred Gesso.Profiling.kv_footprint(s.mgr)
    @test n isa Int && fp isa Int
    @test n == fp                       # single manager: distinct == total
end

@testset "10D item C / Packet P-1: oracle & engine hot paths are type-stable" begin
    ts = toy2_tensors()
    m = ts.model

    # REQUIRED GATE 1 (10D item C / Packet P-1): concrete storage parameterization
    # eliminates Any leakage through `seqvocab.storage`.
    logits = @inferred Gesso.reference_prefill(m, ts, STAB_PROMPT)
    @test logits isa Matrix{Float64}

    s = Gesso.Session(m, ts; context_length=128, eos_token_id=2)
    @test !any(ft -> ft === Any, fieldtypes(typeof(s)))
    @test !any(ft -> ft === Any, fieldtypes(typeof(s.ws)))
    @test !any(ft -> ft === Any, fieldtypes(typeof(s.mgr)))
    Gesso.prefill!(s, STAB_PROMPT)
    @test !any(ft -> ft === Any, fieldtypes(typeof(s.mgr.k_pages[1][1])))

    # REQUIRED GATE 2 (10D item C / Packet P-1): `decode!` infers concretely to Int.
    id = @inferred Gesso.decode!(s)
    @test id isa Int
    @test id == s.eos_token_id || id in 0:(m.vocab_size-1)

    # Zero-splat `_cpu_l2norm!` stays 0-byte post-warmup and numerically exact across all axes.
    for dim in 1:3
        x3 = randn(Float32, 4, 8, 6)
        x3_ref = x3 ./ sqrt.(sum(abs2, x3; dims=dim) .+ 1e-6)
        Gesso._cpu_l2norm!(x3, dim)
        @test maximum(abs.(x3 .- Float32.(x3_ref))) < 2.0f-6
        @test (@allocated Gesso._cpu_l2norm!(x3, dim)) == 0
    end

    # View-based `_cpu_embedding_lookup_storage!` allocates 0 B per lookup.
    emb_tab = randn(Float32, 16, 32)
    emb_dst = zeros(Float32, 4, 32)
    toks = [0, 3, 7, 15]
    Gesso._cpu_embedding_lookup_storage!(emb_dst, emb_tab, toks)
    @test (@allocated Gesso._cpu_embedding_lookup_storage!(emb_dst, emb_tab, toks)) == 0
    @test emb_dst == emb_tab[toks .+ 1, :]
end

@testset "10D item C / Packet P-1: llama_micro mirrors toy2 (both tiers)" begin
    dir = mktempdir()
    make_micro_checkpoint(dir)
    lm, lts, lcfg = Gesso.load_llama(dir)
    lm_logits = @inferred Gesso.reference_prefill(lm, lts, [0, 1, 2])
    @test lm_logits isa Matrix{Float64}

    ls = Gesso.Session(
        lm,
        lts;
        context_length=32,
        eos_token_id=0,
        eps=lcfg.rms_norm_eps,
        theta=lcfg.rope_theta,
    )
    Gesso.prefill!(ls, [0, 1, 2])
    @test (@inferred Gesso.Profiling.kv_footprint(ls.mgr)) isa Int
    id = @inferred Gesso.decode!(ls)
    @test id isa Int
end
