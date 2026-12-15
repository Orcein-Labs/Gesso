# Gesso test harness.
#
# Structure: this file owns the package-level laws (dependency law, load,
# foundation contracts) and includes per-area test files. Tests are cheap,
# CPU-only, and deterministic — GPU/differential tests arrive with their
# phases, gated on hardware availability.

using Gesso
using Test
# Phase 2 oracle surface, unqualified for the per-area test files
using Gesso: reference_prefill, reference_generate

@testset "Gesso" begin
    include("test_rope_metadata.jl")
    include("test_numeric_failures.jl")
    include("test_device_boundaries.jl")
    include("test_foundation.jl")
    include("test_errors.jl")
    include("test_receipts.jl")
    include("test_env.jl")
    include("test_semantics.jl")
    include("test_parameters.jl")
    include("test_operators.jl")
    include("test_empty_core.jl")
    include("test_backends.jl")

    # correctness-laboratory fixtures (goal §H): equipment, not API —
    # deterministic seeds, tolerance mechanics, parity diagnostics.
    include("testhelpers.jl")
    include("test_helpers.jl")

    # toy-model fixture pack (Phase 1 ready-room): data-only laboratory
    # material for Phase 2 — see test/fixtures/toy/README.md
    include("toyfixtures.jl")
    include("test_toyfixtures.jl")

    # CPU reference operator methods (§LXXV item A): needs the lab helpers
    include("test_cpu_ops.jl")
    include("test_rope_layout.jl")
    include("test_attention_heads.jl")
    include("test_kv_tier.jl")

    # CAPABILITY-0a: `supports(backend, cap)` is a hand-written Set, so the
    # declaration is tied to EXECUTION here — every claimed capability must
    # have a probe that runs, every absent one must be named as a failure
    # boundary, and the report and matrix must agree. Right after the operator
    # suite because every probe below calls an operator directly.
    include("test_capability_conformance.jl")

    # ModelIR tests build toy2 from the fixture pack, so they come after it;
    # the Phase 1 exit test composes the whole chain (fixture → IR → tensors
    # → named operators) and therefore comes last
    include("test_modelir.jl")
    include("test_phase1_exit.jl")

    # Phase 2 (§LXXV): the prefill oracle over the fixture pack, then greedy
    # generation with a real KV append
    include("test_reference_prefill.jl")
    include("test_reference_generate.jl")
    include("test_generate_state_io.jl")
    include("test_generate_hooks.jl")
    include("test_verify_window.jl")
    include("test_verify_window_batch.jl")
    include("test_verify_window_head.jl")
    include("test_verify_window_commit.jl")
    include("test_ctx_checkpoints.jl")
    include("test_on_hidden.jl")
    include("test_mtp_draft.jl")
    include("test_dflash_taps.jl")
    include("test_dflash_draft.jl")
    include("test_ncmq4_draft.jl")
    include("test_serve.jl")
    include("test_serve_engine.jl")
    include("test_soak.jl")
    include("test_sampling.jl")
    include("test_batch.jl")
    include("test_containment.jl")
    include("test_observability.jl")

    # Phase 3 (§LXXVI item A): GQA interpreter, final RMSNorm, eps/theta knobs
    # — defaults are the Phase 2 constants, so every earlier gate is unchanged
    include("test_gqa.jl")

    # Phase 3 (§LXXVI item B): config → ModelIR, safetensors reader, Llama
    # name map — the micro checkpoint is generated in-test by a writer that
    # mirrors the reader byte-for-byte
    include("test_import_llama.jl")
    include("test_safetensors_layout.jl")
    include("test_loading_boundaries.jl")

    # BREADTH-0: the universal model doorway (Passes A/B/D/E/F/G/H). After
    # the lab helpers (deterministic rng) and after the Llama importer, since
    # it asserts the Llama path is UNCHANGED and pushes a second family
    # through the same CPU oracle.
    include("test_breadth0.jl")
    include("test_qwen35_hybrid.jl")
    include("test_moe_routing.jl")
    include("test_decode_profile.jl")
    include("test_prefill_profile.jl")
    include("test_gguf_import.jl")
    include("test_gguf_llama.jl")
    include("test_gguf_malformed.jl")

    # Native F32 dequant for every ggml type Gesso reads, with no libggml;
    # bit-equal to ggml's to_float when GESSO_GGML_DIR is set
    include("test_gguf_dequant.jl")
    include("test_qwen35_dense.jl")

    # Native CPU Q8_K x IQ dot products: quantizer vs port, AVX2 bit-exact vs
    # scalar, GEMV threading invariance, Ornith slices (env-gated)
    include("test_quant_cpu_simd.jl")
    include("test_cpu_pool.jl")

    # NUMA topology (sysfs fixtures, GESSO_NUMA_NODES), pinning and node-local rows
    include("test_numa.jl")

    # Native CPU K-quant (Q2_K..Q6_K) and Q8_0 dot products: Q8_0 quantizer vs
    # port, F32 dequant references (bit-equal to ggml's oracle when GESSO_GGML_DIR
    # is set), AVX2 bit-exact vs scalar, real Ornith / Qwen3.8-27B tensors (env-gated)
    include("test_quant_cpu_kquants.jl")

    # Native CPU IQ2_S / IQ3_S / IQ1_M dot products: scalar vs F32 dequant,
    # AVX2 bit-exact vs scalar, real Qwen3.8-27B UD-IQ2_M rows (env-gated)
    include("test_quant_cpu_iq_s.jl")

    # CPU and CUDA expert GEMV against an F32 reference
    include("test_quant_cpu_legacy32.jl")
    # Multi-column Q8_K dots (K = 1..8 activation tiles) bit-equal to the
    # single-column kernel for every type; prefill on/off through _quant_matmul!;
    # real Saluki rows (env-gated)
    include("test_quant_cpu_multi.jl")
    include("test_quant_half.jl")

    # K-quant and Q8_0 MoE expert GEMV and top-k SwiGLU vs dequant + F32;
    # real Kolibri-1 Q2_K expert rows (env-gated)
    include("test_moe_kquant_experts.jl")

    # Batched Q8_K host MoE (one quantization per token, two pool dispatches)
    # vs the per-expert path; red control on permuted routing weights
    include("test_moe_host_batched.jl")

    # Token-batched host MoE prefill vs the token loop it replaces, bit for bit
    include("test_moe_host_prefill.jl")

    # BREADTH-0 Pass C: the tokenizer PROTOCOL — GPT-2 BPE is one
    # implementation, metaspace byte-level BPE is a materially different
    # second one, and both answer the same protocol.
    include("test_tokenizer_protocol.jl")

    # Phase 3 (§LXXVI item C): GPT-2 byte-level BPE against a tiny data-only
    # fixture (golden ids traced from the merge table in the file header)
    include("test_tokenizer_gpt2.jl")

    # Qwen3.5 chat template (hand-ported XML renderer, no Jinja): gate 3 byte-for-byte
    # vs llama-server /apply-template on committed fixtures; no server or GGUF needed
    include("test_chat_template.jl")

    # Qwen3.5 GGUF BPE tokenizer: gate 1 id parity vs llama-server /tokenize, gate 2
    # round trip and streaming equality, 200 KB speed gate; GGUF-gated (skips without it)
    include("test_gguf_tokenizer.jl")

    # Spark 2.5 GGUF BPE tokenizer: id parity vs llama-server /tokenize and round
    # trip; gated on GESSO_SPARK25_GGUF (skips without it)
    include("test_spark25_tokenizer.jl")

    # Spark 2.5: exact GELU vs MPFR, sliding-window mask, per-layer window and
    # RoPE lookups; the GGUF spec check is gated on GESSO_SPARK25_GGUF
    include("test_spark25.jl")

    # qwen4exp (Flash-Next): metadata reader, chunked prefill against one call on a
    # random toy model, the QSA context refusal; the real-GGUF run against the
    # llama.cpp dump is gated on GESSO_QWEN4EXP_GGUF (skips without it)
    include("test_qwen4exp.jl")
    # deepseek41 (DeepSeek-V4.1-Flash): metadata reader and spec on a synthetic header,
    # bad metadata refused; the real-GGUF llama.cpp check is gated on GESSO_DSV41_GGUF
    include("test_deepseek41.jl")
    include("test_lfm25.jl")
    include("test_lfm_unified.jl")
    include("test_lfm_chat.jl")
    include("test_gemma4_tokenizer.jl")
    include("test_gemma4_chat.jl")
    include("test_spark_chat.jl")
    include("test_gemma4.jl")
    include("test_nanbeige_loop.jl")

    # Phase 3 (§LXXVI item D): the REAL-model gate — one named skip unless
    # GESSO_SMOLLM2_DIR points at a local snapshot; it never downloads
    include("test_smollm2.jl")
    include("test_hf_parity.jl")

    # Phase 4 (§LXXVII item A): the CUDA backend seam — manifest law, ext
    # binding, explicit no-device failure. Load-order-sensitive: BEFORE/AFTER
    # the CUDA import. Device tests live in their own files (B/C/D).
    include("test_cuda_seam.jl")

    # Phase 4 (§LXXVII item B): CUDA operator methods on CuArray{Float32} vs
    # the CPU oracle at declared atol — one named skip without a device
    include("test_cuda_ops.jl")
    include("test_cuda_hybrid.jl")
    include("test_gdn_decode_fused.jl")
    include("test_cuda_moe.jl")

    # IQ4_NL and Q2_0 block layouts, dequant against ggml to_float (env-gated),
    # CPU and CUDA expert GEMV against an F32 reference. After the seam test:
    # it imports CUDA.
    include("test_quant_flash_next_types.jl")

    include("test_expert_cache.jl")
    include("test_cuda_quant_dense.jl")
    include("test_cuda_attention_decode.jl")
    include("test_cuda_kv_tier.jl")
    include("test_kv_format.jl")

    # Phase 4 (§LXXVII item C): full prefill + generate on device vs the CPU
    # oracle — logits at declared atol, token ids EXACT (argmax is the gate)
    include("test_cuda_inference.jl")

    # Phase 4 (§LXXVII item D): the real model on device vs the frozen CPU
    # golden at wider atol — named skip without a device AND GESSO_SMOLLM2_DIR
    include("test_cuda_smollm2.jl")

    # Phase 9 (§LXXXII item B): the two CUDA matmul! candidates — :cublas_mul
    # and :generic_mul — gated against the CPU F64 oracle at the existing CUDA
    # op atol; named skip without a device. Registration happened in
    # GessoCUDAExt.__init__ (the CUDA seam above loaded it).
    include("test_autotune_cuda.jl")

    # Phase 8 (§LXXXI item A): the Lava (Vulkan) backend seam — manifest law,
    # extension binding, name clash, explicit no-device failure. Probes and
    # imports Lava at its own top level, exactly like the CUDA seam above.
    include("test_lava_seam.jl")

    # The AMDGPU (ROCm) backend seam, GPU-untested: manifest law, binding, the
    # explicit no-device failure, to_device and the reference kernel on KA's
    # CPU backend vs the F64 oracle, and a device-free compile for AMD targets.
    include("test_amdgpu_seam.jl")
    # Attention on KADeviceBackend: per-head and fused decode parity against the
    # F64 oracle on KA CPU, invalid launch and dense-cache refusal, compile for AMD.
    include("test_amdgpu_attention.jl")
    # AMDGPU operator methods (embedding, rope, softmax, swiglu, GEGLU, matmul,
    # rmsnorm): KA CPU parity vs the F64 oracle and device-free AMD compile.
    include("test_amdgpu_ops.jl")
    # AMDGPU dense quant GEMV (Q8_0, Q4_K): device parity, residency and compile.
    include("test_amdgpu_quant.jl")
    # AMDGPU dense IQ GEMV (IQ4_NL, IQ4_XS, IQ2_*, IQ3_*): device parity, invalid wg, compile.
    include("test_amdgpu_iquant.jl")
    # AMDGPU hybrid GDN, gates, fused decode and shared-expert gate: KA CPU parity and AMD compile.
    include("test_amdgpu_hybrid.jl")
    # AMDGPU dense K-quant GEMV (Q2_K, Q3_K, Q5_K, Q6_K): device parity and compile.
    include("test_amdgpu_kquant.jl")
    # AMDGPU quant prefill GEMM (dequant once + BLAS): F64 parity, row chunks, dispatch.
    include("test_amdgpu_quant_gemm.jl")
    # AMDGPU quant kernels on a real ROCm device vs KA CPU (skips without a device).
    include("test_amdgpu_quant_device.jl")
    # AMDGPU q8 KV cache: write bit-equal to the host quantizer, dense copy, fused decode.
    include("test_amdgpu_kv_format.jl")
    # AMDGPU LFM2 short convolution and MoE toy: device parity, typed failures, compile.
    include("test_amdgpu_lfm2.jl")
    # AMDGPU Gemma 4 ops and toy: device parity, sliding window, typed failures, compile.
    include("test_amdgpu_gemma4.jl")
    include("test_amdgpu_host.jl")

    # Phase 8 (§LXXXI item B): Lava operator methods on LavaArray{Float32} vs
    # the CPU F64 oracle at declared atol — named skip without a device. The
    # LAVA_LOADED / VULKAN_OK consts come from the seam file above.
    include("test_lava_ops.jl")
    include("test_lava_rope_reference.jl")
    include("test_lava_softmax_reference.jl")

    # Lava fused single-query decode attention (GQA read in place) vs the F64
    # oracle; named skip without a device.
    include("test_lava_attention_decode.jl")

    # Lava q8 KV cache: device write vs host quantizer, dense read, decode over
    # a device q8 cache, and the q4h refusal; named skip without a device.
    include("test_lava_kv_format.jl")

    # Lava single-row rmsnorm workgroup reduction vs the serial kernel it
    # replaced; named skip without a device.
    include("test_lava_rmsnorm_reduce.jl")

    # Phase 8 L1: Lava dense quant GEMV (GGUF bytes on device, in-kernel
    # dequant) vs the host F64 reference; named skip without a device.
    include("test_lava_quant.jl")

    # BF16 and F16 bytes stay on the device; IQ2_XS, IQ2_XXS, IQ2_S, IQ3_XXS and
    # IQ3_S dense matrices use the same in-kernel decode. Host F64 reference.
    include("test_lava_quant_half.jl")

    # Flash-Next quant types on Lava: IQ4_NL and Q2_0, dense and expert;
    # IQ2_XXS, IQ2_S and IQ3_S as expert banks; host F64 reference with
    # negative controls.
    include("test_lava_quant_flash_next.jl")
    include("test_lava_quant_kexperts.jl")

    # Hot host experts: per-layer device pools for decode. Zero-slot bit identity
    # with the host route, full and partial pools against F64 and a residency
    # model, slot bytes, and two negative controls.
    include("test_lava_hot_experts.jl")

    # Phase 8 L2: Lava hybrid seams (conv1d, GDN gates and delta rule with
    # carried state, host-storage refusal) vs the F64 CPU oracle; named skip
    # without a device.
    include("test_lava_hybrid.jl")
    include("test_lava_verify_window.jl")
    include("test_lava_gdn_reference.jl")
    include("test_lava_qwen4exp.jl")
    include("test_lava_ncmq4.jl")
    include("test_lava_spark25.jl")
    include("test_lava_lfm25.jl")
    include("test_lava_nanbeige_fast.jl")
    include("test_lava_gemma4.jl")

    # Phase 8 (§LXXXI item C): Lava inference — prefill + greedy generate vs
    # the CPU oracle, ids EXACT, logits at declared atol; no-copy law.
    include("test_lava_inference.jl")
    include("test_numeric_lava.jl")

    # Phase 5 (§LXXVIII item A): paged KV manager — Magenta §9.5 step 1;
    # pages are the cache, gather-on-read, typed context exhaustion
    include("test_kv_manager.jl")

    # Phase 5 (§LXXVIII item B): the Session engine vs the oracle — exact ids,
    # atol=0 prefill logits, page_size=4 crosses the boundary, EOS, typed errors
    include("test_session.jl")

    # Phase 5 (§LXXVIII item C): CUDA Session — device ids equal CPU ids,
    # logits at declared atol, no-copy law; named skip without a device
    include("test_session_cuda.jl")

    # Phase 5 (§LXXVIII item D): the engine runs the models we already import
    # — llama_micro vs the oracle; SmolLM2 named skip without GESSO_SMOLLM2_DIR
    include("test_session_llama.jl")
    include("test_session_smollm2.jl")

    # Phase 6 (§LXXIX item A): the engine is auditable — one receipt per call,
    # timing/token/KV consistency, failure receipts, ids unchanged
    include("test_session_receipts.jl")

    # Phase 7 (§LXXX item B): Session fork — DECLARED identity prefix share
    # (Magenta §9.5 step 3); forked decode ids equal independent sessions,
    # generate still resets (and drops the share), fork emits no receipt
    include("test_session_fork.jl")

    # Phase 8 (§LXXXI item C): the Lava Session engine — ids equal the CPU
    # engine, fork aliases prefix pages on device, CoW leaves parent storage
    # unmoved; named skip without a Vulkan device.
    include("test_session_lava.jl")

    # Phase 6 (§LXXIX item B): Profiling — KV footprint from the page table,
    # structurally stable reports, empty sink is explicit, no CUDA
    include("test_profiling.jl")

    # Phase 9 (§LXXXII item A): mixed-backend to_device — both extension load
    # orders keep both backends' methods (in-suite order here; Lava-first via
    # a child process). Runs after both seam files so the load-state consts exist.
    include("test_to_device_mixed.jl")

    # Phase 9 (§LXXXII item A): the Autotune loop — register, gate, bench,
    # select, cache, invalidate with pure-Julia candidates. Core machinery:
    # always runs, no device, no backend imports in the loop.
    include("test_autotune.jl")

    # Phase 10 (§LXXXIII gate G2 item D): the eager-PyTorch comparison harness
    # exists and stays honest — source-inspected and --help-probed WITHOUT
    # torch, a snapshot, or a device (CI never requires any of them).
    include("test_speed_floor_harness.jl")

    # Phase 20: the host-side draft
    # seam and its sources, ported from GessoSymbolicDrafts 59553aa. No verifier.
    include("test_speculation.jl")

    # Context budget + compaction policy: pure CPU, no device.
    include("test_context_budget.jl")

    # Phase 10D (foundation hardening item A): every public name has a home —
    # export inventory + parked-empty fence. Always-on, no device/snapshot.
    include("test_export_inventory.jl")

    # Phase 10D (foundation hardening item C): the hot path is type-stable —
    # @inferred on reference_prefill / decode! / unique_kv_bytes over toy2 +
    # llama_micro. Always-on CPU; the §LXXV oracle stays the correctness law.
    include("test_type_stability.jl")

    # Phase 10E (fused decode item D): the Session-owned decode workspace is
    # REUSED and warmed `decode!` allocates O(1) per token — @allocated ceilings
    # (toy2 / llama_micro / SmolLM2, CPU + CUDA skip-or-green) plus seqlen
    # independence. Runs after test_type_stability so the packeted P-1
    # @test_broken gates are already recorded when the alloc gates report.
    include("test_decode_scratch.jl")

    # The precompile workload leaves the package image in never-run state.
    include("test_precompile_workload.jl")

    # The fused CPU attention (decode heads and the prefill window rows across
    # the pool) against the reference attention, bit for bit.
    include("test_cpu_attention_decode.jl")
    include("test_cpu_gdn_conv_decode.jl")
    include("test_cpu_sigmoid_mul.jl")
    include("test_cpu_exp.jl")
    include("test_cpu_gdn_delta_slab.jl")
    include("test_window_transpose_rows.jl")

    # Shared-input quantized projections and the CPU seq = 1 GDN decode mixer,
    # each against its reference path.
    include("test_cpu_matmul_group.jl")
    include("test_cpu_decode.jl")
    include("test_pool_elemwise.jl")

    @testset "package loads" begin
        @test Gesso.Log isa Module
        @test isdefined(Gesso, :CPUBackend)
        @test isdefined(Gesso, :glog)
        @test isdefined(Gesso, Symbol("@gfallback"))
    end

    @testset "dependency law (§VII: Gesso earns every hard dependency)" begin
        # Phase 0 law: the core package has NO third-party hard dependencies.
        # Julia stdlibs are permitted one at a time, each with a justification
        # entry here. Backends arrive as package extensions (CUDA → Phase 4,
        # Lava → Phase 8), never as core deps. Adding a dependency requires
        # editing this test. That friction is the point.
        # §LXXVI sanctioned the ONE third-party exception: JSON, for
        # config.json + safetensors header parsing.
        stdlib_allowlist = Dict{String, String}( # name => justification
            "Dates" => "timestamps for structured log events (§XLII)",
            "LinearAlgebra" => "CPU reference matmul (§LXXV Phase 2)",
            "Libdl" => "ggml dequant oracle for tests (GESSO_GGML_DIR); runtime dequant is native",
            "Mmap" => "safetensors byte region (§LXXVI)",
            "JSON" => "config.json + safetensors header parsing (§LXXVI)",
            "Sockets" => "TCP listener for the OpenAI-compatible server (src/serve)",
        )
        project = joinpath(pkgdir(Gesso), "Project.toml")
        section = ""
        declared = Dict{String, Vector{String}}()
        for line in eachline(project)
            if startswith(line, '[')
                section = strip(line, ['[', ']'])
            else
                m = match(r"^\s*([A-Za-z0-9_]+)\s*=", line)
                if m !== nothing && section in ("deps", "weakdeps")
                    push!(get!(declared, section, String[]), String(m.captures[1]))
                end
            end
        end
        unexpected =
            [d for d in get(declared, "deps", String[]) if !haskey(stdlib_allowlist, d)]
        @test isempty(unexpected) ||
              "undeclared hard deps: $unexpected — justify them here or remove them" == ""
        # weakdeps: backends arrive as package extensions (§VII). Each entry
        # is justified here; the extension is the ONLY code allowed to load it.
        weakdeps_allowlist = Dict{String, String}( # name => justification
            "CUDA" => "Phase 4 backend (§LXXVII), package extension GessoCUDAExt — never a core dep",
            "Lava" => "Phase 8 backend (§LXXXI), package extension GessoLavaExt — never a core dep; not in General registry, test env installs from source",
            "AMDGPU" => "ROCm backend, package extension GessoAMDGPUExt — never a core dep",
            "KernelAbstractions" => "kernel language for GessoAMDGPUExt, a second trigger beside AMDGPU — never a core dep",
        )
        unjustified_weak = [
            d for d in get(declared, "weakdeps", String[]) if !haskey(weakdeps_allowlist, d)
        ]
        @test isempty(unjustified_weak) ||
              "unjustified weakdeps: $unjustified_weak — justify them here or remove them" ==
              ""
    end

    @testset "logging conventions (§LXX, §XLII)" begin
        cfg = Gesso.current_config()
        old_io, old_level = cfg.io, cfg.min_level
        buf = IOBuffer()
        try
            cfg.io = buf

            # debug dropped at default min level (§: events below min are gone)
            Gesso.glog(Gesso.Log.LOG_DEBUG, :should_be_dropped; x=1)
            @test isempty(take!(buf))

            # structured events carry event name + key=value context
            Gesso.glog(Gesso.Log.LOG_INFO, :plan_selected; op=:rmsnorm, backend=:cpu)
            s = String(take!(buf))
            @test occursin("[info]", s)
            @test occursin("plan_selected", s)
            @test occursin("op=rmsnorm", s)
            @test occursin("backend=cpu", s)

            # min_level! returns the previous level
            prev = Gesso.min_level!(Gesso.Log.LOG_DEBUG)
            @test prev === Gesso.Log.LOG_INFO
            Gesso.glog(Gesso.Log.LOG_DEBUG, :now_visible; k=42)
            @test occursin("now_visible", String(take!(buf)))
            Gesso.min_level!(Gesso.Log.LOG_INFO)

            # §LXX: fallbacks are recorded, and the macro returns the fallback
            val = Gesso.@gfallback(:lava, :cuda)
            @test val === :cuda
            s = String(take!(buf))
            @test occursin("[warn]", s)
            @test occursin("fallback", s)
            @test occursin("requested=lava", s)
            @test occursin("actual=cuda", s)
        finally
            cfg.io, cfg.min_level = old_io, old_level
        end
    end

    @testset "backend interface (§XX, §XXI, §LXX)" begin
        cpu = Gesso.CPUBackend()
        @test cpu isa Gesso.AbstractGessoBackend
        @test Gesso.backend_name(cpu) === :cpu
        @test Gesso.execution_tier(cpu) == 0   # tier 0: PORTABLE_CORRECTNESS

        # §XX: capability probing is always safe; unknown capabilities are
        # false, never an error
        @test Gesso.supports(cpu, :definitely_unknown_capability) == false

        # §LXX: lowering stubs fail explicitly and identify themselves —
        # no silent substitution, ever
        @test_throws Gesso.LoweringNotImplemented Gesso.rmsnorm!(cpu, nothing)
        @test_throws Gesso.LoweringNotImplemented Gesso.matmul!(cpu, nothing)

        err = try
            Gesso.softmax!(cpu, nothing)
            nothing
        catch e
            e
        end
        @test err isa Gesso.LoweringNotImplemented
        @test err.op === :softmax!
        @test err.backend === :cpu
        @test occursin("explicit failure", sprint(showerror, err))
    end

end
