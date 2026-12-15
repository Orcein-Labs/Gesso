# Changelog

## v0.1.0 (2026-12-15)

This is the first tagged release.

### Models
- **Qwen3.8 (`qwen4exp`) runs on the CPU and on Lava.** This hybrid has DeltaNet and attention layers, hyper-connections, per-layer embeddings and mixture of experts. Fused `hc_*_down_inject`, `attn_qkv_gate` and `ssm_beta_alpha` projections are supported. The tokenizer maps the qwen4 pre-tokenizer to the Qwen3.5 BPE splitter.
- **Nanbeige looped architecture.** Adds the Llama SPM tokenizer, Lava weight-alias deduplication, interleaved RoPE in GGUF import, and a captured Lava fast runner.
- **LFM3 on Lava.** A captured fast runner with fused GateUp/SwiGLU, and W(4/8/16) window verify and rollback.

### Speculative decoding
- **DFlash2 drafter for qwen4exp.** It uses causal attention, tap-layer stream means, split block logits, a 5-layer Q8_0 drafter on the device, and two-stage GPU top-k.
- **Faster rollback.** GDN/PLE replay rollback dropped from 169.8 ms to 5.0 ms.
- **Other drafters.**
  - a dense tied-loop drafter;
  - MTP support for `qwen35moe`;
  - a zero-VRAM suffix n-gram (PLD) drafter;
  - an external draft hook on `fast_verify_window!`.

### Lava (Vulkan) backend
- **Decode:**
  - `_decode_window!`;
  - shadow GDN replay;
  - zero-allocation append-only KV slabs;
  - F16 KV with prefix snapshots via `vkCmdCopyBuffer`;
  - fused add+RMSNorm.
- **Kernels:**
  - u32 decoders for IQ3_S, IQ2_S, IQ3_XXS and IQ4_XS;
  - hardware `OpSDot` (dp4a) and Q8_1 activation kernels;
  - a fused Q8_0 `hc_mix`;
  - a zero-allocation fused prefill softmax.
- **Mixture of experts:**
  - a GPU MoE router;
  - a windowed hot-expert pool with anti-thrash eviction;
  - a shared GPU miss-scratch slab;
  - a static GPU/CPU expert split (`GESSO_NCMOE`).
- **VRAM and GC:** the VRAM budget is fixed, scratch GC spikes are gone, and `Lava.capture`/`replay!` is used for T=1 decode.

### AMDGPU backend
- Tested on an MI325X. `docs/backends.md` has a tested-hardware table.
- Quantized dot kernels use one lane per sub-block.
- Quantized prefill dequantizes the weights once, then runs a rocBLAS SGEMM.
- Device GEMV/GEMM tests check against the KernelAbstractions CPU backend and an F64 reference.
- The GGUF element decoders are shared between Lava and AMDGPU (`ext/gguf_elem_decode.jl`), and IQ1_M is in the shared set.
- Fixed for KernelAbstractions 0.10.7 (`launch_setup` arity) and a `nothing` weight in the Gemma segment norm.

### CPU
- Batched AVX2 IQ3_S MoE GEMV.
- A unified Float32 path for experts that miss the GPU pool. This fixes a T=8 divergence.
- `madvise` hints on the mmap.
- `::Any` fields removed from the hot structs.
- The L2 norm and embedding paths no longer allocate.
- `GESSO_DISABLE=prefault` is now honored when prefaulting host experts.

### Server
- **Tool-call fix.** The Qwen3.5 XML tool-call parser no longer throws `StringIndexError` when a key, value or function name ends in a non-ASCII character.
- **Streaming.** The streaming parser now uses zero-copy views.

### Tests
- The ggml trait check is now reported as skipped when libggml is missing. Before, it passed silently.

### License
- Apache-2.0. LICENSE, NOTICE, README and Project.toml agree.
