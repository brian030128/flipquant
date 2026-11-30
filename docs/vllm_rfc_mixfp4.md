### Motivation.

This RFC proposes adding a W4A4 mixed-format NVFP4 (`mixfp4`) checkpoint format and linear-kernel family to vLLM, starting with SM100. MixFP4 keeps NVFP4's storage and lets each weight MMA tile decode as E2M1 or as E0M3 (uniform INT4). The overhead results come first; the hardware and the method follow.

**Overhead vs stock NVFP4**

Measured in the paper, with each model's own maps:

| GPU | map | GEMM overhead vs stock NVFP4 | end-to-end prefill overhead |
|---|---|---|---|
| GB200 (SM100) | 256x64 | <= 2.6% | within 0.4% |
| RTX PRO 6000 (SM120) | 16x64 | <= 2.9% | within 1.1% |
| RTX 5090 (SM120) | 16x64 | <= 2.6% | within 0.4% |

New for this RFC: a GB200 GEMM sweep over 33 projection shapes (Llama-3.2-1B to Llama-3.1-405B) at M = 16 to 16384, with half of the 256x64 weight tiles E0M3.

- **MixFP4 costs a median +0.4% over stock NVFP4 at M >= 512** (132 shape-M pairs). The worst case is +6.0%, on the smallest layer (2048 x 2048).
- **The proposed kernel is 1.04x-1.25x faster than `cutlass_scaled_fp4_mm` at M >= 512** (median 1.11x). Most of that is its epilogue, not the format; see section 3 and open question 1.
- **Which format a tile uses does not matter.** A 50% E0M3 map runs within 0.4% of an all-E2M1 map.

**MixFP4 vs stock NVFP4** at M = 2048: the paper's per-tile kernel against its own stock NVFP4 build, which differ only in the per-tile format selection.

| Layer | N | K | stock NVFP4 (µs) | MixFP4 (µs) | Overhead |
|:---|---:|---:|---:|---:|---:|
| Llama-3.2-1B `o_proj` | 2048 | 2048 | 6.1 | 6.4 | +6.0% |
| Llama-3.2-1B `gate_up_proj` | 16384 | 2048 | 33.6 | 33.9 | +0.9% |
| Llama-3.1-8B `qkv_proj` | 6144 | 4096 | 21.7 | 21.9 | +0.6% |
| Llama-3.1-8B `gate_up_proj` | 28672 | 4096 | 105 | 105 | +0.2% |
| Llama-3.1-8B `down_proj` | 4096 | 14336 | 46.3 | 46.5 | +0.5% |
| Phi-4 `gate_up_proj` | 35840 | 5120 | 159 | 159 | +0.0% |
| Llama-3.3-70B `gate_up_proj` | 57344 | 8192 | 377 | 376 | -0.1% |
| Llama-3.1-405B `gate_up_proj` | 106496 | 16384 | 1,312 | 1,314 | +0.2% |

**Proposed vLLM kernel vs `cutlass_scaled_fp4_mm`** at M = 2048:

| Layer | N | K | `cutlass_scaled_fp4_mm` (µs) | proposed kernel (µs) | Speedup |
|:---|---:|---:|---:|---:|---:|
| Llama-3.2-1B `o_proj` | 2048 | 2048 | 8.6 | 6.9 | 1.24x |
| Llama-3.2-1B `gate_up_proj` | 16384 | 2048 | 37.6 | 34.1 | 1.10x |
| Llama-3.1-8B `qkv_proj` | 6144 | 4096 | 23.7 | 22.7 | 1.04x |
| Llama-3.1-8B `gate_up_proj` | 28672 | 4096 | 117 | 104 | 1.12x |
| Llama-3.1-8B `down_proj` | 4096 | 14336 | 53.3 | 48.7 | 1.10x |
| Phi-4 `gate_up_proj` | 35840 | 5120 | 175 | 157 | 1.12x |
| Llama-3.3-70B `gate_up_proj` | 57344 | 8192 | 416 | 371 | 1.12x |
| Llama-3.1-405B `gate_up_proj` | 106496 | 16384 | 1,447 | 1,293 | 1.12x |

Times are the median of 3 interleaved rounds. Setup, method and the full per-shape results are under "Any Other Things".

**Blackwell GPUs (SM100 and SM120) can run mixed-format NVFP4 MMAs**
Each operand of an FP4 MMA can be read as either E2M1 (NVFP4) or E0M3 (uniform INT4), chosen separately for A and B and per MMA, so even E2M1 x E0M3 is possible at full FP4 speed. So E2M1 activations can be multiplied directly by E0M3 weights, without dequantizing and without an extra MMA.

- **SM100 (B200/GB200):** the A and B formats are separate fields in the MMA's instruction descriptor, so switching one means changing one register value.
  ([NVIDIA forums](https://forums.developer.nvidia.com/t/does-blackwell-support-int4-native/326513), [FlashInfer RFC #3934](https://github.com/flashinfer-ai/flashinfer/issues/3934), [CUTLASS docs](https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/blackwell_functionality.html))
- **SM120 (RTX PRO 6000 / RTX 5090):** each operand's format is set by its own bit in the MMA instruction.
  ([从未公开！震惊了！Blackwell 原生支持 INT4 满血算力](https://zhuanlan.zhihu.com/p/2059376150565089368), [FlashRT INT4 Blackwell](https://huggingface.co/kernels/flashrt/int4-blackwell))

| Arch (GPUs) | MMA instruction | How A & B formats are selected |
|---|---|---|
| **SM100** (B200 / GB200) | `tcgen05.mma` (`kind::mxf4nvf4`) | Separate 3-bit fields (`a_format_`, `b_format_`; `1` = E2M1, `0` = E0M3) in the register instruction descriptor — switching is one register write per MMA |
| **SM120** (RTX PRO 6000 / RTX 5090) | `mma.sync m16n8k64` (`kind::mxf4nvf4`) | Separate bits in the SASS opcode (word 1, bit 14 = A, bit 15 = B; `0` = E2M1, `1` = E0M3) |

**Hardware-Native MixFP4 (FlipQuant)** ([arXiv 2611.18769](https://arxiv.org/abs/2611.18769), [code](https://github.com/brian030128/flipquant)) uses this for **W4A4** inference on Blackwell tensor cores. It keeps NVFP4's storage (4-bit nibbles, a UE4M3 scale per 16 elements, an FP32 tensor scale) but lets each weight MMA tile decode its nibbles in one of two codebooks:

- **E2M1**: NVFP4's grid {0, .5, 1, 1.5, 2, 3, 4, 6}, scaled with FourOverSix.
- **E0M3**: a uniform INT4 grid {0..7}.

![image](https://hackmd.io/_uploads/rydfxvTRGx.png)

- W4A4, uses tensor cores for prefill and batch decode.
- Chooses the format per **MMA tile** (8x64, 16x64 or 256x64) with a 1-bit map.

### Proposed Change.

#### 1. Checkpoint format: MixFP4 = NVFP4 + a per-16-block codebook bit

| tensor | dtype / shape | meaning |
|---|---|---|
| `weight_packed` | uint8 `[N, K/2]` | sign-magnitude nibbles, element 2j in the low nibble (NVFP4 layout) |
| `weight_scale` | float8_e4m3fn `[N, K/16]` | UE4M3 block scale; **bit 7 = 1 → the block decodes as E0M3** |
| `weight_global_scale` | fp32, per fused partition | `amax / (6·448)`, shared by E2M1 and E0M3 blocks |

- **The canonical selector is the scale sign bit, per 16-element block.** It is free (UE4M3 scales are always positive) and is already what the hardware-native SM120 path uses.
- **A tile map is a constraint on these bits, not a second format.** A hardware-native 256x64 (SM100) or 16x64 (SM120) checkpoint is a MixFP4 checkpoint whose bits are uniform within each MMA tile.
- **Kernels derive what they need at load.** A tile-granular backend such as the SM100 GEMM:
  - checks tile uniformity in `process_weights_after_loading`;
  - builds its packed map (int32 `[ceil(N/256), ceil(K/2048)]`);
  - clears bit 7 before the scales reach the tensor core.

  The emulation fallback reads bit 7 directly.
- **Checkpoint config.** `compressed-tensors` `format: mixfp4-pack-quantized` (mirroring `nvfp4-pack-quantized`), with FP4 `input_activations` (W4A4).
  - Activation quantization reuses NVFP4's `scaled_fp4_quant` with the static `input_global_scale` unchanged.

#### 2. A `mixfp4` linear-kernel family in `vllm/model_executor/kernels/linear/`

This follows the existing `nvfp4/` family: base `MixFp4LinearKernel` and `MixFp4LinearLayerConfig`, plus `init_mixfp4_linear_kernel()`. Backends go in a `_POSSIBLE_MIXFP4_KERNELS` literal list, so they appear in the generated docs tables and in `--linear-backend`.

| backend | arch | activations | selector granularity | status |
|---|---|---|---|---|
| `CutlassMixFp4Sm100` | SM100 | W4A4 | 256x64 tile | kernel done: `cutlass_scaled_flipquant_mm` ([branch](https://github.com/brian030128/vllm/tree/flipquant-sm100-gemm)) |
| `EmulatedMixFp4` | any CUDA | W4A4 | 16-block | dequantize to BF16 + `F.linear`; reference, tests, fallback |
| SM120 (RTX PRO 6000 / 5090) | SM120 | W4A4 | 16x64 | out of scope for v1; the paper's SM120 kernel patches the MMA opcode after compilation, with per-K-tile dispatch arms (the format is in the opcode) |

`can_implement` rejects layers whose bits are not uniform at the backend's granularity, so selection falls through to `EmulatedMixFp4`. The default is never silently changed.

#### 3. The SM100 W4A4 path

- **GEMM.** `cutlass_scaled_flipquant_mm` mirrors `cutlass_scaled_fp4_mm`: same operands, swizzled scales, alpha, M-dispatched tile configs and batch-invariant path.
  - It subclasses CUTLASS's SM100 block-scaled mainloop and overrides only `mma()`, which writes `b_format_` from the map before each K64 MMA. That is about 250 lines; there is no vendored copy of the collective.
  - With an all-E2M1 map it is bit-identical to `cutlass_scaled_fp4_mm`.
  - On GB200 it is 4-26% faster than `cutlass_scaled_fp4_mm` at M >= 512 with a 50% E0M3 map (median 11%, 33 shapes). Most of that comes from a no-C, 128x64 epilogue; see "Any Other Things".
- **Activations and scales.** These are identical to NVFP4 W4A4: activations come from `scaled_fp4_quant`, and `alpha = input_global_scale · weight_global_scale`. For fused layers (`qkv_proj`, `gate_up_proj`), per-partition weight global scales are reduced to their max, with the same warning NVFP4 emits when they differ.

#### 4. Model loading, sharding and scope

- **Scheme class.** `CompressedTensorsMixFp4` under `compressed_tensors/schemes/`, mirroring `CompressedTensorsW4A4Fp4`. `_get_scheme_from_parts` selects it for W4A4 MixFP4 layers. It calls `init_mixfp4_linear_kernel()` and never calls ops directly.
- **Tensor-parallel constraints for tile backends.** Column-parallel shards and fused-member boundaries must fall on multiples of 256 in N. Row-parallel K shards must be multiples of 64. Layers that violate this fall back to `EmulatedMixFp4`.
- **Out of scope for v1.** MoE / grouped GEMM, SM120 W4A4.

#### 5. Phasing

1. **Kernel.** The SM100 GEMM op, tests (37 on GB200), a benchmark, and B200 CI. Ready on the branch above.
2. **Integration.** The kernel family plus `CutlassMixFp4Sm100` and `EmulatedMixFp4`, the compressed-tensors `MIXFP4` scheme, the `docs/features/quantization/mixfp4.md` page, and an `LLM` end-to-end test.
   - Evaluation: `lm_eval` (GSM8K, MMLU, WikiText PPL) for BF16, NVFP4 and MixFP4 on Llama-3.1-8B and Qwen3-8B.
   - Performance: `vllm bench serve` on B200.
3. **Export path.** An llm-compressor recipe, plus a converter from the paper's tile maps to `mixfp4-pack-quantized`.

#### 6. Open questions

1. With an all-E2M1 map, where its output is bit-identical to `cutlass_scaled_fp4_mm`, the proposed kernel is still 4-26% faster at M >= 512 on GB200. That gain comes from the no-C, 128x64 epilogue. Should it go to `cutlass_scaled_fp4_mm` in a separate PR?
2. Naming: is `mixfp4` the right name for the format and kernel family (versus e.g. `flipquant`)?

### Feedback Period.

Two weeks from posting.

### CC List.

@mgoin @robertgshaw2-redhat @tlrmchlsmth @yewentao256 @pavanimajety @zyongye @kylesayrs @DarkLight1337

### Any Other Things.

- **Evidence for the kernel: the GB200 shape sweep.**
  - **Setup.** GB200, driver 580.105.08 (CUDA 13.0), torch 2.14.0+cu132. Kernels from the [branch](https://github.com/brian030128/vllm/tree/flipquant-sm100-gemm) at `3389da61c7`, and the paper's `libflipquant_sm100_linear.so` (stock and per-tile kernels).
  - **Method.** All kernels run on the same pre-quantized operands, with random weights and a random 50% E0M3 map. Each is timed with `triton.testing.do_bench_cudagraph` (median of 10 graph replays), in 3 rounds with the kernel order rotated. Overhead is the per-round time ratio minus 1, then the median of the rounds.
  - **Limits.** No L2 eviction and no CUPTI, unlike the paper's numbers. CUPTI numbers are to follow.
  - **Raw data.** `kernels/docs/results/vllm_rfc_shape_sweep/` in the [FlipQuant repository](https://github.com/brian030128/flipquant) has every measurement and the throughput of all six kernels.

  Throughput in TFLOP/s for a few shapes:

  | N x K (projection) | M | `cutlass_scaled_fp4_mm` | proposed kernel | paper's stock NVFP4 | paper's per-tile kernel |
  |---|---|---|---|---|---|
  | 2048 x 2048 (Llama-3.2-1B `o_proj`) | 2048 | 2007 | 2480 | 2837 | 2677 |
  | 2048 x 2048 | 8192 | 3468 | 4133 | 4272 | 4230 |
  | 6144 x 4096 (Llama-3.1-8B `qkv_proj`) | 2048 | 4358 | 4545 | 4741 | 4716 |
  | 6144 x 4096 | 8192 | 4485 | 4889 | 4820 | 4799 |
  | 28672 x 4096 (Llama-3.1-8B `gate_up_proj`) | 2048 | 4123 | 4606 | 4571 | 4561 |
  | 28672 x 4096 | 8192 | 4509 | 4952 | 4854 | 4831 |
  | 4096 x 14336 (Llama-3.1-8B `down_proj`) | 2048 | 4509 | 4938 | 5191 | 5168 |
  | 4096 x 14336 | 8192 | 4857 | 5357 | 5278 | 5293 |
  | 8192 x 8192 (Llama-3.3-70B `o_proj`) | 2048 | 4382 | 4890 | 5024 | 5016 |
  | 8192 x 8192 | 8192 | 4849 | 5336 | 5219 | 5212 |
  | 106496 x 16384 (Llama-3.1-405B `gate_up_proj`) | 2048 | 4939 | 5527 | 5447 | 5439 |
  | 106496 x 16384 | 8192 | 4354 | 4913 | 5075 | 5060 |

  <details>
  <summary>Per-shape overhead of the per-tile mechanism (paper's per-tile kernel, 50% E0M3, vs its stock NVFP4 build; %)</summary>

  | N x K | M=16 | M=128 | M=512 | M=2048 | M=8192 | M=16384 |
  |---|---|---|---|---|---|---|
  | 2048 x 2048 | +4.9 | +4.2 | +4.6 | +6.0 | +0.9 | +0.6 |
  | 3072 x 2048 | +5.1 | +4.6 | +5.0 | +2.3 | +1.5 | +1.0 |
  | 4096 x 2048 | +5.3 | +4.7 | +5.0 | +0.8 | +1.5 | +1.3 |
  | 2048 x 6144 | +2.5 | +2.2 | +2.5 | +1.7 | +0.4 | -0.0 |
  | 3584 x 3584 | +2.7 | +3.3 | +3.7 | +0.4 | +1.3 | +0.4 |
  | 4608 x 3584 | +3.6 | +3.8 | +3.5 | +1.0 | +0.7 | +0.4 |
  | 2048 x 8192 | +2.4 | +2.0 | +2.1 | +1.2 | +1.5 | +0.3 |
  | 4096 x 4096 | +3.5 | +3.3 | +3.3 | -0.4 | -0.6 | +0.1 |
  | 12288 x 2048 | +6.7 | +2.7 | +4.3 | +1.8 | +1.3 | +1.3 |
  | 6144 x 4096 | +3.5 | +3.4 | +5.4 | +0.6 | +0.4 | +0.1 |
  | 5120 x 5120 | +3.1 | +3.0 | +2.9 | +0.8 | +0.4 | +0.1 |
  | 16384 x 2048 | +6.9 | +2.3 | +0.9 | +0.9 | +0.6 | +1.1 |
  | 7680 x 5120 | +2.9 | +3.4 | +4.2 | +0.8 | +0.5 | +0.3 |
  | 4096 x 12288 | +1.9 | +1.8 | +1.5 | -0.5 | +0.1 | +0.2 |
  | 4096 x 14336 | +1.6 | +1.5 | +1.7 | +0.5 | -0.3 | +0.2 |
  | 8192 x 8192 | +2.6 | +2.0 | +1.7 | +0.1 | +0.1 | +0.3 |
  | 3584 x 18944 | +1.1 | +1.1 | +1.4 | -0.2 | +0.7 | +0.3 |
  | 10240 x 8192 | +3.1 | +2.8 | +0.6 | +0.6 | -0.5 | +0.5 |
  | 5120 x 17920 | +10.2 | +1.4 | +0.8 | +1.3 | +0.2 | -0.1 |
  | 24576 x 4096 | +4.5 | +0.7 | -0.6 | +1.8 | +0.5 | +0.3 |
  | 28672 x 4096 | +2.2 | +1.8 | -0.8 | +0.2 | +0.4 | +0.5 |
  | 37888 x 3584 | +1.7 | +1.7 | +0.2 | +0.6 | +0.1 | +0.5 |
  | 12288 x 12288 | +2.6 | +1.3 | +0.9 | -0.5 | +0.1 | -0.1 |
  | 14336 x 12288 | +1.2 | +1.2 | -0.3 | +0.1 | +0.4 | -0.0 |
  | 35840 x 5120 | +2.0 | +0.4 | +0.0 | +0.0 | -0.2 | +0.3 |
  | 8192 x 28672 | +1.1 | +2.1 | +0.2 | +0.3 | -1.4 | -0.7 |
  | 16384 x 16384 | +0.9 | +1.5 | -0.4 | +0.2 | +0.3 | +0.4 |
  | 18432 x 16384 | +0.4 | +0.3 | -0.1 | -0.3 | -1.6 | +0.2 |
  | 12288 x 28672 | +1.0 | +1.7 | -0.0 | -0.2 | +0.6 | -0.2 |
  | 57344 x 8192 | +0.5 | +0.2 | +0.0 | -0.1 | +0.8 | -0.0 |
  | 57344 x 12288 | +0.8 | -0.3 | -0.1 | +0.2 | +0.4 | +0.3 |
  | 16384 x 53248 | -0.1 | -2.4 | +0.4 | -0.1 | +0.0 | +0.1 |
  | 106496 x 16384 | +0.6 | -0.0 | +0.3 | +0.2 | +0.2 | +0.3 |
  | **median** | **+2.5** | **+1.8** | **+0.9** | **+0.4** | **+0.4** | **+0.3** |
  | **max** | +10.2 | +4.7 | +5.4 | +6.0 | +1.5 | +1.3 |

  </details>

  <details>
  <summary>Per-shape time of the proposed kernel (50% E0M3) vs <code>cutlass_scaled_fp4_mm</code> (%; negative = faster)</summary>

  | N x K | M=16 | M=128 | M=512 | M=2048 | M=8192 | M=16384 |
  |---|---|---|---|---|---|---|
  | 2048 x 2048 | -3.5 | -4.9 | -16.5 | -19.1 | -16.0 | -8.1 |
  | 3072 x 2048 | -3.1 | -4.2 | -14.4 | -15.4 | -10.2 | -10.8 |
  | 4096 x 2048 | -3.2 | -7.8 | -17.8 | -14.6 | -8.5 | -10.3 |
  | 2048 x 6144 | +1.8 | -2.6 | -9.2 | -13.2 | -9.7 | -9.3 |
  | 3584 x 3584 | -0.9 | -6.9 | -15.0 | -13.1 | -8.8 | -9.1 |
  | 4608 x 3584 | -1.5 | -6.2 | -14.4 | -7.5 | -9.6 | -8.8 |
  | 2048 x 8192 | +3.7 | -3.7 | -10.1 | -8.1 | -9.3 | -9.7 |
  | 4096 x 4096 | -0.3 | -5.4 | -13.1 | -9.8 | -8.6 | -9.1 |
  | 12288 x 2048 | -4.7 | -5.1 | -15.1 | -11.9 | -10.3 | -9.7 |
  | 6144 x 4096 | -9.5 | -6.8 | -15.2 | -4.1 | -8.0 | -8.9 |
  | 5120 x 5120 | -12.1 | -7.1 | -14.2 | -7.3 | -8.5 | -8.3 |
  | 16384 x 2048 | -3.2 | -0.3 | -14.9 | -9.3 | -10.5 | -10.8 |
  | 7680 x 5120 | -4.1 | -6.0 | -15.5 | -5.0 | -8.6 | -8.5 |
  | 4096 x 12288 | +4.7 | -2.7 | -7.8 | -7.1 | -9.5 | -8.9 |
  | 4096 x 14336 | -8.1 | -3.0 | -9.1 | -8.8 | -9.3 | -8.7 |
  | 8192 x 8192 | -3.1 | -8.3 | -14.7 | -10.2 | -9.1 | -8.2 |
  | 3584 x 18944 | -7.8 | -2.2 | -7.2 | -11.9 | -9.6 | -10.4 |
  | 10240 x 8192 | -1.7 | -2.4 | -11.5 | -10.8 | -9.5 | -8.4 |
  | 5120 x 17920 | -5.6 | -5.8 | -7.6 | -8.4 | -11.9 | -11.4 |
  | 24576 x 4096 | -1.4 | -3.1 | -15.9 | -11.2 | -9.6 | -8.8 |
  | 28672 x 4096 | -2.0 | -1.8 | -10.1 | -10.7 | -8.7 | -8.9 |
  | 37888 x 3584 | -0.9 | -2.4 | -9.8 | -10.9 | -9.6 | -9.5 |
  | 12288 x 12288 | -0.5 | -0.7 | -20.3 | -8.3 | -11.0 | -10.6 |
  | 14336 x 12288 | -0.1 | -2.3 | -13.5 | -11.1 | -12.1 | -11.0 |
  | 35840 x 5120 | +7.1 | -3.7 | -11.1 | -10.3 | -7.2 | -7.7 |
  | 8192 x 28672 | +1.3 | -3.5 | -14.3 | -12.9 | -11.2 | -9.5 |
  | 16384 x 16384 | +0.9 | -3.0 | -12.7 | -11.1 | -10.3 | -9.2 |
  | 18432 x 16384 | +0.6 | -7.6 | -11.8 | -12.6 | -11.2 | -9.3 |
  | 12288 x 28672 | +0.6 | -1.5 | -13.1 | -11.8 | -8.2 | -7.0 |
  | 57344 x 8192 | +0.1 | -3.8 | -11.4 | -11.0 | -8.5 | -11.9 |
  | 57344 x 12288 | +0.6 | -5.1 | -11.2 | -10.4 | -11.6 | -9.3 |
  | 16384 x 53248 | +0.8 | +0.5 | -12.9 | -11.8 | -5.1 | -9.4 |
  | 106496 x 16384 | +1.4 | -1.5 | -12.1 | -10.7 | -11.3 | -7.4 |
  | **median** | **-0.9** | **-3.7** | **-13.1** | **-10.8** | **-9.6** | **-9.2** |
  | **max** | +7.1 | +0.5 | -7.2 | -4.1 | -5.1 | -7.0 |

  </details>

- **Caveats.**
  - The E0M3 format enum (0) of `kind::mxf4nvf4` is not documented in the PTX ISA. It was measured on hardware (independently reproduced in the NVIDIA forum thread and FlashInfer #3934 linked above) and is re-checked by the tests. The backend is enabled for SM 10.0 only until SM103/SM11x are validated.
- **Disclosure.** AI assistance (Claude Code) was used to port the kernel and draft this RFC. The author reviewed the changes and ran the validation.
