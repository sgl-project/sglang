# SGLang Diffusion Fast Paths

Use this guide when mapping a diffusion bottleneck to an existing fused path or
distributed overlap pattern in `sglang.multimodal_gen`. Prefer reuse and
configuration first before handing the problem to a kernel, Nsight, or
framework-specific optimization workflow.

**Key Files**
- `python/sglang/multimodal_gen/runtime/layers/layernorm.py`
- `python/sglang/multimodal_gen/runtime/layers/elementwise.py`
- `python/sglang/multimodal_gen/runtime/layers/fused_scale_shift_gate.py`
- `python/sglang/multimodal_gen/runtime/layers/rotary_embedding/utils.py`
- `python/sglang/kernels/ops/diffusion/modulate/scale_shift_triton.py`
- `python/sglang/kernels/ops/diffusion/modulate/modulate_scale_shift_jit.py`
- `python/sglang/kernels/ops/diffusion/sites/fused_ln_modulate_site.py`
- `python/sglang/kernels/ops/diffusion/sites/quality_gate.py`
- `python/sglang/kernels/ops/diffusion/sites/bitexact_gate.py`
- `python/sglang/kernels/ops/diffusion/norm/group_norm_silu.py`
- `python/sglang/kernels/ops/diffusion/norm/group_norm_silu_triton.py`
- `python/sglang/kernels/ops/diffusion/norm/group_norm_silu_twopass_triton.py`
- `python/sglang/kernels/ops/diffusion/norm/norm_triton.py`
- `python/sglang/kernels/ops/diffusion/norm/rmsnorm_onepass_triton.py`
- `python/sglang/kernels/kda_kernels/layernorm_modulate_triton.py`
- `python/sglang/kernels/ops/diffusion/norm/native_bf16_rmsnorm_triton.py`
- `python/sglang/kernels/ops/diffusion/norm/zimage_qk_rmsnorm_triton.py`
- `python/sglang/kernels/ops/diffusion/rope/rotary_triton.py`
- `python/sglang/kernels/ops/diffusion/rope/helios_qk_rope_jit.py`
- `python/sglang/kernels/ops/diffusion/rope/ltx2_rotary_triton.py`
- `python/sglang/kernels/kda_kernels/ltx2_qknorm_split_rope_jit.py`
- `python/sglang/kernels/ops/diffusion/routing/group_limited_topk_triton.py`
- `python/sglang/kernels/ops/diffusion/sites/ltx2_rmsnorm_modulate_site.py`
- `python/sglang/kernels/ops/diffusion/modulate/indexed_modulation_triton.py`
- `python/sglang/kernels/ops/diffusion/layout/ulysses_qkv_triton.py`
- `python/sglang/kernels/ops/diffusion/layout/usp_relayout_jit.py`
- `python/sglang/multimodal_gen/runtime/layers/attention/parallel/usp.py`
- `python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py`
- `python/sglang/multimodal_gen/runtime/models/dits/longcat_image.py`
- `python/sglang/multimodal_gen/runtime/models/dits/sana_video.py`
- `python/sglang/multimodal_gen/runtime/models/dits/lingbot_video_moe.py`
- `python/sglang/multimodal_gen/runtime/models/decoders/ltx_2_5_diffusion_decoder.py`
- `python/sglang/multimodal_gen/runtime/layers/moe.py`
- `python/sglang/srt/layers/moe/topk.py`
- `python/sglang/kernels/kda_kernels/residual_gate_add_jit.py`
- `python/sglang/kernels/kda_kernels/csrc/diffusion/residual_gate_add.cuh`
- `python/sglang/kernels/ops/diffusion/layout/varlen_pack_pad_triton.py`
- `python/sglang/kernels/ops/diffusion/layout/wan_causal_cache_triton.py`
- `python/sglang/kernels/ops/diffusion/norm/scale_residual_norm_cutedsl.py`
- `python/sglang/multimodal_gen/runtime/models/vaes/fast_path_gate.py`
- `python/sglang/multimodal_gen/runtime/models/vaes/flux2_vae_cuda_opt.py`
- `python/sglang/multimodal_gen/runtime/models/vaes/wan_vae_cuda_opt.py`
- `python/sglang/multimodal_gen/runtime/models/vaes/autoencoder_kl_qwenimage.py`
- `python/sglang/multimodal_gen/runtime/models/dits/qwen_image21.py`
- `python/sglang/kernels/ops/diffusion/rope/qknorm_complex_rope_jit.py`

- `python/sglang/multimodal_gen/runtime/models/vaes/qwen_image21_vae_cuda_opt.py`
- `python/sglang/multimodal_gen/runtime/models/vaes/weight_fold.py`
- `python/sglang/kernels/ops/diffusion/norm/channel_rmsnorm_finish_silu_jit.py`
- `python/sglang/kernels/ops/diffusion/norm/channel_rmsnorm_silu_nhwc_jit.py`
- `python/sglang/kernels/ops/diffusion/norm/bias_residual_add_jit.py`
- `python/sglang/multimodal_gen/runtime/breakable_cuda_graph/runner.py`
- `test/registered/kernels/ops/diffusion/test_modulate.py`
- `test/registered/kernels/ops/diffusion/test_norm.py`
- `test/registered/kernels/ops/diffusion/test_layout.py`
- `test/registered/kernels/ops/diffusion/test_routing.py`
- `test/registered/kernels/ops/diffusion/test_sites.py`
- `test/registered/kernels/ops/diffusion/test_model_fast_paths.py`
- `test/registered/profiling/test_diffusion_stage_profiler_sync.py`
- `test/registered/kernels/benchmark/diffusion/bench_qwen_image_modulation.py`
- `test/registered/kernels/benchmark/diffusion/bench_group_norm_silu.py`
- `test/registered/kernels/benchmark/diffusion/bench_residual_gate_add.py`
- `python/sglang/kernels/ops/layernorm/norm.py`
- `python/sglang/multimodal_gen/runtime/platforms/cuda.py`
- `python/sglang/multimodal_gen/runtime/layers/attention/selector.py`
- `docs/docs/sglang-diffusion/attention_backends.mdx` (repo root)

**Core Fusion Patterns**

1. Scale/Shift elementwise and gate fusion (AdaLN modulation)
- Kernels: `fuse_scale_shift_kernel`, `fuse_layernorm_scale_shift_gate_select01_kernel`, `fuse_residual_layernorm_scale_shift_gate_select01_kernel`
- Locations: `elementwise.py`, `layernorm.py`, `fused_scale_shift_gate.py`, `qwen_image.py`, and `kernels/ops/diffusion/modulate/scale_shift_triton.py`
- Use cases: `x * (1 + scale) + shift`, `a * (k + b) + c`, and Qwen-style `(layernorm/residual layernorm) + scale/shift + gate select`.
- Constraints: `x` must be CUDA and contiguous. `scale/shift` support 0D/1D/2D/3D/4D broadcast. 4D `[B, F, 1, C]` requires `L % F == 0`.
- Causal-video cold start: the 4D path uses a static capped power-of-two
  column tile rather than Triton autotuning. Do not reintroduce request-time
  autotuning here: LingBot-World calls this path once per transformer block,
  and tuning overhead can dominate its first denoise step.
- NPU fallback: `scale_shift_triton.py` uses `lazy_fallback("npu", "fuse_scale_shift_native")`.
- Validation: `test/registered/kernels/ops/diffusion/test_modulate.py` and `test_model_fast_paths.py`.

2. Norm + Scale/Shift fusion (CuTe DSL)
- Kernels: `fused_norm_scale_shift`, `fused_scale_residual_norm_scale_shift`
- Locations: `layernorm.py` and `kernels/ops/diffusion/norm/scale_residual_norm_cutedsl.py`
- Use cases:
  - `y = norm(x) * (1 + scale) + shift`
  - `y = norm(residual + gate * x) * (1 + scale) + shift`
- Constraints: `D % 256 == 0` and `D <= 8192`. `x/residual/gate/scale/shift` must pass shape and stride validation. Dtypes limited to fp16/bf16/fp32.
- Behavior: CuTe DSL compilation cached by `(dtype, ndim, D, norm_type)`. `None` tensors replaced by scalar placeholders. If constraints fail, `layernorm.py` warns and falls back to native PyTorch.

3. Bit-exact adaLN modulation and LayerNorm + modulation
- Kernels: `modulate_scale_shift`, `fused_layernorm_modulate`, and
  `fused_qk_head_layernorm`.
- Locations: `kernels/ops/diffusion/modulate/modulate_scale_shift_jit.py`, `kernels/kda_kernels/layernorm_modulate_triton.py`,
  `runtime/models/dits/flux.py`, `glm_image.py`, and `sana.py`.
- Use cases:
  - `x * (1 + scale[:, None]) + shift[:, None]` as one JIT CUDA launch.
  - BF16 `LayerNorm(x) * (1 + scale) + shift` as one Triton launch that
    reproduces the active aten BF16 reduction and rounding order.
  - GLM-Image per-head Q/K LayerNorm with the same aten-compatible reduction.
- Constraints: the JIT modulation path requires aligned contiguous CUDA
  fp16/bf16 BLC inputs with `[B, D]` scale/shift. The Triton LayerNorm path is
  BF16-specific and only claims bit-exactness for its guarded aten dispatch;
  FLUX/GLM/SANA run a live eager equality check and fail closed on mismatch.
- Validation: `test/registered/kernels/ops/diffusion/test_norm.py`,
  `test_modulate.py`, `test_sites.py`, and `test_model_fast_paths.py`.
- Workflow rule: if these models show separate norm and modulation kernels,
  check dtype, alignment, shape, BCG/compile context, and the one-time equality
  self-test before proposing another fusion.

4. Request-scoped fusion gates at `quality=lossless` or `quality=high`
- Locations: `quality_gate.py`, `fused_ln_modulate_site.py`, `denoising.py`,
  `decoding.py`, `fast_path_gate.py`, `flux2_vae_cuda_opt.py`, and
  `wan_vae_cuda_opt.py`.
- Behavior: `quality="exact"` is the bit-exact reference path; `lossless` is
  the default.
  `quality="lossless"` and `quality="high"` mount the same validated but
  non-bit-exact DiT fusions and decode-scoped VAE rewrites. `high` is
  cumulative and may additionally enable model-owned approximate paths.
  Mounting is all-or-nothing per
  transformer/fusion family; VAE gates reset after every decode.
- Current families include FLUX affine-folded LN+modulate / fused GELU sites,
  Wan cublasLt/NVFP4 GELU, Qwen added-QKV, GLM/Qwen/Hunyuan/LTX fused GELU,
  LTX RMSNorm+modulate, Hunyuan QK RMSNorm, Ideogram gated RMSNorm,
  LingBot RMSNorm, SANA-Video linear attention, generic KL VAE
  decoder rewrites used by FLUX.1/FLUX.2/Z-Image/SD3, and Wan / Qwen-Image
  VAE RMSNorm+SiLU (the Qwen-Image VAE is the Wan 2.1 VAE; its gate also
  re-expresses the `Resample` upsample input with canonical NHWC strides so
  the 2D conv runs channels_last end-to-end), and the Qwen-Image 2.1 VAE
  channels_last decode with its NHWC channel RMSNorm + SiLU kernel
  (pattern 18).
- Do not confuse request `--quality` with `--output-quality`, which controls
  output-file compression rather than model math.
- Validation: `test/registered/kernels/ops/diffusion/test_sites.py`,
  `test_norm.py`, and `test_model_fast_paths.py`.

5. Z-Image bf16-native RMSNorm modulation (Triton)
- Kernels: `rmsnorm_scale`, `rmsnorm_tanh_residual`
- Locations: `kernels/ops/diffusion/norm/native_bf16_rmsnorm_triton.py`, with
  callers in `runtime/models/dits/zimage.py` and
  `kernels/ops/diffusion/sites/fused_gate_rmsnorm_site.py`.
- Use cases:
  - `y = rmsnorm(x) * scale`
  - `y = residual + tanh(gate) * rmsnorm(x)`
- Constraints: CUDA bf16 tensors, contiguous weights, flattenable row strides,
  compatible modulation row counts, and `D <= 8192`.
- Validation: `test/registered/kernels/ops/diffusion/test_norm.py`
- Behavior: the kernels preserve Z-Image's native bf16 arithmetic. They return
  `None` when an eligibility guard fails, and the runtime wrapper executes the
  native PyTorch formula.

6. Triton LayerNorm/RMSNorm fusion
- Kernels: `rms_norm_fn`, `layer_norm_fn`, `norm_infer`
- Locations: `kernels/ops/diffusion/norm/norm_triton.py`, `layernorm.py`
- Use cases: fp32 RMSNorm with residual/dropout/rowscale/x1 branches, and inference-friendly `norm_infer`.
- Constraints: last dim must be contiguous, and `N * element_size < 64KB`.
- Validation: `test/registered/kernels/ops/layernorm/test_rmsnorm.py`.

7. Triton one-pass RMSNorm (small hidden size fast path)
- Kernel: `triton_one_pass_rms_norm`
- Locations: `kernels/ops/diffusion/norm/rmsnorm_onepass_triton.py`, `layernorm.py`
- Use case: `hidden_size <= 128` in `RMSNorm.forward_cuda`.
- `torch.compile` note: keep this path behind the custom-op wrapper in `rmsnorm_onepass_triton.py`; direct `wrap_triton` can recompile on dynamic row counts.

8. Triton RoPE fusion
- Kernel: `apply_rotary_embedding`
- Locations: `kernels/ops/diffusion/rope/rotary_triton.py`, `rotary_embedding/utils.py`
- Use case: GPT-J style RoPE when not Neox.
- Constraints: `head_size` must be even.
- NPU fallback: `rotary_triton.py` uses `lazy_fallback("npu", "apply_rotary_embedding_native")`.
- Validation: `test/registered/kernels/ops/attention/test_rope.py`.

9. LTX2 split RoPE fusion
- Kernel: `apply_ltx2_split_rotary_emb`
- Locations: `kernels/ops/diffusion/rope/ltx2_rotary_triton.py`, `runtime/models/dits/ltx_2.py`
- Use case: LTX-2 split rotary embedding over `[B, S, num_heads * head_dim]` with separate `cos` and `sin` tensors.
- Constraints: `cos` and `sin` shapes must match `[B, H, S, head_dim / 2]`, and `inner_dim == H * head_dim`.
- Workflow rule: if LTX-2 traces show a large split-RoPE PyTorch chain, check whether the LTX2-specific Triton path was disabled by shape or dtype before proposing a new RoPE kernel.

10. Shared residual-gate add fusion (LTX2, LongCat-Image, SANA, and SANA-Video)
- Kernel: `diffusion_residual_gate_add`
- Locations: `kernels/kda_kernels/residual_gate_add_jit.py`, `kernels/kda_kernels/csrc/diffusion/residual_gate_add.cuh`, `runtime/models/dits/ltx_2.py`, `runtime/models/dits/longcat_image.py`, `runtime/models/dits/sana.py`, and `runtime/models/dits/sana_video.py`.
- Use case: `residual + update * gate` in LTX2 attention/MLP residuals, LongCat-Image joint- and single-stream transformer residuals, and SANA/SANA-Video transformer blocks.
- Constraints: inputs must be same-device CUDA tensors with one dtype (`fp16`, `bf16`, or `fp32`) and `update.shape == residual.shape`. The ordinary path accepts contiguous inputs and a full or row-broadcast gate. The SANA-Video path also accepts a transposed-dense 3D residual (`stride == (tokens * hidden, 1, tokens)`), a contiguous update, and a contiguous `[1, 1, hidden]` gate; it preserves the residual stride in its output.
- Behavior: model code calls `residual_gate_add(...)` directly. The CUDA custom op is used while guards pass. On a runtime exception outside `torch.compile`, it logs once, disables the fast path for that device/dtype, and falls back to `residual + update * gate`.
- Validation: `test/registered/kernels/ops/diffusion/test_modulate.py` and `test_model_fast_paths.py`.
- Microbench: `test/registered/kernels/benchmark/diffusion/bench_residual_gate_add.py`.
- Workflow rule: if LTX2, LongCat-Image, or SANA traces show repeated elementwise `mul` + `add` ladders around attention or MLP residuals, inspect input strides and check whether this existing CUDA path was disabled by shape, dtype, layout, or a prior runtime failure before proposing another elementwise fusion. For a transposed residual plus contiguous update, do not force `.contiguous()`; the tiled path is designed to fuse the mixed-layout access.

11. MiniMax-H3 indexed AdaLN modulation and gated residual fusion
- Kernels: `indexed_scale_shift_bf16_`, `indexed_gate_bf16_`
- Locations: `kernels/ops/diffusion/modulate/indexed_modulation_triton.py`, `runtime/models/dits/minimax_h3.py`
- Use cases: H3's packed video/audio/text rows select per-token modulation with `combined_indices`; the Triton paths replace `index_select` plus scale/shift or gated residual chains in place.
- Constraints: CUDA BF16 H3 tensors, BF16 modulation tensors, contiguous disposable inputs; the gated path also requires contiguous `other`. Unsupported shapes/dtypes retain the eager formula.
- Numerical contract: the kernels explicitly reproduce H3's eager BF16 rounding boundaries. Do not replace them with a mathematically equivalent contraction without the H3 consistency check.
- Workflow rule: if H3 traces show `index_select` plus elementwise ladders around every block, check dtype, contiguity, and input-reuse eligibility before designing another modulation kernel.

12. MiniMax-H3 packed Ulysses QKV and output relayout
- Kernels: `pack_qkv_destination_major`, `usp_merge_heads`
- Locations: `kernels/ops/diffusion/layout/ulysses_qkv_triton.py`, `kernels/ops/diffusion/layout/usp_relayout_jit.py`, `runtime/layers/attention/parallel/usp.py`, and `runtime/models/dits/minimax_h3.py`
- Use cases: one destination-major QKV pack plus one collective replaces three separately prepared Ulysses input exchanges; the output JIT kernel replaces `permute(...).contiguous()` when merging gathered heads.
- Constraints: packed QKV fast packing requires CUDA fp16/bf16 Q/K/V with matching dtypes, contiguous head dimension, and eager execution. `usp_merge_heads` requires a nonempty contiguous 5D CUDA fp16/bf16/fp32 tensor and is disabled inside `torch.compile`.
- Related transport: 2-rank, peer-accessible CUDA groups can use the existing IPC A2A transport; larger or unsupported groups fall back to the normal collective path.
- Workflow rule: if an H3 Ulysses trace has three Q/K/V preparation ladders or a large output `permute + contiguous`, first prove why these existing guards missed.

13. HunyuanVideo / LTX upsampler GroupNorm + SiLU fusion
- Kernel: `triton_group_norm_silu`
- Locations: `kernels/ops/diffusion/norm/group_norm_silu.py`, `kernels/ops/diffusion/norm/group_norm_silu_triton.py`, `runtime/models/vaes/hunyuanvae.py`, and `runtime/models/upsampler/latent_upsampler.py`
- Use case: `activation(group_norm(x))` when the activation is non-inplace `nn.SiLU` and the GroupNorm is affine.
- Enablement: mainline uses `apply_group_norm_silu(...)` in HunyuanVideo VAE paths and LTX latent upsampler paths by default; there is no env toggle. The wrapper dispatches to Triton only when guards pass.
- Constraints: CUDA inference path only; no grad, `x.requires_grad == False`, `nn.GroupNorm`, `nn.SiLU(inplace=False)`, affine norm with weight and bias. Unsupported cases fall back to native `activation(norm(x))`.
- Validation: `test/registered/kernels/ops/diffusion/test_norm.py` and `python/sglang/multimodal_gen/test/unit/test_latent_upsampler_group_norm_silu.py`.
- Microbench: `test/registered/kernels/benchmark/diffusion/bench_group_norm_silu.py`.

14. Wan causal-VAE data-movement fusion
- Kernels: `cat_pad_channels_last_3d` and `dup_up3d_add`.
- Locations: `kernels/ops/diffusion/layout/wan_causal_cache_triton.py` and
  `runtime/models/vaes/wanvae.py`.
- Use cases: build causal Conv3d input plus the next compact feature cache in
  one channels-last-3D pass, and fuse `main + DupUp3D(src)` without
  materializing `repeat_interleave + permute().contiguous()` intermediates.
- Numerical contract: these are bit-exact data-movement / same-order-add
  replacements and run independently of the request-gated Wan RMSNorm+SiLU
  path. Unsupported layouts or padding fall back to the aten chain.
- `nearest_upsample_nhwc` (`layout/nearest_upsample_nhwc_triton.py`) is the
  bit-exact Triton gather behind `GatedChannelsLastUpsample` in
  `wan_vae_cuda_opt.py`; it runs on the lossless path whenever the 2D
  upsample input already has canonical NHWC strides (aten's own NHWC nearest
  kernel is several times slower), while the stride canonicalisation, the
  channels_last_3d `upsample3d` frame interleave (`_interleave_time_pairs` in
  `wanvae.py`) and the attention residual operand order (`identity + x`, so
  the sum keeps channels_last_3d) stay behind the quality gate: the first two
  change which cuDNN conv2d algorithm runs, and the layout change alters the
  reduction order of the eager RMSNorm that follows under fp32 autocast
  (Wan pipelines decode with fp32 VAE weights under bf16 autocast, where this
  was measured non-bit-exact even though the add itself is commutative).
- `conv_bias_epilogue` (`modulate/conv_bias_epilogue_triton.py`): PyTorch's
  cuDNN conv adds its bias as a separate unvectorised `add_` on channels_last
  outputs (~10% of a Wan 2.1 decode). `WanCausalConv3d._conv_with_epilogue`
  runs the conv without bias and applies it in one bit-exact pass, fused with
  the residual add for `conv2` (`residual=`) and deferred into `norm2` for
  `conv1` (`skip_bias=` + `WanRMS_norm.forward(x, conv_bias=...)`; the gated
  `wan_rmsnorm_silu` absorbs it via `conv_bias=`). `wan_rmsnorm_silu` itself
  now tiles `[ROWS, C]` pixels per program (0.63 -> ~3 TB/s at C = 96); its
  reduction tree changed, which moves ~2e-6 of the elements by one bf16 ulp
  relative to the previous kernel, within the same quality-gated contract.
- The Qwen-Image VAE (`autoencoder_kl_qwenimage.py`) uses the same
  `cat_pad_channels_last_3d` + compact-cache helper for every causal conv
  slot; single-frame image decodes keep the compact cache at the reference
  size (one frame) so peak memory does not grow.
- Validation: `test/registered/kernels/ops/diffusion/test_layout.py` and the
  `test_qwen_vae_*` cases in `test_model_fast_paths.py`.

15. Helios paired transposed RoPE
- Kernel: `fused_inplace_helios_qk_rope`.
- Locations: `rope/helios_qk_rope_jit.py`,
  `python/sglang/kernels/jit/csrc/diffusion/helios_qk_rope.cuh`, and
  `runtime/models/dits/helios.py`.
- Use case: apply Helios' transposed fp32 frequency table to already-normalized
  contiguous Q/K together, in place, instead of launching the eager
  unflatten/chunk/multiply/add/stack chain twice per attention block.
- Constraints: CUDA fp16/bf16 Q/K with matching contiguous `[B, S, H, D]`
  layouts, contiguous fp32 frequencies shaped `[B, S, 2 * D]`, even `D`, and
  pair-aligned Q/K pointers. Tensor-parallel RMSNorm keeps the eager path.
  Current real-model validation covers one H100; it is not a multi-GPU scaling
  claim.
- Numerical contract: explicit round-to-nearest fp32 operations reproduce the
  eager elementwise rounding boundaries before the result is cast back to the
  activation dtype. Correctness tests require `torch.equal`, including the
  production `[8640, 40, 128]` shape.
- Validation: `test/registered/kernels/ops/diffusion/test_helios_qk_rope.py`.
- Microbench:
  `test/registered/kernels/benchmark/diffusion/bench_helios_qk_rope.py`.
- Workflow rule: if a Helios trace still shows two transposed-RoPE elementwise
  ladders per block, check TP mode, dtype, shape, contiguity, and pointer
  alignment before proposing another RoPE kernel.

16. LingBot Video group-limited MoE routing
- Kernel: `group_limited_topk`.
- Locations: `kernels/ops/diffusion/routing/group_limited_topk_triton.py` and
  `runtime/layers/moe.py`.
- Use case: fuse the group top-2 reduction, selected-group mask construction,
  masked expert scores, and final expert top-k into one Triton program per
  token. The production configuration is 128 experts, 4 groups, 2 selected
  groups, and 8 selected experts.
- Constraints: NVIDIA CUDA, nonempty contiguous fp32 `[tokens, experts]`
  scores, at least two power-of-two experts per group, valid group counts, and
  `top_k` no larger than the selected-group capacity. Unsupported inputs keep
  the eager `torch.topk`/mask path.
- Numerical contract: the selected expert-id set matches the guarded CUDA
  reference; order is unspecified because the reference uses
  `torch.topk(..., sorted=False)`. This path is selection-equivalent and
  default-on, independent of request `quality`. The launch is registered as a
  custom op with a fake implementation, so the guarded path also works under
  `torch.compile(fullgraph=True)`.
- Validation: `test/registered/kernels/ops/diffusion/test_routing.py`.
- Workflow rule: if a LingBot Video trace still shows two group-score `topk`
  calls plus scatter/mask/final-topk launches, check the score dtype,
  contiguity, group layout, and platform before proposing another router
  kernel.

17. Qwen-Image 2.1 attention prep
- Kernels: `qknorm_complex_rope_cuda`, `qknorm_complex_rope_pack_`.
- Locations: `rope/qknorm_complex_rope_jit.py`,
  `python/sglang/kernels/jit/csrc/diffusion/qknorm_complex_rope.cuh`, and
  `runtime/models/dits/qwen_image21.py`.
- Default-on and bit-exact (`BitExactFusionGate`, first call verified against
  the eager chain): `QwenImage21Attention` projects Q, K and V with one GEMM
  over a packed `[3C, C]` weight view straight into a `[1, P+S, 3C]` buffer
  whose rows `[P:]` are the target tokens; one CUDA launch then normalizes Q
  and K in place (the `RMSNorm(cast_x_before_out_mul=True)` reduction order),
  applies the complex64 RoPE and copies the prefix K/V into rows `[:P]`, so V
  is never copied. `apply_qk_norm_rope` uses the same kernel out of place, and
  the single-element `torch.cat` on the attention output is gone. Unsupported
  layouts (B > 1, SP > 1, LoRA-wrapped or quantized projections,
  head_dim != 128) and first-sight mismatches keep the Triton
  `qknorm_complex_rope` / `qknorm_complex_rope_kv` chain.
- Validation: `test/registered/kernels/ops/diffusion/test_complex_rope.py`,
  the `test_qwen21_cuda_qk_rope_*` cases in `test_model_fast_paths.py`, and
  `python/sglang/multimodal_gen/test/unit/test_qwen_image21_cuda.py`.
- Workflow rule: if a Qwen-Image 2.1 trace still shows
  `_qknorm_complex_rope_onepass_kernel` / `_qknorm_complex_rope_kv_kernel` or
  three separate Q/K/V GEMMs per block, check the gate logs for a first-sight
  mismatch and the projection layer type before proposing another kernel. The
  remaining non-GEMM/attention time per block is the SiLU-mul and the
  residual-gate + LayerNorm chain, both measured at the DRAM roofline; a fused
  gated LayerNorm was tried and was slower than the two-kernel chain.

18. Qwen-Image 2.1 VAE decode
- Kernels: `channel_rmsnorm_finish_silu`, `channel_rmsnorm_silu_nhwc`,
  `bias_residual_add`, and `dup_up3d_add`'s bias input.
- Locations: `norm/channel_rmsnorm_finish_silu_jit.py`,
  `norm/channel_rmsnorm_silu_nhwc_jit.py`,
  `norm/bias_residual_add_jit.py` (with their `.cuh` files),
  `layout/wan_causal_cache_triton.py`, `vaes/weight_fold.py`, and
  `runtime/models/vaes/qwen_image21_vae_cuda_opt.py` (mounted from
  `optimize_vae` in `platforms/cuda.py`).
- Default-on and bit-exact: the decoder's channel RMSNorm keeps the aten fp32
  `norm(dim=1)` reduction and fuses only the pointwise finish
  (`max(norm, 1e-12)`, divide, scale, gamma, `+0.0`) with SiLU; the causal
  convs fold their symmetric `F.pad` into the conv padding, verified per
  (dtype, shape, stride) signature because cuDNN may pick another algorithm
  (only attempted above 2^18 output elements, where a bit-exact match is
  decisive; two engines with different accumulation orders agree on all but
  ~1e-4 of the elements, so small convs keep the padded path);
  aten's separate conv-bias pass disappears for each residual block's second
  conv (`bias_residual_add` applies bias and residual in one pass) and for the
  upsampler conv (`dup_up3d_add` takes the bias on the shortcut add).
- Under `quality=extra-high` / `high` (`VaeFastPathGate`, decode scoped): the
  decoder switches to channels_last, the channel RMSNorm + SiLU runs as one
  lane-group-per-pixel NHWC kernel (own fp32 reduction order, not bit-exact)
  that also takes the first conv's bias, and the nearest 2x upsample + conv3x3
  of each upsampler becomes one ConvTranspose2d(k4, s2, p1) with fp32-folded
  weights (`weight_fold.py`, shared with FLUX.2); leaving the scope restores the
  NCHW parameter layout. Measured on one SM120 GPU at 1024x1024: decode
  186.0 ms -> 159.8 ms (lossless) -> 100.4 ms (extra-high), RGBA PSNR 59 dB and
  SSIM > 0.9999 against the lossless image. The remaining extra-high decode is
  ~80% cuDNN conv time (the last up block runs six 3x3 convs at 1024x1024).
- Validation: `test/registered/kernels/ops/diffusion/test_norm.py`,
  `test/registered/kernels/ops/diffusion/test_model_fast_paths.py`, the
  `dup_up3d_add` bias case in `test/registered/kernels/ops/diffusion/test_layout.py`, and
  `python/sglang/multimodal_gen/test/unit/test_qwen_image21_vae_jit_prebuild.py`.

19. MiniMax-H3 video VAE batched decode and output kernels
- Kernels: `minimax_h3_vae_temporal_blend_write`, `minimax_h3_vae_denorm_clamp`.
- Locations: `layout/minimax_h3_vae_output_jit.py` (with its `.cuh`),
  `runtime/models/vaes/minimax_h3_video_vae/klvae.py`, `processor.py` and
  `batching.py`, and `runtime/models/vaes/minimax_h3_vae_cuda_opt.py` (one
  `VaeFastPathGate` shared with the fused QK RMSNorm+RoPE / cuDNN SDPA
  attention; mounted from `optimize_vae` in `platforms/cuda.py`).
- Not quality-gated and bit-exact (SM100+): the temporal window blend
  written straight into the output frames and the RGB de-normalization +
  clamp run as one kernel each at every level. The blend write spells klvae's
  `a * (1 - w) + b * w` and the denorm `(x - mean) / std` with one fp32
  rounding per op; `sites/bitexact_gate.py`
  verifies each site against the eager chain on first sight and falls back for
  good on a mismatch. The denorm kernel runs in place when the decode stage
  owns the frames.
- Under `quality=lossless` / `high` (`VaeFastPathGate`, decode scoped): the
  ViT decoder blocks fuse each scaled residual add into the next RMSNorm
  (`vae_vit.py`, CUDA only, rounding-level differences), and the
  tiled decode runs up to `vae_config.decoder_tile_batch` (64) spatial tiles
  and `vae_config.window_batch` (1) temporal windows per decoder forward, in
  the original order. Batching changes cuBLAS/cuDNN algorithm selection, so it
  stays behind the gate, which the CUDA installer registers (other platforms
  keep one tile per forward); `exact` keeps one tile and one window per forward,
  `--performance-mode memory` does so at every level, and FastH3 sets the tile
  cap to 0 (all of a rank's tiles).
- Validation: `test/registered/kernels/ops/diffusion/test_minimax_h3_vae_output.py` and
  `python/sglang/multimodal_gen/test/unit/test_minimax_h3_vae_fast_path.py`.
- Workflow rule: if a `lossless` H3 decode trace still runs one decoder
  forward per tile, check the gate around the decode (`use_vae_fast_path`)
  and the config caps before proposing another kernel. If the temporal blend
  or denorm kernel is absent from an SM100+ trace, look for the first-sight
  fallback warning.

20. MiniMax-H3 online FP8 video VAE decoder
- Kernels: `minimax_h3_vae_rmsnorm_fp8`, `minimax_h3_vae_residual_rmsnorm_fp8`,
  `minimax_h3_vae_residual_layernorm`, `silu_mul_quant_fp8`.
- Locations: `norm/minimax_h3_vae_residual_norm_jit.py`,
  `quantization/silu_mul_quant_fp8_jit.py` (with their `.cuh` files),
  `runtime/layers/quantization/online_fp8_linear.py` (the shared W8A8 linear
  built on `per_token_group_quant_fp8` + `apply_fp8_linear`), and
  `runtime/models/vaes/minimax_h3_video_vae/{fp8.py,fused_decoder.py}`.
- Behavior: `--component-quantizations.video_vae fp8` swaps the 144 ViT decoder
  block linears for `OnlineFP8Linear` during high decode only (SM100+, resident fp16 decode
  autocast) and, when the released block layout is recognised once at install,
  runs the blocks on the fused producers: residual add + RMSNorm + per-token
  FP8 quantization feeding each GEMM, SiLU-gated activation + quantization,
  residual add + output LayerNorm, the in-place weightless Q/K RMSNorm+RoPE on
  the packed QKV output. The original modules are restored on exit, including
  failures; exact/lossless never use or retain FP8 weights. Include conversion
  time and temporary dual-weight residency in performance/memory measurements.
- Numerical contract: close, not bit-exact (>= 99.9% identical E4M3 bins and a
  half-ulp dequantized bound per producer); the decoder output stays within a
  fraction of a percent RMS of the eager FP8 blocks.
- Validation: `test/registered/kernels/ops/diffusion/test_minimax_h3_vae_fp8_producers.py`,
  `test_minimax_h3_vae_fp8_decoder.py`,
  `multimodal_gen/test/unit/test_minimax_h3_vae_fp8_weight_update.py` and the
  FP8 cases in `test_server_args.py` / `test_vae_loader.py`.

**Faster CUDA Kernel Usage Points**

1. sgl-kernel RMSNorm and fused add RMSNorm
- Location: `layernorm.py`
- Behavior:
- Standard `bf16`/`fp16` CUDA paths use `sgl_kernel.fused_add_rmsnorm` and `sgl_kernel.rmsnorm`.
- Z-Image keeps bf16 arithmetic and uses its dedicated Triton native-norm
  kernels when their guards pass.
- `hidden_size <= 128` uses Triton one-pass.
- ROCm falls back to native.

2. Attention backend selection (FlashAttention, Sage, SDPA)
- Locations: `platforms/cuda.py`, `attention/selector.py`, `docs/docs/sglang-diffusion/attention_backends.mdx`
- Behavior: CUDA prefers FlashAttention (FA3/FA4) when supported, otherwise Torch SDPA. Force via `--attention-backend` or `global_force_attn_backend`.

3. FlashInfer RoPE (Q/K inplace)
- Location: `rotary_embedding/utils.py`
- Behavior: `flashinfer.rope.apply_rope_with_cos_sin_cache_inplace` when available, otherwise Triton RoPE fallback.

4. Varlen USP attention pack/scatter
- Locations: `runtime/layers/attention/layer.py`, `kernels/ops/diffusion/layout/varlen_pack_pad_triton.py`
- Behavior: masked `USPAttention.forward` can gather dense Q/K/V into packed `[total_valid, H, D]` rows with `fused_pack_qkv`, run varlen attention, then scatter back with `fused_scatter_to_padded`.
- Validation: `test/registered/kernels/ops/diffusion/test_layout.py` and `test_model_fast_paths.py`.
- Workflow rule: if a masked attention trace spends time in Python/advanced indexing pack or scatter, first check whether this fused varlen path should have engaged.

**QK Norm Optimization**

- Entry point: `apply_qk_norm` in `layernorm.py`.
- Fast path: JIT fused inplace QK norm from `python/sglang/kernels/ops/layernorm/norm.py` via `fused_inplace_qknorm`.
- Preconditions for fused path:
  - CUDA only.
  - `allow_inplace=True` and `q_eps == k_eps`.
  - `can_use_fused_inplace_qknorm(head_dim, dtype)` returns true.
  - Supported head dims: `64, 128, 256, 512, 1024`.
- Behavior: Fused path operates on `q` and `k` in place after reshaping to `[B, -1, head_dim]`. If preconditions fail, fall back to per-tensor RMSNorm.
- Validation: `test/registered/kernels/ops/layernorm/test_qknorm.py`.

**QK Norm + RoPE Optimization**

- Entry point: `apply_qk_norm_rope` in `layernorm.py`.
- Fast path: JIT fused inplace QK norm + RoPE from `python/sglang/kernels/ops/diffusion/rope/qknorm_rope_jit.py` via `fused_inplace_qknorm_rope`.
- Toggle: `SGLANG_ENABLE_FUSED_QKNORM_ROPE=1` keeps the fused path enabled by default.
- Preconditions for fused path:
  - CUDA only.
  - `allow_inplace=True` and `q_eps == k_eps`.
  - `q` / `k` are contiguous 4D tensors with the same shape.
  - `q.dtype` is `fp16` or `bf16`, and norm weights match tensor dtype.
  - `can_use_fused_inplace_qknorm_rope(head_dim, rope_dim, is_neox, dtype)` returns true.
  - Supported head dims: `64, 128, 256`.
- Behavior: `apply_qk_norm_rope` prefers the fused JIT kernel when all guards pass; otherwise it falls back to `apply_qk_norm(...)` plus `apply_flashinfer_rope_qk_inplace(...)`.
- Validation: `test/registered/kernels/ops/diffusion/test_rope.py`.
- MiniMax-H3: the H3 DiT calls `fused_inplace_qknorm_rope` directly for BF16
  head dim 128 with 96 rotary dims, NeoX layout, and
  `round_norm_before_rope=True`. This flag is part of H3's eager numerical
  contract. Compiled execution deliberately falls back to separate eager
  operations.
- Workflow rule: treat LTX2 traces that miss the generic fused path as an enablement/shape-guard issue first, and check the separate LTX2 split-RoPE path before proposing new attention-prep kernels.

**Nunchaku Fused GELU MLP**

- Entry point: `_fused_gelu_mlp` in `runtime/models/dits/flux.py`.
- Fast path: Nunchaku checkpoints can fuse `fc1 GEMM + GELU + shift + re-quant + fc2.lora_down` before the second GEMM instead of materializing a standalone GELU activation.
- Scope: this is a model-specific fast path for Nunchaku-quantized FLUX-family checkpoints.
- Workflow rule: if a Nunchaku trace shows split `fc1 -> gelu -> quant -> fc2.lora_down`, treat it as a missing existing fast path before proposing a new fusion.

**NVFP4 / Nunchaku Packed QKV**

- Entry points: `runtime/models/dits/flux.py`, `runtime/models/dits/flux_2.py`, and the FLUX config remapping in `configs/models/dits/flux.py`.
- Fast path: quantized FLUX-family checkpoints can store attention projections in packed QKV form, and SGLang intentionally switches to `MergedColumnParallelLinear` paths such as `to_qkv`, `to_added_qkv`, and `to_qkv_mlp_proj` instead of separate `to_q`, `to_k`, `to_v`.
- FLUX.2 NVFP4 note: `flux_2.py` explicitly enables fused packed QKV when `quant_config` is `ModelOptFp4Config`, because the NVFP4 checkpoint stores image-attention QKV packed on disk.
- Nunchaku note: raw and converted Nunchaku checkpoint names are remapped onto fused `to_qkv` / `to_added_qkv` names in `configs/models/dits/flux.py`; correctness on NVFP4-style checkpoints also depends on quant metadata such as `wtscale` and attention `wcscales`.
- Workflow rule: if an NVFP4 or Nunchaku trace shows split `to_q -> to_k -> to_v` where packed QKV is expected, treat it as a missing quantized fast path or checkpoint-format mismatch before proposing a new attention fusion.

**SANA Packed Projection GEMMs**

- Entry point: `runtime/models/dits/sana.py`.
- Fast path: SANA self-attention uses one `MergedColumnParallelLinear` `to_qkv` GEMM for Q/K/V, and SANA cross-attention uses one `MergedColumnParallelLinear` `to_kv` GEMM for encoder K/V.
- Scope: this is a mainline SANA model fast path. Query projection in cross-attention remains separate because it uses denoising hidden states, while K/V share step-invariant encoder hidden states.
- Workflow rule: if a SANA trace shows separate self-attention `to_q`, `to_k`, `to_v` GEMMs, or separate cross-attention `to_k` and `to_v` GEMMs, treat that as a regressed existing packed-projection path before proposing a new GEMM fusion.

**Request-Scoped DiT Fusions with Breakable CUDA Graphs**

- DiT sites at `quality=lossless` or `quality=high` are mounted at a request boundary. BCG warmup uses
  the model's lossless sampling default unless a quality-aware graph variant
  was captured explicitly.
- A graph captured before the request-quality mount retains the lossless module
  branches. Replaying it after the mount silently bypasses the requested fused
  kernels even when the tensor signature matches.
- Workflow rule: an lossless/high+BCG cell is valid only when the model has no
  request-scoped DiT quality sites, or when logs prove those sites were mounted
  before the matching graph capture. A mount after `[Diffusion BCG] captured`
  invalidates the row; do not use its latency or output as request-quality
  evidence.

**Recent Model Audit Boundaries**

- LongCat-Image supports breakable CUDA graph at fixed, captured resolutions.
  Its DiT always receives a 512-token prompt body, so different raw prompt
  lengths reuse the same graph signature without padding. A model-specific
  pass-through padder prevents the generic buckets from expanding this fixed
  shape into unused graph signatures.
  The model still has split image/text QKV projections and performs
  joint-stream `cat`/split inside each single block. Do not misclassify those
  as a missed existing packed path; they are model-local structural
  opportunities that need their own weight-loader and parity coverage.
- SANA-Video already packs self QKV and cross KV. For fixed 832x480 serving,
  its default 300-token prompt shape can reuse one breakable CUDA graph without
  generic text-bucket padding. An H200 81-frame, 8-step run measured
  920.6--925.3 ms/step eager versus 797.8--798.9 ms/step with BCG, with
  bit-exact final videos; reserved peak memory increased by about 3.4 GB.
  Its conv/modulation formulas mirror SANA, but it does not yet call SANA's
  bit-exact bias-SiLU, bias-GLU, residual-gate, LayerNorm-modulation, or
  one-time contiguous-layout helpers. Reuse or extract those helpers before
  authoring a video-only kernel.
- LingBot Video MoE's router implements sigmoid+bias grouped top-k in
  `multimodal_gen/runtime/layers/moe.py` and uses the default-on fused Triton
  selector when its CUDA layout guard passes. Check that guard before treating
  the `topk`/mask chain as a new opportunity. Its fused Triton RMSNorm row
  kernels remain request-gated by weight dtype and hidden size at
  `quality=lossless` and `quality=high`; check those separate quality-site
  guards before treating an expanded `pow/mean/rsqrt` chain as new work.
- LTX-2.5 reuses the mature LTX-2 DiT paths. Treat the optional diffusion
  decoder separately: confirm NATTEN `na3d` is active, then inspect its
  per-block 3D RoPE construction and split QKV/SwiGLU projections.
- Cosmos3 Edge inherits the existing Cosmos3 attention-prep fusions. Profile
  the dense squared-ReLU MLP before proposing another Cosmos kernel, and do not
  repeat the closed experimental Cosmos BCG direction without solving its
  model-state lifecycle problem.

**Common Entry Points in Diffusion Models**
- AdaLN modulation: `LayerNormScaleShift`, `RMSNormScaleShift`, `ScaleResidual*` in `layernorm.py`.
- Bit-exact adaLN modulation / LayerNorm folding: `modulate_scale_shift` and
  `fused_layernorm_modulate` through `flux.py`, `glm_image.py`, and `sana.py`.
- Request-scoped lossless/high acceleration: `QualityGatedFusion` in
  `quality_gate.py`, `_maybe_toggle_quality_fusions` in `denoising.py`, and
  `use_vae_fast_path` in `decoding.py`.
- Bit-exact first-sight verify/disable: `BitExactFusionGate` in
  `bitexact_gate.py`, used by FLUX / GLM / Sana / Ernie fused norm sites.
- Qwen-Image gating: `fuse_layernorm_scale_shift_gate_select01_kernel` and `fuse_residual_layernorm_scale_shift_gate_select01_kernel` through `fused_scale_shift_gate.py` and `qwen_image.py`.
- Z-Image native norm modulation: `rmsnorm_scale` and `rmsnorm_tanh_residual`
  in `kernels/ops/diffusion/norm/native_bf16_rmsnorm_triton.py`, with callers
  in `zimage.py` and `sites/fused_gate_rmsnorm_site.py`.
- HunyuanVideo VAE and LTX upsampler GroupNorm+SiLU: `apply_group_norm_silu` in `hunyuanvae.py` and `latent_upsampler.py`; default-eligible when wrapper guards pass.
- MiniMax-H3 indexed modulation: `_modulate_scale_shift` and `_modulate_gate` in `minimax_h3.py`, backed by `kernels/ops/diffusion/modulate/indexed_modulation_triton.py`.
- MiniMax-H3 Ulysses relayout: `_usp_input_all_to_all_packed_qkv` and `usp_merge_heads` through `runtime/layers/attention/parallel/usp.py`.
- QK norm: `apply_qk_norm` used in `flux.py`, `flux_2.py`, `qwen_image.py`, `zimage.py`, `wanvideo.py`, `ltx_2.py`, `hunyuanvideo.py`.
- QK norm + RoPE: `apply_qk_norm_rope` in `layernorm.py`; use this path when the model wants fused attention prep instead of separate QK norm and RoPE calls.
- LTX2 split RoPE: `apply_ltx2_split_rotary_emb` in `ltx_2.py`.
- LingBot Video MoE routing: `LingBotVideoRouter._group_limited_topk` uses
  `group_limited_topk` through the diffusion facade when the CUDA layout guard
  passes, otherwise it retains the eager reference chain.
- LTX2 RMSNorm+modulate and FFN GELU epilogue under `quality="lossless"` and `quality="high"`:
  `LTX2_RMS_NORM_MODULATE.mark` / `fused_ltx2_rms_norm_modulate` in
  `kernels/ops/diffusion/sites/ltx2_rmsnorm_modulate_site.py` (mount-based
  `QualityGatedFusion`, not a first-sight `BitExactFusionGate` — the fused
  kernel is <=1 ULP off aten, so it is request-gated instead of verified),
  wired at the six `LTX2TransformerBlock` adaLN sites in `ltx_2.py`.
- Shared residual-gate add: `ltx_2.py`, `sana.py`, and `sana_video.py` call `residual_gate_add` from
  `kernels/kda_kernels/residual_gate_add_jit.py` through the diffusion facade for attention,
  cross-attention, and MLP residual updates; SANA-Video's transposed residual
  uses the mixed-layout tiled kernel without an intermediate contiguous copy.
- Wan causal VAE: `cat_pad_channels_last_3d` and `dup_up3d_add` in
  `wanvae.py`, backed by `kernels/ops/diffusion/layout/wan_causal_cache_triton.py`.
- Varlen USP attention: `fused_pack_qkv` and `fused_scatter_to_padded` in `attention/layer.py`.
- SANA packed projections: `to_qkv` and `to_kv` in `sana.py`.
- Nunchaku fused GELU MLP: `_fused_gelu_mlp` in `flux.py` for quantized FLUX-family checkpoints.
- NVFP4 / packed QKV attention: `to_qkv`, `to_added_qkv`, and `to_qkv_mlp_proj` in FLUX-family quantized paths.
- RoPE: `_apply_rotary_emb` prefers Triton; Q/K RoPE prefers FlashInfer when present.

**Existing Overlap / Communication Families**

- Ulysses / USP attention: treat `all_to_all`, `ring_attn`, and head / sequence reshards as an existing distributed attention family, not a new overlap idea.
- Cross-node SP: current server args support `--nnodes`, `--node-rank`, and
  `--dist-init-addr`. Prefer node-local Ulysses multiplied by cross-node Ring;
  keep encoders replicated and verify each model's Ring admission before
  treating cross-node transport as a new framework gap.
- MiniMax-H3 TP AdaLN: the DiT stacks every block's TP-local AdaLN projection and performs one batched all-gather before the block loop when `_can_batch_block_adaln()` passes. One all-gather per block indicates that this existing batching path missed.
- MiniMax-H3 final projections: H3 removes dead text/padding rows before the final TP column gathers and combines video/audio for the SP row gather. Preserve that ordering when optimizing output communication.
- Turbo-layer async all-to-all: `all_to_all_single(..., async_op=True)` plus staged waits already form an existing overlap family in `turbo_layer.py`.
- TorchInductor compute / communication reorder: `torch._inductor.config.reorder_for_compute_comm_overlap = True` can already partially overlap compiled denoise traces.
- Breakable CUDA graph: `runtime/breakable_cuda_graph/runner.py` captures
  fixed-resolution DiT segments around eager attention/collectives for
  supported pipelines. It is mutually exclusive with `torch.compile` and
  Cache-DiT. The model's default resolution is captured automatically; put
  every additional served resolution in `--warmup-resolutions`, and use
  `--bcg-text-buckets` for prompt signatures. Check this path before proposing
  a second graph-capture mechanism for launch-bound traces.
- A valid BCG benchmark must show `[Diffusion BCG] captured` and no support
  disable, capture failure, `serving signature MISSED`, or eager-fallback
  marker. Width and height are not the whole signature: public
  `--warmup-resolutions` does not override a video model's synthetic warmup
  frame count, so a short profiling request can capture the default temporal
  shape and then miss during serving. Reject that timing instead of labeling
  it BCG.
- LongCat-Image uses this generic runner directly: one 1024x1024 capture covers
  short and long prompts because text conditioning is fixed at 512 tokens.
  Keep eager as the baseline because the gain is hardware-dependent; an H200
  50-step, three-prompt run measured 177.0--177.3 ms/step eager versus
  173.1--173.3 ms/step with BCG, with bit-exact final images.
- SANA-Video uses this runner directly at declared 832x480 resolutions. Its
  default text pipeline always emits 300 prompt slots, so one graph covers
  different raw prompt lengths without padding cross-attention to 512 slots.
- Dual-stream diffusion models: `use_dual_stream = True` in models such as `hunyuan3d.py` is an existing overlap family.
- Workflow rule: if a hotspot is communication-heavy, rule out these in-repo overlap families before proposing a brand new overlap design.

**Historical PR Watchlist**

These SGLang PRs are useful as upstream direction and prior art, not as
current-main behavior. Re-check the PR state and the active source tree before
relying on any file path, flag, or claim about whether the work has merged.

- Norm, modulation, and packed projection fusions:
  - #24025 LTX2 QK norm fusion.
  - #24059 Helios fused norm modulation.
  - #24117 Z-Image packed QKV.
  - #19488 Wan cross-block elementwise fusion.
  - #19249 Z-Image `scale residual norm scale shift` plus `add gate norm` fusion.
  - #18897 dual norm fusion for FLUX-family paths (draft).
  - #20429 Qwen-Image layernorm and `fuse_scale_shift_gate_select01` work.
  - #20530 MOVA fused RMSNorm + interleaved RoPE.
  - #29361 LTX2 residual-gate CUDA fast path for `residual + update * gate`.
  - #34172 LTX2 quality-high fusion; #34305/#34314 Ideogram eager fusions.
  - #34584 Wan TI2V modulation/RoPE; #34616 FLUX2; #34617 Hunyuan;
    #34619 GLM; #34620 ERNIE; #34928 SANA; #34932 Cosmos3; #35728
    SANA-Video linear attention.
  - SANA-Video shared-kernel reuse and LingBot request-gated RMSNorm are now
    current-main fast paths; verify the source tree before treating their
    historical PRs as open work.
- VAE and decode-side acceleration:
  - #22531 LTX2 parallel VAE support and #20927 batched tiled VAE decode (draft).
- Attention, communication, and runtime scheduling:
  - #22805 FLUX.2 packed QKV for all-to-all.
  - #21742 hybrid attention schedule.
  - #24053 USP attention with replicated prefixes.
  - #18764 dynamic batching v0.
  - #24200 disaggregated diffusion v2.
- Cache and CUDA graph:
  - #21613 TeaCache refactor.
  - #24227 WanVideo TeaCache skipping fix.
  - #20447 TeaCache support for GLM-Image, Qwen-Image, and related models.
  - #19516 Qwen-Image CUDA Graph.
  - #21912 Z-Image Turbo FP8 full quantization and CUDA Graph.
  - #34174 automatic default-resolution BCG warmup; #34210 Z-Image BCG
    correctness; #34929 LTX2.3 BCG; #35724 LongCat-Image BCG; #35729
    SANA-Video fixed-300-token BCG. #34618 is a closed Cosmos BCG experiment,
    not a reusable mainline fast path.

**Constraints and Fallbacks**
- `scale_shift` Triton requires CUDA + contiguous `x`. NPU swaps to native.
- Bit-exact BF16 LayerNorm+modulate requires the guarded aten-compatible shape
  and a successful live equality check; request-gated affine folding is a
  separate non-bit-exact path.
- CuTe DSL fused norms require `D % 256 == 0` and `D <= 8192`.
- Triton norm kernels error on feature size >= 64KB.
- FlashAttention requires fp16/bf16 and SM80+; otherwise SDPA.

**Integration Checklist for New Models**

1. Reuse `LayerNormScaleShift` or `ScaleResidual*` modules instead of re-implementing fusion logic.
2. Keep tensors contiguous and satisfy D alignment (`% 256`) and size (`<= 8192`) for CuTe fused paths.
3. Use `fuse_scale_shift_kernel` for AdaLN modulation and keep a PyTorch fallback.
4. Use `apply_qk_norm` and ensure head_dim is in the supported list for fused QK norm.
5. If using FlashInfer RoPE, avoid `pack qkv` and ensure Q/K are contiguous.
6. For attention, follow `selector.py` priority; override with CLI only if needed.
7. For LingBot-style grouped routing, reuse `group_limited_topk` only when its
   predicate accepts the exact group layout; keep the eager selection chain as
   the fallback.

**When Extending or Modifying Kernels**
- Add `torch.library.custom_op` and `register_fake` for compile and meta support.
- Keep CuTe compile cache keys aligned to `(dtype, ndim, D)`.
- Avoid implicit broadcasts that force hidden `contiguous()` copies.
- Preserve NPU and ROCm fallback paths.
- If none of the families above match, package the evidence from the benchmark/profile skill and hand the kernel work to the appropriate kernel, Nsight, or framework-specific optimization workflow.
