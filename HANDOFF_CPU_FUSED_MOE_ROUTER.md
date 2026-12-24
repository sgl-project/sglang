# 交接文档：`fused_moe_router_cpu` 现状与后续拆分 / 优化方向

## 1. 背景与定位

- **当前位置**：`python/sglang/kernels/aot/csrc/cpu/topk.cpp`（`tinygemm_kernel_nt`、`tinygemm_kernel`、`fused_moe_router_kernel_impl`、`fused_moe_router_cpu`）。
- **注册与绑定**：
  - `python/sglang/kernels/aot/csrc/cpu/torch_extension_cpu.cpp`（`TORCH_LIBRARY_IMPL` 注册为 `sgl_kernel::fused_moe_router_cpu`）
  - `python/sglang/srt/model_executor/cpu_graph_runner.py`（`@register_cpu_compile_fake("fused_moe_router_cpu")`）
- **唯一模型调用方**：`python/sglang/srt/models/grok.py`（Grok-1 / Grok-2，`Grok1MoE`）。
- **单测**：`test/registered/cpu/test_topk.py` 中的 `TestCustomTopK.test_fused_moe_router_cpu` 与 `test_empty_tokens_all_ops`。
- **后续计划**：由于 `fused_moe_router_cpu` 仅服务 Grok 系列，后续可从 `topk.cpp` 拆出（例如放到 `python/sglang/kernels/aot/csrc/cpu/model/grok.cpp` 或独立文件），避免与通用 MoE top-k 算子耦合。

---

## 2. 算子语义、形状与 dtype

```
logits = hidden_states @ router_weight.T          # [M, H] @ [H, E] -> [M, E] (FP32 accum)
if moe_softcapping != 0:
    logits = tanh(logits / moe_softcapping) * moe_softcapping
if correction_bias is not None:
    logits = logits + correction_bias
probs = softmax(logits, dim=-1)
topk_ids = topk(logits, k=topk).indices
topk_weights = gather(probs, topk_ids)
```

| Tensor | Shape | Dtype | 说明 |
| :--- | :--- | :--- | :--- |
| `hidden_states` | `[M, H]` | `bf16` / `fp16` | Grok-1: `H = 6144` |
| `gating_output`（`router_weight`） | `[E, H]` | **`fp32`** | Grok-1: `E = 8`（权重仅 `192 KB`） |
| `correction_bias`（可选） | `[E]` | `fp32` | 可为 `None` |
| `topk_weights` / `topk_ids` | `[M, topk]` | `fp32` / `int32` | `renormalize=False` |

### 为何不能直接用 AMX-BF16 BRGEMM

1. **dtype 不匹配**：AMX `tdpbf16ps` 只支持 `BF16 × BF16 -> FP32`，不支持 `BF16 × FP32`；直接把 FP32 router 权重截断成 BF16 会引发路由翻边。
2. **N 极小且未预打包**：Grok-1 `N = E = 8 < TILE_N(16)`，权重为普通 row-major FP32，未做 VNNI-2 打包。

### CUDA / Triton 对照（`python/sglang/kernels/ops/moe/router.py`）

- `bs < 512 && num_experts <= 8` → `fused_moe_router_cudacore_kernel`：每 token 一个 CTA，直接 FP32 CUDA-core 点积 `tl.sum(w * x)`，不用 Tensor Core。
- `bs >= 512 || num_experts > 8` → `fused_moe_router_tensorcore_kernel`：`BLOCK_M=32, BLOCK_N=max(E,16), BLOCK_K=256`，转 FP32 后 `tl.dot(a, b)`（Ampere/Hopper 走 TF32 Tensor Core）。
- 通用 FP32 router GEMM（`python/sglang/kernels/ops/gemm/router_gemm_fp32.py`）在 `M <= 64` 走 FP32 GEMV / split-K，大 `M > 512` 用 BF16×3 拆分走 BF16 矩阵单元。

---

## 3. 当前 CPU 实现与性能

当前已用 `tinygemm_kernel_nt<scalar_t, BLOCK_M, BLOCK_N>`（AVX-512 寄存器分块，参考 `gemm.cpp` / `decode.cpp`，`BLOCK_M = 4, BLOCK_N = 4`，`switch ((mb_size << 4) | nb_size)` 分发 16 个特化）+ `kTokenBlock = 16` + `parallel_for(..., threshold)` 替换原逐专家点积 `router_dot_fp32_accum`。

`OMP_NUM_THREADS=40`，单 Socket Intel Xeon（224 逻辑核），单位 `us`（Baseline 为原 `router_dot_fp32_accum`）：

| 配置 | `M=1` | `M=4` | `M=16` | `M=64` | `M=256` | `M=1024` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Grok (`H=6144, E=8, k=2, cap=30.0`, bf16) | 9.60 → **7.62** (1.26×) | 19.94 → **17.35** (1.15×) | 20.76 → **17.79** (1.17×) | 27.32 → **21.23** (1.29×) | 56.69 → **29.54** (1.92×) | 160.06 → **70.50** (**2.27×**) |
| `H=4096, E=32, k=4, cap=0.0`, bf16 | 18.13 → **13.68** (1.33×) | 26.25 → **22.79** (1.15×) | 28.91 → **23.23** (1.24×) | 41.32 → **26.04** (1.59×) | 109.74 → **46.99** (2.34×) | 391.50 → **128.61** (**3.04×**) |

---

## 4. 后续拆出与可选优化方向（按需跟进）

1. **文件拆分**：
   - 将 `tinygemm_kernel_nt` / `tinygemm_kernel` / `fused_moe_router_kernel_impl` / `fused_moe_router_cpu` 从 `topk.cpp` 移至 `model/grok.cpp`（或独立 `router.cpp`），同步更新 `CMakeLists.txt`（如需新增源文件路径）。
2. **Decode 小 `M`（`M = 1..16`）Split-K 并行**：
   - 当前仅沿 `M` 维并行，`M = 1..4` 时大量核心空转；可沿 `K`（`H = 6144`）或 `[M, E]` 二维切分再规约，压低 decode 延迟。
3. **Prefill 大 `M`（`M >= 128`）BF16×2 / ×3 补偿 AMX-BF16 BRGEMM**：
   - 参考 `mhc.cpp`（BF16×2）和 `router_gemm_fp32.py`（BF16×3），配合 `PackedWeightCache` 懒预打包 FP32 `router_weight` 为多份 VNNI-2 BF16 权重走 AMX `brgemm`。
4. **微内核与 Epilogue 细节**：
   - `ROWS == 1` 时做 2 路 K-unroll 隐藏 FMA 延迟；
   - Epilogue 向量化 `tanh` + 单趟 `exp_u20()` 缓存 `probs`（消除二次 `std::exp`）+ 复用 `SmallTopK`；
   - 若接入 `E > 64` 模型，用 `dispatch_stack_tier` 解除 `kMaxExperts = 64` 限制。
5. **通用 MoE 跨算子融合（高价值，独立于 Grok）**：
   - 对 GLM-5-Next / DSV3 等标准 MoE，将 Router Linear（`hidden @ W_gate`）与 `biased_grouped_topk_cpu` 融合为单个 kernel，消除一次 `[M, E]` 全局内存写回/重读和一次 OpenMP barrier（`M <= 64` 时单次 barrier 约 `10–15 us`）。
