# MiniMax-H3-Image 昇腾 A3 纯 BF16 全栈调优报告与核心算子实现

- **参赛队伍**：梧星（AtomGit ID: `m0_73358879`）
- **模型**：`MiniMaxAI/MiniMax-H3-Image`（4096 × 4096 无损 PNG，6 步 PDD，`guidance_scale=1.0`）
- **硬件与框架**：昇腾 A3（Ascend 910C 双芯 128 GB HBM）、`vLLM-Omni`、`torch_npu 2.10.0.post7`、`triton-ascend`
- **精度原则**：全程严格遵循**零量化、零跳步、零近似稀疏、无损 4K PNG 编码**；DiT 计算保持原生 BF16 输入输出与 A3 Cube FP32 累加，VAE 编码/后验采样保持 FP32。

---

## 一、端到端性能演进（实测结果）

| 版本 | 核心优化内容 | 4K 端到端时延（5×4K） | `aiperf` 550t 端到端时延 | 精度 / RGB 校验 |
|---|---|---:|---:|---|
| **Native Baseline** | 原生 `vLLM-Omni` 双卡 BF16 基线（`native-precision-evidence.json`） | **`36.218 s`**（中位数） | — | 基线参考（`zh4k-001/002` RGB SHA256） |
| **Release v1 (`dec12`)** | 双卡按行分片、双平面门控、`npu_grouped_matmul` QKV/MLP、多流 VAE（`dec12-release-check.json`） | **`28.484 s`**（`1.27×`） | — | **100% 比特级一致**（6/6 RGB SHA256 与基线完全相同，CLIPScore 偏差 `0.0000`） |
| **`opt11`** | 3-chunk 跨层 `AllGather \|\| QKV` 与 `pack \|\| QKV` 流水线重叠 | 层间 `-140 ms` | — | 100% bit-exact |
| **`opt12`** | 无损全尾段延迟提交、4-chunk `H_GRP=7` XPIPE、异步 AdaLN `AllGather`、VAE NZ 格式、Pinned D2H、16 线程 C Base64 编码 | 持续压降 | 持续压降 | 无损 BF16 / 无损 PNG |
| **`opt13-A`** | `equal4` 联合调度中提前发起 `b12` `AllGather` 通信与计算重叠 | **`16.92 s`**（`2.14×`） | **`18.02 s`** | 100% bit-exact |
| **`opt13-B`** | 自研 **AscendC LaserAttention v6b**（`L0A-Q`、UB 常驻 `O + alpha/inv`、融合 `BSND` BF16 输出、`OpCommand` 异步下发） | **`15.69 s`**（`2.31×`） | **`17.23 s`** | 原生 BF16 + FP32 累加 |
| **`opt14`（最终版）** | `equal4` 提前 restore 重叠 + **融合 Triton `B=32` 对齐 VAE 算子** | **`15.303 s`**（**`2.37×`**） | **`16.021 s`**（**`2.26×`**） | 原生 BF16 + 无损 4K PNG |

### 精度与一致性校验证据（同提示词样本 `zh4k-001` / `zh4k-002`）
- **`zh4k-001`（4096×4096 无损 PNG，67,119,898 B）**：原生基线与优化版解码 RGB SHA-256 完全一致：`040348670b143388925bac2ccc790363fc11ac19c47656f9285929fb80b03dc4`；
- **`zh4k-002`（4096×4096 无损 PNG，67,119,897 B）**：原生基线与优化版解码 RGB SHA-256 完全一致：`269aa4f6d455a47e11cda54d2688802086cff6a35e6adbaa1eaee99401b82800`；
- 完整实测 JSON 证据已随本 PR 一并提交于 `minimax-h3-a3-m0_73358879-assets/`（`native-precision-evidence.json`、`whole-image-verification.json`、`dec12-release-check.json`）。

---

## 二、核心优化技术方案

### 1. 自研 AscendC LaserAttention v6b（`minimax_rotary.py`）
针对 4K 图像长序列全量自注意力在昇腾 A3 上的片上缓存与带宽瓶颈，实现定制 AscendC 注意力算子 `LaserAttention v6b`：
- **L0A-Q 驻留与分块流水**：将 Query 块常驻 L0A，减少重复 GM/L1 搬运；
- **UB 常驻在线 Softmax 状态（`O + alpha/inv`）**：在 Unified Buffer 内直接维护 FP32 累加输出 `O` 与归一化因子 `alpha/inv`，避免中间写回 GM；
- **融合 `BSND` BF16 输出与 `OpCommand` 异步发射**：直接输出目标 `BSND` 布局的 BF16 张量并通过 `OpCommand` 异步入队，配合双头 RoPE 融合，将 5×4K 时延从 `16.92 s` 压降至 **`15.69 s`**（`aiperf 550t` 从 `18.02 s` 降至 **`17.23 s`**）。

### 2. 双卡 `equal4` 联合调度与通信计算深度重叠（`minimax_equal4.py`）
- **按行分片与双平面门控**：保留完整内积维度与 BF16 输入 / FP32 Cube 累加，通过 `npu_grouped_matmul` 与 `npu_swiglu` 实现高效门控与投影；
- **跨层 `AllGather || QKV` 与 `pack || QKV`（`opt11`）**：将 3-chunk 通信与下一段 QKV 投影并行；
- **`b12 AllGather` 提前重叠（`opt13-A`）与 `early restore overlap`（`opt14`）**：把尾部 `AllGather` 与行序恢复前移至计算间隙，在 **100% bit-exact** 前提下充分掩盖双卡 HCCL 通信延迟。

### 3. 融合 Triton `B=32` 对齐 VAE 与多流解码（`minimax_vae_npu_streams.py`）
- **融合 Triton `B=32` 对齐 VAE 算子（`opt14`）**：针对 4K 分辨率下 VAE 解码的片上对齐与小算子调度开销，使用 `triton-ascend` 编写 32-aligned 融合核函数；
- **VAE NZ 格式 + NPU 多流 tile 重放 + Pinned D2H（`opt12`）**：减少格式转换与主机回传同步等待，将最终 5×4K 时延进一步降至 **`15.303 s`**（`aiperf 550t` 降至 **`16.021 s`**）。

### 4. 后处理无损 4K PNG 与 16 线程 C Base64 编码（`minimax_png_pairs.py`）
- 保持 100% 无损 4096 × 4096 PNG 输出规范，采用并行无损 PNG 压缩与 16 线程 C 扩展 Base64 编码，大幅压缩 HTTP `b64_json` 响应构建尾延迟。

---

## 三、附带核心源码资产

位于 `docs/model-reports/minimax-h3-a3-m0_73358879-assets/`：
- `minimax_rotary.py`：自研 AscendC LaserAttention v6b 与融合 RoPE 实现
- `minimax_equal4.py`：双卡按行分片联合调度、`b12 AllGather` 与 `early restore` 通信计算重叠
- `minimax_vae_npu_streams.py`：融合 Triton `B=32` 对齐 VAE 与多流解码实现
- `minimax_png_pairs.py`：无损 4K PNG 并行编码与 16 线程 C Base64 加速

---

## 四、合规性与可复现性声明

- **无量化 / 无近似**：所有投影、自注意力与 MLP 均保持原生 BF16 输入输出与 FP32 累加，不引入任何权重量化、激活量化、跳步或跨请求缓存。
- **确定性与可复现**：支持 `--model-dir` 官方权重路径注入与 `SHA256SUMS` 文件完整性校验，所有优化均可通过环境变量开关独立对照验证。
