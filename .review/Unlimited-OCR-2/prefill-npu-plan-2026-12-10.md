# Unlimited-OCR-2 prefill on Ascend：现状、语义与改法（2026-12-10）

本文回答三个问题（gather 是否必要 / prefill 语义 / 全链路数据格式），给出实测依据，
再给出按收益排序的改动方案。所有数字都注明来源；推断出来的数字单独标注。

## 0. 结论

1. **gather**：读 K/V 不需要把页 gather 成紧凑 buffer，但**选中的 12 块在一页内部是真散开的**，
   torch 侧没有"按页表读"的算子，所以必须 staging；能省掉的是 staging 之后的
   `[U,32,H,D] -> [H,U*32,D]` 重排（纯 CUDA bmm 布局偏好）和 `unique/searchsorted` 那套索引机器。
   真正的"核内按块表读 + 片上计算"只有 AscendC 融合核能做到：
   Triton 在 Ascend 上 `tl.dot` 拿不到 cube（实测 0.64 TFLOP/s，见 §5），
   FIA 又不接受每块一个的加性 bias（`route.py` 的 entmax bias），两条路都堵死。
2. **语义**：prefill 与 decode **不一致**（我此前的说法是错的）。
   - prefill 的 query 是页面图像 token（每页 900–1500 个，见 §1），没有已生成文本；
     远程 12 块是**同一页图像里更靠前**的块，本地 4 块是紧邻的 128 token（页首时伸进上一页尾部）。
   - decode 的 query 是生成文本 token；远程 12 块是**整页参考图**，本地 4 块是刚生成的文本。
   - 两者同形的只是"12 远程 + 4 本地"这条规则；KV 内容完全不同。
   - 因为每页有 29–48 块 > top-12，prefill 的路由是**真选择**，不能当空操作删掉。
3. **数据格式**：链路是 `[P,32,H,D]`（NPU page-major KV）→ `[T,12]` topk + `[T,12]` bias →
   `[H,U*32,D]`（ref 内部）→ `[T,H,D]` 输出。**输出 `[T,H,D]` 不是 CUDA 偏好**：
   它就是 Ascend 的 TND、也是下游 o_proj 的输入布局，不该改。
   要改的是输入契约（从"任意块集合 + scatter mask"改成"块表/区间 + bias 表"）和 KV 的存储布局
   （head-major 才能让选中页的切片零拷贝进 cube 操作数），不是输出。

## 1. 实测事实

### 1.1 每页图像 token 数（决定 top-12 是否真稀疏）

服务日志 `/home/c30086831/uocr2/logs/pf_mainalign15_0113.log`，c1（真实 3 页文档）：

| Prefill batch | #new-token | #cached-token |
|---|---|---|
| window 1 | 3033 | 0 |
| window 2 | 904 | 1654 |
| window 3 | 904 | 151 |

窗口结构见 `srt/models/unlimited_ocr_v2_support/document_reuse.py:170`（`plan_tail_copy`）：
每个窗口 = [页标记 | 上一页尾部 128 token | 本页（+1 页 lookahead）]。

**推断**（由上述几何推出，未直接打印）：window 1 = 两页 ≈ 2×1516+1；
window 2 的 cached 1654 ≈ 尾部 129 + lookahead 页 1516；new 904 = 下一页。
即**每页图像 ≈ 900–1500 token = 29–47 块（block_size=32）**，top-12 一定绑紧。
`per_page_image_tokens=273` 只在没有 `<PAGE>` 标记时作为兜底分桶
（`page_state.py:155`），训练格式有标记时页 id 来自标记计数，与 273 无关。

### 1.2 c32 prefill 成本构成（2026-12-08 profiler，512.7 ms/步 busy）

FIA(视觉) 59.3、Addmm 52.6、Add 52.4、格式/搬运 81.2（AsStrided 25.0 + Index 22.9 +
Copy-Transpose 19.7 + IndexPut-Transpose 13.6）、route 42.9、GroupedMatmul 18.4、
RealDiv 15.2、Unique+SearchSorted+MaskedFill 38.6、LayerNorm 13.3。MAC 5.16%、MTE2 35.0%。
视觉塔 `mm_embedding` 457 ms/请求（3 页）≈ 152 ms/页，是 prefill 最大单项。

推理：**prefill 的注意力数值计算不是大头**；要动的是索引机器（unique/sort/mask，38.6）
和 route（42.9），再往上是视觉塔。gather 本身没有单独出现在 top 表里。

### 1.3 已否认的实现

`npu_prefill.py`（per-(row, head) 的 Triton GEMV + online softmax，语义与 ref 逐块一致，
brute-force 误差 2.4e-4）：c1 TTFT 0.918→1.13 s，c32 695.8→519.7 tok/s，更慢。
原因：Ascend Triton 的 `tl.dot` 只到 0.64 TFLOP/s，给不了 cube；纯向量核在 A3 上没有出路。
**结论：在 Ascend 上，稀疏注意力必须落在 cube 上，形式只能是"稠密 tile + mask/bias"或 AscendC。**

## 2. 当前数据流（代码位置）

| 段 | 位置 | 形状 / dtype |
|---|---|---|
| KV 池 | `memory_pool.py:6944` `UnlimitedOCRV2KVPool`，NPU 侧 `main_kv_view` (`backend.py:587`) | K/V `[P, 32, H, D]` page-major |
| index-K | `backend.py:579` `index_kv_view` | `[P, 32, D_idx]` |
| 路由 | `route.py:1234` `route_prefill_triton`；NPU 上打分走 `_launch_prefill_scores_torch`（`route.py:1197`），entmax 走 torch 回退（`route.py:1074`） | `topk_idx [T,12] int32`、`bias [T,12] fp32 = (logp-mu)/sigma` |
| prefill 注意力 | `attend.py:646-686` `_dash_sparse_attn_prefill_ref` | gather `[U,32,H,D]` → `[H,U*32,D]` → bmm → 输出回写 `[T,H,D]` |
| 输出 | `backend.py:1490` | `[T, H*D]` → o_proj |

选项掩码：`page_state.py:232` `_block_page_rows`，`same = 同页图像块`、`open_row = q_page<0`；
路由候选 = `same | open_row` 且 `off_w <= q_blk - local_blocks`（`route.py` `_score_prefill_kernel`）。

## 3. 方案（按收益排序）

### P0 route：43 ms/步，8%
- 现状：先用一次 GEMM 打分（已是 cube），再逐行做 1.5-entmax 二分（fp64 归约）+ top-k，
  在 rows×W 上反复扫。
- 候选列可以先按 request 的页块区间裁掉（W≈48 而不是窗口的 ~80），矩阵小 ~40%；
  bias 只对被选中的 12 个位置有值，二分区间可以按 top-k 上界收紧。
- 目标：43 → ~20 ms/步。改动局限在 `route.py`，可离线与 Triton 路径逐位对齐。

### P1 注意力索引机器：~10–15 ms/步
- 事实：同一 request 内所有 query 的选中块并集一定落在 `[min(topk), 最后一个本地块]` 这一段
  连续**逻辑块区间**内（不必是精确并集，多算的块用 mask 清掉即可）。
- 改法：每个 request 用 block_table 的这段区间一次性取页（物理页连续时就是切片 view，
  不连续时和现在一样是 index_select），列下标 = `block - b_lo`；
  用一次 `scatter_` 从 `topk_idx` 写 sel 标志和 bias，删掉 `unique` / `searchsorted`
  （`attend.py:631-649`），两次 `masked_fill` 收成一次 mask 加法。
- 数学与 ref 完全一致，可用现有 brute-force 对齐（阈值 3e-4）。
- 仍需一次 `[H,U*32,D]` 的 permute（torch bmm 的输入要求）；
  想彻底消掉，需要把池子改成 head-major 或走 P2。

### P2 AscendC 融合块稀疏核（终态）
接口：`q[T,H,D]`（TND）、K/V 池 `[P,32,H,D]`、`block_table[R,W]`、
`topk_idx[T,12]`、`bias[T,12]`、`out[T,H,D]`。
核内按 block_table 用 MTE2 搬 16 页到 L1，cube 做 QK，按块加 bias，online softmax，PV。
一次消掉 gather、permute、scatter、masked_fill，并把 MAC 从 5% 拉起来。
这是唯一同时满足"不 gather"、"用 cube"、"保留 bias"的实现；Triton 与 FIA 都不行（§0.1）。

### P3 视觉塔：152 ms/页，prefill 最大单项
- FIA 窗口只有 64 token（AsStrided 25 ms/步来自这里），基本是 cube 空转、搬运打满。
- 和 P0–P2 正交，应并行推进；只做注意力最多拿到 prefill 的十几分之一。

## 4. 待验证（动手前先测，别假设）

1. **物理页连续性**：prefill 时每个 request 的 block_table 区间是否落在连续物理页上
   （决定 P1 是切片 view 还是 index_select；doc-reuse 的尾部拷贝已有连续段 fast path，
   `memory_pool.py:6875` `_consecutive_run`，说明至少拷贝路径是连续的）。
2. **路由候选列数**：在 prefill 里打印每行 `same` 的块数分布，确认 29–48 与 §1.1 一致。
3. **bias 影响**：确认 `has_bias` 在线上为真（train parity：本地窗口无 bias，远程块带 bias），
   这决定 P2 的接口必须带 bias 表。

## 5. 环境与代码状态

- 服务树 `/home/c30086831/uocr2/prtree`（分支 UnlimitedOCR2），测试机器 113.46.15.88，
  容器 `uocr2-perf`，芯片 15，端口 31116。
- **本地工作树比服务树新**：`attend.py`（bias train-parity 修复）、`route.py`/`dispatch.py`/
  `backend.py`（`prefill_score_geometry` torch 打分）、`deepseek_ocr.py`（相对位置 bias 预缩放）、
  `memory_pool.py`（连续段 KV 拷贝）、`profiler_manager.py`（Db 导出）都只在本地。
  §1.2 的 profiler 数字来自服务树（较旧），比较时注意基线。
- 已对齐的基线：c1 TTFT 0.892–0.905 s / 178.6–180.4 tok/s（chip12），
  chip15 0.862–0.877 s / 181.2–182.0 tok/s；c32 1.024 页/s、797.5 tok/s、prefill 占比 50.9–52.1%。
