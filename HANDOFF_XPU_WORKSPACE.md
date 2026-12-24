# 交接文档：XPU Graph Scratchpad Patch 问题分析与改进设计

## 1. 背景与现状

当前 SGLang 侧在 `python/sglang/srt/hardware_backend/xpu/xpu_scratchpad_patch.py` 中对外部 `sgl-kernel-xpu` 包的私有函数做了运行期 monkey-patch：
- `sgl_kernel.moe._get_moe_ws` → `safe_get_moe_ws`
- `sgl_kernel.gdn_attn._get_gdn_workspace` → `safe_get_gdn_workspace`

设计初衷是解决 `sgl-kernel-xpu` 在 `torch.xpu.XPUGraph` 录制（capture）期间扩容 scratchpad 时释放旧显存，导致早先录制好的 XPUGraph 持有悬空设备指针的问题；同时通过注册 `sgl_xpu::get_moe_ws_op` / `sgl_xpu::get_gdn_ws_op` 两个 custom op 绕过 `torch.compile` graph break。

经过对 `xpu_scratchpad_patch.py` 及其调用链路（`xpu_full_graph_backend.py`、`xpu_graph_runner.py`、`xpu_piecewise_backend.py`、`runner_backend/utils.py`）的审查，发现当前实现存在多处**正确性隐患、显存浪费与架构债**，整理如下。

---

## 2. 当前 `xpu_scratchpad_patch.py` 存在的问题

### 问题 1（P0 正确性）：Graph 后端覆盖不全，存在漏 patch 与提前释放风险
- 目前仅在 `FullXPUGraphBackend.capture_session()`（`xpu_full_graph_backend.py:120-121`）与 `XPUGraphRunner.__init__()`（`xpu_graph_runner.py:135-136`）中调用 `patch_sgl_kernel_scratchpad_buffers()` 和 `register_graph_scratchpad_owner(self)`。
- **漏覆盖路径**：
  1. `XPUPiecewiseBackend`（`python/sglang/srt/compilation/xpu_piecewise_backend.py:83-98`）独立录制 `torch.xpu.XPUGraph`，未调用 patch 也未注册 owner；
  2. `BreakableCudaGraphBackend` 在 XPU 上已用于 prefill 默认后端及 decode `breakable` 后端（`runner_backend/utils.py:118-123, 198-206`），同样未注册 owner。
- **后果**：
  - 若只开启 piecewise/breakable graph 而未经过 `FullXPUGraphBackend`，scratchpad 根本未被 patch；
  - 若 decode `XPUGraphRunner` 退出/cleanup 而 piecewise 或 breakable graph 仍存活，`_ACTIVE_GRAPH_FINALIZERS` 归零会直接调用 `reset_sgl_kernel_graph_scratchpads()` 清空全局缓冲，导致其余存活的 XPUGraph 在 replay 时踩到已释放显存。

### 问题 2（P0 正确性）：`torch.compile` Custom Op 的纯函数 / 无别名语义错误
- `xpu_scratchpad_patch.py:157-202` 注册了：
  ```python
  @torch.library.custom_op("sgl_xpu::get_moe_ws_op", mutates_args=())
  def _get_moe_ws_op(name, shape, dtype, device) -> torch.Tensor: ...
  ```
- **核心隐患**：
  1. PyTorch Dynamo/Inductor 约定返回新 `Tensor` 且 `mutates_args=()` 的 custom op 返回的是**互不别名（fresh, non-aliasing）的张量**；但该 op 实际返回的是全局持久张量的 `.narrow(0, 0, numel).view(...)` 视图；
  2. 同一模型 32+ 个 layer 调用 `_get_moe_ws_op("buf", [bs, hidden], bf16, xpu:0)` 传入**完全相同的参数**，在 Inductor/AOTAutograd 视角下极易触发错误的别名推断、算子重排或 CSE 合并，导致跨层数据覆写；
  3. 没有显式的租约/生命周期边界，若同一算子内部或嵌套调用两次请求同一个 `(name, dtype, dev)` 且同时活跃，两次调用会返回**同一块地址**并静默踩坏数据。

### 问题 3（P0 正确性）：跨 Graph Pool 污染 & Capture 异常泄漏 & 错误的设备流检测
- **跨 Pool 污染**：`torch.empty(...)` 在 `with torch.xpu.graph(xpu_graph=..., pool=...)` 上下文内执行时，显存是从**当前 graph pool** 分配的，而不是默认分配器。但 `_GRAPH_SCRATCHPAD_STATE` 是进程全局单例，不区分 `pool`：
  - `XPUPiecewiseBackend` 使用各自的 `self.graph_pool`，`FullXPUGraphBackend` 使用全局 pool；Pool A 录制期间分配并缓存的 tensor 会被复用给 Pool B 的 graph，Pool A 释放后 Pool B 持有悬空地址。
- **Capture 失败泄漏**：若 capture 中途抛出异常（OOM、IGC SIGFPE 回退等），已经写入 `_GRAPH_SCRATCHPAD_STATE` 或 `retired` 的 tensor 不会被回滚，永久占用显存。
- **设备流检测 bug**：`_is_xpu_capturing(dev)`（`xpu_scratchpad_patch.py:98-103`）调用 `torch.xpu.is_current_stream_capturing()`，查询的是 **current device** 的当前流而非参数 `dev` 对应的流；多卡同进程场景下（或跨 device 操作）判断不准确。

### 问题 4（P1 显存开销）：按 `(name, dtype, dev)` 切分 + `retired` 列表只增不减
- **无法跨算子 / 跨子缓冲共享显存**：`moe_cache` 按 `(name, dtype, dev)` 各自独立分配一块永久张量，`gdn_cache` 又独立分配一块。MoE 内部不同阶段的子缓冲、以及严格串行执行的 MoE 与 GDN 之间**无法复用同一块显存**，总常驻显存变成 $\sum$ 而非 $\max$。
- **`retired` 膨胀**：若录制顺序为小 batch → 大 batch（如 1, 2, 4, 8, 16, 32, 64），每次扩容把 `old_cur` 塞进 `moe_retired` / `gdn_retired` 永久保活，最多浪费近 **2×–N×** 显存（直到全部 graph 销毁才释放）。
- **无上限保护与 Sleep Mode 脱节**：没有常驻显存上限保护；且与 `torch_memory_saver`（sleep/wake）未打通。

### 问题 5（P1 并发与扩展性）：不支持多流 / TBO / 线程安全
- `_GRAPH_SCRATCHPAD_STATE` 与 `_ACTIVE_GRAPH_FINALIZERS` 无锁保护；
- 缓存 key 未绑定 `(device, stream/pool)`，无法支持双流 Two-Batch Overlap（TBO）或多流并发 graph（`xpu_graph_runner.py:139` 因此被迫禁止 TBO）。

### 问题 6（P1 架构债）：Monkey-Patch 外部私有 API 过于脆弱
- 强依赖 `sgl_kernel.moe._get_moe_ws` 与 `sgl_kernel.gdn_attn._get_gdn_workspace` 的内部函数名与调用约定；
- 若外部模块使用 `from ... import _get_moe_ws` 提前绑定引用，monkey-patch 会静默失效；
- 仅硬编码覆盖 MoE 与 GDN，未来新增 XPU 算子（MLA、Mamba、DSA、FP8/FP4 GEMM 等）若自建 scratchpad 会再次复现 XPUGraph 崩溃。

---

## 3. 改进方案与目标架构

### 原则判断：优先用 PyTorch 原生 Graph Pool，仅在确有必要时使用统一的 Graph-Safe Workspace

与 CPU 不同，XPU（`torch.xpu`）拥有 **PyTorch XPU Caching Allocator + Graph Memory Pool**：
- **普通临时缓冲（默认推荐）**：算子内部直接 `at::empty` / `torch.empty` 申请临时张量、算子返回即析构释放。在 Eager 下走 caching allocator 复用；在 XPUGraph Capture 下，若多个 graph 共享同一个 `graph_pool_handle()`，PyTorch allocator 自动在同 graph 跨层间及不同 graph 间复用显存块，**天然无悬空指针、无别名冲突、兼容 `torch.compile` 与多流**。
- **仅当满足以下任一条件时，才需要专用 Workspace**：
  1. 底层 SYCL/oneDNN 算子需要大块持久化 scratchpad 避免反复分配/初始化，或需要显式控制多 graph 录制时的峰值显存上限；
  2. 算子自身确实绕过 PyTorch caching allocator（应先排查并优先改为 `at::empty`）。

### 短期改进（SGLang 侧，修补当前 `xpu_scratchpad_patch.py` 风险）

1. **补齐所有 XPU Graph 后端的 patch 与 owner 注册**：
   - 覆盖 `XPUPiecewiseBackend`、`BreakableCudaGraphBackend`（XPU 分支）、`FullXPUGraphBackend`、`XPUGraphRunner`；
   - 统一通过统一的 graph lifecycle hook 注册/注销，避免漏网或提前 reset。
2. **修复 `_is_xpu_capturing(dev)` 与 pool 绑定**：
   - 使用 `with torch.xpu.device(dev):`（或传入 `stream`）检测目标设备的 capture 状态；
   - 缓存 key 引入 `(pool_id, dev)`（或 stream/pool 作用域），避免跨 pool 污染；capture 失败通过 `try/except` 回滚本次新增的缓存项。
3. **确保从大到小录制（Large-to-Small Capture Order）**：
   - 对全图/分段图强制按最大 token/batch 尺寸优先录制，使首次分配即达到高水位，将 `retired` 列表大小压到 **0**。
4. **修复 `torch.compile` 别名语义**：
   - 不要让 `custom_op` 在图内返回隐式共享全局张量的视图；改为将 workspace 作为显式输入传入，或在 C++ 算子内部直接消费（对 Dynamo 不可见），避免 Inductor 错误 CSE/重排。
5. **合并字节级共享缓冲（按 `(pool_id, dev)` 单一大块 uint8）**：
   - MoE 的多个子缓冲与 GDN 共享同一块 `uint8` buffer（按 256B 对齐切分，支持栈式/多切片单次申请），将总显存从 $\sum$ 降为 $\max$，并消除同名重入别名风险。

### 中长期目标架构（下沉至 `sgl-kernel-xpu`，彻底退休 `xpu_scratchpad_patch.py`）

1. **所有 XPU 算子统一收口到 C++ 侧**：
   - 优先排查 `sgl_kernel.moe` 和 `sgl_kernel.gdn_attn` 的临时缓冲是否可直接改为 `at::empty`（由 PyTorch XPU caching allocator + `graph_pool_handle()` 原生接管）；
   - 对确实需要复用的 scratchpad，在 `sgl-kernel-xpu` C++ 层提供统一的 `xpu::Workspace`：
     - **Capture 模式**：绑定到当前 `(device, stream, graph_pool_id)`，从当前 graph pool 分配并在该 pool 生命周期内保持物理地址稳定；若未启用大到小录制则按 pool 维度保活 retired 块，pool 销毁时统一释放；
     - **Eager 模式**：走 PyTorch caching allocator 或按 `(device, stream)` 复用并设常驻上限（如 `kMaxCachedBytes`），超出回退临时分配；
     - **对外无隐式视图泄露**：scratchpad 分配与使用完全封装在 C++ op 内部，不作为 Python custom op 返回给 TorchDynamo/Inductor，彻底消除 `torch.compile` 别名与 CSE 隐患。
2. **移除 SGLang 侧 monkey-patch**：
   - `sgl-kernel-xpu` 发布新版并设置 `_XPU_GRAPH_SAFE = True`；
   - 确认新版本成为最低要求后，直接删除 `python/sglang/srt/hardware_backend/xpu/xpu_scratchpad_patch.py` 及所有调用点。

---

## 4. 验收清单

- [ ] **全后端覆盖**：Full / Piecewise / Breakable 三种 XPU Graph 模式下运行 MoE + GDN 模型，验证无悬空指针、无提前释放。
- [ ] **Capture 顺序与显存**：按大→小与小→大两种顺序 capture，校验 `retired` 显存占用与 cleanup 后显存完全归还（RSS / `torch.xpu.memory_allocated()` 归零）。
- [ ] **Capture 失败恢复**：人为注入 capture 中途异常，确认无显存泄漏且后续 eager/capture 正常。
- [ ] **`torch.compile` 正确性**：多层（$\ge 4$ 层同构 MoE/GDN）开启 `torch.compile` + XPUGraph，对比 eager ground truth（确认无 Inductor CSE/重排导致的跨层串数据）。
- [ ] **多流 / TBO 兼容性**：若未来在 XPU 开启双流并发，验证按 `(device, stream/pool)` 隔离后无数据竞争。
