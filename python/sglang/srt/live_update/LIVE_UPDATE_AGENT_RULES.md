# Live Update Agent Rules

| ID | 操作 |
|---|---|
| 01 | 编辑前调用 `sglang.srt.live_update.capabilities(records, source_tree, ...)`。确认 `ready` 并固定 `tree_digest` 与 `capability_epoch`。 |
| 02 | 优先选择 `live_entries` 中已有观测的计算函数或获准的 SERVE 入口，逐项核对路径、符号和授权范围。候选代码不能给自己授权。 |
| 03 | 保持 Python 签名、默认值、注解、装饰器、闭包、类布局与定义顺序。Kernel 还须保持 ABI、特化参数及适配器覆盖。 |
| 04 | 优先内联小型单调用者 helper。可新增无装饰器、无递归、无逃逸的单跳模块私有函数，只能由本文件已准入的改动函数直接调用。模型结构变更需要重启。 |
| 05 | 优先复用已有绑定。新增顶层或局部 import 时，确保各活跃 rank 已加载相应模块，绑定名全新且只供获准函数使用。准备阶段须再次核实符号身份。 |
| 06 | 保持容量、持久缓存、池、注册表、全局状态、线程和权重生产约束。禁止通过别名、移动代码或绕过检查降低所需重启等级。 |
| 07 | 仅当所有阻断项的 `rewrite_allowed` 均为真时，才可尝试语义等价改写。整个补丁最多改写两次，每次重新规划。 |
| 08 | 用 `stage_for_plan` 预览完整补丁，执行前用最新记录重新调用 `plan(..., base_digest=tree_digest, capability_epoch=capability_epoch)`。显式决定是否授权 `evaluate_apply_policy` 的 `allow_fallback`，默认关闭。 |

## 决策

| 返回值 | 动作 |
|---|---|
| `live` | 按计划应用，独立处理图、后端、权重和事件循环标志 |
| `reject` | 保留代码，选择等价改写或显式授权 fallback |
| `restart` | `WARM_RESTART` 重启 worker 和 detokenizer，`WEIGHT` 额外重载权重 |
| `external_cold_start` | `FULL_RESTART` 只能外部冷启动，检查 `reload_weights` |
| `refresh` / `fix_source` | 更新证据或修复输入，重新检查。禁止自动执行 |

## 拒绝码映射

只要有一项阻断原因禁止改写，就停止改写。

| code | category | Agent 动作 |
|---|---|---|
| LU_NEW_HELPER | REWRITE | 内联小型纯计算 |
| LU_TOP_IMPORT | REWRITE | 复用模块已有绑定 |
| LU_IMPORT_NOT_READY | REWRITE | 移除新增局部导入并复用已有绑定 |
| LU_SIGNATURE_CHANGED | REWRITE | 保持原接口，改为局部计算 |
| LU_KERNEL_SIGNATURE_CHANGED | REWRITE | 保留 ABI 和 constexpr |
| LU_LAYOUT_CHANGED | REWRITE | 还原定义顺序和结构 |
| LU_NEW_CLOSURE | REWRITE | 使用局部表达式 |
| LU_PERSISTENT_EFFECT | RESTART | 重启以重建持久状态 |
| LU_NOT_ALLOWLISTED | REWRITE | 仅在语义等价时选择已激活入口 |
| LU_NOT_OBSERVED | RESTART | 正常执行相关功能后重新查询，或重启 |
| LU_PARENT_CONSUMER | RESTART | 外部冷启动 |
| LU_UNKNOWN_OWNER | RESTART | 外部冷启动 |
| LU_WEIGHT_DEPENDENCY | RESTART | 强制重载权重 |
| LU_PROVENANCE_GAP | REFRESH | 恢复完整证据后重新检查 |
| LU_OPAQUE_TARGET | RESTART | 重启以更新包装器或生成器 |
| LU_KERNEL_UNCERTIFIED | RESTART | 重启并重建 Kernel |
| LU_FILE_ADDED_DELETED | RESTART | 保留文件变更并重启 |
| LU_POLICY_CHANGED | RESTART | 外部重建可信启动基线 |
| LU_DERIVED_STATE | RESTART | 重建持有派生状态的进程 |
| LU_RESTART_REQUIRED | RESTART | 按 fallback_level 重启 |
| LU_STALE_CAPABILITY | REFRESH | 刷新实例能力与源码基线 |
| LU_INVALID_SOURCE | INVALID | 修复源文件或路径 |
