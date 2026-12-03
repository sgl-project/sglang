# SGLang (CANN 9.3 / Ascend 950) 直驱压测套件（1:1 对齐 DeepInfer）

本目录将原版 `dsv41_prefill/repro.sh` 精简收敛为与 **DeepInfer `examples/` 完全同构的核心脚本**，绕过 HTTP / ZMQ IPC 开销进程内直驱 `Scheduler`，并适配 `sglang_kelon` 的 Ascend **DeepMegaMoE**、**Engram CPU Offload** 与 **CANN 9.3** 稳态摸高。

## 1. 目录结构

- `_config.py`：CANN 9.3 环境变量、`SGLANG_PATH` 源码抢占加载（屏蔽容器 editable 包）、`Engram` CPU Offload、`DeepMegaMoE` 与 `ServerArgs` 构造。
- `_launch.py`：多进程 `spawn` 拉起 `DirectEngine`、零设备强同步 `step()` / `flush_inflight()`，纯 Prefill 与 DeepMegaMoE 自动跳过 `moe_ep_group` 建链省下 ~3.77 GiB HBM。
- `benchmark.py`：单点稳态直驱摸高与无扰动 `torch_npu.profiler` 采集主脚本。
- `run_sweep.sh` + `plot_pareto.py`：内置 CANN 9.3 环境加载、端口轮转（`MASTER_PORT` + `HCCL_IF_BASE_PORT`）与 Pareto 曲线扫描汇总。

## 2. 关键开关默认值

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `--engram-offload` / `--no-engram-offload` | **开启 (`True`)** | 默认注入 `--engram-config '{"placement":"cpu"}'`，将 DeepSeek-V4.1 Engram 表卸载至 Host 内存 |
| `--enable-deepmegamoe` / `--no-enable-deepmegamoe` | **关闭 (`False`)** | 开启后自动配置 `{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}`（支持统一模式、ZOS=1 Overlap 及 Prefill/Decode 全流程，自动切静态专家放置） |
| `--enable-eplb` / `--no-enable-eplb` | **开启 (`True`)** | 动态专家负载均衡（开启 `--enable-deepmegamoe` 时自动降为 `static`） |
| `--mem-fraction-static` | **`0.90`** | 权重 + 冗余专家 + KV Cache 静态显存池占比 |
| `--chunksize` | **`4096`** | 每张 NPU 单步 Prefill 新算 token 预算（内部自动乘 `attn_dp_size` 传给 SGLang） |

## 3. 运行示例

```bash
export MODEL_PATH=/mnt/share/weight/DeepSeek-V4.1-Flash-1017
export SGLANG_PATH=/mnt/share/w00889861/sglang_kelon/sglang

# 1) CANN 原生算子路径 (2K/4K AllGather, 8K~32K AllToAllV) 128K Prefill Sweep
bash run_sweep.sh prefill npu-prefill-128k 131072 \
    --sweep_values 2048 4096 8192 16384 32768 \
    --ep 8 --attn-dp-size 8 --cp 1 \
    --mem-fraction-static 0.88 \
    --max-total-tokens 262144 \
    --no-enable-eplb \
    --cached_tokens 126976 --non_cached_tokens 4096 \
    --decode_num_requests 0 \
    --yoco_clip 140

# 2) 使能 sglang_kelon 新增的 DeepMegaMoE (--enable-deepmegamoe) 128K Prefill Sweep
bash run_sweep.sh prefill npu-prefill-128k-deepmegamoe 131072 \
    --sweep_values 2048 4096 8192 16384 32768 \
    --ep 8 --attn-dp-size 8 --cp 1 \
    --enable-deepmegamoe \
    --mem-fraction-static 0.88 \
    --max-total-tokens 262144 \
    --cached_tokens 126976 --non_cached_tokens 4096 \
    --decode_num_requests 0 \
    --yoco_clip 140

# 3) 单点采集 Profiling（在稳态测速结束后独立采集 2 步 trace，不污染吞吐数据）
PROFILE=1 bash run_sweep.sh single \
    --ep 8 --attn-dp-size 8 --cp 1 \
    --context_length 131072 --chunksize 4096 \
    --enable-deepmegamoe \
    --mem-fraction-static 0.88 --max-total-tokens 262144 \
    --cached_tokens 126976 --non_cached_tokens 4096 \
    --decode_num_requests 0 --yoco_clip 140 \
    --tracing_path ./traces
```
