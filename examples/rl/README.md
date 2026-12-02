# SGLang RL 用例说明

本目录演示 RL 工作流中的权重同步、生成暂停与恢复、批次可复现性以及 MoE 路由检查。用例读取已有 checkpoint，将训练侧参数交给 SGLang 推理侧，并检查相应行为；不包含 reward、loss、优化器更新或完整 PPO/GRPO 训练循环。

## 运行准备

以下命令使用 Linux Bash，从 **SGLang 仓库根目录** 执行。需要 NVIDIA GPU、可用的 CUDA/NCCL，以及已经安装且与模型兼容的 SGLang、PyTorch、Transformers、safetensors、requests 和 NumPy。FSDP 用例需要支持 `fully_shard` 的 PyTorch FSDP2。

已验证环境为 `lmsysorg/sglang:v0.5.23-runtime`：Python 3.12.16、SGLang 0.5.23、PyTorch 2.14.1+cu130、CUDA 13.0、Transformers 5.19.0，GPU 为 A100 80GB。验证使用镜像内安装的 SGLang；仅切换仓库分支不会自动替换 Python 环境中的 SGLang 安装。版本变化后应重新检查内部接口兼容性。

准备完整的本地模型目录，包括配置、tokenizer、`*.safetensors` 和分片索引（若有），然后设置：

```bash
export MODEL=/path/to/Qwen2.5-7B-Instruct
export MOE_MODEL=/path/to/DeepSeek-V2-Lite-Chat
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p reports
```

所有命令显式传入本地路径，不需要下载模型。使用容器时，将 checkpoint 只读挂载，并将报告目录挂载为可写。`MODEL`、`MOE_MODEL` 指向当前进程可见的路径。

GPU 编号均指 `CUDA_VISIBLE_DEVICES` 映射后的编号。例如 `CUDA_VISIBLE_DEVICES=4,5,6` 时，脚本中的 GPU 0、1、2 对应物理 GPU 4、5、6。下文 GPU 数是拓扑要求，显存是否足够仍取决于模型大小和共置进程。普通 HTTP 用例在训练侧持有完整 BF16 模型；FSDP 示例也先加载完整模型再分片，不能按分片后的大小估算启动峰值。

## 用例索引

| 用例 | 主要用途 | 服务生命周期 | 示例 GPU 布局 |
| --- | --- | --- | --- |
| [rlhf_http_nccl.py](rlhf_http_nccl.py) | 完整模型通过 NCCL 同步到推理端 | 自动启动、退出时关闭 | TP=1：推理 0，训练 1 |
| [rlhf_http_ipc.py](rlhf_http_ipc.py) | 同卡进程间通过 CUDA IPC 同步 | 自动启动、退出时关闭 | TP=1：训练、推理共用 0 |
| [rlhf_async_new_apis.py](rlhf_async_new_apis.py) | 流式生成期间暂停、更新、恢复 | 自动启动、退出时关闭 | 默认 NCCL：推理 0，训练 1 |
| [rlhf_http_nccl_no_sglang.py](rlhf_http_nccl_no_sglang.py) | 不导入 SGLang 的独立 NCCL 训练端 | 连接已有 HTTP 服务 | TP=1：推理 0，训练 1 |
| [rlhf_http_ipc_no_sglang.py](rlhf_http_ipc_no_sglang.py) | 不导入 SGLang 的独立 IPC 训练端 | 连接已有 HTTP 服务 | TP=1：训练、推理共用 0 |
| [rlhf_nccl_multi_source.py](rlhf_nccl_multi_source.py) | 两个独立参数来源分工完成一次同步 | 自动启动、退出时关闭 | TP=1：推理 0，两个来源 1、2 |
| [rlhf_nccl_fsdp_ep.py](rlhf_nccl_fsdp_ep.py) | FSDP2 参数同步到 TP/EP 推理服务 | 连接已有 HTTP 服务 | TP=2：推理 0、1，训练 2、3 |
| [rlhf_ipc_fsdp_ep.py](rlhf_ipc_fsdp_ep.py) | FSDP2 与 TP/EP 推理服务共置同步 | 连接已有 HTTP 服务 | TP=2：训练、推理共用 0、1 |
| [skip_loading_weights_in_engine_init.py](skip_loading_weights_in_engine_init.py) | dummy 初始化后从磁盘加载真实权重 | 脚本创建并关闭 Engine | 默认 1 张 |
| [batch_invariance/reproducibility_offline.py](batch_invariance/reproducibility_offline.py) | 检查批大小、批顺序变化后的采样一致性 | 脚本创建并关闭 Engine | 默认 1 张 |
| [pause_resume/pause_resume_offline.py](pause_resume/pause_resume_offline.py) | 检查单副本生成的暂停与恢复 | 脚本创建并关闭 Engine | 默认 1 张 |
| [pause_resume/data_parallel_pause_resume.py](pause_resume/data_parallel_pause_resume.py) | 检查各 DP 副本均暂停并恢复 | 脚本创建并关闭 Engine | TP=1、DP=2：2 张 |
| [routed_experts_e2e.py](routed_experts_e2e.py) | 检查 MoE 专家 ID 与重复推理的一致性 | 脚本创建并关闭 Engine | DeepSeek 示例 TP=2、EP=2：2 张 |

## 1. NCCL 权重同步

适用于训练端和推理端使用不同 GPU 的场景。HTTP 发送参数名称、形状、dtype 和同步控制信息，NCCL 传输实际 tensor。

```bash
CUDA_VISIBLE_DEVICES=0,1 python examples/rl/rlhf_http_nccl.py \
  --model "$MODEL" --tp 1 --deterministic \
  --report reports/http-nccl.json
```

脚本创建 dummy 权重的 HTTP 服务，获取更新前输出；加载训练侧模型，建立包含训练 rank 和所有推理 TP rank 的更新通信组；暂停生成，逐个广播参数，完成更新并恢复生成。随后用相同输入分别检查同步后的输出、HF 前向输出和 SGLang 从磁盘重新加载相同 checkpoint 后的输出。

GPU 需求为 `TP + 1`：前 `TP` 张用于推理，GPU `TP` 用于训练侧。MoE 示例：

```bash
CUDA_VISIBLE_DEVICES=0,1,2 python examples/rl/rlhf_http_nccl.py \
  --model "$MOE_MODEL" --tp 2 --ep 2 --deterministic \
  --timeout 1200 --report reports/moe-http-nccl.json
```

验收字段为 `matches_disk_reference: true`，比较的是完整 `output_ids`。`matches_hf` 是额外诊断：不同 BF16 计算内核可能导致 HF 与 SGLang 的 greedy token 不同，不能仅凭该字段判定传输失败。`sync_seconds` 包含同步控制开销，不应作为纯 NCCL 带宽。

## 2. CUDA IPC 权重同步

适用于训练和推理共用同一张 GPU、分属不同进程的场景。发送方保留 CUDA tensor，接收方通过序列化的 IPC 句柄访问对应显存。

```bash
CUDA_VISIBLE_DEVICES=0 python examples/rl/rlhf_http_ipc.py \
  --model "$MODEL" --tp 1 --deterministic \
  --report reports/http-ipc.json
```

流程和数值验收与 NCCL 用例一致，传输接口改为 `/update_weights_from_tensor`。此入口仅支持 `TP=1`。训练模型、推理模型、KV cache 和临时 tensor 同时占用显存；一张 GPU 可见并不保证模型能够共置。IPC 要求同机且 GPU 映射一致，不能直接改成跨机传输。

## 3. 生成中的异步权重更新

用于检查已有流式请求尚未结束时，暂停、更新权重、恢复请求这一生命周期。

```bash
CUDA_VISIBLE_DEVICES=0,1 python examples/rl/rlhf_async_new_apis.py \
  --model "$MODEL" --deterministic \
  --report reports/async-update.json
```

脚本发起固定 256 token 的流式请求，收到至少 5 个 token 后确认请求仍在运行，再以 `retract` 模式暂停生成、同步权重并恢复。该模式使被回退请求在恢复时重新计算相应 KV 状态。

通过条件包括：流式请求最终完成 256 token，以及更新后的**新请求**满足 `matches_disk_reference: true`。报告的 `async_rollout_events` 保存流式响应。此检查不证明跨越更新时刻的整条流与某个固定版本模型逐 token 相同；接入 RL 时仍需自行记录 rollout 的策略版本。`--max-new-tokens` 只控制参考输出长度，不改变这个 256 token 流式请求。

## 4. 独立 NCCL 训练端

`rlhf_http_nccl_no_sglang.py` 连接已有服务，不负责启动或关闭它。训练进程通过 import hook 拒绝导入 `sglang`，使用 PyTorch、requests 和 safetensors 完成同步；推理服务仍需要安装 SGLang。

先按下文“外部服务配置”启动 **TP=1、EP=1、GPU 0** 的服务，再在另一个终端执行：

```bash
CUDA_VISIBLE_DEVICES=0,1 python examples/rl/rlhf_http_nccl_no_sglang.py \
  --checkpoint "$MODEL" --url http://127.0.0.1:30000 \
  --tp 1 --device 1 --report reports/standalone-nccl.json
```

训练端按 safetensors 分片读取参数并发给推理端，完成后刷新缓存并恢复生成。报告应包含 `transfer_completed: true`、`sglang_imported: false` 以及非零 `parameter_count`。

这个报告只证明同步流程完成，没有自动执行生成结果对比。需要数值验收时，使用第 1 节的完整编排，或按下文“独立训练端的数值检查”对比磁盘加载结果。NCCL rendezvous 使用 loopback，当前示例要求训练端与服务端处于同一主机、可互通的网络环境；仅把 `--url` 改为远端地址不足以支持多机。

## 5. 独立 IPC 训练端

同样连接已有服务并禁止训练进程导入 SGLang，适合需要训练环境与推理环境分离的同机共置场景。

先启动 **TP=1、EP=1、GPU 0** 的外部服务，再执行：

```bash
CUDA_VISIBLE_DEVICES=0 python examples/rl/rlhf_http_ipc_no_sglang.py \
  --checkpoint "$MODEL" --url http://127.0.0.1:30000 \
  --tp 1 --device 0 --report reports/standalone-ipc.json
```

服务端和训练端都使用 `CUDA_VISIBLE_DEVICES=0`。参数通过 `/update_weights_from_tensor` 提交，训练端在请求完成之前保持源 tensor 有效。此入口只支持 `TP=1`，报告字段和数值检查要求与第 4 节一致。

## 6. 多参数来源 NCCL 同步

用于演示多个独立来源共同构成一份完整模型更新。两个训练子进程按 checkpoint 分片及参数名的确定顺序交替分配参数，各自只发送分到的部分。

```bash
CUDA_VISIBLE_DEVICES=0,1,2 python examples/rl/rlhf_nccl_multi_source.py \
  --model "$MODEL" --tp 1 --deterministic \
  --report reports/multi-source.json
```

GPU 需求为 `TP + 2`，两个来源分别位于 GPU `TP` 和 `TP+1`。它们按顺序运行，各自建立短生命周期 NCCL 更新组，共享一次 begin/end 更新会话。这里的“多来源”是参数集合的分工，不是对两个完整模型求平均，也不是并行写入同一个参数。

除主报告 `multi-source.json` 外，还生成 `multi-source.json.trainer-0.json` 和 `multi-source.json.trainer-1.json`。编排器检查两份 `parameter_names` 无交集、并集等于预期参数集合，再检查更新后的输出与磁盘参考一致。单独运行一个来源不足以完成整次更新。

## 7. FSDP2 → NCCL → TP/EP

该用例检查 FSDP2 参数 materialize 后向 SGLang 推理端同步。每个训练 rank 都参与 full-tensor all-gather，仅 rank 0 通过 NCCL 向推理 TP ranks 广播。`checkpoint_source.py` 将支持的融合专家参数恢复为 checkpoint 中的逐专家名称。

先按“外部服务配置”启动 **DeepSeek-V2-Lite-Chat、TP=2、EP=2、GPU 0、1** 的服务，再执行：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=2 \
  examples/rl/rlhf_nccl_fsdp_ep.py \
  --checkpoint "$MOE_MODEL" --url http://127.0.0.1:30000 \
  --tp 2 --device 2 --timeout 1200 --report reports/fsdp-nccl.json
```

`--device 2` 是第一个训练 rank 的 CUDA 编号，两个 rank 实际使用 2、3；`--tp 2` 是推理侧 TP 数，训练 world size 由 `torchrun` 决定。EP 在服务端配置，训练脚本不接受 `--ep`。

报告应有 `fsdp_world_size: 2`、`transfer_completed: true`、`sglang_imported: false`，并检查参数清单及生成结果。把模型换成 dense checkpoint 且服务端设置 EP=1 可以检查 FSDP/NCCL 路径，但不能验证 MoE 专家加载。

此实现假设模型具有 `model.model.layers` 结构，先完整加载再分片，并逐参数恢复完整 tensor。它展示 FSDP2 到推理服务的可行路径，未实现训练分片直接映射到推理分片的优化。

## 8. FSDP2 → CUDA IPC → TP/EP

用于训练与推理在相同 GPU 集合上共置的 FSDP2 场景。每个训练 rank 在本卡 materialize 参数，rank 0 汇集 IPC 句柄，按推理 TP rank 顺序提交 payload；同步 barrier 保证接收完成前源 tensor 仍有效。

先启动 **DeepSeek-V2-Lite-Chat、TP=2、EP=2、GPU 0、1** 的外部服务，再执行：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  examples/rl/rlhf_ipc_fsdp_ep.py \
  --checkpoint "$MOE_MODEL" --url http://127.0.0.1:30000 \
  --tp 2 --device 0 --timeout 1200 --report reports/fsdp-ipc.json
```

此路径要求 **训练 world size 等于推理 TP**，两个进程环境的 GPU 映射相同。上述服务端和训练端均使用 `CUDA_VISIBLE_DEVICES=0,1`。与普通 IPC 入口不同，这个 FSDP 入口支持对应的 TP 多卡配置。

报告验收与第 7 节相同。重点关注完整模型加载和参数 all-gather 时的显存峰值；共置会增加每张卡的占用。EP 仍只在推理服务端配置。

### 外部服务配置：用例 4、5、7、8

在运行服务和训练端的每个终端设置相同模型路径、认证 key；`SGLANG_API_KEY` 由训练脚本读取，这里也显式传给服务端的普通 API 和管理 API：

```bash
export SGLANG_API_KEY='replace-with-your-local-test-key'
```

以下为单卡 dense 服务，保留前台运行：

```bash
CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server \
  --model-path "$MODEL" --host 127.0.0.1 --port 30000 \
  --tp-size 1 --ep-size 1 --dtype bfloat16 --load-format dummy \
  --context-length 512 --mem-fraction-static 0.35 \
  --attention-backend triton --disable-cuda-graph \
  --enable-deterministic-inference \
  --api-key "$SGLANG_API_KEY" --admin-api-key "$SGLANG_API_KEY"
```

以下为双卡 MoE 服务。启动它之前，在**服务端和训练端终端都执行**这些设置，使确定性 TP 推理与权重更新组使用一致的 NCCL 参数：

```bash
export SGLANG_DETERMINISTIC_NCCL_NCHANNELS=8
export NCCL_ALGO=allreduce:tree
export NCCL_MIN_NCHANNELS=8
export NCCL_MAX_NCHANNELS=8
export NCCL_CUMEM_ENABLE=0
export NCCL_NVLS_ENABLE=0
```

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m sglang.launch_server \
  --model-path "$MOE_MODEL" --host 127.0.0.1 --port 30000 \
  --tp-size 2 --ep-size 2 --dtype bfloat16 --load-format dummy \
  --context-length 512 --mem-fraction-static 0.35 \
  --attention-backend triton --disable-cuda-graph \
  --enable-deterministic-inference \
  --api-key "$SGLANG_API_KEY" --admin-api-key "$SGLANG_API_KEY"
```

一次只启动其中一种服务。等待 `/health` 成功后再运行训练脚本：

```bash
curl --fail -H "Authorization: Bearer $SGLANG_API_KEY" \
  http://127.0.0.1:30000/health
```

服务端、训练端使用同一个 checkpoint，且服务端模型结构、dtype、TP 配置与发送端一致。`--tp` 不会修改已运行服务的 TP。外部训练脚本要求服务提供 `/begin_weight_update` 和 `/end_weight_update`；版本较旧时应先检查 `/openapi.json`。

成功后服务保持运行，由启动它的终端负责关闭。更新失败时可能停留在暂停状态或只更新了部分参数，应完整重载 checkpoint 或重启服务后再使用，不能直接继续生成。

### 独立训练端的数值检查

独立训练端报告不包含 token 对比。可在一次成功同步后，使用下面的 Python 片段比较更新结果与磁盘重载结果。运行前将 `CHECKPOINT` 设为该服务使用的模型路径；磁盘路径必须在服务端也可见。

```bash
export CHECKPOINT="$MOE_MODEL"  # dense 服务则设为 "$MODEL"
python - <<'PY'
import json
import os
import requests
from transformers import AutoTokenizer

checkpoint = os.environ["CHECKPOINT"]
session = requests.Session()
session.trust_env = False
session.headers["Authorization"] = "Bearer " + os.environ["SGLANG_API_KEY"]
url = "http://127.0.0.1:30000"
tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
payload = {
    "input_ids": tokenizer.encode("The capital of France is"),
    "sampling_params": {"temperature": 0, "max_new_tokens": 16, "ignore_eos": True},
}

def post(path, body):
    response = session.post(url + path, json=body, timeout=1200)
    response.raise_for_status()
    result = response.json()
    if isinstance(result, dict) and result.get("success") is False:
        raise RuntimeError(result)
    return result

after = post("/generate", payload)
post("/update_weights_from_disk", {"model_path": checkpoint, "load_format": "safetensors"})
reference = post("/generate", payload)
result = {
    "after": after,
    "disk_reference": reference,
    "matches_disk_reference": after["output_ids"] == reference["output_ids"],
}
with open("reports/standalone-generation-check.json", "w") as output:
    json.dump(result, output, indent=2)
assert result["matches_disk_reference"], "Transferred weights differ from disk reference"
PY
```

检查会将服务权重重新加载为原 checkpoint；应在没有其他请求的测试服务上运行。这是固定 prompt 的 smoke check，不能证明所有参数、输入和采样配置都等价。每次执行会覆盖同名报告，需要保留多轮结果时修改文件名。

## 9. 跳过初始化权重加载

用于需要先创建推理 Engine、随后才获得训练权重的工作流。

```bash
CUDA_VISIBLE_DEVICES=0 python examples/rl/skip_loading_weights_in_engine_init.py \
  --model "$MODEL" --report reports/dummy-init.json
```

Engine 用 `load_format="dummy"` 初始化，对三个固定 prompt 生成；随后两次从相同 checkpoint 加载真实权重并生成。检查 dummy 输出与首次加载后的输出不同，且两次真实权重加载后的 token 完全一致。

报告 `mode` 为 `dummy`，包含 `before`、`after`、`reference`，通过时 `passed: true`。跳过的是初始 checkpoint 权重读取，仍需模型配置、tokenizer 和推理显存；dummy 输出不代表模型真实能力。

## 10. 批大小与顺序可复现性

用于检查相同请求在不同 batching 方式下是否得到相同采样结果。

```bash
CUDA_VISIBLE_DEVICES=0 python examples/rl/batch_invariance/reproducibility_offline.py \
  --model "$MODEL" --report reports/batch-invariance.json
```

对三个固定 prompt，依次执行逐条生成、一次批量生成、反序批量生成，再将最后一组恢复为原顺序。每条请求生成 16 token，固定 `sampling_seed=42`、`temperature=0.8`、`top_p=0.95`，开启确定性推理并禁用 radix cache。

通过条件为 `singles == batch == reverse` 且 `passed: true`。这是带固定 seed 的采样检查，不能将结果推广为所有模型、硬件、内核和并行规模下都可复现。

## 11. 单副本暂停与恢复

用于确认暂停期间 token 不再推进、恢复后同一请求能够继续完成。

```bash
CUDA_VISIBLE_DEVICES=0 python examples/rl/pause_resume/pause_resume_offline.py \
  --model "$MODEL" --pause-seconds 2 --report reports/pause-resume.json
```

脚本在离线 Engine 中启动 256 token 流式请求，收到至少 5 token 后以 `in_place` 模式暂停；先留出 0.3 秒让已在途消息排空，再检查指定暂停时间内没有新增 token 事件。恢复后要求请求完成 256 token，并有恢复时刻之后的 token 记录。

报告包括 `token_timestamps`、实际 `pause_seconds`、`all_ranks_resumed: true` 和 `passed: true`。时间戳使用单调时钟，用来比较事件先后，不是日期时间。该用例不更新权重；需要更新期间的 KV 处理时见第 3 节。

## 12. 数据并行暂停与恢复

用于检查多个 DP 副本均收到暂停与恢复控制。这里使用 Python Engine，不连接外部 HTTP 服务。

```bash
CUDA_VISIBLE_DEVICES=0,1 python examples/rl/pause_resume/data_parallel_pause_resume.py \
  --model "$MODEL" --tp 1 --dp 2 --pause-seconds 2 \
  --report reports/dp-pause-resume.json
```

每个 DP rank 分别接收一个明确路由的流式请求。所有 rank 均到达至少 5 token 后才暂停，并逐 rank 检查暂停期间没有推进、恢复后继续输出、最终各完成 256 token。报告结构与第 11 节一致，`token_timestamps` 的每个元素对应一个 rank。

默认 `DP=2`。普通 DP 布局每个副本持有自己的 TP 组，GPU 数按 `DP × TP` 准备；本例命令使用两个单卡副本。它检查控制行为，不比较不同 rank 的生成内容是否相同，也不覆盖 DP attention 等其他布局。

## 13. MoE 专家路由检查

用于检查 SGLang 返回的专家 ID 是否有效，以及相同输入重复推理时 token 和路由是否一致。需要真实 MoE checkpoint；dense 模型会在启动前被拒绝。

```bash
CUDA_VISIBLE_DEVICES=0,1 python examples/rl/routed_experts_e2e.py \
  --model "$MOE_MODEL" --tp 2 --ep 2 --report reports/routed-experts.json
```

脚本开启 `enable_return_routed_experts` 和确定性推理，对三个 prompt 各生成 16 token，清理缓存后重复执行。将 `meta_info.routed_experts` 按 Base64 解码为 `int32` 数组，检查数组非空、专家 ID 处于 `[0, num_experts)`，并检查两轮专家数组及 `output_ids` 完全相同。

报告 `mode` 为 `routed`，保留 `first`、`second` 两轮原始响应，通过时 `passed: true`。配置需提供 `num_experts` 或 `n_routed_experts`。报告中的路由捕获范围由后端定义，不应直接假设它与全部输出 token 一一对应。当前脚本检查有效性和重复一致性，没有实现基于路由的训练，也没有自动检查每个 token 的 top-k 专家互异性。

## 参数速查

### 自动启动 HTTP 服务的入口

适用于第 1、2、3、6 节，以及可直接执行的公共入口 `rlhf_http.py`。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--model` | `Qwen/Qwen2.5-0.5B-Instruct` | 模型路径；离线运行必须显式传本地目录 |
| `--transport` | 由入口决定 | `nccl` 或 `ipc`；使用各章节所示入口和默认传输组合 |
| `--tp` / `--ep` | `1` / `1` | 推理并行规模；EP 为正且整除 TP |
| `--port` | `0` | 选择空闲 loopback 端口；非零时使用指定端口 |
| `--deterministic` | 关闭 | 开启确定性推理；TP>1 时同时配置训练侧 NCCL 参数 |
| `--timeout` | `600` | 启动、HTTP 请求和受管训练子进程等操作的超时秒数，并非全程总时限 |
| `--max-new-tokens` | `16` | 新请求和参考输出长度，允许 1–384 |
| `--report` | `rlhf-report.json` | 报告路径，父目录需已存在 |

例如直接运行 `python examples/rl/rlhf_http.py --transport nccl --model "$MODEL"` 等价于普通 NCCL 入口。受管服务固定使用 BF16、512 context length、0.35 静态显存比例、Triton attention，并关闭 CUDA graph。要改变这些设置需修改公共编排代码，不能直接追加服务端 CLI 参数。

### 连接已有服务的训练入口

适用于第 4、5、7、8 节。FSDP 包装脚本自动追加 `--fsdp`。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--checkpoint` | 必填 | 本地 safetensors checkpoint 目录 |
| `--url` | `http://127.0.0.1:30000` | 已启动的 SGLang HTTP 服务 |
| `--tp` | `1` | 已有服务的 TP 数 |
| `--device` | `0` | 普通训练端 GPU 编号；FSDP 第一个训练 rank 的 GPU 编号 |
| `--timeout` | `600` | HTTP 和分布式通信超时秒数 |
| `--report` | `standalone-nccl.json` 或 `standalone-ipc.json` | rank 0 写出的传输报告 |
| `--source-index` / `--source-count` | `0` / `1` | 多来源时的参数分工；FSDP 要求 source-count=1 |
| `--fsdp` | 关闭 | 内部开关，必须在 torchrun 环境运行 |

这些入口不接受 `--model`、`--ep`、`--deterministic` 或 `--max-new-tokens`。NCCL 独立训练端使用 PyTorch 私有通信组接口，升级 PyTorch 后需要重新验证。

### 离线 Engine 入口

适用于第 9–13 节。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--model` | 必填 | 本地模型路径 |
| `--tp` / `--ep` | `1` / `1` | 推理 TP/EP，EP 为正且整除 TP |
| `--dp` | DP 暂停用例为 `2`，其他为 `1` | 数据并行副本数 |
| `--pause-seconds` | `2` | 暂停检查的持续时间，必须大于 0；其他模式不使用 |
| `--report` | `<mode>.json` | mode 为 dummy、batch、pause、dp_pause 或 routed |

Engine 固定使用 BF16、512 context length、0.35 静态显存比例、Triton attention，关闭 CUDA graph 和 radix cache；dummy、batch、routed 模式开启确定性推理。暂停测试固定等待最多 60 秒进入检查阶段、120 秒完成恢复后的请求，没有 `--timeout` 参数。

## 如何读报告与排查问题

| 现象 | 优先检查 |
| --- | --- |
| `matches_disk_reference: false` | checkpoint 是否一致、参数名/形状和覆盖范围、TP/EP、确定性配置；保留 after 与 disk_reference 的 token IDs |
| 只有 `matches_hf: false` | 先看磁盘参考是否通过，再分析 HF 与推理后端的 BF16 计算差异 |
| HTTP 401/403 | 训练端 `SGLANG_API_KEY` 与服务端管理 key 是否一致 |
| begin/end 更新接口 404 | 服务版本及 `/openapi.json` 是否包含所需管理接口 |
| NCCL 超时或消息大小异常 | GPU 分配、rank/world size、服务是否存活、网络可达性，以及确定性 TP 下双方 NCCL 算法和 channel 数是否一致 |
| IPC 句柄或设备错误 | 同机条件、相同 GPU 映射、源 tensor 生命周期；FSDP IPC 的 world size 是否等于 TP |
| CUDA OOM | 完整训练模型与推理模型的共置占用、FSDP 初始加载/all-gather 峰值、其他进程占用 |
| 暂停检查报告请求已结束 | 请求必须在暂停时仍活跃；检查生成速度和 token 事件时序 |
| 未产生报告 | 参数解析、模型加载或 Engine 启动可能提前失败，先查看进程退出码和日志 |

自动 HTTP 用例在完成数值检查后写报告；中途启动或传输失败时可能没有报告。Engine 用例进入测试阶段后会在退出时写 `passed`，失败时还包含 `error`。独立训练端只在成功传输后写报告。运行时不要使用 `python -O`，这些用例依赖 Python `assert` 执行部分验收。

## 已有验证范围

| 模型 | 已验证路径 | 观察到的结果 |
| --- | --- | --- |
| Qwen2.5-7B-Instruct | NCCL、IPC、异步更新、独立训练端、多来源、FSDP 传输、dummy 初始化、batch、单副本和 DP 暂停 | 对应 smoke checks 通过；传输数值检查与 SGLang 磁盘加载参考一致，部分 HF token 对比存在差异 |
| DeepSeek-V2-Lite-Chat，TP=2、EP=2 | 普通 NCCL、FSDP2 NCCL、FSDP2 IPC | 三条路径的 16-token greedy 输出均与 HF、SGLang 磁盘参考一致；核对 5291 个 checkpoint 参数名称和形状 |
| DeepSeek-V2-Lite-Chat，TP=2、EP=2 | routed experts | 重复推理 token 与专家数组一致，专家 ID 在 0–63 范围内 |

上述结果来自已有 GPU 验证，不代表所有用例都已在 MoE 上运行，也不是吞吐或训练收敛结论。文档改动无需重新执行全部 GPU 工作负载。

## 公共实现文件

| 文件 | 职责 |
| --- | --- |
| [rlhf_http.py](rlhf_http.py) | 受管 HTTP 服务、权重更新编排、HF/磁盘参考、报告及进程清理；也可直接运行 |
| [standalone_trainer.py](standalone_trainer.py) | 外部服务训练端、参数来源分工、FSDP2、NCCL/IPC 传输；由包装脚本调用 |
| [checkpoint_source.py](checkpoint_source.py) | materialize FSDP 参数，将支持的融合 gate/up/down 专家 tensor 展开为 checkpoint 命名 |
| [runtime_examples.py](runtime_examples.py) | 创建 Engine 并实现 dummy、batch、pause、dp_pause、routed 五种模式；由包装脚本调用 |

扩展现有用例时，应先确定是在修改服务编排、训练侧参数来源还是 Engine 行为，再修改对应公共文件。包装入口负责选择模式，共享实现负责实际检查。
