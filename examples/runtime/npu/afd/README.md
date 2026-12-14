# DeepSeek-V4-Flash W8A8 AFD on Ascend A3

The SGLang worker runs attention, hash or learned routing and shared experts.
The standalone FFN workers own only routed expert weights. One CAM source is
assigned to each attention rank, with a disjoint offset per SGLang process
group. The FFN world comes last. For one prefill worker and one decode worker
sharing eight shards, ranks 0 and 1 are the sources. Ranks 2 through 9 each
own 32 consecutive experts out of 256.

The first CAM collective is an echo on every rank, including idle decode
ranks, before the first metadata kernel. Each later transaction is independent.
The F rank reads the source and layer from dispatch metadata. GMM1 computes
gate and up, SGLang clips before SiLU and requantizes the product, then GMM2
computes down. The combine kernel applies the router weights. The A worker
applies the outstanding routed scale once and adds its local shared result.
Only the F transaction uses graph replay in these examples.

## Prerequisites

Start from an A3 SGLang NPU environment. The tested versions are CANN 9.2,
Python 3.12, torch and torch-npu 2.13, sgl-kernel-npu 2026.11.0.post4,
sgl-deepseek-recipe 0.2.3 and meteorjson 3.13.0. Use a Linux checkout with LF
line endings. This code uses private PyTorch process-group APIs. Retest
rendezvous and shutdown when changing torch versions.

Build the pinned native extension in the serving environment. The Python
runtime loads its operator library directly, without importing vLLM. If the
source bundle already includes the native sources, run the build in that
directory instead of fetching it again.

```bash
bash examples/runtime/npu/afd/build_cam.sh /path/to/new/afd-plugin
export SGLANG_NPU_AFD_OPS=/path/to/new/afd-plugin/afd_plugin
export HCCL_IF_IP=YOUR_HOST_IP
export MODEL_PATH=/path/to/DeepSeek-V4-Flash-0731-w8a8
```

Use the same environment in each shell. The example ports and devices are
single-host defaults. Check availability first. Use a trusted private network
for TCPStore and HCCL. Stop all roles of one layout before starting another.

## Mixed prefill/decode, 1A + 8F

Run the following two commands in separate shells at the repository root.

```bash
ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15 bash examples/runtime/npu/afd/launch.sh f-mixed
ASCEND_RT_VISIBLE_DEVICES=7 bash examples/runtime/npu/afd/launch.sh mixed
```

For DSpark, set `AFD_DSPARK=1` in both shells before launching. This
adds three draft stages under `mtp.0` to `mtp.2` with wire layer IDs
43 to 45. Once both roles are ready, run the greedy smoke test.

```bash
python test/manual/npu/afd/check_generation.py --output mix.json
```

## Shared FFN, 1PA + 1DA + 8F

Use three shells. P/D uses SGLang's Ascend transfer engine and MemFabric SDMA.
The two requests in each pair share a random bootstrap room and both use
the real prefill server. The FFN pool has no KV state.

```bash
ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15 bash examples/runtime/npu/afd/launch.sh f-pd
ASCEND_RT_VISIBLE_DEVICES=6 bash examples/runtime/npu/afd/launch.sh prefill
ASCEND_RT_VISIBLE_DEVICES=7 bash examples/runtime/npu/afd/launch.sh decode
```

```bash
python test/manual/npu/afd/check_generation.py --prefill http://127.0.0.1:32621 \
  --url http://127.0.0.1:32622 --bootstrap-port 32625 --reference mix.json --output pd.json
python test/manual/npu/afd/check_generation.py --prefill http://127.0.0.1:32621 \
  --url http://127.0.0.1:32622 --bootstrap-port 32625 --reference mix.json --concurrency 4
```

## Single-source online EP resize

Use one eager A process, a new private 0700 control directory, one port
per generation and identical checkpoint identities. The new pool needs spare
devices and must finish loading while the old pool is live. The full Flash
weights consume about 258 GiB for routed experts alone. Reducing them to EP4
exceeds the capacity of 64 GiB devices. Use the smaller regression below to
test the protocol on one A3.

For a full deployment, pass the initial JSON to the A server via
`--afd-config` and to the F torchrun job via `--config`. Add
`"elastic_dir":"/shared/private/afd"` and use a unique nonempty `model_id`.
Prepare the replacement F job by changing only the address and FFN count.
Use the same replacement JSON when requesting the switch.

```bash
python -m sglang.srt.hardware_backend.npu.afd.elastic --config "$NEW_CFG"
```

The command queues the change. The A process completes the current combine,
joins and warms the new group, drains the old group and publishes
`current.json` at its next dispatch. Keep the new rendezvous port free
for A. If a worker fails during the switch, restart the affected group.
A single controller should manage each directory. This path does not support
concurrent P/D sharing, automated scaling decisions or failure recovery.

## Standalone checks

```bash
source examples/runtime/npu/afd/env.sh
python test/manual/npu/afd/test_config.py
ASCEND_RT_VISIBLE_DEVICES=5 python test/manual/npu/afd/test_experts.py --model-path "$MODEL_PATH"
ASCEND_RT_VISIBLE_DEVICES=12,13,14,15 torchrun --nproc-per-node 4 --master-port 29433 \
  -m sglang.srt.hardware_backend.npu.afd.probe \
  --config '{"attention":2,"ffn":2,"address":"127.0.0.1:29434","max_tokens":128}'
ASCEND_RT_VISIBLE_DEVICES=1,2,3,4,5 torchrun --nproc-per-node 5 --master-port 29598 \
  test/manual/npu/afd/test_resize.py --model-path "$MODEL_PATH" --control-dir "$(mktemp -d)"
```

To measure a control with AFD disabled, start `baseline.sh` on eight devices,
then run `check_generation.py --url http://127.0.0.1:32644 --output native.json`.
Adding `--reference pd.json` asserts exact greedy agreement and intentionally
fails on differing tokens. Use `compare_prefixes.py --url URL --output FILE`
on each mixed server for the same 16 fixed-context probes. Add `--reference FILE`
to print top-one disagreements. These checks cover short generations only.

## Limits

* ModelSlim symmetric per-channel W8A8 with 43 target layers, a positive
  SwiGLU limit, a sharded safetensors index and a quantization description.
  The loader rejects asymmetric weights. W4A8 and A5 kernels are outside this port.
* Use independent contiguous EP partitions, PP=CP=1, no redundant experts,
  no shared-expert fusion and no local MoE A2A on A. The verified attention
  groups use TP1. Larger attention groups need separate numerical testing.
* All peers must agree on the checkpoint, configuration except offset,
  HCCL buffer size and CAM capacity. For the included 128-token example,
  `BATCH_SIZE_FACTOR=0.00390625` provides 1024 rows for at most 768 routes.
  The A worker splits longer batches. Changing the token limit also requires
  checking the native workspace and HCCL window capacity.
* A static group is coupled for startup and shutdown. The FFN receive is
  blocking. Supervise the processes as a unit and set process lifetimes
  appropriate to the job. Graph capture, warmup and eager traffic all submit
  real FFN operations. No production SLO, fault tolerance or quality claim
  follows from these smoke tests.
