# DeepSeek attention/FFN disaggregation on Ascend A3

The SGLang worker runs attention and shared experts. A standalone FFN
pool owns routed experts. V4 computes hash and learned routing on attention
by default. Synchronous V4 can move both gates to the FFN workers.
The BF16 V2 path computes greedy routing on the FFN workers. Text-only
V4.1 uses attention-side routing for Async CAM and FFN-side routing for CAMP2P.

For the default V4 Async CAM layout, one CAM source is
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
The default uses FFN graph replay and eager attention.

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

For V4 Flash on A3 with CANN 9.2, set `SGLANG_NPU_AFD_MHC_PRE_V2=1` on
the attention worker to select the experimental `cann_ops_transformers_cann920_v2`
implementation of `mhc_pre_dpskv4`. This requires a matching sgl-kernel-npu
build and may compile the operator at startup. The default leaves the choice
to the installed SDK. The FFN process needs no change. Run
`python test/manual/npu/afd/test_mhc.py` on one NPU to check the selector
and compare all three output tensors with the default implementation.

For V4 Flash TP1 with BF16 WO_A weights on A3, set
`SGLANG_OPT_NPU_BF16_WO_A_GEMM=1` on the attention worker to fuse the
transposes with grouped projection. The eight groups use the checkpoint
weight layout directly. BF16 rounding can differ from einsum. Test
`SGLANG_NPU_USE_MULTI_STREAM=1` separately for small decode batches.
Neither setting changes expert activation clipping.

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

## Optional execution modes

Set the same model, CAM and FFN variables in every shell. Append SGLang
server arguments to the attention launch command to override the small
example limits. Append FFN arguments to the `f-mixed` or `f-pd` command.

| Variable | Default | Use |
| --- | --- | --- |
| `AFD_FFN` | 8 | Number of FFN ranks. Layered Async CAM allows a partial final shard. Layered W8A8 CAMP2P balances uneven shards. Other paths require even partitions. |
| `AFD_REPLICAS` | 1 | Independent mixed-mode data-parallel replicas, each using `AFD_TP` devices. Keep `AFD_DP=1`. |
| `AFD_TP` | 1 | Mixed attention TP. In P/D use `AFD_PREFILL_TP` and `AFD_DECODE_TP` instead. |
| `AFD_DP` | 1 | Number of attention DP ranks within that group. For P/D use `AFD_PREFILL_DP` and `AFD_DECODE_DP`. |
| `AFD_CAM_ADDR` | 127.0.0.1:29454 | TCPStore on source rank 0. Keep it separate from `AFD_MASTER_PORT` (29453) for torchrun. |
| `AFD_CAM_TOKENS` | 128 | Maximum rows sent by one attention rank per transaction. |
| `AFD_HCCL_BUFFSIZE` | 256 | HCCL buffer size in MiB. |
| `AFD_CHUNK_SIZE` | 128 × DP | Global SGLang prefill chunk size. Keep the per-DP size divisible by 128. |
| `AFD_EXPERT_QUANT` | w8a8 | Use `w4a8` for packed symmetric ModelSlim W4A8 or `bf16` for V2. |
| `AFD_TRANSPORT` | async | Use `camp2p` for synchronous transmission from independent sources. |
| `AFD_V4_ROUTE_ON_FFN` | 0 | Move V4 hash and learned routing to each CAMP2P FFN shard. Requires non-speculative V4. |
| `AFD_EXECUTOR` | layered | Use `grouped` for eager W8A8 or `mega` for the experimental Pull path. |
| `AFD_FFN_GRAPH` | 1 async, 0 CAMP2P | Replay FFN graphs. CAMP2P uses the ordered sequences sent by attention graphs. |
| `AFD_SUBMIT_BATCH_SIZE` | 1 | Submit up to 64 FFN graph replays before each stream wait. Values above 1 require layered or Mega Async CAM graphs. |
| `AFD_FUSED_ACTIVATION` | 0 | Opt in to the A3 Triton clipped SwiGLU and per-token requantization for W8A8. |
| `AFD_W8A8_UNCLIPPED` | 0 | Use the native unclipped Async CAM W8A8 FFN. Changes model math. Requires `AFD_FUSED_ACTIVATION=0`. |
| `AFD_DECODE_GRAPH` | 0 | Set to 1 for mixed/decode attention graphs, including DSpark. |
| `AFD_FULL_GRAPH` | 0 | V4 TP1 prefill, decode and FFN graphs. Defaults to CAMP2P. Set `AFD_TRANSPORT=async` for Async CAM. |
| `AFD_PREFILL_MAX_REQUESTS` | 1 | Prefill requests per batch with `AFD_FULL_GRAPH=1`. Up to 16 requests can replay together. |
| `AFD_OVERLAP_SCHEDULE` | 0 | Allow the CPU scheduler to run ahead of device execution on the mixed server. Independent of two-batch overlap. |
| `AFD_V41` | 0 | Use the text-only V4.1 Flash W4A8 configuration below. |
| `AFD_DBO` | 0 | TP1 two-batch overlap without speculation. V4 Async CAM, V4 CAMP2P with FFN graphs and BF16 V2 also support decode graphs. |

With overlap enabled, SGLang partitions the attention batch and splits the
full, SWA, C4 and C128 slot lists. Each layer sends one microbatch's routed
work before starting the other microbatch's attention. Only one CAM
transaction is outstanding per source. Single-token batches and splits
inside a request at a non-C128 boundary stay unsplit. For V4 P/D one
can set `AFD_DBO=1` on prefill alone and use `AFD_DECODE_GRAPH=1`
on decode. Set role-specific options in their respective shells. DBO
can increase latency substantially on small decode batches.

With DBO enabled, set `SGLANG_NPU_AFD_DBO_PREFILL_MIN_TOKENS` and
`SGLANG_NPU_AFD_DBO_DECODE_MIN_TOKENS` on attention workers to choose
the minimum token count for a local split. Both default to 2 and must be
at least 2. V4 captures each decode bucket once. Buckets below the minimum
run a single batch. Larger buckets run two microbatches. A small batch
that would pad across the threshold runs eagerly. For example, with
buckets 8, 16 and 32, a minimum of 16 leaves sizes 9–15 eager. Set the
minimum to 17 to replay those sizes on the unsplit 16 graph. The prefill
minimum counts new tokens across the batch. Split alignment still applies.

V4 can combine `AFD_DBO=1` and `AFD_DECODE_GRAPH=1` on Async CAM or
on CAMP2P with `AFD_FFN_GRAPH=1`.
Graph replay divides the padded batch at the capture-time cut. Each half
receives the live SWA slots and the compact C4/C128 slots for requests
crossing the corresponding token boundary. Padded rows consume no slots.
Use eager prefill on any worker that enables DBO. A separate prefill
worker can still use its own graph with DBO disabled.

The fused activation requires Triton-Ascend (tested with
`3.6.0+dev20261105160244`). It reads the current expert counts on device
on every replay. It skips unused capacity, including uninitialized NaNs.
The fast path takes contiguous BF16 gate/up rows of width 4096 and up to
256 contiguous integer counts. Other shapes use SGLang's reference path.
The kernel multiplies by the FP32 reciprocal of 127 to match torch-npu's
scalar division. Check both the quantized values and the scales on new stacks.

Async CAM graph submission batches are independent of model forwards. After the
first eager transaction, a single stream queues the configured number of
replays against the same buffers. The worker waits for the last combine
before reporting progress. Logs sample the final metadata of a batch.
If traffic stops mid-batch, a receive can remain blocked. Keep the default
for online EP replacement or for per-transaction progress reporting.

The layered path uses Push CAM. Mega uses Pull CAM and a fused FFN
transaction. It requires static EP. The A3 native kernel applies the V4
SwiGLU clamp only to its packed W4A8 plan. With attention graphs, the
worker reads the persistent device error word after each replay.
Eager attention checks it after each combine.

For W8A8, keep the default layered path or use grouped execution to
respect the checkpoint clamp. To reproduce the AFD plugin's native W8A8
math, set `AFD_W8A8_UNCLIPPED=1 AFD_FUSED_ACTIVATION=0` on both roles
with Async CAM and either `layered` or `mega`. This fuses the first
projection, SwiGLU and requantization without clipping. Recheck accuracy
before using this mode.

With a static Mega pool, try `AFD_SUBMIT_BATCH_SIZE=8` on the FFN
service. Replays share one stream and workspace. The Pull kernel retains
the first device failure and skips further work on that session. The
host checks this status after the stream wait and before reporting any
completed transactions in the group. Larger groups delay status updates
when only part of a group has arrived.

### Synchronous CAMP2P

For the mixed example, set `AFD_TRANSPORT=camp2p` in both shells.
Use independent TP1 attention workers with a fixed FFN pool for graph replay.
For V4 with the default router, A2E carries BF16
hidden states, expert IDs and FP32 weights to FFN shard 0. In this
two-rank channel the FFN endpoint has native rank 0 and attention rank 1.
Shard 0 broadcasts those tensors on a separate FFN group. Each shard
quantizes and groups its local routes, computes the two projections and
applies the local weights. The sum across shards returns through E2A.
Each source gets a dedicated two-rank channel to shard 0. This shard
orders the requests from the control store and forwards the same source,
layer and row counts to every other shard before each collective. A source
can stay idle. The service processes one transaction at a time. With
`AFD_DECODE_GRAPH=1`, SGLang records the host-side headers during NPU graph
capture and sends them as one ordered sequence before each replay. A graph
occupies the FFN until all its transactions complete. Do not use collectives
across attention sources inside these graphs. MXFP8 is unsupported.

For layered W8A8 CAMP2P, `AFD_FFN=6` splits 256 routed experts into
42, 43, 43, 42, 43 and 43 local projections per layer. The loader and
router use the same contiguous global ID ranges. The final reduction
uses a common hidden size. Uneven synchronous splits are experimental
and have only been exercised in host simulations.

For experimental eager V4 with FFN routing, the following mixed-mode
settings reserve eight sources for two independent TP4 replicas. Set these
in both shells. Select eight devices per role on separate device sets.

```bash
export AFD_TRANSPORT=camp2p AFD_V4_ROUTE_ON_FFN=1
export AFD_REPLICAS=2 AFD_TP=4 AFD_DP=1 AFD_FFN=8
export AFD_FULL_GRAPH=0 AFD_DECODE_GRAPH=0 AFD_FFN_GRAPH=0
```

Each TP rank sends only its contiguous slice of the rows and matching
token IDs. The attention group gathers the results in row order, including
when some ranks have no rows. The two replicas use independent TP groups.
This layout has host protocol coverage and still needs NPU validation.

For V4 graphs on A3, use TP1 and set the following in **all three shells** before running
the shared FFN example above. Use the same options in both shells for mixed mode.

```bash
export AFD_FULL_GRAPH=1 AFD_TRANSPORT=camp2p AFD_V4_ROUTE_ON_FFN=1
export AFD_FUSED_ACTIVATION=1 AFD_HCCL_BUFFSIZE=512  # Flash W8A8
```

The first `num_hash_layers` layers send token IDs in the A2E integer lane.
Each F shard looks up `tid2eid` and normalizes the selected BF16 scores.
Later layers transmit only hidden states. The F shards use the same
sqrtsoftplus gate as NPU attention, adding bias only to select experts.
Attention still loads the gate parameters, skips their computation, and
applies the routed scale once. Set `AFD_V4_ROUTE_ON_FFN=0` to keep routing on A.

The preset defaults to CAMP2P. It enables prefill, decode and FFN graphs,
defaults to 1024 prefill
tokens per chunk and 512 rows per CAM transaction, and passes
`--prefill-max-requests 1` by default. Decode concurrency is independent.
For short prompts, try `AFD_PREFILL_MAX_REQUESTS=4` on prefill. Each token
bucket (128/256/512/1024) then captures one graph per request count from
one to four. To try eight, also raise `--max-running-requests` on P and D
above the example's default of four. Each variant increases startup time
and graph memory. The NPU DSV4
`breakable` backend refreshes compressor and indexer metadata without
padding the request axis. Check for one segment and zero eager breaks per
variant. Batches above 16 requests or the largest token bucket run eagerly.
Compare throughput and generated answers with the default on your workload.

For mixed chunking with 16 sequences, the graph must also cover the
continuing decode requests. Try `AFD_PREFILL_MAX_REQUESTS=16` and append
`--enable-mixed-chunk --max-running-requests 16 --cuda-graph-bs-prefill 1024`
to the mixed command. One token bucket limits capture to 16 variants.
Smaller prompts then pay for padding to 1,024 tokens.

Use TP1, static EP and no speculation. CAMP2P requires `AFD_SUBMIT_BATCH_SIZE=1`.
For P/D, enable DBO only on the decode worker. For mixed mode, leave
DBO off when using the prefill graph.
For eager prefill with graph decode and graph FFN, use
`AFD_TRANSPORT=camp2p AFD_DECODE_GRAPH=1 AFD_FFN_GRAPH=1` without the preset.

For Async CAM keep routing on attention. The following settings work
with a mixed V4 Flash W8A8 worker and a separate FFN service. Use the
same configuration in both shells. Check the prefill logs for batches
of one and two requests with `npu graph: True`. The FFN worker replays
one transaction at a time and can submit several before synchronizing.

```bash
export AFD_FULL_GRAPH=1 AFD_TRANSPORT=async AFD_V4_ROUTE_ON_FFN=0
export AFD_CHUNK_SIZE=512 AFD_CAM_TOKENS=512 AFD_PREFILL_MAX_REQUESTS=2
export AFD_SUBMIT_BATCH_SIZE=8 AFD_FUSED_ACTIVATION=1 AFD_HCCL_BUFFSIZE=512
```

For CAMP2P, F captures the first complete sequence for each ordered list of source,
row count and layer, then replays it with fresh A2E inputs. A 43-layer,
1024-token bucket split at 512 has 86 transactions. The host orders the
sequences outside the graph. Single eager headers and new sequences after
32 cached graphs run eagerly. Check for `CAMP2P prefill captured`,
`npu graph: True` and `CAMP2P FFN graph replay` for both sources.

For long prompts try `AFD_CAM_TOKENS=1024` on all roles. On Flash W8A8
this reduced a full chunk to 43 transactions. Compare generated answers
as well as throughput when changing the transaction size or gate placement.

For DeepSeek-Coder-V2-Lite-Instruct BF16, set these variables in both
shells. The launcher selects grouped CAMP2P and disables FFN graphs.
The dense prefix and shared experts stay on attention. Only BF16 hidden
states cross A2E. The FFN shards each compute greedy softmax routing
using a replicated router, then run their own BF16 grouped projections.

```bash
export MODEL_PATH=/path/to/DeepSeek-Coder-V2-Lite-Instruct
export AFD_EXPERT_QUANT=bf16 AFD_FFN=2 AFD_CHUNK_SIZE=512
export AFD_CAM_TOKENS=512 AFD_HCCL_BUFFSIZE=512
# FFN shell
ASCEND_RT_VISIBLE_DEVICES=8,9 bash examples/runtime/npu/afd/launch.sh f-mixed
# Attention shell
ASCEND_RT_VISIBLE_DEVICES=7 bash examples/runtime/npu/afd/launch.sh mixed
```

To check routing and the first two MoE layers on a single free device,
run `python test/manual/npu/afd/test_bf16.py --model-path "$MODEL_PATH"`.
V2 needs a sharded BF16 safetensors checkpoint, one MoE per layer after
the dense prefix, greedy softmax routing, SiLU and a routed scale of 1.
Speculation is disabled for V2. For two independent attention replicas
and two FFN shards set `AFD_REPLICAS=2` in both shells, then expose two
devices to the attention process and two other devices to FFN. Source
rank is `offset + replica * tp_size + tp_rank`. Attention DP partitions
within one TP group already have separate TP ranks and are counted once.

To run V2 with two microbatches and decode graphs, set `AFD_DBO=1`
and `AFD_DECODE_GRAPH=1` in the attention shell. The dense prefix uses
the full batch. Each MoE layer runs the two children with separate KV
lengths. Replay updates the full lengths for each dense attention op
and the two halves of the padded lengths for every sparse layer. This
assumes one update per MLA attention op. A single request stays eager.
Use the Ascend attention backend shown in the launcher.

### DeepSeek-V4.1 Flash W4A8 on A3

This experimental text-only path uses all 40 target layers and leaves
Engram in device memory. Set the following in both shells. Choose four
attention devices with sufficient free HBM. On the test host, the most
constrained rank had 60.68 GiB available before loading and 4.82 GiB after.
The same budget failed on devices with less free memory. Adjust the static
fraction and token budget to the host. There is no host-pool dependency
for this layout.

```bash
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017-w4a8
export AFD_V41=1 AFD_TP=4 AFD_FFN=6 AFD_CHUNK_SIZE=512
export AFD_CAM_TOKENS=128 AFD_HCCL_BUFFSIZE=128
export AFD_FFN_GRAPH=1 AFD_SUBMIT_BATCH_SIZE=4
# FFN shell
ASCEND_RT_VISIBLE_DEVICES=6,7,8,9,10,11 bash examples/runtime/npu/afd/launch.sh f-mixed
# Attention shell
ASCEND_RT_VISIBLE_DEVICES=12,13,14,15 bash examples/runtime/npu/afd/launch.sh mixed \
  --max-running-requests 16 --max-total-tokens 24576 --mem-fraction-static 0.965 \
  --disable-radix-cache --watchdog-timeout 900
```

The launcher selects the language model and `--kv-cache-dtype auto`.
Each FFN rank holds 64 of the 384 experts at every layer. This path needs
per-channel W4A8 with a BF16 text gate, bias-corrected sqrtsoftplus top-k
selection and normalized weights. Use static layered execution, PP=1
and eager attention without speculation or two-batch overlap. The A3
implementation is separate from the A5 Async Mega backend.

Async CAM computes the gate on attention. For synchronous CAMP2P, set
`AFD_TRANSPORT=camp2p AFD_FFN_GRAPH=0 AFD_SUBMIT_BATCH_SIZE=1` in both
shells before launching. Each FFN shard computes the gate from the BF16
input. The selected set uses the text correction bias. Only unbiased
scores enter the mixture weights. Expert inputs are quantized after routing.
The attention worker retains its router parameters but skips gate execution
and applies the routed scale once. In TP4 each source waits for its local
activation before submitting a CAMP2P header. This prevents a later layer
from blocking the serial FFN while a peer still needs the previous layer.
This stream synchronization adds latency. To test two real routers and their
expert projections on a free device, use the following command.

```bash
python test/manual/npu/afd/test_experts.py --model-path "$MODEL_PATH" \
  --expert-quant w4a8 --experts-per-shard 8 --check-ffn-router
```

### Multiple hosts

For an FFN group spanning multiple nodes, set `AFD_FFN` to the total
number of shards, `AFD_FFN_NODES` to the number of FFN hosts and
`AFD_MASTER_ADDR` to the torchrun master address. On each FFN host set
`AFD_NODE_RANK` and expose the same number of local devices. All roles
must reach source 0 at `AFD_CAM_ADDR`. The example defaults to loopback
HTTP and local SDMA for P/D. Separate P/D hosts require reachable
`AFD_SERVER_HOST`, MemFabric settings and a routable bootstrap host on a
trusted network. The CAM group carries expert traffic independently of
the MemFabric KV transfer between P and D.

For mixed serving with one A on the first host and all eight F ranks
on the second, set `AFD_CAM_ADDR="${A_HOST}:29454"` on both hosts.
Run `mixed` on A and `f-mixed` on F with `AFD_FFN_NODES=1`. Leave
`AFD_MASTER_ADDR` unset or point it to the F host. Only F ranks join
this torchrun group. Setting the master to the remote A host leaves
the group waiting for a store that never starts.

For example, split eight FFN ranks evenly across P and D hosts. On both
hosts set `P_HOST` and `D_HOST` to the same two reachable addresses. Set
`HCCL_IF_IP` and `GLOO_SOCKET_IFNAME` to the local address and interface.
Use the same model and operator build on both. This layout was tested with
V4 Flash W8A8 on two A3 hosts in one HCCS SuperPod using MemFabric SDMA.
Check the SuperPod and server indices with `npu-smi info -t spod-info -i 0 -c 0`.
For a device RDMA fabric, select `device_rdma` on both hosts only after
checking that the device NICs have addresses and live links. An IP on the
host interface alone does not enable device RDMA.

```bash
# Every role, with each host's copy of the checkpoint
export AFD_FFN=8 AFD_FFN_NODES=2 AFD_MASTER_ADDR="$P_HOST"
export AFD_CAM_ADDR="${P_HOST}:29454" AFD_SERVER_HOST="$HCCL_IF_IP"
export SGLANG_HOST_IP="$HCCL_IF_IP" HCCL_SOCKET_IFNAME="$GLOO_SOCKET_IFNAME"
export ASCEND_MF_STORE_URL="tcp://${P_HOST}:32626"
export ASCEND_MF_TRANSFER_PROTOCOL=sdma
# P host, two shells
AFD_NODE_RANK=0 ASCEND_RT_VISIBLE_DEVICES=1,2,3,4 bash examples/runtime/npu/afd/launch.sh f-pd
ASCEND_RT_VISIBLE_DEVICES=0 bash examples/runtime/npu/afd/launch.sh prefill
# D host, two shells
AFD_NODE_RANK=1 ASCEND_RT_VISIBLE_DEVICES=1,2,3,4 bash examples/runtime/npu/afd/launch.sh f-pd
ASCEND_RT_VISIBLE_DEVICES=0 bash examples/runtime/npu/afd/launch.sh decode
# Client
python test/manual/npu/afd/check_generation.py --prefill "http://${P_HOST}:32621" \
  --url "http://${D_HOST}:32622" --bootstrap-host "$P_HOST" --bootstrap-port 32625
```

### FFN management

Add `--status-port 31000` on the FFN command to expose a loopback listener
per local rank at 31000 + local rank. Pass 0 to allocate ports dynamically
and read them from the worker log. The listener is disabled by default.
`GET /health` checks the host listener. `GET /ready` returns 200 after
weight loading and CAM warmup. `GET /status` reports the worker phase, PID,
global FFN rank, local expert loading progress and completed work. The
phases are `starting`, `loading`, `connecting`, `ready`, `stopping`, and
`stopped` or `failed`. The snapshot includes `model_path`, `backend`
(`async`, `camp2p`, or `mega`), `cam_paired`, and any failure in `error`.
After loading, `parameter_bytes` counts the distinct storages of the
local packed parameters, including scales, router tensors and W4A8
compensation. It excludes temporary buffers and graph memory. A stop during
loading interrupts the next layer progress update and fails the worker. Each
expert counts once per routed layer after packing and device synchronization.
Unused slots on a partial final shard do not count. One transaction covers
one CAM dispatch. A submission batch can include multiple transactions,
for example the layers in one CAMP2P graph. Neither counter measures requests.

Use `--status-file /tmp/run/ffn.json` to save the final status in
`/tmp/run/ffn-rank-<rank>.json` on each host, with or without the listener.
Check both the exit code and `resources_released`. A failed worker can
exit without a file if diagnostics fail. Use a fresh directory for each run.
The local controller writes `ffn-<port>-rank-<rank>.json` in its private
directory for each replacement generation.

With the listener enabled, `POST /stop`, SIGINT and SIGTERM request shutdown
between submission batches. A pending device receive cannot be cancelled. If the
worker cannot drain and release resources within
`--receiver-shutdown-timeout` (default 30 seconds), it exits with an error.
Supervise all paired processes together. Use the elastic protocol below for
planned replacement. A single-rank stop cannot replace a live pool.

## Online EP resize with one or more sources

Use eager attention, a fresh private 0700 control directory, one port
per generation and identical checkpoint identities. The new pool needs spare
devices and must finish loading while the old pool is live. The full Flash
weights consume about 258 GiB for routed experts alone. Reducing them to EP4
exceeds the capacity of 64 GiB devices. Use the smaller regression below to
test the protocol on one A3, or use EP6 and EP8 for full V4 Flash W8A8.

For layered Async CAM, the local bank width is the ceiling of the expert
count divided by the number of FFN ranks. With 256 experts on EP6 the
last rank covers IDs 215 through 255. The two unused slots have no router
IDs. The gate stays at 256 outputs. Each rank must own a real expert.

For a full-model resize on one 16-device A3, use the P/D example with
P on 6, D on 7 and the initial EP8 pool on 8–15. Set the following on
all three roles before launch, choosing a fresh directory for each job.

```bash
export AFD_ELASTIC_DIR=/tmp/afd-ep8-to-6 AFD_MODEL_ID=V4-Flash-0731-w8a8
export AFD_FFN=8 AFD_CHUNK_SIZE=1024 AFD_CAM_TOKENS=512 AFD_HCCL_BUFFSIZE=512
export AFD_FFN_GRAPH=1 AFD_FUSED_ACTIVATION=1 AFD_SUBMIT_BATCH_SIZE=1
export AFD_TRANSPORT=async AFD_DECODE_GRAPH=0 AFD_FULL_GRAPH=0
```

After the initial service is ready, use the same environment to start
the controller below with `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5` and
`--pool 0,1,2,3,4,5`. Request `new_data_parallel_size=6` with
`drain_timeout=450`. Loading is concurrent with the active service.
Each source joins the replacement group on a separate stream while the
old group continues serving. The controller's switch time includes that
join. The attention logs report the shorter dispatch pause separately.
Check both attention logs and wait for the old job to exit before using
its devices again.

Export the same absolute `AFD_ELASTIC_DIR` and a checkpoint-specific
`AFD_MODEL_ID` in all shells before starting the original group. Keep the
directory accessible to every participant and use a single controller.
Prepare a replacement FFN job in a separate shell with a fresh torchrun
port, CAM port and FFN width. Use `f-mixed` for a mixed server and
`f-pd` for a P/D pair. For a reduced checkpoint that fits EP2 and EP4,
start the original group with `AFD_FFN=2`. Prepare the EP4 replacement
after selecting four other devices.

```bash
export AFD_FFN=4 AFD_MASTER_PORT=29543 AFD_CAM_ADDR=127.0.0.1:29544
launcher=examples/runtime/npu/afd/launch.sh
NEW_CFG=$(AFD_PRINT_CONFIG=1 bash "$launcher" f-pd)
bash "$launcher" f-pd &
# Wait for all four pool-29544-*.ready files in AFD_ELASTIC_DIR.
python -m sglang.srt.hardware_backend.npu.afd.elastic --config "$NEW_CFG" --wait 90
```

The controller checks the registered contracts and queues the change.
After the new CAM windows warm up, each source finishes its current
combine and pauses dispatch. With K replays per stream wait, workers only
inspect the last header. Rank 0 adds up to K−1 alignment probes so every
worker sees the drain at the end of a replay group. It then publishes
`current.json` after all sources
have retired the old group. KV remains on the attention workers. A wait
timeout leaves the switch pending. A failed switch needs a group restart.

The elastic watcher samples source 0's submission counter every 120 seconds.
If the counter is unchanged, source 0 sends a one-row layer-0 transaction to
bound the time spent waiting in the device receive kernel. This transaction
uses one replay slot and counts toward worker progress. It creates no user
tokens or KV entries. Static services do not have an elastic watcher.
Automatic scaling decisions and rollback are outside this protocol.

### On-demand local FFN workers

Instead of preparing each replacement by hand, use the optional controller
on a single host with loopback CAM. Start it after the initial elastic job
writes `current.json`. The controller must inherit the same operator, model
ID, HCCL and buffer settings. Reserve **only spare devices** for this process.
For instance, if the active 2F pool uses 8 and 9, reserve four devices to
grow to 4F and another two to return to 2F. Use a checkpoint that fits both.

```bash
source examples/runtime/npu/afd/env.sh
ASCEND_RT_VISIBLE_DEVICES=10,11,12,13,14,15 \
  python -m sglang.srt.hardware_backend.npu.afd.controller \
  --control-dir "$AFD_ELASTIC_DIR" --model-path "$MODEL_PATH" \
  --pool 10,11,12,13 --pool 14,15
```

Use a second shell for requests. The Unix socket is protected by the
private control directory. No TCP listener is opened for the controller.

```bash
socket="$AFD_ELASTIC_DIR/scale.sock"
curl --unix-socket "$socket" http://localhost/is_scaling_elastic_ep
curl --unix-socket "$socket" -H 'Content-Type: application/json' \
  -d '{"role":"ffn","new_data_parallel_size":4,"drain_timeout":180}' \
  http://localhost/scale_elastic_ep
```

Here the size counts FFN shards. Repeat with size 2 to shrink. The deadline
includes loading. A successful reply reports weight loading and switching
separately. Requests continue on the old pool during loading. Read
`ffn-<port>.log` for worker status ports. If standby loading fails before
publication, retry after the standby launcher exits. The active pool keeps
serving. If the controller's active launcher exits, the status endpoint
reports `degraded=true` and the controller rejects further scaling with
HTTP 503. The original externally launched pool still needs its own
supervisor. After publication, the controller only reuses a pool after its
launcher exits cleanly. A post-publication timeout leaves
the switch pending and blocks further changes. Restart the whole deployment
on failure. Supervise the controller, original processes and child jobs
together. Do not mix the HTTP and manual controllers. The controller does
not discover free devices or scale attention workers.

## Standalone checks

The short generation check sets `ignore_eos` to compare eight token IDs per
prompt. Use normal EOS handling for model accuracy measurements.

```bash
source examples/runtime/npu/afd/env.sh
python test/manual/npu/afd/test_config.py
python test/manual/npu/afd/test_management.py
python test/manual/npu/afd/test_controller.py
python test/manual/npu/afd/test_overlap.py
ASCEND_RT_VISIBLE_DEVICES=5 python test/manual/npu/afd/test_experts.py --model-path "$MODEL_PATH"
ASCEND_RT_VISIBLE_DEVICES=5 python test/manual/npu/afd/test_experts.py --model-path "$MODEL_PATH" --fused-activation
ASCEND_RT_VISIBLE_DEVICES=5 python test/manual/npu/afd/test_activation.py --benchmark
ASCEND_RT_VISIBLE_DEVICES=12,13,14,15 torchrun --nproc-per-node 4 --master-port 29433 \
  -m sglang.srt.hardware_backend.npu.afd.probe \
  --config '{"attention":2,"ffn":2,"address":"127.0.0.1:29434","max_tokens":128}'
ASCEND_RT_VISIBLE_DEVICES=1,2,3,4,5 torchrun --nproc-per-node 5 --master-port 29598 \
  test/manual/npu/afd/test_resize.py --model-path "$MODEL_PATH" --control-dir "$(mktemp -d)"
ASCEND_RT_VISIBLE_DEVICES=6,7,8,9,10,11 torchrun --nproc-per-node 6 --master-port 29598 \
  test/manual/npu/afd/test_resize.py --sources 2 --model-path "$MODEL_PATH" --control-dir "$(mktemp -d)"
```

To measure a control with AFD disabled, start `baseline.sh` on eight devices,
then run `check_generation.py --url http://127.0.0.1:32644 --output native.json`.
Adding `--reference pd.json` asserts exact greedy agreement and intentionally
fails on differing tokens. Use `compare_prefixes.py --url URL --output FILE`
on each mixed server for the same 16 fixed-context probes. Add `--reference FILE`
to print top-one disagreements. These checks cover short generations only.

With a W4A8 model path, compare real layer 0 and 1 over both transports
using the same inputs, eight experts and varying batch sizes. Run once
with `--graph` and once without.

```bash
ASCEND_RT_VISIBLE_DEVICES=6,7,8 torchrun --nproc-per-node 3 --master-port 29650 \
  test/manual/npu/afd/test_transport.py --model-path "$MODEL_PATH" --graph
```

For the native W8A8 Pull vs Push comparison, use W8A8 weights and add
`--expert-quant w8a8`. Add `--graph --submit-batch-size 8` to exercise
batched submission on both FFN paths. With `--graph` the Pull test also captures the
attention transactions and changes the inputs and routes between replays.
For a two-host transport check, pass `--host "$A_HOST"` to all three
processes. Use the attention host's reachable address and keep the two
consecutive CAM ports free (29660 and 29661 by default). Run the test
directly with `WORLD_SIZE=3`, `RANK=0 LOCAL_RANK=0` on the attention host
and `RANK=1 LOCAL_RANK=0`, `RANK=2 LOCAL_RANK=1` on the FFN host. Set
`HCCL_IF_IP` and `GLOO_SOCKET_IFNAME` for the local network on each host.
This checks the expert path independently of P/D KV transfer.

Run `test_experts.py` separately with `--model-path "$MODEL_PATH"` and
`--w8a8-unclipped` to compare against CPU arithmetic.

To compare CAMP2P against Push, use the same command with `--camp2p`
and set `--expert-quant` to `w8a8` or `w4a8`. The W8A8 test uses 32
experts and includes a transaction where one shard has no local routes.
With `--graph --camp2p`, the synchronous test compares two replays with
eager outputs before and after changing activations and routes. To check
the Flash gates directly, run the following on one device.

```bash
python test/manual/npu/afd/test_experts.py --model-path "$MODEL_PATH" \
  --check-ffn-router --fused-activation
```

## Serving benchmark

`bench.py` accepts plain or gzipped JSONL with a `prompt` per row.
The [reference workload](https://github.com/vllm-project/afd-plugin/blob/ea479930aebc69fadce43e05c0c9c2dc5071333f/.agents/skills/deploy-dsv4-flash-async/references/benchmark.md)
has 1,536 rows, including requests much longer than the example's 4K
context. The commands below select a short subset by the supplied
`metadata.input_length` field. Rows stay in file order. The client sends
16 warmups once per command, then uses distinct rows for each repeat and
rate. The upstream full-workload sweep uses a different request count,
server and deployment. Keep results from the two protocols separate.

For the P/D runs, set `AFD_DECODE_GRAPH=1`, start the three roles above
and append `--max-running-requests 96 --max-total-tokens 393216` to both
attention launches if device memory permits. Set `AFD_CHUNK_SIZE=128`
or `1024` for all roles. Keep `AFD_CAM_TOKENS=128` for this comparison.

```bash
client=(python test/manual/npu/afd/bench.py --dataset "$WORKLOAD" --max-input 1024
  --sha256 1ebccbd149bc8f28568d3d5eced3911d2a9473fb015bdb829b898a26abf63d08)
target=(--prefill http://127.0.0.1:32621 --url http://127.0.0.1:32622)
"${client[@]}" "${target[@]}" --count 12 --warmup 16 --repeats 3 --rates 2 3 4 5 --output ttft.jsonl
"${client[@]}" "${target[@]}" --count 32 --warmup 16 --repeats 3 --concurrency 16 \
  --output-tokens 64 --output e2e.jsonl
```

To test the native control, replace `target` with
`(--url http://127.0.0.1:32644)` and use a fresh output directory.
TTFT measures time to the first streamed completion on the response server.
TPOT divides the remaining streaming time by the number of subsequent
tokens. Both include client-side overhead. Each log records the dataset
hash, selected indices, token counts, cache hits and per-request times.
Exclude the warmup row (repeat -1) when pooling results. For throughput
divide total tokens by total measured time across repeats.

### Full prefill-only workload

The following single point uses all 1,536 rows, 16 warmup requests and
a one-token response per request. Use a fresh mixed service with enough
memory for the longest prompt. In both shells set these options in
addition to the environment above.

```bash
export AFD_TP=2 AFD_DP=2 AFD_FFN=8 AFD_CHUNK_SIZE=8192
export AFD_CAM_TOKENS=512 AFD_HCCL_BUFFSIZE=512
export AFD_FFN_GRAPH=1 AFD_SUBMIT_BATCH_SIZE=8 AFD_FUSED_ACTIVATION=1
# FFN shell
ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15 bash examples/runtime/npu/afd/launch.sh f-mixed
# Attention shell
ASCEND_RT_VISIBLE_DEVICES=6,7 bash examples/runtime/npu/afd/launch.sh mixed \
  --max-running-requests 48 --max-total-tokens 393216 --context-length 65536 \
  --disable-radix-cache --watchdog-timeout 900
# Client
python test/manual/npu/afd/bench.py --dataset "$WORKLOAD" \
  --sha256 1ebccbd149bc8f28568d3d5eced3911d2a9473fb015bdb829b898a26abf63d08 \
  --url http://127.0.0.1:32616 --count 1536 --warmup 16 --restart-after-warmup \
  --rates 2 --concurrency 32 --progress 32 --output formal.jsonl
```

Restarting the input order after warmup reuses the first 16 prompts.
Disable prefix caching and check for zero cached tokens. The measured
15,803,063 input tokens include one prompt of length 63,778. The client
offers Poisson arrivals at 2 requests/s with up to 32 in flight. TTFT
starts when the client thread begins a request and excludes waiting for
a free thread. Measured throughput includes the final drain. The upstream
sweep normally uses an uncapped client, multiple rates and repeats.

## Limits

* V4 requires ModelSlim symmetric per-channel W8A8 or packed W4A8 with a positive
  SwiGLU limit, a sharded safetensors index and a quantization description.
  W4A8 requires FP32 scales and compensation, group size zero and a layered
  or Mega FFN. Use `test_experts.py --expert-quant w4a8 --experts-per-shard 8`
  with the corresponding checkpoint. A5 Mega kernels are outside this port.
* Use independent contiguous EP partitions, PP=CP=1, no redundant experts,
  no shared-expert fusion and no local MoE A2A on A. Full-model V4 P/D validation
  uses TP1 on each side. Mixed-service prefill also ran with TP2 and
  attention DP2.
* All peers must agree on the checkpoint, configuration except offset,
  HCCL buffer size and CAM capacity. For the included 128-token example,
  `BATCH_SIZE_FACTOR=0.00390625` provides 1024 rows for at most 768 routes.
  The A worker splits longer batches. Changing the token limit also requires
  checking the native workspace and HCCL window capacity.
* A static group is coupled for startup and shutdown. The FFN receive is
  blocking. During fully idle periods, static Async CAM Push source 0 checks
  the scheduler's forward count every 120 seconds. If unchanged, it sends
  one layer-0 row to bound the wait in DispatchRecv. This consumes a replay
  slot and counts as an FFN transaction. A paused or stalled scheduler cannot
  send probes. Elastic pools have a separate watcher. This check does not
  cover CAMP2P or Mega Pull.
* Supervise the processes as a unit. Graph capture, warmup and eager traffic
  all submit real FFN operations. No production SLO, fault tolerance or
  quality claim follows from these smoke tests.
