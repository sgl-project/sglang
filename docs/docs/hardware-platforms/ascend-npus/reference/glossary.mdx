---
title: "Glossary"
metatags:
  description: "Hardware concepts, communication libraries, deployment terminology, and common abbreviations for deploying SGLang on Ascend NPUs."
---

This page covers the hardware concepts, communication libraries, deployment terminology, and common abbreviations
you will encounter throughout the Ascend NPU documentation. Refer back to this page when you run into unfamiliar terms.

## Hardware

### Supported devices

SGLang supports the following Ascend inference hardware:

| Hardware            | Dies | Dies per card | Memory configuration                            |
| ------------------- | ---- | ------------- | ----------------------------------------------- |
| A3 Series Products  | 16   | 2             | 8(cards) × 2(dies/card) × 64(GB/die)            |
| 950PR/DT Series     | 8    | 1             | 8(cards) × 1(die/card) — HBM depends on the chip |

<Note>
Throughout these docs, **A3 Series** and **950PR/DT Series** are used as shorthand for the hardware above.
Docker image tags use `a3` for the A3 Series. For example, `cann9.2.0-a3-B060`.
Tags for the 950PR/DT Series use `950`. For example, `cann9.2.0-950-B060`.

On the A3 Series, each card has 2 dies, giving 16 dies per A3 Series node.
On the 950PR/DT Series, each card is a single die, giving 8 dies per node.
Benchmark pages use "Cards" to refer to physical cards, while `--tp-size` counts dies within one
deployment instance; see [Cards, dies, and parallelism](#cards-dies-and-parallelism) for the full
mapping, including PD disaggregation, PP, and DP.
</Note>

### NPU

**NPU** stands for Neural Processing Unit. Each physical die is exposed as one **logical NPU** (one `davinci` device),
and `--tp-size` counts logical NPUs.
The terms "die", "logical NPU", "NPU device", and "davinci" refer to the same unit in commands and error logs.

On the A3 Series, each card has 2 dies, numbered `/dev/davinci0` through `/dev/davinci15` (16 dies per node).
On the 950PR/DT Series, each card has a single die, numbered `/dev/davinci0` through `/dev/davinci7` (8 dies per node).

When a container is started with [Ascend Docker Runtime](/docs/hardware-platforms/ascend-npus/getting-started/installation#install-ascend-docker-runtime),
`ASCEND_VISIBLE_DEVICES` uses these device numbers directly (for example `0-15` on a full A3 Series node).

On an A3 Series node, run `npu-smi info` to view NPU information such as device
health, memory usage, and chip status. If the command is not found or reports no devices,
the driver is likely not installed. Follow the
[Ascend driver installation guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/softwareinst/instg/instg_0005.html?OS=openEuler&InstallType=local)
to install it.

## Communication libraries

| Library                                            | Description                                                                                                                                                               |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **HCCL** (Huawei Collective Communication Library) | The primary communication backend for multi-card data transfer on Ascend NPUs. Equivalent to NVIDIA NCCL. Used in `--nnodes`, `--tp-size`, and all distributed scenarios. |
| **GLOO**                                           | Meta's collective communications library. Used alongside HCCL for distributed initialization and coordination.                                                            |
| **DeepEP** (Deep Expert Parallelism)               | A communication library optimized for Mixture of Experts (MoE) all-to-all dispatch and combine operations. Used with `--moe-a2a-backend deepep`.                          |
| **RDMA** (Remote Direct Memory Access)             | Enables direct memory access between nodes over InfiniBand or RoCE networks. Required for multi-node PD disaggregation.                                                   |

## Quantization and precision

| Notation    | Meaning                                                                                     |
| ----------- | ------------------------------------------------------------------------------------------- |
| **W8A8**    | 8-bit weights, 8-bit activations                                                            |
| **W4A8**    | 4-bit weights, 8-bit activations                                                            |
| **W4A16**   | 4-bit weights, 16-bit activations                                                           |
| **BF16**    | Brain Floating Point 16 — 16-bit format optimized for ML workloads                          |
| **FP8**     | 8-bit Floating Point — not supported on the A3 Series (on Ascend, FP8-class quantization goes through MXFP8 below) |
| **MXFP8**   | Microscaling FP8 (OCP MX block-scaled format) — requires the 950PR/DT Series                |
| **MXFP4**   | Microscaling FP4 (OCP MX block-scaled format) — requires the 950PR/DT Series                |
| **INT8**    | 8-bit Integer quantization                                                                  |

To apply quantization, use `--quantization modelslim` for W8A8 INT8, or load a pre-quantized
checkpoint directly from a model hub.

## Deployment terminology

### Prefill-Decode (PD) disaggregation

LLM inference has two stages: **Prefill** (P) processes the entire input prompt at once and is compute-bound,
while **Decode** (D) generates tokens one at a time and is memory-bandwidth-bound.

- **PD Mixed**: Both stages run on the same set of nodes (unified scheduling).
- **PD disaggregation**: Prefill and decode run as separate instances on different nodes.

In PD disaggregation, each deployment is described by how many prefill and decode instances (roles) it
uses. Each role is launched separately and may span multiple nodes via `--nnodes`:

| Shorthand | Meaning                                  |
| --------- | ---------------------------------------- |
| **1P1D**  | 1 prefill instance + 1 decode instance   |
| **2P1D**  | 2 prefill instances + 1 decode instance  |
| **1P2D**  | 1 prefill instance + 2 decode instances  |

You will see these in [Best Practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_r1)
section headings, e.g., `W8A8 2P1D 32Cards` means "W8A8 quantization, 2 prefill instances +
1 decode instance, 32 cards total." See [Cards, dies, and parallelism](#cards-dies-and-parallelism)
for how the card total relates to each role's `--tp-size`.

### Parallelism strategies

| Strategy                                 | Flag             | Description                                                                        |
| ---------------------------------------- | ---------------- | ---------------------------------------------------------------------------------- |
| **Tensor Parallelism (TP)**              | `--tp-size`      | Splits model weights across dies within a tensor-parallel group                    |
| **Pipeline Parallelism (PP)**            | `--pp-size`      | Splits model layers into pipeline stages                                           |
| **Data Parallelism (DP)**                | `--dp-size`      | Native data parallelism: full model replicas (single-node only)                    |
| **Attention Data Parallelism (DPA)**     | `--attn-dp-size` | Runs attention data-parallel inside the TP group                                   |
| **Expert Parallelism (EP)**              | `--ep-size`      | Distributes MoE experts across dies; requires `--moe-a2a-backend`                   |
| **Context Parallelism (CP)**             | `--attn-cp-size` | Splits long context windows across dies; requires `--enable-prefill-cp`            |

### Cards, dies, and parallelism

A physical **card** contains one or more **dies**. Each die is exposed as one logical NPU (one
`davinci` device), and `--tp-size` counts dies, not cards.

| Hardware           | Dies per card | Dies per node | `--tp-size` for a full node |
| ------------------ | ------------- | ------------- | --------------------------- |
| A3 Series Products | 2             | 16            | 16                          |
| 950PR/DT Series    | 1             | 8             | 8                           |

The number of dies a deployment occupies depends on its parallelism flags:

- **`--tp-size`**: tensor-parallel group size, counted in dies.
- **`--pp-size`**: pipeline-parallel size. Each pipeline stage has its own tensor-parallel group,
  so one instance uses `--tp-size × --pp-size` dies.
- **`--dp-size`**: native data parallelism. Each full model replica uses
  `--tp-size × --pp-size` dies, so the total is `--dp-size × --tp-size × --pp-size`. Native DP is
  single-node only and cannot be combined with attention DP.
- **`--attn-dp-size`**: attention DP inside the TP group. It partitions the group's dies and does
  not add any; together with context parallelism (`--attn-cp-size`), the TP group splits as
  `tp_size = attn_tp_size × attn_dp_size × attn_cp_size`.
- **`--ep-size`**: expert parallelism for MoE weights. It distributes experts within the TP group
  and does not add dies. When `--ep-size` is greater than `1`, set `--moe-a2a-backend` to a valid
  value such as `deepep` or `ascend_fuseep`; with these backends it must equal `--tp-size`.

On the Best Practice pages, whenever a card count is mentioned (in the **Cards** column or
section headings), it refers to physical cards:

- **PD Mixed**: prefill and decode share one instance. `Cards` is that instance's card count, so
  `Cards × dies per card = --tp-size × --pp-size × --dp-size`; all three flags default to `1`
  when omitted.
- **PD disaggregation**: prefill and decode run as separate roles on P nodes and D nodes. Within
  each role (across its `--nnodes` nodes), cards are counted with the same formula as PD Mixed;
  the `Cards` column sums all roles.

For example, consider a made-up A3 Series `1P2D 32Cards` deployment: one prefill role spanning 2
nodes and two single-node decode roles. `--pp-size` and `--dp-size` stay at their default `1`, so
each role's dies are simply its `--tp-size`:

| Role      | Launched with                   | Dies (`tp × pp × dp`) | Cards |
| --------- | ------------------------------- | --------------------- | ----- |
| Prefill   | `--nnodes 2 --tp-size 32`       | 32 × 1 × 1 = 32       | 16    |
| Decode 1  | `--tp-size 16`                  | 16 × 1 × 1 = 16       | 8     |
| Decode 2  | `--tp-size 16`                  | 16 × 1 × 1 = 16       | 8     |
| **Total** | 4 nodes                         | **64**                | **32** |

The prefill role spans two A3 Series nodes at 16 dies each, launched as `--nnodes 2 --tp-size 32`;
each decode role is its own single-node instance with `--tp-size 16`. In total, the deployment uses
32 cards and 64 dies.

<Note>
Frozen Best Practice pages validated with older SGLang images show
`--enable-dp-attention --dp-size N`. This is the old spelling of attention DP
(`--attn-dp-size N`): it partitions attention inside the TP group and does not add dies. In
current SGLang, `--dp-size` alone selects native data-parallel replicas.
</Note>

### Speculative decoding

| Algorithm                        | Description                                                                                                                                  |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| **EAGLE3**                       | Uses an external draft model (specified via `--speculative-draft-model-path`) to propose candidate tokens. Supports top-k sampling.          |
| **NEXTN**                        | Uses the model's built-in Multi-Token Prediction (MTP) heads — no separate draft model needed. Available for models with native MTP support. |
| **MTP** (Multi-Token Prediction) | A model architecture feature where the model predicts multiple future tokens per step. The foundation for NEXTN speculative decoding.        |

### Performance metrics

| Metric                            | Description                                                                               |
| --------------------------------- | ----------------------------------------------------------------------------------------- |
| **TPOT** (Time Per Output Token)  | Average time to generate each output token. Lower is better.                              |
| **TTFT** (Time To First Token)    | Latency from request arrival to first generated token. Critical for interactive use.      |

## Model architecture terms

| Term                                  | Description                                                                                                                                              |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **MoE** (Mixture of Experts)          | Model architecture where only a subset of parameters (experts) is activated per token, reducing compute. Common in DeepSeek, Qwen3-30B-A3B, and MiMo models. |
| **MLA** (Multi-head Latent Attention) | Attention variant that compresses key-value representations into a lower-dimensional latent space. Used by DeepSeek models.                              |
| **GQA** (Grouped-Query Attention)     | Attention variant where multiple query heads share a single key-value head. Used by Qwen3 dense models.                                                  |
| **DSA** (DeepSeek Sparse Attention)   | DeepSeek's sparse attention mechanism; reduces KV cache overhead for long contexts.                                                                      |
| **FFN** (Feed-Forward Network)        | The non-attention component of each transformer layer. In MoE models, the FFN is replaced by multiple expert FFN layers selected by a router.            |

## Other common abbreviations

| Abbreviation                                     | Expansion                                                               |
| ------------------------------------------------ | ----------------------------------------------------------------------- |
| **ACL** (Ascend Computing Language)              | Low-level Ascend compute API; seen in error logs                        |
| **DVFS** (Dynamic Voltage and Frequency Scaling) | Hardware frequency scaling to maintain performance stability            |
| **NUMA** (Non-Uniform Memory Access)             | Memory architecture affecting multi-socket performance                  |
| **KV Cache** (Key-Value Cache)                   | Cached attention key-value tensors to avoid recomputation during decode |
| **LoRA** (Low-Rank Adaptation)                   | Parameter-efficient fine-tuning method                                  |
| **HF** (Hugging Face)                            | Model hub; `HF_TOKEN` / `HF_ENDPOINT` control model download access     |
| **UB** (Unified Buffer)                          | On-chip NPU memory; referenced in operator optimization                 |
| **DMA** (Direct Memory Access)                   | Data transfer mechanism between host and device memory                  |

## Where to go next

- [Quickstart](/docs/hardware-platforms/ascend-npus/getting-started/quick_start) — launch your first server
- [Installation Guide](/docs/hardware-platforms/ascend-npus/getting-started/installation) — full installation with component version mapping
- [Supported Features](/docs/hardware-platforms/ascend-npus/reference/support_features) — per-parameter Ascend support status
- [Supported Models](/docs/hardware-platforms/ascend-npus/reference/support_models) — models verified on Ascend NPU
- [Model Tutorials](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_r1) — step-by-step deployment guides
- [Best Practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/deepseek_r1) — benchmark configurations and results
