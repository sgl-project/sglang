---
title: Qwen3
description: "Deploy Qwen3 with SGLang, including measured Ascend A3 and A2 recipes and their validation scope."
metatags:
    description: "Deploy Qwen3 series models with SGLang - featuring advanced reasoning, 256K context, and flexible Dense/MoE architectures for edge to cloud."
modalities: [text]
capabilities: [moe, reasoning, tool-calling]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook/browse/by-modality?tag=tool-calling">Tool Calling</a></div>

## 1. Model Introduction

[Qwen3 series](https://github.com/QwenLM/Qwen3) are the most powerful vision-language models in the Qwen series to date, featuring advanced capabilities in multi-modal understanding, reasoning, and agentic applications.

This generation delivers comprehensive upgrades across the board:

- **Stronger general intelligence**: Significant improvements in instruction following, logical reasoning, text comprehension, mathematics, science, coding, and tool usage.
- **Broader multilingual knowledge**: Substantial gains in long-tail knowledge coverage across multiple languages.
- **More helpful & aligned responses**: Markedly better alignment with user preferences in subjective and open-ended tasks, enabling higher-quality, more useful text generation.
- **Extended context length**: Enhanced capabilities in understanding and reasoning over 256K-token long contexts.
- **Stronger agent interaction capabilities**: Improved tool use and search-based agent performance.
- **Flexible deployment options**: Available in Dense and MoE architectures that scale from edge to cloud, with Instruct and reasoning-enhanced Thinking editions.

For more details, please refer to the [official Qwen3 GitHub Repository](https://github.com/QwenLM/Qwen3).

## 2. SGLang Installation

SGLang offers multiple installation methods. You can choose the most suitable installation method based on your hardware platform and requirements.

Please refer to the [official SGLang installation guide](../../../docs/get-started/install) for installation instructions.

## 3. Model Deployment

This section provides deployment configurations optimized for different hardware platforms and use cases.

### 3.1 Basic Configuration

The Qwen3 series offers models in various sizes and architectures, optimized for different hardware platforms including NVIDIA GPUs, AMD GPUs, Intel Arc Pro B-Series GPUs(codename: BMG (Battlemage)), and Intel Xeon CPUs. The recommended launch configurations vary by hardware and model size.

**Interactive Command Generator**: Use the configuration selector below to automatically generate the appropriate deployment command for your hardware platform, model size, quantization method, and thinking capabilities.

import { Qwen3Deployment } from "/src/snippets/autoregressive/qwen3-deployment.jsx";

<Qwen3Deployment />

### 3.2 Configuration Tips

- **Qwen3-8B on B300 (BF16, TP1):** SGLang selects `trtllm_mha` by default when speculative decoding is disabled. If your launch command sets `--attention-backend flashinfer`, remove it or replace it with `--attention-backend trtllm_mha`.
- **Memory Management:** Set lower `--context-length` to conserve memory. A value of `128000` is sufficient for most scenarios, down from the default 262K.
- **Expert Parallelism:** SGLang supports Expert Parallelism (EP) via `--ep`, allowing experts in MoE models to be deployed on separate GPUs for better throughput. One thing to note is that, for quantized models, you need to set `--ep` to a value that satisfies the requirement: `(moe_intermediate_size / moe_tp_size) % weight_block_size_n == 0, where moe_tp_size is equal to tp_size divided by ep_size.` Note that EP may perform worse in low concurrency scenarios due to additional communication overhead. Check out [Expert Parallelism Deployment](../../../docs/advanced_features/expert_parallelism) for more details.
- **Kernel Tuning:** For MoE Triton kernel tuning on your specific hardware, refer to [fused_moe_triton](https://github.com/sgl-project/sglang/tree/main/benchmark/kernels/fused_moe_triton).
- **Qwen3-4B and Qwen3-8B on H200:** For concurrent requests with long prompts, benchmark `--enable-mixed-chunk` to mix decode requests into chunked-prefill batches. This can reduce median time to first token (TTFT), but may increase time per output token (TPOT) and end-to-end tail latency. Compare these metrics and throughput on your workload before enabling it.
- **Qwen3-32B on H200:** The command above enables `--enable-mixed-chunk`. Without it the scheduler runs every queued prefill before any decode step, so a request's first token arrives only after the whole wave of prefills ahead of it. `--reasoning-parser qwen3` makes this visible to clients, since it strips the opening `<think>` token and the first nonempty delta then needs a decode step. Mixing decode requests into chunked-prefill batches removes that wait and leaves throughput unchanged, at the cost of a higher TPOT and longer worst-case gaps between output tokens. Remove the flag if a steady token stream matters more than first-token latency.
- **Opt-in fused dense prefill:** `--enable-fused-qk-norm-rope` also fuses QK normalization and cached RoPE for ordinary dense-Qwen3 prefill on Hopper, with FP16/BF16, head dimension 128, TP1, no quantization, and FA3 or FlashInfer. It produces contiguous Q while updating packed K; attention and KV-cache handling are unchanged. Other prefill configurations, mixed batches, speculative decoding, scaled RoPE, and deterministic inference retain the separate path. CUDA fusion remains disabled by default; `--no-enable-fused-qk-norm-rope` disables it.
- **Speculative Decoding:** Using Speculative Decoding for latency-sensitive scenarios.
  - `--speculative-algorithm EAGLE3`: Speculative decoding algorithm
  - `--speculative-num-steps 3`: Number of speculative verification rounds
  - `--speculative-eagle-topk 1`: Top-k sampling for draft tokens
  - `--speculative-num-draft-tokens 4`: Number of draft tokens per step
  - `--speculative-draft-model-path`: The path of the draft model weights. This can be a local folder or a Hugging Face repo ID such as [`lmsys/SGLang-EAGLE3-Qwen3-235B-A22B-Instruct-2507-SpecForge-Meituan`](https://huggingface.co/lmsys/SGLang-EAGLE3-Qwen3-235B-A22B-Instruct-2507-SpecForge-Meituan).
- **Intel Arc Pro B-Series (BMG):** The BMG command enables XPU graphs (`--cuda-graph-backend-decode full --cuda-graph-backend-prefill breakable`), which need an XPU image built from the current [XPU Dockerfile](https://github.com/sgl-project/sglang/blob/main/docker/xpu.Dockerfile) (oneAPI 2026.1.3). On `lmsysorg/sglang:v0.5.22-xpu` these two flags produce corrupted output; leave them out there, at the cost of much slower decode. See [XPU Graph](../../../docs/hardware-platforms/xpu#xpu-graph-experimental) for details.
- **Xeon CPU service configuration:** Please refer to the `Notes` part in the serving engine launching section in [the SGLang CPU server document](../../../docs/hardware-platforms/cpu_server#launch-of-the-serving-engine) to better understand how to configure the arguments, especially for TP (tensor parallel) and NUMA binding settings.

### 3.3 Ascend NPU deployment

export const AscendTable = ({ headers, children, minWidth = 600 }) => (
  <div style={{ maxWidth: "100%", overflowX: "auto" }}>
    <table style={{ width: "100%", minWidth, tableLayout: "fixed", overflowWrap: "anywhere" }}>
      <thead><tr>{headers.map((header) => (
        <th key={header} style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>{header}</th>
      ))}</tr></thead>
      <tbody>{children}</tbody>
    </table>
  </div>
);

Use the selector below for **single-node, PD co-located** deployment: the same
SGLang service handles prefill and decode. Select **A3** for the 0.6B, 8B, and
30B-A3B recipes, or **A2** for 32B recipes and the **v0.5.18** 235B-A22B recipe.
Then select the model, quantization, and workload.

An A3 physical card contains two 64 GB dies; an A2 card has one 64 GB device.
Tensor parallelism counts logical devices: TP4 requires four A2 cards or two A3
cards. The selector shows the card and device requirements for each recipe.
See the [Ascend hardware reference](/docs/hardware-platforms/ascend-npus/reference/glossary#hardware).

<AscendTable headers={["Model", "Quantization", "Workload", "Hardware / physical cards", "Logical devices / TP", "Status"]} minWidth={780}>
  <tr><td>Qwen3-8B</td><td>W8A8</td><td>Low latency</td><td>A3 / 1</td><td>2</td><td>Measured</td></tr>
  <tr><td>Qwen3-8B</td><td>W8A8</td><td>High throughput</td><td>A3 / 1 allocated</td><td>1</td><td>Measured; GPQA retest 112/198 (56.57%)</td></tr>
  <tr><td>Qwen3-30B-A3B</td><td>W8A8</td><td>Low latency / high throughput</td><td>A3 / 1</td><td>2</td><td>Measured</td></tr>
  <tr><td>Qwen3-0.6B</td><td>BF16</td><td>Balanced</td><td>A3 / 1 allocated</td><td>1</td><td>Verified</td></tr>
  <tr><td>Qwen3-8B</td><td>BF16</td><td>Balanced</td><td>A3 / 1</td><td>2</td><td>Verified</td></tr>
  <tr><td>Qwen3-30B-A3B (Instruct-2507)</td><td>BF16</td><td>Balanced</td><td>A3 / 1</td><td>2</td><td>Verified</td></tr>
  <tr><td>Qwen3-32B</td><td>BF16</td><td>Low latency</td><td>A2 / 4</td><td>4</td><td>Measured</td></tr>
  <tr><td>Qwen3-32B</td><td>W8A8</td><td>High throughput</td><td>A2 / 4</td><td>4</td><td>Measured</td></tr>
  <tr><td>Qwen3-235B-A22B</td><td>W8A8</td><td>High throughput</td><td>A2 / 8</td><td>8</td><td>Verified (b44e248); v0.5.18 target not re-run</td></tr>
</AscendTable>

The 32B W8A8 recipe follows the command in the
[A2 best practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_32b#qwen3-32b-w8a8-2p-in3k5-out1k5-55ms-a2-series).
That source labels the scenario as two cards but launches with `--tp-size 4`.
This selector explicitly requires four A2 devices to match the command.

The measured 32B BF16 recipe uses TP4, up to eight concurrent requests, chunked prefill,
and decode graph capture for batch sizes 1, 2, 4, and 8. Its low-latency
performance workload uses client concurrency 1; GSM8K uses client concurrency 8.
The 235B W8A8 recipe uses the tutorial's recommended TP8 with eight concurrent
requests. Both start without EAGLE3; the 235B recipe disables graph capture and uses
pure tensor parallelism. The A2 recipes do not inherit the A3 reference's TP16,
DP16, fused MoE settings, or latency
targets. The 32B W8A8 recipe passed startup, temperature-0/1 inference,
its complete performance workload, and full GPQA evaluation with the corrected
output budget. The 32B BF16
recipe passed startup, temperature-0/1 inference, performance, and full GSM8K
evaluation. The historical 235B W8A8 run at `b44e248` passed model loading, service health, first
inference, and the 200-question GSM8K evaluation described below; its performance
workload timed out, so no performance number is recorded for that historical run.
The v0.5.18 recipe is verified at its `b44e248` baseline; the 96.0% 200-question GSM8K
result below is that historical `b44e248` measurement, not a v0.5.18 result.

<Info>
The [235B model tutorial](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_235b_a22b#model-weights)
recommends 16 × 64 GB devices for BF16. On eight-device A2 nodes, matching
that device count requires two nodes. That deployment
needs a separate distributed configuration and validation of communication
between the nodes. It remains pending and is not offered by this single-node
selector. Its approximately 470 GB checkpoint also exceeds a 300 GB local volume;
prepare sufficient shared storage before starting an instance.
</Info>

<Note>
The 8B throughput reference uses TP=1, which uses one die of an A3 card. Preserve
that topology when reproducing its benchmark. Changing the device count, draft
model, or workload requires a new performance measurement.
</Note>

#### Prepare the environment and weights

Complete [SGLang installation with NPU support](/docs/hardware-platforms/ascend-npus/getting-started/installation)
and check `npu-smi info` before launching a recipe. The **235B-A22B NPU recipe
targets [v0.5.18](https://github.com/sgl-project/sglang/releases/tag/v0.5.18)**,
at commit `71de97b264b04dcd514cf904003028aefe9775c8`; its verification rests on the
`b44e248` run, and the v0.5.18 target has not been re-run. The other recipes retain
their recorded `main` revisions below. Use the dependency combination documented
for your CANN version and record the exact SGLang commit and runtime versions.
The historical runtime table is not a v0.5.18 compatibility matrix.

For 235B, prepare the dependencies in the
[v0.5.18 NPU installation guide](https://github.com/sgl-project/sglang/blob/v0.5.18/docs/docs/hardware-platforms/ascend-npus/getting-started/installation.mdx),
then install the pinned source in that environment. Use a fresh checkout:

```bash
git clone --branch v0.5.18 --depth 1 https://github.com/sgl-project/sglang.git sglang-v0.5.18
cd sglang-v0.5.18
test "$(git rev-parse HEAD)" = "71de97b264b04dcd514cf904003028aefe9775c8" && \
  cp python/pyproject_npu.toml python/pyproject.toml && \
  python -m pip install -e 'python[all_npu]'
```

Before using the 235B selector command, confirm the active environment:

```bash
python -c "from importlib.metadata import version; v = version('sglang'); assert v == '0.5.18', f'Expected SGLang 0.5.18, got {v}'; print(v)"
```

The launch flags, `sglang serve`, `sglang.benchmark.server_traffic`, and
`sglang.test.run_eval` were checked against this tag's source. The 235B recipe's
verification rests on the `b44e248` run; the historical results below were measured
at `b44e248` and are not v0.5.18 numbers.

The recorded A3 W8A8 measurements and A2 32B validation use the following environments:

<AscendTable headers={["Component", "A3, 2026-09-12", "A2 32B, 2026-09-22\u201323"]} minWidth={600}>
  <tr><td>SGLang</td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>main</code> at <code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>c389dd086340878934bf96bc209534f1fbb8440c</code></td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>main</code> at <code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>b44e2486824e2fbde9cbcb09adad10bce5593c16</code></td></tr>
  <tr><td>CANN</td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>9.0.0</code></td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>9.0.0</code></td></tr>
  <tr><td>PyTorch / torch-npu</td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>2.10.0+cpu</code> / <code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>2.10.0</code></td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>2.10.0+cpu</code> / <code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>2.10.0</code></td></tr>
  <tr><td>sgl-kernel-npu</td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>2026.9.0</code></td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>2026.9.0</code>, 910B / aarch64 package</td></tr>
  <tr><td>triton-ascend</td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>3.2.1.dev20260530</code></td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>3.2.1.dev20260530</code></td></tr>
  <tr><td>Transformers</td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>5.8.1</code></td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>5.12.1</code></td></tr>
</AscendTable>

The 2026-10-21 A3 8B TP1 GPQA retest used the same versions listed in the A3
column, with Python 3.11.15, `memfabric-hybrid 1.0.8`, and `memfabric-zbal 1.1.1`.
Its accuracy result is separate from the 2026-09-12 performance measurement.

This records the tested platform environment. For a new installation, follow the
linked dependency matrix and record any differences. EAGLE3 sampling at the A3
measured commit requires `sgl_kernel_npu.sample.chain_speculative_sampling_triton`; the
platform's older `2026.5.1` kernel failed on nonzero-temperature requests. The
tested `2026.9.0` kernel provides that function.

The A2 32B environment has four Ascend 910B3 devices and uses `memfabric-hybrid 1.1.4`
and `memfabric-zbal 1.1.2`. Install the CANN 9.0.0 / 910B custom-ops,
ops-transformer, and kernel packages from the [matching official release](https://github.com/sgl-project/sgl-kernel-npu/releases/tag/2026.9.0). The A2
measurements use the selected recipe without additional host tuning; they do
not establish a controlled speedup over the published reference.

Download the main checkpoint before starting the service. For recipes that enable
EAGLE3, also download the matching **EAGLE3 draft**. The following tutorials provide
weight sources and environment setup; select the **A2 / 910B** environment for A2
hardware and the **A3** environment for A3 hardware:

- [Qwen3-8B](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_8b#model-weights)
- [Qwen3-30B-A3B](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_30b_a3b#model-weights)
- [Qwen3-32B](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_32b#model-weights)
- [Qwen3-235B-A22B](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_235b_a22b#model-weights)

For W8A8, use a ModelSlim checkpoint with its quantization metadata. When EAGLE3
is enabled, keep the draft unquantized as specified by the recipe. Original Qwen3, Instruct-2507, and
Thinking-2507 checkpoints require compatible drafts; record both checkpoint
revisions when testing a pair.

The A2 32B assets are pinned to these **ModelScope** repository revisions. Their
complete file manifests were checked against the downloaded sizes and SHA256
digests; these revision identifiers refer to ModelScope, not Hugging Face.

<AscendTable headers={["ModelScope checkpoint", "Revision"]} minWidth={600}>
  <tr><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>vllm-ascend/Qwen3-32B-W8A8</code></td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>9ecdf711a9629fbf2385b17b47359c8a604e39ed</code></td></tr>
  <tr><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>Zjcxy-SmartAI/Eagle3-Qwen3-32B-zh</code></td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>d7272a49b25d36d75f7ec629503fb704f67268db</code></td></tr>
  <tr><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>Qwen/Qwen3-32B</code></td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>d64d397e66908737784bb9172614b88e085b2ad1</code></td></tr>
</AscendTable>

In the NPU container, load the environment scripts supplied by your installation:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
```

The measured A2 environment also loads the custom-operator environments from
the official kernel bundle. With its CANN 9.0.0 installation layout, these are:

```bash
source /usr/local/Ascend/cann-9.0.0/opp/vendors/customize/bin/set_env.bash
source /usr/local/Ascend/cann-9.0.0/opp/vendors/custom_transformer/bin/set_env.bash
```

Use the corresponding installed paths if your container has a different layout.

Use the selector's environment settings to enter the local main path and, if used, draft path,
the HCCL and Gloo interfaces, and the service address. Update the paths when
switching models. These commands run inside an already prepared NPU environment.
For the reference performance comparison, also apply the host tuning described
in the linked best practice on a host where you control those settings.

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config as ascendConfig } from "/src/snippets/configs/Qwen/qwen3-ascend.jsx";
import { benchmarks as ascendBenchmarks } from "/src/snippets/configs/Qwen/qwen3-ascend-benchmarks.jsx";

<Deployment config={ascendConfig} />

#### Recorded Ascend measurements

<Note>
These tables retain the measured revision for each recipe. In particular, the
235B result is historical evidence from `b44e248`, not a v0.5.18 result.
Throughput per NPU device divides total input and output throughput by the number
of logical devices used by that recipe. Reference TPOT values in the table below
come from the existing best practices. The selector shows the verification
status of each recipe. The A3 measurements below cover W8A8 workloads.
</Note>

<AscendTable headers={["Recipe", "Measured SGLang revision", "Mean TTFT (ms)", "Mean TPOT (ms)", "Total throughput per NPU device (tok/s)"]} minWidth={780}>
      {ascendBenchmarks.filter((entry) => entry.speed).map((entry) => (
        <tr key={JSON.stringify(entry.match)}>
          <td>{`${entry.match.hw.toUpperCase()} / Qwen3-${entry.match.variant.toUpperCase()} / ${entry.match.quant.toUpperCase()} / ${entry.match.strategy}`}</td>
          <td>{entry.sglang_version}</td>
          <td>{entry.speed[0].ttft_ms}</td><td>{entry.speed[0].tpot_ms}</td>
          <td>{entry.speed[0].tokens_per_sec_per_gpu}</td>
        </tr>
      ))}
</AscendTable>

<AscendTable headers={["Recipe", "Measured SGLang revision", "Accuracy protocol", "Score"]} minWidth={680}>
      {ascendBenchmarks.map((entry) => (
        <tr key={JSON.stringify(entry.match)}>
          <td>{`${entry.match.hw.toUpperCase()} / Qwen3-${entry.match.variant.toUpperCase()} / ${entry.match.quant.toUpperCase()} / ${entry.match.strategy}`}</td>
          <td>{entry.sglang_version}</td>
          <td>{ascendConfig.accuracyLabels.find(([key]) => entry.accuracy[key] !== undefined)[1]}</td>
          <td>{`${Object.values(entry.accuracy)[0]}%`}</td>
        </tr>
      ))}
</AscendTable>

<Accordion title="Measurement notes by recipe">
  {ascendBenchmarks.map((entry) => (
    <p key={JSON.stringify(entry.match)}>
      <strong>{`${entry.match.hw.toUpperCase()} / Qwen3-${entry.match.variant.toUpperCase()} / ${entry.match.quant.toUpperCase()} / ${entry.match.strategy}`}</strong>
      <br />{entry.notes}
    </p>
  ))}
</Accordion>

#### Verify the selected recipe

Wait for `The server is fired up and ready to roll!`, then use the selector's
request example. The `/generate` request should return HTTP 200 and generated
text containing `Paris`. Check the service logs for errors before continuing.

For accuracy, use the complete evaluation below with the selected checkpoint and
draft, if enabled. For performance, use the matching workload below. Record successful
and failed requests, TTFT, TPOT, and throughput.
See [performance testing](/docs/hardware-platforms/ascend-npus/evaluation/performance_testing)
for the measurement procedure.

#### Ascend accuracy evaluation

The existing Ascend tests evaluate 8B and 32B W8A8 on **GPQA Diamond (198 questions)** and
30B-A3B W8A8 on **AIME 2025 (30 questions)**. Both use zero-shot prompts and
temperature 1.0. Run the full dataset against the running service; a short
request that returns `Paris` only checks that inference works.

<AscendTable headers={["Model", "EVAL_DATASET", "Maximum output tokens", "Client concurrency"]} minWidth={600}>
  <tr><td>Qwen3-8B W8A8</td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>gpqa_diamond</code></td><td>38000</td><td>64</td></tr>
  <tr><td>Qwen3-32B W8A8</td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>gpqa_diamond</code></td><td>38000</td><td>64</td></tr>
  <tr><td>Qwen3-30B-A3B W8A8</td><td><code style={{ whiteSpace: "normal", overflowWrap: "anywhere" }}>aime25</code></td><td>32768</td><td>16</td></tr>
</AscendTable>

The measured 8B and 32B checkpoints have a 40,960-token context limit. In the initial runs, one GPQA
input was reported as 2,829 tokens, so the upstream 40,000-token output budget
caused that request to be rejected before generation. Recheck input lengths for
each model, template, and evaluator; the A3 8B retest below had a maximum of
2,825 input tokens. The initial 32B run scored 139/198 (70.20%), with
197 successful generations and one rejection retained as an incorrect answer.
The recorded A3 8B run similarly scored 121/198 (61.11%), with 197 successful
generations and the same rejected question retained in the denominator.
Use 38,000 output tokens for every question in a separate full run; do not splice
answers from different runs. The separate A2 32B run with this corrected budget
scored **132/198 (66.67%)**, with 198 successful generations, no rejected requests,
and no output-budget stops. Both attempts are retained; the revised budget and
sampling mean the score difference is not a controlled regression comparison.
The separate A3 8B TP1 retest on 2026-10-21 scored **112/198 (56.57%)** at
`c389dd086340878934bf96bc209534f1fbb8440c`, with 198 successful generations,
no empty answers or extraction failures, and no reported output-budget stops.
It used EvalScope 1.11.1, temperature 1.0, a 38,000-token output budget,
configured client concurrency 64, and task seed 42; no per-request generation
seed was supplied. This corrected-budget protocol differs from the upstream
40,000-token protocol. The historical 121/198 result remains separate; neither
run is spliced or averaged into the other.

Install the evaluation tool in a separate environment. Set `EVAL_DATASET` and
`EVAL_MAX_TOKENS` from the table and update `SERVICE_URL` if you changed the selector's host or port.
The script queries `/v1/models` for the served model name.

```bash
python -m venv .venv-evalscope
.venv-evalscope/bin/pip install evalscope==1.11.1
export SERVICE_URL=http://127.0.0.1:6688
export EVAL_DATASET=gpqa_diamond
export EVAL_MAX_TOKENS=38000 # Use 32768 for AIME 2025.
export NO_PROXY=127.0.0.1,localhost
.venv-evalscope/bin/python - <<'PY'
import json
import os
from datetime import datetime, timezone
from urllib.request import urlopen

from evalscope import TaskConfig, run_task

dataset = os.environ["EVAL_DATASET"]
settings = {
    "gpqa_diamond": {"limit": 198, "batch": 64},
    "aime25": {"limit": 30, "batch": 16},
}[dataset]
base_url = os.environ["SERVICE_URL"].rstrip("/")
with urlopen(base_url + "/v1/models", timeout=30) as response:
    model = json.load(response)["data"][0]["id"]
run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
run_task(task_cfg=TaskConfig(
    model=model,
    api_url=base_url + "/v1/chat/completions",
    api_key="EMPTY",
    eval_type="openai_api",
    datasets=[dataset],
    dataset_args={dataset: {"few_shot_num": 0}},
    eval_batch_size=settings["batch"],
    generation_config={"max_tokens": int(os.environ["EVAL_MAX_TOKENS"]), "temperature": 1.0},
    limit=settings["limit"],
    seed=42,
    timeout=60000,
    stream=True,
    work_dir=f"qwen3-ascend-eval/{dataset}-{run_id}",
))
PY
```

The 8B low-latency recipe uses TP2 and different EAGLE3 settings; it was
evaluated separately with GSM8K. Use the following protocol for that recipe
and the A2 32B BF16 recipe. It uses the upstream
NPU GSM8K completion protocol at temperature 0, with five examples and a
512-token output budget. It scores all 1,314 remaining questions after the
scorer excludes the five examples from the 1,319-row dataset.

```bash
python -m sglang.test.run_eval \
  --base-url http://127.0.0.1:6688 \
  --eval-name gsm8k --api completion \
  --num-examples 1314 --num-shots 5 \
  --num-threads 1 --max-tokens 512 --temperature 0 \
  --repeat 1
```

For A2 32B BF16, use `--num-threads 8`; the A3 8B low-latency measurement uses 1.
To use an existing dataset file, add `--gsm8k-data-path /path/to/test.jsonl`.
The A2 BF16 run scored **1139/1314 (86.68%)** with all requests successful;
178 responses reached the output budget and remain included in the score.
GSM8K and GPQA measure different capabilities; report the dataset, prompt format,
and question count with each score.

The **historical** A2 235B W8A8 run on 2026-10-25 scored **192/200 (96.0%)** on GSM8K,
using five demonstrations (rows 0–4) and the following 200 test rows (5–204).
It used plain `Question:`/`Answer:` completion prompts, a 512-token output budget,
temperature 0, top-p 1, and 128 client threads with at most eight server requests.
All 200 responses finished with `stop`, with no recorded API errors or missing
responses. This is a 200-question result, not a full GSM8K test-set result.
The run used eight A2 910B3 devices, TP8, SGLang commit
`b44e2486824e2fbde9cbcb09adad10bce5593c16`, and model revision
`aa1470b37a666db251ef9bbc76256fa611a1d87c` of
`vllm-ascend/Qwen3-235B-A22B-W8A8` on ModelScope; all 66 model files passed SHA256 checks.
This historical result was measured at `b44e248`, not on v0.5.18, so it is not
the accuracy record for the verified v0.5.18 recipe. To record a v0.5.18
number, use the v0.5.18 environment and TP8 recipe above, then run this same
subset protocol against the running service. Record the new result separately:

```bash
python -m sglang.test.run_eval \
  --base-url http://127.0.0.1:6688 \
  --model /models/Qwen3-235B-A22B-W8A8 \
  --eval-name gsm8k --api completion \
  --num-examples 200 --num-shots 5 --num-threads 128 \
  --max-tokens 512 --temperature 0 --repeat 1 \
  --gsm8k-data-path /datasets/gsm8k-test.jsonl
```

Replace the model path with the identifier returned by `/v1/models`. The raw
GSM8K test file SHA256 was
`3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`.
The 235B performance attempt used 32 requests at concurrency 8 and a separate
warmup. It exited with timeout code 124 after 900 seconds, without final metrics;
no throughput or latency result is reported from that attempt. No v0.5.18
accuracy or performance number is published from that historical run.

Record the report's score and evaluated question count, request failures, model
and draft revisions, dataset revision, SGLang commit, and dependency versions.
Keep every attempt's report. Compare against a baseline with the same checkpoint
pair and evaluation settings; changing a model or generation budget changes the
comparison. Validate each recipe on its listed device count. See the [accuracy evaluation guide](/docs/hardware-platforms/ascend-npus/evaluation/accuracy_evaluation)
for other datasets and evaluation methods.

#### Ascend reference workloads

Linked rows use the workloads from the Ascend best practices. The other A2 rows
define task-specific workloads, without a reference latency target. The 32B BF16
workload is measured; the historical 235B workload at `b44e248` timed out after
900 seconds, and no v0.5.18 performance number is published. ISL and OSL are input and output token counts
per request.

<AscendTable headers={["Hardware", "Model / quantization", "Workload", "ISL", "OSL", "Concurrency", "Requests", "Reference TPOT"]} minWidth={1000}>
  <tr><td>A3</td><td>Qwen3-8B / W8A8</td><td><a href="/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_8b#qwen3-8b-w8a8-1p-in3k5-out1k5-5ms">Low latency</a></td><td>3500</td><td>1500</td><td>1</td><td>4</td><td>5 ms</td></tr>
  <tr><td>A3</td><td>Qwen3-8B / W8A8</td><td><a href="/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_8b#qwen3-8b-w8a8-1p-in3k5-out1k5-37ms">High throughput</a></td><td>3500</td><td>1500</td><td>64</td><td>256</td><td>37 ms</td></tr>
  <tr><td>A3</td><td>Qwen3-30B-A3B / W8A8</td><td><a href="/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_30b_a3b#qwen3-30b-a3b-w8a8-1p-in3k5-out1k5-10ms">Low latency</a></td><td>3500</td><td>1500</td><td>1</td><td>1</td><td>10 ms</td></tr>
  <tr><td>A3</td><td>Qwen3-30B-A3B / W8A8</td><td><a href="/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_30b_a3b#qwen3-30b-a3b-w8a8-1p-in3k5-out1k5-50ms">High throughput</a></td><td>3500</td><td>1500</td><td>160</td><td>640</td><td>50 ms</td></tr>
  <tr><td>A2</td><td>Qwen3-32B / BF16</td><td>Low latency</td><td>18000</td><td>4000</td><td>1</td><td>4</td><td>No reference target</td></tr>
  <tr><td>A2</td><td>Qwen3-32B / W8A8</td><td><a href="/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_32b#qwen3-32b-w8a8-2p-in3k5-out1k5-55ms-a2-series">High throughput</a></td><td>3584</td><td>1536</td><td>100</td><td>400</td><td>55 ms (source)</td></tr>
  <tr><td>A2</td><td>Qwen3-235B-A22B / W8A8</td><td>Verified (b44e248)</td><td>3500</td><td>1500</td><td>8</td><td>32</td><td>No published performance number</td></tr>
</AscendTable>

The A2 32B reference's card-count inconsistency prevents treating its published
55 ms as a matched-hardware baseline until the source topology is clarified.
Record A2 results separately from A3, and compare performance only when the
hardware, checkpoint pair, runtime, and workload match.

For example, run the 8B low-latency workload on current main as follows. Set
`MODEL_PATH` to the checkpoint used by the running service. For another row,
replace the four workload arguments with that row's values. For 235B, use the
pinned v0.5.18 environment; that release also provides `sglang.benchmark.server_traffic`.

```bash
MODEL_PATH=/models/main-checkpoint
python -m sglang.benchmark.server_traffic \
  --backend sglang \
  --host 127.0.0.1 --port 6688 \
  --model "$MODEL_PATH" \
  --dataset-name random \
  --random-input-len 3500 \
  --random-output-len 1500 \
  --max-concurrency 1 \
  --num-prompts 4 \
  --random-range-ratio 1 \
  --seed 1 \
  --flush-cache \
  --output-details \
  --output-file qwen3-ascend-results.jsonl
```

The `random` dataset uses ShareGPT prompts that are repeated or truncated to the
requested length. It can download the corpus on the first run; pass
`--dataset-path /path/to/ShareGPT_V3_unfiltered_cleaned_split.json` to use a local
copy. A different corpus can change EAGLE3 acceptance and latency. Current main
uses `sglang.benchmark.server_traffic` and does not accept the older reference's
`--max-attempts` option. Keep every run's output when repeating a measurement.

## 4. Model Invocation

### 4.1 Basic Usage

For basic API usage and request examples, please refer to:

- [SGLang Basic Usage Guide](../../../docs/basic_usage/send_request)
- [SGLang OpenAI Vision API Guide](../../../docs/basic_usage/openai_api_vision)

### 4.2 Advanced Usage

#### 4.2.1 Reasoning Parser

Qwen3-235B-A22B supports reasoning mode. Enable the reasoning parser during deployment to separate the thinking and content sections:

```shell Command
python -m sglang.launch_server \
  --model Qwen/Qwen3-235B-A22B-Thinking-2507 \
  --reasoning-parser qwen3 \
  --tp 8 \
  --host 0.0.0.0 \
  --port 8000
```

**Streaming with Thinking Process:**

```python Example
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY"
)

# Enable streaming to see the thinking process in real-time
response = client.chat.completions.create(
    model="Qwen/Qwen3-235B-A22B-Thinking-2507",
    messages=[
        {"role": "user", "content": "Solve this problem step by step: What is 15% of 240?"}
    ],
    temperature=0.7,
    max_tokens=2048,
    stream=True
)

# Process the stream
has_thinking = False
has_answer = False
thinking_started = False

for chunk in response:
    if chunk.choices and len(chunk.choices) > 0:
        delta = chunk.choices[0].delta

        # Print thinking process
        if hasattr(delta, 'reasoning_content') and delta.reasoning_content:
            if not thinking_started:
                print("=============== Thinking =================", flush=True)
                thinking_started = True
            has_thinking = True
            print(delta.reasoning_content, end="", flush=True)

        # Print answer content
        if delta.content:
            # Close thinking section and add content header
            if has_thinking and not has_answer:
                print("\n=============== Content =================", flush=True)
                has_answer = True
            print(delta.content, end="", flush=True)

print()
```

**Output Example:**

```text Output
=============== Thinking =================

Okay, so I need to figure out what 15% of 240 is. Hmm, percentages can sometimes trip me up, but I think I remember some basics. Let me start by recalling that "percent" means "per hundred," so 15% is the same as 15 per 100, or 15/100. So, maybe I can convert 15% into a decimal first? Yeah, I think that's a common method.
...
So conclusion: The answer is 36.

=============== Content =================


To determine what 15% of 240 is, we can follow a systematic approach that involves converting the percentage to a decimal and then performing multiplication. Here's a step-by-step breakdown of the solution:

....

### Final Answer:

$$
\boxed{36}
$$

Thus, 15% of 240 is **36**.
```

**Note:** The reasoning parser captures the model's step-by-step thinking process, allowing you to see how the model arrives at its conclusions.

#### 4.2.3 Tool Calling

Qwen3 supports tool calling capabilities. Enable the tool call parser:

```shell Command
python -m sglang.launch_server \
  --model Qwen/Qwen3-235B-A22B-Thinking-2507 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen \
  --tp 8 \
  --host 0.0.0.0 \
  --port 8000
```

**Python Example (with Thinking Process):**

```python Example
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY"
)

# Define available tools
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city name"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit"
                    }
                },
                "required": ["location"]
            }
        }
    }
]

# Make request with streaming to see thinking process
response = client.chat.completions.create(
    model="Qwen/Qwen3-235B-A22B-Thinking-2507",
    messages=[
        {"role": "user", "content": "What's the weather in Beijing?"}
    ],
    tools=tools,
    temperature=0.7,
    stream=True
)

# Process streaming response
thinking_started = False
has_thinking = False
tool_calls_accumulator = {}

for chunk in response:
    if chunk.choices and len(chunk.choices) > 0:
        delta = chunk.choices[0].delta

        # Print thinking process
        if hasattr(delta, 'reasoning_content') and delta.reasoning_content:
            if not thinking_started:
                print("=============== Thinking =================", flush=True)
                thinking_started = True
            has_thinking = True
            print(delta.reasoning_content, end="", flush=True)

        # Accumulate tool calls
        if hasattr(delta, 'tool_calls') and delta.tool_calls:
            # Close thinking section if needed
            if has_thinking and thinking_started:
                print("\n=============== Content =================\n", flush=True)
                thinking_started = False

            for tool_call in delta.tool_calls:
                index = tool_call.index
                if index not in tool_calls_accumulator:
                    tool_calls_accumulator[index] = {
                        'name': None,
                        'arguments': ''
                    }

                if tool_call.function:
                    if tool_call.function.name:
                        tool_calls_accumulator[index]['name'] = tool_call.function.name
                    if tool_call.function.arguments:
                        tool_calls_accumulator[index]['arguments'] += tool_call.function.arguments

        # Print content
        if delta.content:
            print(delta.content, end="", flush=True)

# Print accumulated tool calls
for index, tool_call in sorted(tool_calls_accumulator.items()):
    print(f"🔧 Tool Call: {tool_call['name']}")
    print(f"   Arguments: {tool_call['arguments']}")

print()
```

**Output Example:**

```text Output
=============== Thinking =================

Okay, the user is asking for the weather in Beijing. Let me check the tools available. There's a function called get_weather that takes location and unit parameters. The location is required, so I need to specify Beijing as the location. The unit is optional and can be either celsius or fahrenheit. Since the user didn't specify the unit, maybe I should default to a common one. In China, they usually use celsius, so I'll set unit to celsius. I'll call the get_weather function with location: Beijing and unit: celsius. That should get the current weather for them.



=============== Content =================

🔧 Tool Call: get_weather
   Arguments: {"location": "Beijing", "unit": "celsius"}
```

**Note:**

- The reasoning parser shows how the model decides to use a tool
- Tool calls are clearly marked with the function name and arguments
- You can then execute the function and send the result back to continue the conversation

**Handling Tool Call Results:**

```python Example
# After getting the tool call, execute the function
def get_weather(location, unit="celsius"):
    # Your actual weather API call here
    return f"The weather in {location} is 22°{unit[0].upper()} and sunny."

# Send tool result back to the model
messages = [
    {"role": "user", "content": "What's the weather in Beijing?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "call_123",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"location": "Beijing", "unit": "celsius"}'
            }
        }]
    },
    {
        "role": "tool",
        "tool_call_id": "call_123",
        "content": get_weather("Beijing", "celsius")
    }
]

final_response = client.chat.completions.create(
    model="Qwen/Qwen3-235B-A22B-Thinking-2507",
    messages=messages,
    temperature=0.7
)

print(final_response.choices[0].message.content)
# Output: "The current weather in Beijing is **22°C** and **sunny**. A perfect day to enjoy outdoor activities! 🌞"
```

## 5. Benchmark

### 5.1 Speed Benchmark

**Test Environment:**

- Hardware: NVIDIA B200 GPU (8x)
- Model: Qwen3-235B-A22B-Instruct-2507
- Tensor Parallelism: 8
- sglang version: 0.5.6

We use SGLang's built-in benchmarking tool to conduct performance evaluation on the [ShareGPT_Vicuna_unfiltered](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered) dataset. This dataset contains real conversation data and can better reflect performance in actual use scenarios.

#### 5.1.1 Standard Scenario Benchmark

- Model Deployment Command:

```shell Command
python -m sglang.launch_server \
  --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --tp 8
```

##### 5.1.1.1 Low Concurrency

- Benchmark Command:

```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --dataset-name random \
  --random-input-len 1000 \
  --random-output-len 1000 \
  --num-prompts 10 \
  --max-concurrency 1
```

- Test Results:

```text Output
============ Serving Benchmark Result ============
Backend:                                 sglang
Traffic request rate:                    inf
Max request concurrency:                 1
Successful requests:                     10
Benchmark duration (s):                  43.56
Total input tokens:                      6101
Total input text tokens:                 6101
Total input vision tokens:               0
Total generated tokens:                  4210
Total generated tokens (retokenized):    4206
Request throughput (req/s):              0.23
Input token throughput (tok/s):          140.07
Output token throughput (tok/s):         96.65
Peak output token throughput (tok/s):    100.00
Peak concurrent requests:                2
Total token throughput (tok/s):          236.72
Concurrency:                             1.00
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   4353.63
Median E2E Latency (ms):                 3475.79
---------------Time to First Token----------------
Mean TTFT (ms):                          99.03
Median TTFT (ms):                        92.18
P99 TTFT (ms):                           166.05
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          10.12
Median TPOT (ms):                        10.12
P99 TPOT (ms):                           10.15
---------------Inter-Token Latency----------------
Mean ITL (ms):                           10.13
Median ITL (ms):                         10.12
P95 ITL (ms):                            10.49
P99 ITL (ms):                            10.70
Max ITL (ms):                            13.45
==================================================
```

##### 5.1.1.2 Medium Concurrency

- Benchmark Command:

```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --dataset-name random \
  --random-input-len 1000 \
  --random-output-len 1000 \
  --num-prompts 80 \
  --max-concurrency 16
```

- Test Results:

```text Output
============ Serving Benchmark Result ============
Backend:                                 sglang
Traffic request rate:                    inf
Max request concurrency:                 16
Successful requests:                     80
Benchmark duration (s):                  48.95
Total input tokens:                      39668
Total input text tokens:                 39668
Total input vision tokens:               0
Total generated tokens:                  40725
Total generated tokens (retokenized):    40716
Request throughput (req/s):              1.63
Input token throughput (tok/s):          810.44
Output token throughput (tok/s):         832.04
Peak output token throughput (tok/s):    1151.00
Peak concurrent requests:                21
Total token throughput (tok/s):          1642.48
Concurrency:                             13.61
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   8326.72
Median E2E Latency (ms):                 8827.86
---------------Time to First Token----------------
Mean TTFT (ms):                          215.70
Median TTFT (ms):                        88.82
P99 TTFT (ms):                           727.08
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          16.36
Median TPOT (ms):                        16.12
P99 TPOT (ms):                           24.09
---------------Inter-Token Latency----------------
Mean ITL (ms):                           15.96
Median ITL (ms):                         14.52
P95 ITL (ms):                            16.04
P99 ITL (ms):                            67.69
Max ITL (ms):                            457.52
==================================================
```

##### 5.1.1.3 High Concurrency

- Benchmark Command:

```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --dataset-name random \
  --random-input-len 1000 \
  --random-output-len 1000 \
  --num-prompts 500 \
  --max-concurrency 100
```

- Test Results:

```text Output
============ Serving Benchmark Result ============
Backend:                                 sglang
Traffic request rate:                    inf
Max request concurrency:                 100
Successful requests:                     500
Benchmark duration (s):                  92.07
Total input tokens:                      249831
Total input text tokens:                 249831
Total input vision tokens:               0
Total generated tokens:                  252162
Total generated tokens (retokenized):    251124
Request throughput (req/s):              5.43
Input token throughput (tok/s):          2713.46
Output token throughput (tok/s):         2738.78
Peak output token throughput (tok/s):    4400.00
Peak concurrent requests:                110
Total token throughput (tok/s):          5452.24
Concurrency:                             90.50
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   16665.09
Median E2E Latency (ms):                 16060.10
---------------Time to First Token----------------
Mean TTFT (ms):                          260.55
Median TTFT (ms):                        122.68
P99 TTFT (ms):                           863.11
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          32.94
Median TPOT (ms):                        34.04
P99 TPOT (ms):                           41.19
---------------Inter-Token Latency----------------
Mean ITL (ms):                           32.59
Median ITL (ms):                         23.54
P95 ITL (ms):                            69.79
P99 ITL (ms):                            119.09
Max ITL (ms):                            577.70
==================================================
```

#### 5.1.2 Reasoning Scenario Benchmark

- Model Deployment Command:

```shell Command
python -m sglang.launch_server \
  --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --tp 8
```

##### 5.1.2.1 Low Concurrency

- Benchmark Command:

```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --dataset-name random \
  --random-input-len 1000 \
  --random-output-len 8000 \
  --num-prompts 10 \
  --max-concurrency 1
```

- Test Results:

```text Output
============ Serving Benchmark Result ============
Backend:                                 sglang
Traffic request rate:                    inf
Max request concurrency:                 1
Successful requests:                     10
Benchmark duration (s):                  457.45
Total input tokens:                      6101
Total input text tokens:                 6101
Total input vision tokens:               0
Total generated tokens:                  44452
Total generated tokens (retokenized):    44059
Request throughput (req/s):              0.02
Input token throughput (tok/s):          13.34
Output token throughput (tok/s):         97.17
Peak output token throughput (tok/s):    100.00
Peak concurrent requests:                2
Total token throughput (tok/s):          110.51
Concurrency:                             1.00
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   45742.42
Median E2E Latency (ms):                 49266.87
---------------Time to First Token----------------
Mean TTFT (ms):                          110.60
Median TTFT (ms):                        109.36
P99 TTFT (ms):                           167.43
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          10.23
Median TPOT (ms):                        10.24
P99 TPOT (ms):                           10.32
---------------Inter-Token Latency----------------
Mean ITL (ms):                           10.27
Median ITL (ms):                         10.26
P95 ITL (ms):                            10.71
P99 ITL (ms):                            10.97
Max ITL (ms):                            15.79
==================================================
```

##### 5.1.2.2 Medium Concurrency

- Benchmark Command:

```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --dataset-name random \
  --random-input-len 1000 \
  --random-output-len 8000 \
  --num-prompts 80 \
  --max-concurrency 16
```

- Test Results:

```text Output
============ Serving Benchmark Result ============
Backend:                                 sglang
Traffic request rate:                    inf
Max request concurrency:                 16
Successful requests:                     80
Benchmark duration (s):                  340.17
Total input tokens:                      39668
Total input text tokens:                 39668
Total input vision tokens:               0
Total generated tokens:                  318226
Total generated tokens (retokenized):    318104
Request throughput (req/s):              0.24
Input token throughput (tok/s):          116.61
Output token throughput (tok/s):         935.49
Peak output token throughput (tok/s):    1120.00
Peak concurrent requests:                19
Total token throughput (tok/s):          1052.10
Concurrency:                             13.85
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   58885.30
Median E2E Latency (ms):                 59238.70
---------------Time to First Token----------------
Mean TTFT (ms):                          169.71
Median TTFT (ms):                        101.61
P99 TTFT (ms):                           455.71
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          14.82
Median TPOT (ms):                        14.91
P99 TPOT (ms):                           15.20
---------------Inter-Token Latency----------------
Mean ITL (ms):                           14.76
Median ITL (ms):                         14.63
P95 ITL (ms):                            15.46
P99 ITL (ms):                            16.62
Max ITL (ms):                            104.94
==================================================
```

##### 5.1.2.3 High Concurrency

- Benchmark Command:

```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --dataset-name random \
  --random-input-len 1000 \
  --random-output-len 8000 \
  --num-prompts 320 \
  --max-concurrency 64
```

- Test Results:

```text Output
============ Serving Benchmark Result ============
Backend:                                 sglang
Traffic request rate:                    inf
Max request concurrency:                 64
Successful requests:                     320
Benchmark duration (s):                  544.83
Total input tokens:                      158939
Total input text tokens:                 158939
Total input vision tokens:               0
Total generated tokens:                  1300705
Total generated tokens (retokenized):    1293015
Request throughput (req/s):              0.59
Input token throughput (tok/s):          291.72
Output token throughput (tok/s):         2387.34
Peak output token throughput (tok/s):    3008.00
Peak concurrent requests:                68
Total token throughput (tok/s):          2679.06
Concurrency:                             56.35
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   95937.70
Median E2E Latency (ms):                 99362.32
---------------Time to First Token----------------
Mean TTFT (ms):                          265.03
Median TTFT (ms):                        129.11
P99 TTFT (ms):                           823.85
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          23.66
Median TPOT (ms):                        24.07
P99 TPOT (ms):                           24.97
---------------Inter-Token Latency----------------
Mean ITL (ms):                           23.54
Median ITL (ms):                         23.07
P95 ITL (ms):                            25.92
P99 ITL (ms):                            63.87
Max ITL (ms):                            408.30
==================================================
```

#### 5.1.3 Summarization Scenario Benchmark

##### 5.1.3.1 Low Concurrency

- Benchmark Command:

```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --dataset-name random \
  --random-input-len 8000 \
  --random-output-len 1000 \
  --num-prompts 10 \
  --max-concurrency 1
```

- Test Results:

```text Output
============ Serving Benchmark Result ============
Backend:                                 sglang
Traffic request rate:                    inf
Max request concurrency:                 1
Successful requests:                     10
Benchmark duration (s):                  44.82
Total input tokens:                      41941
Total input text tokens:                 41941
Total input vision tokens:               0
Total generated tokens:                  4210
Total generated tokens (retokenized):    4210
Request throughput (req/s):              0.22
Input token throughput (tok/s):          935.86
Output token throughput (tok/s):         93.94
Peak output token throughput (tok/s):    99.00
Peak concurrent requests:                2
Total token throughput (tok/s):          1029.80
Concurrency:                             1.00
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   4479.60
Median E2E Latency (ms):                 3622.99
---------------Time to First Token----------------
Mean TTFT (ms):                          139.90
Median TTFT (ms):                        114.85
P99 TTFT (ms):                           225.17
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          10.31
Median TPOT (ms):                        10.33
P99 TPOT (ms):                           10.51
---------------Inter-Token Latency----------------
Mean ITL (ms):                           10.33
Median ITL (ms):                         10.33
P95 ITL (ms):                            10.73
P99 ITL (ms):                            10.93
Max ITL (ms):                            14.48
==================================================
```

##### 5.1.3.2 Medium Concurrency

- Benchmark Command:

```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --dataset-name random \
  --random-input-len 8000 \
  --random-output-len 1000 \
  --num-prompts 80 \
  --max-concurrency 16
```

- Test Results:

```text Output
============ Serving Benchmark Result ============
Backend:                                 sglang
Traffic request rate:                    inf
Max request concurrency:                 16
Successful requests:                     80
Benchmark duration (s):                  50.68
Total input tokens:                      300020
Total input text tokens:                 300020
Total input vision tokens:               0
Total generated tokens:                  41589
Total generated tokens (retokenized):    41578
Request throughput (req/s):              1.58
Input token throughput (tok/s):          5920.41
Output token throughput (tok/s):         820.69
Peak output token throughput (tok/s):    1200.00
Peak concurrent requests:                20
Total token throughput (tok/s):          6741.10
Concurrency:                             13.90
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   8805.54
Median E2E Latency (ms):                 9368.79
---------------Time to First Token----------------
Mean TTFT (ms):                          284.29
Median TTFT (ms):                        168.48
P99 TTFT (ms):                           1027.21
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          16.81
Median TPOT (ms):                        16.66
P99 TPOT (ms):                           27.18
---------------Inter-Token Latency----------------
Mean ITL (ms):                           16.42
Median ITL (ms):                         13.68
P95 ITL (ms):                            17.23
P99 ITL (ms):                            90.75
Max ITL (ms):                            574.64
==================================================
```

##### 5.1.3.3 High Concurrency

- Benchmark Command:

```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --dataset-name random \
  --random-input-len 8000 \
  --random-output-len 1000 \
  --num-prompts 320 \
  --max-concurrency 64
```

- Test Results:

```text Output
============ Serving Benchmark Result ============
Backend:                                 sglang
Traffic request rate:                    inf
Max request concurrency:                 64
Successful requests:                     320
Benchmark duration (s):                  94.77
Total input tokens:                      1273893
Total input text tokens:                 1273893
Total input vision tokens:               0
Total generated tokens:                  169680
Total generated tokens (retokenized):    169640
Request throughput (req/s):              3.38
Input token throughput (tok/s):          13441.86
Output token throughput (tok/s):         1790.43
Peak output token throughput (tok/s):    2687.00
Peak concurrent requests:                70
Total token throughput (tok/s):          15232.28
Concurrency:                             58.63
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   17364.14
Median E2E Latency (ms):                 17495.95
---------------Time to First Token----------------
Mean TTFT (ms):                          238.22
Median TTFT (ms):                        203.27
P99 TTFT (ms):                           510.48
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          32.50
Median TPOT (ms):                        34.27
P99 TPOT (ms):                           40.59
---------------Inter-Token Latency----------------
Mean ITL (ms):                           32.36
Median ITL (ms):                         22.50
P95 ITL (ms):                            97.81
P99 ITL (ms):                            151.55
Max ITL (ms):                            352.79
==================================================
```

### 5.2 Accuracy Benchmark

#### 5.2.1 GSM8K Benchmark

- **Benchmark Command:**

```shell Command
sgl-eval run gsm8k \
  --base-url http://127.0.0.1:30000/v1 \
  --num-examples 200
```

The command above uses sgl-eval. Historical scores from other harnesses are not directly comparable; rerun this command for a matching result.

- **Results**:

  - Qwen/Qwen3-235B-A22B-Instruct-2507
    ```text Output
    Accuracy: 0.945
    Invalid: 0.000
    Latency: 11.980 s
    Output throughput: 2358.105 token/s
    ```
