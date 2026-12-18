---
title: MiniMax-M2.5
description: "Deploy MiniMax-M2.5 with SGLang on NVIDIA, AMD, or Ascend A2, with an Ascend A3 reference configuration."
metatags:
    description: "Deploy MiniMax-M2.5 with SGLang - community contribution guide for MiniMax M2.5 model deployment."
modalities: [text]
capabilities: [moe, reasoning, tool-calling]
---

<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-modality?tag=reasoning">Reasoning</a><a href="/cookbook/browse/by-modality?tag=tool-calling">Tool Calling</a></div>

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config } from "/src/snippets/configs/MiniMaxAI/minimax-m25.jsx";

## 1. Model Introduction

[MiniMax-M2.5](https://huggingface.co/MiniMaxAI/MiniMax-M2.5) is a powerful language model developed by MiniMax, built for real-world productivity with state-of-the-art performance across coding, reasoning, agentic tasks, and tool use.

As the latest iteration in the MiniMax model series, MiniMax-M2.5 achieves comprehensive enhancements across multiple domains. Details are as follows:

- **Superior coding performance**: Achieves 79.7 on Droid and 76.1 on OpenCode, surpassing Opus 4.6 (78.9 and 75.9 respectively). Strong results on SWE-bench Verified, SWE-bench Multilingual, SWE-bench-pro, and Multi-SWE-bench.
- **Advanced reasoning**: Demonstrates strong performance on AIME25 and other reasoning benchmarks, with robust tool use during inference.
- **More capable agents**: Excels in agentic tasks including web browsing (BrowseComp, Wide Search), information retrieval (RISE), and complex tool use scenarios (Terminal Bench 2, MEWC, Finance Modeling).
- **Real-world productivity**: Designed for production-grade workloads with strong performance on practical coding, data analysis, and multi-step reasoning tasks.

For more details, please refer to the [official MiniMax-M2.5 announcement](https://www.minimax.io/news/minimax-m25).

## 2. SGLang Installation

SGLang offers multiple installation methods. You can choose the most suitable installation method based on your hardware platform and requirements.

Please refer to the [official SGLang installation guide](/docs/get-started/install) for installation instructions.

**For AMD MI300X/MI325X/MI355X GPUs:**

```bash Command
# Docker (AMD MI300X/MI325X)
docker pull lmsysorg/sglang:v0.5.9-rocm720-mi30x

# Docker (AMD MI355X)
docker pull lmsysorg/sglang:v0.5.9-rocm720-mi35x
```

### Ascend A2 prerequisites (verified)

Select **Ascend A2** for the tested **8 × Ascend 910B4, 32 GiB HBM per device** configuration. It loads the W8A8 main model with TP=8 and serves one request at a time, without a draft model. The final run passed six simple chat checks and six synthetic generation probes, including 3500 input tokens plus 128 output tokens; see [the validation record](#5-4-ascend-a2-smoke-validation) for the runtime versions and test limits.

1. Prepare a compatible Ascend NPU runtime using the [NPU installation guide](/docs/hardware-platforms/ascend-npus/getting-started/installation). The tested runtime was SGLang `0.5.14.dev172+gf308abc05`, TorchNPU 2.10.0, and sgl-kernel-npu 2026.5.1. Follow-up inspection recorded CANN 9.0.0 and driver 25.5.2. An image digest was not captured; the A3 image below was not validated for this A2 run.
2. Run `npu-smi info` inside the container and confirm all eight 910B4 devices are visible and healthy. Reserve space for the approximately 230.82 GB main weights, download cache, and runtime.
3. Download the complete main model repository, including tokenizer and configuration files:

```bash Command
python -m pip install modelscope
modelscope download --model Eco-Tech/MiniMax-M2.5-w8a8-QuaRot \
  --local_dir /models/MiniMax-M2.5-w8a8-QuaRot
```

Enter absolute paths inside your container in the selector. Both directories default to the complete model directory. If you keep tokenizer files separately, use files from the same model revision and set **Tokenizer Directory** accordingly. The original experiment used separate metadata and weights directories, as recorded in section 5.4.

### Ascend A3 prerequisites (verified recipe)

The A3 selector provides **one Ascend A3 node with 8 cards / 16 NPU dies**, running prefill and decode together (PD co-located). It uses W8A8 weights and EAGLE3 speculative decoding. Each A3 card contains two dies; a cloud allocation labelled "1 NPU" is not a full node. The [minimum recommended W8A8 configuration](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/minimax_m2_5#model-weights) is 4 cards / 8 dies with 64 GB per die, while this preset requires all 16 dies.

<Note>
This recipe is based on the upstream Ascend best practice and is verified on A3 hardware. The reference accuracy and performance values below are upstream measurements, not measurements of this exact preset. The A2 selector is a separate low-concurrency configuration.
</Note>

1. Set up the Ascend runtime using the [MiniMax-M2.5 installation instructions](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/minimax_m2_5#installation). Use the validated `cann9.2.0-a3-B060` build: `swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B060`. Map `/dev/davinci0` through `/dev/davinci15` and mount your model directory into the container, for example `-v /path/to/models:/models`.
2. Check device health and allocation with `npu-smi info` inside the container. Confirm that all 16 dies are visible. For source builds, follow [installation with NPU support](/docs/hardware-platforms/ascend-npus/getting-started/installation), keep the CANN, TorchNPU, and kernel versions compatible, and record the SGLang commit you install.
3. Reserve space for the **230.82 GB** main weights, the draft model, download cache, and at least **30 GB** for the container image. Download both models below, or reuse complete copies from shared storage.

| Role | Model | Directory inside the container |
| --- | --- | --- |
| W8A8 main model | [Eco-Tech/MiniMax-M2.5-w8a8-QuaRot](https://www.modelscope.cn/models/Eco-Tech/MiniMax-M2.5-w8a8-QuaRot) | `/models/MiniMax-M2.5-w8a8-QuaRot` |
| EAGLE3 draft model | [sgl-npu/MiniMax-M2.5-eagel-model-0318](https://www.modelscope.cn/models/sgl-npu/MiniMax-M2.5-eagel-model-0318) | `/models/MiniMax-M2.5-eagel-model-0318` |

The draft repository identifier contains `eagel`; use that exact spelling. Keep its `custom_eagle3` Python package alongside the draft weights. The generated command adds this directory to `PYTHONPATH` and sets `SGLANG_EXTERNAL_MODEL_PACKAGE=custom_eagle3`.

You can download the weights with the [ModelScope CLI](https://github.com/modelscope/modelscope/blob/master/docs/source/command.md#download):

```bash Command
python3 -m pip install modelscope
modelscope download --model Eco-Tech/MiniMax-M2.5-w8a8-QuaRot \
  --local_dir /models/MiniMax-M2.5-w8a8-QuaRot
modelscope download --model sgl-npu/MiniMax-M2.5-eagel-model-0318 \
  --local_dir /models/MiniMax-M2.5-eagel-model-0318
```

Before launching, run `ip -brief address` and select an interface available inside the container for both HCCL and Gloo. The selector defaults to `lo` for this single-node setup.

For comparable performance, use the host settings from the [selected 8-card reference](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/minimax_m2_5#minimax-m2-5-w8a8-8cards-in3k5-out1k5-50ms). These affect the whole host; apply them on the dedicated benchmark server before running the generated command:

```bash Command
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000
```

## 3. Model Deployment

This section provides deployment configurations optimized for different hardware platforms and use cases.

### 3.1 Basic Configuration

**Interactive Command Generator**: Select your hardware to generate the deployment command. For **Ascend A2**, complete the A2 prerequisites, expand **Deployment paths**, and enter the model and tokenizer directories; the command reproduces the tested single-request settings on port 31216. For **Ascend A3**, complete its separate prerequisites, expand **Deployment paths and network**, enter both model directories as absolute paths inside the container, and set the HCCL / Gloo interface. The A3 preset uses 3,500 input and 1,500 output tokens as its reference workload.

<Deployment config={config} />

### 3.2 Configuration Tips

**GPU parameters:** The following recommendations apply to the NVIDIA and AMD recipes. The Ascend presets use the separate settings described below.

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "33.3%"}} />
    <col style={{width: "33.3%"}} />
    <col style={{width: "33.3%"}} />
  </colgroup>
  <thead>
    <tr style={{borderBottom: "2px solid #d55816"}}>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>Parameter</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.05)"}}>Description</th>
      <th style={{textAlign: "left", padding: "10px 12px", fontWeight: 700, whiteSpace: "nowrap", backgroundColor: "rgba(255,255,255,0.02)"}}>Recommended Value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>`--tool-call-parser`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Tool call parser for function calling support</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>`minimax-m2`</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>`--reasoning-parser`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Reasoning parser for thinking mode</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>`minimax-append-think`</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>`--trust-remote-code`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Required for MiniMax model loading</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>Always enabled</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>`--mem-fraction-static`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Static memory fraction for KV cache</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>`0.85`</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>`--tp`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Tensor parallelism size</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>`2` (2-GPU) or `4` (4-GPU) or `8` (8-GPU)</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>`--ep`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Expert parallelism size</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>`8` (NVIDIA 8-GPU) or EP=TP (AMD)</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>`--kv-cache-dtype`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>KV cache data type (AMD only)</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>`fp8_e4m3`</td>
    </tr>
    <tr>
      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>`--attention-backend`</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>Attention backend (AMD only)</td>
      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>`triton`</td>
    </tr>
  </tbody>
</table>

**Hardware Requirements: NVIDIA**

- **4-GPU deployment**: Requires 4× high-memory GPUs (e.g., H200, B200, A100, H100) with TP=4
- **8-GPU deployment**: Requires 8× GPUs (e.g., H200, B200, A100, H100) with TP=8 and EP=8

**Hardware Requirements: AMD**

- **2-GPU deployment**: Requires 2× high-memory GPUs (e.g., MI300X, MI325X, MI355X) with TP=2, EP=2
- **4-GPU deployment**: Requires 4× GPUs (e.g., MI300X, MI325X, MI355X) with TP=4, EP=4
- **8-GPU deployment**: Requires 8× GPUs (e.g., MI300X, MI325X, MI355X) with TP=8, EP=8

### 3.3 Ascend A3 configuration (verified recipe)

The generated A3 command follows the [8-card throughput reference](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/minimax_m2_5#minimax-m2-5-w8a8-8cards-in3k5-out1k5-50ms). Keep the environment variables and server arguments together when reproducing that workload.

| Setting | A3 preset | Purpose |
| --- | --- | --- |
| Device and parallelism | `--device npu --tp-size 16 --attn-dp-size 16` | Use 16 dies on one node with DP attention. |
| Quantization and communication | `--quantization modelslim --moe-a2a-backend ascend_fuseep --fuseep-mode 2` | Run the Ascend W8A8 weights with FuseEP. |
| Speculative decoding | EAGLE3, 3 steps, top-k 1, 4 draft tokens, unquantized draft | Load the custom draft model from the supplied directory. |
| Static memory and concurrency | `--mem-fraction-static 0.75 --max-running-requests 320` | Use the memory and request limits of the reference workload. |
| Prefill | Chunk size 196608, maximum prefill tokens 8192, prefill delayer enabled | Match the reference scheduling configuration. |
| NPU graph batches | `--cuda-graph-bs-decode 1 2 4 8 12 16 20` | Set capture sizes; the argument retains `cuda` in its name on NPU. |
| API | `127.0.0.1:6688` | Send requests from the same host or container network. |

The A3 preset fixes the reasoning parser to `minimax-append-think` and the tool parser to `minimax-m2`. The shared form displays a fixed 8-card count and enabled parsers; these controls are read-only for this preset. To use fewer A3 cards or a different workload, follow the corresponding [Ascend best practice](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/minimax_m2_5) with its complete configuration.

### 3.4 Ascend A2 configuration (verified)

The A2 selector fixes TP=8, ModelSlim quantization, BF16, `--context-length 4096`, and `--max-running-requests 1`. It uses prefill chunks of 128, maximum prefill tokens of 4096, static memory fraction 0.96, and `--max-total-tokens 4096`, and disables graph capture and radix cache. No EAGLE3 draft model is required.

The `minimax` reasoning parser separated reasoning from answer content in the tested runtime. The `minimax-m2` tool-call parser is configured, but tool calling was not tested. The shared form displays a fixed 8-card count and enabled parsers; these controls are read-only for this preset. The final run allocated a **4096-token KV pool on all eight ranks** and completed a synthetic 3500-input/128-output request. This validates that request size on this allocation, not every workload up to the configured limit. See section 5.4 for the earlier capacity failure and the final measurements. GPQA accuracy, standardized throughput, and sustained stability remain unmeasured for this single-request preset; [section 5.5](#5-5-ascend-a2-performance-benchmark) reports synthetic performance measurements using a separate server configuration with concurrency up to 8.

## 4. Model Invocation

For the **Ascend A3** preset, use [the A3 service checks](#4-3-verify-the-ascend-a3-service), which target port 6688 and read the deployed model identifier from `/v1/models`. The GPU examples below use their own model identifier and endpoints.

For **Ascend A2**, use `http://127.0.0.1:31216/v1` from the same host or container network. After startup completes, this short request uses the settings from the verified run:

```python Example
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:31216/v1", api_key="EMPTY")
model = client.models.list().data[0].id
response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "What is the capital of France? Answer with the city name only."}],
    temperature=0,
    max_tokens=512,
)
print(response.choices[0].message.content)
```

### 4.1 Basic Usage

For basic API usage and request examples, please refer to:

- [SGLang Basic Usage Guide](/docs/basic_usage/send_request)

**Testing Deployment:**

After startup, you can test the SGLang OpenAI-compatible API with the following command:

```bash Command
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "MiniMaxAI/MiniMax-M2.5",
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {"role": "user", "content": [{"type": "text", "text": "Who won the world series in 2020?"}]}
        ]
    }'
```

**Simple Completion Example:**

```python Example
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:30000/v1",
    api_key="EMPTY"
)

response = client.chat.completions.create(
    model="MiniMaxAI/MiniMax-M2.5",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Who won the world series in 2020?"}
    ],
    max_tokens=1024
)

print(response.choices[0].message.content)
```
**Example Output**:
```text Output
<think>The user asks: "Who won the world series in 2020?" That is a straightforward factual question. The answer: the Los Angeles Dodgers. They won the 2020 World Series, beating the Tampa Bay Rays. The user is presumably expecting that answer.

We must follow the policies. The question is safe: no disallowed content. It's just a factual question. Provide answer.

We must ensure compliance: Use no disallowed content. Should we provide context? Just answer straightforwardly.

The user simply asks "Who won the world series in 2020?" We'll answer: The Los Angeles Dodgers.

No additional relevant info needed, but could elaborate briefly: They beat the Tampa Bay Rays in six games, the series was played in a bubble at Globe Life Field in Arlington, Texas due to COVID-19.

No need for any extra. That's it.
</think>

The Los Angeles Dodgers won the 2020 World Series, defeating the Tampa Bay Rays in six games.
```
### 4.2 Advanced Usage

#### 4.2.1 Reasoning Parser

MiniMax-M2.5 supports Thinking mode. Enable the reasoning parser during deployment to separate the thinking and the content sections:

```shell Command
python -m sglang.launch_server \
  --model-path MiniMaxAI/MiniMax-M2.5 \
  --tp 4 \
  --reasoning-parser minimax-append-think \
  --trust-remote-code \
  --mem-fraction-static 0.85
```

**Streaming with Thinking Process**

With `minimax-append-think`, the thinking content is wrapped in `<think>...</think>` tags within the `content` field. You can parse these tags on the client side to separate the thinking and content sections:

```python Example
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY"
)

# Enable streaming to see the thinking process in real-time
response = client.chat.completions.create(
    model="MiniMaxAI/MiniMax-M2.5",
    messages=[
        {"role": "user", "content": "Solve this problem step by step: What is 15% of 240?"}
    ],
    temperature=0.7,
    max_tokens=2048,
    stream=True
)

# Process the stream, separating <think>...</think> from content
in_think = False
think_printed_header = False
content_printed_header = False
buffer = ""

for chunk in response:
    if chunk.choices and len(chunk.choices) > 0:
        delta = chunk.choices[0].delta
        if delta.content:
            buffer += delta.content

            while buffer:
                if in_think:
                    # Look for closing </think> tag
                    end_idx = buffer.find("</think>")
                    if end_idx != -1:
                        print(buffer[:end_idx], end="", flush=True)
                        buffer = buffer[end_idx + len("</think>"):]
                        in_think = False
                    else:
                        # Still in thinking, print what we have
                        print(buffer, end="", flush=True)
                        buffer = ""
                else:
                    # Look for opening <think> tag
                    start_idx = buffer.find("<think>")
                    if start_idx != -1:
                        # Print any content before <think>
                        before = buffer[:start_idx]
                        if before:
                            if not content_printed_header:
                                print("=============== Content =================", flush=True)
                                content_printed_header = True
                            print(before, end="", flush=True)
                        buffer = buffer[start_idx + len("<think>"):]
                        in_think = True
                        if not think_printed_header:
                            print("=============== Thinking =================", flush=True)
                            think_printed_header = True
                    else:
                        # No <think> tag, print as content
                        if not content_printed_header and think_printed_header:
                            print("\n=============== Content =================", flush=True)
                            content_printed_header = True
                        print(buffer, end="", flush=True)
                        buffer = ""

print()
```

**Output Example:**

```text Output
=============== Thinking =================
The user asks: "Solve this problem step by step: What is 15% of 240?" This is straightforward: 15% = 0.15; 0.15*240 = 36. So answer: 36. Provide step-by-step: convert percent to decimal, multiply.

We need to obey policies. There's no policy violation. Just answer. Provide step by step. Should respond with solution.

We can also mention alternative method: 15% = 15/100 = 3/20. Multiply 240 * 3/20 = (240/20)*3 = 12*3 = 36.

Thus answer 36.

We can add step-by-step. That's it.

=============== Content =================

**Step‑by‑step solution**

1. **Convert the percent to a decimal**
   \[
   15\% = \frac{15}{100}=0.15
   \]

2. **Multiply the decimal by the number**
   \[
   0.15 \times 240 = 36
   \]

(You can also think of it as \(15\% = \frac{3}{20}\) and then \(240 \times \frac{3}{20}=12 \times 3 = 36\).)

\[
\boxed{36}
\]
```

**Note:** The `minimax-append-think` reasoning parser embeds the thinking process in `<think>...</think>` tags within the `content` field. The code above parses these tags in real-time to display thinking and content separately.

#### 4.2.2 Tool Calling

MiniMax-M2.5 supports tool calling capabilities. Enable the tool call parser:

```shell Command
python -m sglang.launch_server \
  --model-path MiniMaxAI/MiniMax-M2.5 \
  --tp 4 \
  --tool-call-parser minimax-m2 \
  --reasoning-parser minimax-append-think \
  --trust-remote-code \
  --mem-fraction-static 0.85
```

**Python Example:**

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

# Non-streaming request
response = client.chat.completions.create(
    model="MiniMaxAI/MiniMax-M2.5",
    messages=[
        {"role": "user", "content": "What's the weather in Beijing?"}
    ],
    tools=tools,
    temperature=0.7
)

message = response.choices[0].message

# Check for tool calls
if message.tool_calls:
    for tool_call in message.tool_calls:
        print(f"Tool Call: {tool_call.function.name}")
        print(f"   Arguments: {tool_call.function.arguments}")
else:
    print(message.content)
```

**Output Example**:
```text Output
Tool Call: get_weather
   Arguments: {"location": "Beijing"}
```

**Note:**

- Tool calls are returned in `message.tool_calls` with the function name and arguments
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
    model="MiniMaxAI/MiniMax-M2.5",
    messages=messages,
    temperature=0.7
)

print(final_response.choices[0].message.content)
# Output: "The weather in Beijing is currently 22°C and sunny."
```

### 4.3 Verify the Ascend A3 service

Wait for the server to finish loading the weights and capturing graphs. Keep the generated command running, then open another terminal in the same container. The A3 preset listens on port **6688**.

```bash Command
curl --fail --silent --show-error --max-time 30 http://127.0.0.1:6688/health
curl --fail --silent --show-error --max-time 30 http://127.0.0.1:6688/v1/models

python3 - <<'PY'
import json
from urllib.request import Request, urlopen

base = "http://127.0.0.1:6688"
with urlopen(f"{base}/v1/models", timeout=30) as response:
    model = json.load(response)["data"][0]["id"]
payload = {
    "model": model,
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "temperature": 0,
    "max_tokens": 2048,
}
request = Request(
    f"{base}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=300) as response:
    result = json.load(response)
print(json.dumps(result, indent=2, ensure_ascii=False))
choice = result["choices"][0]
assert (choice["message"].get("content") or "").strip(), "No final answer returned"
assert choice["finish_reason"] != "length", "Increase the token budget and retry"
PY
```

Check that the final answer identifies Paris. Repeat requests and check the server logs for runtime errors. After any concurrent test, check `/health` again. A successful HTTP response alone does not establish model accuracy; use the evaluation below for that.

## 5. Benchmark

For **Ascend A3**, use [the A3 throughput and accuracy benchmarks](#5-3-ascend-a3-benchmarks) with the command generated in section 3.

For **Ascend A2**, [section 5.4](#5-4-ascend-a2-smoke-validation) records simple chat checks and serial synthetic generation probes. [Section 5.5](#5-5-ascend-a2-performance-benchmark) reports the official benchmark tool's results on a separate configuration with concurrency up to 8 and a synthetic workload. [Section 5.6](#5-6-ascend-a2-reference-length-performance) measures 3500-input/1500-output requests, and [section 5.7](#5-7-ascend-a2-fixed-50-question-gsm8k-regression) records a fixed 50-question GSM8K deployment regression. No GPQA accuracy result is reported here.

The benchmark sections below use **industry-standard configurations** for comparable benchmark results; the A2 smoke record has a separate, limited scope.

### 5.1 Speed Benchmark

**Test Environment**:

- Hardware: NVIDIA B200 GPU (8x)
- Model: MiniMax-M2.5
- Tensor Parallelism: 8
- Expert Parallelism: 8
- sglang version: 0.5.8

#### 5.1.1 Standard Scenario Benchmark
- Model Deployment Command:
```shell Command
sglang serve \
    --model-path MiniMaxAI/MiniMax-M2.5 \
    --tp 8 \
    --ep 8 \
    --reasoning-parser minimax-append-think \
    --trust-remote-code \
    --mem-fraction-static 0.85 \
    --tool-call-parser minimax-m2
```
##### 5.1.1.1 Low Concurrency
- Benchmark Command:
```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model MiniMaxAI/MiniMax-M2.5 \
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
Benchmark duration (s):                  42.99
Total input tokens:                      6091
Total input text tokens:                 6091
Total generated tokens:                  4220
Total generated tokens (retokenized):    3804
Request throughput (req/s):              0.23
Input token throughput (tok/s):          141.70
Output token throughput (tok/s):         98.17
Peak output token throughput (tok/s):    102.00
Peak concurrent requests:                2
Total token throughput (tok/s):          239.87
Concurrency:                             1.00
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   4295.92
Median E2E Latency (ms):                 3419.28
P90 E2E Latency (ms):                    7832.04
P99 E2E Latency (ms):                    9601.40
---------------Time to First Token----------------
Mean TTFT (ms):                          130.57
Median TTFT (ms):                        116.10
P99 TTFT (ms):                           190.90
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          9.89
Median TPOT (ms):                        9.89
P99 TPOT (ms):                           9.91
---------------Inter-Token Latency----------------
Mean ITL (ms):                           9.89
Median ITL (ms):                         9.89
P95 ITL (ms):                            10.15
P99 ITL (ms):                            10.32
Max ITL (ms):                            14.46
==================================================
```
##### 5.1.1.2 Medium Concurrency
- Benchmark Command:
```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model MiniMaxAI/MiniMax-M2.5 \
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
Benchmark duration (s):                  48.43
Total input tokens:                      39588
Total input text tokens:                 39588
Total generated tokens:                  40805
Total generated tokens (retokenized):    37142
Request throughput (req/s):              1.65
Input token throughput (tok/s):          817.37
Output token throughput (tok/s):         842.49
Peak output token throughput (tok/s):    1184.00
Peak concurrent requests:                21
Total token throughput (tok/s):          1659.86
Concurrency:                             13.67
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   8274.32
Median E2E Latency (ms):                 8692.90
P90 E2E Latency (ms):                    13690.70
P99 E2E Latency (ms):                    16104.18
---------------Time to First Token----------------
Mean TTFT (ms):                          305.44
Median TTFT (ms):                        106.75
P99 TTFT (ms):                           1053.26
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          16.20
Median TPOT (ms):                        16.06
P99 TPOT (ms):                           26.75
---------------Inter-Token Latency----------------
Mean ITL (ms):                           15.65
Median ITL (ms):                         13.63
P95 ITL (ms):                            14.90
P99 ITL (ms):                            87.99
Max ITL (ms):                            483.53
==================================================
```
##### 5.1.1.3 High Concurrency
- Benchmark Command:
```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model MiniMaxAI/MiniMax-M2.5 \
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
Benchmark duration (s):                  92.31
Total input tokens:                      249331
Total input text tokens:                 249331
Total generated tokens:                  252662
Total generated tokens (retokenized):    218975
Request throughput (req/s):              5.42
Input token throughput (tok/s):          2700.94
Output token throughput (tok/s):         2737.02
Peak output token throughput (tok/s):    4479.00
Peak concurrent requests:                109
Total token throughput (tok/s):          5437.97
Concurrency:                             91.19
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   16835.82
Median E2E Latency (ms):                 16042.08
P90 E2E Latency (ms):                    31027.63
P99 E2E Latency (ms):                    34787.91
---------------Time to First Token----------------
Mean TTFT (ms):                          391.06
Median TTFT (ms):                        133.12
P99 TTFT (ms):                           1712.92
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          33.04
Median TPOT (ms):                        34.29
P99 TPOT (ms):                           41.98
---------------Inter-Token Latency----------------
Mean ITL (ms):                           32.61
Median ITL (ms):                         21.67
P95 ITL (ms):                            87.76
P99 ITL (ms):                            118.81
Max ITL (ms):                            1145.62
==================================================
```
#### 5.1.2 Summarization Scenario Benchmark
- Model Deployment Command:
```shell Command
sglang serve \
    --model-path MiniMaxAI/MiniMax-M2.5 \
    --tp 8 \
    --ep 8 \
    --reasoning-parser minimax-append-think \
    --trust-remote-code \
    --mem-fraction-static 0.85 \
    --tool-call-parser minimax-m2
```
##### 5.1.2.1 Low Concurrency
- Benchmark Command:
```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model MiniMaxAI/MiniMax-M2.5 \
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
Benchmark duration (s):                  43.49
Total input tokens:                      41941
Total input text tokens:                 41941
Total generated tokens:                  4220
Total generated tokens (retokenized):    4220
Request throughput (req/s):              0.23
Input token throughput (tok/s):          964.42
Output token throughput (tok/s):         97.04
Peak output token throughput (tok/s):    102.00
Peak concurrent requests:                2
Total token throughput (tok/s):          1061.46
Concurrency:                             1.00
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   4346.83
Median E2E Latency (ms):                 3508.84
P90 E2E Latency (ms):                    7972.23
P99 E2E Latency (ms):                    9659.71
---------------Time to First Token----------------
Mean TTFT (ms):                          131.50
Median TTFT (ms):                        126.76
P99 TTFT (ms):                           182.52
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          10.00
Median TPOT (ms):                        10.01
P99 TPOT (ms):                           10.12
---------------Inter-Token Latency----------------
Mean ITL (ms):                           10.01
Median ITL (ms):                         10.02
P95 ITL (ms):                            10.29
P99 ITL (ms):                            10.44
Max ITL (ms):                            14.11
==================================================
```
##### 5.1.2.2 Medium Concurrency
- Benchmark Command:
```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model MiniMaxAI/MiniMax-M2.5 \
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
Benchmark duration (s):                  50.12
Total input tokens:                      300020
Total input text tokens:                 300020
Total generated tokens:                  41669
Total generated tokens (retokenized):    41662
Request throughput (req/s):              1.60
Input token throughput (tok/s):          5986.00
Output token throughput (tok/s):         831.38
Peak output token throughput (tok/s):    1152.00
Peak concurrent requests:                20
Total token throughput (tok/s):          6817.38
Concurrency:                             13.93
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   8727.66
Median E2E Latency (ms):                 9170.52
P90 E2E Latency (ms):                    14220.00
P99 E2E Latency (ms):                    16896.54
---------------Time to First Token----------------
Mean TTFT (ms):                          282.56
Median TTFT (ms):                        149.37
P99 TTFT (ms):                           1278.62
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          16.60
Median TPOT (ms):                        16.61
P99 TPOT (ms):                           25.17
---------------Inter-Token Latency----------------
Mean ITL (ms):                           16.24
Median ITL (ms):                         13.89
P95 ITL (ms):                            15.96
P99 ITL (ms):                            105.79
Max ITL (ms):                            1065.02
==================================================
```
##### 5.1.2.3 High Concurrency
- Benchmark Command:
```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model MiniMaxAI/MiniMax-M2.5 \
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
Benchmark duration (s):                  93.92
Total input tokens:                      1273893
Total input text tokens:                 1273893
Total generated tokens:                  170000
Total generated tokens (retokenized):    169999
Request throughput (req/s):              3.41
Input token throughput (tok/s):          13563.30
Output token throughput (tok/s):         1810.01
Peak output token throughput (tok/s):    2881.00
Peak concurrent requests:                71
Total token throughput (tok/s):          15373.31
Concurrency:                             58.87
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   17277.69
Median E2E Latency (ms):                 16827.33
P90 E2E Latency (ms):                    29045.40
P99 E2E Latency (ms):                    33496.77
---------------Time to First Token----------------
Mean TTFT (ms):                          692.26
Median TTFT (ms):                        188.46
P99 TTFT (ms):                           4932.70
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          32.19
Median TPOT (ms):                        32.69
P99 TPOT (ms):                           50.46
---------------Inter-Token Latency----------------
Mean ITL (ms):                           31.28
Median ITL (ms):                         21.59
P95 ITL (ms):                            101.35
P99 ITL (ms):                            136.74
Max ITL (ms):                            4649.23
==================================================
```

#### 5.1.3 H100 Benchmark

**Test Environment**:

- Hardware: NVIDIA H100 80GB HBM3 GPU (8x)
- Model: MiniMax-M2.5
- Tensor Parallelism: 8
- Expert Parallelism: 8
- sglang version: 0.5.9

- Model Deployment Command:
```shell Command
sglang serve \
    --model-path MiniMaxAI/MiniMax-M2.5 \
    --tp 8 \
    --ep 8 \
    --reasoning-parser minimax-append-think \
    --trust-remote-code \
    --mem-fraction-static 0.85 \
    --tool-call-parser minimax-m2
```
##### 5.1.3.1 Low Concurrency
- Benchmark Command:
```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model MiniMaxAI/MiniMax-M2.5 \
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
Benchmark duration (s):                  35.44
Total input tokens:                      6101
Total input text tokens:                 6101
Total generated tokens:                  4220
Total generated tokens (retokenized):    4220
Request throughput (req/s):              0.28
Input token throughput (tok/s):          172.16
Output token throughput (tok/s):         119.08
Peak output token throughput (tok/s):    127.00
Peak concurrent requests:                2
Total token throughput (tok/s):          291.24
Concurrency:                             1.00
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   3542.38
Median E2E Latency (ms):                 2791.92
P90 E2E Latency (ms):                    6317.77
P99 E2E Latency (ms):                    7780.15
---------------Time to First Token----------------
Mean TTFT (ms):                          145.20
Median TTFT (ms):                        80.38
P99 TTFT (ms):                           633.08
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          8.05
Median TPOT (ms):                        8.08
P99 TPOT (ms):                           8.09
---------------Inter-Token Latency----------------
Mean ITL (ms):                           8.07
Median ITL (ms):                         8.08
P95 ITL (ms):                            8.12
P99 ITL (ms):                            8.16
Max ITL (ms):                            10.10
==================================================
```
##### 5.1.3.2 Medium Concurrency
- Benchmark Command:
```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model MiniMaxAI/MiniMax-M2.5 \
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
Benchmark duration (s):                  43.68
Total input tokens:                      39668
Total input text tokens:                 39668
Total generated tokens:                  40805
Total generated tokens (retokenized):    40805
Request throughput (req/s):              1.83
Input token throughput (tok/s):          908.19
Output token throughput (tok/s):         934.22
Peak output token throughput (tok/s):    1184.00
Peak concurrent requests:                20
Total token throughput (tok/s):          1842.42
Concurrency:                             13.83
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   7551.91
Median E2E Latency (ms):                 8094.28
P90 E2E Latency (ms):                    12606.99
P99 E2E Latency (ms):                    14977.84
---------------Time to First Token----------------
Mean TTFT (ms):                          116.86
Median TTFT (ms):                        82.33
P99 TTFT (ms):                           240.59
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          14.81
Median TPOT (ms):                        14.98
P99 TPOT (ms):                           17.98
---------------Inter-Token Latency----------------
Mean ITL (ms):                           14.61
Median ITL (ms):                         13.50
P95 ITL (ms):                            14.15
P99 ITL (ms):                            66.52
Max ITL (ms):                            107.39
==================================================
```
##### 5.1.3.3 High Concurrency
- Benchmark Command:
```shell Command
python3 -m sglang.benchmark.server_traffic \
  --backend sglang \
  --model MiniMaxAI/MiniMax-M2.5 \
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
Benchmark duration (s):                  80.63
Total input tokens:                      249831
Total input text tokens:                 249831
Total generated tokens:                  252662
Total generated tokens (retokenized):    252331
Request throughput (req/s):              6.20
Input token throughput (tok/s):          3098.45
Output token throughput (tok/s):         3133.56
Peak output token throughput (tok/s):    4800.00
Peak concurrent requests:                113
Total token throughput (tok/s):          6232.01
Concurrency:                             90.56
----------------End-to-End Latency----------------
Mean E2E Latency (ms):                   14604.59
Median E2E Latency (ms):                 14044.04
P90 E2E Latency (ms):                    26456.53
P99 E2E Latency (ms):                    30136.68
---------------Time to First Token----------------
Mean TTFT (ms):                          149.32
Median TTFT (ms):                        95.16
P99 TTFT (ms):                           374.62
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          28.92
Median TPOT (ms):                        30.09
P99 TPOT (ms):                           34.31
---------------Inter-Token Latency----------------
Mean ITL (ms):                           28.66
Median ITL (ms):                         21.52
P95 ITL (ms):                            66.90
P99 ITL (ms):                            96.76
Max ITL (ms):                            376.34
==================================================
```

### 5.2 Accuracy Benchmark
#### 5.2.1 GSM8K Benchmark
- Benchmark Command:
```shell Command
sgl-eval run gsm8k \
  --base-url http://127.0.0.1:30000/v1 \
  --num-examples 200 \
  --num-threads 64
```

Historical results below use the removed harness and are not measurements of the sgl-eval command above.
- Test Results:
```text Output
Accuracy: 0.950
Invalid: 0.000
Latency: 18.033 s
Output throughput: 1130.161 token/s
```
#### 5.2.2 MMLU Benchmark
- Benchmark Command:
```shell Command
sgl-eval run mmlu \
  --base-url http://127.0.0.1:30000/v1 \
  --num-threads 64 --max-tokens 2048
```

Historical results below use the removed harness and are not measurements of the sgl-eval command above.

- Test Results:
```text Output
subject: abstract_algebra, #q:100, acc: 0.620
subject: anatomy, #q:135, acc: 0.830
subject: astronomy, #q:152, acc: 0.928
subject: business_ethics, #q:100, acc: 0.810
subject: clinical_knowledge, #q:265, acc: 0.891
subject: college_biology, #q:144, acc: 0.951
subject: college_chemistry, #q:100, acc: 0.670
subject: college_computer_science, #q:100, acc: 0.820
subject: college_mathematics, #q:100, acc: 0.660
subject: college_medicine, #q:173, acc: 0.832
subject: college_physics, #q:102, acc: 0.814
subject: computer_security, #q:100, acc: 0.880
subject: conceptual_physics, #q:235, acc: 0.915
subject: econometrics, #q:114, acc: 0.719
subject: electrical_engineering, #q:145, acc: 0.834
subject: elementary_mathematics, #q:378, acc: 0.902
subject: formal_logic, #q:126, acc: 0.698
subject: global_facts, #q:100, acc: 0.710
subject: high_school_biology, #q:310, acc: 0.926
subject: high_school_chemistry, #q:203, acc: 0.793
subject: high_school_computer_science, #q:100, acc: 0.910
subject: high_school_european_history, #q:165, acc: 0.879
subject: high_school_geography, #q:198, acc: 0.955
subject: high_school_government_and_politics, #q:193, acc: 0.964
subject: high_school_macroeconomics, #q:390, acc: 0.908
subject: high_school_mathematics, #q:270, acc: 0.600
subject: high_school_microeconomics, #q:238, acc: 0.954
subject: high_school_physics, #q:151, acc: 0.781
subject: high_school_psychology, #q:545, acc: 0.956
subject: high_school_statistics, #q:216, acc: 0.847
subject: high_school_us_history, #q:204, acc: 0.922
subject: high_school_world_history, #q:237, acc: 0.916
subject: human_aging, #q:223, acc: 0.839
subject: human_sexuality, #q:131, acc: 0.893
subject: international_law, #q:121, acc: 0.934
subject: jurisprudence, #q:108, acc: 0.861
subject: logical_fallacies, #q:163, acc: 0.890
subject: machine_learning, #q:112, acc: 0.750
subject: management, #q:103, acc: 0.883
subject: marketing, #q:234, acc: 0.944
subject: medical_genetics, #q:100, acc: 0.920
subject: miscellaneous, #q:783, acc: 0.936
subject: moral_disputes, #q:346, acc: 0.829
subject: moral_scenarios, #q:895, acc: 0.632
subject: nutrition, #q:306, acc: 0.863
subject: philosophy, #q:311, acc: 0.833
subject: prehistory, #q:324, acc: 0.907
subject: professional_accounting, #q:282, acc: 0.720
subject: professional_law, #q:1534, acc: 0.640
subject: professional_medicine, #q:272, acc: 0.923
subject: professional_psychology, #q:612, acc: 0.871
subject: public_relations, #q:110, acc: 0.773
subject: security_studies, #q:245, acc: 0.845
subject: sociology, #q:201, acc: 0.930
subject: us_foreign_policy, #q:100, acc: 0.940
subject: virology, #q:166, acc: 0.614
subject: world_religions, #q:171, acc: 0.895
Total latency: 81.468
Average accuracy: 0.825
```

### 5.3 Ascend A3 benchmarks

Use the A3 command generated in section 3 for both accuracy and performance evaluation. Record the SGLang commit, container image digest, CANN / TorchNPU / kernel versions, model revisions, visible dies, and host tuning with your logs. When testing `main`, record the installed source commit separately from the base container tag.

#### 5.3.1 Throughput workload

The [Ascend reference](/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/minimax_m2_5#minimax-m2-5-w8a8-8cards-in3k5-out1k5-50ms) lists **50ms TPOT** for 8 A3 cards, W8A8, PD co-located, and 3.5k input / 1.5k output tokens. This is a reference value, not a measurement from a different allocation or software build. The reference table does not specify the TPOT percentile.

After warm-up, run the reference workload from the same container:

```bash Command
set -o pipefail
python3 -m sglang.benchmark.server_traffic \
  --dataset-name random \
  --backend sglang \
  --host 127.0.0.1 \
  --port 6688 \
  --max-concurrency 320 \
  --num-prompts 1280 \
  --random-input-len 3500 \
  --random-output-len 1500 \
  --random-range-ratio 1 \
  --seed 1 2>&1 | tee minimax-a3-throughput.log
```

Keep the request success and failure counts, actual token counts, output and total token throughput, TTFT, TPOT, and end-to-end latency. Report mean, median, and P99 separately. Repeat the measurement with separate logs and check server health afterwards. Changes to concurrency, quantization, speculative decoding, or token lengths define a different benchmark configuration.

#### 5.3.2 GPQA Diamond accuracy

Install EvalScope in a separate environment following [Ascend accuracy evaluation](/docs/hardware-platforms/ascend-npus/evaluation/accuracy_evaluation). Keep the SGLang server running with the generated A3 command. The following request configuration follows the [upstream 8-card GPQA test](https://github.com/sgl-project/sglang/blob/c389dd086340878934bf96bc209534f1fbb8440c/test/registered/npu/accuracy/minimax_m2_5/test_npu_minimax_m2_5_w8a8_8p_in3k5_out1k5_50ms_gpqa.py):

```python evaluate_minimax_a3.py
import json
from urllib.request import urlopen

from evalscope import TaskConfig, run_task

with urlopen("http://127.0.0.1:6688/v1/models", timeout=30) as response:
    model = json.load(response)["data"][0]["id"]

run_task(task_cfg=TaskConfig(
    model=model,
    api_url="http://127.0.0.1:6688/v1/chat/completions",
    eval_type="openai_api",
    datasets=["gpqa_diamond"],
    eval_batch_size=64,
    generation_config={"max_tokens": 65536, "temperature": 1.0},
    timeout=60000,
    stream=True,
    work_dir="./minimax-a3-gpqa",
))
```

Run the full **198-question** dataset and retain the EvalScope version, dataset revision, generation settings, reports, and all attempt scores. The upstream test declares an accuracy baseline of **0.852**; its [comparison utility](https://github.com/sgl-project/sglang/blob/c389dd086340878934bf96bc209534f1fbb8440c/python/sglang/test/ascend/e2e/test_npu_accuracy_utils.py) allows a fluctuation of 5 questions, giving a threshold of `0.852 - 5/198`, approximately **0.8267**, with up to 3 attempts. These are upstream validation criteria, not measured accuracy for this cookbook command.

{/* TODO: Add a measured A3 round (startup, accuracy, performance) for this preset. */}

### 5.4 Ascend A2 smoke validation

On September 22, 2026, the W8A8 main model completed loading, warm-up, and three short chat requests on **8 Ascend 910B4 devices with 32 GiB HBM each**. Eight-rank HCCL all-reduce and BF16 matrix operations also passed. The final September 23 run increased the static memory fraction to 0.96 and set `--max-total-tokens 4096`; these are the settings now exposed by the **Ascend A2** selector. These experiments used no EAGLE3 draft model and are separate from the verified A3 recipe.

The runtime was SGLang `0.5.14.dev172+gf308abc05` (commit `f308abc05212c2f5f455de22a525e14afa63ee4f`), Python 3.11.15, Torch 2.10.0+cpu, TorchNPU 2.10.0, Transformers 5.8.1, and sgl-kernel-npu 2026.5.1. A follow-up inspection of the same environment on September 23 recorded CANN 9.0.0 and driver 25.5.2. The supplied environment had modified `python/pyproject.toml` and a deleted `python/pyproject_npu.toml`; this was not a clean source-build validation. An image digest and immutable model revision were not captured, so this record is not a fully pinned environment specification.

After downloading the W8A8 main model listed above, the final tested service settings were:

```bash Command
export HCCL_BUFFSIZE=128
export OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
python -m sglang.launch_server \
  --model-path /workspace/issue1215/model \
  --tokenizer-path /workspace/issue1215/metadata \
  --device npu --tp-size 8 --quantization modelslim --dtype bfloat16 \
  --reasoning-parser minimax --tool-call-parser minimax-m2 \
  --host 127.0.0.1 --port 31216 \
  --context-length 4096 --max-running-requests 1 \
  --chunked-prefill-size 128 --max-prefill-tokens 4096 \
  --mem-fraction-static 0.96 --max-total-tokens 4096 \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph --disable-radix-cache
```

The paths above are the experiment paths: `model` contains the complete main weights, while `metadata` contains the tokenizer and configuration files from the same model repository, downloaded separately while weights were transferring. Replace both paths with your local directories. The selector defaults both paths to one complete repository directory; this path convenience differs from the original experiment's separate metadata directory. Keep tokenizer and weights from the same revision.

The original September 22 requests used `/v1/chat/completions`, `temperature=0`, and `max_tokens=512`:

| Prompt | Answer content | Finish reason |
| --- | --- | --- |
| What is the capital of France? Answer with the city name only. | `Paris` | `stop` |
| 请用中文回答：2加2等于多少？ | `2加2等于4。` | `stop` |
| Return only a JSON object with one key named result whose value is 7 * 8. | `{"result":56}` (parsed JSON) | `stop` |

The `minimax` reasoning parser separated reasoning from answer content in this runtime. The three answers contained no thinking tags, and the final health check returned HTTP 200. The tool-call parser was configured but tool calling was not tested.

**Earlier baseline:** a September 23 serial follow-up retained `--mem-fraction-static 0.95` without an explicit total-token setting. After two warm-up requests, five of six simple answer checks passed; the JSON check exhausted its 128-token output budget and was inconclusive. Reasoning consumes that budget as well as final-answer tokens. Startup allocated 896 KV tokens; requests with 1024 and 2048 input tokens were rejected with `BadRequestError`, reporting a maximum input length of 890. The client stopped after those two failures, before attempting 3500 input tokens, and the subsequent health check returned HTTP 200. These limits describe the earlier baseline, not the final configuration above.

**Final September 23 run:** with memory fraction 0.96 and `--max-total-tokens 4096`, startup reported 4096 allocated KV tokens on each of the eight ranks. After two warm-up requests, all six chat checks passed with `temperature=0`, `max_tokens=512`, and finish reason `stop`:

| Check | Answer content | Completion tokens | End-to-end time (s) | First observed output (s) |
| --- | --- | --- | --- | --- |
| Capital of France | `Paris` | 87 | 21.172 | 0.474 |
| 2 + 2 | `4` | 53 | 12.598 | 0.466 |
| JSON object for 7 × 8 | `{"result":56}` | 185 | 43.747 | 0.477 |
| 中国首都 | `北京` | 138 | 31.891 | 0.456 |
| Copy a word | `orchard` | 73 | 16.724 | 0.459 |
| Sort 3, 1, 2 as a JSON array | `[1,2,3]` | 142 | 33.590 | 0.465 |

Six native `/generate` probes used exact input-token IDs from `/v1/tokenize`, requested 128 output tokens, and set `ignore_eos=true`. All completed with exactly 128 output tokens and the expected length limit. The inputs were synthetic repeated text: these are individual operational measurements, not a quality evaluation or standardized throughput benchmark.

| Input tokens | Output tokens | End-to-end time (s) | First observed output (s) |
| --- | --- | --- | --- |
| 64 | 128 | 29.970 | 0.494 |
| 128 | 128 | 29.313 | 0.478 |
| 256 | 128 | 30.193 | 0.700 |
| 1024 | 128 | 32.165 | 2.103 |
| 2048 | 128 | 34.451 | 4.218 |
| 3500 | 128 | 39.803 | 10.055 |

Timing includes HTTP/SSE processing and ends at the stream's `DONE` event. First output means the first nonempty content or reasoning for chat, or the first text or positive output-token count for native generation; it is not the time to the final answer or a kernel timing. Completion counts include reasoning and special tokens as reported by the server. Parser buffering and chunks containing multiple tokens can affect observed timing. No cache flush was performed. Each input length was measured once at concurrency 1, so these results do not establish a latency percentile or saturation throughput.

The final probe run completed and its post-run health check returned HTTP 200. Confirm startup KV allocation and actual request limits on your allocation; the successful 3500-input/128-output probe does not establish the full 4096-token boundary for every workload.

These checks establish simple chat functionality and the listed synthetic request sizes. They do not establish GPQA accuracy, long-context answer quality, sustained stability, tool calling, or performance under the A3 reference workload. This observed 8×32 GiB low-concurrency run does not replace the upstream recommended hardware configuration.

### 5.5 Ascend A2 performance benchmark

On September 23, 2026, the official `python -m sglang.benchmark.server_traffic` tool completed **10 runs and 76 measured requests** on the same 8 × 910B4 allocation and runtime recorded in section 5.4. All requests succeeded, with the planned input lengths and exactly 128 output tokens each. Warm-up requests are excluded from the 76 measured requests.

This benchmark used a separate server configuration: `--mem-fraction-static 0.97`, `--max-total-tokens 16384`, `--context-length 8192`, and `--max-running-requests 8`. The interactive selector retains the single-request configuration from section 5.4. The benchmark launch command was:

```bash Command
export HCCL_BUFFSIZE=128
export OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
python -m sglang.launch_server \
  --model-path /workspace/issue1215/model \
  --tokenizer-path /workspace/issue1215/metadata \
  --device npu --tp-size 8 --quantization modelslim --dtype bfloat16 \
  --reasoning-parser minimax --tool-call-parser minimax-m2 \
  --host 127.0.0.1 --port 31216 \
  --context-length 8192 --max-running-requests 8 \
  --chunked-prefill-size 128 --max-prefill-tokens 4096 \
  --mem-fraction-static 0.97 --max-total-tokens 16384 \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph --disable-radix-cache
```

#### 5.5.1 Workload and measured results

The source data contained **16 locally authored synthetic English prompts in ShareGPT-compatible JSON format**; it was not the ShareGPT dataset. The tool used `--dataset-name random`, `--random-range-ratio 1`, and `--tokenize-prompt` to produce exact input lengths of 128 or 1024 tokens. Each run used `--request-rate inf`, temperature 0, one warm-up request, and `--flush-cache`. The serial control used seed 17; each repeated group used seeds **17, 29, and 43**, once each.

The repeated groups below report the arithmetic **mean and minimum–maximum across three runs**. TTFT, TPOT, and E2E use each run's mean latency before computing this summary. The serial control has one run and therefore no repeat range. Output throughput is aggregate output tokens per second from the benchmark, not per-request decoding speed. All latency values are in milliseconds.

**128 input / 128 output tokens, concurrency 1** — one run of 4 requests; 4/4 succeeded.

| Metric | Value |
| --- | --- |
| Output throughput (tok/s) | 4.266 |
| Mean TTFT (ms) | 486.589 |
| Mean TPOT (ms) | 232.385 |
| Mean E2E (ms) | 29999.459 |

**128 input / 128 output tokens, concurrency 4** — three runs of 8 requests; 24/24 succeeded.

| Metric | Mean | Min–max |
| --- | --- | --- |
| Output throughput (tok/s) | 16.731 | 16.618–16.810 |
| Mean TTFT (ms) | 807.497 | 801.011–814.685 |
| Mean TPOT (ms) | 234.492 | 233.452–236.043 |
| Mean E2E (ms) | 30588.025 | 30449.379–30792.190 |

**128 input / 128 output tokens, concurrency 8** — three runs of 8 requests; 24/24 succeeded.

| Metric | Mean | Min–max |
| --- | --- | --- |
| Output throughput (tok/s) | 32.457 | 32.373–32.532 |
| Mean TTFT (ms) | 1312.882 | 1276.591–1359.876 |
| Mean TPOT (ms) | 237.912 | 237.480–238.622 |
| Mean E2E (ms) | 31527.731 | 31456.127–31607.222 |

**1024 input / 128 output tokens, concurrency 8** — three runs of 8 requests; 24/24 succeeded.

| Metric | Mean | Min–max |
| --- | --- | --- |
| Output throughput (tok/s) | 13.694 | 13.291–13.942 |
| Mean TTFT (ms) | 12582.293 | 12329.436–13062.333 |
| Mean TPOT (ms) | 272.578 | 268.251–280.396 |
| Mean E2E (ms) | 47199.685 | 46422.970–48672.617 |

Every run had a 100% request success rate; this measures successful request completion, not answer accuracy. Per-run percentiles remain in the detailed benchmark output and are not averaged into pooled percentiles. These short tests do not establish sustained stability or long-context answer quality. Their workload, runtime, and hardware differ from the A3 reference, so the table does not provide an A2-versus-A3 comparison.

#### 5.5.2 Reproduce the benchmark

Start the server above and wait for `/health` to return HTTP 200. Replace the two model paths below with your container paths, using the same tokenizer revision as the weights. Save the following as `benchmark_minimax_a2.py` and run it from the tested SGLang environment. It creates the synthetic data used here and runs the fixed suite, retaining each command, log, and detailed JSONL result. It refuses to overwrite an existing result and stops if a run fails validation.

```python benchmark_minimax_a2.py
import json
from pathlib import Path
import subprocess
import sys

model = "/workspace/issue1215/model"
tokenizer = "/workspace/issue1215/metadata"
out = Path("minimax-a2-perf")
out.mkdir(exist_ok=True)
topics = [
    "gardening", "astronomy", "cooking", "geometry", "music", "weather",
    "transport", "ecology", "history", "software", "literature", "chemistry",
    "geography", "photography", "materials", "language",
]
data = [{"id": f"synthetic-{i}", "conversations": [
    {"from": "human", "value": (
        f"Explain the basic principles of {topic}. Give a clear example and discuss its practical limitations. "
    ) * 8},
    {"from": "gpt", "value": "This is a synthetic performance workload, not a quality evaluation."},
]} for i, topic in enumerate(topics)]
dataset = out / "synthetic-prompts.json"
dataset.write_text(json.dumps(data), encoding="utf-8")
cases = ([(128, 1, 4, 17)]
         + [(128, c, 8, s) for c in (4, 8) for s in (17, 29, 43)]
         + [(1024, 8, 8, s) for s in (17, 29, 43)])
for length, concurrency, count, seed in cases:
    name = f"in{length}-out128-c{concurrency}-n{count}-seed{seed}"
    result = out / f"{name}.jsonl"
    if result.exists():
        raise RuntimeError(f"Refusing to overwrite {result}")
    command = [
        sys.executable, "-m", "sglang.benchmark.server_traffic", "--backend", "sglang",
        "--base-url", "http://127.0.0.1:31216", "--model", model, "--tokenizer", tokenizer,
        "--dataset-name", "random", "--dataset-path", str(dataset),
        "--random-input-len", str(length), "--random-output-len", "128",
        "--random-range-ratio", "1", "--tokenize-prompt", "--num-prompts", str(count),
        "--max-concurrency", str(concurrency), "--request-rate", "inf",
        "--temperature", "0", "--seed", str(seed), "--warmup-requests", "1",
        "--flush-cache", "--output-details", "--disable-tqdm", "--output-file", str(result),
    ]
    (out / f"{name}.command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
    with (out / f"{name}.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = [json.loads(line) for line in result.read_text().splitlines() if line.strip()]
    if len(rows) != 1:
        raise RuntimeError(f"Expected exactly one result in {result}")
    row = rows[0]
    if not (row["completed"] == count
            and row["input_lens"] == [length] * count
            and row["output_lens"] == [128] * count
            and len(row["errors"]) == count and not any(row["errors"])):
        raise RuntimeError(f"Incomplete or mismatched run: inspect {result}")
    print(name, row["output_throughput"], flush=True)
```

Retain failed runs and missing-run records when reporting a reproduction; do not summarize only successful seeds. Keep each run's mean and percentile metrics separate. The synthetic data and performance measurements provide no GPQA or other model-quality score.

### 5.6 Ascend A2 reference-length performance

On September 24, 2026, the same A2 hardware and runtime completed three official `sglang.benchmark.server_traffic` runs with **3500 input tokens and 1500 output tokens**, using seeds **1, 17, and 29**. Each run measured two requests at client concurrency 2. All **6/6 measured requests** completed with the exact planned token lengths and no request errors: 21000 input tokens and 9000 output tokens in total. Each run's one-request, 32-output-token warm-up is excluded from these counts.

The server used the section 5.5 launch command with `--context-length 9216` instead of 8192. Its other settings remained TP8, ModelSlim, BF16, memory fraction 0.97, KV limit 16384, maximum running requests 8, prefill chunk 128, maximum prefill tokens 4096, and graph capture and radix cache disabled. **Client concurrency 2 did not change the server's maximum of 8.** No draft model was used; the interactive selector's conservative default is unchanged.

The workload reused the 16 synthetic prompts from section 5.5. It matches only the A3 reference's token lengths, not its ShareGPT workload, concurrency 320, hardware, or EAGLE3 configuration. It does not validate A3 throughput or the reference's 50 ms TPOT target.

| Metric | Mean | Min–max |
| --- | --- | --- |
| Output throughput (tok/s) | 8.004 | 7.896–8.065 |
| Total throughput (tok/s) | 26.680 | 26.319–26.882 |
| Mean TTFT (ms) | 10317.118 | 10267.749–10365.114 |
| Mean TPOT (ms) | 243.163 | 241.222–246.570 |
| Mean E2E (s) | 374.818 | 371.957–379.927 |

These are arithmetic means and minimum–maximum values across the three run-level means or rates, not request extrema. Per-run percentiles are retained separately and are not averaged. Six measured requests provide a bounded performance observation, not a sustained-load or stability result.

To reproduce, generate `minimax-a2-perf/synthetic-prompts.json` using the data-creation portion of section 5.5.2, launch the server with context 9216, and run the following from that working directory. Use the same model/tokenizer paths as the server, and retain each JSONL and log, including failures:

```bash Command
set -euo pipefail
mkdir -p minimax-a2-reference-perf
for SEED in 1 17 29; do
  RESULT="minimax-a2-reference-perf/in3500-out1500-c2-n2-seed${SEED}.jsonl"
  test ! -e "$RESULT"
  python -m sglang.benchmark.server_traffic \
    --backend sglang --base-url http://127.0.0.1:31216 \
    --model /workspace/issue1215/model \
    --tokenizer /workspace/issue1215/metadata \
    --dataset-name random --dataset-path minimax-a2-perf/synthetic-prompts.json \
    --random-input-len 3500 --random-output-len 1500 --random-range-ratio 1 \
    --tokenize-prompt --num-prompts 2 --max-concurrency 2 \
    --request-rate inf --temperature 0 --seed "$SEED" \
    --warmup-requests 1 --flush-cache --output-details --disable-tqdm \
    --output-file "$RESULT" 2>&1 | tee "${RESULT%.jsonl}.log"
done
```

Check every result for `completed=2`, input lengths `[3500,3500]`, output lengths `[1500,1500]`, and two empty error entries before aggregating it. Verify server health after each run. A successful process exit alone is insufficient to establish those conditions.

### 5.7 Ascend A2 fixed 50-question GSM8K regression

On September 24, 2026, a **preselected 50-question deployment regression completed with 49/50 correct (98%)**, zero capped outputs, zero transport/protocol errors, and no missing or duplicate questions. This is a bounded GSM8K test subset, not full GSM8K accuracy, an EvalScope result, GPQA accuracy, or evidence of A3 parity.

The run used the same A2 hardware, W8A8 weights, and runtime as above. The server used context 9216, maximum running requests **2**, memory fraction 0.97, and KV limit 16384; all other launch settings matched section 5.6. The client submitted **one request at a time** to `/v1/chat/completions`, with `temperature=1.0`, `max_tokens=6144`, and generation seed `42 + original test row index`. The reasoning parser remained `minimax`; scoring used only final answer content.

The protocol was frozen before an independent three-question pilot:

1. Use the MIT-licensed [official GSM8K data at revision 3101c7d5072418e28b9008a6636bde82a006892c](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data). Take training rows 0–4 as five worked demonstrations.
2. Shuffle all 1319 test-row indices with Python `random.Random(20260924).shuffle`. Reserve the first three indices for the independent pilot and use the next 50, in order, for this regression. Do not include pilot answers in the result or select, replace, reorder, or drop questions based on observed answers.
3. Build a single user message by joining the five `Question: ...\nAnswer: ...` demonstrations with two newlines, then append the test question as `Question: ...\nAnswer:`. Preserve the training answers, including their worked solutions. Apply the deployed MiniMax chat template through the chat endpoint.
4. Before any generation, tokenize all 50 messages with the server and verify that each prompt plus the 6144-token output allowance fits context 9216. Submit each frozen question exactly once, with a per-request wall limit of 1800 seconds. Stop new submissions on a transport/protocol error; do not retry or resume a failed run.
5. Parse only final content using the pinned runtime's last-number rule: remove commas, find matches of `-?\d+\.?\d*`, and parse the last match numerically. Compare it with the gold answer parsed the same way. A missing number, wrong answer, length cap, or transport/protocol error scores zero. Keep the denominator fixed at 50; report an incomplete run as incomplete rather than a full score.

The selection can be reconstructed without model access:

```python Example
import random

indices = list(range(1319))
random.Random(20260924).shuffle(indices)
pilot_ids = indices[:3]       # Excluded from regression scoring.
regression_ids = indices[3:53]
assert len(set(regression_ids)) == 50
assert not set(pilot_ids).intersection(regression_ids)
```

| Check | Observed result |
| --- | --- |
| Unique completed questions | 50/50 |
| Correct final answers | 49/50 (98%) |
| Wrong final answers | 1 |
| Length-capped responses | 0 |
| Transport/protocol errors | 0 |
| Completion-token range | 292–2507 |

All 50 prompts passed preflight. The client elapsed time, including preflight, was 9444.598 seconds; it is not a per-request latency benchmark. The downloaded run's 172 manifest entries passed hash verification, and rescoring the preserved final answers with the declared parser reproduced 49/50. Preserve the frozen IDs, prompt hashes, parameters, every response, and raw SSE when reproducing the regression. This result tests the declared subset and parsing protocol; it does not establish full-dataset accuracy, long-context quality, sustained stability, or the verified A3 recipe's acceptance criteria.
