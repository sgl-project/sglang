---
title: "Environment Variables"
metatags:
    description: "Reference commonly used Ascend NPU environment variables for configuring SGLang runtime behavior."
---
SGLang supports various environment variables related to Ascend NPU that can be used to configure its runtime behavior.
This document provides a list of commonly used environment variables and aims to stay updated over time.

## Directly Used in SGLang

<table>
  <thead>
    <tr>
      <th>Environment Variable</th>
      <th>Description</th>
      <th>Default Value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>SGLANG_NPU_USE_MLAPO</code></td>
      <td>Adopts the <code>MLAPO</code> fusion operator in the attention <br/> preprocessing stage of the MLA model.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_USE_FIA_NZ</code></td>
      <td>Reshapes KV Cache for FIA NZ format.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_NPU_USE_FLASH_MLA</code></td>
      <td>Enables FlashMLA for target-model MLA attention during DSpark verification, such as Kimi-K3. Applies to eager execution and graph replay. Does not enable FlashMLA on draft workers or ordinary non-speculative decode.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>ASCEND_USE_PAGED_MTP</code></td>
      <td>Enables <code>paged_mtp_attention_decode</code> for draft-model MHA attention in DSpark, such as the Kimi-K3 DSpark draft model. Applies to eager execution and graph replay. Does not change target-model attention or ordinary non-speculative decode.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_NPU_USE_MULTI_STREAM</code></td>
      <td>Enables dual-stream computation of shared experts <br/> and routing experts in DeepSeek models.<br/> Enables dual-stream computation in DeepSeek DSA Indexer.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_NPU_FUSED_INDEXER_PREP</code></td>
      <td>Enables Triton-Ascend fused Q/K preprocessing (partial RoPE, 128-point Hadamard transform, and per-row INT8 dynamic quantization) with early TP query sharding for the DSA Lightning Indexer. Set to <code>1</code> to enable; defaults to separate CANN operators.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT</code></td>
      <td>Disable casting model weight tensor to a specific NPU <br/> ACL format.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT</code></td>
      <td>Set to <code>1</code> before server startup to enable fused MoE GMM1, SwiGLU and INT8 quantization for eligible W4A8 and W8A8 models on Ascend A2/A3. The default uses separate operations.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK</code></td>
      <td>The maximum number of dispatched tokens on each rank.</td>
      <td><code>128</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_SCHEDULER_SKIP_ALL_GATHER</code></td>
      <td>Skips the scheduler's cross-DP-rank metadata all-gather on every step. <br/> Safe only when every DP rank sees the same forward mode and token <br/> counts (balanced DP load); there is no startup guard for uneven load.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_ENABLE_OVERLAP_PLAN_STREAM</code></td>
      <td>Runs speculative batch-preparation kernels (draft-extend metadata, <br/> KV-location planning) on a dedicated stream, overlapped with other work. <br/> Incompatible with LoRA under EAGLE/NEXTN/EAGLE3 speculative decoding.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_USE_AG_AFTER_QLORA</code></td>
      <td>Delays the attention all-gather until after the low-rank Q projection, <br/> so fewer bytes are gathered. Requires a model with <code>q_lora_rank</code> and <br/> <code>{"--enable-attn-tp-input-scattered"}</code>. The scattered-input layout is <br/> disabled under attention DP, a MoE all-to-all backend, or prefill context <br/> parallelism, and only prefill (extend) batches use it; outside those <br/> conditions the variable has no effect.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_SET_CPU_AFFINITY</code></td>
      <td>Binds each TP rank's scheduler process to dedicated CPU cores, <br/> avoiding cross-core migration overhead.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_NPU_DCP_EXTEND_GATHER_PIECE_ROWS</code></td>
      <td>Under DCP, the most prefix rows one KV all-gather collective <br/> moves at a DSA extend, which bounds the gather scratch buffer.<br/> Set to <code>0</code> or less to gather the whole prefix at once.</td>
      <td><code>262144</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS</code></td>
      <td>Under DCP, a DSA extend with more new tokens than this gathers <br/> the prefix KV whatever the byte comparison says, because the <br/> query path's FP32 merge grows with the new tokens.</td>
      <td><code>4096</code></td>
    </tr>
  </tbody>
</table>

### Kimi-K3 speculative attention

Use these switches to optimize DSpark target verification and draft attention on Ascend NPUs.
Install a version of `sgl-kernel-npu` that exports `flash_mla`, `flash_mla_metadata`, and
`paged_mtp_attention_decode` from `sgl_kernel_npu.operators.attention` for your NPU.
Set the variables in the server environment on every rank before launching with
`--speculative-algorithm DSPARK`:

```bash
export SGLANG_NPU_USE_FLASH_MLA=1
export ASCEND_USE_PAGED_MTP=1
```

You can enable either kernel independently. To also avoid CPU sequence-length mirror and host
attention-parameter updates in these speculative paths, enable both kernels and set
`SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0`. Its default is `1`; the two kernel switches
alone do not disable CPU mirrors. Setting either kernel switch to `0` keeps the existing
attention path for that worker. The DeepSeek-V4 NPU attention backend also honors this switch
for DFlash-family speculative decoding (DFlash/DSpark verify) without the kernel switches
above, deriving all attention metadata from the device-side `seq_lens` instead.

## Profiling

Used by the built-in PyTorch Profiler — see
[Performance Profiling](/docs/hardware-platforms/ascend-npus/optimization/profiling).

<table>
  <thead>
    <tr>
      <th>Environment Variable</th>
      <th>Description</th>
      <th>Default Value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>SGLANG_TORCH_PROFILER_DIR</code></td>
      <td>Output directory for profiler trace files.</td>
      <td><code>/tmp</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_PROFILE_WITH_STACK</code></td>
      <td>Record Python call stacks in profiler traces. An explicit <code>false</code> here or in the API parameter disables it.</td>
      <td><code>true</code></td>
    </tr>
    <tr>
      <td><code>SGLANG_PROFILE_RECORD_SHAPES</code></td>
      <td>Record operator input shapes in profiler traces. An explicit <code>false</code> here or in the API parameter disables it.</td>
      <td><code>true</code></td>
    </tr>
  </tbody>
</table>

## Used in DeepEP Ascend

<table>
  <thead>
    <tr>
      <th>Environment Variable</th>
      <th>Description</th>
      <th>Default Value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS</code></td>
      <td>Enable long-sequence token pipelining in dispatch stage. Indicates <br/> the number of tokens transmitted per round on each rank.</td>
      <td><code>8192</code></td>
    </tr>
    <tr>
      <td><code>DEEPEP_NORMAL_LONG_SEQ_ROUND</code></td>
      <td>Enable long-sequence token pipelining in dispatch stage. Indicates <br/> the number of rounds transmitted on each rank.</td>
      <td><code>1</code></td>
    </tr>
    <tr>
      <td><code>DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ</code></td>
      <td>Enable long-sequence token pipelining in combine stage. <br/> The value <code>0</code> means disabled.</td>
      <td><code>0</code></td>
    </tr>
    <tr>
      <td><code>MOE_ENABLE_TOPK_NEG_ONE</code></td>
      <td>Needs to be enabled when the expert ID to be processed by <br/> DEEPEP contains -1.</td>
      <td><code>0</code></td>
    </tr>
    <tr>
      <td><code>DEEP_NORMAL_MODE_USE_INT8_QUANT</code></td>
      <td>
        <strong>Deprecated — will be removed in a future release.</strong>
        <br/>
        When set to <code>1</code>, quantizes intermediate activations to INT8 in
        <br/>the DeepEP dispatch operator during normal mode, reducing communication
        <br/>volume for W8A8-quantized MoE models. This variable will become a no-op.
        <br/>The quantization behavior will be inferred automatically.
      </td>
      <td><code>0</code></td>
    </tr>
    <tr>
      <td><code>DEEPEP_HCCL_BUFFSIZE</code></td>
      <td>Configures the HCCL buffer size (in MB) for the process groups used by <br/> DeepEP MoE All-to-All communication (the default group and <code>moe</code>-named <br/> groups), allowing the MoE communication buffer to be tuned independently from <br/> non-MoE groups. If unset, falls back to <code>HCCL_BUFFSIZE</code>, then to <code>200</code>. <br/> A larger buffer reduces All-to-All latency at the cost of more HBM usage.</td>
      <td><code>200</code></td>
    </tr>
  </tbody>
</table>

## Mooncake TENT and MemFabric

Set these variables on each prefill and decode service when you use Mooncake for PD KV cache transfer on A3 or 950PR/DT Series. This example uses SGLang's default `te` interface and enables TENT in the Mooncake library with `MC_USE_TENT`.

| Environment variable | Example value | Description |
| --- | --- | --- |
| `MC_USE_TENT` | `1` | Enables TENT mode in Mooncake. |
| `MC_TENT_CONF` | `/etc/sglang/memfabric_tent.json` | Path to the TENT JSON configuration readable by the service process. |
| `MF_PROTOCOL` | `device_sdma` (A3 Series), `device_urma` (950PR/DT Series with URMA) | Selects the MemFabric protocol for PD transfers. |
| `MF_TRANSFER_TIMEOUT` | `10000` | Sets the timeout in milliseconds for `quiesce()` to poll outstanding MemFabric transfers. Mooncake defaults to `10000`. |
| `ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE` | `true` | Enables the Ascend initialization path for Mooncake transfers in SGLang. |

See the [Mooncake PD setup](/docs/advanced_features/pd_disaggregation#mooncake-backend-with-tent-and-memfabric) for the launch environment and TENT configuration, and the [MemFabric transport reference](https://kvcache-ai.github.io/Mooncake/design/transfer-engine/transport/memfabric_transport.html#environment-variables) for Mooncake settings.

## Mooncake Store for HiCache L3

These settings apply to SGLang processes that use `--hicache-storage-backend mooncake` on Ascend NPU.

| Environment variable | Description |
| --- | --- |
| `MF_STORE_PROTOCOL` | Selects the MemFabric transport protocol and host-memory allocation mode when the Store JSON sets `protocol` to `ascend`. Use `device_sdma` for the A3 Series example or `device_urma` for a 950PR/DT Series deployment using URMA. In Mooncake `0.3.14`, an unset or empty value falls back to `MF_PROTOCOL`. |
| `SGLANG_HICACHE_MOONCAKE_REUSE_TE` | Allows reuse of a compatible existing Mooncake transfer engine. Defaults to `true`. Set to `0` to disable reuse. |
| `SGLANG_HICACHE_MOONCAKE_CONFIG_PATH` | Optional path to the Store client JSON configuration readable by the SGLang process. |

See [Mooncake Store deployment on Ascend NPU](/docs/advanced_features/hicache_best_practices#deployment-with-mooncake-on-ascend-npu) for the Store configuration and launch command.

## Others

<table>
  <thead>
    <tr>
      <th>Environment Variable</th>
      <th>Description</th>
      <th>Default Value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>TASK_QUEUE_ENABLE</code></td>
      <td>Used to control the optimization level of the dispatch queue<br/> for the task_queue operator. <a href="https://www.hiascend.com/document/detail/zh/Pytorch/730/comref/Envvariables/docs/zh/environment_variable_reference/TASK_QUEUE_ENABLE.md">Detail</a></td>
      <td><code>1</code></td>
    </tr>
    <tr>
      <td><code>INF_NAN_MODE_ENABLE</code></td>
      <td>Controls whether the chip uses saturation mode or INF_NAN mode. <a href="https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/800alpha001/apiref/envref/envref_07_0056.html">Detail</a></td>
      <td><code>1</code></td>
    </tr>
    <tr>
      <td><code>STREAMS_PER_DEVICE</code></td>
      <td>Configures the maximum number of streams for the stream pool. <a href="https://www.hiascend.com/document/detail/zh/Pytorch/720/comref/Envvariables/Envir_041.html">Detail</a></td>
      <td><code>32</code></td>
    </tr>
    <tr>
      <td><code>PYTORCH_NPU_ALLOC_CONF</code></td>
      <td>Controls the behavior of the cache allocator. <br/>This variable changes memory usage and may cause performance fluctuations. <a href="https://www.hiascend.com/document/detail/zh/Pytorch/700/comref/Envvariables/Envir_012.html">Detail</a></td>
      <td></td>
    </tr>
    <tr>
      <td><code>ASCEND_MF_STORE_URL</code></td>
      <td>The address of config store in MemFabric during PD separation, <br/>which is generally set to the IP address of the P primary node<br/> with an arbitrary port number.</td>
      <td></td>
    </tr>
    <tr>
      <td><code>ASCEND_LAUNCH_BLOCKING</code></td>
      <td>Controls whether synchronous mode is enabled during operator execution. <a href="https://www.hiascend.com/document/detail/zh/Pytorch/710/comref/Envvariables/Envir_006.html">Detail</a></td>
      <td><code>0</code></td>
    </tr>
    <tr>
      <td><code>HCCL_OP_EXPANSION_MODE</code></td>
      <td>Configures the expansion position for communication algorithm scheduling. <a href="https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/800alpha001/apiref/envref/envref_07_0094.html">Detail</a></td>
      <td></td>
    </tr>
    <tr>
      <td><code>HCCL_BUFFSIZE</code></td>
      <td>Controls the size of the buffer area for shared data between two NPUs. <br/>The unit is MB, and the value must be greater than or equal to 1. <a href="https://www.hiascend.com/document/detail/zh/Pytorch/60RC3/ptmoddevg/trainingmigrguide/performance_tuning_0047.html">Detail</a></td>
      <td><code>200</code></td>
    </tr>
    <tr>
      <td><code>HCCL_SOCKET_IFNAME</code></td>
      <td>Configures the name of the network card used by the Host <br/>during HCCL initialization. <a href="https://www.hiascend.com/document/detail/zh/canncommercial/81RC1/apiref/envvar/envref_07_0075.html">Detail</a></td>
      <td></td>
    </tr>
    <tr>
      <td><code>GLOO_SOCKET_IFNAME</code></td>
      <td>Configures the network interface name for GLOO communication.</td>
      <td></td>
    </tr>
  </tbody>
</table>
