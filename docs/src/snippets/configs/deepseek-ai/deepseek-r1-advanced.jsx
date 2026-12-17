// Migrated from legacy deepseek-r1-advanced-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  const lookupData = {
  "model": "deepseek-r1",
  "version": "v0.5.6",
  "ui_options": {
    "hardware": [
      {
        "id": "b200",
        "label": "B200",
        "default": true
      },
      {
        "id": "b300",
        "label": "B300",
        "default": false
      },
      {
        "id": "h200",
        "label": "H200",
        "default": false
      },
      {
        "id": "mi300x",
        "label": "MI300X",
        "default": false
      },
      {
        "id": "mi325x",
        "label": "MI325X",
        "default": false
      },
      {
        "id": "mi355x",
        "label": "MI355X",
        "default": false
      }
    ],
    "quantization": [
      {
        "id": "fp8",
        "label": "FP8",
        "default": true
      },
      {
        "id": "fp4",
        "label": "FP4",
        "default": false
      }
    ],
    "scenario": [
      {
        "id": "low-latency",
        "label": "Low Latency",
        "subtitle": "Concurrency 4-8",
        "default": true
      },
      {
        "id": "high-throughput",
        "label": "High Throughput",
        "subtitle": "Concurrency 16-128",
        "default": false
      }
    ],
    "gpu_count": [
      {
        "id": 4,
        "label": "4 GPUs",
        "default": false
      },
      {
        "id": 8,
        "label": "8 GPUs",
        "default": true
      }
    ]
  },
  "configs": [
    {
      "hardware": "b200",
      "quantization": "fp4",
      "gpu_count": 4,
      "scenario": "low-latency",
      "parameters": {
        "model_path": "nvidia/DeepSeek-R1-0528-FP4-v2",
        "tensor_parallel_size": 4,
        "cuda_graph_max_bs_decode": 256,
        "max_running_requests": 256,
        "mem_fraction_static": 0.85,
        "ep_size": 4,
        "scheduler_recv_interval": 10,
        "enable_symm_mem": true,
        "stream_interval": 10
      }
    },
    {
      "hardware": "b200",
      "quantization": "fp4",
      "gpu_count": 4,
      "scenario": "high-throughput",
      "parameters": {
        "model_path": "nvidia/DeepSeek-R1-0528-FP4-v2",
        "tensor_parallel_size": 4,
        "cuda_graph_max_bs_decode": 256,
        "max_running_requests": 256,
        "mem_fraction_static": 0.85,
        "ep_size": 4,
        "scheduler_recv_interval": 30,
        "enable_symm_mem": true,
        "stream_interval": 10
      }
    },
    {
      "hardware": "b200",
      "quantization": "fp4",
      "gpu_count": 8,
      "scenario": "low-latency",
      "parameters": {
        "model_path": "nvidia/DeepSeek-R1-0528-FP4-v2",
        "tensor_parallel_size": 8,
        "cuda_graph_max_bs_decode": 256,
        "max_running_requests": 256,
        "mem_fraction_static": 0.85,
        "kv_cache_dtype": "fp8_e4m3",
        "chunked_prefill_size": 16384,
        "ep_size": 8,
        "scheduler_recv_interval": 10,
        "enable_symm_mem": true,
        "stream_interval": 10
      }
    },
    {
      "hardware": "b200",
      "quantization": "fp4",
      "gpu_count": 8,
      "scenario": "high-throughput",
      "parameters": {
        "model_path": "nvidia/DeepSeek-R1-0528-FP4-v2",
        "tensor_parallel_size": 8,
        "cuda_graph_max_bs_decode": 256,
        "max_running_requests": 256,
        "mem_fraction_static": 0.85,
        "kv_cache_dtype": "fp8_e4m3",
        "chunked_prefill_size": 16384,
        "ep_size": 8,
        "scheduler_recv_interval": 30,
        "enable_symm_mem": true,
        "stream_interval": 10
      }
    },
    {
      "hardware": "b200",
      "quantization": "fp8",
      "gpu_count": 8,
      "scenario": "low-latency",
      "parameters": {
        "env_vars": "SGLANG_ENABLE_JIT_DEEPGEMM=false",
        "model_path": "deepseek-ai/DeepSeek-R1-0528",
        "tensor_parallel_size": 8,
        "cuda_graph_max_bs_decode": 128,
        "max_running_requests": 128,
        "mem_fraction_static": 0.82,
        "kv_cache_dtype": "fp8_e4m3",
        "chunked_prefill_size": 32768,
        "max_prefill_tokens": 32768,
        "scheduler_recv_interval": 10,
        "stream_interval": 30,
        "fp8_gemm_backend": "flashinfer_trtllm"
      }
    },
    {
      "hardware": "b200",
      "quantization": "fp8",
      "gpu_count": 8,
      "scenario": "high-throughput",
      "parameters": {
        "env_vars": "SGLANG_ENABLE_JIT_DEEPGEMM=false",
        "model_path": "deepseek-ai/DeepSeek-R1-0528",
        "tensor_parallel_size": 8,
        "cuda_graph_max_bs_decode": 128,
        "max_running_requests": 128,
        "mem_fraction_static": 0.82,
        "kv_cache_dtype": "fp8_e4m3",
        "chunked_prefill_size": 32768,
        "max_prefill_tokens": 32768,
        "scheduler_recv_interval": 30,
        "stream_interval": 30,
        "fp8_gemm_backend": "flashinfer_trtllm"
      }
    },
    {
      "hardware": "b300",
      "quantization": "fp8",
      "gpu_count": 8,
      "scenario": "low-latency",
      "parameters": {
        "model_path": "deepseek-ai/DeepSeek-R1-0528",
        "tensor_parallel_size": 8,
        "kv_cache_dtype": "fp8_e4m3",
        "attention_backend": "flashinfer",
        "enforce_disable_flashinfer_allreduce_fusion": true,
        "enable_symm_mem": true
      }
    },
    {
      "hardware": "b300",
      "quantization": "fp8",
      "gpu_count": 8,
      "scenario": "high-throughput",
      "parameters": {
        "model_path": "deepseek-ai/DeepSeek-R1-0528",
        "tensor_parallel_size": 8,
        "kv_cache_dtype": "fp8_e4m3",
        "attention_backend": "flashinfer",
        "enforce_disable_flashinfer_allreduce_fusion": true,
        "enable_symm_mem": true
      }
    },
    {
      "hardware": "b300",
      "quantization": "fp4",
      "gpu_count": 8,
      "scenario": "low-latency",
      "parameters": {
        "model_path": "nvidia/DeepSeek-R1-0528-FP4-v2",
        "tensor_parallel_size": 8,
        "kv_cache_dtype": "fp8_e4m3",
        "attention_backend": "flashinfer",
        "enforce_disable_flashinfer_allreduce_fusion": true,
        "moe_runner_backend": "flashinfer_cutlass",
        "mem_fraction_static": 0.85,
        "enable_symm_mem": true
      }
    },
    {
      "hardware": "b300",
      "quantization": "fp4",
      "gpu_count": 8,
      "scenario": "high-throughput",
      "parameters": {
        "model_path": "nvidia/DeepSeek-R1-0528-FP4-v2",
        "tensor_parallel_size": 8,
        "kv_cache_dtype": "fp8_e4m3",
        "attention_backend": "flashinfer",
        "enforce_disable_flashinfer_allreduce_fusion": true,
        "moe_runner_backend": "flashinfer_cutlass",
        "mem_fraction_static": 0.85,
        "enable_symm_mem": true
      }
    },
    {
      "hardware": "h200",
      "quantization": "fp8",
      "gpu_count": 8,
      "scenario": "low-latency",
      "parameters": {
        "model_path": "deepseek-ai/DeepSeek-R1-0528",
        "trust_remote_code": true,
        "tensor_parallel_size": 8,
        "disable_radix_cache": true,
        "max_running_requests": 256,
        "cuda_graph_max_bs_decode": 256,
        "chunked_prefill_size": 32768,
        "max_prefill_tokens": 32768,
        "mem_fraction_static": 0.82,
        "attention_backend": "flashinfer",
        "stream_interval": 10,
        "decode_log_interval": 1
      }
    },
    {
      "hardware": "h200",
      "quantization": "fp8",
      "gpu_count": 8,
      "scenario": "high-throughput",
      "parameters": {
        "model_path": "deepseek-ai/DeepSeek-R1-0528",
        "trust_remote_code": true,
        "tensor_parallel_size": 8,
        "disable_radix_cache": true,
        "max_running_requests": 512,
        "cuda_graph_max_bs_decode": 512,
        "chunked_prefill_size": 32768,
        "max_prefill_tokens": 32768,
        "mem_fraction_static": 0.82,
        "attention_backend": "flashinfer",
        "stream_interval": 10,
        "decode_log_interval": 1
      }
    },
    {
      "hardware": "mi300x",
      "quantization": "fp8",
      "gpu_count": 8,
      "scenario": "low-latency",
      "parameters": {
        "env_vars": "SGLANG_USE_AITER=1 SGLANG_AITER_MLA_PERSIST=1",
        "model_path": "deepseek-ai/DeepSeek-R1-0528",
        "trust_remote_code": true,
        "tensor_parallel_size": 8,
        "mem_fraction_static": 0.8,
        "cuda_graph_max_bs_decode": 128,
        "chunked_prefill_size": 131072,
        "max_prefill_tokens": 131072,
        "kv_cache_dtype": "fp8_e4m3",
        "attention_backend": "aiter",
        "disable_radix_cache": true
      }
    },
    {
      "hardware": "mi300x",
      "quantization": "fp8",
      "gpu_count": 8,
      "scenario": "high-throughput",
      "parameters": {
        "env_vars": "SGLANG_USE_AITER=1 SGLANG_AITER_MLA_PERSIST=1",
        "model_path": "deepseek-ai/DeepSeek-R1-0528",
        "trust_remote_code": true,
        "tensor_parallel_size": 8,
        "mem_fraction_static": 0.8,
        "cuda_graph_max_bs_decode": 512,
        "chunked_prefill_size": 131072,
        "max_prefill_tokens": 131072,
        "kv_cache_dtype": "fp8_e4m3",
        "attention_backend": "aiter",
        "disable_radix_cache": true
      }
    },
    {
      "hardware": "mi325x",
      "quantization": "fp8",
      "gpu_count": 8,
      "scenario": "low-latency",
      "parameters": {
        "env_vars": "SGLANG_USE_AITER=1 SGLANG_AITER_MLA_PERSIST=1",
        "model_path": "deepseek-ai/DeepSeek-R1-0528",
        "trust_remote_code": true,
        "tensor_parallel_size": 8,
        "mem_fraction_static": 0.8,
        "cuda_graph_max_bs_decode": 128,
        "chunked_prefill_size": 131072,
        "max_prefill_tokens": 131072,
        "kv_cache_dtype": "fp8_e4m3",
        "attention_backend": "aiter",
        "disable_radix_cache": true
      }
    },
    {
      "hardware": "mi325x",
      "quantization": "fp8",
      "gpu_count": 8,
      "scenario": "high-throughput",
      "parameters": {
        "env_vars": "SGLANG_USE_AITER=1 SGLANG_AITER_MLA_PERSIST=1",
        "model_path": "deepseek-ai/DeepSeek-R1-0528",
        "trust_remote_code": true,
        "tensor_parallel_size": 8,
        "mem_fraction_static": 0.8,
        "cuda_graph_max_bs_decode": 512,
        "chunked_prefill_size": 131072,
        "max_prefill_tokens": 131072,
        "kv_cache_dtype": "fp8_e4m3",
        "attention_backend": "aiter",
        "disable_radix_cache": true
      }
    },
    {
      "hardware": "mi355x",
      "quantization": "fp8",
      "gpu_count": 8,
      "scenario": "low-latency",
      "parameters": {
        "env_vars": "SGLANG_USE_AITER=1 RCCL_MSCCL_ENABLE=0 ROCM_QUICK_REDUCE_QUANTIZATION=INT4",
        "model_path": "deepseek-ai/DeepSeek-R1-0528",
        "trust_remote_code": true,
        "tensor_parallel_size": 8,
        "mem_fraction_static": 0.8,
        "disable_radix_cache": true,
        "chunked_prefill_size": 196608,
        "max_prefill_tokens": 196608,
        "cuda_graph_max_bs_decode": 128,
        "attention_backend": "aiter",
        "kv_cache_dtype": "fp8_e4m3"
      }
    },
    {
      "hardware": "mi355x",
      "quantization": "fp8",
      "gpu_count": 8,
      "scenario": "high-throughput",
      "parameters": {
        "env_vars": "SGLANG_USE_AITER=1 RCCL_MSCCL_ENABLE=0 ROCM_QUICK_REDUCE_QUANTIZATION=INT4",
        "model_path": "deepseek-ai/DeepSeek-R1-0528",
        "trust_remote_code": true,
        "tensor_parallel_size": 8,
        "mem_fraction_static": 0.8,
        "disable_radix_cache": true,
        "chunked_prefill_size": 196608,
        "max_prefill_tokens": 196608,
        "cuda_graph_max_bs_decode": 512,
        "attention_backend": "aiter",
        "kv_cache_dtype": "fp8_e4m3"
      }
    },
    {
      "hardware": "mi355x",
      "quantization": "fp4",
      "gpu_count": 8,
      "scenario": "low-latency",
      "parameters": {
        "env_vars": "SGLANG_USE_AITER=1 ROCM_QUICK_REDUCE_QUANTIZATION=INT4",
        "model_path": "deepseek-ai/DeepSeek-R1-0528",
        "trust_remote_code": true,
        "tensor_parallel_size": 8,
        "mem_fraction_static": 0.8,
        "disable_radix_cache": true,
        "chunked_prefill_size": 196608,
        "max_prefill_tokens": 196608,
        "cuda_graph_max_bs_decode": 128,
        "attention_backend": "aiter",
        "kv_cache_dtype": "fp8_e4m3"
      }
    },
    {
      "hardware": "mi355x",
      "quantization": "fp4",
      "gpu_count": 8,
      "scenario": "high-throughput",
      "parameters": {
        "env_vars": "SGLANG_USE_AITER=1 ROCM_QUICK_REDUCE_QUANTIZATION=INT4",
        "model_path": "deepseek-ai/DeepSeek-R1-0528",
        "trust_remote_code": true,
        "tensor_parallel_size": 8,
        "mem_fraction_static": 0.8,
        "disable_radix_cache": true,
        "chunked_prefill_size": 196608,
        "max_prefill_tokens": 196608,
        "cuda_graph_max_bs_decode": 512,
        "attention_backend": "aiter",
        "kv_cache_dtype": "fp8_e4m3"
      }
    }
  ],
  "validation": [
    {
      "hardware": "h200",
      "quantization": "fp4",
      "error": "FP4 is only available for B200/B300 hardware. Please select FP8 quantization."
    }
  ]
};

const fieldToFlag = {
  model_path: 'model-path',
  trust_remote_code: 'trust-remote-code',
  tensor_parallel_size: 'tp',
  data_parallel_size: 'dp',
  ep_size: 'ep-size',
  cuda_graph_max_bs_decode: 'cuda-graph-max-bs-decode',
  max_running_requests: 'max-running-requests',
  mem_fraction_static: 'mem-fraction-static',
  kv_cache_dtype: 'kv-cache-dtype',
  chunked_prefill_size: 'chunked-prefill-size',
  max_prefill_tokens: 'max-prefill-tokens',
  scheduler_recv_interval: 'scheduler-recv-interval',
  enable_symm_mem: 'enable-symm-mem',
  enforce_disable_flashinfer_allreduce_fusion: 'enforce-disable-flashinfer-allreduce-fusion',
  disable_radix_cache: 'disable-radix-cache',
  attention_backend: 'attention-backend',
  moe_runner_backend: 'moe-runner-backend',
  stream_interval: 'stream-interval',
  quantization: 'quantization',
  decode_log_interval: 'decode-log-interval',
  fp8_gemm_backend: 'fp8-gemm-backend',
};

const findConfig = (hardware, quantization, gpuCount, scenario) => {
  const match = lookupData.configs.find((entry) => {
    const hardwareMatch = entry.hardware === hardware;
    const quantizationMatch = entry.quantization === quantization;
    const gpuCountMatch = !entry.gpu_count || entry.gpu_count === Number.parseInt(gpuCount, 10);
    const scenarioMatch = entry.scenario === scenario;
    return hardwareMatch && quantizationMatch && gpuCountMatch && scenarioMatch;
  });
  return match ? match.parameters : null;
};

const getAvailableGpuCounts = (hardware, quantization) => {
  const entries = lookupData.configs.filter(
    (entry) => entry.hardware === hardware && entry.quantization === quantization
  );
  const gpuCounts = [...new Set(entries.map((entry) => entry.gpu_count))].filter(Boolean);
  return gpuCounts.length > 0 ? gpuCounts.sort((a, b) => a - b) : [8];
};

const generateCommandFromConfig = (config) => {
  if (!config) {
    return '# Error: Configuration not found';
  }

  let command = '';
  if (config.env_vars) {
    command = `${config.env_vars} `;
  }

  command += 'python3 -m sglang.launch_server \\\n';
  command += `  --model-path ${config.model_path}`;

  for (const [key, value] of Object.entries(config)) {
    if (key === 'model_path' || key === 'env_vars') {
      continue;
    }

    const flagName = fieldToFlag[key];
    if (!flagName) {
      continue;
    }

    if (typeof value === 'boolean') {
      if (value) {
        command += ` \\\n  --${flagName}`;
      }
      continue;
    }

    command += ` \\\n  --${flagName} ${value}`;
  }

  return command;
};

const validateSelection = (hardware, quantization) => {
  for (const rule of lookupData.validation || []) {
    const hardwareMatch = Array.isArray(rule.hardware)
      ? rule.hardware.includes(hardware)
      : rule.hardware === hardware;
    const quantizationMatch = Array.isArray(rule.quantization)
      ? rule.quantization.includes(quantization)
      : rule.quantization === quantization;
    if (hardwareMatch && quantizationMatch) {
      return rule.error;
    }
  }
  return null;
};

const resolveItems = (option, values) =>
  typeof option.getDynamicItems === 'function' ? option.getDynamicItems(values) : option.items;

  const uiOptions = lookupData.ui_options;
  const options = {
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      items: uiOptions.hardware
        .filter((option) =>
          ['b200', 'b300', 'h200', 'mi300x', 'mi325x', 'mi355x'].includes(option.id)
        )
        .map((option) => ({
          id: option.id,
          label: option.label,
          default: option.id === 'b200',
        })),
    },
    quantization: {
      name: 'quantization',
      title: 'Quantization',
      getDynamicItems: (values) =>
        uiOptions.quantization.map((option) => {
          const fp4Disabled = ['h200', 'mi300x', 'mi325x'].includes(values.hardware) && option.id === 'fp4';
          return {
            id: option.id,
            label: option.label,
            default:
              ['h200', 'mi300x', 'mi325x'].includes(values.hardware)
                ? option.id === 'fp8'
                : option.default,
            disabled: fp4Disabled,
            disabledReason: fp4Disabled ? 'FP4 not supported on H200, MI300X, MI325X' : '',
          };
        }),
    },
    gpuCount: {
      name: 'gpuCount',
      title: 'GPU Count',
      getDynamicItems: (values) => {
        const availableGpuCounts = getAvailableGpuCounts(values.hardware, values.quantization);
        const allGpuCounts = uiOptions.gpu_count.map((option) =>
          typeof option.id === 'number' ? option.id : Number.parseInt(option.id, 10)
        );
        const defaultGpuCount = Math.max(...availableGpuCounts);

        return allGpuCounts.map((count) => ({
          id: String(count),
          label: `${count} GPUs`,
          default: count === defaultGpuCount,
          disabled: !availableGpuCounts.includes(count),
          disabledReason: availableGpuCounts.includes(count)
            ? ''
            : `${count} GPUs not available for ${values.hardware.toUpperCase()} ${values.quantization.toUpperCase()}`,
        }));
      },
    },
    scenario: {
      name: 'scenario',
      title: 'Scenario',
      items: uiOptions.scenario.map((option) => ({
        id: option.id,
        label: option.label,
        subtitle: option.subtitle,
        default: option.default,
      })),
    },
  };

  const getInitialState = () => {
    const initialState = {};
    for (const [key, option] of Object.entries(options)) {
      const items = resolveItems(option, initialState) || [];
      const fallback =
        items.find((item) => item.default && !item.disabled) ||
        items.find((item) => !item.disabled) ||
        items[0];
      initialState[key] = fallback ? fallback.id : '';
    }
    return initialState;
  };

  const generateCommand = (vals) => {
    const validationError = validateSelection(vals.hardware, vals.quantization);
    if (validationError) {
      return `# Error: ${validationError}`;
    }

    const config = findConfig(
      vals.hardware,
      vals.quantization,
      vals.gpuCount || '8',
      vals.scenario
    );
    if (!config) {
      return `# Error: No configuration found for:
# Hardware: ${vals.hardware}
# Quantization: ${vals.quantization}
# GPU Count: ${vals.gpuCount}
# Scenario: ${vals.scenario}
# This combination is not yet supported.`;
    }

    return generateCommandFromConfig(config);
  };

  const HW_CATALOG = {"b300":{"vendor":"blackwell","label":"B300","vram":"288GB"},"gb300":{"vendor":"blackwell","label":"GB300","vram":"288GB"},"b200":{"vendor":"blackwell","label":"B200","vram":"192GB"},"gb200":{"vendor":"blackwell","label":"GB200","vram":"192GB"},"b200_b300":{"vendor":"blackwell","label":"B200/B300","vram":"192-288GB"},"gb200_gb300":{"vendor":"blackwell","label":"GB200/GB300","vram":"192-288GB"},"rtx-spark":{"vendor":"blackwell","label":"RTX Spark","vram":"128GB"},"h200":{"vendor":"hopper","label":"H200","vram":"141GB"},"h100":{"vendor":"hopper","label":"H100","vram":"80GB"},"h20":{"vendor":"hopper","label":"H20-3e","vram":"141GB"},"hopper":{"vendor":"hopper","label":"Hopper","vram":"H100/H200"},"l40s":{"vendor":"ada","label":"L40S","vram":"48GB"},"a100":{"vendor":"ampere","label":"A100","vram":"80GB"},"mi300x":{"vendor":"amd","label":"MI300X","vram":"192GB"},"mi325x":{"vendor":"amd","label":"MI325X","vram":"256GB"},"mi350x":{"vendor":"amd","label":"MI350X","vram":"288GB"},"mi355x":{"vendor":"amd","label":"MI355X","vram":"288GB"},"a2":{"vendor":"npu","label":"Ascend A2","vram":"32GB"},"a3":{"vendor":"npu","label":"Ascend A3","vram":"64GB/die"},"ascend-a3":{"vendor":"npu","label":"Ascend A3","vram":"64GB/die"},"ascend_a3":{"vendor":"npu","label":"A3 Series","vram":"64GB/die"},"ascend-a5":{"vendor":"npu","label":"Ascend A5","vram":"128GB"},"arc_b":{"vendor":"intel","label":"BMG","vram":"GPU"},"xeon":{"vendor":"intel","label":"Xeon","vram":"CPU"},"tpu-v6e":{"vendor":"tpu","label":"TPU v6e","vram":"32GB"},"tpu-v7x":{"vendor":"tpu","label":"TPU v7x","vram":"192GB"}};
  const normalizeHwEntry = (item) => {
    const base = HW_CATALOG[item.id] || { vendor: "nvidia", label: item.label || item.id, vram: "" };
    const s = String(item.label || "").trim();
    const countNode = /^([A-Za-z0-9-]+)\s*[×x]\s*(\d+)\s*\(([^)]+)\)$/.exec(s);
    let label = base.label;
    let vram = base.vram;
    if (countNode) {
      label = countNode[1];
      vram = `×${countNode[2]}, ${countNode[3]}`;
    } else {
      const countOnly = /^([A-Za-z0-9-]+)\s*[×x]\s*(\d+)$/.exec(s);
      if (countOnly) {
        label = countOnly[1];
        vram = `×${countOnly[2]}`;
      } else if (s.includes("/")) {
        label = s;
        vram = item.id === "b200" ? "192GB" : (s === base.label ? base.vram : "");
      } else if (s === "A3 Series") {
        label = "A3 Series";
      }
    }
    return {
      id: item.id,
      vendor: base.vendor,
      label,
      vram,
      ...(item.description ? { description: item.description } : {}),
    };
  };
  const normalizeTitle = (title) =>
    typeof title === "string" ? title.replace(/^Speculative Decoding\b/, "Speculative").trim() : title;
  const toLegacy = (sel) => ({ ...sel, hardware: sel.hw });
  const fromLegacy = (vals) => {
    const { hardware, ...rest } = vals;
    return { ...rest, hw: hardware };
  };
  const mapOptionItem = (it) => {
    const outItem = {
      id: it.id,
      label: it.label,
      ...(it.subtitle ? { subtitle: it.subtitle } : {}),
      ...(it.description ? { description: it.description } : {}),
      ...(it.default ? { default: true } : {}),
      ...(it.required ? { required: true } : {}),
    };
    if (typeof it.disabledWhen === "function") {
      outItem.disabled = (sel) => Boolean(it.disabledWhen(toLegacy(sel)));
    } else if (it.xeonOnly) {
      outItem.disabled = (sel) => sel.hw !== "xeon";
      outItem.disableReason = it.disabledReason || "Available only on Xeon CPU";
    } else if (it.disabled) {
      outItem.disabled = true;
    }
    if (it.disabledReason && !outItem.disableReason) {
      outItem.disableReason = it.disabledReason;
    }
    return outItem;
  };

  const rawOptions = options;
  const initLegacy = typeof getInitialState === "function" ? getInitialState() : {};
  const hwOpt = rawOptions.hardware;
  const hwStaticItems = hwOpt
    ? (typeof hwOpt.getDynamicItems === "function" ? hwOpt.getDynamicItems(initLegacy) : (hwOpt.items || []))
    : [];
  const supportedHardware = hwStaticItems.map((it) => it.id);
  const hardware = hwStaticItems.map((it) => {
    const entry = normalizeHwEntry(it);
    if (hwOpt && typeof hwOpt.getDynamicItems === "function") {
      entry.disabled = (sel) => {
        const hit = hwOpt.getDynamicItems(toLegacy(sel)).find((x) => x.id === it.id);
        return hit ? Boolean(hit.disabled) : false;
      };
      entry.disableReason = (sel) => {
        const hit = hwOpt.getDynamicItems(toLegacy(sel)).find((x) => x.id === it.id);
        return (hit && hit.disabledReason) || "";
      };
    }
    return entry;
  });

  const matchDims = Object.entries(rawOptions)
    .filter(([key]) => key !== "hardware")
    .map(([key, opt]) => {
      const dim = {
        id: opt.name || key,
        title: typeof opt.getTitle === "function"
          ? (sel) => normalizeTitle(opt.getTitle(toLegacy(sel)))
          : normalizeTitle(opt.title),
      };
      if (opt.type === "checkbox") dim.kind = "multi";
      else if (opt.type === "text") {
        dim.kind = "text";
        dim.default = opt.default ?? "";
        if (opt.placeholder) dim.placeholder = opt.placeholder;
      }
      if (typeof opt.getValue === "function") {
        dim.getValue = (sel) => opt.getValue(toLegacy(sel));
      }
      if (typeof opt.condition === "function") {
        dim.showWhen = (sel) => Boolean(opt.condition(toLegacy(sel)));
      }
      if (typeof opt.getDynamicItems === "function") {
        dim.options = (sel) => (opt.getDynamicItems(toLegacy(sel)) || []).map(mapOptionItem);
      } else if (opt.type !== "text") {
        dim.options = (opt.items || []).map(mapOptionItem);
      }
      return dim;
    });

  const applyLegacyRadio = (optionName, value, prev) => ((prev) => {
      const next = { ...prev, [optionName]: value };
      for (const [key, option] of Object.entries(options)) {
        if (typeof option.getDynamicItems !== 'function') {
          continue;
        }
        const items = option.getDynamicItems(next);
        const current = items.find((item) => item.id === next[key]);
        if (!current || current.disabled) {
          const fallback =
            items.find((item) => item.default && !item.disabled) ||
            items.find((item) => !item.disabled);
          if (fallback) {
            next[key] = fallback.id;
          }
        }
      }
      return next;
    })(prev);

  return {
    modelName: "DeepSeek-R1",
    pickerId: "advanced",
    syncHash: false,
    supportedHardware,
    hardware,
    runModes: ["python"],
    defaultSelection: fromLegacy(initLegacy),
    matchDims,
    cells: [],
    
    normalizeSelection: (next, dimId, nextVal, prev) => {
      const prevLegacy = toLegacy(prev || next);
      let vals = toLegacy(next);
      if (dimId) {
        const legacyDim = dimId === "hw" ? "hardware" : dimId;
        const spec = matchDims.find((d) => d.id === dimId);
        if (!spec || (spec.kind !== "multi" && spec.kind !== "text")) {
          vals = applyLegacyRadio(legacyDim, nextVal, prevLegacy);
        }
      }
      
      // Reset hidden-row picks that fell out of condition (e.g. kimi-k26 / kimi-k27-code).
      for (const [k, opt] of Object.entries(rawOptions)) {
        if (k === "hardware" || opt.type === "checkbox" || opt.type === "text") continue;
        if (typeof opt.condition === "function" && !opt.condition(vals)) {
          const items = typeof opt.getDynamicItems === "function" ? opt.getDynamicItems(vals) : (opt.items || []);
          const fallback = items.find((it) => it.default && !it.disabled) || items.find((it) => !it.disabled);
          if (fallback && vals[k] !== fallback.id) vals = { ...vals, [k]: fallback.id };
        }
      }
      return fromLegacy(vals);
    },
    resolveCommand: (sel) => generateCommand(toLegacy(sel)),
  };
})();
