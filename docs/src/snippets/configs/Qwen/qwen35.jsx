// Migrated from legacy qwen35-deployment.jsx to unified <Deployment /> config.
export const config = (() => {
  // Qwen3.5 Configuration Generator
  //
  // MoE models (Gated Delta Networks + sparse MoE, hybrid architecture):
  //   397B-A17B, 122B-A10B, 35B-A3B
  //
  // Dense models (Gated Delta Networks + full attention, hybrid architecture):
  //   27B, 9B, 4B, 2B, 0.8B
  //
  // GPU requirements (BF16):
  //   397B-A17B: H100 tp=16 (2 nodes), H200 tp=8, B200 tp=8, B300 tp=8, GB200 tp=8 (2 nodes, 4 GPUs/node), GB300 tp=8 (2 nodes, 4 GPUs/node), MI300X tp=8, MI325X tp=4, MI355X tp=4
  //   122B-A10B: H100 tp=4,  H200 tp=4, B200 tp=2, B300 tp=2, GB200 tp=2, GB300 tp=2, MI300X tp=2, MI325X tp=1, MI355X tp=1
  //   35B-A3B:   H100 tp=1 (tp=2 w/ MTP), H200 tp=1, B200 tp=1, B300 tp=1, GB200 tp=1, GB300 tp=1, MI300X tp=1, MI325X tp=1, MI355X tp=1
  //   27B:       H100 tp=1 (tp=2 w/ MTP); tp=1 on all other hardware
  //   9B/4B/2B/0.8B: tp=1 on all hardware (including MI300X, MI325X, MI355X)
  //
  // GPU requirements (FP8, where available):
  //   397B-A17B: H100 tp=8, H200 tp=8 ep=8, B200 tp=4, B300 tp=4, GB200 tp=4, GB300 tp=4, MI300X tp=4, MI325X tp=2, MI355X tp=2 (tp=4 with HiCache, the long-context agentic recipe)
  //   122B-A10B: H100 tp=2 (tp=4 w/ MTP), H200 tp=2, B200 tp=1, B300 tp=1, GB200 tp=1, GB300 tp=1, MI300X tp=1, MI325X tp=1, MI355X tp=1
  //   35B-A3B:   H100 tp=1, H200 tp=1, B200 tp=1, B300 tp=1, GB200 tp=1, GB300 tp=1, MI300X tp=1, MI325X tp=1, MI355X tp=1
  //   27B:       tp=1 on all hardware (including MI300X, MI325X, MI355X)
  //
  // FP4 (397B only): NVFP4 on Blackwell B200 tp=4 (tp=2 ep=2 w/ MTP) / B300 tp=4; AMD MXFP4 on MI355X tp=2
  //
  // Ascend A3 requirements (each card exposes two dies):
  //   397B-A17B: 8 cards / 16 dies, W4A8, TP16; 122B-A10B / 35B-A3B: 4 cards / 8 dies, BF16, TP8;
  //   27B: 1 card / 2 dies, BF16, TP2; 9B: 1 card / 2 dies, BF16, TP2; 4B / 2B / 0.8B: 1 card (single die), BF16, TP1

  const MOE_MODELS = new Set(['397b', '122b', '35b']);
  const FP8_MODELS = new Set(['397b', '122b', '35b', '27b']);

  // Maps model id -> HuggingFace model name suffix
  const MODEL_SUFFIX = {
    '397b': '397B-A17B',
    '122b': '122B-A10B',
    '35b':  '35B-A3B',
    '27b':  '27B',
    '9b':   '9B',
    '4b':   '4B',
    '2b':   '2B',
    '0.8b': '0.8B',
  };

  // Atlas A3 single-node PD mixed recipe (3.5K input, 1.5K output).
  const ascendA3Command = String.raw`MODEL_PATH=/path/to/model-weights

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32
export ASCEND_USE_FIA=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
export DEEPEP_HYBRID_DEPLOYMENT=1
export DEEPEP_HCCL_BUFFSIZE=2200
export DEEPEP_NORMAL_LONG_SEQ_ROUND=6
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
export GDN_ATTN_BACKEND_TRITON=1
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=3584
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --host 127.0.0.1 --port 6688 \
    --attention-backend ascend \
    --device npu \
    --tp-size 16 \
    --chunked-prefill-size -1 \
    --max-prefill-tokens 17500 \
    --max-total-tokens 280000 \
    --disable-radix-cache \
    --trust-remote-code \
    --max-running-requests 432 \
    --mem-fraction-static 0.8 \
    --cuda-graph-bs-decode 2 4 6 8 12 16 20 24 28 32 36 40 44 48 50 52 54 \
    --quantization modelslim \
    --enable-multimodal \
    --moe-a2a-backend deepep \
    --deepep-mode auto \
    --mm-attention-backend ascend_attn \
    --dtype bfloat16 \
    --mamba-ssm-dtype bfloat16 \
    --attn-dp-size 8 \
    --enable-dp-lm-head`;

  // Atlas A3 single-node PD mixed recipe for Qwen3.5-122B-A10B (BF16, text-only, 4 cards / 8 dies).
  const ascendA3Command122b = String.raw`# ============================================================
# Before running, update the following variable:
#   MODEL_PATH: path to the model weights directory
# ============================================================

MODEL_PATH=/path/to/model-weights

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_USE_FIA=1
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=8192
export DEEPEP_NORMAL_LONG_SEQ_ROUND=8
export GDN_ATTN_BACKEND_TRITON=1
export GLOO_SOCKET_IFNAME=lo
export HCCL_BUFFSIZE=2400
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME=lo
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
export SGLANG_NPU_USE_MULTI_STREAM=0
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32

python3 -m sglang.launch_server \
    --model-path $MODEL_PATH \
    --host 127.0.0.1 --port 6688 \
    --attention-backend ascend \
    --device npu \
    --tp-size 8 \
    --dtype bfloat16 \
    --mamba-ssm-dtype bfloat16 \
    --chunked-prefill-size 32768 \
    --disable-radix-cache \
    --trust-remote-code \
    --mem-fraction-static 0.878 \
    --max-running-requests 128 \
    --cuda-graph-bs-decode 16 \
    --attn-dp-size 8 \
    --enable-dp-lm-head \
    --moe-a2a-backend deepep \
    --ep-size 8 \
    --stream-interval 128 \
    --schedule-conservativeness 0.21`;

  // Atlas A3 single-node PD mixed recipe for Qwen3.5-35B-A3B (BF16, multimodal, 4 cards / 8 dies).
  const ascendA3Command35b = String.raw`# ============================================================
# Before running, update the following variable:
#   MODEL_PATH: path to the model weights directory
# ============================================================

MODEL_PATH=/path/to/model-weights

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=8192
export DEEPEP_NORMAL_LONG_SEQ_ROUND=8
export GDN_ATTN_BACKEND_TRITON=1
export GLOO_SOCKET_IFNAME=lo
export HCCL_BUFFSIZE=2400
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME=lo
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32

python3 -m sglang.launch_server \
    --model-path $MODEL_PATH \
    --host 127.0.0.1 --port 6688 \
    --attention-backend ascend \
    --device npu \
    --tp-size 8 \
    --dtype bfloat16 \
    --mamba-ssm-dtype bfloat16 \
    --chunked-prefill-size 65536 \
    --trust-remote-code \
    --mem-fraction-static 0.7 \
    --max-running-requests 256 \
    --cuda-graph-bs-decode 1 2 3 4 8 16 32 \
    --mm-attention-backend ascend_attn \
    --attn-dp-size 8 \
    --enable-dp-lm-head \
    --enable-multimodal \
    --moe-a2a-backend deepep \
    --ep-size 8 \
    --stream-interval 64 \
    --disable-radix-cache`;

  // Atlas A3 single-node PD mixed recipe for the dense Qwen3.5 sizes
  // (27B / 9B / 4B / 2B / 0.8B). All of them serve BF16 checkpoints with
  // multimodal input enabled. MTP is appended by generateCommand so the UI
  // toggle also controls the A3 recipes.
  const ascendA3DenseCommand = ({
    tpSize,
    memFraction,
    maxRunningRequests,
    maxMambaCacheSize,
    graphBatchSizes,
    maxPrefillTokens,
  }) => {
    const mambaCacheFlag = maxMambaCacheSize
      ? `    --max-mamba-cache-size ${maxMambaCacheSize} \\\n`
      : '';
    return String.raw`# ============================================================
# Before running, update the following variable:
#   MODEL_PATH: path to the model weights directory
# ============================================================

MODEL_PATH=/path/to/model-weights

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_USE_FIA=1
export GDN_ATTN_BACKEND_TRITON=1
export GLOO_SOCKET_IFNAME=lo
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME=lo
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32

python3 -m sglang.launch_server \
    --model-path $MODEL_PATH \
    --host 127.0.0.1 --port 6688 \
    --attention-backend ascend \
    --device npu \
    --tp-size ${tpSize} \
    --dtype bfloat16 \
    --mamba-ssm-dtype bfloat16 \
    --chunked-prefill-size -1 \
    --max-prefill-tokens ${maxPrefillTokens} \
    --disable-radix-cache \
    --trust-remote-code \
    --mem-fraction-static ${memFraction} \
    --max-running-requests ${maxRunningRequests} \
${mambaCacheFlag}    --cuda-graph-bs-decode ${graphBatchSizes} \
    --enable-multimodal \
    --mm-attention-backend ascend_attn`;
  };

  // Per-size dense settings. 27B follows the Qwen3.6-27B BF16 A3 recipe
  // (TP2, mem fraction 0.74); 9B uses the single-card TP2 config from the NPU
  // accuracy test; the smaller sizes keep TP1, which is what the NPU tests validate.
  const ascendA3DenseConfigs = {
    '27b': {
      tpSize: 2,
      memFraction: 0.74,
      maxRunningRequests: 60,
      maxMambaCacheSize: 60,
      graphBatchSizes: '2 4 8 16 24 32 40 42 45 50 60',
      maxPrefillTokens: 52000,
    },
    '9b': {
      tpSize: 2,
      memFraction: 0.7,
      maxRunningRequests: 64,
      graphBatchSizes: '1 2 4 8 16 32',
      maxPrefillTokens: 32768,
    },
    '4b': {
      tpSize: 1,
      memFraction: 0.7,
      maxRunningRequests: 128,
      graphBatchSizes: '1 2 4 8 16 32',
      maxPrefillTokens: 32768,
    },
    '2b': {
      tpSize: 1,
      memFraction: 0.7,
      maxRunningRequests: 128,
      graphBatchSizes: '1 2 4 8 16 32',
      maxPrefillTokens: 32768,
    },
    '0.8b': {
      tpSize: 1,
      memFraction: 0.7,
      maxRunningRequests: 128,
      graphBatchSizes: '1 2 4 8 16 32',
      maxPrefillTokens: 32768,
    },
  };

  const options = {
    model: {
      name: 'model',
      title: 'Model Variant',
      items: [
        { id: '397b',  label: '397B', subtitle: 'MoE', default: true  },
        { id: '122b',  label: '122B', subtitle: 'MoE', default: false },
        { id: '35b',   label: '35B',  subtitle: 'MoE', default: false },
        { id: '27b',   label: '27B',  subtitle: 'Dense', default: false },
        { id: '9b',    label: '9B',   subtitle: 'Dense', default: false },
        { id: '4b',    label: '4B',   subtitle: 'Dense', default: false },
        { id: '2b',    label: '2B',   subtitle: 'Dense', default: false },
        { id: '0.8b',  label: '0.8B', subtitle: 'Dense', default: false },
      ]
    },
    hardware: {
      name: 'hardware',
      title: 'Hardware Platform',
      getDynamicItems: (values) => {
        const isNvfp4 = values.quantization === 'fp4';
        return [
          { id: 'h100',   label: 'H100',   default: !isNvfp4, disabled: isNvfp4 },
          { id: 'h200',   label: 'H200',   default: false,     disabled: isNvfp4 },
          { id: 'b200',   label: 'B200',   default: false,     disabled: false },
          { id: 'b300',   label: 'B300',   default: isNvfp4,   disabled: false },
          { id: 'gb200',  label: 'GB200',  default: false,     disabled: isNvfp4 },
          { id: 'gb300',  label: 'GB300',  default: false,     disabled: isNvfp4 },
          { id: 'mi300x', label: 'MI300X', default: false,     disabled: isNvfp4 },
          { id: 'mi325x', label: 'MI325X', default: false,     disabled: isNvfp4 },
          { id: 'mi355x', label: 'MI355X', default: false,     disabled: false },
          { id: 'xeon',   label: 'XEON',   default: false,     disabled: isNvfp4 },
          { id: 'arc_b',  label: 'BMG',    default: false,     disabled: isNvfp4 },
          { id: 'ascend-a3', label: 'Atlas A3',
            subtitle: values.model === '397b'
              ? '8 cards / 16 dies'
              : MOE_MODELS.has(values.model)
                ? '4 cards / 8 dies'
                : ['27b', '9b'].includes(values.model)
                  ? '1 card / 2 dies'
                  : '1 card (single die)',
            default: false, disabled: false }
        ];
      }
    },
    quantization: {
      name: 'quantization',
      title: 'Quantization',
      getDynamicItems: (values) => {
        if (values.hardware === 'ascend-a3') {
          return values.model === '397b'
            ? [{ id: 'w4a8', label: 'W4A8 INT8', default: true }]
            : [{ id: 'bf16', label: 'BF16', default: true }];
        }
        const hasFp8 = FP8_MODELS.has(values.model);
        const hasFp4 = values.model === '397b';
        const isXeon = values.hardware === 'xeon';
        const isArcB = values.hardware === 'arc_b';
        return [
          { id: 'bf16', label: 'BF16', default: !hasFp8 || isXeon || isArcB },
          { id: 'fp8',  label: 'FP8',  default: hasFp8 && !isXeon && !isArcB, disabled: !hasFp8,
            disabledReason: 'No FP8 variant available for this model' },
          { id: 'fp4',  label: 'FP4',  default: false,   disabled: !hasFp4 || isXeon || isArcB,
            disabledReason: isXeon ? 'FP4 is not supported on Xeon' : 'FP4 is only available for Qwen3.5-397B-A17B' }
        ];
      }
    },
    reasoning: {
      name: 'reasoning',
      title: 'Reasoning Parser',
      items: [
        { id: 'disabled', label: 'Disabled', default: false },
        { id: 'enabled',  label: 'Enabled',  default: true  }
      ]
    },
    toolcall: {
      name: 'toolcall',
      title: 'Tool Call Parser',
      items: [
        { id: 'disabled', label: 'Disabled', default: false },
        { id: 'enabled',  label: 'Enabled',  default: true  }
      ]
    },
    speculative: {
      name: 'speculative',
      title: 'Speculative Decoding (MTP)',
      condition: (values) => !['xeon', 'arc_b'].includes(values.hardware),
      items: [
        { id: 'disabled', label: 'Disabled', default: false },
        { id: 'enabled',  label: 'Enabled',  default: true  }
      ]
    },
    kvOffload: {
      name: 'kvOffload',
      title: 'KV Cache Offloading',
      // HiCache adds a host-DRAM tier below the device KV cache. Wired up for
      // the MI355X MXFP4 recipe, which is the arm it is tuned on, and
      // separately for the 397B FP8 long-context agentic recipe.
      condition: (values) => values.hardware === 'mi355x' &&
        (values.quantization === 'fp4' ||
          (values.quantization === 'fp8' && values.model === '397b')),
      items: [
        { id: 'disabled', label: 'Disabled',            default: true  },
        { id: 'hicache',  label: 'Host DRAM (HiCache)', default: false }
      ]
    },
    mambaCache: {
      name: 'mambaCache',
      title: 'Mamba Radix Cache',
      condition: (values) => MOE_MODELS.has(values.model) && !['xeon', 'arc_b', 'ascend-a3'].includes(values.hardware),
      getDynamicItems: (currentValues) => {
        const amdGpus = ['mi300x', 'mi325x', 'mi355x'];
        const isAmdGpu = amdGpus.includes(currentValues.hardware);
        const mtpEnabled = currentValues.speculative === 'enabled';

        // MTP requires V2 mamba radix cache
        if (mtpEnabled && !isAmdGpu) {
          return [
            { id: 'v1', label: 'V1', default: false, disabled: true },
            { id: 'v2', label: 'V2', default: true }
          ];
        }

        // Show V2 as disabled for AMD GPUs (V2 requires FLA backend, NVIDIA only)
        if (isAmdGpu) {
          return [
            { id: 'v1', label: 'V1', default: true },
            { id: 'v2', label: 'V2', default: false, disabled: true }
          ];
        }

        // Show both V1 and V2 enabled for NVIDIA GPUs
        return [
          { id: 'v1', label: 'V1', default: true },
          { id: 'v2', label: 'V2', default: false }
        ];
      }
    }
  };

  const modelConfigs = {
    '397b': {
      h100:   { bf16: { tp: 16, mem: 0.8, multinode: true, nnodes: 2 }, fp8: { tp: 8, mem: 0.8 } },
      h200:   { bf16: { tp: 8,  mem: 0.8 }, fp8: { tp: 8, ep: 8, mem: 0.8 } },
      b200:   { bf16: { tp: 8,  mem: 0.8 }, fp8: { tp: 4, mem: 0.8 }, fp4: { tp: 4, mem: 0.85 } },
      b300:   { bf16: { tp: 8,  mem: 0.8 }, fp8: { tp: 4, mem: 0.8 }, fp4: { tp: 4, mem: 0.8 } },
      gb200:  { bf16: { tp: 8, mem: 0.8, multinode: true, nnodes: 2 }, fp8: { tp: 4, mem: 0.8 } },
      gb300:  { bf16: { tp: 8, mem: 0.8, multinode: true, nnodes: 2 }, fp8: { tp: 4, mem: 0.85 } },
      mi300x: { bf16: { tp: 8, mem: 0.8 }, fp8: { tp: 4, mem: 0.8 } },
      mi325x: { bf16: { tp: 4, mem: 0.8 }, fp8: { tp: 2, mem: 0.8 } },
      mi355x: { bf16: { tp: 4, mem: 0.8 }, fp8: { tp: 2, mem: 0.8 }, fp4: { tp: 2, mem: 0.8 } },
      xeon:   { bf16: { tp: 6 },           fp8: { tp: 6 } }
    },
    '122b': {
      h100:   { bf16: { tp: 4, mem: 0.88 }, fp8: { tp: 2, mem: 0.8 } },
      h200:   { bf16: { tp: 4 },            fp8: { tp: 2 } },
      b200:   { bf16: { tp: 2, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      b300:   { bf16: { tp: 2 },           fp8: { tp: 1, mem: 0.8 } },
      gb200:  { bf16: { tp: 2, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      gb300:  { bf16: { tp: 2, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      mi300x: { bf16: { tp: 2, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      mi325x: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      mi355x: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      xeon:   { bf16: { tp: 6 },           fp8: { tp: 6 } }
    },
    '35b': {
      h100:   { bf16: { tp: 1, mem: 0.88 }, fp8: { tp: 1, mem: 0.8 } },
      h200:   { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      b200:   { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      b300:   { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      gb200:  { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      gb300:  { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      mi300x: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      mi325x: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      mi355x: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      xeon:   { bf16: { tp: 3 }, fp8: { tp: 3 } },
      arc_b:  { bf16: { tp: 4, mem: 0.8 }, fp8: { tp: 2, mem: 0.8 } }
    },
    '27b': {
      h100:   { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      h200:   { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      b200:   { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      b300:   { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      gb200:  { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      gb300:  { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      mi300x: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      mi325x: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      mi355x: { bf16: { tp: 1, mem: 0.8 }, fp8: { tp: 1, mem: 0.8 } },
      xeon:   { bf16: { tp: 6 }, fp8: { tp: 6 } }
    },
    '9b': {
      h100:   { bf16: { tp: 1, mem: 0.8 } },
      h200:   { bf16: { tp: 1, mem: 0.8 } },
      b200:   { bf16: { tp: 1, mem: 0.8 } },
      b300:   { bf16: { tp: 1, mem: 0.8 } },
      gb200:  { bf16: { tp: 1, mem: 0.8 } },
      gb300:  { bf16: { tp: 1, mem: 0.8 } },
      mi300x: { bf16: { tp: 1, mem: 0.8 } },
      mi325x: { bf16: { tp: 1, mem: 0.8 } },
      mi355x: { bf16: { tp: 1, mem: 0.8 } },
      xeon:   { bf16: { tp: 3 } },
      arc_b:  { bf16: { tp: 1, mem: 0.8 } }
    },
    '4b': {
      h100:   { bf16: { tp: 1, mem: 0.8 } },
      h200:   { bf16: { tp: 1, mem: 0.8 } },
      b200:   { bf16: { tp: 1, mem: 0.8 } },
      b300:   { bf16: { tp: 1, mem: 0.8 } },
      gb200:  { bf16: { tp: 1, mem: 0.8 } },
      gb300:  { bf16: { tp: 1, mem: 0.8 } },
      mi300x: { bf16: { tp: 1, mem: 0.8 } },
      mi325x: { bf16: { tp: 1, mem: 0.8 } },
      mi355x: { bf16: { tp: 1, mem: 0.8 } },
      xeon:   { bf16: { tp: 3 } },
      arc_b:  { bf16: { tp: 1, mem: 0.8 } }
    },
    '2b': {
      h100:   { bf16: { tp: 1, mem: 0.8 } },
      h200:   { bf16: { tp: 1, mem: 0.8 } },
      b200:   { bf16: { tp: 1, mem: 0.8 } },
      b300:   { bf16: { tp: 1, mem: 0.8 } },
      gb200:  { bf16: { tp: 1, mem: 0.8 } },
      gb300:  { bf16: { tp: 1, mem: 0.8 } },
      mi300x: { bf16: { tp: 1, mem: 0.8 } },
      mi325x: { bf16: { tp: 1, mem: 0.8 } },
      mi355x: { bf16: { tp: 1, mem: 0.8 } },
      xeon:   { bf16: { tp: 3 } }
    },
    '0.8b': {
      h100:   { bf16: { tp: 1, mem: 0.8 } },
      h200:   { bf16: { tp: 1, mem: 0.8 } },
      b200:   { bf16: { tp: 1, mem: 0.8 } },
      b300:   { bf16: { tp: 1, mem: 0.8 } },
      gb200:  { bf16: { tp: 1, mem: 0.8 } },
      gb300:  { bf16: { tp: 1, mem: 0.8 } },
      mi300x: { bf16: { tp: 1, mem: 0.8 } },
      mi325x: { bf16: { tp: 1, mem: 0.8 } },
      mi355x: { bf16: { tp: 1, mem: 0.8 } },
      xeon:   { bf16: { tp: 3 } }
    }
  };

  const resolveItems = (option, vals) =>
    typeof option.getDynamicItems === 'function' ? option.getDynamicItems(vals) : option.items;

  const getInitialState = () => {
    const initialState = {};
    for (const [key, option] of Object.entries(options)) {
      const items = resolveItems(option, initialState);
      const def = items.find(i => i.default && !i.disabled) || items.find(i => !i.disabled) || items[0];
      initialState[key] = def.id;
    }
    return initialState;
  };

  // When hardware or model changes, re-resolve dynamic selections to stay consistent.

  // Multi-node flag template — mirrors DeepSeek-V4 cookbook's multiNodeFlags.
  // Each launcher must be invoked on every node with <node-rank> set to its rank
  // (0 on the head node) and <node0-ip> resolvable from every node.
  const multiNodeFlags = (nnodes) => [
    `--nnodes ${nnodes}`,
    `--node-rank <node-rank>`,
    `--dist-init-addr <node0-ip>:20000`,
  ];

  const prependMultiNodeNote = (cmd, nnodes) =>
    `# Multi-node (${nnodes} nodes). Run the same command on every node with:\n` +
    `#   <node-rank> = 0 on the head node, 1..${nnodes - 1} on the others\n` +
    `#   <node0-ip>  = IP of the head node (reachable from all others)\n` +
    cmd;

  // Keep existing GPU and CPU commands aligned with sgl-cookbook.
  const generateCommand = (values) => {
    const { model, hardware, quantization, speculative, mambaCache, kvOffload, reasoning, toolcall } = values;

    if (hardware === 'ascend-a3') {
      let cmd;
      if (model === '122b') cmd = ascendA3Command122b;
      else if (model === '35b') cmd = ascendA3Command35b;
      else if (model === '397b') cmd = ascendA3Command;
      else if (ascendA3DenseConfigs[model]) cmd = ascendA3DenseCommand(ascendA3DenseConfigs[model]);
      else return '# Please select a valid Qwen3.5 model variant';
      if (speculative === 'enabled') {
        cmd += ` \\\n    --speculative-algorithm NEXTN \\\n    --speculative-num-steps 3 \\\n    --speculative-eagle-topk 1 \\\n    --speculative-num-draft-tokens 4`;
        if (model === '397b') {
          cmd += ` \\\n    --speculative-draft-model-quantization unquant`;
        }
      }
      if (reasoning === 'enabled') cmd += ` \\\n    --reasoning-parser qwen3`;
      if (toolcall === 'enabled') cmd += ` \\\n    --tool-call-parser qwen3_coder`;
      return cmd;
    }

    let hwConfig = modelConfigs[model]?.[hardware]?.[quantization];
    if (!hwConfig) {
      if (quantization === 'fp4') {
        return '# FP4 requires B200/B300 (Blackwell) and is only available for Qwen3.5-397B-A17B';
      }
      return '# Please select a valid hardware and quantization combination';
    }

    // 35B / 27B H100 BF16 with MTP: bump TP to 2 and skip --mem-fraction-static.
    // Spread the base spec so any future fields (multinode, ep, ...) survive.
    if ((model === '35b' || model === '27b') && hardware === 'h100' && quantization === 'bf16' && speculative === 'enabled') {
      hwConfig = { ...hwConfig, tp: 2, mem: undefined };
    }
    // 122B H100 FP8 with MTP: bump TP to 4 and skip --mem-fraction-static.
    if (model === '122b' && hardware === 'h100' && quantization === 'fp8' && speculative === 'enabled') {
      hwConfig = { ...hwConfig, tp: 4, mem: undefined };
    }
    // 397B B200 NVFP4 with MTP: tp=2 with expert parallelism 2 (TEP2) beats
    // tp=4 across the concurrency sweep.
    if (model === '397b' && hardware === 'b200' && quantization === 'fp4' && speculative === 'enabled') {
      hwConfig = { ...hwConfig, tp: 2, ep: 2, mem: 0.8 };
    }
    // 397B MI355X FP8 with HiCache: the long-context agentic recipe runs tp=4.
    // tp=2 holds the ~400GB checkpoint but leaves too little device KV headroom
    // to feed a host-DRAM tier at agentic context lengths.
    if (model === '397b' && hardware === 'mi355x' && quantization === 'fp8' && kvOffload === 'hicache') {
      hwConfig = { ...hwConfig, tp: 4, mem: 0.8 };
    }

    let modelName;
    if (quantization === 'fp4') {
      // AMD MI355X uses MXFP4-AttnFP8-V2 (MXFP4 MoE, FP8 attention); Blackwell uses NVFP4-V2.
      modelName = hardware === 'mi355x'
        ? 'amd/Qwen3.5-397B-A17B-MXFP4-AttnFP8-V2'
        : 'nvidia/Qwen3.5-397B-A17B-NVFP4-V2';
    } else {
      const suffix = MODEL_SUFFIX[model];
      const quantSuffix = quantization === 'fp8' ? '-FP8' : '';
      modelName = `Qwen/Qwen3.5-${suffix}${quantSuffix}`;
    }

    const tpValue = hwConfig.tp;
    const epValue = hwConfig.ep;
    const memFraction = hwConfig.mem;
    const isMultinode = !!hwConfig.multinode;
    const nnodes = hwConfig.nnodes || 1;
    const gbHw = hardware === 'gb200' || hardware === 'gb300';

    // Initialize the base command
    let cmd = `sglang serve --model-path ${modelName}`;
    if (hardware === 'xeon') {
      cmd += ` \\\n  --device cpu \\\n  --disable-overlap-schedule`;
    } else if (hardware === 'arc_b') {
      cmd += ` \\\n  --device xpu`;
      cmd += ` \\\n  --attention-backend intel_xpu`;
      // Per-phase GDN backends keep the extra_buffer Mamba radix cache (the umbrella flag resolves to no_buffer).
      cmd += ` \\\n  --linear-attn-decode-backend intel_xpu`;
      cmd += ` \\\n  --linear-attn-prefill-backend intel_xpu`;
    }
    if (tpValue > 1) {
      cmd += ` \\\n  --tp ${tpValue}`;
    }
    if (epValue) {
      cmd += ` \\\n  --expert-parallel-size ${epValue}`;
    }

    // Multi-node wiring goes right after --tp / --expert-parallel-size so the
    // distributed-init flags sit next to the parallelism flags they configure.
    if (isMultinode) {
      for (const flag of multiNodeFlags(nnodes)) {
        cmd += ` \\\n  ${flag}`;
      }
    }

    // Force Mamba V1 for AMD GPUs and Xeon CPUs (V2 requires FLA backend).
    // Force Mamba V2 when MTP is enabled.
    // Dense models with MTP off: force V1 — values.mambaCache is not
    // re-resolved on a speculative toggle (useEffect deps are hardware/model),
    // so it can stay at 'v2' from a prior MTP-on state. Reading it directly
    // would emit a spurious --mamba-radix-cache-strategy extra_buffer. The UI
    // radio is hidden for dense models, so users can't manually correct it.
    // MoE keeps the old behavior — the UI radio is the recovery path there.
    const mamba_v1_dev = ['mi300x', 'mi325x', 'mi355x', 'xeon', 'arc_b'];
    const actualMambaCache = mamba_v1_dev.includes(hardware)
      ? 'v1'
      : (speculative === 'enabled' ? 'v2' : (MOE_MODELS.has(model) ? mambaCache : 'v1'));

    // Apply commandRules from options (reasoning, toolcall, speculative, mambaCache)
    // Skip quantization and model (handled via model name)
    const commandRules = {
      reasoning: (value) => value === 'enabled' ? '--reasoning-parser qwen3' : null,
      toolcall: (value) => value === 'enabled' ? '--tool-call-parser qwen3_coder' : null,
      speculative: (value) => value === 'enabled' ? '--speculative-algorithm NEXTN \\\n  --speculative-num-steps 3 \\\n  --speculative-eagle-topk 1 \\\n  --speculative-num-draft-tokens 4' : null,
      mambaCache: (value) => value === 'v2' ? '--mamba-radix-cache-strategy extra_buffer' : null,
    };

    // Iterate options in order, applying commandRules
    for (const [key, option] of Object.entries(options)) {
      if (key === 'quantization' || key === 'model') continue;
      // Skip options that don't pass their condition. mambaCache is special:
      // its condition gates only the UI radio (hidden for dense models), but
      // the rule still fires for dense models on NVIDIA + MTP to emit
      // --mamba-radix-cache-strategy extra_buffer.
      if (option.condition && !option.condition(values) && (key !== 'mambaCache' || speculative !== 'enabled')) continue;
      const rule = commandRules[key];
      if (rule) {
        const adjustedValue = key === 'mambaCache' ? actualMambaCache : values[key];
        const result = rule(adjustedValue);
        if (result) {
          cmd += ` \\\n  ${result}`;
        }
      }
    }

    // Enable NCCL symmetric memory for H100 and Blackwell FP8 deployments.
    const symmMemFp8Hw = ['h100', 'b200', 'b300'];
    if (symmMemFp8Hw.includes(hardware) && quantization === 'fp8' && hwConfig.tp > 1) {
      cmd += ` \\\n  --enable-symm-mem`;
    }

    // Chunked prefill tuning for H200 FP8 + MTP (validated on H200 only)
    if (hardware === 'h200' && quantization === 'fp8' && speculative === 'enabled') {
      cmd += ` \\\n  --max-running-requests 128`;
      cmd += ` \\\n  --chunked-prefill-size 16384`;
      cmd += ` \\\n  --tokenizer-worker-num 6`;
    }

    // Enable FlashInfer allreduce fusion for NVIDIA Qwen3.5 configs (skip for FP4:
    // benchmark only enables this for TP>=8). AMD MI GPUs use the AITER allreduce
    // fusion flag instead, handled in the AMD backend block below.
    const amdGpu = hardware === 'mi300x' || hardware === 'mi325x' || hardware === 'mi355x';
    if (quantization !== 'fp4' && hardware !== 'xeon' && hardware !== 'arc_b' && !amdGpu) {
      cmd += ` \\\n  --flashinfer-allreduce-fusion-backend auto`;
    }

    // H200 FP8-specific optimizations
    if (hardware === 'h200' && quantization === 'fp8') {
      cmd += ` \\\n  --attention-backend flashinfer`;
      if (MOE_MODELS.has(model)) {
        cmd += ` \\\n  --mamba-ssm-dtype bfloat16`;
      }
    }

    // B200 NVFP4 with MTP runs TP2/EP2 (set above). Keep Triton as the base
    // linear-attention backend while routing GDN decode and prefill through
    // FlashInfer.
    if (model === '397b' && hardware === 'b200' && quantization === 'fp4' && speculative === 'enabled') {
      cmd += ` \\\n  --linear-attn-backend triton`;
      cmd += ` \\\n  --linear-attn-decode-backend flashinfer`;
      cmd += ` \\\n  --linear-attn-prefill-backend flashinfer`;
    }

    // Append backend configurations
    if (hardware === 'b200' || gbHw || (hardware === 'b300' && quantization === 'fp4')) {
      cmd += ` \\\n  --attention-backend trtllm_mha`;
    }
    if (hardware === 'b300' && quantization !== 'fp4') {
      cmd += ` \\\n  --attention-backend flashinfer`;
    }

    // Enable FlashInfer GDN (linear attention) prefill for Blackwell FP8 deployments.
    // Not applied to GB200/GB300: their trtllm_mha attention backend (above) is the
    // validated combination instead.
    if ((hardware === 'b200' || hardware === 'b300') && quantization === 'fp8') {
      cmd += ` \\\n  --linear-attn-prefill-backend flashinfer`;
    }

    // Enable FlashInfer trtllm MoE for FP8 Blackwell deployments for MoE models.
    if ((hardware === 'b200' || hardware === 'b300' || gbHw) && quantization === 'fp8' && MOE_MODELS.has(model)) {
      cmd += ` \\\n  --moe-runner-backend flashinfer_trtllm`;
    }

    // GB200/GB300 (Grace-Blackwell superchip, MNNVL-connected) FP8 tuning.
    if (gbHw && quantization === 'fp8') {
      cmd += ` \\\n  --kv-cache-dtype fp8_e4m3`;
      if (MOE_MODELS.has(model)) {
        cmd += ` \\\n  --mamba-ssm-dtype bfloat16`;
        cmd += ` \\\n  --disable-shared-experts-fusion`;
      }
    }

    // Append AMD GPU-specific backend configurations.
    // All AMD MI GPUs use the AITER unified-attention backend (pair with
    // SGLANG_USE_AITER=1 and SGLANG_USE_AITER_UNIFIED_ATTN=1; see cookbook prose),
    // which requires --page-size 16. Multi-GPU runs enable AITER allreduce fusion,
    // except the MXFP4 MI355X recipe, which uses ROCm INT4 quantized quick
    // all-reduce (ROCM_QUICK_REDUCE_QUANTIZATION=INT4) instead.
    if (amdGpu) {
      const amdFp4 = quantization === 'fp4' && hardware === 'mi355x';
      let amdEnv = "SGLANG_USE_AITER=1 \\\nSGLANG_USE_AITER_UNIFIED_ATTN=1 \\\nAITER_FLYDSL_FORCE=1 \\\n";
      if (MOE_MODELS.has(model)) {
        amdEnv += "SGLANG_MAMBA_SSM_DTYPE=bfloat16 \\\n";
      }
      if (amdFp4) {
        amdEnv += "ROCM_QUICK_REDUCE_QUANTIZATION=INT4 \\\n";
      }
      // 397B FP8 HiCache agentic recipe: aiter scales an explicit --mem-fraction-static
      // by 0.85 above 8k context; honor the 0.8 below as-is (KV pool +45%).
      if (model === '397b' && hardware === 'mi355x' && quantization === 'fp8' && kvOffload === 'hicache') {
        amdEnv += "SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1 \\\n";
      }
      cmd = amdEnv + cmd;
      cmd += " \\\n  --attention-backend aiter";
      cmd += " \\\n  --page-size 16";
      if (hwConfig.tp > 1 && !amdFp4) {
        cmd += " \\\n  --enable-aiter-allreduce-fusion";
      }
    }

    // GB200/GB300 nodes are MNNVL-connected (a single coherent NVLink domain across
    // nodes) — these env vars turn that on and are generic across Qwen3.5 sizes/quants.
    if (gbHw) {
      const gbEnv =
        "NCCL_MNNVL_ENABLE=1 \\\n" +
        "NCCL_CUMEM_ENABLE=1 \\\n" +
        "MC_FORCE_MNNVL=1 \\\n" +
        "NVSHMEM_REMOTE_TRANSPORT=none \\\n";
      cmd = gbEnv + cmd;
    }

    // Tokenizer workers for H200 and B200/B300
    if (hardware === 'h200' || hardware === 'b200' || hardware === 'b300') {
      if (speculative === 'disabled') {
        cmd += ` \\\n  --tokenizer-worker-num 6`;
      }
    }

    // Workaround: FlashInfer autotune's warmup dummy_run trips a CUDA grid-dim
    // overflow in the GDN packed_decode Triton kernel (B*HV >= 65536). Remove
    // once the kernel is fixed upstream.
    if (hardware === 'b300' && quantization === 'bf16' && (model === '0.8b' || model === '2b')) {
      cmd += ` \\\n  --max-running-requests 4064`;
    }

    // MI355X FP8 long-context agentic recipe: a host-DRAM KV tier plus an FP8 KV
    // cache, which together keep enough prefix resident to reach agentic
    // concurrency. AITER allreduce fusion stays on (emitted by the AMD block
    // above) — unlike the MXFP4 recipe this arm does not use quick all-reduce.
    if (model === '397b' && hardware === 'mi355x' && quantization === 'fp8' && kvOffload === 'hicache') {
      cmd += ' \\\n  --enable-hierarchical-cache';
      cmd += ' \\\n  --hicache-ratio 1.5';
      cmd += ' \\\n  --hicache-write-policy write_through';
      cmd += ' \\\n  --hicache-io-backend kernel';
      cmd += ' \\\n  --hicache-mem-layout page_first';
      cmd += ' \\\n  --kv-cache-dtype fp8_e4m3';
      // Scheduler / tokenizer tuning from the same recipe: larger prefill chunks,
      // coarser scheduler polling and token streaming, and parallel tokenization
      // so 256k-token warmups stay within client timeouts.
      cmd += ' \\\n  --chunked-prefill-size 16384';
      cmd += ' \\\n  --max-prefill-tokens 16384';
      cmd += ' \\\n  --scheduler-recv-interval 60';
      cmd += ' \\\n  --stream-interval 50';
      cmd += ' \\\n  --tokenizer-worker-num 6';
    }

    // FP4-specific backend settings
    if (quantization === 'fp4') {
      if (hardware === 'mi355x') {
        // AMD MXFP4 on MI355X: backend / --page-size 16 and the INT4 quantized
        // ROCm quick all-reduce env are emitted by the AMD backend block above
        // (this recipe uses quick all-reduce instead of AITER allreduce fusion).
        // Add the FP4-specific flags here.
        if (kvOffload === 'hicache') {
          // HiCache keeps a host-DRAM tier below the device KV cache, so the
          // radix cache has to stay on: --enable-hierarchical-cache and
          // --disable-radix-cache are rejected together at startup.
          cmd += ' \\\n  --enable-hierarchical-cache';
          cmd += ' \\\n  --hicache-ratio 1.5';
          cmd += ' \\\n  --hicache-write-policy write_through';
          cmd += ' \\\n  --hicache-io-backend kernel';
          cmd += ' \\\n  --hicache-mem-layout page_first';
        } else {
          cmd += ' \\\n  --disable-radix-cache';
        }
        cmd += ' \\\n  --kv-cache-dtype fp8_e4m3';
        // Cap concurrency under MTP to avoid OOM at tp=2.
        if (speculative === 'enabled') {
          cmd += ' \\\n  --max-running-requests 128';
        }
      } else {
        // NVIDIA NVFP4 on Blackwell (B200 / B300).
        if (hardware === 'b300') {
          cmd += ' \\\n  --moe-runner-backend flashinfer_trtllm';
          cmd += ' \\\n  --fp4-gemm-backend flashinfer_cutlass';
        } else {
          cmd += ' \\\n  --quantization modelopt_fp4';
          cmd += ' \\\n  --fp4-gemm-backend flashinfer_cutlass';
          cmd += ' \\\n  --kv-cache-dtype fp8_e4m3';
          cmd += ' \\\n  --moe-runner-backend flashinfer_trtllm';
          cmd += ' \\\n  --chunked-prefill-size 32768';
          cmd += ' \\\n  --max-prefill-tokens 32768';
          cmd += ' \\\n  --max-running-requests 128';
          cmd += ' \\\n  --stream-interval 30';
          cmd += ' \\\n  --disable-radix-cache';
        }
      }
    }

    // Add memory fraction last
    if (memFraction !== undefined) {
      cmd += ` \\\n  --mem-fraction-static ${memFraction}`;
    }

    if (isMultinode) {
      cmd = prependMultiNodeNote(cmd, nnodes);
    }

    return cmd;
  };

  // Styles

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

  const applyLegacyRadio = (optionName, value, prev) => (prev => {
      if (prev.hardware === 'arc_b' && optionName === 'model' && !['35b', '9b', '4b'].includes(value)) {
        return prev;
      }

      const next = { ...prev, [optionName]: value };
      if (optionName === 'hardware' && value === 'arc_b' && !['35b', '9b', '4b'].includes(next.model)) {
        next.model = '35b';
      }
      // Atlas A3 recipes are generated with MTP on. Reset the toggle when the
      // hardware or model changes so the UI reflects the generated command.
      if (
        (next.hardware === 'ascend-a3' && prev.hardware !== 'ascend-a3') ||
        (next.hardware === 'ascend-a3' && optionName === 'model')
      ) {
        next.speculative = 'enabled';
      }
      if (next.hardware === 'ascend-a3') {
        next.quantization = next.model === '397b' ? 'w4a8' : 'bf16';
      } else if (prev.hardware === 'ascend-a3') {
        next.quantization = resolveItems(options.quantization, next)
          .find(item => item.default && !item.disabled).id;
        next.speculative = 'enabled';
      }
      return next;
    })(prev);

  return {
    modelName: "Qwen3.5",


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
