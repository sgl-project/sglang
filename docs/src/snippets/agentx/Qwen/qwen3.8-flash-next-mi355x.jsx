const checkpoint = "Qwen/Qwen3.8-Flash-Next-FP8";
const configKey = "qwen3.8next-fp8-mi355x-sglang-agentic-mtp";
const mxfp4Checkpoint = "amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8";
const mxfp4ConfigKey = "qwen3.8next-fp4-mi355x-sglang-agentic-mtp";

const hiCache = {
  "--enable-hierarchical-cache": [],
  "--hicache-size": ["298"],
  "--hicache-io-backend": ["kernel"],
  "--hicache-mem-layout": ["page_first"],
  "--hicache-write-policy": ["write_back"],
};

const points = [1, 2, 4, 8, 12, 16, 24, 48].map((conc) => ({
  concs: [conc],
  override: `override_tp1_c${conc}${conc >= 24 ? "_hicache" : ""}`,
  kv: conc >= 24 ? "hicache" : "none",
  ...(conc === 1 ? {} : {
    patch: {
      sglang: [{
        args: {
          "--max-running-requests": [String(2 * conc)],
          "--cuda-graph-max-bs-decode": [String(2 * conc)],
          ...(conc >= 8 ? {
            "--kv-cache-dtype": ["fp8_e4m3"],
            "--hybrid-cache-checkpoints-level": null,
            "--enable-linear-replayssm-spec": [],
          } : {}),
          ...(conc >= 24 ? {
            ...hiCache,
            "--mamba-radix-cache-strategy": ["extra_buffer_lazy"],
            "--mamba-track-interval": ["256"],
          } : {}),
          ...(conc === 48 ? { "--max-mamba-cache-size": ["448"] } : {}),
        },
      }],
    },
  }),
}));

const mxfp4Points = [
  [1, "1"],
  [2, "2"],
  [12, "24", "960"],
  [24, "48", "960"],
  [48, "128", "720"],
  [80, "128", "640"],
].map(([conc, batchSize, mambaSlots]) => ({
  concs: [conc],
  override: `override_c${conc}`,
  kv: conc >= 48 ? "hicache" : "none",
  ...(conc === 1 ? {} : {
    patch: {
      sglang: [{
        args: {
          "--max-running-requests": [batchSize],
          "--cuda-graph-max-bs-decode": [batchSize],
          ...(conc >= 12 ? {
            "--cuda-graph-backend-prefill": ["breakable"],
            "--enable-amd-monokernel": null,
            "--enable-linear-replayssm-spec": [],
            "--kv-cache-dtype": ["fp8_e4m3"],
            "--mamba-radix-cache-strategy": ["extra_buffer_lazy"],
            "--mamba-track-interval": ["262144"],
            "--max-mamba-cache-size": [mambaSlots],
            "--mem-fraction-static": ["0.88"],
            "--ple-offload-embedding": [],
            "--speculative-draft-kv-cache-dtype": ["fp8_e4m3"],
          } : {}),
          ...(conc >= 48 ? hiCache : {}),
          ...(conc === 80 ? {
            "--mamba-max-states-per-path": ["2"],
            "--strip-thinking-cache": [],
          } : {}),
        },
        ...(conc >= 12 ? {
          env: {
            SGLANG_AITER_K3_OPT: "1",
            SGLANG_USE_AITER_UNIFIED_ATTN: "1",
          },
        } : {}),
      }],
    },
  }),
}));

const measuredKv = {
  available: [],
  unavailable: {
    none: "This concurrency was measured with HiCache.",
    hicache: "This concurrency was measured without HiCache.",
    mooncake: "Mooncake was not measured for this deployment.",
  },
};

export const agentxMi355x = {
  model: "Qwen3.8-Flash-Next",
  source: { repo: "https://github.com/SemiAnalysisAI/InferenceX" },
  hardware: [{ id: "mi355x", label: "MI355X" }],
  checkpoints: [{ id: checkpoint }, { id: mxfp4Checkpoint }],
  cells: [{
    id: `${configKey}#0`,
    hw: "mi355x",
    ckpt: checkpoint,
    label: "Agg TP1",
    detail: "NEXTN MTP",
    gpus: 1,
    configKey,
    image: "lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261203@sha256:2648b731edd8c2228d4eb636b251fb0dd1fb0124ef817e37f5a9377966cbec58",
    submitted: "sglang",
    setup: [],
    disclosures: ["synthetic-acceptance"],
    kv: measuredKv,
    prov: {
      sha: "e7eab72bcdc3a4dc8aa39f053c7eeb3f30f92727",
      recipe: "inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/qwen3.8next/sglang/mi355x-fp8-mtp/agentic.yaml",
      pr: "5382",
      run: "47747832097",
      status: "verified-pr",
      date: "2026-12-07",
      goldenAL: "2.32",
    },
    points,
    routers: {
      sglang: {
        install: [],
        files: [],
        blocks: [{
          kind: "worker",
          role: "agg",
          workers: 1,
          nodes_per_worker: 1,
          cmd: "sglang serve",
          env: {
            SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION: "1",
            SGLANG_TIMEOUT_KEEP_ALIVE: "1800",
            SGLANG_USE_AITER: "1",
          },
          args: [
            ["--model-path", checkpoint],
            ["--host", "0.0.0.0"],
            ["--port", "30000"],
            ["--attention-backend", "aiter"],
            ["--chunked-prefill-size", "16384"],
            ["--cuda-graph-max-bs-decode", "2"],
            ["--enable-cache-report"],
            ["--enable-metrics"],
            ["--hybrid-cache-checkpoints-level", "3"],
            ["--kv-cache-dtype", "auto"],
            ["--linear-attn-prefill-backend", "flydsl"],
            ["--mamba-ssm-dtype", "bfloat16"],
            ["--max-running-requests", "2"],
            ["--mem-fraction-static", "0.88"],
            ["--model-loader-extra-config", '{"enable_multithread_load": true}'],
            ["--page-size", "64"],
            ["--reasoning-parser", "qwen3"],
            ["--scheduler-recv-interval", "10"],
            ["--speculative-algorithm", "NEXTN"],
            ["--speculative-eagle-topk", "1"],
            ["--speculative-num-draft-tokens", "4"],
            ["--speculative-num-steps", "3"],
            ["--stream-interval", "50"],
            ["--tokenizer-worker-num", "6"],
            ["--tool-call-parser", "qwen3_coder"],
            ["--tp-size", "1"],
            ["--trust-remote-code"],
            ["--watchdog-timeout", "1200"],
          ],
        }],
      },
    },
  }, {
    id: `${mxfp4ConfigKey}#0`,
    hw: "mi355x",
    ckpt: mxfp4Checkpoint,
    label: "Agg TP1",
    detail: "NEXTN MTP",
    gpus: 1,
    configKey: mxfp4ConfigKey,
    image: "lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261202@sha256:9e8f3e796f74a82df24565fd7ae7a85219664a2fd06ed397fa02d96f8d6de674",
    submitted: "sglang",
    setup: [],
    disclosures: ["synthetic-acceptance"],
    kv: measuredKv,
    prov: {
      sha: "d3ed3d5f884f7397904923ebc2de8cad23cc73b5",
      recipe: "inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/qwen3.8next/sglang/mi355x-fp4-mtp/agentic.yaml",
      pr: "5206",
      run: "47581187386",
      status: "verified",
      goldenAL: "2.32",
    },
    points: mxfp4Points,
    routers: {
      sglang: {
        install: [],
        files: [],
        blocks: [{
          kind: "worker",
          role: "agg",
          workers: 1,
          nodes_per_worker: 1,
          cmd: "sglang serve",
          env: {
            AITER_GDR_FLYDSL: "1",
            SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION: "1",
            SGLANG_USE_AITER: "1",
          },
          args: [
            ["--model-path", mxfp4Checkpoint],
            ["--host", "0.0.0.0"],
            ["--port", "30000"],
            ["--attention-backend", "aiter"],
            ["--chunked-prefill-size", "16384"],
            ["--cuda-graph-max-bs-decode", "1"],
            ["--enable-amd-monokernel"],
            ["--json-model-override-args", '{"text_config": {"ple_embedding_dtype": "float8_e4m3fn"}}'],
            ["--kv-cache-dtype", "auto"],
            ["--mamba-ssm-dtype", "bfloat16"],
            ["--max-running-requests", "1"],
            ["--mem-fraction-static", "0.9"],
            ["--model-loader-extra-config", '{"enable_multithread_load": true}'],
            ["--page-size", "64"],
            ["--quantization", "quark"],
            ["--reasoning-parser", "qwen3"],
            ["--scheduler-recv-interval", "10"],
            ["--speculative-algorithm", "NEXTN"],
            ["--speculative-eagle-topk", "1"],
            ["--speculative-num-draft-tokens", "4"],
            ["--speculative-num-steps", "3"],
            ["--stream-interval", "50"],
            ["--tokenizer-worker-num", "6"],
            ["--tool-call-parser", "qwen3_coder"],
            ["--tp-size", "1"],
            ["--trust-remote-code"],
            ["--watchdog-timeout", "1200"],
          ],
        }],
      },
    },
  }],
};
