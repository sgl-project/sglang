export const benchmarks = [
  {
    "match": {
      "hw": "b300",
      "strategy": "low-latency",
      "quant": "nvfp4"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 94.69
    },
    "notes": "Original Beam verifier e698bb5: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "b300",
      "strategy": "low-latency",
      "quant": "fp8"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 96.13
    },
    "notes": "Original Beam verifier e698bb5: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "b300",
      "strategy": "low-latency",
      "quant": "bf16"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 95.68
    },
    "notes": "Original Beam verifier e698bb5: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "b300",
      "strategy": "high-throughput",
      "quant": "nvfp4"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 96.66
    },
    "notes": "sgl-eval 0.1.2: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "b300",
      "strategy": "high-throughput",
      "quant": "fp8"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 96.51
    },
    "notes": "sgl-eval 0.1.2: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "b300",
      "strategy": "high-throughput",
      "quant": "bf16"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 96.21
    },
    "notes": "sgl-eval 0.1.2: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "gb300",
      "strategy": "low-latency",
      "quant": "nvfp4"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 94.69
    },
    "notes": "Original Beam verifier e698bb5: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "gb300",
      "strategy": "low-latency",
      "quant": "fp8"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 96.13
    },
    "notes": "Original Beam verifier e698bb5: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "gb300",
      "strategy": "low-latency",
      "quant": "bf16"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 95.68
    },
    "notes": "Original Beam verifier e698bb5: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "gb300",
      "strategy": "high-throughput",
      "quant": "nvfp4"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 96.66
    },
    "notes": "sgl-eval 0.1.2: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "gb300",
      "strategy": "high-throughput",
      "quant": "fp8"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 96.51
    },
    "notes": "sgl-eval 0.1.2: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "gb300",
      "strategy": "high-throughput",
      "quant": "bf16"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 96.21
    },
    "notes": "sgl-eval 0.1.2: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "h200",
      "strategy": "low-latency",
      "quant": "fp8"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 95.6
    },
    "notes": "Original Beam verifier e698bb5: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "h200",
      "strategy": "low-latency",
      "quant": "bf16"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 95.83
    },
    "notes": "Original Beam verifier e698bb5: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "h200",
      "strategy": "high-throughput",
      "quant": "fp8"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 95.6
    },
    "notes": "Original Beam verifier e698bb5: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "h200",
      "strategy": "high-throughput",
      "quant": "bf16"
    },
    "sglang_version": "f7473673dd",
    "accuracy": {
      "gsm8k_pct": 95.38
    },
    "notes": "Original Beam verifier e698bb5: 1,319 GSM8K problems, 0 request errors."
  },
  {
    "match": {
      "hw": "rtxpro6000",
      "strategy": "low-latency",
      "quant": "nvfp4"
    },
    "sglang_version": "cd11be88c0",
    "accuracy": {
      "gsm8k_pct": 96.59
    },
    "notes": "sgl-eval 0.1.3 (temperature 0.7, top_p 0.99, max_tokens 32768): 1,319 GSM8K problems, 0 request errors, FP8 KV cache. Measured on cd11be88c0 with #52904 applied."
  },
  {
    "match": {
      "hw": "rtxpro6000",
      "strategy": "high-throughput",
      "quant": "nvfp4"
    },
    "sglang_version": "local build (PR #52910 + #52904, Beam equiv. 1dbed95e)",
    "speed": [
      {
        "workload": { "dataset": "SPEED-Bench throughput_1k", "isl": 1073, "osl": 256, "max_concurrency": 128, "num_prompts": 256 },
        "tokens_per_sec_per_gpu": 1770.1
      },
      {
        "workload": { "dataset": "SPEED-Bench throughput_1k", "isl": 1075, "osl": 1024, "max_concurrency": 128, "num_prompts": 256 },
        "tokens_per_sec_per_gpu": 1025.4
      }
    ],
    "notes": "Local G4 timing build had Beam code executable-equivalent (AST-verified) to 1dbed95e (PR #52910 + #52904 plus the DP+EP fix). Throughput counts input and output tokens per GPU. ISL is the mean. Medians cover five runs at OSL 256 and two runs at OSL 1024. The previous 64-request DFlash2 cell at cd11be88c0 with #52904 applied scored 96.51% on all 1,319 GSM8K problems with zero request errors using sgl-eval 0.1.3, temperature 0.7, top_p 0.99, max_tokens 32768, and FP8 KV."
  }
];
