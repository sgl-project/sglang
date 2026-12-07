// Hy3 per-cell benchmark numbers, keyed by the same `match` tuple as hy3.jsx cells.
// See _deployment.jsx for the speed/accuracy schema.
// H200 BF16 low-latency + balanced verified on 8×H200 (sgl-eval, single-shot, temp=0).
// FP8 cells not yet verified.
export const benchmarks = [
  { match: { hw: "a3",    variant: "default", quant: "bf16", strategy: "balanced",        nodes: "single" }, sglang_version: "c5bd3d7dce", accuracy: { gsm8k_1shot_pct: 96.59 }, notes: "Measured with cann9.0.0-a3-v0.5.16. See the Ascend A3 benchmark section for the environment, performance results, and reproduction commands." },
  { match: { hw: "h200",  variant: "default", quant: "bf16", strategy: "low-latency",     nodes: "single" }, gsm8k_pct: 95.75 },
  { match: { hw: "h200",  variant: "default", quant: "bf16", strategy: "balanced",        nodes: "single" }, gsm8k_pct: 95.83 },
  { match: { hw: "b200",  variant: "default", quant: "bf16", strategy: "low-latency",     nodes: "single" } },
  { match: { hw: "b200",  variant: "default", quant: "bf16", strategy: "balanced",        nodes: "single" } },
  { match: { hw: "b300",  variant: "default", quant: "bf16", strategy: "low-latency",     nodes: "single" } },
  { match: { hw: "b300",  variant: "default", quant: "bf16", strategy: "balanced",        nodes: "single" } },
  { match: { hw: "gb300", variant: "default", quant: "bf16", strategy: "low-latency",     nodes: "single" } },
  { match: { hw: "gb300", variant: "default", quant: "bf16", strategy: "balanced",        nodes: "single" } },
  { match: { hw: "gb200", variant: "default", quant: "bf16", strategy: "low-latency",     nodes: "single" } },
  { match: { hw: "gb200", variant: "default", quant: "bf16", strategy: "balanced",        nodes: "single" } },
  { match: { hw: "h200",  variant: "default",  quant: "fp8",  strategy: "low-latency",     nodes: "single" } },
  { match: { hw: "h200",  variant: "default",  quant: "fp8",  strategy: "balanced",        nodes: "single" } },
  { match: { hw: "b200",  variant: "default",  quant: "fp8",  strategy: "low-latency",     nodes: "single" } },
  { match: { hw: "b200",  variant: "default",  quant: "fp8",  strategy: "balanced",        nodes: "single" } },
  { match: { hw: "b300",  variant: "default",  quant: "fp8",  strategy: "low-latency",     nodes: "single" } },
  { match: { hw: "b300",  variant: "default",  quant: "fp8",  strategy: "balanced",        nodes: "single" } },
  { match: { hw: "gb300", variant: "default",  quant: "fp8",  strategy: "low-latency",     nodes: "single" } },
  { match: { hw: "gb300", variant: "default",  quant: "fp8",  strategy: "balanced",        nodes: "single" } },
  { match: { hw: "gb200", variant: "default",  quant: "fp8",  strategy: "low-latency",     nodes: "single" } },
  { match: { hw: "gb200", variant: "default",  quant: "fp8",  strategy: "balanced",        nodes: "single" } },
];
