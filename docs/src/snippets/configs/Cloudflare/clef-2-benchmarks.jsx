// Accuracy measured through /v1/systemone on one NVIDIA H200 in BF16.
// GSM8K covers all 1,319 test problems in both four-choice and ten-choice formats (2,638 requests per edition).
// Belebele covers all 900 eng_Latn items.
export const benchmarks = [
  {
    match: { hw: "h200", variant: "clef-2", quant: "bf16", strategy: "balanced", nodes: "single" },
    accuracy: {
      gsm8k_v03_pct: 84.57,
      gsm8k_v021_pct: 91.43,
      belebele_eng_pct: 96.0,
    },
    notes: "Default PLE host offloading (66.88 GB GPU weights). GSM8K 0.3 (84.57%) and 0.2.1 (91.43%) each run 2,638 requests across 1,319 problems, and Belebele eng_Latn runs 900 items.",
  },
]
