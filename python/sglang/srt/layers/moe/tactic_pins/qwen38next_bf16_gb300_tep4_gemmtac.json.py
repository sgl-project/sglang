{
 "_metadata": {
  "gpu": "NVIDIA GB300",
  "sm": "10.3",
  "layout": "TEP4 decode (tp 4, no DP attention)",
  "image": "lmsysorg/sglang:qwen38-fn-gb300-7b6b75e",
  "measured": "TRTGAP L3/gemmtac gemm_sweep.py, CUDA graphs, cold weights, >= 3 s per candidate (sweep-tep2)",
  "in_server": "TEP4 c4 -0.022/-0.026, c5 -0.108/-0.116 ms/step on two nodes (L3/gemmtac/RESULT.md)"
 },
 "entries": [
  {
   "m": 16,
   "n": 2560,
   "k": 1536,
   "kind": "mid",
   "plan": [
    3,
    4,
    8,
    0,
    16
   ],
   "mpad": 16,
   "note": "outproj_tp4: mid:mp16:ks3:st8:l20 2.494 us vs stock 3.774 (cublas)"
  },
  {
   "m": 20,
   "n": 2560,
   "k": 1536,
   "kind": "mid",
   "plan": [
    3,
    4,
    10,
    1,
    16
   ],
   "mpad": 32,
   "note": "outproj_tp4: mid:mp32:ks3:st10:l21 2.577 us vs stock 3.927 (cublas)"
  },
  {
   "m": 16,
   "n": 320,
   "k": 2560,
   "kind": "mid",
   "plan": [
    8,
    4,
    8,
    0,
    16
   ],
   "mpad": 32,
   "note": "shgu_tp4: mid:mp32:ks8:st8:l20 2.161 us vs stock 4.732 (cublas)"
  },
  {
   "m": 20,
   "n": 320,
   "k": 2560,
   "kind": "mid",
   "plan": [
    8,
    4,
    8,
    0,
    16
   ],
   "mpad": 32,
   "note": "shgu_tp4: mid:mp32:ks8:st8:l20 2.182 us vs stock 4.755 (cublas)"
  },
  {
   "m": 16,
   "n": 3584,
   "k": 2560,
   "kind": "warp_splitk",
   "tactic": [
    32,
    16,
    256,
    8,
    2
   ],
   "note": "qkv_tp4: wk:(32, 16, 256, 8, 2) 3.906 us vs stock 4.238 (tgv-default)"
  },
  {
   "m": 20,
   "n": 3584,
   "k": 2560,
   "kind": "tgv",
   "tactic": 21,
   "note": "qkv_tp4: tgv:21 4.428 us vs stock 4.825 (tgv-default)"
  },
  {
   "m": 16,
   "n": 4096,
   "k": 2560,
   "kind": "warp_splitk",
   "tactic": [
    32,
    16,
    256,
    8,
    2
   ],
   "note": "qkvx_tp4: wk:(32, 16, 256, 8, 2) 4.286 us vs stock 4.512 (tgv-default)"
  },
  {
   "m": 20,
   "n": 4096,
   "k": 2560,
   "kind": "tgv",
   "tactic": 21,
   "note": "qkvx_tp4: tgv:21 4.618 us vs stock 5.398 (tgv-default)"
  },
  {
   "m": 16,
   "n": 640,
   "k": 2560,
   "kind": "mid",
   "plan": [
    8,
    4,
    10,
    0,
    16
   ],
   "mpad": 32,
   "note": "idx: mid:mp32:ks8:st10:l20 2.202 us vs stock 4.822 (cublas)"
  },
  {
   "m": 20,
   "n": 640,
   "k": 2560,
   "kind": "mid",
   "plan": [
    8,
    4,
    10,
    1,
    16
   ],
   "mpad": 32,
   "note": "idx: mid:mp32:ks8:st10:l21 2.226 us vs stock 4.741 (cublas)"
  },
  {
   "m": 16,
   "n": 512,
   "k": 2560,
   "kind": "mid",
   "plan": [
    8,
    4,
    8,
    0,
    16
   ],
   "mpad": 32,
   "note": "router: mid:mp32:ks8:st8:l20 2.161 us vs stock 4.614 (cublas)"
  },
  {
   "m": 20,
   "n": 512,
   "k": 2560,
   "kind": "mid",
   "plan": [
    8,
    4,
    8,
    1,
    16
   ],
   "mpad": 32,
   "note": "router: mid:mp32:ks8:st8:l21 2.179 us vs stock 4.768 (cublas)"
  },
  {
   "m": 16,
   "n": 4120,
   "k": 2560,
   "kind": "tgv",
   "tactic": 18,
   "note": "gdnin_tp4_ref: tgv:18 4.596 us vs stock 6.036 (cublas)"
  },
  {
   "m": 20,
   "n": 4120,
   "k": 2560,
   "kind": "tgv",
   "tactic": 21,
   "note": "gdnin_tp4_ref: tgv:21 4.642 us vs stock 6.610 (cublas)"
  }
 ]
}
