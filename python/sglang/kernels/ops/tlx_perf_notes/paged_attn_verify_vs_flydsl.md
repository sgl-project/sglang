# Full-layer verify attention: TLX vs FlyDSL

**TLX path.**
- Wrapper: `kernels/ops/attention/muse_verify_tlx.py`, on the vendored `kernels/ops/attention/tlx_paged_attn_decode.py`
  (`tlx.ops.paged_attention_decode`).
- Flag: `SGLANG_ROCM_MUSE_VERIFY_TLX` (default off). Kernel name `full_tlx` in `srt/layers/attention/aiter_backend.py`.

**Baseline.** FlyDSL `muse_verify_fly` (`kernels/ops/attention/muse_verify_flydsl.py`), followed by its merged
reduce + RMSNorm x sigmoid gate kernel.

**Muse shape.** 8 verify tokens, GQA 8, D64, FP8 e4m3 KV with per-tensor scales, page 16, 2 KV heads per GPU at TP8,
contexts from 2K to 190K.

## Plan selection

The upstream auto plan for query length 8 takes the LDS path, which is 1.2-2.5x slower than FlyDSL. The wrapper forces:
- the direct-KV plan;
- block_n 256 and 4 warps;
- splits sized to about 512 programs, swept at 1x190K, 4x131K and 8x32K.

## Measurements

Per kernel, L2 flushed before each call:

| Requests x context | FlyDSL | TLX partition | TLX reduce |
|---|---|---|---|
| 1 x 190K | 39.4 us | **28.9 us** | 4.7-4.9 us |
| 4 x 131K | **58.7 us** | 62.2 us | 4.7-4.9 us |
| 8 x 32K | 33.4 us | 32.1 us | 4.7-4.9 us |
| 8 x 131K | 111.3 us | **102.7 us** | 4.7-4.9 us |

**Graph replay.** With L2 flushed once per 20-call graph, so later calls run warm, TLX/FlyDSL is 0.80-1.20x:
- 1 request at any context: 0.80-1.02x.
- 2-8 requests at 32K and above: 1.07-1.20x.

**Accuracy.** Both are at the BF16 rounding of an fp32 reference, including mixed lengths from 8 to 190K.

**Server, per full-layer verify call:**

| | TLX | FlyDSL |
|---|---|---|
| Attention | 28.3 us | 37.8 us |
| Reduce | 4.8 us | merged with norm-gate |
| Separate `_rms_norm_gate_fwd` | 6.3 us | none |
| Total | 39.4 us | 42.6 us |

TLX is ahead in the server even while paying for the extra launch.

## Where TLX loses, and why

| | TLX direct-KV plan | FlyDSL |
|---|---|---|
| Softmax form | row-major, 256 keys split over 4 warps | transposed, one wave per KV head |
| Per-tile sync | 20 `s_barrier` + 47 `s_waitcnt` per 256-key tile: cross-warp row max/sum and K^T / P layout conversions through LDS (`tlx_paged_attn_decode.py` `_online_softmax_step`) | no barrier in the loop; in-lane reductions plus 2 permlane swaps |
| Registers | 245 VGPR, 26 SGPR spills, 2 waves | 258 VGPR, 1 workgroup per CU (162 KB LDS) |
| Rescale | every tile | lazy (threshold 2^8), skipped per wave |
| K path | through layout conversions | HBM straight into MFMA operand registers, with NS register slots in flight |
| Grid | power-of-two splits, about 512 programs | non-power-of-two `work_splits`, exactly one workgroup per CU |

1. **The separate norm-gate launch (6.3 us in the server).** The only in-server loss.
   - **Fix (SGLang side):** pass `out_gate` to the TLX decode phase 2, which fuses the RMSNorm x sigmoid gate the way
     FlyDSL's reduce does.
2. **Grid quantization at 4x131K.** 512 programs fit 256 CUs badly at that shape.
   - **Fix (SGLang side):** size splits so programs come out to an exact multiple of the CU count, as FlyDSL's
     `work_splits` does.
3. **Cross-warp barriers per tile.** Inherent to the row-major plan.
   - A one-wave-per-head transposed plan avoids them. That needs per-wave control flow.
4. **Rescale on every tile.**
   - FlyDSL's lazy rescale needs a wave-uniform branch. uTLX lacks it (`warp_predicate` is a select and `warp_any` is
     CTA-wide). See `utlx_from_fbtriton.md` item 1.

Verify hardware counters were not collected. This analysis comes from the ISA and timing.

## Reproduce

Out-of-tree scripts: `bench_verify.py` (graph replay) and `verify_prof.py` (per-kernel, torch profiler). Server A/B:
`SGLANG_ROCM_MUSE_VERIFY_TLX=0|1`.
