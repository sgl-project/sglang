# DeepGEMM-Ascend Shared Expert

DeepGEMM can fuse the single replicated MXFP8 shared expert into MegaMoE on Prefill and target Decode workers. The fusion requires a rebuilt DeepGEMM-Ascend extension and its matching device headers. Run the following in an Ascend build environment with PyTorch, torch-npu and CANN configured.

```bash
patch_dir=$(mktemp -d)
patch_ref=caba85df56cd583507adbe2ed346e6dffe41bc75
patch_url="https://raw.githubusercontent.com/AkiYangDev/sglang/$patch_ref/3rdparty/ascend/deepgemm"
curl -fLsS "$patch_url/late-weight-dense.patch" -o "$patch_dir/late-weight-dense.patch"
curl -fLsS "$patch_url/prefill-fusions.patch" -o "$patch_dir/prefill-fusions.patch"

git clone https://github.com/deepseek-ai/DeepGEMM-Ascend.git
cd DeepGEMM-Ascend
git checkout fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
git submodule update --init --recursive
git apply "$patch_dir/late-weight-dense.patch"
git apply --include='*/mega_moe.hpp' --include='deep_gemm/mega/inference.py' "$patch_dir/prefill-fusions.patch"
python -m pip install --no-build-isolation .
```

`late-weight-dense.patch` provides the routed numerics used by the comparison. The second command selects the shared-expert changes from the archived vendor patch. Existing builds with the routed patch already applied can start from that command and rebuild.

## Prefill

Add these arguments to your DeepSeek V4.1 Flash PD Prefill worker command. Use one Ascend 950 node with eight NPUs, eager Prefill and static expert placement. Leave PP, CP, speculative decoding, role switching, EPLB, single-batch overlap and two-batch overlap at their defaults.

```bash
--disaggregation-mode prefill \
--tp-size 8 --attn-dp-size 8 --ep-size 8 \
--disable-prefill-cuda-graph \
--moe-a2a-backend ascend_ops \
--ep-dispatch-algorithm static \
--moe-ascend-ops-config '{"prefill":"fused_op","decode":"low_latency","fused_op_provider":"deepgemm"}'
```

The regular overlap scheduler can run with the fused Shared Expert. Add `--disable-overlap-schedule` for a synchronous comparison.

To additionally use MegaGate, set `SGLANG_OPT_DEEPGEMM_MEGA_GATE=1` before
starting the worker. The pinned DeepGEMM-Ascend source exports `bf16_mega_gate`.
If the installed build lacks this entry point, the worker uses the ordinary
router, logs a warning once, and still fuses the shared expert. The worker also
uses the ordinary router when a layer's batch exceeds
`SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK` (8,192 rows by default).

## Decode

Set `SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT=1` on every Decode node before launching the worker. The
startup log reports `target_shared_expert=True` when fusion is selected.
Set the variable to `0` or unset it for the routed-only DeepGEMM baseline.
The local offline benchmark config selects DeepGEMM for both phases when
using `--moe-provider deepgemm`. Set the same variable to enable shared
fusion for its target model, including in a Prefill-only offline run.

```bash
export SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT=1
```

Add these arguments to the PD Decode command. Use fixed worker roles, PP1/CP1
and static expert placement. TP, attention DP and EP must have the same size
(8 or 32), with matching TP and EP rank order.

```bash
--disaggregation-mode decode \
--tp-size 8 --attn-dp-size 8 --ep-size 8 \
--disable-prefill-cuda-graph \
--moe-a2a-backend ascend_ops \
--ep-dispatch-algorithm static \
--moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}'
```

The shared-expert flag applies to the target. A DSpark draft using DeepGEMM
Decode keeps its own routed-only workspace on the same EP group. For DSpark4,
select the draft provider explicitly. The eight-NPU run used these settings:

```bash
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static
```

```bash
--speculative-algorithm DSPARK \
--speculative-dspark-block-size 4 \
--speculative-num-draft-tokens 5 \
--speculative-draft-attention-backend ascend \
--speculative-moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}'
```

To use the CANN draft instead, replace the last argument with:

```bash
--speculative-moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency","fused_op_provider":"cann"}'
```
