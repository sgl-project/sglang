# HiCache representation identity v2 (experimental)

PR synchronization base: `8c64c435cdcc5aba98bf384ae1a36c8ddb31eb67`.
The original experiment used `17a58cd1086bd4e2fbbf4835d888560556333133`.
The original user prototype is preserved at commit `201f271ce1`.

## Behavior

The shared HiCache model namespace gains a `crep-v2-<128-bit digest>` tag:

- Ordinary `fp8_e4m3` with HiCache or decode KV offload: collect the model's resolved per-layer K/V
  calibration, after scale loading and tensor conversion. Both the device-scalar
  and host-float representations are encoded; no file names are used.
- Decode-only offload does not require `enable_hierarchical_cache`. The scheduler
  passes the target runner's calibration to both the unified-window host stack
  and the direct MHA/MLA controller, so offload writers and compatible prefill
  readers compose the same namespace. A draft worker's identity is not used.
- Native `MambaPoolHost` checkpoints: collect the actual temporal, convolution,
  and extra checkpoint buffer dtypes, shapes per slot, strides, page span, pool
  role, and global target layer IDs. No checkpoint values or device addresses
  are read. Capacity is excluded. `page_first` and `page_first_direct` share one
  byte format.
- Combine both descriptors before constructing `HiCacheStorageConfig.model_name`.
  Mooncake v1 KV and v2 auxiliary objects inherit the same prefix, as does File.
  Re-attaching storage re-reads state metadata and retains model calibration.
- Ordinary unquantized dense pools without state descriptors retain their old
  namespace. New FP8/native-state identities never fall back to old keys.

This changes SGLang, not the Mooncake store implementation. It adds no per-page
calibration reads or scale-candidate queries. Fingerprints describe a format or
static numerical configuration; they do not replace dynamic scale payloads.

## Explicit limits

- The new identities support attention TP=PP=CP=DCP=1 only. A nontrivial topology
  with a new identity is rejected at storage attachment instead of silently
  using a rank-local descriptor. Multiple independent TP=1 replicas are allowed.
- The calibration collector targets ordinary scalar E4M3 `RadixAttention`, not
  MXFP8, per-channel numerical calibration, or every out-of-tree attention path.
- Packed state page envelopes retain the existing storage-plan format tag;
  they do not receive the new native-state collector. Speculative/draft-state
  compatibility beyond the existing tags has not been audited end to end.
- Quantized INT8 recurrent-state L3 transport is not implemented or enabled.
  Its actual dynamic scales still need to travel with the state. Existing
  INT8-checkpoint/HiCache prohibitions remain in force.
- Online weight/scale replacement and cross-topology shared identities are not
  implemented here. Restart instances when changing calibration. This is not a
  replacement for checkpoint/weight identity.
- Validation of the scope below is not a GPU/Mooncake inference accuracy result.

## Cloud application

Use a clean checkout of the base commit, not an arbitrary installed SGLang tag:

```bash
git checkout --detach 8c64c435cdcc5aba98bf384ae1a36c8ddb31eb67
git switch -c experiment/hicache-representation-v2
git apply --check /path/to/hicache-representation-v2.patch
git apply /path/to/hicache-representation-v2.patch
git diff --check

# Activate the existing environment with dependencies matching this source.
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import sglang.srt.managers.cache_controller as c; print(c.__file__)'
python test/manual/hicache/test_representation_v2_portable.py
python -m pytest test/registered/unit/mem_cache/test_hicache_storage_format_tag.py -v
python -m pytest test/registered/unit/disaggregation/test_decode_offload_storage_identity.py -v
python -m sglang.launch_server --help
```

The cumulative patch includes the original prototype. Do not also apply the
prototype or the v1-to-v2 incremental patch. Preserve local edits before applying
anything; `git apply --check` must succeed first.

## Regression and inference checks

The portable suite uses real descriptor functions plus AST-extracted controller,
collector, and Mooncake key functions with explicit dependency doubles. It also
checks fresh filesystem readers. It needs only Python >=3.11 and does not import
torch, allocate GPU buffers, or connect to Mooncake.

The registered CPU suite additionally checks the actual model-scale collector
with CPU tensors and fresh `HiCacheFile` readers. It requires the normal SGLang
test environment. Run the pre-commit hooks for the changed files there as well.

For GPU validation, keep the source/dependencies fixed and compare base versus
patched independent TP=1 replicas. Within each case share the same model name,
namespace, prompt tokens, and backend tag. Reset L1/L2 by using a fresh reader;
retain the writer's L3 data. Use a separate test namespace for each case:

1. Equal calibration and state formats: cross-replica hit and correct readback.
2. Different ordinary FP8 calibration: patched reader misses old representation;
   compare its fixed-token logprobs to its own cold-cache reference.
3. Different native temporal/conv dtype or shape: distinct patched object keys.
   Verify that both actual model/backend configurations are supported before
   interpreting the result as an inference test.
4. Equal formats across restart/detach/attach: stable identity and continued hit.

Record effective calibration, the logged `HiCache cache representation` tag,
final object keys, L3 hit tokens, and output/logprob differences. Hashes/prefixes
alone prove isolation, not model accuracy. Do not call the role-level stop command
if it also stops the stores whose cache is being tested.
