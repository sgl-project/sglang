# Disaggregated serving with SCALA

Use SCALA prefill with a native decoder through SGLang's existing bootstrap,
router and NIXL transfer path. Dynamo is not required. The implementation is
experimental: CPU contract tests do not establish GPU correctness, network
compatibility or peak HBM behavior.

## Limits

- SCALA decode into canonical host memory is experimental. Use CPU tensor retraction backups and disable KV offload on that role.
- NIXL only, matching prefill/decode attention TP.
- Fully streamed recurrent state; no `--scala-resident-layers` selection.
- No disaggregation staging buffer, KV checksum or FP4-MX KV transfer.
- Existing SCALA model, graph, precision and parallelism restrictions apply.
- Chunk-level transfer across all layers; layer-wise streaming is deferred.

### DCP transfer paths

Reuse native NIXL topology validation, token ownership and descriptor generation:

| Prefill DCP | Decode DCP | Transfer |
|---|---|---|
| 1 | 1 | Native page copies from canonical DRAM |
| 1 | N > 1 | MLA/hybrid MLA token relayout directly from DRAM to each decoder rank's VRAM |
| N > 1 | Same N | Rank-local physical page copies between matching DCP ranks |

Other repartitioning, including N > 1 to 1, remains rejected by native NIXL.
Matching attention TP is required for every row in this table. Existing SCALA
model restrictions still apply: Kimi Linear permits TP2/DCP2 prefill; Kimi K3
permits TP16/DCP2 or TP16/DCP16 prefill. DCP prefill uses the existing eager
execution path. Dense Qwen remains DCP1.

For matching DCP, the scheduler allocates virtual pages of physical page size
times DCP size; native PD translates them into each rank's physical page IDs.
SCALA exports the same rank-local physical layout from canonical storage.
For DCP1 to N, native NIXL selects token rows owned by the destination rank.
SCALA gathers these rows into bounded pinned Grace buffers so the native NIXL
sender can coalesce them into contiguous transfers. Destination indices and
native physical page identities remain unchanged. Unconfirmed read retirement prevents reuse. These are CPU packing buffers; no repacked KV
tensor or transfer staging buffer is added in HBM. Matching-DCP page copies
continue to read canonical storage directly.

For an otherwise valid SCALA launch, add `--disaggregation-mode prefill
--disaggregation-transfer-backend nixl` to the
prefill server. The native overlap scheduler can remain enabled. Launch the
same checkpoint and compatible geometry on a
native server with
`--disaggregation-mode decode --disaggregation-transfer-backend nixl`. Use
SGLang's PD router as documented in
[native PD disaggregation](../docs/docs/advanced_features/pd_disaggregation.mdx).
