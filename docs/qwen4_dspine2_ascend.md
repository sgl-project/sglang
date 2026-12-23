# Qwen4-DSpine2 on Ascend

Pair the 40-layer Qwen4-35B-A3B target with a matching v2 draft.
Set `--speculative-algorithm DSPINE2` and
`--speculative-draft-model-path <draft-checkpoint>`.
The block has one anchor and seven proposals. Keep the resolved width at eight.

Use colocated tensor parallelism, BF16 embeddings and output head, unquantized
BF16 QSA cache, native auxiliary capture and a target with GDN verify commit.
The draft uses BF16 even if the checkpoint requests FP8 packing.
NPU Triton and ACLGraph support are required. Keep target verify graphs
enabled and configure capture buckets to cover scheduled batches.
Stochastic rejection runs outside the draft and target graphs.
