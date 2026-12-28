# Precision debugging: find the first difference

Use only after a valid low [GPQA score](gates.md#g2-gpqa-diamond-accuracy), a concrete correctness defect (e.g. invalid state or NaN), or an explicit determinism request. Different greedy continuations or logprobs alone are not an accuracy failure. Do not require golden logits, bitwise repeatability or a layer trace for routine acceptance. If triggered, start with the saved failing case and find where equivalent inputs first diverge, then test why.

Keep one owner and the original [device scope and service locks](adaptation.md#device-ownership). Reuse a healthy service if it can answer the question. Under `static-only`, inspect saved evidence only. Keep probes and private data in a new trial. Never replace an original failure, tune for speed or change the [locked verdict](gates.md#g2-gpqa-diamond-accuracy).

For a low GPQA score, first verify the dataset, grader, template, output budget and recurring failure pattern. A single missed question does not establish a numerical bug. Choose a reproducible case that distinguishes a serving or model defect from normal sampling variation. For state errors start at the failing state boundary. Use token alignment below only when comparing numerical paths.

## 1. Pick the smallest failing pair

Freeze the revision, actual weights and quantization, token IDs **after** templating, sampler settings, topology, graph and cache state. Record the actual forward mode, active/padded rows, sequence lengths, positions, rank and dispatch. Concurrent requests need not share a forward. Identify each request and its actual row at every step.

| Symptom | First comparison | If it fails |
| --- | --- | --- |
| Same request varies | Same process, rank and shape, one fresh request at a time, no prefix hits | Trace two disagreeing runs now. No external reference is needed to localize instability. |
| Stable alone, changes in a batch | Solo vs duplicate rows, then permute the same rows or change a neighbour length | Check row mapping, padding, kernel selection and reduction order. |
| Stable fresh, changes with reuse | Same logical prefix recomputed vs restored; confirm actual hit length | Compare state writes/reads, positions, masks, slot lifetime and page boundaries. |
| Only graph, speculation or distributed path differs | Matched eager vs replay, ordinary vs verified tokens, or equivalent sharding | Trace the first boundary specific to that path. Never compare a partial shard with a full sum. |
| Stable but wrong | Same checkpoint and token history against an independent equivalent reference or verified good revision | Check loader and math; bisect versions only if the reproducer is stable. |

Choose one row, not the entire matrix. If a simpler pair already fails, use it. If only the original large case fails, retain its trigger. Record repetitions and mismatches. A negative toggle test only shows that the fault can occur without that feature; verify the actual branch ran.

## 2. Align the token history

- Verify effective greedy/sampling path, penalties, masks and stop rules. Capture raw output IDs, not re-tokenized prose. Compare model scores, processed scores and selected IDs separately. Equal scores but different IDs points downstream; equal IDs but different rendered text points to decoding or parsing.
- Find the first different raw ID and the earliest score drift **before or at** that decision. Record the top two IDs, score gap and value changes for both candidates. An argmax flip near a tie differs from a large error. Seeds alone do not guarantee numerical repeatability.
- Compare the same next-token prediction after the same consumed prefix. To keep comparing beyond a split, feed both sides the same recorded tokens (teacher forcing). Verify token IDs, absolute positions and embedding rows; account for the one-token shift in input logprobs. A single prefill scoring pass does not reproduce a decode-only failure: replay the original steps, cache and shapes when needed.

## 3. Trace layer, then operator

First prove the failure survives instrumentation. Prefer existing `sglang.srt.debug_utils.dumper` and `sglang.srt.debug_utils.comparator` if present and functional on the pinned backend. For prefill/decode and prefix comparisons consult `kl-consistency-test` if available. Verify coverage; graph replay may skip Python hooks. If needed use a small temporary probe at the executed call site, not an entire new harness.

1. Limit collection to the failing requests and steps. Start after warmup, bound disk use and check hit counts. Keep rank/request/step/row identifiers with captures. Avoid host synchronization inside the hot path; if tracing suppresses the failure, record that and narrow the probe.
2. Compare the same logical token at block boundaries: embedding, attention and residual, MLP/MoE and residual, final norm and head. For intermittent failures capture small summaries across layers in the **same failing pair**. Use exact fingerprints for equal representation and shape; for numerical comparisons use aligned values, finite counts, RMS, max absolute error and relative L2 with a zero-norm check. Cosine alone misses scaling errors. A summary can screen candidates, not prove equality. Keep the earliest difference as well as the first material amplification.
3. Narrow to the first suspect block. Save only the inputs, outputs and necessary state around that boundary. If inputs already differ, move upstream. Compare each branch before a join. Equal explicit inputs alone do not identify a faulty operator:

| Path | Check before attributing the difference |
| --- | --- |
| Attention / indexer | Logical KV positions, valid lengths, page map and actual values read; masks, RoPE, selected block set **and order**, cutoff ties, split/merge sizes. |
| MoE | Router scores, K vs K+1 gap, selected IDs, weights and order. Compare token-to-expert permutation, group counts, empty/padded rows, inverse mapping, routed and shared outputs before combine. Use routed-expert readback if supported. |
| Quantized projections | Loaded slices vs checkpoint, packed order and per-shard scales/offsets; dynamic activation scales, clipping, rounding, accumulation dtype and fused epilogue. A dequantized dense approximation is not automatically a golden reference. |
| Parallel / stateful ops | Compare rank-local inputs at the same shard boundary, then collective outputs. Check valid rows, buffer initialization, stream dependencies and state ownership. Compare logical contents, not physical addresses. |

## 4. Replay and prove the fix

Replay the captured inputs and metadata with the smallest authorized device group that preserves the failure. Test repeatability first. Hold everything else fixed and change **one** factor, e.g. row placement, tie ordering, reduction split or implementation. Use a trusted equivalent reference where possible. Reintroduce the original condition to confirm the effect. Do not blame a kernel if its inputs, state or invocation were not equivalent.

Return the reproduction counts, last matching and first differing boundaries, actual metrics, raw evidence paths and hashes, and one discriminating next test. Distinguish **reproduced**, **localized**, **mechanism verified** and **fixed**. If unresolved, name the narrowest unverified interval. After a minimal fix, rerun the failing path and affected [state checks](gates.md#g3-state-graph-speculation). If the final GPQA score triggered the fix, rerun full G2 on the repaired, uninstrumented candidate. For earlier defects rerun the affected checks, not GPQA. Keep explicit reproducibility tests separate from the accuracy verdict.
