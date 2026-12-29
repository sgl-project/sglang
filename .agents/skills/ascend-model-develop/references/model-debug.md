# Localize a model failure

Keep the exact failing command, first failing rank's log, model and tokenizer
revisions, seed, input token IDs and resolved backends. Reduce one variable at
a time while preserving the failure. Keep a known-good control. If a launch
fails before serving, set `LOG` to the first failing worker's log and scan it.

```bash
grep -nEi 'traceback|importerror|undefined symbol|out of memory|hccl.*(error|timeout)|exception' \
  "${LOG:?set LOG to the worker log}" | head -30
```

Read the surrounding stack and correlate rank timestamps. A wrapper timeout
can follow the original exception by minutes. For a live service, verify its
[resolved settings](environment-and-support.md) before changing launch flags.

| First symptom | Discriminating check |
| --- | --- |
| Import or launch failure | Check the installed wheel, shared libraries and available symbols in the worker's environment. Verify the selected architecture and backend before adding a fallback. |
| Missing weight or shape mismatch | Trace the first offending key through renames, packed QKV or experts, TP/EP slicing and quantization scales. Compare checkpoint, expected and loaded shapes on the same rank. Explain every skipped key. |
| Crash or hang | Find the earliest device error across ranks before the timeout. Compare group membership, step, collective order, tensor sizes and zero-token ranks. Separate a rank that exited early from an HCCL transport issue. |
| OOM | Identify the phase. Separate weights, KV capacity, graph buffers and temporary workspaces. Compare live vs reserved memory after request completion, abort and repeated reuse. |
| NaN, Inf or wrong output | Compare the same teacher-forced sequence against a trusted reference. Locate the first divergent tensor with matching inputs. Inspect dtype, strides, padding, scales, rotary positions, masks, KV indices and routing. |

For a graph-only failure use the [graph walkthrough](../../ascend-feature-development/references/graph-workflow.md).
An eager-only probe can miss the failing replay. For a suspected operator,
preserve its real inputs and use the [kernel workflow](../../ascend-kernel-develop/SKILL.md).

## Narrow an output mismatch

Replay the failing request on the control and candidate. If chat differs,
compare rendered token IDs, template arguments and tokenizer revisions.
Send identical `input_ids` via `/generate` to isolate the model from rendering.
For a deterministic reproducer, start with `temperature=0` and one output
token, then generate several. A mismatch on the first token points to prompt
processing or sampling. For a later mismatch, freeze the shared prefix
through the previous token before comparing the next distribution. Earlier
divergence invalidates downstream free-running token comparisons.

## Prefill and decode KL on Ascend

Reuse the token alignment and cache comparisons from
[KL consistency](../../kl-consistency-test/SKILL.md). Its NCCL settings do
not configure HCCL. A deterministic flag or repeated identical results at
one shape cannot establish batch invariance on Ascend.

1. Use an isolated test server. The [KL helpers](../../../../python/sglang/test/kl_test_utils.py)
   flush its cache. Replay the prompt plus generated IDs exactly once and
   align each output logprob with the input logprob scoring the same token
   at the same absolute position. Check token IDs and lengths before slicing.
2. On a known-good run of the same NPU stack, model, dtype, graph mode and
   TP/EP topology, hold a token's inputs and context fixed. Compare it alone
   and in larger batches across the actual prefill and decode shapes. Check
   the selected NPU kernels and, where used, HCCL collectives across message
   sizes. A TP1 pass cannot establish multi-rank invariance.
3. Compare cold `match`, `prefill_cache_hit` and `decode_cache_hit`. Record
   `cached_tokens`, skipped requests and the number of actual hits. A skipped
   helper provides no coverage. With shape effects controlled, divergence
   isolated to a hit path warrants inspecting restored state at page and
   window boundaries.
4. Calibrate tolerance on repeated known-good measurements before testing
   the candidate. Report the mean, tail and first outlier. Require evidence
   of batch invariance and equivalent state before expecting near-zero KL.
   If either remains uncertain, separate shape-dependent drift from cache
   errors before setting a gate.

Recheck the minimal case and the target deployment. Add a regression test
for the observed behavior using [write-sglang-test](../../write-sglang-test/SKILL.md).
