# DMTP regression checks

The optional `SGLANG_DMTP_FUSED_T1_STATE=1` path requires
`SGLANG_MTP_PREFIX_TWO_DRAFT_GRAPHS=1`. It fuses request-slot T1 state
transport and validation; the default remains off. Slot reuse invalidates
cached proposals. The shared state module has no QSA attention dependency.
Use `test_turbo_fused_state.py` for byte-exact transport, request reuse,
sampling invalidation, and CPU/CUDA coverage.

Run from the repository root with a matching SGLang runtime:

```bash
python -m unittest discover -s test/manual/dmtp -p 'test_*.py' -v
```

The common dense path supports the configured tensor-parallel size; it is not
restricted to TP4. PP, attention DP/CP, and other unsupported recipes still fail
explicitly rather than silently changing the execution path.

`SGLANG_MTP_PREFIX_TWO_DRAFT_GRAPHS=1` records the MTP sampling/conditioning tail
and the DFlash sampling tail in their parent graphs. Request-indexed prefetched
proposals must be invalidated when slots are recycled or sampling state changes.
Graph weight/layout changes require a restart. The regression tests also cover
embedding/conditioner replacement and sampling-row refresh.

On Ascend, `SGLANG_DFLASH_SEQUENTIAL_VERIFY=1` enables the greedy B1/B2
correctness path that replays target verify slots through regular decode. It
requires an explicit `--max-running-requests` of 1 or 2 and is rejected for other
backends. It is slower than batched verify and is not a performance optimization.
This path preserves every final-norm target hidden row in independent staging
for native MTP commit; the separate DFlash aux feature tensor is not a substitute
for those normalized rows. Prefix-cache hits rebuild private MTP KV from cached
target hidden rows in bounded continuation chunks rather than one full-length
replay; cached prefixes may contain generated tokens. The mock tests cover
metadata and state layouts; real TP2 output parity is still required.

These operator and lifecycle tests do not replace real-model CUDA Graph, KV
parity, or tensor-parallel generation checks. QSA-specific optimizations are
maintained on `main` and are outside the Ascend graph prototype.

## Ascend target and draft graph prototype

The following independent, default-off switches enable the experimental Ascend
NPUGraph paths:

```bash
export SGLANG_DMTP_ASCEND_TARGET_GRAPH=1
export SGLANG_DMTP_ASCEND_DRAFT_GRAPH=1
```

Use `--cuda-graph-backend-decode full` and the existing graph batch-size options,
with prefill graphs and overlap scheduling disabled. The target-only prototype
requires the first switch. Adding the second captures the DFlash draft body and
its fixed attention metadata. Selector execution, native MTP commit, draft KV
append and prefill remain outside these graphs. This is not full DMTP graph mode
and does not enable the legacy CUDA/FA3 graph switches.

Select `off`, `target`, `draft`, or `on` once at startup with `DMTP_GRAPH_MODE`
on every TP rank. The default is `on`, subject to the two independent feature
switches above. `DMTP_GRAPH_CONTROL_FILE` was removed and is rejected at startup:
rank-local files must not select different graph modes. Use separate server
processes for A/B tests. An enabled part must have a real full decode graph
runner and eager prefill runner. Every disabled part is explicitly barred from decode replay,
including a full target runner when only draft is enabled. Startup rejects an
unknown runner or a prefill graph instead of failing in the scheduler.

`DMTP_PHASE_EVENTS_DIR` enables optional per-rank NPU stream-event timing. Each
round is synchronized and written before the worker returns, including the last
round, so no extra request is needed to flush timing records. This profiling mode
is not free and should be held constant across compared configurations. These
controls are experiment interfaces, not production scheduling policy.

The Ascend adapter gathers the most recent 4096 committed-prefix positions plus
eight draft slots into a right-aligned, statically shaped masked SDPA layout.
Startup rejects any other configured anchor window instead of silently reading
4096 tokens. Slot and mask preparation is captured in the graph, so replay
consumes live pool mappings rather than capture-time addresses. Ascend dense
graph metadata also contains an eight-token verify-length adjustment. Before
removing that adjustment, the adapter checks that both the live batch and
attention metadata lengths equal committed prefix + 8; paged, MLA and quantized
layouts with independent length buffers are rejected rather than shifting the
window. The eager path retains its original variable-length behavior unless
`SGLANG_DMTP_ASCEND_FIXED_SDPA_EAGER=1` explicitly selects the same fixed layout.
Use separate server processes for fixed-eager/graph A/B and token-parity checks.
`SGLANG_DMTP_ASCEND_DRAFT_PARITY_CHECK` is rejected at startup: repeating a live
batch would write the same KV slots and in-place recurrent state twice, so its
result is not valid online token-parity evidence.

Ascend native-MTP prefill and prefix-cache hits rebuild all native tokens in
256-token continuation chunks whenever a prefix is present or the input exceeds
one chunk. During target-chunked cold prefill, intermediate chunks only populate
the target normalized-hidden cache; each request rebuilds native MTP once when
its final target chunk arrives. Each native chunk reads its complete KV history,
so its bool causal mask is `query_width × (prefix + query_width)`, not a fixed
256 by 512 entries. The final chunk of a 32K request uses a `256 × 32768` bool
mask (8 MiB), 128 times smaller than the original 32K-square 1 GiB mask. Native
prefix KV is not reused: the whole native sequence is still replayed in bounded
chunks. Small inputs without a prefix retain the original single-pass native path.

### Validation snapshot, 2026-12-06

The real-weight run used Qwen3.6-27B on two 910B3 devices, TP2, BF16, greedy
sampling and two GSM8K prompts. Each mode used a 64-token warmup followed by two
256-token rounds for each of B1 and B2. TPOT below is mean per-request
`e2e_latency / 256`, including prefill; throughput is for the whole batch.
The comparison holds target graphs and fixed-layout draft attention constant,
so it isolates enabling the draft graph rather than changing attention layout.

| Batch | Fixed eager draft TPOT | Graph draft TPOT | TPOT speedup | Eager -> graph batch output token/s | Accept length |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 20.8425 ms | 16.4688 ms | 1.2656x | 47.9484 -> 60.6689 | 4.7407, unchanged |
| 2 | 20.3593 ms | 16.3270 ms | 1.2470x | 90.8746 -> 113.5550 | 5.2148, unchanged |

The draft stage's NPU event time decreased from 23.7861 to 8.3306 ms/round at
B1 and from 23.6065 to 8.7801 ms/round at B2. Against the separately measured
original target-only graph (21.7027 ms at B1 and 21.1029 ms at B2), the final
TPOT speedups are 1.3178x and 1.2925x respectively.

All 12 measured requests matched the non-speculative reference token for token;
all six eager/graph pairs matched, with unchanged accept lengths. Both TP ranks
completed 126 decode rounds at B1 and 90 at B2. Real target and draft replays
were audited, and no selector or native-MTP graph was used. Separate B1/B2
operator probes changed prefix/Q/K/V and found graph and same-layout eager
output, K-pool and V-pool bitwise equal. Fixed masked SDPA is not bitwise equal
to the original variable-length eager attention, so this is not a claim of
bitwise equivalence between those two attention implementations.

At commit `9231b39`, the complete manual regression suite passed 79 tests,
including the eight fixed-graph tests in `test_ascend_fixed_graph.py`. That
snapshot did not cover B>2, sampling, long-context or production-load SLAs. The fixed 4096+8 layout
adds attention work and graph memory and is not a native paged-attention
implementation. Selector/native-MTP capture, native variable-layout attention
and broader workload validation remain future work.

### Independent-process review follow-up, 2026-12-06

The review configuration used Qwen3.6-27B on 910B3, TP2, BF16, greedy sampling,
eager prefill, overlap scheduling off and full decode graphs at B1/B2. Modes ran
in separate server processes with startup-fixed graph controls. Each mode ran a
64-token B2 warmup, two 256-token B2 rounds, a 64-token B1 warmup after changing
request slots, two 256-token B1 rounds, a 4352-token window-crossing request and
another B1 request after that window. TPOT is mean request `e2e_latency / 256`,
including prefill. References are the first no-spec graph outputs for each
request and output length; warmup prefixes are not reused as longer-request
references. DMTP runs included synchronous per-round phase-event profiling;
no-spec and DFlash2 did not, so include that instrumentation difference when
interpreting the end-to-end ratios.

| Configuration | B1 TPOT | B1 speedup vs no-spec | B2 TPOT | B2 speedup vs no-spec |
| --- | ---: | ---: | ---: | ---: |
| No-spec graph | 35.6101 ms | 1.0000x | 36.7527 ms | 1.0000x |
| DMTP target graph + fixed eager draft | 19.4587 ms | 1.8300x | 20.9851 ms | 1.7514x |
| DMTP target + draft graph | 15.2271 ms | 2.3386x | 17.0883 ms | 2.1508x |
| DFlash2 target + draft graph | 23.9057 ms | 1.4896x | 28.7637 ms | 1.2777x |

Keeping target graph and the fixed draft-attention layout constant, enabling the
DMTP draft graph improved TPOT by **1.2779x at B1** and **1.2280x at B2**.
DMTP target+draft was about **1.57x / 1.68x** DFlash2's TPOT at B1/B2. Mean
accept lengths were 5.3333 / 5.2148 for both DMTP modes and 2.4381 / 2.1994 for
DFlash2. All 11 requests in each speculative configuration matched the
corresponding no-spec reference token for token. All 11 DMTP graph/fixed-eager
pairs also matched with unchanged accept lengths. Target and draft replay were
audited in the relevant graph configurations, including both DFlash2 runners.
This exceeds the 1.10x end-to-end threshold at both measured batch sizes, without
claiming coverage of other workloads.

The earlier same-process `DRAFT_PARITY_CHECK` diagnostic is retired: its second
forward repeated live KV writes and could also mutate recurrent state, so it is
not accepted as online token-parity evidence. Fixed-eager and graph outputs must
be compared in separate processes; the KV-safe operator probes above remain
independent evidence. A separate dummy-weight draft-only startup test showed
real draft replay with no target replay. The target/fixed-eager run archived 905
complete phase records per TP rank, including the final EXTEND record, without an
extra flush request. At commit `2ad2821`, the complete manual suite passed
**87 tests**: 71 pre-existing checks and 16 in `test_ascend_fixed_graph.py`.

This follow-up covers B2-to-B1 slot changes and generation across the 4096-token
draft window. It does not establish B>2, sampling, or production-load SLAs, and
it does not bring selector or native-MTP execution into the DMTP graphs.

### 32K prefix-cache follow-up

The 32K test used `DMTP_GRAPH_MODE=on` with radix cache enabled,
`--hybrid-cache-checkpoints-level 3` and `--chunked-prefill-size 256`. These cache
settings publish intermediate Mamba states near the end of the prompt. With the
default checkpoint level, a dummy-weight scheduling probe showed a 32752-token
Full-KV match but zero usable prefix: the final Mamba state was at 32768 and no
usable intermediate state had been published for the next request's one-token
logit reserve. The level-3/256 configuration produced a 32512-token match in the
same probe and in the real-weight run.

For the real-weight run, the cold request prefilled 32768 tokens and emitted one
token in 132.4877 s. The repeated request then hit **32512 cached tokens** and
emitted 32 tokens in **3.0000 s**. Both outputs matched the independent no-spec
reference. The 44.16x cold/hit wall-time ratio describes this cache-reuse scenario,
not a general serving SLA; the cold case intentionally used 256-token target
prefill chunks to create useful checkpoints.

Target Full KV and Mamba state are reused at the 32512-token checkpoint. Native
MTP prefix KV is **not** reused: native-MTP still rebuilds every native token in
256-token continuation chunks. The final chunk's `256 × 32768` bool causal mask
occupies 8 MiB instead of the original 1 GiB 32K-square mask; no unbounded-mask
OOM occurred. No native forward-count or native event archive
is claimed for this run. Real per-round timing-tail flushing is independently
covered by the 905-record target/fixed-eager archive described above.

### Cold-prefill and startup-mode follow-up, 2026-12-07

A CPU replay through the actual controller compared 128 target chunks of 256
tokens before and after this follow-up. Commit `2ad2821` invoked 8,256 native
appends covering 2,113,536 tokens; deferred reconstruction invokes 128 appends
covering exactly 32,768 tokens, a 64.5-times reduction in both counts. The final
anchor, hidden state and normalized-hidden cache matched between the two runs.
These are operation-count results, not an NPU latency claim.

The graph mode is selected only from `DMTP_GRAPH_MODE`; startup rejects the
removed rank-local control-file interface. New regressions cover mixed batches
with complete and incomplete requests, the 32K final-chunk mask shape, and both
startup validation layers. The complete manual suite passes **92 tests**: the
71 pre-existing checks and 21 in `test_ascend_fixed_graph.py`.

### Deferred-replay NPU validation, 2026-12-07

The code at `d804b5c` was then exercised with real weights on two 910B3 devices
(6 and 7), TP2, using the same 32K, level-3-checkpoint and 256-token-chunk
recipe. The cold request emitted one token in **42.8271 s**. The repeated
request hit **32,512 cached tokens** and emitted 32 tokens in **24.1037 s**.
Both matched the archived independent no-spec reference token for token. Real
target and draft graph replay was observed on both ranks, with startup-fixed
`DMTP_GRAPH_MODE=on` and no unexpected graph fallback.

Each rank archived 137 complete phase records: 131 EXTEND records and six
DECODE records. The EXTEND sequence consists of an initial one-token health
probe, 128 cold target chunks, one prefix-hit chunk and a final one-token
health probe. Excluding the two health probes, the first **127 cold chunks
performed zero native-MTP forwards**, the cold final chunk performed **128**,
and the prefix-hit chunk performed **128**. This directly confirms deferred
reconstruction on the NPU rather than inferring it from the CPU operation
count.

The 24.1037-second prefix hit includes a **21.94-second first DECODE round**;
the remaining five rounds took **72–77 ms** per rank. That first round includes
the deferred native-MTP reconstruction: the final target chunk serially replays
128 chunks of 256 tokens. It is therefore concentrated cold/prefix-rebuild work,
not an unexplained steady-state cache-hit tail. This run did not separately time
the native subphase. The second 32K run also required SIGKILL
during harness shutdown after 180 seconds; all requests and the health check
had completed, but this is not a successful graceful-shutdown test.

### Profiling-off performance at `d804b5c`, 2026-12-07

All four configurations were rerun sequentially on the same 910B3 devices 6
and 7 with DMTP phase-event profiling and draft parity checks disabled. The
recipe is Qwen3.6-27B BF16 TP2, greedy sampling, eager prefill, overlap off and
full decode graphs at B1/B2. Each configuration ran independent-process
warmups, two 256-token measurement rounds per batch size, a B2-to-B1 request
slot change, a 4352-token window crossing and a post-window reuse request.
TPOT below is mean request `e2e_latency / 256`, including prefill.

| Configuration | B1 TPOT | B1 speedup vs no-spec | B2 TPOT | B2 speedup vs no-spec |
| --- | ---: | ---: | ---: | ---: |
| No-spec graph | 35.5210 ms | 1.0000x | 36.5398 ms | 1.0000x |
| DMTP target graph + fixed eager draft | 18.6520 ms | 1.9044x | 20.1874 ms | 1.8100x |
| DMTP target + draft graph | 14.4207 ms | 2.4632x | 16.2932 ms | 2.2426x |
| DFlash2 target + draft graph | 23.7039 ms | 1.4985x | 28.1156 ms | 1.2996x |

Keeping target graph and the fixed draft-attention layout constant, enabling
the DMTP draft graph improved TPOT by **1.2934x at B1** and **1.2390x at B2**.
DMTP target+draft was **1.6437x / 1.7256x** DFlash2's TPOT at B1/B2. Mean
accept lengths were 5.3333 / 5.2148 for both DMTP modes and 2.4381 / 2.1994
for DFlash2. All 11 requests in each speculative configuration matched the
corresponding no-spec reference token for token. All 11 DMTP graph/fixed-eager
pairs also matched with unchanged accept lengths. Target and draft replay was
confirmed independently on both TP ranks at B1 and B2 in every relevant graph
configuration, including both DFlash2 runners; no unexpected fallback or
parity/profiling records were present.

The single 4352-token window-crossing request also matched exactly in every
speculative configuration. Its wall times were 154.8934 s for no-spec,
43.2836 s for DMTP target+draft, 56.2593 s for DMTP target+fixed-eager and
42.1530 s for DFlash2. DMTP target+draft was therefore about 2.7% slower than
DFlash2 on this long-generation case despite its higher mean accept length
(7.1815 versus 5.7566); the short-request B1/B2 wins must not be generalized
to every workload. No-spec exited normally on SIGTERM. All three speculative
servers required SIGKILL during harness shutdown after their requests and
health checks had passed, so graceful speculative shutdown remains an open
issue. These results do not establish B>2, sampling or production-load SLAs.


### Latest-main merge validation, 2026-12-08

The DMTP stack was merged with upstream main `994642f`. The merged source
passed **104 manual tests**, with two CUDA-only cases skipped and no failures.
The run used the same upstream-main source tree for runtime and tests, with an
explicit CPU-only `sgl_kernel_npu` stub matching the upstream CPU-test approach.
It covered the new accept-sampling API, compact/normal verify dispatch, GDN
backend selection, private-state accounting, scheduler admission and graph replay
source contracts. These CPU results do not prove NPU operator compatibility.

Real-weight NPU validation remains pending. The installed `sgl_kernel_npu`
2026.9.0 package lacks several modules required by the latest main, including
`attention_update`, `operators.activation` and `data_move`. In addition, the TP2
launch did not pass the per-rank memory-balance check: NPU 7 had 30.04 GiB free,
below the required 53.78 GiB. A subsequent two-hour wait did not release the
device. No token parity, replay or performance claim is made for the merged
commit. These dependency and device constraints must be resolved before the
real-weight B1/B2 checks can run.


### PR review follow-up, 2026-12-08

The Ascend adapter now rejects non-4096 windows before installation and checks
that dense out-graph batch and metadata lengths both equal committed prefix + 8
before deriving the fixed attention window. The former online draft parity path
was removed and its switch is rejected at startup; fixed-eager and graph token
parity must use separate processes. Prefill completion uses `Req.extend_is_final`
when available, with explicit full-prefill metadata as a fallback and no implicit
`True` fallback for partial chunks. Graph/eager/overlap recipe errors now name
their actual constraints.

The updated source passed **107 manual tests**, with two CUDA-only skips and no
failures. The two Ascend files accounted for 55 of those tests. Coverage includes
non-4096 rejection, independent paged length-buffer rejection, final-chunk
metadata fail-closed behavior and the revised recipe diagnostics. The CPU-only
NPU stub does not establish real NPU operator compatibility or graph replay.

No new real-weight run is claimed for this follow-up. The latest device check
still showed 44,509 MiB HBM occupied on NPU 7, and the installed
`sgl_kernel_npu` 2026.9.0 package remains incompatible with interfaces required
by the merged main. Same-recipe TP2 parity and graph replay remain required.
