# Retained DSA DCP paths after serving-step screening

The production SHMEM extension exposes only fused Q gathering and fused output
exchange/synchronization/weighted reduction. Q gathering still performs the
symmetric-buffer-to-SFA-input local copy inside its kernel. Output reduction
keeps the existing softmax weighting formula.

The optional `benchmark/dcp_shmem_ablation` library has been removed from the
companion kernel PR. It contained independent SHMEM exchange, standalone
AscendC pack/merge, and split send/merge candidates. None is a selectable
production optimization. Original experiment sources and raw evidence are
retained in the experiment archive and earlier Git revisions.

## Selection based on whole serving steps

The isolated serving experiment used 24 Target layers plus one Draft layer,
TP8/EP8, Attention-DP2/DCP4, eight concurrent requests (four per DP), 128000
input/512 output tokens, full Decode graphs and real speculative execution.
These are cropped-model complete steps, not full78-layer TPOT measurements.

Positive numbers below mean shorter complete steps. Each independent server
boot contributes the mean of three formal profiler-off NPU Event batches;
changes are paired within the same experimental rotation.

| Candidate | Observed saving, ms/step | Paired boots | Decision |
| --- | ---: | ---: | --- |
| Output: HCCL AIV to independent same-format SHMEM | -0.111 | 1 | Remove independent candidate |
| Q: HCCL AIV to independent same-format SHMEM | -0.029 | 1 | Remove independent candidate |
| Output: pack/send integration plus receive-layout change | -0.028 | 1 | Remove intermediate candidate |
| Q: direct writes into the target layout | 0.270 / 0.197 | 2 | Keep in final Q kernel |
| Q: fuse synchronization and the retained local copy | 0.032 / 0.074 | 2 | Keep final Q kernel |
| Output: fuse send/synchronization and weighted merge | 0.351 / 0.041 | 2 | Keep final output kernel |

The last complete archive contains15 of30 planned boots,45 of90 formal
batches and all80 first-cycle rank profiles. The coordinator stopped on
December3 after its `/tmp` inode guard fired; the requested three-boot
stability matrix is incomplete. Positive observations are not a guarantee of
stable gains, and negative single-pair deltas are not a stable-regression claim.
The selection removes unproductive candidates rather than claiming that
microbenchmark savings translate into serving gains.

At the measured N16/capacity32 shape, each chunk sends, synchronizes, then
merges/copies. The last fusion does not introduce same-chunk communication and
merge/copy overlap. It reduces a device stage and duplicated preparation.

## Production and validation boundary

The framework keeps its generic HCCL path for unsupported shapes/modes and when
the optional fused paths are disabled. SHMEM is still the device communication
primitive needed by the retained fused kernels. There is no independent
SHMEM-only transport selector or pack/send-only production API.

The public operator tests remain in the companion repository at
`tests/python/operators/attention/test_dcp_shmem.py`; they exercise the retained
Q/output operators, noncontiguous inputs, empty peers, runtime query counts
larger than scratch capacity and mutated graph replay. The native production
kernels and those accuracy tests are unchanged by candidate removal.

Historical isolated-binary and cropped-serving observations do not establish
NPU accuracy/performance of a newly packaged framework/wheel combination.
Source manifests, native precision, actual per-rank paths and full-step
validation must identify the exact binary/runtime being claimed.
