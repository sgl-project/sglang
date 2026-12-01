# DSA DCP output-path serving ablation

Use the five native output variants and builder in the companion
[sgl-kernel-npu benchmark](https://github.com/sgl-project/sgl-kernel-npu/pull/1009).
The benchmark library reuses the production Q and fused-output source and adds
test-only pack/exchange/split-merge entry points. Its standalone runner measures
operator time; serving step must be measured separately.

Keep model weights, layer count, software, devices, Q preparation, other
optimizations, parallel groups, KV capacity, graph buckets, speculative settings
and request inputs fixed. Select one output implementation before each server's
graph capture; changing a Python switch after capture does not change an
already captured graph.

| Comparison | Controlled change |
| --- | --- |
| B_ascend_hccl → C_ascend_shmem | Identical pack and epoch-aware merge kernel; HCCL transport replaced by SHMEM |
| C_ascend_shmem → E_split_boundary | Pack/send integration, removing the GM send buffer and one device boundary; receive layout changes are part of this path |
| E_split_boundary → D_fused | Same symmetric layout/capacity/arithmetic, two kernels become one |
| A_original → D_fused | Complete output-path replacement relative to the already fused Triton/HCCL baseline |

The first prepared C implementation had device-epoch bookkeeping absent from
B. A strict transport comparison must use the shared epoch-aware merge in
both arms. Do not attribute that earlier extra bookkeeping to communication.
E→D removes a device graph boundary and repeated setup; captured graph replay
does not issue one Python kernel launch per layer. Fusion does not introduce
same-chunk communication/merge overlap.

The current controlled workload is a real serving model cropped to 24 Target
layers (8 independent/16 shared DSA) plus 1 Draft layer, TP8/EP8, Attention-DP2,
DCP4, total concurrency8 (four requests/DP), 128000 input/512 output, NEXTN
three steps/topk1/four draft tokens, full Decode graphs, Prefill graphs disabled,
and native Q fixed across all arms. Logical KV capacity is 557056 tokens/DP,
physical DCP4 capacity 139264. This is not a full78-layer performance claim.

Validate native precision and mutated/odd graph replay before serving. Check
short uneven requests and zero-output prefix requests to exercise valid-row
versus DP-padding handling. Verify actual per-DP BS4, graph use and capacities
from runtime evidence, rather than launch arguments alone. Record actual
speculative acceptance and output fingerprints; do not simulate acceptance.

Rotate server order across at least three repetitions. Each boot uses short
smoke, two complete full-length warmups and three formal batches. Retain every
batch and failed/interrupted attempt. Measure full Verify-start-to-next-Verify
cycles with NPU Events while profiler is off, using complete cycles inside the
common output385–449 window on all eight ranks. Report per-rank statistics,
slowest-rank mean, boot/batch variation, and paired per-rotation differences.
Do not count batches from one boot as independent server repetitions.

Capture all ranks separately after output449 for 12 Decode steps and analyze
the ten complete middle cycles. Save trace JSON, profiler DB, analysis DB and
profiler info. Audit output/Q kernel counts and AllToAll routing in every arm.
Compare output windows and other step regions, keeping profile durations
separate from profiler-off step measurements. Do not multiply isolated kernel
microseconds by layer count and report that as measured serving benefit.

The isolated serving integration and model assets must match the tested
runtime manifest. Operator accuracy, source reuse, or test-library compilation
alone does not validate a current packaged SGLang PR head. Record that boundary
alongside every reported result.
