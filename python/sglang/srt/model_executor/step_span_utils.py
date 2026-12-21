# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Profile-trace step-span naming (kept dependency-light for CPU unit tests).

The step span wraps each ``ModelRunner.forward`` in the torch/Perfetto trace.
Its name carries the forward mode and batch shape; when detailed annotations
are enabled it also folds in the per-iteration aggregates (for roofline-style
analysis) so a single label describes both timing and the analytical work of
that forward.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Deque, List, NamedTuple, Tuple

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


# Process-wide toggle for detailed step-span annotations. Set by the scheduler's
# profiler manager on profile start/stop and read by build_step_span_name, so no
# per-runner flag or scheduler bridge is needed. Covers all model runners in the
# process (e.g. both the EAGLE draft and target runners).
_DETAILED_ANNOTATIONS_ENABLED = False


def set_detailed_annotations_enabled(enabled: bool) -> None:
    global _DETAILED_ANNOTATIONS_ENABLED
    _DETAILED_ANNOTATIONS_ENABLED = bool(enabled)
    if not enabled:
        # Before the profiler stops (where a stop path toggles first) or a no-op
        # after it; either way nothing staged outlives the profile.
        emit_staged_seq_lens(wait=True)


def detailed_annotations_enabled() -> bool:
    return _DETAILED_ANNOTATIONS_ENABLED


def _agg(nqs: List[int], nkvs: List[int]) -> Tuple[int, int, int, int]:
    """Return (Σ N_Q, Σ N_KV, Σ N_Q², Σ N_Q·N_KV) for one request group."""
    sq = sum(nqs)
    sk = sum(nkvs)
    sqsq = sum(nq * nq for nq in nqs)
    sqsk = sum(nq * nkv for nq, nkv in zip(nqs, nkvs))
    return sq, sk, sqsq, sqsk


def _decode_query_width(forward_batch: ForwardBatch) -> int:
    """Per-request query-token count (N_Q) for a decode-family forward.

    Vanilla decode emits one token per request, but speculative decoding does
    not: EAGLE/MTP draft-decode and target-verify process a uniform
    ``num_tokens_per_req`` tokens per request (draft top-k for draft-decode,
    the draft-token count for verify), so N_Q per request is that width, and
    the step's total Σ N_Q is ``bs * num_tokens_per_req`` rather than ``bs``.

    The width is read from ``forward_batch.spec_info.num_tokens_per_req`` and
    falls back to 1 when there is no spec input or the width is unset (-1).
    """
    spec = getattr(forward_batch, "spec_info", None)
    width = getattr(spec, "num_tokens_per_req", -1) if spec is not None else -1
    return width if isinstance(width, int) and width > 0 else 1


def build_detailed_annotation_suffix(
    forward_batch: ForwardBatch, use_upper_bound: bool = False
) -> str:
    """Compute the detailed-annotation aggregates from the batch's CPU-side length mirrors.

    All aggregates are emitted, prefixed by the roofline compute-shape bucket:
    ``c_`` for context/extend-shaped work (EXTEND and DRAFT_EXTEND_V2) and ``g_`` for
    single-query generation (DECODE, TARGET_VERIFY), with MIXED emitting both
    groups.

    ``use_upper_bound`` stands ``seq_lens_cpu_upper_bound`` in for a missing
    length mirror; it is for the steps that get no ``step_lens`` span.
    """
    mode = forward_batch.forward_mode
    seq_lens_cpu = forward_batch.seq_lens_cpu
    upper_bound = (
        getattr(forward_batch, "seq_lens_cpu_upper_bound", None)
        if use_upper_bound
        else None
    )

    # DECODE (vanilla or spec draft-decode) and TARGET_VERIFY both key off
    # ``seq_lens_cpu`` for N_KV and a uniform per-request query width N_Q, and
    # are both classified as generation (``g_``) by request phase
    #   * DECODE        -> N_Q is 1 (vanilla) or the spec draft-decode width.
    #   * TARGET_VERIFY -> N_Q is ``num_tokens_per_req`` (the draft-token count);
    #                      the request is past its prompt (generation phase)
    if mode == ForwardMode.DECODE or mode == ForwardMode.TARGET_VERIFY:
        if seq_lens_cpu is not None:
            nkvs = [int(x) for x in seq_lens_cpu.tolist()]
        elif upper_bound is not None:
            nkvs = upper_bound
        else:
            return ""
        nq = _decode_query_width(forward_batch)
        nqs = [nq] * len(nkvs)
        sq, sk, sqsq, sqsk = _agg(nqs, nkvs)
        # ``sq`` is always emitted (self-contained suffix): it equals ``bs``
        # (vanilla decode) or ``bs * num_tokens_per_req`` (spec draft-decode /
        # target-verify).
        return f"g_sq={sq} g_sqsq={sqsq} g_sqsk={sqsk} g_sk={sk}"

    ext_seq = forward_batch.extend_seq_lens_cpu
    ext_prefix = forward_batch.extend_prefix_lens_cpu
    if (
        ext_prefix is None
        and ext_seq is not None
        and upper_bound is not None
        and mode == ForwardMode.DRAFT_EXTEND_V2
    ):
        # The bound is the post-write length, of which the window is the tail.
        ext_prefix = [max(n - int(q), 0) for n, q in zip(upper_bound, ext_seq)]
    if ext_seq is None or ext_prefix is None:
        return ""

    if mode == ForwardMode.EXTEND or mode == ForwardMode.DRAFT_EXTEND_V2:
        # Both are extend-shaped, multi-query context
        nqs = [int(q) for q in ext_seq]
        prefixes = [int(p) for p in ext_prefix]
        nkvs = [p + q for p, q in zip(prefixes, nqs)]
        sq, sk, sqsq, sqsk = _agg(nqs, nkvs)
        # Per-request lengths: the sums alone cannot place a sliding window
        # when requests in one forward have different cached prefixes.
        return (
            f"c_sq={sq} c_sqsq={sqsq} c_sqsk={sqsk} c_sk={sk} "
            f"ext=[{','.join(map(str, nqs))}] prefix=[{','.join(map(str, prefixes))}]"
        )

    if mode == ForwardMode.MIXED:
        # A running-decode request appears as a length-1 extend; everything
        # else is a context (prefill) chunk.
        c_nqs: List[int] = []
        c_nkvs: List[int] = []
        g_nqs: List[int] = []
        g_nkvs: List[int] = []
        for p, q in zip(ext_prefix, ext_seq):
            nq, nkv = int(q), int(p) + int(q)
            if nq == 1:
                g_nqs.append(nq)
                g_nkvs.append(nkv)
            else:
                c_nqs.append(nq)
                c_nkvs.append(nkv)
        c_sq, c_sk, c_sqsq, c_sqsk = _agg(c_nqs, c_nkvs)
        g_sq, g_sk, g_sqsq, g_sqsk = _agg(g_nqs, g_nkvs)
        return (
            f"c={len(c_nqs)} g={len(g_nqs)} "
            f"c_sq={c_sq} c_sk={c_sk} c_sqsq={c_sqsq} c_sqsk={c_sqsk} "
            f"g_sq={g_sq} g_sk={g_sk} g_sqsq={g_sqsq} g_sqsk={g_sqsk}"
        )

    return ""


class _StagedSeqLens(NamedTuple):
    stage: str
    forward_id: int
    query_width: int
    seq_lens: torch.Tensor  # pinned host copy, valid once ``ready`` completes
    ready: torch.cuda.Event


# Generation steps whose sequence lengths live only on the device (an overlap
# schedule whose attention backends set ``needs_cpu_seq_lens=False``). Filled
# only while detailed annotations are on; drained in launch order.
_STAGED_SEQ_LENS: Deque[_StagedSeqLens] = deque()


def stage_generation_seq_lens(
    forward_batch: ForwardBatch, stage: str, forward_id: int
) -> bool:
    """Copy a generation step's device sequence lengths for a later ``step_lens`` span.

    A no-sync stand-in for the host mirror: the copy is queued on the forward's
    own stream behind whatever produced ``seq_lens``, so it reads exactly the
    lengths this step's attention reads. Returns whether a copy was staged.
    """
    mode = forward_batch.forward_mode
    if mode != ForwardMode.DECODE and mode != ForwardMode.TARGET_VERIFY:
        return False
    if forward_batch.seq_lens_cpu is not None or forward_batch.batch_size == 0:
        return False
    seq_lens = forward_batch.seq_lens
    if not seq_lens.is_cuda or torch.cuda.is_current_stream_capturing():
        return False
    host = torch.empty(
        forward_batch.batch_size, dtype=seq_lens.dtype, device="cpu", pin_memory=True
    )
    host.copy_(seq_lens[: forward_batch.batch_size], non_blocking=True)
    ready = torch.cuda.Event()
    ready.record()
    _STAGED_SEQ_LENS.append(
        _StagedSeqLens(
            stage, forward_id, _decode_query_width(forward_batch), host, ready
        )
    )
    return True


def emit_staged_seq_lens(wait: bool = False) -> int:
    """Emit ``step_lens[STAGE bs=B forward_id=F g_*...]`` for each staged copy that has landed.

    The span carries the ``g_*`` sums the step label would have carried with a
    host mirror; trace readers join it to the step by stage and ``forward_id``.
    Without ``wait`` it stops at the first copy still in flight, so it never
    blocks the host; ``wait`` (profile stop) drains them all. Returns the count.
    """
    emitted = 0
    while _STAGED_SEQ_LENS:
        staged = _STAGED_SEQ_LENS[0]
        if wait:
            staged.ready.synchronize()
        elif not staged.ready.query():
            break
        _STAGED_SEQ_LENS.popleft()
        nkvs = [int(x) for x in staged.seq_lens.tolist()]
        sq, sk, sqsq, sqsk = _agg([staged.query_width] * len(nkvs), nkvs)
        with torch.profiler.record_function(
            f"step_lens[{staged.stage} bs={len(nkvs)} forward_id={staged.forward_id} "
            f"g_sq={sq} g_sqsq={sqsq} g_sqsk={sqsk} g_sk={sk}]"
        ):
            pass
        emitted += 1
    return emitted
