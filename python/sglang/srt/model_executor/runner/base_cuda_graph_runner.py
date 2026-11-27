# Copyright 2023-2026 SGLang Team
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
"""Shared scaffolding for the prefill and decode CUDA graph runners."""

from __future__ import annotations

import bisect
import gc
import logging
from abc import abstractmethod
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Tuple

from sglang.srt.configs.model_config import is_deepseek_dsa
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.environ import envs
from sglang.srt.layers.cp.cp_decode_attn_tp import can_defer_cp_decode_attn_tp
from sglang.srt.layers.dp_attention import get_cuda_graph_batch_size_alignment
from sglang.srt.model_executor.runner.base_runner import BaseRunner
from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_parallel,
)
from sglang.srt.utils import ceil_align

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.input_buffers import ForwardInputBuffers
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner_backend.base_graph_backend import (
        BaseGraphBackend,
    )

logger = logging.getLogger(__name__)


@contextmanager
def freeze_gc(enable_cudagraph_gc: bool):
    """Optimize garbage collection during CUDA graph capture.

    Clean up first. If GC is disabled during capture, freeze the remaining
    objects and pause automatic collection until capture ends. A heap frozen
    before the capture, as after warmup, is frozen again after it.
    """
    gc.collect()
    should_freeze = not enable_cudagraph_gc
    gc_was_enabled = gc.isenabled()
    heap_was_frozen = gc.get_freeze_count() > 0
    if should_freeze:
        gc.freeze()
        # A collection can finalize a Triton kernel, and unloading its module
        # on a capturing stream is not permitted and invalidates the capture.
        gc.disable()
    try:
        yield
    finally:
        if should_freeze:
            if gc_was_enabled:
                gc.enable()
            gc.unfreeze()
            gc.collect()
            if heap_was_frozen:
                gc.freeze()


def get_decode_graph_row_alignment(
    model_runner: ModelRunner, *, gathered_buffer_required: Optional[bool] = None
) -> int:
    """The multiple a decode / verify / draft graph's token rows must keep."""
    # These are decode/verify/draft buckets, not CP-prefill buckets. On the
    # full-TP DSA dispatch path their rows are replicated across CP ranks, so
    # padding to CP width only creates dummy requests (e.g. bs=4 for one
    # six-token verify at CP8). Keep the original constraint elsewhere.
    decode_uses_tp_rows = False
    if can_defer_cp_decode_attn_tp():
        hf_config = model_runner.model_config.hf_config
        decode_uses_tp_rows = (
            is_deepseek_dsa(hf_config)
            and getattr(hf_config, "q_lora_rank", None) is not None
        )
    return get_cuda_graph_batch_size_alignment(
        gathered_buffer_required=gathered_buffer_required,
        include_cp_alignment=not decode_uses_tp_rows,
    )


def may_pad_verify_graph_rows(model_runner: ModelRunner) -> bool:
    """SGLANG_OPT_SPEC_PAD_VERIFY_GRAPH_ROWS from the facts startup sizing also knows;
    the target verify runner adds its attention backend and gather requirement."""
    return (
        envs.SGLANG_OPT_SPEC_PAD_VERIFY_GRAPH_ROWS.get()
        and model_runner.spec_algorithm.is_speculative()
        and not model_runner.is_draft_worker
        and get_parallel().attn_cp_size == 1
        and get_parallel().pp_size == 1
        and not get_exec().overlap.enable_two_batch_overlap
    )


def padded_graph_num_tokens(bs: int, *, req_width: int, row_alignment: int) -> int:
    """Token rows of a graph at bs; rows past bs * req_width belong to no request."""
    return ceil_align(bs * req_width, row_alignment)


def max_decode_graph_num_tokens(
    model_runner: ModelRunner,
    captured_req_width: int,
    *,
    gathered_buffer_required: Optional[bool] = None,
) -> int:
    """Token rows of the widest decode graph, a padded verify graph's pad rows included."""
    pad_token_rows = may_pad_verify_graph_rows(model_runner)
    capture_bs, _ = get_batch_sizes_to_capture(
        model_runner,
        captured_req_width,
        gathered_buffer_required=gathered_buffer_required,
        pad_token_rows=pad_token_rows,
    )
    row_alignment = (
        get_decode_graph_row_alignment(
            model_runner, gathered_buffer_required=gathered_buffer_required
        )
        if pad_token_rows
        else 1
    )
    return padded_graph_num_tokens(
        max(capture_bs), req_width=captured_req_width, row_alignment=row_alignment
    )


def get_batch_sizes_to_capture(
    model_runner: ModelRunner,
    captured_req_width: int = 1,
    *,
    gathered_buffer_required: Optional[bool] = None,
    pad_token_rows: bool = False,
) -> Tuple[List[int], List[int]]:
    """Build the (capture_bs, compile_bs) lists for the decode runner.

    Filters cuda_graph_config[decode].bs by attention-tp/cp alignment
    constraints and clamps to req_to_token_pool.size. With pad_token_rows the
    caller rounds each graph's token rows up to the alignment instead.
    """

    capture_bs = list(get_exec().graph.cuda_graph_config.decode.bs)
    num_max_requests = model_runner.req_to_token_pool.size
    dllm_config = DllmConfig.from_server_args(model_runner.server_args)
    if dllm_config is not None and dllm_config.requires_separate_context_encoding:
        num_max_requests = min(num_max_requests, dllm_config.max_running_requests)

    mul_base = get_decode_graph_row_alignment(
        model_runner, gathered_buffer_required=gathered_buffer_required
    )
    # TBO splits each request's rows across two micro-batches, so the
    # alignment constraint applies per request rather than per token row.
    alignment_width = captured_req_width
    if get_exec().overlap.enable_two_batch_overlap:
        alignment_width = 1

    # pad `num_max_requests` to avoid being filtered out
    num_max_requests = ceil_align(num_max_requests, mul_base)
    if max(capture_bs) > num_max_requests:
        # In some cases (e.g., with a small GPU or --max-running-requests), the #max-running-requests
        # is very small. We add more values here to make sure we capture the maximum bs.
        capture_bs += [num_max_requests]

    # Model input token count = bs * alignment_width; must be a multiple of attn_tp_size.
    if not pad_token_rows:
        capture_bs = [bs for bs in capture_bs if bs * alignment_width % mul_base == 0]
    capture_bs = [bs for bs in capture_bs if bs <= num_max_requests]
    capture_bs = list(sorted(set(capture_bs)))

    assert len(capture_bs) > 0 and capture_bs[0] > 0, f"{capture_bs=}"
    compile_bs = (
        [bs for bs in capture_bs if bs <= get_exec().graph.torch_compile_max_bs]
        if get_flags().capture.enable_torch_compile
        else []
    )
    return capture_bs, compile_bs


class BaseCudaGraphRunner(BaseRunner):
    """Abstract base for phase-specific cuda-graph runners.

    A subclass (DecodeCudaGraphRunner / PrefillCudaGraphRunner) owns one
    phase and plugs in a BaseGraphBackend that handles the
    capture / replay mechanics. The runner orchestrates bucket
    selection, static buffer population, attention metadata init,
    replay dispatch, and output slicing.

    Adds the capture/shape machinery on top of BaseRunner:
      - capture_prepare(size, ...) — build the dummy ForwardBatch and
        per-shape local state needed by capture_one_shape.
      - capture() — one-time setup; iterates over shapes and calls
        capture_one_shape for each.
      - capture_one_shape(size, ...) — drive one model forward at this
        shape into the backend's captured artifact.
      - _pad_to_bucket(...) — round a raw shape up to the nearest captured
        bucket.

    Inherits from BaseRunner: __init__ and the abstract
    can_run_graph / load_batch / execute.

    Notes:
      - buffers and backend are populated by the subclass before
        capture(); the base only declares them.
    """

    # Subclasses populate before calling capture().
    buffers: ForwardInputBuffers
    backend: BaseGraphBackend

    def cuda_graph_output_rows(self, output: Any) -> Optional[int]:
        """Rows of graph output that must be preserved for post-replay work.

        The default graph key is a request count, which is also the output row
        count for ordinary decode. A graph that returns per-token hidden states
        for an eager tail can instead produce ``requests * tokens_per_request``
        rows. Such a runner must return that actual row count here. ``None``
        keeps the backend's default request-count behavior.
        """
        return None

    def cuda_graph_output_capacity_rows(self, output: Any) -> Optional[int]:
        """Capacity required by the output buffer shared across graph keys.

        The breakable backend allocates this buffer once, while capturing its
        first shape. A runner whose output uses token rows rather than request
        rows must return the largest possible output here so later graph shapes
        fit. ``None`` uses the current graph key as the capacity.
        """
        return None

    @staticmethod
    def _pad_to_bucket(raw_size: int, buckets: Sequence[int]) -> int:
        """Return the smallest buckets[i] >= raw_size.

        Caller's can_run_graph must reject raw_size > max(buckets) before
        reaching load_batch; this assertion makes the contract
        explicit (bisect_left returns len(buckets) when the value
        exceeds all buckets, which would otherwise IndexError below
        with no diagnostic).
        """
        assert raw_size <= buckets[-1], (
            f"size {raw_size} exceeds max captured bucket {buckets[-1]}; "
            f"can_run_graph should have rejected this batch"
        )
        index = bisect.bisect_left(buckets, raw_size)
        return buckets[index]

    def _validate_capture_hidden_mode(self, forward_batch: ForwardBatch) -> None:
        if self.capture_hidden_mode < forward_batch.capture_hidden_mode:
            raise RuntimeError(
                "The runtime hidden-state mode exceeds the fixed CUDA graph "
                f"capture mode ({self.capture_hidden_mode.name})."
            )

    @abstractmethod
    def capture_prepare(self, size: int, *args, **kwargs) -> Any: ...

    @abstractmethod
    def capture(self) -> None: ...

    @abstractmethod
    def capture_one_shape(self, size: int, *args, **kwargs) -> Any: ...
