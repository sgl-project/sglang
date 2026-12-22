"""Metadata-driven candidate-only target capture for static CUDA graph grids."""

from __future__ import annotations

import torch

SUPPORTED_TP_SIZES = frozenset((1, 2, 4, 8, 16, 32))
SUPPORTED_DRAFT_WIDTHS = frozenset(range(1, 9))


def _valid_bucket_list(values) -> bool:
    return (
        isinstance(values, (list, tuple))
        and len(values) > 0
        and all(type(n) is int and n > 0 for n in values)
        and tuple(sorted(set(values))) == tuple(values)
    )


def _buffer_layout(buffers) -> tuple:
    items = buffers.items() if isinstance(buffers, dict) else vars(buffers).items()
    return tuple(
        (name, t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)
        for name, t in sorted(items)
        if isinstance(t, torch.Tensor)
    )


def _check_prefill_metadata(
    attn_backend, buckets: tuple[int, ...], *, speculative: bool
) -> bool:
    if not speculative:
        return True
    from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
    from sglang.srt.layers.attention.flashinfer_mla_backend import (
        FlashInferMLAAttnBackend,
    )

    if isinstance(attn_backend, (FlashInferAttnBackend, FlashInferMLAAttnBackend)):
        return attn_backend.prefill_cuda_graph_metadata.keys() == set(buckets)
    return True


def _check_runner(
    runner,
    buckets: tuple[int, ...],
    *,
    draft: bool,
    max_bs: int,
    draft_width: int,
    speculative: bool,
):
    from sglang.srt.model_executor.runner import DecodeCudaGraphRunner, ShapeKey
    from sglang.srt.model_executor.runner_backend import FullCudaGraphBackend

    decode = runner.decode_cuda_graph_runner
    if (
        type(decode) is not DecodeCudaGraphRunner
        or type(decode.backend) is not FullCudaGraphBackend
    ):
        role = "draft" if draft else "target"
        raise RuntimeError(f"expected static {role} graphs at {buckets}")

    attn_backend = decode.attn_backend
    mode = decode.capture_forward_mode
    mode_ok = (
        bool(mode is not None and mode.is_target_verify())
        if speculative
        else bool(mode is not None and mode.is_decode())
    )
    req_width = decode.captured_req_width
    prefill_meta_ok = _check_prefill_metadata(
        attn_backend, buckets, speculative=speculative
    )

    if (
        decode.model_runner is not runner
        or decode.backend._cuda_graph_runner is not decode
        or runner.is_draft_worker is not draft
        or attn_backend is None
        or not mode_ok
        or type(req_width) is not int
        or req_width != draft_width
        or decode.ragged_verify_mode
        or decode.enable_two_batch_overlap
        or decode.disable_padding
        or decode.max_bs != max_bs
        or decode.max_num_token != max_bs * draft_width
        or tuple(decode.capture_bs) != buckets
        or tuple(runner.decode_cuda_graph_capture_bs) != buckets
        or decode.backend._graphs.keys() != {ShapeKey(n) for n in buckets}
        or len(set(map(id, decode.backend._graphs.values()))) != len(buckets)
        or not prefill_meta_ok
    ):
        role = "draft" if draft else "target"
        raise RuntimeError(f"expected static {role} graphs at {buckets}")
    return decode


def _bindings(
    scheduler,
    runner,
    buckets: tuple[int, ...],
    *,
    full: tuple[int, ...],
    max_bs: int,
    draft_width: int,
    speculative: bool,
) -> tuple:
    import torch.distributed as dist

    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    graph = get_exec().graph
    config = graph.cuda_graph_config
    world_size = dist.get_world_size(scheduler.tp_group.cpu_group)
    if (
        world_size not in SUPPORTED_TP_SIZES
        or config.decode.backend != Backend.FULL
        or config.prefill.backend != Backend.DISABLED
        or tuple(config.decode.bs) != full
        or config.decode.max_bs != max_bs
        or graph.disable_cuda_graph_padding
    ):
        raise RuntimeError(
            f"candidate_buckets requires a supported full decode grid "
            f"(world_size={world_size}, full={full}, max_bs={max_bs})"
        )
    target = _check_runner(
        runner,
        buckets,
        draft=False,
        max_bs=max_bs,
        draft_width=draft_width,
        speculative=speculative,
    )

    # Retain only local fingerprints so outgoing graph pools can be freed.
    base_fp = (
        world_size,
        id(config),
        type(target.attn_backend),
        id(runner.req_to_token_pool),
        id(runner.graph_shared_output),
    )
    if not speculative:
        return base_fp

    worker = scheduler.draft_worker
    if not isinstance(worker, DFlashWorkerV2):
        raise RuntimeError(
            "speculative candidate_buckets supports DFlashWorkerV2 only, "
            f"got {type(worker).__name__}"
        )
    draft = _check_runner(
        worker.draft_model_runner,
        full,
        draft=True,
        max_bs=max_bs,
        draft_width=draft_width,
        speculative=True,
    )
    if draft.attn_backend is target.attn_backend:
        raise RuntimeError("unexpected shared draft and target attention backend")
    aux = worker._aux_graph_runner
    if aux is None or tuple(aux.capture_bs) != full or aux.graphs.keys() != set(full):
        raise RuntimeError("unexpected draft attention or auxiliary graphs")
    aux_fp = (id(aux), tuple(map(id, aux.graphs.values())))

    return base_fp + (
        id(draft),
        type(draft.attn_backend),
        id(draft.attn_backend),
        id(draft.model_runner.req_to_token_pool),
        _buffer_layout(draft.buffers),
        tuple(map(id, draft.backend._graphs.values())),
        aux_fp,
    )


class CandidateGrid:
    """Validates reduced-bucket target CUDA graph recapture."""

    def __init__(self, scheduler, runner, requested: list[int]):
        from sglang.srt.runtime_context import get_exec

        config = get_exec().graph.cuda_graph_config
        full = tuple(config.decode.bs)
        if not _valid_bucket_list(full):
            raise RuntimeError(f"invalid full decode capture grid: {full!r}")
        max_bs = full[-1]
        if (
            type(requested) is not list
            or not _valid_bucket_list(requested)
            or not set(requested).issubset(full)
            or len(requested) >= len(full)
            or requested[-1] != max_bs
        ):
            raise ValueError(
                f"candidate_buckets must be a strict sorted subset of {list(full)} "
                f"covering max_bs={max_bs}, got {requested!r}"
            )

        speculative = runner.spec_algorithm.is_speculative()
        decode = runner.decode_cuda_graph_runner
        if decode is None:
            raise RuntimeError(
                "candidate_buckets requires a captured decode CUDA graph runner"
            )
        draft_width = decode.captured_req_width
        if type(draft_width) is not int or draft_width not in SUPPORTED_DRAFT_WIDTHS:
            raise RuntimeError(
                f"unsupported draft_width={draft_width!r} for candidate_buckets"
            )
        if not speculative and draft_width != 1:
            raise RuntimeError(
                f"non-speculative candidate_buckets requires draft_width=1, "
                f"got {draft_width}"
            )

        self.full_buckets = full
        self.buckets = tuple(requested)
        self._max_bs = max_bs
        self._draft_width = draft_width
        self._speculative = speculative
        self._original = _bindings(
            scheduler,
            runner,
            full,
            full=full,
            max_bs=max_bs,
            draft_width=draft_width,
            speculative=speculative,
        )

    def check(self, scheduler, runner, *, reduced: bool) -> None:
        buckets = self.buckets if reduced else self.full_buckets
        current = _bindings(
            scheduler,
            runner,
            buckets,
            full=self.full_buckets,
            max_bs=self._max_bs,
            draft_width=self._draft_width,
            speculative=self._speculative,
        )
        if current != self._original:
            raise RuntimeError("grid bindings changed during target recapture")
