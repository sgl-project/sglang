"""Unit tests for metadata-driven CandidateGrid validation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner import DecodeCudaGraphRunner, ShapeKey
from sglang.srt.model_executor.runner_backend import FullCudaGraphBackend
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang_forward_hot_reload import candidate_grid as cg


def _make_decode_runner(
    model_runner,
    buckets: tuple[int, ...],
    *,
    attn_backend,
    max_bs: int,
    draft_width: int,
    speculative: bool,
) -> DecodeCudaGraphRunner:
    decode = object.__new__(DecodeCudaGraphRunner)
    decode.model_runner = model_runner
    decode.attn_backend = attn_backend
    decode.capture_forward_mode = (
        ForwardMode.TARGET_VERIFY if speculative else ForwardMode.DECODE
    )
    decode.captured_req_width = draft_width
    decode.ragged_verify_mode = False
    decode.enable_two_batch_overlap = False
    decode.disable_padding = False
    decode.max_bs = max_bs
    decode.max_num_token = max_bs * draft_width
    decode.capture_bs = list(buckets)
    decode.buffers = {"hidden": torch.zeros(max_bs, 4)}

    backend = object.__new__(FullCudaGraphBackend)
    backend._cuda_graph_runner = decode
    backend._graphs = {ShapeKey(b): object() for b in buckets}
    decode.backend = backend
    return decode


def _make_attn_backend(
    backend_name: str, buckets: tuple[int, ...], *, speculative: bool
):
    if backend_name == "flashinfer":
        backend = object.__new__(FlashInferAttnBackend)
        # FlashInfer leaves prefill_cuda_graph_metadata empty on plain DECODE capture.
        backend.prefill_cuda_graph_metadata = (
            {b: object() for b in buckets} if speculative else {}
        )
        return backend
    return SimpleNamespace(name=backend_name)


def _make_topology(
    monkeypatch,
    *,
    world_size: int,
    full_buckets: tuple[int, ...],
    spec_algo: SpeculativeAlgorithm,
    draft_width: int,
    backend_name: str,
    share_attn_backend: bool = False,
):
    import sglang.srt.runtime_context as runtime_context

    graph_cfg = SimpleNamespace(
        decode=SimpleNamespace(
            backend=Backend.FULL,
            bs=list(full_buckets),
            max_bs=full_buckets[-1],
        ),
        prefill=SimpleNamespace(backend=Backend.DISABLED, bs=[]),
    )
    exec_ctx = SimpleNamespace(
        graph=SimpleNamespace(
            cuda_graph_config=graph_cfg,
            disable_cuda_graph_padding=False,
        )
    )
    monkeypatch.setattr(runtime_context, "get_exec", lambda: exec_ctx)
    monkeypatch.setattr(
        torch.distributed, "get_world_size", lambda group=None: world_size
    )

    speculative = spec_algo.is_speculative()
    max_bs = full_buckets[-1]

    target_runner = SimpleNamespace(
        is_draft_worker=False,
        spec_algorithm=spec_algo,
        decode_cuda_graph_capture_bs=list(full_buckets),
        req_to_token_pool=object(),
        graph_shared_output=object(),
    )
    target_attn = _make_attn_backend(
        backend_name, full_buckets, speculative=speculative
    )
    target_runner.decode_cuda_graph_runner = _make_decode_runner(
        target_runner,
        full_buckets,
        attn_backend=target_attn,
        max_bs=max_bs,
        draft_width=draft_width,
        speculative=speculative,
    )

    draft_worker = None
    if spec_algo.is_dflash():
        draft_runner = SimpleNamespace(
            is_draft_worker=True,
            spec_algorithm=spec_algo,
            decode_cuda_graph_capture_bs=list(full_buckets),
            req_to_token_pool=object(),
            graph_shared_output=object(),
        )
        draft_attn = (
            target_attn
            if share_attn_backend
            else _make_attn_backend(backend_name, full_buckets, speculative=True)
        )
        draft_runner.decode_cuda_graph_runner = _make_decode_runner(
            draft_runner,
            full_buckets,
            attn_backend=draft_attn,
            max_bs=max_bs,
            draft_width=draft_width,
            speculative=True,
        )
        draft_worker = object.__new__(DFlashWorkerV2)
        draft_worker.draft_model_runner = draft_runner
        draft_worker._aux_graph_runner = SimpleNamespace(
            capture_bs=list(full_buckets),
            graphs={b: object() for b in full_buckets},
        )
    elif speculative:
        draft_worker = object.__new__(EAGLEWorkerV2)

    scheduler = SimpleNamespace(
        tp_group=SimpleNamespace(cpu_group=object()),
        draft_worker=draft_worker,
    )
    return scheduler, target_runner


@pytest.mark.parametrize(
    "world_size,full,candidate,spec_algo,draft_width,backend_name",
    [
        (1, (1, 2, 4, 8), [2, 8], SpeculativeAlgorithm.NONE, 1, "triton"),
        (1, (1, 2, 4, 8), [2, 8], SpeculativeAlgorithm.NONE, 1, "flashinfer"),
        (2, (1, 2, 3, 4), [2, 4], SpeculativeAlgorithm.DFLASH, 4, "flashinfer"),
        (3, (1, 2, 4, 8), [2, 8], SpeculativeAlgorithm.NONE, 1, "triton"),
        (4, (1, 2, 3, 4), [2, 4], SpeculativeAlgorithm.DFLASH, 16, "flashinfer"),
        (8, (1, 2, 4, 8), [4, 8], SpeculativeAlgorithm.NONE, 1, "dsa"),
        (32, (1, 2, 4, 8), [1, 8], SpeculativeAlgorithm.DFLASH, 8, "kda"),
    ],
)
def test_candidate_grid_supports_generalized_topologies(
    monkeypatch,
    world_size,
    full,
    candidate,
    spec_algo,
    draft_width,
    backend_name,
):
    scheduler, runner = _make_topology(
        monkeypatch,
        world_size=world_size,
        full_buckets=full,
        spec_algo=spec_algo,
        draft_width=draft_width,
        backend_name=backend_name,
    )
    grid = cg.CandidateGrid(scheduler, runner, candidate)
    assert grid.full_buckets == full
    assert grid.buckets == tuple(candidate)

    # Simulate reduced target recapture while keeping draft/aux immutable.
    runner.decode_cuda_graph_capture_bs = list(candidate)
    dec = runner.decode_cuda_graph_runner
    dec.capture_bs = list(candidate)
    dec.backend._graphs = {ShapeKey(b): object() for b in candidate}
    if spec_algo.is_speculative() and isinstance(
        dec.attn_backend, FlashInferAttnBackend
    ):
        dec.attn_backend.prefill_cuda_graph_metadata = {b: object() for b in candidate}
    grid.check(scheduler, runner, reduced=True)

    # Restore full target buckets and verify full-grid binding check passes.
    runner.decode_cuda_graph_capture_bs = list(full)
    dec.capture_bs = list(full)
    dec.backend._graphs = {ShapeKey(b): object() for b in full}
    if spec_algo.is_speculative() and isinstance(
        dec.attn_backend, FlashInferAttnBackend
    ):
        dec.attn_backend.prefill_cuda_graph_metadata = {b: object() for b in full}
    grid.check(scheduler, runner, reduced=False)


@pytest.mark.parametrize(
    "bad_buckets",
    [
        [],
        [1, 2],  # missing max_bs=4
        [4, 2],  # unsorted
        [2, 2, 4],  # duplicate
        [1, 2, 3, 4],  # not a strict subset
        [2, 8],  # element outside full grid
    ],
)
def test_candidate_grid_rejects_invalid_bucket_subsets(monkeypatch, bad_buckets):
    scheduler, runner = _make_topology(
        monkeypatch,
        world_size=2,
        full_buckets=(1, 2, 3, 4),
        spec_algo=SpeculativeAlgorithm.NONE,
        draft_width=1,
        backend_name="fa3",
    )
    with pytest.raises(ValueError, match="strict sorted subset"):
        cg.CandidateGrid(scheduler, runner, bad_buckets)


def test_candidate_grid_rejects_unsafe_topology_and_draft_mutations(monkeypatch):
    # Non-speculative runs must still require draft_width == 1.
    sched_w, run_w = _make_topology(
        monkeypatch,
        world_size=2,
        full_buckets=(1, 2, 4),
        spec_algo=SpeculativeAlgorithm.NONE,
        draft_width=4,
        backend_name="triton",
    )
    with pytest.raises(RuntimeError, match="requires draft_width=1"):
        cg.CandidateGrid(sched_w, run_w, [2, 4])

    # Unsupported speculative workers (e.g., EAGLEWorkerV2) must be rejected cleanly.
    sched_e, run_e = _make_topology(
        monkeypatch,
        world_size=2,
        full_buckets=(1, 2, 4),
        spec_algo=SpeculativeAlgorithm.EAGLE,
        draft_width=4,
        backend_name="flashinfer",
    )
    with pytest.raises(RuntimeError, match="DFlashWorkerV2 only"):
        cg.CandidateGrid(sched_e, run_e, [2, 4])

    # Shared draft/target attention backend must be rejected.
    sched_s, run_s = _make_topology(
        monkeypatch,
        world_size=4,
        full_buckets=(1, 2, 4),
        spec_algo=SpeculativeAlgorithm.DFLASH,
        draft_width=4,
        backend_name="flashinfer",
        share_attn_backend=True,
    )
    with pytest.raises(RuntimeError, match="shared draft and target"):
        cg.CandidateGrid(sched_s, run_s, [2, 4])

    # Post-capture mutation of draft graphs must be caught by grid.check().
    sched_m, run_m = _make_topology(
        monkeypatch,
        world_size=4,
        full_buckets=(1, 2, 4),
        spec_algo=SpeculativeAlgorithm.DFLASH,
        draft_width=4,
        backend_name="flashinfer",
    )
    grid = cg.CandidateGrid(sched_m, run_m, [2, 4])
    sched_m.draft_worker.draft_model_runner.decode_cuda_graph_runner.backend._graphs[
        ShapeKey(1)
    ] = object()
    with pytest.raises(RuntimeError, match="bindings changed"):
        grid.check(sched_m, run_m, reduced=False)
