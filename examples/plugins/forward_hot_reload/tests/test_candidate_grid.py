"""Unit tests for generalized metadata-driven CandidateGrid validation."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from sglang_forward_hot_reload import candidate_grid as cg


class _DummyMode:
    def __init__(self, *, speculative: bool):
        self._speculative = speculative

    def is_target_verify(self) -> bool:
        return self._speculative

    def is_decode(self) -> bool:
        return not self._speculative


class _DummySpecAlgo:
    def __init__(self, kind: str):
        self._kind = kind

    def is_none(self) -> bool:
        return self._kind == "none"

    def is_dflash(self) -> bool:
        return self._kind == "dflash"


class _DummyAttnBackend:
    def __init__(self, name: str, buckets: tuple[int, ...], *, has_prefill_meta: bool):
        self.name = name
        if has_prefill_meta:
            self.prefill_cuda_graph_metadata = {b: object() for b in buckets}


class _DummyShapeKey:
    def __init__(self, bs: int):
        self.bs = bs

    def __eq__(self, other):
        return isinstance(other, _DummyShapeKey) and self.bs == other.bs

    def __hash__(self):
        return hash(self.bs)


class _DummyFullBackend:
    def __init__(self, runner, buckets: tuple[int, ...]):
        self._cuda_graph_runner = runner
        self._graphs = {_DummyShapeKey(b): object() for b in buckets}


class _DummyDecodeRunner:
    def __init__(
        self,
        model_runner,
        buckets: tuple[int, ...],
        *,
        attn_backend,
        max_bs: int,
        draft_width: int,
        speculative: bool,
    ):
        self.model_runner = model_runner
        self.attn_backend = attn_backend
        self.capture_forward_mode = _DummyMode(speculative=speculative)
        self.captured_req_width = draft_width
        self.ragged_verify_mode = False
        self.enable_two_batch_overlap = False
        self.disable_padding = False
        self.max_bs = max_bs
        self.max_num_token = max_bs * draft_width
        self.capture_bs = list(buckets)
        self.buffers = {"hidden": torch.zeros(max_bs, 4)}
        self.backend = _DummyFullBackend(self, buckets)


def _install_stub_modules(monkeypatch, *, world_size: int, full_buckets: tuple[int, ...]):
    backend_enum = SimpleNamespace(FULL="full", DISABLED="disabled")
    phase_enum = SimpleNamespace(DECODE="decode")
    graph_cfg = SimpleNamespace(
        decode=SimpleNamespace(backend="full", bs=list(full_buckets), max_bs=full_buckets[-1]),
        prefill=SimpleNamespace(backend="disabled", bs=[]),
    )
    exec_ctx = SimpleNamespace(
        graph=SimpleNamespace(
            cuda_graph_config=graph_cfg,
            disable_cuda_graph_padding=False,
        )
    )

    def _with_phase(cfg, phase, *, bs):
        assert phase == phase_enum.DECODE
        return SimpleNamespace(
            decode=SimpleNamespace(backend=cfg.decode.backend, bs=list(bs), max_bs=cfg.decode.max_bs),
            prefill=cfg.prefill,
        )

    mods = {
        "sglang.srt.model_executor.runner": SimpleNamespace(
            DecodeCudaGraphRunner=_DummyDecodeRunner, ShapeKey=_DummyShapeKey
        ),
        "sglang.srt.model_executor.runner_backend": SimpleNamespace(
            FullCudaGraphBackend=_DummyFullBackend
        ),
        "sglang.srt.model_executor.cuda_graph_config": SimpleNamespace(
            Backend=backend_enum, Phase=phase_enum, with_phase=_with_phase
        ),
        "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend": SimpleNamespace(
            check_single_warmup=lambda backend: None
        ),
        "sglang.srt.runtime_context": SimpleNamespace(get_exec=lambda: exec_ctx),
    }
    for name, obj in mods.items():
        mod = types.ModuleType(name)
        for k, v in vars(obj).items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: world_size)
    return exec_ctx


def _make_topology(
    monkeypatch,
    *,
    world_size: int,
    full_buckets: tuple[int, ...],
    spec_kind: str,
    draft_width: int,
    backend_name: str,
    has_prefill_meta: bool = True,
    share_attn_backend: bool = False,
):
    exec_ctx = _install_stub_modules(
        monkeypatch, world_size=world_size, full_buckets=full_buckets
    )
    speculative = spec_kind != "none"
    max_bs = full_buckets[-1]

    target_runner = SimpleNamespace(
        is_draft_worker=False,
        spec_algorithm=_DummySpecAlgo(spec_kind),
        decode_cuda_graph_capture_bs=list(full_buckets),
        req_to_token_pool=object(),
        graph_shared_output=object(),
    )
    target_attn = _DummyAttnBackend(
        backend_name, full_buckets, has_prefill_meta=has_prefill_meta
    )
    target_runner.decode_cuda_graph_runner = _DummyDecodeRunner(
        target_runner,
        full_buckets,
        attn_backend=target_attn,
        max_bs=max_bs,
        draft_width=draft_width,
        speculative=speculative,
    )

    draft_worker = None
    if speculative:
        draft_runner = SimpleNamespace(
            is_draft_worker=True,
            spec_algorithm=_DummySpecAlgo(spec_kind),
            decode_cuda_graph_capture_bs=list(full_buckets),
            req_to_token_pool=object(),
            graph_shared_output=object(),
        )
        draft_attn = (
            target_attn
            if share_attn_backend
            else _DummyAttnBackend(
                backend_name, full_buckets, has_prefill_meta=has_prefill_meta
            )
        )
        draft_runner.decode_cuda_graph_runner = _DummyDecodeRunner(
            draft_runner,
            full_buckets,
            attn_backend=draft_attn,
            max_bs=max_bs,
            draft_width=draft_width,
            speculative=True,
        )
        aux = (
            SimpleNamespace(
                capture_bs=list(full_buckets),
                graphs={b: object() for b in full_buckets},
            )
            if spec_kind == "dflash"
            else None
        )
        draft_worker = SimpleNamespace(
            draft_model_runner=draft_runner, _aux_graph_runner=aux
        )

    scheduler = SimpleNamespace(
        tp_group=SimpleNamespace(cpu_group=object()),
        draft_worker=draft_worker,
    )
    return scheduler, target_runner, exec_ctx


@pytest.mark.parametrize(
    "world_size,full,candidate,spec_kind,draft_width,backend_name,has_prefill_meta",
    [
        (1, (1, 2, 4, 8), [2, 8], "none", 1, "triton", False),
        (2, (1, 2, 3, 4), [2, 4], "dflash", 4, "flashinfer", True),
        (4, (1, 2, 3, 4), [2, 4], "dflash", 8, "flashinfer", True),
        (8, (1, 2, 4, 8), [4, 8], "eagle", 4, "dsa", False),
        (32, (1, 2, 4, 8), [1, 8], "eagle", 8, "kda", False),
    ],
)
def test_candidate_grid_supports_generalized_topologies(
    monkeypatch,
    world_size,
    full,
    candidate,
    spec_kind,
    draft_width,
    backend_name,
    has_prefill_meta,
):
    scheduler, runner, exec_ctx = _make_topology(
        monkeypatch,
        world_size=world_size,
        full_buckets=full,
        spec_kind=spec_kind,
        draft_width=draft_width,
        backend_name=backend_name,
        has_prefill_meta=has_prefill_meta,
    )
    grid = cg.CandidateGrid(scheduler, runner, candidate)
    assert grid.full_buckets == full
    assert grid.buckets == tuple(candidate)

    with grid.capture():
        assert tuple(exec_ctx.graph.cuda_graph_config.decode.bs) == tuple(candidate)
        # Simulate reduced target recapture while keeping draft/aux immutable.
        runner.decode_cuda_graph_capture_bs = list(candidate)
        dec = runner.decode_cuda_graph_runner
        dec.capture_bs = list(candidate)
        dec.backend._graphs = {_DummyShapeKey(b): object() for b in candidate}
        if has_prefill_meta:
            dec.attn_backend.prefill_cuda_graph_metadata = {
                b: object() for b in candidate
            }
    assert tuple(exec_ctx.graph.cuda_graph_config.decode.bs) == full
    grid.check(scheduler, runner, reduced=True)

    # Restore full target buckets and verify full-grid binding check passes.
    runner.decode_cuda_graph_capture_bs = list(full)
    dec.capture_bs = list(full)
    dec.backend._graphs = {_DummyShapeKey(b): object() for b in full}
    if has_prefill_meta:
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
    scheduler, runner, _ = _make_topology(
        monkeypatch,
        world_size=2,
        full_buckets=(1, 2, 3, 4),
        spec_kind="none",
        draft_width=1,
        backend_name="fa3",
    )
    with pytest.raises(ValueError, match="strict sorted subset"):
        cg.CandidateGrid(scheduler, runner, bad_buckets)


def test_candidate_grid_rejects_unsafe_topology_and_draft_mutations(monkeypatch):
    # Unsupported TP size (e.g., TP=3) must be rejected.
    sched3, run3, _ = _make_topology(
        monkeypatch,
        world_size=3,
        full_buckets=(1, 2, 4),
        spec_kind="none",
        draft_width=1,
        backend_name="triton",
    )
    with pytest.raises(RuntimeError, match="supported full decode grid"):
        cg.CandidateGrid(sched3, run3, [2, 4])

    # Shared draft/target attention backend must be rejected.
    sched_s, run_s, _ = _make_topology(
        monkeypatch,
        world_size=4,
        full_buckets=(1, 2, 4),
        spec_kind="dflash",
        draft_width=4,
        backend_name="flashinfer",
        share_attn_backend=True,
    )
    with pytest.raises(RuntimeError, match="shared draft and target"):
        cg.CandidateGrid(sched_s, run_s, [2, 4])

    # Post-capture mutation of draft graphs must be caught by grid.check().
    sched_m, run_m, _ = _make_topology(
        monkeypatch,
        world_size=4,
        full_buckets=(1, 2, 4),
        spec_kind="dflash",
        draft_width=4,
        backend_name="flashinfer",
    )
    grid = cg.CandidateGrid(sched_m, run_m, [2, 4])
    sched_m.draft_worker.draft_model_runner.decode_cuda_graph_runner.backend._graphs[
        _DummyShapeKey(1)
    ] = object()
    with pytest.raises(RuntimeError, match="bindings changed"):
        grid.check(sched_m, run_m, reduced=False)
