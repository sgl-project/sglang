"""VerifyMetadataRunner: the target verify inputs and their metadata glue graph
prepared on a side stream beside the draft graph (waiting only for the head), the
can_run gate, and the replay taking only the very inputs it prepared."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import pytest
import torch

from sglang.srt.layers.attention.graph_variants import (
    DSV41_CANDIDATE_FILTERED,
    DSV41_CANDIDATE_UNFILTERED,
    Dsv41CandidateGraphVariants,
)
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry,
    GraphSlot,
)
from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
from sglang.srt.model_executor.runner.verify_metadata_runner import (
    PREPARED_SLOTS,
    VerifyInputs,
    VerifyMetadataRunner,
    _Prepared,
)
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

HEAD = object()  # the head's event the side stream waits for
WIDTH = 3  # verify tokens per request


def _registry(device) -> CudaGraphBufferRegistry:
    registry = CudaGraphBufferRegistry(
        device=torch.device(device), max_bs=4, max_num_tokens=4 * WIDTH
    )
    for name in sorted(PREPARED_SLOTS):
        tokens = name in ("positions", "out_cache_loc")
        registry.register_slot(
            GraphSlot(
                name,
                (lambda bs, mt: (mt,)) if tokens else (lambda bs, mt: (bs,)),
                torch.int64,
                axis="tokens" if tokens else "bs",
            )
        )
    return registry


def _inputs(step: int, bs: int = 2, max_seq_len=10, device="cpu") -> VerifyInputs:
    n = bs * WIDTH
    return VerifyInputs(
        positions=torch.arange(n, device=device) + step,
        out_cache_loc=torch.arange(n, device=device) + 100 + step,
        req_pool_indices=torch.arange(bs, device=device),
        seq_lens=torch.arange(bs, device=device) + 10 + step,
        max_seq_len=max_seq_len,
    )


def _dsv4_variants():
    return Dsv41CandidateGraphVariants(
        graph_limits=((DSV41_CANDIDATE_UNFILTERED, 16),),
        capture_labels=(DSV41_CANDIDATE_UNFILTERED, DSV41_CANDIDATE_FILTERED),
        verify_extra_tokens=WIDTH,
    )


def _verify(registry=None, variants=None, checkpoint_ids=None):
    verify = SimpleNamespace(
        device="cpu",
        capture_bs=[1, 2, 4],
        captured_req_width=WIDTH,
        attention_graph_variants=_dsv4_variants() if variants is None else variants,
        attn_backend=SimpleNamespace(use_verify_metadata_prepared_ahead=lambda: None),
        buffer_registry=registry,
        _attention_varies_at=lambda bs: True,
        _verify_checkpoint_ids=checkpoint_ids,
    )
    glue = SimpleNamespace(is_captured=lambda key: key[0] != 4)
    with (
        patch("torch.cuda.Stream", return_value=SimpleNamespace()),
        patch("torch.cuda.Event", return_value=SimpleNamespace()),
    ):
        runner = VerifyMetadataRunner(verify, glue)
    verify._glue_key = lambda bs, actual_mode, variant: (
        (bs, actual_mode) + runner.glue_key_suffix(variant)
    )
    return runner


def _forward_batch(inputs: VerifyInputs, track=None):
    return SimpleNamespace(
        positions=inputs.positions,
        out_cache_loc=inputs.out_cache_loc,
        req_pool_indices=inputs.req_pool_indices,
        seq_lens=inputs.seq_lens,
        mamba_track_indices=track,
    )


def _clear():
    return patch.object(
        VerifyMetadataRunner, "discard", lambda self: setattr(self, "_prepared", None)
    )


def test_can_run_only_for_captured_unpadded_early_variant_keys():
    runner = _verify()
    assert not runner.can_run(_inputs(0, bs=3))  # no captured verify graph at bs 3
    assert not runner.can_run(_inputs(0, bs=4))  # glue graph not captured yet
    assert runner.can_run(_inputs(0, max_seq_len=14))  # 14 + 3 > 16: filtered
    assert runner.can_run(_inputs(0, max_seq_len=None))  # the filtered fallback
    assert runner.can_run(_inputs(0, max_seq_len=13))
    bad = _inputs(0)
    assert not runner.can_run(
        VerifyInputs(
            positions=bad.positions[:-1],
            out_cache_loc=bad.out_cache_loc,
            req_pool_indices=bad.req_pool_indices,
            seq_lens=bad.seq_lens,
        )
    )
    # Distinct variants map to distinct keys.
    assert runner._key(_inputs(0, max_seq_len=14))[-1] == DSV41_CANDIDATE_FILTERED
    assert runner._key(_inputs(0, max_seq_len=10))[-1] == DSV41_CANDIDATE_UNFILTERED


def test_strict_metadata_graph_parity_guard_catches_host_frozen_values():
    class _FakeGraph:
        def __init__(self, replay_fn):
            self._replay_fn = replay_fn

        def replay(self):
            self._replay_fn()

    class _FakeBackend:
        attn_backend_list = None
        requires_eager_metadata = False

        def __init__(self, frozen_host_val: bool):
            self._buf = torch.zeros(4, dtype=torch.int64)
            self.forward_metadata = SimpleNamespace(indices=self._buf)
            self._frozen = frozen_host_val
            self._captured_val = 7

        def requires_eager_metadata_for(self, _mode):
            return False

        def init_forward_metadata_out_graph(self, fb_view):
            self._buf.fill_(fb_view.step)

        def replay_graph(self, fb_view):
            self._buf.fill_(self._captured_val if self._frozen else fb_view.step)

    for frozen in (False, True):
        glue = MetadataGlueGraph("cpu", strict=True)
        backend = _FakeBackend(frozen_host_val=frozen)
        fb = SimpleNamespace(forward_mode="TARGET_VERIFY", step=42)
        key = (2, "TARGET_VERIFY", "TARGET_VERIFY")
        glue._states[key] = {
            "warmups": glue.NUM_WARMUP,
            "graph": _FakeGraph(lambda b=backend, f=fb: b.replay_graph(f)),
            "meta": [(backend, backend.forward_metadata)],
            "parity_checked": False,
        }
        assert glue.needs_parity_check(key)
        if frozen:
            with pytest.raises(AssertionError, match="diverged from eager prep"):
                glue.run(backend, fb, key)
        else:
            glue.run(backend, fb, key)
            assert not glue.needs_parity_check(key)


def _capture(glue, key, build):
    backend = SimpleNamespace(
        attn_backend_list=None,
        requires_eager_metadata_for=lambda mode: False,
        init_forward_metadata_out_graph=lambda fb: setattr(
            backend, "forward_metadata", fb.build()
        ),
    )
    fb = SimpleNamespace(forward_mode="TARGET_VERIFY", build=build)
    capture = nullcontext()
    if glue.device == "cpu":
        capture = patch.multiple(
            torch.cuda,
            Stream=lambda priority: object(),
            CUDAGraph=lambda: SimpleNamespace(replay=lambda: None),
            graph=lambda graph, stream, capture_error_mode: nullcontext(),
        )
    with capture:
        for _ in range(glue.NUM_WARMUP + 1):
            glue.run(backend, fb, key)
    return backend, fb


def _check_parity(captured, eager):
    glue = MetadataGlueGraph("cpu", strict=True)
    backend, fb = _capture(glue, "verify", lambda: captured)
    fb.build = lambda: eager
    try:
        glue.run(backend, fb, "verify")
    finally:
        assert backend.forward_metadata is captured


def test_parity_requires_identical_tensor_fields_and_restores_metadata():
    """Eager prep must not drop or add tensor fields or replace captured metadata."""
    t = torch.ones(1)
    for captured, eager, missing, extra in (
        (dict(x=t, y=t), dict(x=t), ["y"], []),
        (dict(x=t), dict(x=t, y=t), [], ["y"]),
        (dict(x=t), dict(y=t), ["x"], ["y"]),
    ):
        with pytest.raises(AssertionError, match=r"key=verify.*backend\[0\]") as exc:
            _check_parity(SimpleNamespace(**captured), SimpleNamespace(**eager))
        assert f"missing={missing}" in str(exc.value)
        assert f"extra={extra}" in str(exc.value)


def test_parity_checks_struct_and_inherited_slots():
    """Tensor mismatches must surface through structs and inherited public slots."""

    class Base:
        __slots__ = "indices"

    class Slots(Base):
        __slots__ = ("unset", "_private", "__dict__")

    class Metadata(msgspec.Struct):
        slots: Slots

    def metadata(value):
        slots = Slots()
        slots.indices = torch.tensor([value])
        return Metadata(slots)

    _check_parity(metadata(1), metadata(1))
    with pytest.raises(AssertionError, match=r"field='slots\.indices'"):
        _check_parity(metadata(1), metadata(2))


def test_parity_compares_scalar_bits():
    """Zero-dimensional metadata must compare bitwise, including signed zero."""
    for value, other in ((1, 2), (1.0, 2.0), (-0.0, 0.0)):
        scalar = torch.tensor(value)
        _check_parity(scalar, scalar.clone())
        with pytest.raises(AssertionError, match="diverged from eager prep"):
            _check_parity(scalar, torch.tensor(other))

    singleton = torch.tensor([1.0, 2.0])[::2]
    _check_parity(torch.tensor([1.0]), singleton)
    with pytest.raises(AssertionError, match="diverged from eager prep"):
        _check_parity(torch.tensor([2.0]), singleton)


def test_the_replay_takes_only_the_prepared_inputs_and_key():
    runner = _verify()
    inputs = _inputs(0)
    key = runner._key(inputs)
    take = dict(raw_bs=2, bs=2, is_ragged=False)
    with _clear():
        for fb, kwargs, expected in (
            (_forward_batch(inputs), dict(key=key, **take), True),
            (_forward_batch(_inputs(0)), dict(key=key, **take), False),  # equal values
            (_forward_batch(inputs), dict(key=(4,) + key[1:], **take), False),
            (
                _forward_batch(inputs),
                dict(key=key, raw_bs=1, bs=2, is_ragged=False),
                False,
            ),
        ):
            runner._prepared = _Prepared(key=key, inputs=inputs)
            assert runner.prepared_for(fb, **kwargs) is expected
            assert runner._prepared is None
        # Nothing prepared: the replay prepares its own.
        assert not runner.prepared_for(_forward_batch(inputs), key=key, **take)


def test_other_variants_prepare_the_label_the_replay_resolves():
    """Variants other than DSV4's prepare the label the replay resolves from the host
    length; one the host length does not decide is not prepared."""
    variants = SimpleNamespace(
        capture_labels=("dense", "sparse"),
        select_for_max_seq_len=lambda n: (
            None if n is None else ("dense" if n < 100 else "sparse")
        ),
    )
    runner = _verify(variants=variants)
    assert runner.can_run(_inputs(0, max_seq_len=10))
    assert runner._key(_inputs(0, max_seq_len=10))[-1] == "dense"
    assert runner._key(_inputs(0, max_seq_len=200))[-1] == "sparse"
    assert not runner.can_run(_inputs(0, max_seq_len=None))
    # No variants at this bs: the one glue graph.
    runner._verify._attention_varies_at = lambda bs: False
    assert runner.can_run(_inputs(0, max_seq_len=None))
    assert runner._key(_inputs(0))[-1] is None


def test_a_state_tracking_verify_needs_its_track_ids_prepared():
    runner = _verify(checkpoint_ids=torch.zeros(4, dtype=torch.int64))
    assert not runner.can_run(_inputs(0))
    track = torch.tensor([5, 6])
    base = _inputs(0)
    inputs = VerifyInputs(
        positions=base.positions,
        out_cache_loc=base.out_cache_loc,
        req_pool_indices=base.req_pool_indices,
        seq_lens=base.seq_lens,
        max_seq_len=base.max_seq_len,
        mamba_track_build=lambda: track,
    )
    assert runner.can_run(inputs)
    key = runner._key(inputs)
    take = dict(key=key, raw_bs=2, bs=2, is_ragged=False)
    with _clear():
        runner._prepared = _Prepared(key=key, inputs=inputs, track=track)
        assert runner.prepared_for(_forward_batch(inputs, track=track), **take)
        runner._prepared = _Prepared(key=key, inputs=inputs, track=track)
        assert not runner.prepared_for(
            _forward_batch(inputs, track=track.clone()), **take
        )


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="needs CUDA"
            ),
        ),
    ]
)
def staging(request, monkeypatch):
    device = request.param
    runner = _verify(_registry(device))
    inputs = _inputs(3, device=device)
    events = []
    if device == "cuda":
        runner._stream = torch.cuda.Stream()
        runner._done = torch.cuda.Event()
        head = torch.cuda.current_stream().record_event()
    else:
        head = HEAD
        main = SimpleNamespace(
            wait_event=lambda event: events.append(("wait", event)),
            wait_stream=lambda stream: events.append(("wait_stream", stream)),
        )
        runner._stream.wait_event = lambda event: events.append(("start", event))
        runner._done.record = lambda: events.append(
            ("done", torch.cuda.current_stream())
        )
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: main)
        monkeypatch.setattr(
            torch.cuda,
            "stream",
            lambda s: patch("torch.cuda.current_stream", return_value=s),
        )
        monkeypatch.setattr(
            torch.Tensor, "record_stream", lambda src, s: events.append((id(src), s))
        )
    return runner, inputs, head, events


def test_recapturing_the_same_key_invalidates_prepared_inputs(staging):
    """A recaptured graph must prepare its own buffers even for identical views."""
    runner, inputs, head, _ = staging
    glue = runner._glue = MetadataGlueGraph(inputs.positions.device.type)
    key = runner._key(inputs)
    seq_lens = runner._verify.buffer_registry.get_slot("seq_lens").buffer
    take = dict(key=key, raw_bs=2, bs=2, is_ragged=False)
    _capture(glue, key, seq_lens.clone)
    runner.run(inputs, after=head)
    assert runner.prepared_for(_forward_batch(inputs), **take)
    runner.run(inputs, after=head)
    glue.reset()
    _capture(glue, key, seq_lens.clone)
    assert runner.can_run(inputs)
    assert not runner.prepared_for(_forward_batch(inputs), **take)


def test_failed_replay_orders_slot_copies_before_reuse(staging):
    """Failed prep must keep sources live and fence slot writes before propagating."""
    runner, inputs, head, events = staging

    def fail(key):
        raise RuntimeError("replay failed")

    runner._glue.replay = fail
    with pytest.raises(RuntimeError, match="replay failed"):
        runner.run(inputs, after=head)
    assert runner._prepared is None
    copied = runner._verify.buffer_registry.get_slot("seq_lens").buffer[:2]
    assert torch.equal(copied, inputs.seq_lens)
    if inputs.positions.is_cuda:
        assert runner._done.cuda_event and runner._done.query()
    else:
        assert events[0] == ("start", head)
        assert events[-1] == ("wait", runner._done)
        assert ("done", runner._stream) in events
        for name in PREPARED_SLOTS:
            assert (id(getattr(inputs, name)), runner._stream) in events

        with (
            patch.object(
                torch.Tensor, "record_stream", side_effect=RuntimeError("source failed")
            ),
            pytest.raises(RuntimeError, match="source failed"),
        ):
            runner.run(inputs, after=head)
        assert events[-1] == ("wait", runner._done)

        with (
            patch.object(
                runner._done, "record", side_effect=RuntimeError("event failed")
            ),
            pytest.raises(RuntimeError, match="event failed"),
        ):
            runner.run(inputs, after=head)
        assert events[-1] == ("wait_stream", runner._stream)

        runner._glue.replay = lambda key: None
        with (
            patch.object(
                torch.Tensor, "record_stream", side_effect=RuntimeError("source failed")
            ),
            pytest.raises(RuntimeError, match="source failed"),
        ):
            runner.run(inputs, after=head)
        assert runner._prepared is None
        assert events[-1] == ("wait", runner._done)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_side_stream_work_is_visible_after_the_replay_takes_it():
    """Real streams: what the side stream wrote is what the main stream reads once the
    replay took it, step after step, while the main stream is busy past the head."""
    device = torch.device("cuda")
    registry = _registry(device)
    out = torch.zeros(2, dtype=torch.int64, device=device)
    seq_lens_buf = registry.get_slot("seq_lens").buffer
    runner = _verify(registry)
    runner._glue = SimpleNamespace(
        is_captured=lambda key: True,
        replay=lambda key: torch.mul(seq_lens_buf[:2], 2, out=out),
    )
    runner._stream = torch.cuda.Stream(device=device)
    runner._done = torch.cuda.Event()
    busy = torch.randn(2048, 2048, device=device)
    head = torch.cuda.Event()
    for step in range(4):
        inputs = _inputs(step, device=device)
        head.record()
        for _ in range(4):
            busy = busy @ busy.T / 2048  # the "draft", after the head
        assert runner.can_run(inputs)
        runner.run(inputs, after=head)
        assert runner.prepared_for(
            _forward_batch(inputs),
            key=runner._key(inputs),
            raw_bs=2,
            bs=2,
            is_ragged=False,
        )
        assert (out + 0).tolist() == [2 * (10 + step), 2 * (11 + step)]
        positions = registry.get_slot("positions").buffer[: 2 * WIDTH]
        assert positions.tolist() == list(range(step, step + 2 * WIDTH))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_discard_orders_a_verify_that_does_not_replay_after_the_record():
    device = torch.device("cuda")
    registry = _registry(device)
    seq_lens_buf = registry.get_slot("seq_lens").buffer
    runner = _verify(registry)
    runner._glue = SimpleNamespace(
        is_captured=lambda key: True, replay=lambda key: None
    )
    runner._stream = torch.cuda.Stream(device=device)
    runner._done = torch.cuda.Event()
    head = torch.cuda.Event()
    head.record()
    inputs = _inputs(3, device=device)
    runner.run(inputs, after=head)
    runner.discard()
    assert runner._prepared is None
    # The current stream is ordered after the side stream's copy.
    assert (seq_lens_buf[:2] + 0).tolist() == inputs.seq_lens.tolist()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
