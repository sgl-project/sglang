"""SGLANG_OPT_DSV41_TARGET_METADATA_EARLY: verify inputs and their metadata glue
graph staged on a side stream beside the draft graph (waiting only for the head), and
the runner gating that keeps every other configuration and variant on the main path."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.graph_variants import (
    DSV41_CANDIDATE_UNFILTERED,
)
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry,
    GraphSlot,
)
from sglang.srt.model_executor.runner.early_verify_metadata import (
    STAGED_SLOTS,
    EarlyVerifyMetadata,
    VerifyInputSources,
)
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

KEY = (2, "TARGET_VERIFY", "TARGET_VERIFY", DSV41_CANDIDATE_UNFILTERED)
HEAD = object()  # the head's event the side stream waits for


def _registry(device) -> CudaGraphBufferRegistry:
    registry = CudaGraphBufferRegistry(
        device=torch.device(device), max_bs=4, max_num_tokens=12
    )
    for name in sorted(STAGED_SLOTS):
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


def _sources(step: int, device="cpu") -> dict:
    return {
        "positions": torch.arange(6, device=device) + step,
        "out_cache_loc": torch.arange(6, device=device) + 100 + step,
        "req_pool_indices": torch.tensor([3, 1], device=device),
        "seq_lens": torch.tensor([10, 11], device=device) + step,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_side_stream_work_is_visible_after_take():
    """Real streams: what the side stream wrote is what the main stream reads after
    ``take``, step after step, while the main stream is busy past the head event; a
    batch whose tensors are not the staged ones (even with equal values) or another
    key is refused, so the replay refills."""
    device = torch.device("cuda")
    registry = _registry(device)
    out = torch.zeros(2, dtype=torch.int64, device=device)
    seq_lens_buf = registry.get_slot("seq_lens").buffer

    class Glue:
        def replay(self, key):
            torch.mul(seq_lens_buf[:2], 2, out=out)

    early = EarlyVerifyMetadata(device=device, log_every=1000)
    busy = torch.randn(2048, 2048, device=device)
    head = torch.cuda.Event()
    for step in range(5):
        sources = _sources(step, device=device)
        head.record()
        for _ in range(4):
            busy = busy @ busy.T / 2048  # the "draft", after the head
        early.stage(
            glue=Glue(),
            key=KEY,
            registry=registry,
            sources=VerifyInputSources(**sources),
            after=head,
        )
        other = dict(sources, positions=sources["positions"].clone())
        if step == 1:
            assert not early.take(key=KEY, forward_batch=SimpleNamespace(**other))
            continue
        if step == 2:
            key = (4, *KEY[1:])
            assert not early.take(key=key, forward_batch=SimpleNamespace(**sources))
            continue
        assert early.take(key=KEY, forward_batch=SimpleNamespace(**sources))
        assert (out + 0).tolist() == [2 * (10 + step), 2 * (11 + step)]
        positions = registry.get_slot("positions").buffer[:6]
        assert positions.tolist() == list(range(step, step + 6))


# The DSv4 backend side: the captured early metadata is written in place.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_stage_extra_write_runs_on_side_stream_before_take():
    device = torch.device("cuda")
    registry = _registry(device)
    early = EarlyVerifyMetadata(device=device, log_every=1000)
    sources = _sources(20, device=device)
    side_buf = torch.zeros(2, device=device, dtype=torch.int32)
    order = []
    streams = []
    orig_copy_slots = registry.copy_slots

    def tracking_copy_slots(slot_sources):
        order.append("copy_slots")
        streams.append(torch.cuda.current_stream().cuda_stream)
        return orig_copy_slots(slot_sources)

    registry.copy_slots = tracking_copy_slots

    class Glue:
        def replay(self, key):
            order.append("glue.replay")
            streams.append(torch.cuda.current_stream().cuda_stream)

    def extra_write():
        order.append("extra_write")
        streams.append(torch.cuda.current_stream().cuda_stream)
        side_buf.copy_(torch.tensor([11, 22], device=device, dtype=torch.int32))

    head = torch.cuda.Event()
    head.record()
    early.stage(
        glue=Glue(),
        key=KEY,
        registry=registry,
        sources=VerifyInputSources(**sources),
        after=head,
        extra_write=extra_write,
    )
    assert order == ["copy_slots", "glue.replay", "extra_write"]
    assert streams == [early._stream.cuda_stream] * 3
    assert early.take(key=KEY, forward_batch=SimpleNamespace(**sources))
    assert side_buf.tolist() == [11, 22]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_discard_early_verify_metadata_orders_side_stream_work():
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

    device = torch.device("cuda")
    runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
    runner._early_verify_metadata = None
    runner.discard_early_verify_metadata()

    early = EarlyVerifyMetadata(device=device, log_every=1000)
    runner._early_verify_metadata = early
    registry = _registry(device)
    sources = _sources(30, device=device)
    side_buf = torch.zeros(2, device=device, dtype=torch.int32)
    side_src = torch.tensor([33, 44], device=device, dtype=torch.int32)

    class Glue:
        def replay(self, key):
            pass

    def extra_write():
        torch.cuda._sleep(200_000_000)
        side_buf.copy_(side_src)

    head = torch.cuda.Event()
    head.record()
    early.stage(
        glue=Glue(),
        key=KEY,
        registry=registry,
        sources=VerifyInputSources(**sources),
        after=head,
        extra_write=extra_write,
    )
    runner.discard_early_verify_metadata()
    assert side_buf.tolist() == [33, 44]
    assert not early.take(key=KEY, forward_batch=SimpleNamespace(**sources))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
