"""Exercise the MHA HiCache reload through the real L2 engine and CUDA streams."""

from unittest.mock import patch

import pytest
import torch

from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host import mha
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA HiCache range transfers",
)

PAGE = 64
LAYERS = 2


def slots(pages):
    return (pages[:, None] * PAGE + torch.arange(PAGE)).flatten()


@pytest.fixture
def pool(request):
    backend, layout = getattr(request, "param", ("direct", "layer_first"))
    device = MHATokenToKVPool(
        size=66 * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        head_num=4,
        head_dim=128,
        layer_num=LAYERS,
        device="cuda",
        enable_memory_saver=False,
        kv_cache_layout="nhd",
    )
    host = mha.MHATokenToKVPoolHost(
        buffer_info=device.get_device_pool_infos()[0].buffer_info,
        host_to_device_ratio=2.0,
        host_size=0,
        page_size=PAGE,
        layout=layout,
        io_backend=backend,
        device_capacity_tokens=device.size,
        start_layer=device.start_layer,
        end_layer=device.end_layer,
        write_back_staging=device.hicache_write_back_staging,
    )
    try:
        for tensor in (host.k_buffer, host.v_buffer):
            tensor.random_(1, 128)
        for tensor in device.k_buffer + device.v_buffer:
            tensor.zero_()
        yield host, device, L2TransferEngine(backend)
    finally:
        torch.cuda.synchronize()
        host.destroy()


def contents_match(host, device, mappings):
    # Compare the entire buffer, including rows that should remain zero.
    for h, d in ((host.k_buffer, device.k_buffer), (host.v_buffer, device.v_buffer)):
        for layer in range(LAYERS):
            expected = torch.zeros_like(d[layer], device="cpu")
            for src, dst in mappings:
                expected[dst] = h[layer][src]
            if not torch.equal(d[layer].cpu(), expected):
                return False
    return True


def test_interleaved_transfers_use_distinct_plans(pool):
    from sgl_kernel import kvcacheio

    host, device, engine = pool
    # Each adjacent pair of pages forms one run after address translation.
    src = slots(torch.arange(1, 65))
    virtual = src.clone()
    physical = slots(torch.arange(1, 65).view(-1, 2).flip(0).flatten())
    events = []

    def record(layer):
        assert layer == len(events)
        events.append(torch.cuda.current_stream().record_event())

    # A second transfer on the same pool must keep its own source and target.
    mappings = [
        (slots(torch.arange(1, 33)), slots(torch.arange(64, 32, -1))),
        (slots(torch.arange(65, 97)), slots(torch.arange(32, 0, -1))),
    ]
    with (
        patch.object(host, "_direct_load_plan", wraps=host._direct_load_plan) as plan,
        patch.object(
            kvcacheio,
            "transfer_embedding_ranges_direct",
            wraps=kvcacheio.transfer_embedding_ranges_direct,
        ) as submit,
    ):
        engine.submit_host_to_device(
            [L2Transfer(host, device, s, d) for s, d in mappings],
            transfer_layer_id_max=LAYERS,
            on_layer_done=record,
        ).finish_event.synchronize()
        assert plan.call_count == 2
        assert submit.call_count == 2 * 2 * LAYERS
        assert len(events) == LAYERS and all(event.query() for event in events)
        assert contents_match(host, device, mappings)

        def translate(ids):
            return physical.to(ids.device)[ids - PAGE]

        engine.submit_host_to_device(
            [L2Transfer(host, device, src, virtual, device_translate=translate)],
            transfer_layer_id_max=LAYERS,
        ).finish_event.synchronize()
        assert plan.call_count == 3
        assert submit.call_count == 3 * 2 * LAYERS
        assert submit.call_args.args[-1] == [2 * PAGE] * 32
        assert contents_match(host, device, [(src, physical)])


@pytest.mark.parametrize(
    "case", ["contiguous", "31_runs", "offset", "duplicate", "draft", "missing_op"]
)
def test_stock_direct_fallback(pool, monkeypatch, case):
    from sgl_kernel import kvcacheio

    host, device, engine = pool
    src = slots(torch.arange(1, 65))
    dst = slots(torch.arange(64, 0, -1))
    if case == "contiguous":
        dst = src
    elif case == "31_runs":
        src = src[: 62 * PAGE]
        dst = slots(torch.arange(1, 63).view(-1, 2).flip(0).flatten())
    elif case == "offset":
        src = src + 1
    elif case == "duplicate":
        dst[-PAGE:] = dst[:PAGE]
    if case == "missing_op":
        monkeypatch.delattr(kvcacheio, "transfer_embedding_ranges_direct")
    with patch.object(mha, "transfer_kv_direct", wraps=mha.transfer_kv_direct) as old:
        engine.submit_host_to_device(
            [L2Transfer(host, device, src, dst, is_draft=case == "draft")],
            transfer_layer_id_max=LAYERS,
        ).finish_event.synchronize()
        assert old.call_count == LAYERS
    # Stock Direct submits in order. The last write to a duplicate page wins.
    first = PAGE if case == "duplicate" else 0
    assert contents_match(host, device, [(src[first:], dst[first:])])


@pytest.mark.parametrize(
    "pool",
    [("kernel", "page_first"), ("direct", "page_first_direct")],
    indirect=True,
)
def test_unchanged_layouts(pool):
    host, _, _ = pool
    loader = host.make_host_to_device_layer_loader()
    assert loader == host.load_to_device_per_layer_physical


def test_partial_failure_is_not_retried(pool, monkeypatch):
    from sgl_kernel import kvcacheio

    host, device, engine = pool
    submit = kvcacheio.transfer_embedding_ranges_direct
    src = slots(torch.arange(1, 33))
    dst = slots(torch.arange(32, 0, -1))
    calls = 0

    def fail_on_v(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected failure after K")
        submit(*args)

    monkeypatch.setattr(kvcacheio, "transfer_embedding_ranges_direct", fail_on_v)
    with patch.object(mha, "transfer_kv_direct") as old:
        with pytest.raises(RuntimeError, match="injected failure after K"):
            engine.submit_host_to_device(
                [L2Transfer(host, device, src, dst)], transfer_layer_id_max=LAYERS
            )
        old.assert_not_called()
    assert calls == 2
    assert torch.equal(device.k_buffer[0].cpu()[dst], host.k_buffer[0][src])
    assert not torch.count_nonzero(device.v_buffer[0])


def test_small_run_count_never_reaches_page_validation(pool):
    host, _, _ = pool
    src = slots(torch.arange(1, 63))
    dst = slots(torch.arange(1, 63).view(-1, 2).flip(0).flatten())
    with patch.object(mha, "_direct_page_ranges", side_effect=AssertionError):
        assert host._direct_load_plan(src, dst) is None


def test_large_run_count_validates_interior_and_capacity(pool):
    host, device, _ = pool
    src = slots(torch.arange(1, 33))
    dst = slots(torch.arange(32, 0, -1))
    plan = host._direct_load_plan(src, dst)
    assert plan is not None and plan[2] == [PAGE] * 32
    bad = src.clone()
    bad[PAGE + 7] += 1
    assert host._direct_load_plan(bad, dst) is None
    bad = dst.clone()
    bad[PAGE + 7] += 1
    assert host._direct_load_plan(src, bad) is None
    assert host._direct_load_plan(src, dst + 128 * PAGE) is None
    assert host._direct_load_plan(src[:-1], dst[:-1]) is None
    assert host._direct_load_plan(src.view(-1, PAGE), dst.view(-1, PAGE)) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
