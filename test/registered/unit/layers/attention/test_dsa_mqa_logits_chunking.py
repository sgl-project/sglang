"""Contract tests for the MQA-logits chunk decision shared by the DSA and DSV4
indexers.

On ROCm the `[num_q x num_k]` fp32 logits tensor goes to aiter's
`fp8_mqa_logits`, which only compiles below 2 GiB, so the budget that decides
chunking is a correctness bound there and not only an out-of-memory guard.

`Indexer` decides that with a budget; `IndexerKPool` splits the query rows
around its aiter call. Both are stubbed down to CPU-sized inputs.
"""

import contextlib
import sys
import types
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

from sglang.srt.layers.attention import mqa_logits_utils  # noqa: E402
from sglang.srt.layers.attention.dsa import dsa_indexer_kpool  # noqa: E402
from sglang.srt.layers.attention.mqa_logits_utils import (  # noqa: E402
    MQA_LOGITS_MAX_BYTES_ROCM,
    mqa_logits_row_bytes,
)
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

CEILING = MQA_LOGITS_MAX_BYTES_ROCM
# More than any single logits tensor here needs, so it never decides a case.
HUGE_MEM_BUDGET = 64 * 2**30


def _kpool_mqa_logits(num_q, num_k, cap_bytes):
    """Run `IndexerKPool._fp8_mqa_logits` over a stub that returns each row's
    index plus its `starts`, so a misordered reassembly or an unsliced per-row
    argument shows up in the logits."""
    rows_per_call = []

    def _kernel(q_fp8, k_fp8, k_scale, weights, starts, ends, *, clean_logits):
        rows = q_fp8.shape[0]
        assert weights.shape[0] == rows
        assert starts.shape[0] == rows
        assert ends.shape[0] == rows
        rows_per_call.append(rows)
        row_value = q_fp8[:, 0, 0] + starts
        return row_value.unsqueeze(1).expand(-1, k_fp8.shape[0]).contiguous()

    aiter_kernel_module = types.ModuleType("aiter.ops.triton.fp8_mqa_logits")
    aiter_kernel_module.fp8_mqa_logits = _kernel
    stub_modules = {
        name: types.ModuleType(name)
        for name in ("aiter", "aiter.ops", "aiter.ops.triton")
    }
    stub_modules["aiter.ops.triton.fp8_mqa_logits"] = aiter_kernel_module

    q_fp8 = torch.arange(num_q, dtype=torch.float32).view(num_q, 1, 1).expand(-1, 4, 8)
    k_fp8 = torch.zeros(num_k, 8, dtype=torch.float32)
    with (
        mock.patch.dict(sys.modules, stub_modules),
        mock.patch.object(dsa_indexer_kpool, "is_hip", lambda: True),
        mock.patch.object(dsa_indexer_kpool, "MQA_LOGITS_MAX_BYTES_ROCM", cap_bytes),
    ):
        logits = dsa_indexer_kpool.IndexerKPool._fp8_mqa_logits(
            q_fp8,
            k_fp8,
            torch.ones(num_k),
            torch.ones(num_q, 4),
            torch.arange(num_q, dtype=torch.float32) * 10,
            torch.full((num_q,), num_k, dtype=torch.int32),
            clean_logits=True,
        )
    return logits, rows_per_call


def test_kpool_splits_the_query_rows_to_stay_under_the_aiter_cap():
    """Above 2 GiB of logits the aiter kernel abort()s the process instead of
    raising, so the k-pool wrapper must never hand it a larger tensor. aiter
    pads each row to 256 columns, so the cap counts padded rows."""
    num_q, num_k = 8, 4
    row_bytes = mqa_logits_row_bytes(num_k)
    logits, rows_per_call = _kpool_mqa_logits(num_q, num_k, 3 * row_bytes + 1)

    assert rows_per_call == [3, 3, 2]
    rows = torch.arange(num_q, dtype=torch.float32)
    assert torch.equal(logits, (rows + rows * 10).unsqueeze(1).expand(-1, num_k))


MIB = 2**20
GIB = 2**30
# Static budget of the stubbed device: 192 GiB x (1 - 0.9) x 0.2.
STATIC_BUDGET = 4_123_168_604
DEVICE_INDEX = 3
DEFAULT_POOL = (0, 0)
# A segment base aligned to the 20 MiB pages of expandable large segments.
BASE = 0x7F00_0000_0000 - 0x7F00_0000_0000 % (20 * MIB)


def _block(address, size, state):
    return {"address": address, "size": size, "requested_size": size, "state": state}


def _segment(
    *,
    blocks,
    device=DEVICE_INDEX,
    pool=DEFAULT_POOL,
    expandable=False,
    segment_type="large",
):
    """One entry of `torch.cuda.memory_snapshot()`, built from its blocks the
    way the allocator reports it: allocated and active sizes sum the live and
    pending-free blocks."""
    live = sum(b["size"] for b in blocks if b["state"] == "active_allocated")
    active = sum(b["size"] for b in blocks if b["state"] != "inactive")
    total = sum(b["size"] for b in blocks)
    return {
        "device": device,
        "address": blocks[0]["address"],
        "total_size": total,
        "allocated_size": live,
        "active_size": active,
        "requested_size": live,
        "stream": 0,
        "segment_type": segment_type,
        "segment_pool_id": pool,
        "is_expandable": expandable,
        "frames": [],
        "blocks": blocks,
    }


def _free_segment(size, **kwargs):
    return _segment(blocks=[_block(BASE, size, "inactive")], **kwargs)


LIVE_SEGMENT = _segment(blocks=[_block(BASE, 40 * GIB, "active_allocated")])


@contextlib.contextmanager
def _stub_device(
    *,
    free_bytes,
    segments=(LIVE_SEGMENT,),
    deterministic=False,
    allocator_backend="native",
    allocator_settings="",
):
    """A 192 GiB device at mem_fraction_static 0.9 whose driver reports
    `free_bytes` free and whose caching allocator, configured with
    `allocator_settings`, holds `segments`. Yields the driver and snapshot
    mocks, and a clock a test can move."""
    total = 192 * GIB
    props = types.SimpleNamespace(total_memory=total)
    device_module = types.SimpleNamespace(get_device_properties=lambda index: props)
    schedule = types.SimpleNamespace(mem_fraction_static=0.9)
    exec_config = types.SimpleNamespace(
        deterministic=types.SimpleNamespace(
            enable_deterministic_inference=deterministic
        )
    )
    driver = types.SimpleNamespace(free=free_bytes)
    mem_get_info = mock.Mock(side_effect=lambda index: (driver.free, total))
    clock = types.SimpleNamespace(now=1000.0)

    def _snapshot(*args, **kwargs):
        if allocator_backend != "native":
            raise RuntimeError("Calling snapshot with backend:cudaMallocAsync")
        return list(segments)

    memory_snapshot = mock.Mock(side_effect=_snapshot)
    with (
        mock.patch.object(mqa_logits_utils, "get_device_module", lambda: device_module),
        mock.patch.object(mqa_logits_utils, "get_schedule", lambda: schedule),
        mock.patch.object(mqa_logits_utils, "get_exec", lambda: exec_config),
        mock.patch.object(mqa_logits_utils, "is_xpu", lambda: False),
        mock.patch.object(mqa_logits_utils, "is_hip", lambda: False),
        mock.patch.object(torch.cuda, "mem_get_info", mem_get_info),
        mock.patch.object(torch.cuda, "memory_snapshot", memory_snapshot),
        mock.patch.object(
            torch.cuda, "get_allocator_backend", lambda: allocator_backend
        ),
        mock.patch.object(
            torch._C,
            "_accelerator_getAllocatorSettings",
            lambda: allocator_settings,
            create=True,
        ),
        mock.patch.object(mqa_logits_utils.time, "monotonic", lambda: clock.now),
        mock.patch.dict(mqa_logits_utils._reclaimable_cache_by_device, clear=True),
    ):
        yield types.SimpleNamespace(
            mem_get_info=mem_get_info,
            memory_snapshot=memory_snapshot,
            clock=clock,
            driver=driver,
        )


def _budget(
    *,
    deterministic,
    free_bytes,
    segments=(LIVE_SEGMENT,),
    allocator_backend="native",
):
    """`mqa_logits_budget_bytes` on the stubbed device; also whether free
    memory was queried."""
    with _stub_device(
        free_bytes=free_bytes,
        segments=segments,
        deterministic=deterministic,
        allocator_backend=allocator_backend,
    ) as device:
        budget = mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=DEVICE_INDEX, allow_sync=True
        )
    return budget, device.mem_get_info.called


def test_free_memory_caps_the_budget():
    roomy, _ = _budget(deterministic=False, free_bytes=64 * 2**30)
    tight, queried = _budget(deterministic=False, free_bytes=2**20)
    assert queried
    assert tight < roomy


def test_deterministic_inference_budget_ignores_free_memory():
    """Free memory changes from run to run; a budget that followed it would
    change how the indexers split the logits into row chunks, and the logits
    kernel does not give a row the same result for every chunk size."""
    results = {
        _budget(deterministic=True, free_bytes=free)
        for free in (2**20, 2**30, 64 * 2**30)
    }
    assert len(results) == 1
    ((budget, queried),) = results
    assert not queried
    assert budget == _budget(deterministic=False, free_bytes=64 * 2**30)[0]


def test_whole_free_segments_of_the_default_pool_count_as_free():
    """The driver reports only memory the caching allocator has not reserved.
    A rank whose allocator kept gigabytes of whole free segments after a peak
    reports almost nothing free, although the logits reuse those segments (or
    the allocator releases them and retries a failed cudaMalloc)."""
    budget, _ = _budget(
        deterministic=False,
        free_bytes=32 * MIB,
        segments=[_free_segment(4 * GIB), LIVE_SEGMENT, _free_segment(4 * GIB)],
    )
    # (32 MiB + 2 x 4 GiB) x 0.2
    assert budget == 1_724_697_804


@pytest.mark.parametrize(
    "segment",
    [
        pytest.param(
            _segment(
                blocks=[
                    _block(BASE, 1 * GIB, "active_allocated"),
                    _block(BASE + 1 * GIB, 7 * GIB, "inactive"),
                ]
            ),
            id="free-block-beside-a-live-one",
        ),
        pytest.param(
            _segment(blocks=[_block(BASE, 8 * GIB, "active_pending_free")]),
            id="block-awaiting-its-stream",
        ),
        pytest.param(
            _segment(
                blocks=[
                    _block(BASE, 20 * MIB, "active_allocated"),
                    _block(BASE + 20 * MIB, 40 * MIB, "active_pending_free"),
                    _block(BASE + 60 * MIB, 20 * MIB, "active_allocated"),
                ],
                expandable=True,
            ),
            id="pending-block-in-expandable-segment",
        ),
        pytest.param(_free_segment(8 * GIB, pool=(0, 1)), id="cuda-graph-pool"),
        pytest.param(_free_segment(8 * GIB, device=0), id="another-device"),
    ],
)
def test_cache_the_logits_cannot_get_does_not_count(segment):
    """A free block that shares its segment with a live or pending block can
    be neither released nor grown; a private pool (a captured CUDA graph's,
    a MemPool) serves only its own allocations and survives empty_cache; and
    another device's cache is no use on this one."""
    budget, _ = _budget(
        deterministic=False, free_bytes=32 * MIB, segments=[LIVE_SEGMENT, segment]
    )
    # 32 MiB x 0.2
    assert budget == 6_710_886


def test_expandable_segments_count_the_whole_free_pages():
    """Expandable segments release free memory a 20 MiB page at a time. In
    this layout, measured on an H200 with expandable_segments:True,
    empty_cache() released 40 MiB of the 68 MiB of free blocks."""
    segment = _segment(
        blocks=[
            _block(BASE, 8 * MIB, "active_allocated"),
            _block(BASE + 8 * MIB, 56 * MIB, "inactive"),
            _block(BASE + 64 * MIB, 64 * MIB, "active_allocated"),
            _block(BASE + 128 * MIB, 12 * MIB, "inactive"),
        ],
        expandable=True,
    )
    budget, _ = _budget(
        deterministic=False, free_bytes=32 * MIB, segments=[LIVE_SEGMENT, segment]
    )
    # (32 MiB + 40 MiB) x 0.2
    assert budget == 15_099_494


def test_expandable_pages_start_at_the_segment_not_at_address_zero():
    """A segment's pages are counted from its own start, which need not sit on
    a 20 MiB boundary of the address space: one free page right after one live
    page is still a whole page."""
    segment_base = BASE + 4 * MIB
    segment = _segment(
        blocks=[
            _block(segment_base, 20 * MIB, "active_allocated"),
            _block(segment_base + 20 * MIB, 20 * MIB, "inactive"),
            _block(segment_base + 40 * MIB, 20 * MIB, "active_allocated"),
        ],
        expandable=True,
    )
    budget, _ = _budget(
        deterministic=False, free_bytes=32 * MIB, segments=[LIVE_SEGMENT, segment]
    )
    # (32 MiB + 20 MiB) x 0.2
    assert budget == 10_905_190


def test_small_pool_expandable_segments_use_2_mib_pages():
    segment = _segment(
        blocks=[
            _block(BASE, 1 * MIB, "active_allocated"),
            _block(BASE + 1 * MIB, 5 * MIB, "inactive"),
            _block(BASE + 6 * MIB, 2 * MIB, "active_allocated"),
        ],
        expandable=True,
        segment_type="small",
    )
    budget, _ = _budget(
        deterministic=False, free_bytes=32 * MIB, segments=[LIVE_SEGMENT, segment]
    )
    # Pages [2, 4) and [4, 6) MiB are free: (32 MiB + 4 MiB) x 0.2
    assert budget == 7_549_747


@pytest.mark.parametrize(
    "released",
    [pytest.param(8 * GIB, id="all-released"), pytest.param(3 * GIB, id="part")],
)
def test_reused_walk_does_not_count_cache_the_driver_got_back(released):
    """Within the reuse window the allocator can hand its cache back to the
    driver (an OOM-retry, empty_cache). The driver's figure then grows by what
    left the cache, and the reused walk must not count it a second time."""
    with _stub_device(
        free_bytes=32 * MIB, segments=[LIVE_SEGMENT, _free_segment(8 * GIB)]
    ) as device:
        mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=DEVICE_INDEX, allow_sync=True
        )
        device.driver.free += released
        device.clock.now += 0.05
        budget = mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=DEVICE_INDEX, allow_sync=True
        )
    # Driver and cache still hold 32 MiB + 8 GiB between them: x 0.2
    assert budget == 1_724_697_804


def test_reused_walk_does_not_grow_when_the_driver_gives_memory_out():
    """Driver memory taken by an allocation outside the cache (a new segment,
    NCCL, another process) does not add to the cache."""
    with _stub_device(
        free_bytes=2 * GIB, segments=[LIVE_SEGMENT, _free_segment(8 * GIB)]
    ) as device:
        mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=DEVICE_INDEX, allow_sync=True
        )
        device.driver.free -= 1 * GIB
        device.clock.now += 0.05
        budget = mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=DEVICE_INDEX, allow_sync=True
        )
    # (1 GiB + 8 GiB) x 0.2
    assert budget == 1_932_735_283


def test_reused_walk_belongs_to_its_own_device():
    with _stub_device(
        free_bytes=32 * MIB, segments=[LIVE_SEGMENT, _free_segment(8 * GIB)]
    ):
        starved = mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=DEVICE_INDEX, allow_sync=True
        )
        other = mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=0, allow_sync=True
        )
    # (32 MiB + 8 GiB) x 0.2 on the device that holds the cache, 32 MiB x 0.2
    # on the one that does not.
    assert (starved, other) == (1_724_697_804, 6_710_886)


@pytest.mark.parametrize(
    "allocator_settings",
    [
        pytest.param("expandable_segments:True,large_segment_size_mb:64", id="set"),
        pytest.param(
            "expandable_segments: True, large_segment_size_mb : 64", id="spaces"
        ),
        pytest.param(
            "large_segment_size_mb:32,expandable_segments:True,large_segment_size_mb:64",
            id="last-one-wins",
        ),
    ],
)
def test_expandable_large_pages_follow_the_allocator_setting(allocator_settings):
    """`large_segment_size_mb` in PYTORCH_CUDA_ALLOC_CONF changes the page
    size of expandable large segments (20 MiB by default). The allocator
    ignores spaces in the settings and keeps the last value of a key."""
    segment = _segment(
        blocks=[
            _block(BASE, 8 * MIB, "active_allocated"),
            _block(BASE + 8 * MIB, 120 * MIB, "inactive"),
            _block(BASE + 128 * MIB, 64 * MIB, "active_allocated"),
        ],
        expandable=True,
    )
    with _stub_device(
        free_bytes=32 * MIB,
        segments=[LIVE_SEGMENT, segment],
        allocator_settings=allocator_settings,
    ):
        budget = mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=DEVICE_INDEX, allow_sync=True
        )
    # Only the page [64, 128) MiB is free: (32 MiB + 64 MiB) x 0.2
    assert budget == 20_132_659


def test_static_budget_still_caps_a_large_cache():
    budget, _ = _budget(
        deterministic=False,
        free_bytes=32 * MIB,
        segments=[LIVE_SEGMENT, _free_segment(100 * GIB)],
    )
    assert budget == STATIC_BUDGET


def test_ample_driver_memory_skips_the_allocator_walk():
    """Walking the allocator's segments costs far more than mem_get_info, so
    the budget reads them only when the driver's figure would cap it."""
    with _stub_device(
        free_bytes=32 * GIB, segments=[LIVE_SEGMENT, _free_segment(8 * GIB)]
    ) as device:
        budget = mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=DEVICE_INDEX, allow_sync=True
        )
    assert budget == STATIC_BUDGET
    assert not device.memory_snapshot.called


@pytest.mark.parametrize(
    "free_bytes, walks_allocator",
    [
        # 0.2 x free one MiB short of the static budget: the cache tops it up.
        pytest.param(STATIC_BUDGET * 5 - MIB, True, id="just-below"),
        pytest.param(STATIC_BUDGET * 5, False, id="at-the-static-budget"),
    ],
)
def test_budget_has_no_step_where_the_walk_starts(free_bytes, walks_allocator):
    with _stub_device(
        free_bytes=free_bytes, segments=[LIVE_SEGMENT, _free_segment(8 * GIB)]
    ) as device:
        budget = mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=DEVICE_INDEX, allow_sync=True
        )
    assert budget == STATIC_BUDGET
    assert device.memory_snapshot.called == walks_allocator


def test_allocator_walk_skips_traces():
    """With memory history recording on (the memory profiler), a snapshot
    with traces serializes every recorded allocation."""
    with _stub_device(
        free_bytes=32 * MIB, segments=[LIVE_SEGMENT, _free_segment(8 * GIB)]
    ) as device:
        mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=DEVICE_INDEX, allow_sync=True
        )
    assert device.memory_snapshot.call_args.kwargs == {"include_traces": False}


def test_allocator_walk_is_reused_for_a_tenth_of_a_second():
    """The k-pool indexer asks for the budget once per DSA layer, and once per
    long request on its per-request path, so one walk serves a whole forward;
    the next one reads the allocator again."""
    with _stub_device(
        free_bytes=32 * MIB, segments=[LIVE_SEGMENT, _free_segment(8 * GIB)]
    ) as device:

        def budget():
            return mqa_logits_utils.mqa_logits_budget_bytes(
                device_index=DEVICE_INDEX, allow_sync=True
            )

        first = budget()
        device.clock.now += 0.05
        second = budget()
        assert device.memory_snapshot.call_count == 1
        device.clock.now += 0.06
        third = budget()
        assert device.memory_snapshot.call_count == 2
    # (32 MiB + 8 GiB) x 0.2
    assert first == second == third == 1_724_697_804


def test_cuda_malloc_async_falls_back_to_driver_free_memory():
    """The cudaMallocAsync backend keeps no segment table and raises on a
    snapshot; its pool trims itself when a cudaMallocAsync fails."""
    budget, _ = _budget(
        deterministic=False,
        free_bytes=32 * MIB,
        segments=[LIVE_SEGMENT, _free_segment(8 * GIB)],
        allocator_backend="cudaMallocAsync",
    )
    assert budget == 6_710_886


@pytest.mark.parametrize(
    "deterministic, allow_sync",
    [
        pytest.param(True, True, id="deterministic"),
        pytest.param(False, False, id="graph-capture"),
    ],
)
def test_static_budget_paths_read_neither_driver_nor_allocator(
    deterministic, allow_sync
):
    with _stub_device(
        free_bytes=32 * MIB,
        segments=[LIVE_SEGMENT, _free_segment(8 * GIB)],
        deterministic=deterministic,
    ) as device:
        budget = mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=DEVICE_INDEX, allow_sync=allow_sync
        )
    assert budget == STATIC_BUDGET
    assert not device.mem_get_info.called
    assert not device.memory_snapshot.called


def test_starved_rank_splits_a_long_prefill_like_its_peers():
    """An 8192-token prefill chunk over 204800 pooled k-pool columns on a rank
    with 32 MiB free and 7.25 GiB of whole free allocator segments: close to the state
    one TP rank of a production server stayed in for hours. Budgeting by the
    driver's figure alone gave that rank 8-row chunks, 1024 indexer calls per
    layer instead of 5, and its peers waited for it in every collective."""
    with (
        _stub_device(
            free_bytes=32 * MIB,
            segments=[LIVE_SEGMENT, _free_segment(29 * GIB // 4)],
        ),
        mock.patch.object(dsa_indexer_kpool, "is_hip", lambda: False),
        mock.patch.object(dsa_indexer_kpool.capture_mode, "is_capture_mode", False),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False),
    ):
        chunks = dsa_indexer_kpool._mqa_logits_row_chunks(
            num_rows=8192,
            num_cols=204800,
            device=torch.device("cuda", DEVICE_INDEX),
        )
    # Budget (32 MiB + 7.25 GiB) x 0.2 = 1_563_636_531 bytes over 819_200-byte
    # rows: 1908 rows per chunk.
    assert len(chunks) == 5
    assert chunks[0] == slice(0, 1908)
    assert chunks[-1] == slice(7632, 8192)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
