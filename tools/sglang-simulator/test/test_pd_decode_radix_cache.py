"""CPU unit tests for decode-side radix cache modelling in PD disaggregation."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from sglang_simulator.compat import (
    SIMULATOR_SERVER_ARG_OVERRIDES,
    apply_simulator_server_args,
)
from sglang_simulator.dataset import GenericRequest, SimpleDataset
from sglang_simulator.simulation.benchmark import BenchmarkConfig
from sglang_simulator.simulation.sglang.decode_radix_cache import (
    DecodeRadixCache,
    compute_decode_prefix_hits,
)
from sglang_simulator.simulation.sglang.kv_waves import (
    PrefillChunk,
    RequestWaves,
    Wave,
    plan_kv_transfers,
    resolve_wave_options,
    schedule_transfers,
    waves_from_chunks,
)
from sglang_simulator.simulation.types import RequestStats

LAYOUT_256 = {
    "page_size": 256,
    "bytes_per_token": 1000.0,
    "chunked_prefill_size": 512,
}


def _options(
    *,
    page_size: int = 256,
    bytes_per_token: float = 1000.0,
    chunked_prefill_size: int = 512,
    **config,
):
    return resolve_wave_options(
        config,
        chunked_prefill_size=chunked_prefill_size,
        page_size=page_size,
        bytes_per_token=bytes_per_token,
    )


def _page(val: int, size: int = 256) -> list[int]:
    return [val] * size


def _make_prefill_stat(
    rid: str,
    *,
    created_time: float,
    input_length: int,
    chunks: list[dict],
    output_length: int = 2,
) -> dict:
    last_t = chunks[-1]["t"]
    return asdict(
        RequestStats(
            rid=rid,
            created_time=created_time,
            queue_start=created_time,
            queue_end=created_time,
            last_event_time=last_t,
            input_length=input_length,
            output_length=output_length,
            gen_token_latencies=[last_t - created_time],
            kv_prefill_chunks=chunks,
        )
    )


def _make_decode_stat(
    rid: str,
    *,
    created_time: float,
    visible_s: float,
    input_length: int,
    output_length: int = 2,
    decode_step_s: float = 0.005,
) -> dict:
    queue_end = created_time + visible_s
    if output_length == 1:
        gen_latencies = [visible_s]
        last_event = queue_end
    else:
        gen_latencies = [visible_s + decode_step_s] + [decode_step_s] * (
            output_length - 2
        )
        last_event = created_time + sum(gen_latencies)
    return asdict(
        RequestStats(
            rid=rid,
            created_time=created_time,
            queue_start=created_time,
            queue_end=queue_end,
            last_event_time=last_event,
            input_length=input_length,
            output_length=output_length,
            gen_token_latencies=gen_latencies,
        )
    )


def _import_pd_bench_runner(monkeypatch):
    """Import ``benchmark.simulator.pd_bench_runner``, tolerating CPU envs without GPU kernels."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]))
    try:
        from benchmark.simulator import pd_bench_runner

        return pd_bench_runner
    except (ImportError, RuntimeError):
        pass

    # Pure-CPU environments without compiled sgl_kernel / active triton drivers
    # cannot import SGLangSimulationEngine via bench_runner. Stub only the
    # bench_runner symbols that pd_bench_runner imports, keeping real
    # pd_bench_runner and real ServerArgs.
    async def _gather_with_cleanup(*awaitables):
        return await asyncio.gather(*awaitables)

    bench_mod = ModuleType("benchmark.simulator.bench_runner")
    bench_mod.SGLANG_SIMULATOR_OUTPUT_DIR = "/tmp/sglang_simulator/output"
    bench_mod.SGLangBenchmarkRunner = Mock()
    bench_mod._gather_with_cleanup = _gather_with_cleanup
    monkeypatch.setitem(sys.modules, "benchmark.simulator.bench_runner", bench_mod)
    monkeypatch.delitem(
        sys.modules, "benchmark.simulator.pd_bench_runner", raising=False
    )
    from benchmark.simulator import pd_bench_runner

    return pd_bench_runner


def _make_mock_pd_runner(
    monkeypatch,
    *,
    enable_decode_radix_cache: bool,
    page_size: int = 256,
    capacity_tokens: int | None = 2048,
    kv_transfer_config: dict | None = None,
    layout: dict | None = None,
    tokenizer=None,
):
    """Build a PDDisaggBenchmarkRunner with mocked engines for pure-CPU testing."""
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    pd_bench_runner = _import_pd_bench_runner(monkeypatch)

    kv_cfg = (
        {"alpha_us": 100.0, "bandwidth_gbps": 1.0, "bootstrap_alpha_s": 0.0}
        if kv_transfer_config is None
        else kv_transfer_config
    )
    kv_layout = LAYOUT_256 if layout is None else layout
    monkeypatch.setattr(
        pd_bench_runner.ConfigManager, "get_kv_transfer_config", lambda: kv_cfg
    )
    monkeypatch.setattr(
        pd_bench_runner.ConfigManager,
        "get_accelerator_info",
        lambda: SimpleNamespace(inter_node_bandwidth_gb=None),
    )

    prefill_args = SimpleNamespace(
        disaggregation_mode="prefill",
        disaggregation_transfer_backend="mooncake",
        page_size=page_size,
    )
    decode_args = SimpleNamespace(
        disaggregation_mode="decode",
        disaggregation_transfer_backend="mooncake",
        disaggregation_decode_enable_radix_cache=enable_decode_radix_cache,
        enable_hierarchical_cache=False,
        page_size=page_size,
        max_total_tokens=capacity_tokens,
    )

    def fake_runner_factory(args, output_dir):
        infos = (
            [{"max_total_num_tokens": capacity_tokens}]
            if capacity_tokens is not None
            else [{}]
        )
        engine = SimpleNamespace(
            _scheduler_init_result=SimpleNamespace(scheduler_infos=infos),
            tokenizer_manager=SimpleNamespace(tokenizer=tokenizer),
        )
        return SimpleNamespace(
            server_args=args,
            engine=engine,
            output_dir=output_dir,
            flush_cache=Mock(),
            shutdown=Mock(),
        )

    monkeypatch.setattr(pd_bench_runner, "SGLangBenchmarkRunner", fake_runner_factory)
    runner = pd_bench_runner.PDDisaggBenchmarkRunner(
        [prefill_args],
        [decode_args],
        output_dir="/tmp/unused-pd-radix-test",
        router=SimpleNamespace(end_times={}),
    )

    def _req_len(req) -> int:
        if req.token_ids is not None:
            return len(req.token_ids)
        if tokenizer is not None and req.prompt is not None:
            return len(tokenizer.encode(req.prompt))
        return req.input_length

    def run_pass(runners, role_index, config, ds):
        if role_index == 0:
            stats = {}
            for req in ds:
                rid = req.extra_args["rid"]
                t0 = float(req.custom_params.get("created_time", 0.0))
                n = _req_len(req)
                chunk_size = kv_layout["chunked_prefill_size"]
                chunks = []
                end = 0
                step = 0
                while end < n:
                    step += 1
                    end = min(end + chunk_size, n)
                    chunks.append({"t": t0 + 0.01 * step, "extend_end": end})
                stats[rid] = _make_prefill_stat(
                    rid,
                    created_time=t0,
                    input_length=n,
                    chunks=chunks,
                    output_length=req.output_length,
                )
            return [{"kv_layout": kv_layout}], stats

        stats = {}
        for req in ds:
            rid = req.extra_args["rid"]
            t0 = float(req.custom_params.get("created_time", 0.0))
            visible = float(req.custom_params.get("kv_xfer_visible_s", 0.0))
            stats[rid] = _make_decode_stat(
                rid,
                created_time=t0,
                visible_s=visible,
                input_length=_req_len(req),
                output_length=req.output_length,
            )
        return [{}], stats

    runner._run_pass = run_pass
    return runner


# ---------------------------------------------------------------------------
# 1. DecodeRadixCache unit tests (miss, hit, split, LRU eviction, locking)
# ---------------------------------------------------------------------------


def test_decode_radix_cache_validation_and_zero_capacity():
    with pytest.raises(ValueError, match="page_size"):
        DecodeRadixCache(page_size=0)
    with pytest.raises(ValueError, match="capacity_tokens"):
        DecodeRadixCache(page_size=16, capacity_tokens=-1)

    # Zero effective capacity (smaller than one page) never caches anything.
    tiny = DecodeRadixCache(page_size=256, capacity_tokens=128)
    assert tiny.capacity_tokens == 0
    assert tiny.match_and_insert(_page(1)) == 0
    assert tiny.total_tokens == 0
    assert tiny.match_prefix(_page(1)) == 0


def test_decode_radix_cache_cold_miss_partial_hit_and_full_hit():
    cache = DecodeRadixCache(page_size=256, capacity_tokens=2048)

    p1 = _page(1) + _page(2) + _page(3)  # 768 tokens
    assert cache.match_and_insert(p1) == 0
    assert cache.total_tokens == 768

    # Partial prefix hit: shares first 2 pages (512 tokens), diverges on 3rd page.
    p2 = _page(1) + _page(2) + _page(4)
    assert cache.match_and_insert(p2) == 512
    # Shared prefix [1, 2] is stored once (512) + two leaves [3] (256) and [4] (256).
    assert cache.total_tokens == 1024

    # Full prefix hit on both p1 and p2.
    assert cache.match_and_insert(p1) == 768
    assert cache.match_and_insert(p2) == 768
    assert cache.total_tokens == 1024


def test_decode_radix_cache_lru_eviction_and_recency_refresh():
    cache = DecodeRadixCache(page_size=256, capacity_tokens=1024)
    a = _page(1) + _page(2)  # 512
    b = _page(3) + _page(4)  # 512
    c = _page(5) + _page(6)  # 512
    d = _page(7) + _page(8)  # 512

    assert cache.match_and_insert(a) == 0
    assert cache.match_and_insert(b) == 0
    assert cache.total_tokens == 1024

    # Touch `a` so `b` becomes the LRU entry.
    assert cache.match_prefix(a) == 512

    # Inserting `c` must evict `b` (not `a`).
    assert cache.match_and_insert(c) == 0
    assert cache.total_tokens == 1024
    assert cache.match_prefix(a) == 512
    assert cache.match_prefix(b) == 0
    assert cache.match_prefix(c) == 512

    # Inserting `d` evicts `a` (touched before `c` above).
    assert cache.match_and_insert(d) == 0
    assert cache.total_tokens == 1024
    assert cache.match_prefix(a) == 0
    assert cache.match_prefix(c) == 512
    assert cache.match_prefix(d) == 512


def test_decode_radix_cache_shared_prefix_evicts_cold_leaf_first():
    # Capacity fits 3 pages = 768 tokens: shared system prompt S + 2 user suffixes.
    cache = DecodeRadixCache(page_size=256, capacity_tokens=768)
    sys_p = _page(99)
    u1, u2, u3 = _page(1), _page(2), _page(3)

    assert cache.match_and_insert(sys_p + u1) == 0
    assert cache.match_and_insert(sys_p + u2) == 256
    assert cache.total_tokens == 768

    # Inserting S + u3 hits S (256), locks S during eviction, evicts leaf u1.
    assert cache.match_and_insert(sys_p + u3) == 256
    assert cache.total_tokens == 768

    # S + u1 now hits S (256) only because u1 was evicted; u2 is evicted next.
    assert cache.match_and_insert(sys_p + u1) == 256
    assert cache.total_tokens == 768
    assert cache.match_prefix(sys_p + u3) == 512
    assert cache.match_prefix(sys_p + u2) == 256


def test_decode_radix_cache_non_page_aligned_and_page_size_one():
    cache = DecodeRadixCache(page_size=256, capacity_tokens=1024)
    # Prompt shorter than one page cannot be cached.
    short = [7] * 100
    assert cache.match_and_insert(short) == 0
    assert cache.total_tokens == 0
    assert cache.match_and_insert(short) == 0

    # Prompt of 300 tokens caches only the first 256 tokens (1 full page).
    p300 = _page(5) + [6] * 44
    assert cache.match_and_insert(p300) == 0
    assert cache.total_tokens == 256
    assert cache.match_and_insert(p300) == 256
    assert cache.total_tokens == 256

    # page_size=1 caches exact token lengths.
    cache1 = DecodeRadixCache(page_size=1, capacity_tokens=10)
    assert cache1.match_and_insert([1, 2, 3, 4, 5]) == 0
    assert cache1.match_and_insert([1, 2, 3, 9, 9]) == 3
    assert cache1.total_tokens == 7
    assert cache1.match_and_insert([1, 2, 3, 4, 5]) == 5


def test_decode_radix_cache_prompt_exceeding_capacity_stays_bounded():
    cache = DecodeRadixCache(page_size=256, capacity_tokens=512)
    huge = _page(1) + _page(2) + _page(3) + _page(4)  # 1024 > 512
    assert cache.match_and_insert(huge) == 0
    assert cache.total_tokens == 512
    # The first 512 tokens fit and match on repeat.
    assert cache.match_and_insert(huge) == 512
    assert cache.total_tokens == 512


def test_decode_radix_cache_locking_protects_entries_from_eviction():
    cache = DecodeRadixCache(page_size=256, capacity_tokens=512)
    a = _page(1)
    b = _page(2)
    c = _page(3)
    cache.insert(a)
    cache.insert(b)
    _, node_a = cache._match_node(tuple(a))
    cache.lock(node_a)
    assert cache.protected_tokens == 256
    assert cache.evictable_tokens == 256

    # Inserting c evicts unlocked b, keeping locked a.
    cache.insert(c)
    assert cache.total_tokens == 512
    assert cache.match_prefix(a) == 256
    assert cache.match_prefix(b) == 0
    assert cache.match_prefix(c) == 256

    cache.unlock(node_a)
    assert cache.protected_tokens == 0
    assert cache.evictable_tokens == 512


# ---------------------------------------------------------------------------
# 2. Wave planning & transfer scheduling with decode_prefix_len
# ---------------------------------------------------------------------------


def test_waves_from_chunks_decode_prefix_partial_full_and_non_aligned():
    chunks = [
        PrefillChunk(t=0.1, extend_end=256),  # prefill early-send cached prefix
        PrefillChunk(t=0.2, extend_end=768),
        PrefillChunk(t=0.3, extend_end=1280),
        PrefillChunk(t=0.4, extend_end=1536),
    ]
    opts = _options(page_size=256, bytes_per_token=10.0)

    # Cold decode (decode_prefix_len=0): all 4 waves, 1536 tokens.
    cold = waves_from_chunks(
        chunks, req_id="r", created_time=0.0, input_length=1536, options=opts
    )
    assert [w.tokens for w in cold] == [256, 512, 512, 256]
    assert sum(w.nbytes for w in cold) == 15360

    # Partial hit (256 tokens): skips the prefill early-send wave [0, 256).
    hit_256 = waves_from_chunks(
        chunks,
        req_id="r",
        created_time=0.0,
        input_length=1536,
        options=opts,
        decode_prefix_len=256,
    )
    assert [w.tokens for w in hit_256] == [512, 512, 256]
    assert [w.emit for w in hit_256] == [0.2, 0.3, 0.4]
    assert sum(w.nbytes for w in hit_256) == 12800

    # Partial hit spanning multiple chunks (1024 tokens): skips chunks <= 1024.
    hit_1024 = waves_from_chunks(
        chunks,
        req_id="r",
        created_time=0.0,
        input_length=1536,
        options=opts,
        decode_prefix_len=1024,
    )
    assert [w.tokens for w in hit_1024] == [256, 256]
    assert [w.emit for w in hit_1024] == [0.3, 0.4]
    assert sum(w.nbytes for w in hit_1024) == 5120

    # Non-page-aligned decode_prefix_len (300) floors to 256 page boundary.
    hit_300 = waves_from_chunks(
        chunks,
        req_id="r",
        created_time=0.0,
        input_length=1536,
        options=opts,
        decode_prefix_len=300,
    )
    assert hit_300 == hit_256

    # Full prefix hit: 0 waves!
    full_hit = waves_from_chunks(
        chunks,
        req_id="r",
        created_time=0.0,
        input_length=1536,
        options=opts,
        decode_prefix_len=1536,
    )
    assert full_hit == []

    # Non-chunked mode with partial and full hit.
    no_chunk = _options(page_size=256, bytes_per_token=10.0, chunked_prefill=False)
    nc_partial = waves_from_chunks(
        chunks,
        req_id="r",
        created_time=0.0,
        input_length=1536,
        options=no_chunk,
        decode_prefix_len=512,
    )
    assert [(w.emit, w.tokens, w.nbytes) for w in nc_partial] == [(0.4, 1024, 10240)]
    assert (
        waves_from_chunks(
            chunks,
            req_id="r",
            created_time=0.0,
            input_length=1536,
            options=no_chunk,
            decode_prefix_len=1536,
        )
        == []
    )

    # Non-page-aligned prompt (600 tokens) with 512-token hit sends remaining 88 tokens (1 page).
    tail = waves_from_chunks(
        [PrefillChunk(t=0.1, extend_end=512), PrefillChunk(t=0.2, extend_end=600)],
        req_id="r",
        created_time=0.0,
        input_length=600,
        options=opts,
        decode_prefix_len=512,
    )
    assert [(w.emit, w.tokens, w.nbytes) for w in tail] == [(0.2, 88, 2560)]

    with pytest.raises(ValueError, match="decode_prefix_len"):
        waves_from_chunks(
            chunks,
            req_id="r",
            created_time=0.0,
            input_length=1536,
            options=opts,
            decode_prefix_len=-1,
        )


def test_plan_kv_transfers_full_partial_and_miss_with_zero_wave_stats():
    routes = {"miss": (0, 0), "partial": (0, 0), "full": (0, 0)}
    prefill_stats = {
        "miss": _make_prefill_stat(
            "miss",
            created_time=0.0,
            input_length=768,
            chunks=[{"t": 0.01, "extend_end": 512}, {"t": 0.02, "extend_end": 768}],
        ),
        "partial": _make_prefill_stat(
            "partial",
            created_time=0.10,
            input_length=768,
            chunks=[{"t": 0.11, "extend_end": 512}, {"t": 0.12, "extend_end": 768}],
        ),
        "full": _make_prefill_stat(
            "full",
            created_time=0.20,
            input_length=768,
            chunks=[{"t": 0.21, "extend_end": 512}, {"t": 0.22, "extend_end": 768}],
        ),
    }
    cfg = {"alpha_us": 100.0, "bandwidth_gbps": 1.0, "bootstrap_alpha_s": 0.0}
    plan = plan_kv_transfers(
        prefill_stats,
        routes,
        [LAYOUT_256],
        cfg,
        rooms={"miss": 0, "partial": 1, "full": 2},
        decode_prefix_lens={"miss": 0, "partial": 512, "full": 768},
    )

    assert set(plan.transfers) == {"miss", "partial", "full"}

    # Cold miss: 2 waves [512, 256], 768_000 bytes.
    t_miss = plan.transfers["miss"]
    assert t_miss.wave_tokens == [512, 256]
    assert t_miss.nbytes == 768_000
    assert t_miss.decode_hit_tokens == 0
    assert t_miss.service_s == pytest.approx(
        0.0001 + 512_000 / 1e9 + 0.0001 + 256_000 / 1e9
    )
    assert t_miss.visible_s == pytest.approx(0.0001 + 256_000 / 1e9)

    # Partial hit (512): 1 wave [256], 256_000 bytes, send_s reduced.
    t_partial = plan.transfers["partial"]
    assert t_partial.wave_tokens == [256]
    assert t_partial.nbytes == 256_000
    assert t_partial.decode_hit_tokens == 512
    assert t_partial.send_s < t_miss.send_s
    assert t_partial.as_stats()["kv_xfer_decode_hit_tokens"] == 512
    assert t_partial.as_stats()["kv_xfer_bytes"] == 256_000

    # Full hit (768): 0 waves, 0 bytes, 0 send_s, 0 visible_s.
    t_full = plan.transfers["full"]
    assert t_full.wave_tokens == []
    assert t_full.nbytes == 0
    assert t_full.decode_hit_tokens == 768
    assert t_full.service_s == 0.0
    assert t_full.excursion_s == 0.0
    assert t_full.send_s == 0.0
    assert t_full.visible_s == 0.0
    assert t_full.as_stats() == {
        "kv_xfer_visible_s": 0.0,
        "kv_xfer_n_waves": 0,
        "kv_xfer_service_s": 0.0,
        "kv_xfer_excursion_s": 0.0,
        "kv_xfer_send_s": 0.0,
        "kv_xfer_wave_tokens": [],
        "kv_xfer_bytes": 0,
        "kv_xfer_decode_hit_tokens": 768,
    }


def test_full_prefix_hit_does_not_contend_on_transfer_queue():
    # Even with all full-hit requests, schedule produces zero-cost entries and 0 queues.
    routes = {"r0": (0, 0), "r1": (0, 0)}
    prefill_stats = {
        "r0": _make_prefill_stat(
            "r0",
            created_time=0.0,
            input_length=512,
            chunks=[{"t": 0.01, "extend_end": 512}],
        ),
        "r1": _make_prefill_stat(
            "r1",
            created_time=0.0,
            input_length=512,
            chunks=[{"t": 0.01, "extend_end": 512}],
        ),
    }
    plan = plan_kv_transfers(
        prefill_stats,
        routes,
        [LAYOUT_256],
        {"alpha_us": 100.0, "bandwidth_gbps": 1.0},
        rooms={"r0": 0, "r1": 1},
        decode_prefix_lens={"r0": 512, "r1": 512},
    )
    assert plan.num_queues == 0
    assert all(t.visible_s == 0.0 and t.nbytes == 0 for t in plan.transfers.values())

    # Direct schedule_transfers also handles zero-wave full-hit RequestWaves cleanly.
    class _Fixed:
        def est_service_dur(self, nbytes: int) -> float:
            return 1.0

        def est_excursion(self, nbytes: int, req_id: str, wave_index: int) -> float:
            return 0.0

    scheduled = schedule_transfers(
        {
            "q0": [
                RequestWaves("full", [], prefill_end=0.5, decode_hit_tokens=512),
                RequestWaves("miss", [Wave("miss", 0, 0.5, 256, 256)], prefill_end=0.5),
            ]
        },
        _Fixed(),
        max_inflight_waves=1,
    )
    assert scheduled["full"].visible_s == 0.0
    assert scheduled["full"].nbytes == 0
    assert scheduled["full"].decode_hit_tokens == 512
    # The full-hit request did not occupy the single queue slot.
    assert scheduled["miss"].first_start == 0.5
    assert scheduled["miss"].last_done == 1.5


# ---------------------------------------------------------------------------
# 3. Gating in compat.py and PDDisaggBenchmarkRunner
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("as_dict", [False, True])
def test_compat_gating_preserves_backend_only_when_decode_radix_enabled(
    monkeypatch, as_dict
):
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")

    # Disabled (default): decode forces fake backend.
    disabled = {
        "disaggregation_mode": "decode",
        "disaggregation_transfer_backend": "mooncake",
        "disaggregation_decode_enable_radix_cache": False,
        **SIMULATOR_SERVER_ARG_OVERRIDES,
    }
    target_disabled = dict(disabled) if as_dict else SimpleNamespace(**disabled)
    apply_simulator_server_args(target_disabled)
    backend_disabled = (
        target_disabled["disaggregation_transfer_backend"]
        if as_dict
        else target_disabled.disaggregation_transfer_backend
    )
    assert backend_disabled == "fake"

    # Enabled: decode preserves production transfer backend (e.g. mooncake).
    enabled = {
        "disaggregation_mode": "decode",
        "disaggregation_transfer_backend": "mooncake",
        "disaggregation_decode_enable_radix_cache": True,
        **SIMULATOR_SERVER_ARG_OVERRIDES,
    }
    target_enabled = dict(enabled) if as_dict else SimpleNamespace(**enabled)
    apply_simulator_server_args(target_enabled)
    backend_enabled = (
        target_enabled["disaggregation_transfer_backend"]
        if as_dict
        else target_enabled.disaggregation_transfer_backend
    )
    assert backend_enabled == "mooncake"

    # BLOCKING supports normal PD workers, but not the two-pass cache model.
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    target_blocking = dict(disabled) if as_dict else SimpleNamespace(**disabled)
    apply_simulator_server_args(target_blocking)
    assert (
        target_blocking["disaggregation_transfer_backend"]
        if as_dict
        else target_blocking.disaggregation_transfer_backend
    ) == "fake"
    target_blocking = dict(enabled) if as_dict else SimpleNamespace(**enabled)
    with pytest.raises(
        ValueError, match="Decode radix cache simulation requires OFFLINE"
    ):
        apply_simulator_server_args(target_blocking)


def test_real_server_args_decode_radix_cache_resolution(monkeypatch):
    from msgspec.structs import asdict
    from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
    from sglang.srt.server_args import ServerArgs
    from sglang_simulator.compat import resolved_server_arg

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    model_dir = str(Path(__file__).parent / "assets" / "qwen3-8b")

    for enable in (False, True):
        sa = ServerArgs(
            model_path=model_dir,
            load_format="dummy",
            device="cpu",
            skip_tokenizer_init=True,
            disaggregation_mode="decode",
            disaggregation_transfer_backend="mooncake",
            disaggregation_decode_enable_radix_cache=enable,
        )
        fields = asdict(sa)
        apply_simulator_server_args(fields)
        sim_sa = ServerArgs(**fields)
        handle_pd_disaggregation(sim_sa)
        if enable:
            assert sim_sa.disaggregation_transfer_backend == "mooncake"
            assert resolved_server_arg(sim_sa, "disable_radix_cache") is False
        else:
            assert sim_sa.disaggregation_transfer_backend == "fake"
            assert resolved_server_arg(sim_sa, "disable_radix_cache") is True


def test_pd_runner_rejects_decode_hicache_with_radix_cache(monkeypatch):
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    pd_bench_runner = _import_pd_bench_runner(monkeypatch)

    factory = Mock(side_effect=AssertionError("must fail before starting engines"))
    monkeypatch.setattr(pd_bench_runner, "SGLangBenchmarkRunner", factory)
    prefill = SimpleNamespace(disaggregation_mode="prefill")
    decode = SimpleNamespace(
        disaggregation_mode="decode",
        disaggregation_decode_enable_radix_cache=True,
        enable_hierarchical_cache=True,
    )
    with pytest.raises(ValueError, match="Decode-side HiCache"):
        pd_bench_runner.PDDisaggBenchmarkRunner(
            [prefill], [decode], router=SimpleNamespace(end_times={})
        )
    factory.assert_not_called()


# ---------------------------------------------------------------------------
# 4. End-to-end PDDisaggBenchmarkRunner contracts (mocked engines, pure CPU)
# ---------------------------------------------------------------------------


def test_disabled_gating_produces_bit_identical_baseline(monkeypatch):
    reqs = [
        GenericRequest(
            token_ids=_page(10) + _page(20) + _page(30),
            input_length=768,
            output_length=2,
            custom_params={"created_time": 0.0},
            extra_args={"rid": "r0", "bootstrap_room": 0},
        ),
        GenericRequest(
            token_ids=_page(10) + _page(20) + _page(30),
            input_length=768,
            output_length=2,
            custom_params={"created_time": 0.1},
            extra_args={"rid": "r1", "bootstrap_room": 1},
        ),
    ]
    dataset = SimpleDataset(reqs=reqs)

    runner = _make_mock_pd_runner(
        monkeypatch, enable_decode_radix_cache=False, capacity_tokens=4096
    )
    assert runner.decode_radix_caches == [None]
    runner.router = SimpleNamespace(
        end_times={}, assign=lambda reqs, np, nd, et: [(0, 0)] * len(reqs)
    )
    metrics = runner.benchmark(BenchmarkConfig(ignore_request_timestamp=False), dataset)
    stats = {s["rid"]: s for s in runner.get_request_stats()}

    assert metrics["kv_xfer_decode_hit_tokens"] == 0
    assert metrics["kv_xfer_decode_hit_ratio"] == 0.0
    # Both identical requests transfer the entire prompt identically when disabled.
    for rid in ("r0", "r1"):
        assert stats[rid]["kv_xfer_decode_hit_tokens"] == 0
        assert stats[rid]["kv_xfer_n_waves"] == 2
        assert stats[rid]["kv_xfer_wave_tokens"] == [512, 256]
        assert stats[rid]["kv_xfer_bytes"] == 768_000
    # Compare against plan_kv_transfers with decode_prefix_lens=None (bit-identical).
    baseline_plan = plan_kv_transfers(
        runner.prefill_stats,
        runner.routes,
        [LAYOUT_256],
        {"alpha_us": 100.0, "bandwidth_gbps": 1.0, "bootstrap_alpha_s": 0.0},
        rooms={"r0": 0, "r1": 1},
    )
    assert runner.transfers == baseline_plan.transfers
    assert stats["r1"]["kv_xfer_send_s"] == pytest.approx(stats["r0"]["kv_xfer_send_s"])
    assert stats["r1"]["kv_xfer_visible_s"] == pytest.approx(
        stats["r0"]["kv_xfer_visible_s"]
    )
    assert stats["r1"]["gen_token_latencies"] == pytest.approx(
        stats["r0"]["gen_token_latencies"]
    )


def test_pd_runner_miss_partial_full_hit_and_ttft_reduction(monkeypatch):
    # Use chunked_prefill_size=768 (1 wave per request) so partial hits directly
    # reduce visible KV wait and TTFT as well as total send time and bytes.
    layout_single_wave = {
        "page_size": 256,
        "bytes_per_token": 1000.0,
        "chunked_prefill_size": 768,
    }
    reqs = [
        # Cold miss: 768 tokens.
        GenericRequest(
            token_ids=_page(1) + _page(2) + _page(3),
            input_length=768,
            output_length=2,
            custom_params={"created_time": 0.0},
            extra_args={"rid": "miss"},
        ),
        # Partial hit: shares first 512 tokens [1, 2], only 256 new tokens.
        GenericRequest(
            token_ids=_page(1) + _page(2) + _page(4),
            input_length=768,
            output_length=2,
            custom_params={"created_time": 0.1},
            extra_args={"rid": "partial"},
        ),
        # Full hit: identical to `partial` (768 tokens).
        GenericRequest(
            token_ids=_page(1) + _page(2) + _page(4),
            input_length=768,
            output_length=2,
            custom_params={"created_time": 0.2},
            extra_args={"rid": "full"},
        ),
    ]
    dataset = SimpleDataset(reqs=reqs)

    runner_off = _make_mock_pd_runner(
        monkeypatch,
        enable_decode_radix_cache=False,
        capacity_tokens=2048,
        layout=layout_single_wave,
    )
    runner_off.router = SimpleNamespace(
        end_times={}, assign=lambda rs, np, nd, et: [(0, 0)] * len(rs)
    )
    metrics_off = runner_off.benchmark(
        BenchmarkConfig(ignore_request_timestamp=False), dataset
    )
    stats_off = {s["rid"]: s for s in runner_off.get_request_stats()}

    runner_on = _make_mock_pd_runner(
        monkeypatch,
        enable_decode_radix_cache=True,
        capacity_tokens=2048,
        layout=layout_single_wave,
    )
    runner_on.router = SimpleNamespace(
        end_times={}, assign=lambda rs, np, nd, et: [(0, 0)] * len(rs)
    )
    metrics_on = runner_on.benchmark(
        BenchmarkConfig(ignore_request_timestamp=False), dataset
    )
    stats_on = {s["rid"]: s for s in runner_on.get_request_stats()}

    # Cold miss matches disabled baseline exactly.
    assert stats_on["miss"]["kv_xfer_decode_hit_tokens"] == 0
    assert stats_on["miss"]["kv_xfer_bytes"] == 768_000
    assert stats_on["miss"]["kv_xfer_n_waves"] == 1
    assert (
        stats_on["miss"]["kv_xfer_visible_s"] == stats_off["miss"]["kv_xfer_visible_s"]
    )

    # Partial hit transfers 256 instead of 768 tokens, reducing bytes, wait, and TTFT.
    assert stats_on["partial"]["kv_xfer_decode_hit_tokens"] == 512
    assert stats_on["partial"]["kv_xfer_bytes"] == 256_000
    assert stats_on["partial"]["kv_xfer_n_waves"] == 1
    assert stats_on["partial"]["kv_xfer_wave_tokens"] == [256]
    assert (
        stats_on["partial"]["kv_xfer_visible_s"]
        < stats_off["partial"]["kv_xfer_visible_s"]
    )
    assert (
        stats_on["partial"]["gen_token_latencies"][0]
        < stats_off["partial"]["gen_token_latencies"][0]
    )

    # Full hit emits 0 waves, 0 bytes, 0 visible wait, 0 decode first-token wait.
    assert stats_on["full"]["kv_xfer_decode_hit_tokens"] == 768
    assert stats_on["full"]["kv_xfer_n_waves"] == 0
    assert stats_on["full"]["kv_xfer_wave_tokens"] == []
    assert stats_on["full"]["kv_xfer_bytes"] == 0
    assert stats_on["full"]["kv_xfer_send_s"] == 0.0
    assert stats_on["full"]["kv_xfer_visible_s"] == 0.0
    assert stats_on["full"]["decode_first_token_wait"] == 0.0
    assert (
        stats_on["full"]["gen_token_latencies"][0]
        < stats_on["partial"]["gen_token_latencies"][0]
    )

    # Summary metrics reflect total decode hits and lower mean TTFT.
    assert metrics_on["kv_xfer_decode_hit_tokens"] == 512 + 768
    assert metrics_on["kv_xfer_decode_hit_ratio"] == pytest.approx(
        (512 + 768) / (3 * 768)
    )
    assert metrics_on["mean_ttft_ms"] < metrics_off["mean_ttft_ms"]


def test_pd_runner_capacity_eviction_and_flush_cache(monkeypatch):
    # Decode capacity = 1024 tokens (4 pages of 256): fits 2 prompts of 512 tokens.
    a = _page(1) + _page(2)
    b = _page(3) + _page(4)
    c = _page(5) + _page(6)
    reqs = [
        GenericRequest(
            token_ids=a,
            input_length=512,
            output_length=2,
            custom_params={"created_time": 0.0},
            extra_args={"rid": "r0"},
        ),
        GenericRequest(
            token_ids=b,
            input_length=512,
            output_length=2,
            custom_params={"created_time": 0.1},
            extra_args={"rid": "r1"},
        ),
        GenericRequest(
            token_ids=c,
            input_length=512,
            output_length=2,
            custom_params={"created_time": 0.2},
            extra_args={"rid": "r2"},
        ),
        # `a` was evicted by `c`, so repeating `a` must miss and transfer all 512 tokens.
        GenericRequest(
            token_ids=a,
            input_length=512,
            output_length=2,
            custom_params={"created_time": 0.3},
            extra_args={"rid": "r3"},
        ),
        # `c` is still resident (`b` was evicted by `r3`), so repeating `c` is a full hit.
        GenericRequest(
            token_ids=c,
            input_length=512,
            output_length=2,
            custom_params={"created_time": 0.4},
            extra_args={"rid": "r4"},
        ),
    ]
    runner = _make_mock_pd_runner(
        monkeypatch, enable_decode_radix_cache=True, capacity_tokens=1024
    )
    runner.router = SimpleNamespace(
        end_times={}, assign=lambda rs, np, nd, et: [(0, 0)] * len(rs)
    )
    runner.benchmark(
        BenchmarkConfig(ignore_request_timestamp=False), SimpleDataset(reqs=reqs)
    )
    stats = {s["rid"]: s for s in runner.get_request_stats()}

    assert stats["r0"]["kv_xfer_decode_hit_tokens"] == 0
    assert stats["r1"]["kv_xfer_decode_hit_tokens"] == 0
    assert stats["r2"]["kv_xfer_decode_hit_tokens"] == 0
    assert stats["r3"]["kv_xfer_decode_hit_tokens"] == 0
    assert stats["r3"]["kv_xfer_bytes"] == 512_000
    assert stats["r3"]["kv_xfer_n_waves"] == 1
    assert stats["r3"]["kv_xfer_visible_s"] > 0

    assert stats["r4"]["kv_xfer_decode_hit_tokens"] == 512
    assert stats["r4"]["kv_xfer_bytes"] == 0
    assert stats["r4"]["kv_xfer_n_waves"] == 0
    assert stats["r4"]["kv_xfer_visible_s"] == 0.0

    # Flushing the cache resets decode state so `c` misses on a subsequent run.
    runner.flush_cache()
    assert runner.decode_radix_caches[0].total_tokens == 0
    runner.benchmark(
        BenchmarkConfig(ignore_request_timestamp=False),
        SimpleDataset(
            reqs=[
                GenericRequest(
                    token_ids=c,
                    input_length=512,
                    output_length=2,
                    custom_params={"created_time": 0.0},
                    extra_args={"rid": "after-flush"},
                )
            ]
        ),
    )
    after = runner.get_request_stats()[0]
    assert after["kv_xfer_decode_hit_tokens"] == 0
    assert after["kv_xfer_bytes"] == 512_000


def test_pd_runner_multiturn_and_shared_system_prompt_sessions(monkeypatch):
    sys_prompt = _page(100)
    t1 = sys_prompt + _page(101)  # 512
    t2 = t1 + _page(102)  # 768
    t3 = t2 + _page(103)  # 1024
    # A second user session sharing the same system prompt.
    s2_t1 = sys_prompt + _page(201)  # 512
    s2_t2 = s2_t1 + _page(202)  # 768

    reqs = [
        GenericRequest(
            token_ids=t1,
            input_length=len(t1),
            output_length=2,
            custom_params={"created_time": 0.0},
            extra_args={"rid": "s1-t1"},
        ),
        GenericRequest(
            token_ids=s2_t1,
            input_length=len(s2_t1),
            output_length=2,
            custom_params={"created_time": 0.1},
            extra_args={"rid": "s2-t1"},
        ),
        GenericRequest(
            token_ids=t2,
            input_length=len(t2),
            output_length=2,
            custom_params={"created_time": 0.2},
            extra_args={"rid": "s1-t2"},
        ),
        GenericRequest(
            token_ids=s2_t2,
            input_length=len(s2_t2),
            output_length=2,
            custom_params={"created_time": 0.3},
            extra_args={"rid": "s2-t2"},
        ),
        GenericRequest(
            token_ids=t3,
            input_length=len(t3),
            output_length=2,
            custom_params={"created_time": 0.4},
            extra_args={"rid": "s1-t3"},
        ),
        GenericRequest(
            token_ids=t3,
            input_length=len(t3),
            output_length=2,
            custom_params={"created_time": 0.5},
            extra_args={"rid": "s1-t3-repeat"},
        ),
    ]
    runner = _make_mock_pd_runner(
        monkeypatch, enable_decode_radix_cache=True, capacity_tokens=4096
    )
    runner.router = SimpleNamespace(
        end_times={}, assign=lambda rs, np, nd, et: [(0, 0)] * len(rs)
    )
    runner.benchmark(
        BenchmarkConfig(ignore_request_timestamp=False), SimpleDataset(reqs=reqs)
    )
    stats = {s["rid"]: s for s in runner.get_request_stats()}

    assert stats["s1-t1"]["kv_xfer_decode_hit_tokens"] == 0
    assert stats["s1-t1"]["kv_xfer_wave_tokens"] == [512]
    # Session 2 hits the shared system prompt (256) and transfers only its 256-token user suffix.
    assert stats["s2-t1"]["kv_xfer_decode_hit_tokens"] == 256
    assert stats["s2-t1"]["kv_xfer_wave_tokens"] == [256]
    # Session 1 turn 2 hits all 512 tokens from turn 1 and transfers only the new 256-token turn.
    assert stats["s1-t2"]["kv_xfer_decode_hit_tokens"] == 512
    assert stats["s1-t2"]["kv_xfer_wave_tokens"] == [256]
    # Session 2 turn 2 hits all 512 tokens from session 2 turn 1.
    assert stats["s2-t2"]["kv_xfer_decode_hit_tokens"] == 512
    assert stats["s2-t2"]["kv_xfer_wave_tokens"] == [256]
    # Session 1 turn 3 hits 768 tokens and transfers only 256 tokens.
    assert stats["s1-t3"]["kv_xfer_decode_hit_tokens"] == 768
    assert stats["s1-t3"]["kv_xfer_wave_tokens"] == [256]
    # Exact repeat of session 1 turn 3 is a 1024-token full hit -> 0 waves, 0 bytes, 0 wait.
    assert stats["s1-t3-repeat"]["kv_xfer_decode_hit_tokens"] == 1024
    assert stats["s1-t3-repeat"]["kv_xfer_n_waves"] == 0
    assert stats["s1-t3-repeat"]["kv_xfer_bytes"] == 0
    assert stats["s1-t3-repeat"]["kv_xfer_visible_s"] == 0.0


def test_pd_runner_non_page_aligned_prompt_lengths(monkeypatch):
    # Prompt length 600 = 2 full pages (512) + 88 trailing tokens.
    prompt_600 = _page(11) + _page(12) + [13] * 88
    reqs = [
        GenericRequest(
            token_ids=prompt_600,
            input_length=600,
            output_length=2,
            custom_params={"created_time": 0.0},
            extra_args={"rid": "first"},
        ),
        GenericRequest(
            token_ids=prompt_600,
            input_length=600,
            output_length=2,
            custom_params={"created_time": 0.1},
            extra_args={"rid": "second"},
        ),
    ]
    runner = _make_mock_pd_runner(
        monkeypatch, enable_decode_radix_cache=True, capacity_tokens=2048
    )
    runner.router = SimpleNamespace(
        end_times={}, assign=lambda rs, np, nd, et: [(0, 0)] * len(rs)
    )
    runner.benchmark(
        BenchmarkConfig(ignore_request_timestamp=False), SimpleDataset(reqs=reqs)
    )
    stats = {s["rid"]: s for s in runner.get_request_stats()}

    # Cold: wave 0 = 512 tokens (2 pages), wave 1 = 88 tokens (1 full page) -> 3 pages = 768_000 bytes.
    assert stats["first"]["kv_xfer_decode_hit_tokens"] == 0
    assert stats["first"]["kv_xfer_wave_tokens"] == [512, 88]
    assert stats["first"]["kv_xfer_bytes"] == 768_000

    # Warm: first 512 tokens hit on decode; only the 88-token partial page (256_000 bytes) transfers.
    assert stats["second"]["kv_xfer_decode_hit_tokens"] == 512
    assert stats["second"]["kv_xfer_n_waves"] == 1
    assert stats["second"]["kv_xfer_wave_tokens"] == [88]
    assert stats["second"]["kv_xfer_bytes"] == 256_000
    assert stats["second"]["kv_xfer_send_s"] < stats["first"]["kv_xfer_send_s"]


def test_compute_decode_prefix_hits_isolates_instances_and_orders_by_arrival():
    caches = [
        DecodeRadixCache(page_size=256, capacity_tokens=1024),
        DecodeRadixCache(page_size=256, capacity_tokens=1024),
    ]
    tokens = _page(1) + _page(2)
    # Put `late` before `early` in input order to verify sorting by prefill_end.
    requests = [("late", tokens), ("early", tokens), ("other-decode", tokens)]
    prefill_stats = {
        "early": {"created_time": 0.0, "last_event_time": 0.05, "input_length": 512},
        "late": {"created_time": 0.1, "last_event_time": 0.15, "input_length": 512},
        "other-decode": {
            "created_time": 0.2,
            "last_event_time": 0.25,
            "input_length": 512,
        },
    }
    routes = {"early": (0, 0), "late": (0, 0), "other-decode": (0, 1)}
    hits = compute_decode_prefix_hits(requests, prefill_stats, routes, caches)
    assert hits == {"early": 0, "late": 512, "other-decode": 0}


def test_pd_runner_prompt_tokenization_and_empty_kv_transfer_config(monkeypatch):
    class _FakeTokenizer:
        def encode(self, text: str) -> list[int]:
            tokens = []
            for ch in text:
                tokens.extend([ord(ch)] * 256)
            return tokens

    reqs = [
        GenericRequest(
            prompt="AB",
            output_length=2,
            custom_params={"created_time": 0.0},
            extra_args={"rid": "p0"},
        ),
        GenericRequest(
            prompt="AC",
            output_length=2,
            custom_params={"created_time": 0.1},
            extra_args={"rid": "p1"},
        ),
    ]
    runner = _make_mock_pd_runner(
        monkeypatch,
        enable_decode_radix_cache=True,
        capacity_tokens=2048,
        kv_transfer_config={},
        tokenizer=_FakeTokenizer(),
    )
    runner.router = SimpleNamespace(
        end_times={}, assign=lambda rs, np, nd, et: [(0, 0)] * len(rs)
    )
    metrics = runner.benchmark(
        BenchmarkConfig(ignore_request_timestamp=False), SimpleDataset(reqs=reqs)
    )
    stats = {s["rid"]: s for s in runner.get_request_stats()}
    assert stats["p0"]["kv_xfer_decode_hit_tokens"] == 0
    assert stats["p1"]["kv_xfer_decode_hit_tokens"] == 256
    assert metrics["kv_xfer_decode_hit_tokens"] == 256
    assert metrics["kv_xfer_decode_hit_ratio"] == pytest.approx(256 / 1024)
