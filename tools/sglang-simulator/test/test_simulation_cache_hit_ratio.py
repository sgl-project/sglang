import json
from collections import deque
from queue import Queue
from types import SimpleNamespace

import pytest
from sglang_simulator.dataset import GenericRequest, SimpleDataset
from sglang_simulator.simulation.benchmark import BenchmarkConfig
from sglang_simulator.simulation.manager import ConfigManager, StateManager
from sglang_simulator.simulation.sglang import cache_controller
from sglang_simulator.simulation.sglang.hicache_storage import MockHiCacheStorage
from test_simulation_sglang_serving import (
    ASSETS,
    EXAMPLES,
    REPLAY_CONFIG,
    SGLANG_ROOT,
    assert_decode_metrics,
)


def test_storage_requires_a_common_hybrid_prefix(tmp_path, monkeypatch):
    """Trailing states at different boundaries cannot restore the same prefix."""
    from sglang.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransfer,
    )

    monkeypatch.setenv(
        "SGLANG_SIMULATOR_HICACHE_STORAGE_KEYS_PATH", str(tmp_path / "keys")
    )
    storage = MockHiCacheStorage()
    keys = ["a", "b", "c"]
    for key in keys:
        storage.set(key)
    pools = [
        PoolTransfer(name=name, keys=["c"], hit_policy=PoolHitPolicy.TRAILING_PAGES)
        for name in (PoolName.SWA, PoolName.DEEPSEEK_V4_C4_STATE)
    ]
    storage.set("b.swa")
    storage.set("c.deepseek_v4_c4_state")
    assert storage.batch_exists_v2(keys, pools).kv_hit_pages == 0

    # The last page is still missing SWA, but page two is now restorable.
    storage.set("b.deepseek_v4_c4_state")
    assert storage.batch_exists_v2(keys, pools).kv_hit_pages == 2

    # A compressed block at page four cannot bridge a missing first block.
    storage.set("d")
    storage.set("d.deepseek_v4_c128")
    blocks = PoolTransfer(
        name=PoolName.DEEPSEEK_V4_C128,
        hit_policy=PoolHitPolicy.BLOCK_GROUPS,
        block_pages=2,
        keys=["b", "d"],
    )
    assert storage.batch_exists_v2([*keys, "d"], [blocks]).kv_hit_pages == 0
    storage.set("b.deepseek_v4_c128")
    result = storage.batch_exists_v2([*keys, "d"], [blocks])
    assert result.restorable_prefix_pages == [2, 4]


def test_cancelled_prefetch_releases_disk_bandwidth(monkeypatch):
    """Cancelling a read frees the disk for the next request on the same tick."""
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    platform = SimpleNamespace(disk_read_bandwidth=1)
    monkeypatch.setattr(ConfigManager, "get_platform_config", lambda: platform)
    monkeypatch.setattr(StateManager, "_pending_transfer_completions", {})
    monkeypatch.setattr(StateManager, "_global_clock", 0.0)
    controller = SimpleNamespace(
        enable_storage=True,
        prefetch_completion_sync_groups=[],
        prefetch_queue=Queue(),
        prefetch_buffer=Queue(),
        sim_prefetch_buffer=deque(),
        storage_host_pool=SimpleNamespace(size_per_token=1, page_size=1),
    )
    completed = []
    monkeypatch.setattr(
        cache_controller, "_complete_prefetch", lambda _, op: completed.append(op.id)
    )
    cancelled = set()
    for i in range(2):
        controller.prefetch_buffer.put(
            SimpleNamespace(
                id=i, hash_value=["page"], is_terminated=lambda i=i: i in cancelled
            )
        )
    poll = cache_controller._handle_prefetch_operation
    poll(controller)
    assert StateManager.next_pending_transfer_completion(0) == 1
    StateManager.set_global_clock(0.25)
    cancelled.add(0)
    poll(controller)
    assert StateManager.next_pending_transfer_completion(0.25) == 1.25
    StateManager.set_global_clock(1.25)
    poll(controller)
    assert completed == [0, 1]
    assert StateManager.next_pending_transfer_completion(0) is None


def test_repeated_sharegpt_cache_hits(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SGLANG_ROOT))
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(REPLAY_CONFIG))
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    from benchmark.simulator.bench_runner import SGLangBenchmarkRunner
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    conversations = json.loads(
        (EXAMPLES / "workloads/sharegpt-example.json").read_text()
    )
    dataset = SimpleDataset(
        reqs=[
            GenericRequest(prompt=row["conversations"][0]["value"], output_length=4)
            for row in conversations
        ]
    )
    runner = SGLangBenchmarkRunner(
        ServerArgs(
            model_path=str(ASSETS / "qwen3-8b"),
            tokenizer_path=str(EXAMPLES / "assets/tokenizer"),
            port=get_free_port_below_ephemeral(),
            device="cpu",
            load_format="dummy",
            page_size=1,
            max_total_tokens=8192,
            max_running_requests=8,
            disable_overlap_schedule=True,
        ),
        output_dir=str(tmp_path / "output"),
    )
    config = BenchmarkConfig()
    try:
        first_metrics = runner.benchmark(config, dataset)
        second_metrics = runner.benchmark(config, dataset)
        requests = runner.get_request_stats()
    finally:
        runner.shutdown()

    assert_decode_metrics(first_metrics)
    assert_decode_metrics(second_metrics)
    assert second_metrics["total_input"] == 24
    assert second_metrics["total_new_input"] == 3
    assert second_metrics["prefix_cache_reused_ratio"] == pytest.approx(0.875)
    assert second_metrics["kv_cache_device_hit_ratio"] == pytest.approx(0.875)
    assert second_metrics["kv_cache_host_hit_ratio"] == 0
    assert second_metrics["kv_cache_storage_hit_ratio"] == 0

    assert len(requests) == 3
    assert all(request["input_length"] == 8 for request in requests)
    assert all(request["final_device_hit_len"] == 7 for request in requests)
