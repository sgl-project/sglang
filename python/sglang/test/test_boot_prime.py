"""Unit tests for the boot-prime driver (CPU only, no GPU / no real storage)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.boot_prime import (
    BootPrimeConfig,
    BootPrimeDriver,
    load_candidates,
)

PAGE_SIZE = 4


def _hex_hash(index: int) -> str:
    return f"{index:064x}"


def _write_candidates(tmp_path, payload) -> str:
    path = tmp_path / "candidates.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


class FakeHostPool:
    """Bump allocator that records allocations and frees."""

    def __init__(self, page_size: int = PAGE_SIZE, capacity_pages: int = 4096) -> None:
        self.page_size = page_size
        self.capacity = capacity_pages * page_size
        self.next_slot = 0
        self.alloc_sizes: list[int] = []
        self.freed_lengths: list[int] = []

    def alloc(self, need_size: int):
        if self.next_slot + need_size > self.capacity:
            return None
        indices = torch.arange(
            self.next_slot, self.next_slot + need_size, dtype=torch.int64
        )
        self.next_slot += need_size
        self.alloc_sizes.append(need_size)
        return indices

    def free(self, indices) -> int:
        self.freed_lengths.append(int(indices.numel()))
        return int(indices.numel())


class FakeTreeCore:
    def __init__(self, prefix_len: int = 0, dropped: bool = False) -> None:
        self.is_eagle = False
        self.prefix_len = prefix_len
        self.dropped = dropped
        self.insert_calls: list[SimpleNamespace] = []

    def root_node_handle(self):
        return 0

    def insert_host(self, node_id, key, host_value, hashes):
        self.insert_calls.append(
            SimpleNamespace(
                node_id=node_id,
                key=key,
                host_value=host_value.clone(),
                hashes=list(hashes),
            )
        )
        return SimpleNamespace(
            prefix_len=self.prefix_len,
            host_insert_dropped=self.dropped,
            inserted_host_node=1,
        )


class FakeController:
    def __init__(
        self,
        *,
        page_size: int = PAGE_SIZE,
        capacity_pages: int = 4096,
        hits=None,
        error: Exception | None = None,
        storage: bool = True,
    ) -> None:
        self.page_size = page_size
        self.enable_storage = storage
        self.storage_backend = object() if storage else None
        self.mem_pool_host = FakeHostPool(page_size, capacity_pages)
        self._hits = hits
        self._error = error
        self.page_get_calls: list[SimpleNamespace] = []

    def page_get_func(self, operation, hashes, host_indices, extra_info):
        self.page_get_calls.append(
            SimpleNamespace(
                operation=operation,
                hashes=list(hashes),
                host_indices=host_indices.clone(),
            )
        )
        if self._error is not None:
            raise self._error
        if callable(self._hits):
            return self._hits(hashes)
        if self._hits is None:
            return len(hashes)
        return self._hits


def _driver(tmp_path, candidates, **config_overrides) -> BootPrimeDriver:
    config = BootPrimeConfig(
        enabled=True,
        max_pages=config_overrides.pop("max_pages", 4096),
        time_budget_s=config_overrides.pop("time_budget_s", 15.0),
        candidates_file=_write_candidates(tmp_path, candidates),
        **config_overrides,
    )
    return BootPrimeDriver(config)


class TestCandidateLoading:
    def test_hash_list_is_parsed_deduped_and_validated(self, tmp_path):
        path = _write_candidates(
            tmp_path, [_hex_hash(1), _hex_hash(2), _hex_hash(1), "not-hex", 7]
        )
        candidates = load_candidates(path, PAGE_SIZE)
        assert [c.page_hash for c in candidates] == [_hex_hash(1), _hex_hash(2)]
        assert all(c.token_ids is None for c in candidates)

    def test_wrapped_payload_and_explicit_tokens(self, tmp_path):
        tokens = [11, 12, 13, 14]
        path = _write_candidates(
            tmp_path,
            {"pages": [{"hash": _hex_hash(3), "token_ids": tokens}, _hex_hash(4)]},
        )
        candidates = load_candidates(path, PAGE_SIZE)
        assert [c.page_hash for c in candidates] == [_hex_hash(3), _hex_hash(4)]
        assert candidates[0].token_ids == tuple(tokens)
        assert candidates[1].token_ids is None

    def test_wrong_token_count_is_dropped_to_synthetic(self, tmp_path):
        path = _write_candidates(
            tmp_path, [{"hash": _hex_hash(5), "token_ids": [1, 2]}]
        )
        (candidate,) = load_candidates(path, PAGE_SIZE)
        assert candidate.token_ids is None

    def test_missing_or_empty_file_is_empty(self, tmp_path):
        assert load_candidates(str(tmp_path / "absent.json"), PAGE_SIZE) == []
        assert load_candidates(None, PAGE_SIZE) == []
        empty = tmp_path / "empty.json"
        empty.write_text("[]", encoding="utf-8")
        assert load_candidates(str(empty), PAGE_SIZE) == []

    def test_invalid_json_is_empty(self, tmp_path):
        path = tmp_path / "broken.json"
        path.write_text("{not json", encoding="utf-8")
        assert load_candidates(str(path), PAGE_SIZE) == []


class TestBootPrimeDriver:
    def test_disabled_driver_is_noop(self, tmp_path):
        driver = BootPrimeDriver(
            BootPrimeConfig(
                enabled=False, candidates_file=_write_candidates(tmp_path, [])
            )
        )
        controller = FakeController()
        stats = driver.run(controller, FakeTreeCore())
        assert stats.pages_loaded == 0
        assert controller.page_get_calls == []

    def test_missing_candidates_file_is_noop(self, tmp_path):
        driver = BootPrimeDriver(
            BootPrimeConfig(enabled=True, candidates_file=str(tmp_path / "absent.json"))
        )
        controller = FakeController()
        stats = driver.run(controller, FakeTreeCore())
        assert stats.candidates == 0
        assert stats.pages_loaded == 0
        assert controller.page_get_calls == []

    def test_no_storage_backend_is_noop(self, tmp_path):
        driver = _driver(tmp_path, [_hex_hash(1)])
        controller = FakeController(storage=False)
        stats = driver.run(controller, FakeTreeCore())
        assert stats.pages_loaded == 0
        assert controller.page_get_calls == []

    def test_hash_only_candidates_are_inserted_page_aligned(self, tmp_path):
        driver = _driver(tmp_path, [_hex_hash(i) for i in range(3)])
        controller = FakeController()
        tree = FakeTreeCore()
        stats = driver.run(controller, tree)

        assert stats.pages_loaded == 3
        assert stats.batches == 1
        (call,) = tree.insert_calls
        assert call.node_id == 0
        assert len(call.key) == 3 * PAGE_SIZE
        assert call.host_value.numel() == 3 * PAGE_SIZE
        assert call.hashes == [_hex_hash(i) for i in range(3)]

    def test_explicit_tokens_build_the_key(self, tmp_path):
        tokens = [[1, 2, 3, 4], [5, 6, 7, 8]]
        driver = _driver(
            tmp_path,
            [
                {"hash": _hex_hash(1), "token_ids": tokens[0]},
                {"hash": _hex_hash(2), "token_ids": tokens[1]},
            ],
        )
        tree = FakeTreeCore()
        driver.run(FakeController(), tree)
        (call,) = tree.insert_calls
        assert list(call.key.token_ids) == tokens[0] + tokens[1]

    def test_max_pages_truncates_candidates(self, tmp_path):
        driver = _driver(tmp_path, [_hex_hash(i) for i in range(10)], max_pages=4)
        tree = FakeTreeCore()
        stats = driver.run(FakeController(), tree)
        assert stats.candidates == 4
        assert stats.pages_loaded == 4
        assert len(tree.insert_calls[0].hashes) == 4

    def test_zero_budget_stops_before_any_batch(self, tmp_path):
        driver = _driver(tmp_path, [_hex_hash(i) for i in range(3)], time_budget_s=0.0)
        controller = FakeController()
        stats = driver.run(controller, FakeTreeCore())
        assert stats.pages_loaded == 0
        assert controller.page_get_calls == []

    def test_batches_are_capped_at_storage_batch_size(self, tmp_path):
        driver = _driver(tmp_path, [_hex_hash(i) for i in range(130)])
        controller = FakeController()
        tree = FakeTreeCore()
        stats = driver.run(controller, tree)

        assert stats.batches == 2
        assert stats.pages_loaded == 130
        assert [len(call.hashes) for call in tree.insert_calls] == [128, 2]
        assert controller.mem_pool_host.alloc_sizes == [128 * PAGE_SIZE, 2 * PAGE_SIZE]

    def test_partial_batch_inserts_hits_and_skips_the_missing_page(self, tmp_path):
        hits = iter([3])
        driver = _driver(
            tmp_path,
            [_hex_hash(i) for i in range(10)],
            time_budget_s=60.0,
        )
        controller = FakeController(hits=lambda hashes: next(hits, len(hashes)))
        tree = FakeTreeCore()
        stats = driver.run(controller, tree)

        assert len(tree.insert_calls) == 2
        assert tree.insert_calls[0].hashes == [_hex_hash(i) for i in range(3)]
        # The first failed page (index 3) is skipped; the rest are retried.
        assert tree.insert_calls[1].hashes == [_hex_hash(i) for i in range(4, 10)]
        assert stats.pages_loaded == 9
        # Tail of the partial batch is released.
        assert controller.mem_pool_host.freed_lengths[0] == 7 * PAGE_SIZE

    def test_already_cached_prefix_is_freed_not_counted(self, tmp_path):
        driver = _driver(tmp_path, [_hex_hash(i) for i in range(4)])
        controller = FakeController()
        tree = FakeTreeCore(prefix_len=2 * PAGE_SIZE)
        stats = driver.run(controller, tree)
        assert stats.pages_loaded == 2
        assert controller.mem_pool_host.freed_lengths == [2 * PAGE_SIZE]

    def test_dropped_insert_releases_the_bounce(self, tmp_path):
        driver = _driver(tmp_path, [_hex_hash(i) for i in range(2)])
        controller = FakeController()
        tree = FakeTreeCore(dropped=True)
        stats = driver.run(controller, tree)
        assert stats.pages_loaded == 0
        assert controller.mem_pool_host.freed_lengths == [2 * PAGE_SIZE]

    def test_backend_error_is_fail_open(self, tmp_path):
        driver = _driver(tmp_path, [_hex_hash(i) for i in range(3)])
        controller = FakeController(error=RuntimeError("L3 down"))
        stats = driver.run(controller, FakeTreeCore())
        assert stats.pages_loaded == 0
        assert stats.error is not None
        assert "L3 down" in stats.error
        # The unused bounce goes back to the pool before failing open.
        assert controller.mem_pool_host.freed_lengths == [3 * PAGE_SIZE]

    def test_bigram_tree_keeps_the_key_page_aligned(self, tmp_path):
        driver = _driver(tmp_path, [_hex_hash(i) for i in range(2)])
        tree = FakeTreeCore()
        tree.is_eagle = True
        driver.run(FakeController(), tree)
        (call,) = tree.insert_calls
        assert len(call.key) == 2 * PAGE_SIZE
        # A bigram key carries one extra boundary token past the logical units.
        assert len(call.key.token_ids) == 2 * PAGE_SIZE + 1

    def test_alloc_exhaustion_stops_cleanly(self, tmp_path):
        driver = _driver(tmp_path, [_hex_hash(i) for i in range(10)])
        controller = FakeController(capacity_pages=2)
        tree = FakeTreeCore()
        stats = driver.run(controller, tree)
        assert stats.pages_loaded == 2
        assert stats.error is None

    def test_batch_count_and_stop_flag_use_min_reduce(self, tmp_path):
        driver = _driver(tmp_path, [_hex_hash(i) for i in range(3)])
        reductions: list[tuple[int, object]] = []

        def fake_reduce(tensor, op):
            reductions.append((int(tensor.item()), op))

        driver._all_reduce = fake_reduce
        driver.run(FakeController(), FakeTreeCore())

        values = [value for value, _ in reductions]
        assert values[:3] == [1, 3, 3]
        assert all(op is torch.distributed.ReduceOp.MIN for _, op in reductions)

    def test_reduce_is_resolved_from_scheduler_tree_cache(self, tmp_path):
        driver = _driver(tmp_path, [_hex_hash(1)])
        reductions = []

        def reduce_fn(tensor, op):
            reductions.append(int(tensor.item()))

        scheduler = SimpleNamespace(
            tree_cache=SimpleNamespace(_all_reduce_attn_groups=reduce_fn)
        )
        driver.run(FakeController(), FakeTreeCore(), scheduler)
        assert reductions  # resolved and used

    def test_from_memory_reads_the_namespace(self, tmp_path):
        memory = SimpleNamespace(
            enable_boot_prime=True,
            boot_prime_max_pages=7,
            boot_prime_time_budget_s=2.5,
            boot_prime_candidates_file=_write_candidates(tmp_path, []),
        )
        config = BootPrimeConfig.from_memory(memory)
        assert config.enabled is True
        assert config.max_pages == 7
        assert config.time_budget_s == 2.5
        assert config.candidates_file == memory.boot_prime_candidates_file
