"""Unit tests for the boot-prime driver (CPU only, no GPU / no real storage)."""

from __future__ import annotations

import json
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.boot_prime import (
    MAX_CANDIDATE_LIMIT,
    BootPrimeConfig,
    BootPrimeDriver,
    clamp_candidate_limit,
    collect_boot_prime_candidates,
    load_candidates,
    merge_boot_prime_candidate_dumps,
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


# ---------------------------------------------------------------------------
# Candidate source: dumping the engine's own hot pages
# ---------------------------------------------------------------------------


class FakePythonNode:
    """The subset of UnifiedTreeNode the dump walk reads."""

    def __init__(
        self,
        node_id,
        tokens=(),
        hashes=(),
        *,
        host_backed=False,
        external=False,
        last_access=0,
        hit=0,
    ):
        self.id = node_id
        self.children = {}
        self.key = SimpleNamespace(raw_token_ids=lambda: array("q", tokens))
        self.hash_value = list(hashes) or None
        self.component_data = [
            SimpleNamespace(host_value=object() if host_backed else None)
        ]
        self.external_cache_stored = external
        self.last_access_time = last_access
        self.hit_count = hit

    def add(self, child):
        self.children[child.id] = child
        return child


class FakePythonTree:
    def __init__(self, root):
        self.root_node = root


class FakeRustTree:
    """The accessor surface RustUnifiedTreeCore exposes for the dump."""

    def __init__(self, nodes):
        self._nodes = nodes

    def all_node_ids(self):
        return list(self._nodes)

    def is_root(self, node_id):
        return self._nodes[node_id]["root"]

    def is_backuped(self, node_id):
        return self._nodes[node_id]["host"]

    def node_is_external_cache_stored(self, node_id):
        return self._nodes[node_id]["external"]

    def get_hash_values(self, node_id):
        return self._nodes[node_id]["hashes"]

    def node_token_ids(self, node_id):
        return self._nodes[node_id]["tokens"]

    def node_hit_count(self, node_id):
        return self._nodes[node_id]["hit"]


def _page_hashes(node_id: int, pages: int) -> list[str]:
    return [_hex_hash(node_id * 100 + page) for page in range(pages)]


class TestCandidateDump:
    def test_clamp_limit(self):
        assert clamp_candidate_limit(0) == 0
        assert clamp_candidate_limit(-5) == 0
        assert clamp_candidate_limit(7) == 7
        assert clamp_candidate_limit(MAX_CANDIDATE_LIMIT + 1) == MAX_CANDIDATE_LIMIT

    def test_empty_tree_dump(self):
        assert (
            collect_boot_prime_candidates(
                FakePythonTree(FakePythonNode(0)), 256, PAGE_SIZE
            )
            == []
        )
        assert collect_boot_prime_candidates(None, 256, PAGE_SIZE) == []
        assert (
            collect_boot_prime_candidates(
                FakePythonTree(FakePythonNode(0)), 0, PAGE_SIZE
            )
            == []
        )

    def test_python_walk_orders_by_recency_and_skips_unbacked(self):
        root = FakePythonNode(0)
        root.add(
            FakePythonNode(
                1,
                tokens=list(range(PAGE_SIZE * 2)),
                hashes=_page_hashes(1, 2),
                host_backed=True,
                last_access=10,
            )
        )
        root.add(
            FakePythonNode(
                2,
                tokens=list(range(100, 100 + PAGE_SIZE)),
                hashes=_page_hashes(2, 1),
                external=True,
                last_access=99,
            )
        )
        root.add(
            FakePythonNode(
                3,
                tokens=list(range(200, 200 + PAGE_SIZE)),
                hashes=_page_hashes(3, 1),
                last_access=1000,  # not host- or L3-backed: excluded
            )
        )

        candidates = collect_boot_prime_candidates(FakePythonTree(root), 256, PAGE_SIZE)

        assert [c["hash"] for c in candidates] == [
            _hex_hash(200),
            _hex_hash(100),
            _hex_hash(101),
        ]
        assert candidates[0]["token_ids"] == list(range(100, 100 + PAGE_SIZE))
        assert candidates[1]["token_ids"] == list(range(PAGE_SIZE))
        assert candidates[2]["token_ids"] == list(range(PAGE_SIZE, 2 * PAGE_SIZE))
        # The emitted entries are exactly the loader's accepted shape.
        assert set(candidates[0]) == {"hash", "token_ids"}

    def test_python_walk_limit(self):
        root = FakePythonNode(0)
        root.add(
            FakePythonNode(
                1,
                tokens=list(range(PAGE_SIZE * 4)),
                hashes=_page_hashes(1, 4),
                host_backed=True,
                last_access=1,
            )
        )
        assert (
            len(collect_boot_prime_candidates(FakePythonTree(root), 2, PAGE_SIZE)) == 2
        )

    def test_rust_walk_uses_hit_count_and_accessors(self):
        tree = FakeRustTree(
            {
                0: {
                    "root": True,
                    "host": False,
                    "external": False,
                    "hashes": [],
                    "tokens": [],
                    "hit": 0,
                },
                1: {
                    "root": False,
                    "host": True,
                    "external": False,
                    "hashes": _page_hashes(1, 1),
                    "tokens": list(range(PAGE_SIZE)),
                    "hit": 3,
                },
                2: {
                    "root": False,
                    "host": False,
                    "external": True,
                    "hashes": _page_hashes(2, 1),
                    "tokens": list(range(50, 50 + PAGE_SIZE)),
                    "hit": 9,
                },
                3: {
                    "root": False,
                    "host": False,
                    "external": False,
                    "hashes": _page_hashes(3, 1),
                    "tokens": list(range(90, 90 + PAGE_SIZE)),
                    "hit": 100,
                },
            }
        )
        candidates = collect_boot_prime_candidates(tree, 256, PAGE_SIZE)
        assert [c["hash"] for c in candidates] == [_hex_hash(200), _hex_hash(100)]
        assert candidates[0]["token_ids"] == list(range(50, 50 + PAGE_SIZE))

    def test_dump_round_trips_through_the_driver_loader(self, tmp_path):
        root = FakePythonNode(0)
        root.add(
            FakePythonNode(
                1,
                tokens=list(range(PAGE_SIZE * 3)),
                hashes=_page_hashes(1, 3),
                host_backed=True,
                last_access=5,
            )
        )
        candidates = collect_boot_prime_candidates(FakePythonTree(root), 256, PAGE_SIZE)
        path = _write_candidates(
            tmp_path,
            {"page_size": PAGE_SIZE, "model": "m", "candidates": candidates},
        )
        loaded = load_candidates(path, PAGE_SIZE)
        assert [c.page_hash for c in loaded] == [c["hash"] for c in candidates]
        assert [list(c.token_ids) for c in loaded] == [
            c["token_ids"] for c in candidates
        ]

    def test_merge_dumps_dedupes_and_caps(self):
        dump_a = {
            "page_size": PAGE_SIZE,
            "model": "m",
            "candidates": [
                {"hash": _hex_hash(1), "token_ids": [1] * PAGE_SIZE},
                {"hash": _hex_hash(2), "token_ids": [2] * PAGE_SIZE},
            ],
        }
        dump_b = {
            "page_size": PAGE_SIZE,
            "model": "m",
            "candidates": [
                {"hash": _hex_hash(2), "token_ids": [2] * PAGE_SIZE},
                {"hash": _hex_hash(3), "token_ids": [3] * PAGE_SIZE},
            ],
        }
        merged = merge_boot_prime_candidate_dumps([dump_a, dump_b], 2)
        assert merged["page_size"] == PAGE_SIZE
        assert merged["model"] == "m"
        assert [c["hash"] for c in merged["candidates"]] == [
            _hex_hash(1),
            _hex_hash(2),
        ]
        assert set(merged) == {"page_size", "model", "candidates"}

    def test_merge_empty_dumps_has_the_response_shape(self):
        assert merge_boot_prime_candidate_dumps([], 256) == {
            "page_size": 0,
            "model": "",
            "candidates": [],
        }
        assert merge_boot_prime_candidate_dumps(None, 256)["candidates"] == []

    def test_scheduler_handler_shape_and_gate(self):
        from sglang.srt.managers.io_struct import GetBootPrimeCandidatesReq
        from sglang.srt.managers.scheduler import Scheduler

        root = FakePythonNode(0)
        root.add(
            FakePythonNode(
                1,
                tokens=list(range(PAGE_SIZE)),
                hashes=_page_hashes(1, 1),
                host_backed=True,
                last_access=1,
            )
        )
        stub = SimpleNamespace(
            page_size=PAGE_SIZE,
            model_config=SimpleNamespace(model_path="m"),
            tree_cache=SimpleNamespace(tree_core=FakePythonTree(root)),
            enable_hierarchical_cache=True,
            enable_unified_cache_external_linker=False,
        )

        out = Scheduler.get_boot_prime_candidates(
            stub, GetBootPrimeCandidatesReq(limit=1)
        )
        assert out.page_size == PAGE_SIZE
        assert out.model == "m"
        assert [c["hash"] for c in out.candidates] == [_hex_hash(100)]

        # HiCache off: the handler does not walk the tree at all.
        stub.enable_hierarchical_cache = False
        empty = Scheduler.get_boot_prime_candidates(
            stub, GetBootPrimeCandidatesReq(limit=1)
        )
        assert empty.candidates == []
