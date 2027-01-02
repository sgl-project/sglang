"""Shared Rust tree-core fixtures and mixed EAGLE test implementations."""

from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
import torch

from sglang.srt.disaggregation.kv_events import (
    BlockStored,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    InsertParams,
    InsertResult,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.events import KvEventLoraNames
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.rust_tree_core.adapter import (
    RustUnifiedTreeCore,
)
from sglang.srt.mem_cache.rust_tree_core.extension import bindings as mem_cache
from sglang.srt.mem_cache.storage_key_binding import storage_key_to_event_hashes
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    TreePathNodeInfo,
    UnifiedTreeCoreInterface,
)
from sglang.srt.mem_cache.utils import (
    get_hash_str,
    get_storage_hash_str,
)
from sglang.srt.multimodal.cache.prefix_identity import (
    MediaCacheSpan,
    MediaPrefixIdentity,
)
from sglang.srt.runtime_context import get_context
from sglang.test.tree_slots import (
    core_window_evictable,
    slot_of,
    tree_slots_of,
)


def _accumulate_step(result, tracker, device_frees, host_frees):
    """Fold an eviction step into running accumulators (the Controller
    consumption contract: deltas add, freed tensors append), draining it."""
    for component, delta in result.tracker.items():
        tracker[component] = tracker.get(component, 0) + delta
    for component, tensors in result.device_frees.items():
        device_frees.setdefault(component, []).extend(tensors)
    for component, tensors in result.host_frees.items():
        host_frees.setdefault(component, []).extend(tensors)
    result.device_frees.clear()
    result.host_frees.clear()


def _bigram_key(token_ids: list[int]) -> RadixKey:
    return RadixKey(array("q", token_ids), is_bigram=True)


def _bigram_tree_core(**params_overrides) -> RustUnifiedTreeCore:
    # Without mamba, the core honors is_eagle and selects the bigram binding.
    params = dict(
        disable=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        page_size=1,
        is_eagle=True,
        tree_slots=tree_slots_of((ComponentType.FULL,)),
    )
    params.update(params_overrides)
    return RustUnifiedTreeCore(CacheInitParams(**params))


def _insert(core: RustUnifiedTreeCore, token_ids: list[int], indices: list[int]):
    return _pump_insert(
        core,
        InsertParams(
            key=_key(token_ids),
            value=torch.tensor(indices, dtype=torch.int64),
        ),
    )


def _key(token_ids: list[int]) -> RadixKey:
    return RadixKey(array("q", token_ids))


def _path_indices(core: RustUnifiedTreeCore, node_id) -> torch.Tensor:
    return core.collect_full_device_indices(node_id, core.root_node_handle(None))


def _pump_insert(core: RustUnifiedTreeCore, params: InsertParams) -> InsertResult:
    """Drive the resumable-insert protocol, folding step actions into the result."""
    step = core.begin_insert(params)
    actions = list(step.actions)
    while step.result is None:
        step = core.resume_insert()
        actions.extend(step.actions)
    core.end_insert()
    return InsertResult(
        prefix_len=step.result.prefix_len,
        last_device_node=step.result.last_device_node,
        mamba_exist=step.result.mamba_exist,
        swa_branch_inserted=step.result.swa_branch_inserted,
        rotation_tail_declined=step.result.rotation_tail_declined,
        adopted_ranges=step.result.adopted_ranges,
        cache_actions=actions,
    )


def _swa_transfer_core(
    backend,
    unified=False,
    mamba=False,
    page_size=1,
    window=16,
    is_eagle=False,
    request_window=False,
    has_swa_host_pool=True,
):
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
    from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator
    from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
    from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
    from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
    from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
    from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

    allocator = Mock(spec=ChainAllocator if unified else SWATokenToKVPoolAllocator)
    allocator.device = torch.device("cpu")
    allocator.swa_req_ring = False
    allocator.hands_out_virtual_ids = unified
    allocator.has_window_pool = True
    params = CacheInitParams(
        disable=False,
        req_to_token_pool=Mock(spec=HybridReqToTokenPool) if mamba else None,
        token_to_kv_pool_allocator=allocator,
        page_size=page_size,
        is_eagle=is_eagle,
        tree_slots=tree_slots_of(
            (ComponentType.FULL, ComponentType.SWA)
            + ((ComponentType.MAMBA,) if mamba else ()),
            window=window,
            checkpoint_interval=256,
        ),
        sliding_window_size=window,
        swa_gates_prefix_match=not request_window,
    )
    with get_context().override_server_args(
        _mamba_cache_chunk_size=256, mamba_max_states_per_path=-1
    ):
        if backend == "rust":
            core = RustUnifiedTreeCore(params)
        else:
            cache = SimpleNamespace(
                token_to_kv_pool_allocator=allocator,
                enable_session_radix_cache=False,
                # The window rows' names come from the allocator either way.
                kv_storage=lambda: StaticKVStorage(None, allocator),
            )
            components = {
                ComponentType.FULL: FullComponent(
                    cache, params, slot_of(params, ComponentType.FULL)
                ),
                ComponentType.SWA: SWAComponent(
                    cache, params, slot_of(params, ComponentType.SWA)
                ),
            }
            if mamba:
                components[ComponentType.MAMBA] = MambaComponent(
                    cache, params, slot_of(params, ComponentType.MAMBA)
                )
            core = UnifiedTreeCore(params, components)
            cache.tree_core = core
    core.set_hicache_enabled()
    core.has_swa_host_pool = has_swa_host_pool
    return core, allocator


def _swa_tree_core(window: int = 8, **params_overrides) -> RustUnifiedTreeCore:
    return _tree_core(
        tree_slots=tree_slots_of(
            (ComponentType.FULL, ComponentType.SWA), window=window
        ),
        sliding_window_size=window,
        **params_overrides,
    )


def _tlru_evict_one_leaf(core, tier):
    tracker, device_frees, host_frees = {}, {}, {}
    if tier == "host":
        _accumulate_step(
            core.drive_host_eviction(ComponentType.FULL, 1),
            tracker,
            device_frees,
            host_frees,
        )
        return torch.cat(host_frees[ComponentType.FULL]).tolist()

    core.evict_device_start(ComponentType.FULL, 1)
    try:
        step = core.evict_device_next_node(ComponentType.FULL, tracker)
        node = step.node_id
        _accumulate_step(step, tracker, device_frees, host_frees)
        assert node is not None
        _accumulate_step(
            core.evict_device_leaf(node, is_write_back=False),
            tracker,
            device_frees,
            host_frees,
        )
        assert core.evict_device_next_node(ComponentType.FULL, tracker).node_id is None
    finally:
        core.evict_device_end(ComponentType.FULL)
    return torch.cat(device_frees[ComponentType.FULL]).tolist()


def _assert_tlru_evicts_leaf(core, tier, expected):
    if tier == "device":
        assert _tlru_evict_one_leaf(core, tier) == expected
        return
    ps = core.page_size
    assert len(expected) % ps == 0
    for end in range(len(expected), 0, -ps):
        assert _tlru_evict_one_leaf(core, tier) == expected[end - ps : end]


def _tlru_insert(core, token_ids, indices, tier):
    key = RadixKey(array("q", token_ids), is_bigram=core.is_eagle)
    if tier == "device":
        return _pump_insert(
            core, InsertParams(key=key, value=torch.tensor(indices, dtype=torch.int64))
        ).last_device_node
    core.set_hicache_enabled()
    return core.insert_host(
        core.root_node_handle(),
        key,
        torch.tensor(indices, dtype=torch.int64),
        [f"{index:064x}" for index in range(len(indices) // core.page_size)],
    ).inserted_host_node


def _tlru_tree_core(backend, config=None, page_size=1, is_eagle=False):
    from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

    params = CacheInitParams(
        disable=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        page_size=page_size,
        is_eagle=is_eagle,
        tree_slots=tree_slots_of((ComponentType.FULL,)),
        eviction_policy="tlru",
        eviction_policy_config=config,
    )
    if backend == "rust":
        return RustUnifiedTreeCore(params)
    cache = SimpleNamespace(enable_session_radix_cache=False)
    return UnifiedTreeCore(
        params,
        {
            ComponentType.FULL: FullComponent(
                cache, params, slot_of(params, ComponentType.FULL)
            )
        },
    )


def _tree_core(backend="rust", **params_overrides) -> UnifiedTreeCoreInterface:
    params = dict(
        disable=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        page_size=1,
        tree_slots=tree_slots_of((ComponentType.FULL,)),
    )
    params.update(params_overrides)
    params = CacheInitParams(**params)
    if backend == "rust":
        return RustUnifiedTreeCore(params)

    from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore

    cache = SimpleNamespace(enable_session_radix_cache=False)
    return UnifiedTreeCore(
        params,
        {
            ComponentType.FULL: FullComponent(
                cache, params, slot_of(params, ComponentType.FULL)
            )
        },
    )


def _shared_test_backup_and_prefetch_storage_identities_match_across_tree_cores(
    dynamo_format, is_eagle, salt, request_salt, adapter
):
    """A backup (tree node, native on Rust) and a prefetch (Python span rebuild)
    give a page one wire identity, even on a non-publishing shard."""
    lora_id = "a" * 32
    extra_key = None if adapter is None else "user-" + lora_id
    tokens = array("q", range(1, 9 + is_eagle))
    namespace = dict(
        extra_key=extra_key,
        cache_salt=salt,
        request_cache_salt=request_salt,
        is_bigram=is_eagle,
    )
    key = RadixKey(tokens, **namespace)
    storage_keys = get_storage_hash_str(key, page_size=2)
    published_salt = request_salt if request_salt != salt else msgspec.UNSET
    backups = {}
    for backend in ("python", "rust"):
        lora_names = KvEventLoraNames()
        if adapter is not None:
            lora_names.register(lora_id=lora_id, lora_name=adapter)
            lora_names.register(SimpleNamespace(extra_key=extra_key, lora_id=lora_id))
        core = _tree_core(
            backend,
            enable_kv_cache_events=False,
            page_size=2,
            dynamo_kv_event_format=dynamo_format,
            kv_event_lora_names=lora_names,
            is_eagle=is_eagle,
        )
        core.keep_request_cache_salt()  # As a publishing backend does at launch.
        # Two inserts split the path, so the leaf links to a non-root parent.
        parent = _pump_insert(
            core,
            InsertParams(key=key[:4], value=torch.arange(10, 14, dtype=torch.int64)),
        ).last_device_node
        leaf = _pump_insert(
            core, InsertParams(key=key, value=torch.arange(10, 18, dtype=torch.int64))
        ).last_device_node
        backup = core.storage_event_metadata(parent) | core.storage_event_metadata(leaf)
        assert list(backup) == storage_keys
        assert {page.request_cache_salt for page in backup.values()} == {
            published_salt if dynamo_format else msgspec.UNSET
        }
        for prefix_pages in range(4):
            split = 2 * prefix_pages
            # As the controller builds it, from the hit query's storage keys.
            prefetch = core.kv_events.prefetch_storage_metadata(
                RadixKey(tokens[split:], **namespace),
                tokens[:split].tolist(),
                storage_keys[prefix_pages - 1] if prefix_pages else None,
                storage_keys=storage_keys[prefix_pages:],
            )
            assert prefetch == {
                page: backup[page] for page in storage_keys[prefix_pages:]
            }
        assert core.take_events() == []
        backups[backend] = backup
    assert backups["rust"] == backups["python"]


def _shared_test_failed_adjustments_preserve_accounting_and_tree(
    backend, is_eagle, locked
):
    """Rejected handles and disabled components raise the documented error
    classes on both backends without moving either ledger or the path."""
    core = _tree_core(backend, is_eagle=is_eagle)
    key = RadixKey(array("q", [1, 2, 3, 4]), is_bigram=is_eagle)
    leaf = _pump_insert(
        core, InsertParams(key=key, value=torch.arange(10, 10 + len(key)))
    ).last_device_node
    if locked:
        lock = core.inc_lock_ref(leaf)
    before = core.full_evictable_size(), core.full_protected_size()
    path = core.collect_path_info([leaf])
    invalid_node = (1 << 63) - 1
    for node, component, delta, error in (
        (invalid_node, ComponentType.FULL, 0, KeyError),
        (leaf, ComponentType.SWA, 0, ValueError),
        (leaf, 99, 0, ValueError),
        (leaf, ComponentType.FULL, -len(key) - 1, ValueError),
    ):
        with pytest.raises(error):
            core.adjust_component_size(node, component, delta)
        assert (core.full_evictable_size(), core.full_protected_size()) == before
        assert core.collect_path_info([leaf]) == path
    with pytest.raises(KeyError):
        core.collect_path_info((leaf, invalid_node, leaf))
    core.adjust_component_size(leaf, ComponentType.FULL, 0)
    assert (core.full_evictable_size(), core.full_protected_size()) == before
    if locked:
        core.dec_lock_ref(leaf, lock.to_dec_params())
    core.sanity_check([], [])
    _accumulate_step(core.evict_device_leaf(leaf, False), {}, {}, {})
    assert (core.full_evictable_size(), core.full_protected_size()) == (0, 0)
    with pytest.raises(KeyError):
        core.adjust_component_size(leaf, ComponentType.FULL, 0)


def _shared_test_hash_boundary_preserves_wide_multimodal_tokens(is_bigram):
    raw = array("q", [1, 2, (1 << 62) + 123, 4, 5])
    key = RadixKey(raw, is_bigram=is_bigram)
    assert mem_cache.get_hash_str(raw, None, 2, is_bigram) == get_hash_str(
        key, page_size=2
    )


def _shared_test_host_only_and_root_adjustments_are_noops(backend, is_eagle):
    """A root or a node with no device value is on neither ledger, so an
    adjustment must leave both ledgers at zero instead of underflowing."""
    core = _tree_core(backend, is_eagle=is_eagle)
    root = core.root_node_handle()
    key = RadixKey(array("q", [1, 2, 3, 4]), extra_key="host", is_bigram=is_eagle)
    host = core.insert_host(
        root, key, torch.arange(100, 100 + len(key)), ["hash"] * len(key)
    ).inserted_host_node
    assert core.collect_path_info([host]) == (
        (TreePathNodeInfo(host, root, 0, len(key), None, 0),),
    )
    for node in (root, host):
        for delta in (-10, 0, 10):
            core.adjust_component_size(node, ComponentType.FULL, delta)
        with pytest.raises(ValueError):
            core.adjust_component_size(node, ComponentType.SWA, 0)
    assert (core.full_evictable_size(), core.full_protected_size()) == (0, 0)
    assert core.collect_path_info([host])[0][0].full_value_len is None


def _shared_test_media_query_identity_survives_partial_matches_and_node_splits(
    backend, page_size, is_eagle
):
    """Full media history, not colliding token IDs, bounds each reusable prefix."""
    core = _tree_core(
        backend, page_size=page_size, is_eagle=is_eagle, enable_media_prefix=True
    )
    tokens = array("q", [7] * (32 + is_eagle))
    first = MediaCacheSpan(5, 6, b"a" * 32)
    second = MediaCacheSpan(19, 20, b"b" * 32)
    original = MediaPrefixIdentity.from_spans([first, second])
    key = RadixKey(tokens, is_bigram=is_eagle, media_identity=original)
    _pump_insert(core, InsertParams(key=key, value=torch.arange(32)))

    for spans, raw_hit in (
        ([first, second], len(tokens)),
        ([first, second, MediaCacheSpan(27, 28, b"c" * 32)], 27),
        ([first, MediaCacheSpan(19, 20, b"b" * 31 + b"c")], 19),
        ([MediaCacheSpan(5, 6, b"a" * 31 + b"b"), second], 5),
        ([], 5),
    ):
        query = RadixKey(
            tokens,
            is_bigram=is_eagle,
            media_identity=MediaPrefixIdentity.from_spans(spans),
        )
        expected = max(0, raw_hit - is_eagle) // page_size * page_size
        assert core.match_full_device_prefix(query)[0] == expected
        result = core.match_prefix(MatchPrefixParams(key=query))
        assert result.device_prefix_len == expected
        assert _path_indices(core, result.last_device_node).tolist() == list(
            range(expected)
        )
        assert core.match_full_device_prefix(query)[0] == expected

    # previous partial matches split nodes but must preserve the original full path
    result = core.match_prefix(MatchPrefixParams(key=key))
    assert result.device_prefix_len == 32
    assert _path_indices(core, result.last_device_node).tolist() == list(range(32))
    core.reset()


def _shared_test_path_order_namespaces_and_detached_snapshots(backend, is_eagle):
    """Both backends report root-relative half-open spans per node in input
    order, keep namespaces apart, and return frozen records that a later
    split or reset does not rewrite."""
    core = _tree_core(backend, is_eagle=is_eagle)
    assert isinstance(core, UnifiedTreeCoreInterface)
    root = core.root_node_handle()
    assert core.collect_path_info(()) == ()
    assert core.collect_path_info([root]) == ((),)

    def insert(tokens, namespace):
        key = RadixKey(array("q", tokens), extra_key=namespace, is_bigram=is_eagle)
        return _pump_insert(
            core, InsertParams(key=key, value=torch.arange(10, 10 + len(key)))
        ).last_device_node

    tokens = [1, 2, 3, 4, 5, 6]
    length = len(tokens) - int(is_eagle)
    leaf = insert(tokens, "first")
    other = insert(tokens, "second")
    before = core.collect_path_info((other, root, leaf, other))
    assert before == (
        (TreePathNodeInfo(other, root, 0, length, length, 0),),
        (),
        (TreePathNodeInfo(leaf, root, 0, length, length, 0),),
        (TreePathNodeInfo(other, root, 0, length, length, 0),),
    )
    with pytest.raises(AttributeError):
        before[0][0].path_end = 99

    core.match_prefix(
        MatchPrefixParams(
            key=RadixKey(array("q", tokens[:3]), extra_key="first", is_bigram=is_eagle)
        )
    )
    chain = core.collect_path_info([leaf])[0]
    assert [node.num_children for node in chain] == [1, 0]

    insert([1, 2, 3, 7, 8, 9], "first")
    path = core.collect_path_info([leaf])[0]
    split = 3 - int(is_eagle)
    assert len(path) == 2
    assert path[0] == TreePathNodeInfo(path[0].node_id, root, 0, split, split, 2)
    assert path[1] == TreePathNodeInfo(
        leaf, path[0].node_id, split, length, length - split, 0
    )
    assert [node.num_children for node in chain] == [1, 0]
    assert before[2] == (TreePathNodeInfo(leaf, root, 0, length, length, 0),)
    core.reset()
    with pytest.raises(KeyError):
        core.collect_path_info([leaf])
    assert before[0] == before[3]
    assert before[2][0].full_value_len == length
    assert core.collect_path_info([core.root_node_handle()]) == ((),)


def _shared_test_rotation_decline_precedes_host_restore_and_respects_namespaces(
    is_eagle,
):
    core = _tree_core(page_size=2, is_eagle=is_eagle, enable_kv_cache_events=True)
    core.set_hicache_enabled()
    tokens = array("q", range(9 if is_eagle else 8))
    key = RadixKey(tokens, extra_key="adapter", cache_salt="tenant-a")
    inserted = _pump_insert(
        core,
        InsertParams(
            key=key,
            value=torch.arange(10, 18),
            rotation_base=1,
        ),
    )
    leaf = inserted.last_device_node
    core.commit_backup(leaf, torch.arange(100, 108), {})
    _accumulate_step(core.demote(leaf), {}, {}, {})
    core.take_events()

    step = core.begin_insert(
        InsertParams(
            key=key,
            value=torch.arange(20, 28),
            rotation_base=3,
            track_adopted_ranges=True,
        )
    )
    assert step.result is not None
    assert step.result.rotation_tail_declined
    assert step.result.prefix_len == 8
    assert step.result.last_device_node == leaf
    assert step.result.adopted_ranges == {}
    assert step.actions == []
    assert not core.has_ongoing_insert()
    assert core.end_insert() == []
    assert core.is_full_device_evicted(leaf)
    assert core.rotation_base_of(leaf) == 1
    assert core.take_events() == []

    other = _pump_insert(
        core,
        InsertParams(
            key=RadixKey(tokens, extra_key="adapter", cache_salt="tenant-b"),
            value=torch.arange(20, 28),
            rotation_base=3,
        ),
    )
    assert not other.rotation_tail_declined
    assert core.rotation_base_of(other.last_device_node) == 3
    assert core.rotation_base_of(core.root_node_handle()) is None
    core.sanity_check([], [])


def _shared_test_storage_key_binding_matches_published_event_ids(
    backend, dynamo_format, is_eagle, salt, adapter
):
    """Hinted storage keys bind to the IDs each tree core publishes.

    With EAGLE, keys are bigrams: the matched prefix holds one raw token per
    bigram and the new key's raw tokens start with the shared boundary token.
    """
    lora_id = "a" * 32
    extra_key = None if adapter is None else "user-" + lora_id
    lora_names = KvEventLoraNames()
    if adapter is not None:
        lora_names.register(lora_id=lora_id, lora_name=adapter)
        lora_names.register(SimpleNamespace(extra_key=extra_key, lora_id=lora_id))
    core = _tree_core(
        backend,
        enable_kv_cache_events=True,
        page_size=2,
        dynamo_kv_event_format=dynamo_format,
        kv_event_lora_names=lora_names,
        is_eagle=is_eagle,
    )
    tokens = array("q", range(1, 9 + is_eagle))
    key = RadixKey(tokens, extra_key=extra_key, cache_salt=salt, is_bigram=is_eagle)
    _pump_insert(
        core, InsertParams(key=key, value=torch.arange(10, 18, dtype=torch.int64))
    )
    event_ids = [
        block_hash & ((1 << 64) - 1)
        for event in core.kv_events.take()
        if isinstance(event, BlockStored)
        for block_hash in event.block_hashes
    ]
    storage_keys = get_storage_hash_str(key, page_size=2)
    assert len(event_ids) == len(storage_keys) == 4
    if salt is None and adapter is None:
        # Un-namespaced hints carry no map; the event ID is the storage key's.
        assert event_ids == [int(page_key[:16], 16) for page_key in storage_keys]

    seed = core.kv_events.namespace_seed(extra_key, salt)
    for prefix_pages in range(4):
        split = 2 * prefix_pages
        binding = storage_key_to_event_hashes(
            RadixKey(
                tokens[split:],
                extra_key=extra_key,
                cache_salt=salt,
                is_bigram=is_eagle,
            ),
            2,
            tokens[:split].tolist(),
            storage_keys[prefix_pages - 1] if prefix_pages else None,
            namespace_seed=seed,
        )
        assert binding == dict(
            zip(storage_keys[prefix_pages:], event_ids[prefix_pages:])
        )


def _shared_test_swa_window_repair_preserves_full_slots_and_key_namespace(
    page_size, is_bigram
):
    core = _swa_tree_core(page_size=page_size, is_eagle=is_bigram)
    key = RadixKey(
        array("q", range(8 + is_bigram)),
        extra_key="adapter-a",
        cache_salt="tenant-a",
        is_bigram=is_bigram,
    )
    _pump_insert(
        core,
        InsertParams(
            key=key,
            value=torch.arange(10, 18, dtype=torch.int64),
            component_evicted_seqlens={ComponentType.SWA: 8},
        ),
    )
    assert core.swa_tombstone_ranges(key, 0, 8, component_type=ComponentType.SWA) == [
        (0, 8)
    ]
    values = torch.arange(50, 54, dtype=torch.int64)
    assert (
        core.attach_swa_window(key, 2, 6, values, component_type=ComponentType.SWA)
        == []
    )
    values.fill_(-1)

    # Slicing and namespace conversion must retain logical bigram positions.
    full_values = []
    for end in (2, 6, 8):
        _, node, _ = core.match_full_device_prefix(key[:end])
        full_values.extend(
            core.get_component_device_value(node, ComponentType.FULL).tolist()
        )
        swa = core.get_component_device_value(node, ComponentType.SWA)
        if end == 6:
            assert swa.tolist() == [50, 51, 52, 53]
        else:
            assert swa is None
    assert full_values == list(range(10, 18))
    assert core.swa_tombstone_ranges(key, 0, 8, component_type=ComponentType.SWA) == [
        (0, 2),
        (6, 8),
    ]
    assert core.swa_tombstone_ranges(key, 1, 7, component_type=ComponentType.SWA) == [
        (1, 2),
        (6, 7),
    ]
    for extra_key, cache_salt in (("adapter-b", "tenant-a"), ("adapter-a", "tenant-b")):
        other_key = RadixKey(
            key.token_ids,
            extra_key=extra_key,
            cache_salt=cache_salt,
            is_bigram=is_bigram,
        )
        assert (
            core.swa_tombstone_ranges(other_key, 0, 8, component_type=ComponentType.SWA)
            == []
        )
    assert core.full_evictable_size() == 8
    assert core_window_evictable(core) == 4
    core.sanity_check([], [])


def _shared_test_swa_window_repair_with_page_rounded_window(backend, is_bigram):
    core, _ = _swa_transfer_core(backend, page_size=4, window=5, is_eagle=is_bigram)
    key = RadixKey(
        array("q", range(16 + is_bigram)),
        extra_key="adapter-a",
        cache_salt="tenant-a",
        is_bigram=is_bigram,
    )
    full_values = torch.arange(10, 26, dtype=torch.int64)
    _pump_insert(
        core,
        InsertParams(
            key=key,
            value=full_values,
            component_evicted_seqlens={ComponentType.SWA: 16},
        ),
    )
    # A five-token window stages two four-token pages. Bigrams add one raw
    # boundary token but preserve the logical repair span [8, 16).
    ranges = core.swa_tombstone_ranges(key, 8, 16, component_type=ComponentType.SWA)
    assert ranges == [(8, 16)]
    assert (
        core.attach_swa_window(
            key, 8, 16, torch.arange(50, 58), component_type=ComponentType.SWA
        )
        == []
    )
    matched_len, leaf, _ = core.match_full_device_prefix(key)
    assert matched_len == 16
    assert torch.equal(
        core.collect_full_device_indices(leaf, core.root_node_handle()), full_values
    )
    assert core.get_component_device_value(leaf, ComponentType.SWA).tolist() == list(
        range(50, 58)
    )
    assert core.swa_tombstone_ranges(key, 0, 16, component_type=ComponentType.SWA) == [
        (0, 8)
    ]
    assert core.full_evictable_size() == 16
    assert core_window_evictable(core) == 8
    core.sanity_check([], [])


def _shared_test_tlru_repeated_tail_eviction_preserves_history(
    backend, tier, page_size, is_eagle
):
    core = _tlru_tree_core(
        backend, {"threshold": 6, "next_prompt_estimate": 2}, page_size, is_eagle
    )
    _tlru_insert(
        core,
        list(range(100, 108 + is_eagle)),
        list(range(200, 208)),
        tier,
    )
    for length in (2, 4, 6, 8):
        _tlru_insert(
            core, list(range(length + is_eagle)), list(range(10, 10 + length)), tier
        )

    # Four tokens are safe. A fresh eviction walk must retain the original
    # eight-token high-water mark and protect the shortened conversation.
    _assert_tlru_evicts_leaf(core, tier, [16, 17])
    _assert_tlru_evicts_leaf(core, tier, [14, 15])
    _assert_tlru_evicts_leaf(core, tier, list(range(200, 208)))
    core.sanity_check([], [])
