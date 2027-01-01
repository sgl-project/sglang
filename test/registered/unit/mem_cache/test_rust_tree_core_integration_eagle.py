"""Integration tests driving the real compiled Rust mem_cache extension."""

import hashlib
import sys
from array import array

import pytest
import torch

from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)

register_cpu_ci(est_time=13, suite="base-a-test-cpu")
register_cuda_ci(est_time=20, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="extra-a", runner_config="1-gpu-small-amd")

from sglang.srt.disaggregation.kv_events import (
    BlockStored,
    StorageMedium,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.rust_tree_core.extension import bindings as mem_cache
from sglang.srt.mem_cache.utils import (
    hash_str_to_int64,
)
from sglang.test.rust_tree_core_integration_utils import (
    _bigram_key,
    _bigram_tree_core,
    _insert,
    _path_indices,
    _pump_insert,
    _shared_test_backup_and_prefetch_storage_identities_match_across_tree_cores,
    _shared_test_failed_adjustments_preserve_accounting_and_tree,
    _shared_test_hash_boundary_preserves_wide_multimodal_tokens,
    _shared_test_host_only_and_root_adjustments_are_noops,
    _shared_test_media_query_identity_survives_partial_matches_and_node_splits,
    _shared_test_path_order_namespaces_and_detached_snapshots,
    _shared_test_rotation_decline_precedes_host_restore_and_respects_namespaces,
    _shared_test_storage_key_binding_matches_published_event_ids,
    _shared_test_swa_window_repair_preserves_full_slots_and_key_namespace,
    _shared_test_swa_window_repair_with_page_rounded_window,
    _shared_test_tlru_repeated_tail_eviction_preserves_history,
    _tree_core,
)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("page_size", [1, 4, 16])
@pytest.mark.parametrize("is_eagle", [True])
def test_media_query_identity_survives_partial_matches_and_node_splits(
    backend, page_size, is_eagle
):
    return _shared_test_media_query_identity_survives_partial_matches_and_node_splits(
        backend=backend, page_size=page_size, is_eagle=is_eagle
    )


@pytest.mark.parametrize("is_eagle", [True])
def test_rotation_decline_precedes_host_restore_and_respects_namespaces(is_eagle):
    return _shared_test_rotation_decline_precedes_host_restore_and_respects_namespaces(
        is_eagle=is_eagle
    )


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("tier", ["device", "host"])
@pytest.mark.parametrize("page_size", [1, 2])
@pytest.mark.parametrize("is_eagle", [True])
def test_tlru_repeated_tail_eviction_preserves_history(
    backend, tier, page_size, is_eagle
):
    return _shared_test_tlru_repeated_tail_eviction_preserves_history(
        backend=backend, tier=tier, page_size=page_size, is_eagle=is_eagle
    )


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("is_eagle", [True], ids=["bigram"])
def test_path_order_namespaces_and_detached_snapshots(backend, is_eagle):
    return _shared_test_path_order_namespaces_and_detached_snapshots(
        backend=backend, is_eagle=is_eagle
    )


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("is_eagle", [True], ids=["bigram"])
def test_host_only_and_root_adjustments_are_noops(backend, is_eagle):
    return _shared_test_host_only_and_root_adjustments_are_noops(
        backend=backend, is_eagle=is_eagle
    )


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("is_eagle", [True], ids=["bigram"])
@pytest.mark.parametrize("locked", [False, True], ids=["evictable", "protected"])
def test_failed_adjustments_preserve_accounting_and_tree(backend, is_eagle, locked):
    return _shared_test_failed_adjustments_preserve_accounting_and_tree(
        backend=backend, is_eagle=is_eagle, locked=locked
    )


@pytest.mark.parametrize("is_bigram", [True])
def test_hash_boundary_preserves_wide_multimodal_tokens(is_bigram):
    return _shared_test_hash_boundary_preserves_wide_multimodal_tokens(
        is_bigram=is_bigram
    )


@pytest.mark.parametrize("dynamo_format", [False, True])
@pytest.mark.parametrize("is_eagle", [True])
@pytest.mark.parametrize(
    "salt, request_salt, adapter",
    [
        (None, None, None),
        ("tenant-a", "tenant-a", None),
        (None, None, "adapter-a"),
        ("tenant-a", "tenant-a", "adapter-a"),
        # A multimodal namespace keeps the caller's own salt, or its absence.
        ("sglang-mm-v1:00", "tenant-a", None),
        ("sglang-mm-v1:00", None, "adapter-a"),
    ],
)
def test_backup_and_prefetch_storage_identities_match_across_tree_cores(
    dynamo_format, is_eagle, salt, request_salt, adapter
):
    return _shared_test_backup_and_prefetch_storage_identities_match_across_tree_cores(
        dynamo_format=dynamo_format,
        is_eagle=is_eagle,
        salt=salt,
        request_salt=request_salt,
        adapter=adapter,
    )


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("dynamo_format", [False, True])
@pytest.mark.parametrize("is_eagle", [True])
@pytest.mark.parametrize(
    "salt, adapter",
    [
        (None, None),
        ("tenant-a", None),
        (None, "adapter-a"),
        ("tenant-a", "adapter-a"),
    ],
)
def test_storage_key_binding_matches_published_event_ids(
    backend, dynamo_format, is_eagle, salt, adapter
):
    return _shared_test_storage_key_binding_matches_published_event_ids(
        backend=backend,
        dynamo_format=dynamo_format,
        is_eagle=is_eagle,
        salt=salt,
        adapter=adapter,
    )


def test_salted_eagle_events_match_the_bigram_hash_contract():
    core = _tree_core(enable_kv_cache_events=True, page_size=2, is_eagle=True)
    raw_tokens = array("q", [1, 2, 3, 4, 5])
    key = RadixKey(raw_tokens, cache_salt="tenant-a", is_bigram=True)
    _pump_insert(
        core,
        InsertParams(
            key=key,
            value=torch.tensor([10, 11, 12, 13], dtype=torch.int64),
        ),
    )
    seed = hashlib.sha256(b"sglang-cache-salt-v1\0tenant-a").hexdigest()
    hashes = [
        hash_str_to_int64(value)
        for value in mem_cache.get_hash_str(raw_tokens, seed, 2, is_bigram=True)
    ]
    assert core.take_events() == [
        BlockStored(
            block_hashes=hashes,
            parent_block_hash=None,
            token_ids=[(1, 2), (2, 3), (3, 4), (4, 5)],
            block_size=2,
            lora_id=None,
            medium=StorageMedium.GPU,
            cache_salt="tenant-a",
        )
    ]


def test_buffer_backup_snapshot_preserves_bigram_keys():
    core = _tree_core(is_eagle=True)
    core.enable_storage = True
    inserted = _insert(core, [1, 2, 3], [10, 11])

    snapshot = core.snapshot_buffer_backup(
        inserted.last_device_node, pass_prefix_keys=False
    )
    assert snapshot.key.token_ids == array("q", [1, 2, 3])
    assert snapshot.key.is_bigram


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("is_bigram", [True])
def test_swa_window_repair_with_page_rounded_window(backend, is_bigram):
    return _shared_test_swa_window_repair_with_page_rounded_window(
        backend=backend, is_bigram=is_bigram
    )


@pytest.mark.parametrize("page_size", [1, 2])
@pytest.mark.parametrize("is_bigram", [True])
def test_swa_window_repair_preserves_full_slots_and_key_namespace(page_size, is_bigram):
    return _shared_test_swa_window_repair_preserves_full_slots_and_key_namespace(
        page_size=page_size, is_bigram=is_bigram
    )


def test_bigram_insert_then_a_longer_match_returns_the_inserted_prefix():
    core = _bigram_tree_core()
    # 4 raw tokens = 3 bigram atoms, so the value carries 3 indices.
    result = _pump_insert(
        core,
        InsertParams(
            key=_bigram_key([1, 2, 3, 4]),
            value=torch.tensor([10, 11, 12], dtype=torch.int64),
        ),
    )
    assert result.prefix_len == 0
    matched = core.match_prefix(MatchPrefixParams(key=_bigram_key([1, 2, 3, 4, 5])))
    assert _path_indices(core, matched.last_device_node).tolist() == [10, 11, 12]


def test_bigram_match_diverges_on_the_pair_not_the_token():
    core = _bigram_tree_core()
    _pump_insert(
        core,
        InsertParams(
            key=_bigram_key([1, 2, 3, 4]),
            value=torch.tensor([10, 11, 12], dtype=torch.int64),
        ),
    )
    # (1, 2) matches; (2, 9) diverges from (2, 3) despite the shared token 2.
    matched = core.match_prefix(MatchPrefixParams(key=_bigram_key([1, 2, 9])))
    assert _path_indices(core, matched.last_device_node).tolist() == [10]


def test_bigram_insert_truncates_a_raw_length_value_to_the_bigram_count():
    core = _bigram_tree_core()
    result = _pump_insert(
        core,
        InsertParams(
            key=_bigram_key([1, 2, 3]),
            value=torch.tensor([10, 11, 12], dtype=torch.int64),
        ),
    )
    assert result.prefix_len == 0
    matched = core.match_prefix(MatchPrefixParams(key=_bigram_key([1, 2, 3])))
    assert _path_indices(core, matched.last_device_node).tolist() == [10, 11]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
