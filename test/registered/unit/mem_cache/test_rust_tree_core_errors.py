"""Native bindings report panics as Python errors and reject poisoned reuse."""

import sys
from array import array

import pytest
import torch

from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture(params=["production", "inspection"])
def core_class(request):
    if request.param == "inspection":
        from sglang.test.kits.unified_radix_cache.rust_unified_tree_core_inspector import (
            RustUnifiedTreeCoreInspector,
        )

        return RustUnifiedTreeCoreInspector
    return RustUnifiedTreeCore


def _params(**overrides):
    params = dict(
        disable=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        page_size=1,
        tree_slots=tree_slots_of((ComponentType.FULL,)),
    )
    params.update(overrides)
    return CacheInitParams(**params)


def _raw_binding(core_class, is_eagle=False, slots=((0, "token"),), **overrides):
    native = core_class._bindings
    binding_class = (
        native.RustBigramUnifiedTreeCoreBinding
        if is_eagle
        else native.RustUnifiedTreeCoreBinding
    )
    overrides.setdefault("empty_device_indices", torch.empty(0, dtype=torch.int64))
    return binding_class(native.TreeCoreInitParamsBinding(**overrides), list(slots))


@pytest.mark.parametrize("is_eagle", [False, True])
@pytest.mark.parametrize("mutation", ["reorder", "duplicate", "past_end", "short_key"])
@pytest.mark.parametrize(
    "operation",
    ["match", "full_match", "swa_ranges", "swa_attach", "insert", "begin_insert"],
)
def test_native_calls_revalidate_mutated_media_boundaries(
    core_class, is_eagle, mutation, operation
):
    """Malformed mutable params must neither retag cached KV nor alter SWA slots."""
    core = core_class(
        _params(
            is_eagle=is_eagle,
            enable_media_prefix=True,
            sliding_window_size=4,
            tree_slots=tree_slots_of((ComponentType.FULL, ComponentType.SWA), window=4),
        )
    )
    native, binding = core._bindings, core._binding
    tokens = array("q", range(4 + is_eagle))
    boundaries = [(2, b"a" * 32)]
    values = torch.arange(10, 14, dtype=torch.int64)
    inserted = binding.insert(
        native.InsertParamsBinding(
            tokens, values, media_boundaries=boundaries, swa_evicted_seqlen=4
        )
    )
    query = native.MatchParamsBinding(tokens, media_boundaries=boundaries)
    if operation in ("insert", "begin_insert"):
        params = native.InsertParamsBinding(tokens, values, media_boundaries=boundaries)
    else:
        params = native.MatchParamsBinding(tokens, media_boundaries=boundaries)
    if mutation == "short_key":
        params.key = [0, 1]
    else:
        offsets = {
            "reorder": (1, 0),
            "duplicate": (0, 0),
            "past_end": (len(tokens),),
        }[mutation]
        params.media_boundaries = [(offset, b"a" * 32) for offset in offsets]
    calls = {
        "match": (binding.match_prefix, (params,)),
        "full_match": (binding.match_full_device_prefix, (params,)),
        "swa_ranges": (binding.swa_tombstone_ranges, (params, 0, 4)),
        "swa_attach": (binding.attach_swa_window, (params, 0, 4, values)),
        "insert": (binding.insert, (params,)),
        "begin_insert": (binding.begin_insert, (params,)),
    }
    call, args = calls[operation]
    with pytest.raises(ValueError, match="media identity offsets must increase"):
        call(*args)

    # rejection must precede tree mutation or a resumable insert becoming active
    assert not binding.has_ongoing_insert()
    assert binding.full_evictable_size() == 4
    assert core.component_evictable_size(ComponentType.SWA) == 0
    assert binding.match_full_device_prefix(query)[0] == 4
    assert (
        binding.collect_full_device_indices(
            inserted.last_device_node, binding.root_node_handle(None)
        ).tolist()
        == values.tolist()
    )
    assert binding.swa_tombstone_ranges(query, 0, 4) == [(0, 4)]

    # valid operations still work after rejecting malformed params
    assert binding.attach_swa_window(query, 0, 4, values) == []
    assert binding.match_prefix(query).device_prefix_len == 4
    assert binding.swa_tombstone_ranges(query, 0, 4) == []
    core.sanity_check([], [])


@pytest.mark.parametrize("is_eagle", [False, True])
@pytest.mark.parametrize("raw_binding", [False, True])
def test_native_panic_is_catchable_and_poisoned_core_stays_unusable(
    core_class, is_eagle, raw_binding
):
    core = (
        _raw_binding(core_class, is_eagle)
        if raw_binding
        else core_class(_params(is_eagle=is_eagle))
    )
    root = core.root_node_handle()

    # Catch Exception just as the scheduler's terminal error handler does.
    # This trips a real native invariant while the binding owns the mutex.
    with pytest.raises(Exception, match="Rust TreeCore panicked") as caught:
        core.build_backup_spec(root)
    assert type(caught.value) is RuntimeError
    assert caught.value.__cause__ is None

    for operation in (core.root_node_handle, core.reset):
        with pytest.raises(RuntimeError, match="Rust TreeCore mutex poisoned"):
            operation()
    with pytest.raises(RuntimeError, match="Rust TreeCore mutex poisoned"):
        if raw_binding:
            core.set_is_write_back(True)
        else:
            core.is_write_back = True


@pytest.mark.parametrize("is_eagle", [False, True])
def test_actual_native_constructor_panic_is_runtime_error(core_class, is_eagle):
    # The raw binding validates window presence; the native SWA constructor
    # asserts positivity. Exercise that actual panic without a Python mock.
    with pytest.raises(RuntimeError, match="swa_sliding_window_size must be positive"):
        _raw_binding(
            core_class,
            is_eagle,
            slots=((0, "token"), (1, "window")),
            swa_sliding_window_size=0,
        )
    assert _raw_binding(core_class, is_eagle).root_node_handle() == 0


def test_typed_native_constructor_error_is_preserved(core_class):
    with pytest.raises(ValueError, match="page_size must be at least 1") as caught:
        core_class(_params(page_size=0))
    assert caught.value.__cause__ is None


def test_typed_native_method_error_does_not_poison_the_core(core_class):
    binding = _raw_binding(core_class)
    with pytest.raises(KeyError):
        binding.get_node_key_lengths([999])
    assert binding.root_node_handle() == 0
    binding.set_is_write_back(True)
    assert binding.is_write_back() is True


@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt, SystemExit])
def test_python_argument_errors_pass_through_unchanged(core_class, error_type):
    original = error_type("leave unchanged")

    class FailingIndex:
        def __index__(self):
            raise original

    binding = _raw_binding(core_class)
    with pytest.raises(error_type) as caught:
        binding.set_write_through_threshold(FailingIndex())
    assert caught.value is original
    assert binding.root_node_handle() == 0


@pytest.mark.parametrize("is_eagle", [False, True])
@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_empty_indices_keep_the_prototype_device(core_class, is_eagle, device):
    prototype = torch.empty(0, dtype=torch.int64, device=device)
    core = _raw_binding(core_class, is_eagle, empty_device_indices=prototype)
    for reset in (False, True):
        if reset:
            core.reset()
        root = core.root_node_handle()
        indices = core.collect_full_device_indices(root, root)
        assert indices.shape == (0,)
        assert indices.dtype == torch.int64
        assert indices.device == prototype.device


@pytest.mark.parametrize(
    "shape,dtype", [((1,), torch.int64), ((0, 1), torch.int64), ((0,), torch.float32)]
)
def test_invalid_empty_indices_are_rejected(core_class, shape, dtype):
    with pytest.raises(ValueError, match="empty 1-D int64"):
        _raw_binding(core_class, empty_device_indices=torch.empty(shape, dtype=dtype))


@pytest.mark.parametrize("is_eagle", [False, True])
def test_wrong_device_errors_leave_the_core_usable(core_class, is_eagle):
    core = _raw_binding(core_class, is_eagle)
    native = core_class._bindings
    wrong = torch.empty(2, dtype=torch.int64, device="meta")
    params = native.InsertParamsBinding(key=array("q", [1, 2]), value=wrong)
    with pytest.raises(ValueError, match="does not match the tree core device"):
        core.insert(params)
    with pytest.raises(ValueError, match="does not match the tree core device"):
        core.set_component_device_value(core.root_node_handle(), 0, wrong)
    match = native.MatchParamsBinding(array("q", [1, 2]))
    with pytest.raises(ValueError, match="does not match the tree core device"):
        core.attach_swa_window(match, 0, 2, wrong)
    assert core.root_node_handle() == 0
    assert core.collect_full_device_indices(0, 0).numel() == 0
    params.value = torch.tensor([10, 11], dtype=torch.int64)
    core.insert(params)
    result = core.match_prefix(match)
    indices = core.collect_full_device_indices(
        result.last_device_node_id, core.root_node_handle()
    )
    assert indices.tolist() == [10, 11][: 1 if is_eagle else 2]


@pytest.mark.parametrize("is_eagle", [False, True])
def test_borrowed_match_key_reads_the_callers_buffer_in_place(core_class, is_eagle):
    core = _raw_binding(core_class, is_eagle)
    native = core_class._bindings
    token_ids = array("q", [1, 2, 3, 4])
    core.insert(
        native.InsertParamsBinding(
            key=token_ids, value=torch.tensor([10, 11, 12, 13], dtype=torch.int64)
        )
    )

    copied = native.MatchParamsBinding(token_ids)
    borrowed = native.MatchParamsBinding(token_ids, borrow_key=True)
    # A read-only view is enough: the binding never writes to the key.
    capped = native.MatchParamsBinding(
        memoryview(token_ids).toreadonly()[:2], borrow_key=True
    )

    assert borrowed.key == copied.key == [1, 2, 3, 4]
    assert capped.key == [1, 2]
    expected = core.match_prefix(copied)
    assert (
        core.match_prefix(borrowed).last_device_node_id == expected.last_device_node_id
    )
    assert core.match_full_device_prefix(borrowed) == core.match_full_device_prefix(
        copied
    )
    assert core.match_full_device_prefix(capped)[0] == (1 if is_eagle else 2)

    # A borrowed key keeps a buffer export, so the array cannot be resized
    # under it; a copied key holds nothing.
    with pytest.raises(BufferError):
        token_ids.append(5)
    del capped
    borrowed.key = [7, 8]
    assert borrowed.key == [7, 8]
    token_ids.append(5)


def test_borrowed_match_key_accepts_an_empty_key(core_class):
    native = core_class._bindings
    assert native.MatchParamsBinding(array("q"), borrow_key=True).key == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
