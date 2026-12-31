import ast
import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.disaggregation.role_switch.local.role_switch_config import (
    local_role_switch_enabled,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.mark.parametrize("enabled", [False, True])
def test_config_reads_disagg_bag(enabled):
    with patch(
        "sglang.srt.disaggregation.role_switch.local.role_switch_config.get_disagg",
        return_value=SimpleNamespace(pd_role_switch_local=enabled),
    ):
        assert local_role_switch_enabled() is enabled


@pytest.mark.parametrize("error", [AttributeError, ValueError])
def test_unpublished_context_is_off(error):
    with patch(
        "sglang.srt.disaggregation.role_switch.local.role_switch_config.get_disagg",
        side_effect=error,
    ):
        assert not local_role_switch_enabled()


def test_missing_leaf_is_off():
    with patch(
        "sglang.srt.disaggregation.role_switch.local.role_switch_config.get_disagg",
        return_value=SimpleNamespace(),
    ):
        assert not local_role_switch_enabled()


def test_primitive_schema_has_no_feature_imports():
    from sglang.srt.arg_groups.fields import disagg

    source = inspect.getsource(disagg)
    tree = ast.parse(source)
    imports = [
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    ]
    assert not any("role_switch" in (name or "") for name in imports)
    annotations = disagg.Disagg.__annotations__
    assert "Optional[str]" in annotations["pd_role_switch_config"]
    assert "Optional[str]" in annotations["pd_role_switch_controller_config"]


def test_no_runtime_flag_projection():
    from sglang.srt.runtime_context import Flags

    assert "pd_role_switch_local" not in Flags.__struct_fields__


@pytest.mark.parametrize(
    "module_name",
    ["deepseek_v4", "deepseek_v4_boundary", "deepseek_v4_platform_stage"],
)
def test_model_seams_do_not_import_feature_modules(module_name):
    import importlib.util

    spec = importlib.util.find_spec(f"sglang.srt.models.{module_name}")
    from pathlib import Path

    tree = ast.parse(Path(spec.origin).read_text())
    imports = [
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    ]
    assert not any("role_switch" in (name or "") for name in imports)
    assert "sglang.srt.mem_cache.page_interleave" not in imports


def test_capability_advertisement_is_versioned_single_instance():
    from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
        advertisement,
    )

    data = advertisement()
    assert data["wire_version"] == "1"
    assert data["single_instance"] is True
    assert data["kv_movement"] == "in_place"
    assert data["snapshot_ranks"] == [0, 1, 2, 3]
    assert data["roles"]["prefill"]["attn_cp_size"] == 4
    assert data["roles"]["decode"]["attn_dp_size"] == 4


def test_internal_state_includes_role_switch_advertisement():
    import asyncio

    from sglang.srt.disaggregation.role_switch.local import tokenizer_hooks

    async def original(manager):
        return [{}]

    states = asyncio.run(
        tokenizer_hooks.internal(original, SimpleNamespace(role_switch_controller=None))
    )
    assert states[0]["role_switch"]["wire_version"] == "1"
    assert states[0]["role_switch"]["single_instance"] is True
    assert "role_switch_controller" not in states[0]


def test_local_queue_kinds_are_not_upstream_enum_members():
    from sglang.srt.disaggregation.role_switch.local.request_list import LocalListKind
    from sglang.srt.managers.scheduler_components.request_list import PD_KINDS, ListKind

    assert not isinstance(LocalListKind.CARRY, ListKind)
    assert set(LocalListKind).isdisjoint(PD_KINDS)
    assert not hasattr(ListKind, "PD_CARRY")
    assert not hasattr(ListKind, "PD_PENDING_PREFILL")


def test_feature_ipc_types_are_absent_from_core():
    from sglang.srt.managers import io_struct

    for name in (
        "PdRoleSwitchControlReq",
        "PdRoleSwitchControlOutput",
        "PdRoleSwitchSnapshotOutput",
        "PdRoleSwitchLocalAbortOutput",
    ):
        assert not hasattr(io_struct, name)
    assert "expected_old_role" not in io_struct.PdRoleSwitchReqInput.__struct_fields__


def test_neutral_completion_and_send_seams():
    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin

    source = inspect.getsource(SchedulerDisaggregationPrefillMixin)
    assert "completion_consumed = self.checkpoint_disagg_prefill(req)" in source
    assert "self.prefill_checkpoint_needs_result_metadata(req)" in source
    assert "self.can_send_prefill_chunk(req)" in source
    assert not any(
        name in source
        for name in (
            "sglang.srt.disaggregation.role_switch.local",
            "disagg_carry_queue",
            "cp_dp_role_switch_enabled",
        )
    )


def test_upstream_list_kind_integer_stability():
    from sglang.srt.managers.scheduler_components.request_list import ListKind

    upstream = (
        "WAITING",
        "DECODING",
        "CHUNKED",
        "PD_BOOTSTRAP",
        "PD_ROOM_WAITERS",
        "PREFILL_LAUNCHED",
        "PD_SENDING",
        "PD_PREALLOC",
        "PD_RETRACTED",
        "PD_HELD",
        "PD_RECEIVING",
        "PD_RELEASING",
        "PD_OFFLOADING",
        "HISPARSE_STAGING",
        "GRAMMAR",
        "DLLM",
        "UOCR_PARKED",
        "UOCR_RELEASED",
        "DEFERRED",
    )
    assert [getattr(ListKind, name).value for name in upstream] == list(range(1, 20))


def test_page_interleave_dead_apis_stay_deleted():
    from sglang.srt.mem_cache.allocator.page_interleave import (
        PageInterleavePoolAllocator,
    )
    from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin

    assert not hasattr(PageInterleavePoolAllocator, "set_shard_size")
    assert not hasattr(PageInterleaveKVPoolMixin, "relayout_shard")
    with pytest.raises(AssertionError, match="shard_size > 1"):
        PageInterleavePoolAllocator(
            size=8,
            physical_page_size=1,
            dtype=None,
            device="cpu",
            shard_size=1,
            kvcache=None,
            need_sort=False,
        )
    with pytest.raises(NotImplementedError, match="does not support decode"):
        PageInterleavePoolAllocator.alloc_decode(object(), None, None, None)


def test_role_switch_reads_only_core_scheduler_attributes():
    """Every ``scheduler.X`` read in role_switch must exist on the Scheduler.

    A core-side rename reaches us as an AttributeError on the first real
    request, and CPU fakes hide it whenever they still supply the old field.
    The contract is cheap to check statically, so it is checked here instead.
    """
    import pathlib

    import sglang
    import sglang.srt.disaggregation.role_switch as role_switch_pkg

    role_root = pathlib.Path(role_switch_pkg.__file__).parent
    srt = pathlib.Path(sglang.__file__).parent / "srt"
    core_roots = (srt / "managers", srt / "disaggregation")

    def trees(root, skip=None):
        for path in root.rglob("*.py"):
            if skip is not None and skip in path.parents:
                continue
            yield ast.parse(path.read_text(), filename=str(path))

    reads, written = set(), set()
    for tree in trees(role_root):
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "scheduler"
            ):
                continue
            (reads if isinstance(node.ctx, ast.Load) else written).add(node.attr)

    # Anything the core Scheduler (and its mixins/helpers) defines: instance
    # assignments, methods, and module-level names.  Over-approximating the core
    # side is safe; under-approximating it is not.
    defined = set()
    for root in core_roots:
        for tree in trees(root, skip=role_root):
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "self"
                    and not isinstance(node.ctx, ast.Load)
                ):
                    defined.add(node.attr)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defined.add(node.name)
                elif isinstance(node, ast.AnnAssign) and isinstance(
                    node.target, ast.Name
                ):
                    defined.add(node.target.id)

    unknown = sorted(reads - written - defined)
    assert not unknown, (
        "role_switch reads Scheduler attributes core does not define: "
        f"{unknown}; rename the call sites or re-check the core contract"
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
