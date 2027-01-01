"""Real Gloo coverage for row-preserving CPU metadata exchange."""

import ast
import importlib.util
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

# Avoid initializing GPU communication backends for this CPU-only test.
_SOURCE = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/srt/distributed/cpu_metadata.py"
)
_spec = importlib.util.spec_from_file_location("cpu_metadata", _SOURCE)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
exchange = _module.try_recursive_doubling_rows
_SCHEDULER = _SOURCE.parents[1] / "managers/scheduler_components/dp_attn.py"
_node = next(
    node
    for node in ast.parse(_SCHEDULER.read_text()).body
    if isinstance(node, ast.FunctionDef) and node.name == "exchange_sync_rows"
)
_namespace = {
    "torch": torch,
    "all_gather_single": dist.all_gather_into_tensor,
    "try_recursive_doubling_rows": exchange,
}
# Exercise the real dispatcher without importing the model runner and kernels.
exec(
    compile(ast.Module(body=[_node], type_ignores=[]), str(_SCHEDULER), "exec"),
    _namespace,
)
dispatch = _namespace["exchange_sync_rows"]


class _RecordedGroup:
    def __init__(self, group):
        self.group = group
        self.sent_elements = []

    def __getattr__(self, name):
        return getattr(self.group, name)

    def send(self, tensors, peer, tag):
        self.sent_elements.append(sum(t.numel() for t in tensors))
        return self.group.send(tensors, peer, tag)


def _worker(rank, size, store, subgroup):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=30),
    )
    try:
        group = dist.new_group(list(range(1, size))) if subgroup else dist.group.WORLD
        if subgroup and rank == 0:
            return
        count = group.size()
        for dtype in (torch.int32, torch.int64):
            for width in (7, 16):
                for iteration in range(3):
                    # Every rank and field differs, including negative values.
                    row = torch.arange(width, dtype=dtype) - rank * 1000 + iteration
                    expected = torch.empty(count * width, dtype=dtype)
                    dist.all_gather_into_tensor(expected, row, group=group)
                    actual = torch.full_like(expected, -123)
                    enabled = exchange(actual, row, group)
                    if count > 2 and count & (count - 1) == 0:
                        assert enabled
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    else:
                        assert not enabled
                        assert bool((actual == -123).all())
                    actual.fill_(-123)
                    dispatch(actual, row, group)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if count > 2 and count & (count - 1) == 0:
                    recorded = _RecordedGroup(group)
                    actual.fill_(-123)
                    assert exchange(actual, row, recorded)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    assert recorded.sent_elements == [
                        width * (1 << step) for step in range(count.bit_length() - 1)
                    ]
                    assert sum(recorded.sent_elements) == width * (count - 1)
            # A non-leading rank can independently request full GC. Every row,
            # including that vote, must survive; TP0-only copies are incorrect.
            row = torch.zeros(16, dtype=dtype)
            row[14] = int(group.rank() == count - 1)
            expected = torch.empty(count * 16, dtype=dtype)
            dist.all_gather_into_tensor(expected, row, group=group)
            actual = torch.full_like(expected, -123)
            dispatch(actual, row, group)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert actual.view(count, 16)[:, 14].sum().item() == 1
    finally:
        dist.destroy_process_group()


class TestCpuMetadata(unittest.TestCase):
    def test_real_groups(self):
        for size, subgroup in (
            (1, False),
            (2, False),
            (3, False),
            (4, False),
            (8, False),
            (5, True),
        ):
            with self.subTest(
                size=size, subgroup=subgroup
            ), tempfile.TemporaryDirectory() as tmp:
                mp.spawn(
                    _worker,
                    args=(size, tmp + "/store", subgroup),
                    nprocs=size,
                    join=True,
                )

    def test_unsupported_inputs_do_not_modify_output(self):
        class Group:
            def size(self):
                return 4

            def name(self):
                return "gloo"

        for row, output in (
            (torch.zeros(7), torch.full((28,), -123.0)),
            (
                torch.zeros(7, dtype=torch.int64),
                torch.full((21,), -123, dtype=torch.int64),
            ),
            (
                torch.zeros(7, dtype=torch.int64),
                torch.full((28,), -123, dtype=torch.int32),
            ),
            (
                torch.zeros(129, dtype=torch.int64),
                torch.full((516,), -123, dtype=torch.int64),
            ),
            (
                torch.zeros(14, dtype=torch.int64)[::2],
                torch.full((28,), -123, dtype=torch.int64),
            ),
        ):
            self.assertFalse(exchange(output, row, Group()))
            self.assertTrue(bool((output == -123).all()))


if __name__ == "__main__":
    unittest.main()
