"""Ulysses all-to-all under compile: one graph through an opaque op that
reaches the SP group by name; the group's exchange uses pynccl when it has one."""

import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.distributed import group_coordinator
from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
    SequenceParallelGroupCoordinator,
)
from sglang.multimodal_gen.runtime.layers.attention.parallel import usp as usp_mod
from sglang.test.test_utils import CustomTestCase

_USP = "sglang.multimodal_gen.runtime.layers.attention.parallel.usp"


class _SPGroup(SimpleNamespace):
    """Weak-referenceable, as the op registry holds groups by weak reference."""

    def _ulysses_all_to_all_out_of_place(self, tensor):
        return SequenceParallelGroupCoordinator._ulysses_all_to_all_out_of_place(
            self, tensor
        )


class _FakePynccl:
    """Stands in for the NCCL communicator Dynamo must not trace."""

    disabled = False

    def __init__(self):
        self.streams = []

    def all_to_all_single(self, output, input_, stream=None):
        self.streams.append(stream)
        output.copy_(input_ * 2)


def _sp_group(name: str, *, pynccl=None) -> _SPGroup:
    group = _SPGroup(
        unique_name=name,
        ulysses_group=SimpleNamespace(),
        ulysses_shm_handle=None,
        ulysses_all_to_all_op_group=name,
        device_communicator=SimpleNamespace(pynccl_comm=pynccl),
    )
    group_coordinator._groups[name] = weakref.ref(group)
    return group


class TestCompiledUlyssesAllToAll(CustomTestCase):
    def test_compiled_exchange_is_one_graph(self):
        group = _sp_group("sp:compiled", pynccl=_FakePynccl())
        with patch(f"{_USP}.get_sp_group", lambda: group):
            compiled = torch.compile(
                usp_mod._usp_all_to_all_single, fullgraph=True, backend="eager"
            )
            out = compiled(torch.empty(4, 8, device="meta"))

        self.assertEqual(out.shape, (4, 8))

    def test_op_leaves_its_input_untouched(self):
        schema = torch.ops.sglang.diffusion_ulysses_all_to_all.default._schema
        self.assertFalse(
            any(a.alias_info and a.alias_info.is_write for a in schema.arguments)
        )

    @unittest.skipUnless(torch.cuda.is_available(), "the op is registered for CUDA")
    def test_op_reaches_the_group_by_name(self):
        group = _sp_group("sp:dispatch", pynccl=_FakePynccl())
        x = torch.ones(4, device="cuda")

        out = torch.ops.sglang.diffusion_ulysses_all_to_all(x, group.unique_name)

        torch.testing.assert_close(out, x * 2)
        torch.testing.assert_close(x, torch.ones(4, device="cuda"))

    @unittest.skipUnless(torch.cuda.is_available(), "pynccl runs on a CUDA stream")
    def test_out_of_place_exchange_uses_pynccl_on_the_current_stream(self):
        pynccl = _FakePynccl()
        group = _sp_group("sp:pynccl", pynccl=pynccl)
        x = torch.ones(4, device="cuda")
        side = torch.cuda.Stream()

        with torch.cuda.stream(side):
            out = group._ulysses_all_to_all_out_of_place(x)
        torch.cuda.synchronize()

        torch.testing.assert_close(out, torch.full((4,), 2.0, device="cuda"))
        torch.testing.assert_close(x, torch.ones(4, device="cuda"))
        self.assertEqual(pynccl.streams, [side])

    def test_out_of_place_exchange_falls_back_to_torch_distributed(self):
        group = _sp_group("sp:fallback", pynccl=None)
        x = torch.ones(4)

        with patch.object(
            group_coordinator.torch.distributed,
            "all_to_all_single",
            side_effect=lambda output, input_, group: output.copy_(input_ * 3),
        ):
            out = group._ulysses_all_to_all_out_of_place(x)

        torch.testing.assert_close(out, torch.full((4,), 3.0))
        torch.testing.assert_close(x, torch.ones(4))

    def test_eager_exchange_keeps_the_existing_path(self):
        group = _sp_group("sp:eager", pynccl=_FakePynccl())
        x = torch.ones(4)

        with (
            patch(f"{_USP}.get_sp_group", lambda: group),
            patch(f"{_USP}.current_platform.is_cpu", return_value=False),
            patch.object(
                usp_mod.torch.distributed,
                "all_to_all_single",
                side_effect=lambda output, input_, group: output.copy_(input_ * 5),
            ) as a2a,
        ):
            out = usp_mod._usp_all_to_all_single(x)

        a2a.assert_called_once()
        torch.testing.assert_close(out, torch.full((4,), 5.0))


if __name__ == "__main__":
    unittest.main()
