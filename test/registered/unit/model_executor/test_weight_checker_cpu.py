"""WeightChecker checksum on a non-CUDA device (CPU stands in for TPU)."""

import hashlib
import unittest
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.hardware_backend.npu.dsv4.engram_host_uva import NpuHostInt8Engram
from sglang.srt.model_executor.weight_checker import ChecksumInfo, WeightChecker
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestChecksumWithoutCuda(CustomTestCase):
    def test_engram_mapped_addresses_survive_reset_and_reload(self):
        """Reloading checkpoint weights must preserve both live mapping addresses."""
        model = nn.Module()
        # Stand in for the Ascend allocation with two CPU address tables.
        with patch.object(NpuHostInt8Engram, "__init__", nn.Module.__init__):
            table = model.table = NpuHostInt8Engram()
        table.register_buffer("weight_bases", torch.tensor([4096]), persistent=False)
        table.register_buffer("scale_bases", torch.tensor([8192]), persistent=False)
        # An unrelated checkpoint buffer at the old hard-coded path participates.
        model.npu_host_table = nn.Module()
        model.npu_host_table.register_buffer("weight_bases", torch.tensor([123]))
        checkpoint = {name: buf.clone() for name, buf in model.state_dict().items()}

        with published_topology():
            checker = WeightChecker(get_model=lambda: model)
            checker.handle("reset_tensors", role="target")
            model.load_state_dict(checkpoint)
            self.assertEqual(table.weight_bases.item(), 4096)
            self.assertEqual(table.scale_bases.item(), 8192)
            for action in ("checksum", "raw_checksum"):
                with self.subTest(action=action):
                    result = checker.handle(action, role="target")
                    self.assertEqual(
                        set(result["checksums"]), {"npu_host_table.weight_bases"}
                    )

    def test_checksum_does_not_require_cuda(self):
        """The checksum action must work on hosts without CUDA, e.g. TPU engines
        checked by an RL trainer after every weight update."""
        model = nn.Linear(4, 4)
        enter_scope(self, published_topology())
        checker = WeightChecker(get_model=lambda: model)
        with patch.object(
            torch.cuda, "synchronize", side_effect=RuntimeError("no CUDA device")
        ):
            out = checker.handle("checksum", role="target")
        info = ChecksumInfo.model_validate(out)
        self.assertEqual(set(info.checksums), {"weight", "bias"})


class TestRawChecksumWithoutCuda(CustomTestCase):
    def test_raw_checksum_includes_loaded_buffers(self) -> None:
        """Hash persistent buffers while excluding derived rotary caches."""
        for names in (None, ["layer_scalar"]):
            with self.subTest(names=names):
                model = nn.Linear(2, 2)
                scalar = torch.tensor([1.5])
                model.register_buffer("layer_scalar", scalar)
                model.register_buffer("cos_sin_cache", torch.ones(2), persistent=False)
                with published_topology():
                    checker = WeightChecker(get_model=lambda: model)
                    result = checker.handle(
                        action="raw_checksum", names=names, role="target"
                    )

                expected_names = (
                    {"weight", "bias", "layer_scalar"} if names is None else set(names)
                )
                self.assertEqual(set(result["checksums"]), expected_names)
                self.assertEqual(
                    result["checksums"]["layer_scalar"],
                    hashlib.sha256(
                        scalar.view(torch.uint8).numpy().tobytes()
                    ).hexdigest(),
                )

    def test_missing_names_report_runner_and_all_missing_tensors(self) -> None:
        """Report unavailable names explicitly instead of leaking a bare KeyError."""
        with published_topology():
            checker = WeightChecker(get_model=lambda: nn.Linear(2, 2))
            with self.assertRaisesRegex(
                ValueError, "draft runner.*missing_a.*missing_b"
            ):
                checker.handle(
                    action="raw_checksum",
                    names=["weight", "missing_b", "missing_a"],
                    role="draft",
                )


class _DerivedWeights(nn.Module):
    """A layer that, like MLA attention, serves from tensors it derives from its parameter."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(2, 2)
        self.register_buffer("cos_sin_cache", torch.ones(2), persistent=False)
        self.w_kc = self.proj.weight.detach().clone()
        self.kernel_scales = (torch.ones(2), torch.zeros(1))
        self.caches = {"fp32": torch.full((2,), 3.0)}
        self.kernel_view = self.proj.weight.data
        self.kernel_layout = self.proj.weight.data.t()
        self.note = "not a tensor"


class TestKernelStateChecksumWithoutCuda(CustomTestCase):
    def _checksums(self, model: nn.Module, action: str) -> dict:
        with published_topology():
            checker = WeightChecker(get_model=lambda: model)
            return checker.handle(action=action, role="target")["checksums"]

    def test_it_covers_tensors_a_module_holds_outside_parameters_and_buffers(
        self,
    ) -> None:
        """Derived tensors are hashed under their attribute path; an alias of a parameter is hashed once,
        and another view of its storage is hashed in that view's layout."""
        model = nn.Sequential(_DerivedWeights())

        checksums = self._checksums(model, "kernel_state_checksum")

        self.assertEqual(
            set(checksums),
            {
                "0.proj.weight",
                "0.proj.bias",
                "0.w_kc",
                "0.kernel_scales.0",
                "0.kernel_scales.1",
                "0.caches.fp32",
                "0.kernel_layout",
            },
        )
        self.assertEqual(
            checksums["0.w_kc"],
            hashlib.sha256(
                model[0].w_kc.view(torch.uint8).numpy().tobytes()
            ).hexdigest(),
        )

    def test_a_stale_derived_tensor_changes_it_but_not_raw_checksum(self) -> None:
        """An update that rewrites the parameter but not what the layer derived from it is visible only here."""
        model = nn.Sequential(_DerivedWeights())
        before = {
            action: self._checksums(model, action)
            for action in ("raw_checksum", "kernel_state_checksum")
        }

        model[0].w_kc.add_(1.0)

        self.assertEqual(self._checksums(model, "raw_checksum"), before["raw_checksum"])
        after = self._checksums(model, "kernel_state_checksum")
        changed = {
            name
            for name in after
            if after[name] != before["kernel_state_checksum"][name]
        }
        self.assertEqual(changed, {"0.w_kc"})

    def test_a_view_replaced_by_another_view_of_the_same_storage_changes_it(
        self,
    ) -> None:
        """A transposed view shares its pointer and byte count with the parameter, so only its layout tells them apart."""
        model = nn.Sequential(_DerivedWeights())
        with torch.no_grad():
            model[0].proj.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        before = self._checksums(model, "kernel_state_checksum")

        model[0].kernel_layout = model[0].proj.weight.data

        after = self._checksums(model, "kernel_state_checksum")
        self.assertIn("0.kernel_layout", before)
        self.assertNotIn("0.kernel_layout", after)


if __name__ == "__main__":
    unittest.main()
