"""WeightChecker checksum on a non-CUDA device (CPU stands in for TPU)."""

import hashlib
import sys
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.srt.hardware_backend.npu.dsv4.engram_host_uva import NpuHostInt8Engram
from sglang.srt.layers.rotary_embedding import base as rotary_base
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.model_executor.weight_checker import ChecksumInfo, WeightChecker
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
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

    def test_mrope_lookup_buffers_survive_reset_and_reload(self):
        self.addCleanup(reset_context)
        self.addCleanup(setattr, rotary_base, "_is_cpu", rotary_base._is_cpu)
        rotary_base._is_cpu = True
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

        model = nn.Module()
        model.proj = nn.Linear(4, 4, bias=False)
        model.rotary_emb = MRotaryEmbedding(
            64, 64, 128, 10000, True, torch.bfloat16, [8, 12, 12], True, True
        )
        model.requires_grad_(False)
        pos = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        want_rows = model.rotary_emb.cos_sin_rows(pos).clone()
        checkpoint = {k: v.clone() for k, v in model.state_dict().items()}

        with published_topology():
            checker = WeightChecker(get_model=lambda: model)
            before = checker.handle("checksum", role="target")
            checker.handle("reset_tensors", role="target")
            model.load_state_dict(checkpoint)
            after = checker.handle("checksum", role="target")

        self.assertEqual(after, before)
        torch.testing.assert_close(
            model.rotary_emb.cos_sin_rows(pos), want_rows, atol=0, rtol=0
        )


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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
