"""The draft-private NVFP4 lm_head: quantizer layout, Marlin parity, and source isolation."""

import contextlib
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from sglang.srt.arg_groups.speculative_hook import _resolve_dspark_lm_head_dtype
from sglang.srt.constants import GPU_MEMORY_TYPE_WEIGHTS
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _model_load_weights_direct,
)
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.models.dspark import project_through_lm_head
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.draft_lm_head_nvfp4 import (
    make_nvfp4_draft_lm_head,
    nvfp4_draft_lm_head_applies,
    quantize_nvfp4,
    refresh_draft_lm_head_from_target,
    refresh_nvfp4_draft_lm_head,
)
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

# A marker, not pytest.skip(): the suite runs this file as a script.
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

_PARAMS = ("weight", "weight_scale", "weight_global_scale")
_E2M1 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)


def _dequantize(packed, block_scales, global_scale):
    lut = torch.tensor(_E2M1, device=packed.device)
    rows = packed.shape[0]
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).view(rows, -1).long()
    blocks = lut[codes].view(rows, -1, 16)
    return (blocks * (block_scales.float() * global_scale).unsqueeze(-1)).view(rows, -1)


def _head(rows=4096, cols=2048, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    weight = torch.randn(rows, cols, device="cuda", generator=gen) * 0.02
    weight[7] = 0  # an all-zero row must stay zero
    head = nn.Module()
    head.weight = nn.Parameter(weight.to(torch.bfloat16), requires_grad=False)
    return head


class TestQuantizeNvfp4(CustomTestCase):
    def test_round_trip_error_and_layout(self):
        weight = _head().weight.data
        packed, block_scales, global_scale = quantize_nvfp4(weight)
        self.assertEqual(packed.shape, (4096, 1024))
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(block_scales.shape, (4096, 128))
        self.assertEqual(block_scales.dtype, torch.float8_e4m3fn)
        deq = _dequantize(packed, block_scales, global_scale)
        rel = (deq - weight.float()).norm() / weight.float().norm()
        self.assertLess(rel.item(), 0.12)
        self.assertEqual(deq[7].abs().max().item(), 0.0)
        # The largest magnitude of each block maps to the FP4 maximum, 6.
        codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).view(4096, -1)
        top = (codes & 7).view(4096, -1, 16).amax(-1)
        nonzero = block_scales.float() > 0
        self.assertTrue(bool((top[nonzero] == 7).float().mean() > 0.95))

    def test_rejects_k_not_multiple_of_block(self):
        with self.assertRaises(ValueError):
            quantize_nvfp4(torch.zeros(8, 40, device="cuda", dtype=torch.bfloat16))


class TestNvfp4DraftLmHead(CustomTestCase):
    def test_marlin_matches_dequantized_reference(self):
        source = _head()
        head = make_nvfp4_draft_lm_head(source)
        packed, block_scales, global_scale = quantize_nvfp4(source.weight.data)
        deq = _dequantize(packed, block_scales, global_scale)
        self.assertTrue(should_apply_lm_head_quant_method(head, head.quant_method))
        for rows in (1, 4, 8):
            x = torch.randn(rows, 2048, device="cuda").to(torch.bfloat16)
            out = head.quant_method.apply(head, x).float()
            ref = x.float() @ deq.T
            self.assertEqual(out.shape, (rows, 4096))
            rel = (out - ref).norm() / ref.norm()
            self.assertLess(rel.item(), 1e-2, msg=f"rows={rows}")

    def test_refresh_follows_new_weights_in_place(self):
        """After an online weight update the draft must read the new head, from the
        same buffers its captured CUDA graphs point at."""
        head = make_nvfp4_draft_lm_head(_head(seed=0))
        ptrs = {name: getattr(head, name).data_ptr() for name in _PARAMS}
        updated = _head(seed=1).weight.data
        refresh_nvfp4_draft_lm_head(head, updated)
        self.assertEqual(
            ptrs, {name: getattr(head, name).data_ptr() for name in _PARAMS}
        )
        deq = _dequantize(*quantize_nvfp4(updated))
        x = torch.randn(4, 2048, device="cuda").to(torch.bfloat16)
        ref = x.float() @ deq.T
        out = head.quant_method.apply(head, x).float()
        self.assertLess(((out - ref).norm() / ref.norm()).item(), 1e-2)
        with self.assertRaises(ValueError):
            refresh_nvfp4_draft_lm_head(head, updated[:64])

    def test_source_head_is_left_unchanged(self):
        source = _head()
        source.quant_config = object()
        before = source.weight.data.clone()
        head = make_nvfp4_draft_lm_head(source)
        self.assertIs(source.weight.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(source.weight.data, before))
        self.assertIsNot(head.weight, source.weight)
        self.assertIsNone(head.quant_config)
        self.assertNotIn("weight_scale", dict(source.named_parameters()))


class TestOnlineWeightUpdate(CustomTestCase):
    def test_loader_hooks_leave_the_packed_copy_alone(self):
        """A weight reload runs every module's post-load hook; the packed draft copy
        must neither fail nor be re-packed, and must still refresh afterwards."""
        model = nn.Module()
        model.lm_head = make_nvfp4_draft_lm_head(_head(seed=0))
        before = {n: getattr(model.lm_head, n).data.clone() for n in _PARAMS}
        device = torch.device("cuda")
        DefaultModelLoader.restore_weights_before_loading(model, device)
        DefaultModelLoader.postprocess_weights(model, device)
        for name in _PARAMS:
            self.assertTrue(
                torch.equal(getattr(model.lm_head, name).data, before[name])
            )
        refresh_nvfp4_draft_lm_head(model.lm_head, _head(seed=1).weight.data)
        self.assertFalse(torch.equal(model.lm_head.weight.data, before["weight"]))

    def test_refresh_reads_the_target_head_without_reloading_the_draft_embedding(self):
        """Under PP the draft resolver can reload the draft embedding from disk;
        the refresh must read only the target's current head."""
        head = make_nvfp4_draft_lm_head(_head(seed=0))
        updated = _head(seed=1).weight.data
        target = SimpleNamespace(get_embed_and_head=lambda: (None, updated))
        with mock.patch(
            "sglang.srt.speculative.pp_draft_embedding.resolve_draft_embed_and_head",
            side_effect=AssertionError("draft resolver called"),
        ):
            refresh_draft_lm_head_from_target(
                head=head, target_model=target, hot_token_id=None
            )
        deq = _dequantize(*quantize_nvfp4(updated))
        x = torch.randn(2, 2048, device="cuda").to(torch.bfloat16)
        ref = x.float() @ deq.T
        out = head.quant_method.apply(head, x).float()
        self.assertLess(((out - ref).norm() / ref.norm()).item(), 1e-2)


class TestDsparkNvfp4LmHead(CustomTestCase):
    def _assert_projects(self, head, weight):
        deq = _dequantize(*quantize_nvfp4(weight))
        # 8 requests of 5 drafts; a draft may hand over FP32 hidden states.
        for dtype in (torch.bfloat16, torch.float32):
            x = torch.randn(40, 2048, device="cuda").to(dtype)
            out = project_through_lm_head(x, head)
            ref = x.float() @ deq.T
            self.assertEqual(out.dtype, torch.bfloat16)
            self.assertLess(((out - ref).norm() / ref.norm()).item(), 1e-2)

    def test_target_update_reaches_the_packed_copy_in_place(self):
        source = _head(seed=0)
        head = make_nvfp4_draft_lm_head(source)
        self._assert_projects(head, source.weight.data)
        ptrs = {name: getattr(head, name).data_ptr() for name in _PARAMS}
        source.weight.data.copy_(_head(seed=1).weight.data)
        DSparkWorkerV2.refresh_weight_copies(
            SimpleNamespace(
                _hosts_draft=True,
                draft_model=SimpleNamespace(lm_head=head),
                _nvfp4_lm_head_source=source,
            )
        )
        self.assertEqual(
            ptrs, {name: getattr(head, name).data_ptr() for name in _PARAMS}
        )
        self._assert_projects(head, source.weight.data)

    def test_unsupported_setups_are_rejected(self):
        for reason, is_sm120, fp32_env, flags in (
            ("sm120", False, False, {}),
            ("FP32_LM_HEAD", True, True, {}),
            ("megakernel", True, False, {"enable_megakernel": True}),
            ("deterministic", True, False, {"enable_deterministic_inference": True}),
        ):
            with (
                self.subTest(reason=reason),
                override_platform(is_sm120=is_sm120),
                envs.SGLANG_DSPARK_FP32_LM_HEAD.override(fp32_env),
            ):
                args = ServerArgs(
                    model_path="dummy",
                    speculative_dspark_lm_head_dtype="nvfp4",
                    **flags,
                )
                with self.assertRaisesRegex(ValueError, f"nvfp4.*{reason}"):
                    _resolve_dspark_lm_head_dtype(args)


class TestDraftHeadPlacement(CustomTestCase):
    def test_direct_update_of_all_runners_skips_the_packed_copy(self):
        """A direct update sending lm_head.weight to every runner must not write the
        draft's packed copy (a shape mismatch); end_weight_update re-derives it."""
        model = nn.Module()
        model.lm_head = make_nvfp4_draft_lm_head(_head(seed=0))
        model.proj = nn.Linear(8, 8, bias=False, device="cuda")
        packed = model.lm_head.weight.data.clone()
        new_proj = torch.randn(8, 8, device="cuda")
        _model_load_weights_direct(
            model,
            [
                ("lm_head.weight", _head(seed=1).weight.data),
                ("proj.weight", new_proj),
            ],
        )
        self.assertTrue(torch.equal(model.lm_head.weight.data, packed))
        self.assertTrue(torch.equal(model.proj.weight.data, new_proj))

    def test_packed_copy_lives_in_the_weights_region(self):
        """With the memory saver, releasing the weights must release the copy too."""
        regions = []

        class Adapter:
            @contextlib.contextmanager
            def region(self, tag, enable_cpu_backup=False):
                regions.append((tag, enable_cpu_backup))
                yield

        features = SimpleNamespace(
            enable_weights_cpu_backup=False, enable_draft_weights_cpu_backup=True
        )
        with mock.patch(
            "sglang.srt.runtime_context.get_exec",
            return_value=SimpleNamespace(features=features),
        ):
            make_nvfp4_draft_lm_head(_head(), memory_saver_adapter=Adapter())
        self.assertEqual(regions, [(GPU_MEMORY_TYPE_WEIGHTS, True)])

    def test_only_sm_12_0_gets_the_packed_copy(self):
        """SM 12.1 (DGX Spark) keeps the draft on the shared BF16 head."""
        head = _head()
        with (
            mock.patch(
                "sglang.srt.layers.vocab_parallel_embedding.ParallelLMHead", nn.Module
            ),
            mock.patch(
                "sglang.srt.layers.quantization.unquant.sm120_qwen_request_rows",
                return_value=4,
            ),
        ):
            for capability, expected in (((12, 0), True), ((12, 1), False)):
                with mock.patch(
                    "torch.cuda.get_device_capability", return_value=capability
                ):
                    self.assertIs(nvfp4_draft_lm_head_applies(head), expected)


if __name__ == "__main__":
    sys.exit(unittest.main())
