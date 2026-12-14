"""The draft-private NVFP4 lm_head: quantizer layout, Marlin parity, and source isolation."""

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.speculative import eagle_worker_v2
from sglang.srt.speculative.draft_lm_head_nvfp4 import (
    make_nvfp4_draft_lm_head,
    quantize_nvfp4,
    refresh_nvfp4_draft_lm_head,
)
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
        worker = object.__new__(eagle_worker_v2.EagleDraftWorker)
        head = make_nvfp4_draft_lm_head(_head(seed=0))
        updated = _head(seed=1).weight.data
        target = SimpleNamespace(get_embed_and_head=lambda: (None, updated))
        worker.target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model=target)
        )
        worker.draft_runner = SimpleNamespace(model=SimpleNamespace(lm_head=head))
        worker.hot_token_id = None
        worker.draft_lm_head_nvfp4 = True
        with mock.patch.object(
            eagle_worker_v2,
            "resolve_draft_embed_and_head",
            side_effect=AssertionError("draft resolver called"),
        ):
            worker.refresh_weight_copies()
        deq = _dequantize(*quantize_nvfp4(updated))
        x = torch.randn(2, 2048, device="cuda").to(torch.bfloat16)
        ref = x.float() @ deq.T
        out = head.quant_method.apply(head, x).float()
        self.assertLess(((out - ref).norm() / ref.norm()).item(), 1e-2)

    def test_refresh_is_a_no_op_for_other_draft_workers(self):
        """Every EAGLEWorkerV2 subclass forwards the refresh; draft workers without
        an NVFP4 copy (standalone skips __init__, frozen-KV has no override) must not raise."""
        from sglang.srt.speculative.frozen_kv_mtp_worker_v2 import (
            FrozenKVMTPDraftWorker,
        )
        from sglang.srt.speculative.standalone_worker_v2 import StandaloneDraftWorker

        for draft_cls in (StandaloneDraftWorker, FrozenKVMTPDraftWorker):
            spec_worker = object.__new__(eagle_worker_v2.EAGLEWorkerV2)
            spec_worker._draft_worker = object.__new__(draft_cls)
            spec_worker.refresh_weight_copies()
        spec_worker._draft_worker = None
        spec_worker.refresh_weight_copies()


if __name__ == "__main__":
    sys.exit(unittest.main())
