"""Unit tests for --speculative-dflash-lm-head-dtype (online NVFP4 Marlin & FP8 draft lm_head)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from sglang.srt.arg_groups.field_order import POSITIONAL_FIELD_ORDER
from sglang.srt.arg_groups.fields.spec import Spec
from sglang.srt.speculative import dflash_lm_head_quant as quant
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def test_spec_field_registered_in_field_order():
    assert "speculative_dflash_lm_head_dtype" in Spec.__struct_fields__
    assert "speculative_dflash_lm_head_dtype" in POSITIONAL_FIELD_ORDER


def test_resolve_dflash_lm_head_dtype_platform_guards():
    from sglang.srt.arg_groups.speculative_hook import _resolve_dflash_lm_head_dtype

    def run(dtype, device, is_hip, is_gfx95):
        cfg = SimpleNamespace(
            speculative_dflash_lm_head_dtype=dtype,
            device=device,
        )
        plat = SimpleNamespace(is_hip=is_hip, is_gfx95=is_gfx95)
        with (
            mock.patch(
                "sglang.srt.arg_groups.speculative_hook.resolving_view",
                return_value=cfg,
            ),
            mock.patch(
                "sglang.srt.arg_groups.speculative_hook.get_platform",
                return_value=plat,
            ),
        ):
            _resolve_dflash_lm_head_dtype(SimpleNamespace())

    run(None, "cpu", False, False)
    run("nvfp4", "cuda", False, False)
    run("fp8", "cuda", False, False)
    run("fp8", "cuda", True, True)

    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        run("nvfp4", "cuda", True, True)
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        run("nvfp4", "npu", False, False)
    with pytest.raises(ValueError, match="CUDA or ROCm gfx95x"):
        run("fp8", "cuda", True, False)
    with pytest.raises(ValueError, match="CUDA or ROCm gfx95x"):
        run("fp8", "cpu", False, False)


def test_prepare_skips_ineligible_and_preserves_target_weight():
    class DummyHead(nn.Module):
        def __init__(self, weight, tp_size=1, org_vocab_size=None, quant_method=None):
            super().__init__()
            self.weight = nn.Parameter(weight, requires_grad=False)
            self.tp_size = tp_size
            self.org_vocab_size = org_vocab_size
            self.quant_method = quant_method

    w = torch.randn(32, 64, dtype=torch.bfloat16)
    head = DummyHead(w.clone(), org_vocab_size=32)
    assert quant.prepare_dflash_draft_lm_head(head, None) is None
    assert quant.prepare_dflash_draft_lm_head(head, "nvfp4") is None  # CPU tensor
    assert quant.prepare_dflash_draft_lm_head(head, "fp8") is None  # CPU tensor
    assert not hasattr(head, "_dflash_draft_lm_head_cache")
    assert torch.equal(head.weight, w)

    # Already-quantized head never gets re-quantized
    qhead = DummyHead(torch.randint(0, 255, (32, 32), dtype=torch.uint8))
    with mock.patch.object(quant, "_is_already_quantized", return_value=True):
        assert quant.prepare_dflash_draft_lm_head(qhead, "nvfp4") is None
        assert not hasattr(qhead, "_dflash_draft_lm_head_cache")

    # Zero original-vocab shard (e.g., added-vocab-only TP rank) skips cleanly
    empty_org = DummyHead(w.clone(), org_vocab_size=0)
    with mock.patch.object(
        torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True
    ):
        assert quant.prepare_dflash_draft_lm_head(empty_org, "fp8") is None


def test_project_dflash_draft_lm_head_dispatches_and_invalidates_on_reload():
    class DummyHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn(128, 64, dtype=torch.bfloat16), requires_grad=False
            )

    head = DummyHead()
    orig_weight = head.weight.clone()
    sentinel = torch.randn(7, 128, dtype=torch.bfloat16)
    called = {}

    def fake_apply(**kwargs):
        called.update(kwargs)
        return sentinel

    layer = SimpleNamespace(
        weight=torch.empty(1),
        weight_scale=torch.empty(1),
        weight_global_scale=torch.empty(1),
        workspace=torch.empty(1),
    )
    head._dflash_draft_lm_head_cache = {
        "mode": "nvfp4",
        "shape": (128, 64),
        "version": (head.weight.data_ptr(), head.weight._version),
        "layer": layer,
        "apply": fake_apply,
    }

    h = torch.randn(7, 64, dtype=torch.bfloat16)
    assert quant.project_dflash_draft_lm_head(h, head, num_org=128) is None

    with mock.patch.object(
        torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True
    ):
        out = quant.project_dflash_draft_lm_head(h, head, num_org=128)
        assert out is sentinel
        assert (called["size_n"], called["size_k"], called["bias"]) == (128, 64, None)
        assert quant.project_dflash_draft_lm_head(h, head, num_org=64) is None
        # In-place weight update invalidates stale cached projection
        with torch.no_grad():
            head.weight.add_(0.0)
        assert quant.project_dflash_draft_lm_head(h, head, num_org=128) is None

    assert torch.equal(head.weight, orig_weight)


def test_fp8_quant_per_row_accuracy():
    torch.manual_seed(0)
    w = torch.randn(64, 128, dtype=torch.bfloat16) * 0.03
    w_q, w_s = quant._fp8_quant_per_row(w)
    assert w_q.dtype == torch.float8_e4m3fn
    assert w_s.shape == (64, 1)
    deq = w_q.float() * w_s
    cos = torch.nn.functional.cosine_similarity(
        w.float().flatten(), deq.flatten(), dim=0
    ).item()
    assert cos > 0.998
