"""The draft-private rowwise FP8 lm_head: quantizer, GEMM parity, and source isolation."""

import contextlib
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from sglang.srt.constants import GPU_MEMORY_TYPE_WEIGHTS
from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _model_load_weights_direct,
)
from sglang.srt.speculative import eagle_worker_v2
from sglang.srt.speculative.draft_lm_head_fp8 import (
    fp8_draft_lm_head_applies,
    make_fp8_draft_lm_head,
    quantize_fp8_rowwise,
    refresh_fp8_draft_lm_head,
    refresh_fp8_draft_lm_head_from_target,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() < (8, 9),
    reason="CUDA SM >= 8.9 required",
)

_PARAMS = ("weight", "weight_scale")


def _head(rows=4096, cols=2048, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    weight = torch.randn(rows, cols, device="cuda", generator=gen) * 0.02
    weight[7] = 0  # an all-zero row must stay zero
    head = nn.Module()
    head.weight = nn.Parameter(weight.to(torch.bfloat16), requires_grad=False)
    head.bias = None
    head.quant_method = None
    return head


class TestQuantizeFp8Rowwise(CustomTestCase):
    def test_round_trip_error_and_layout(self):
        weight = _head().weight.data
        qweight, scales = quantize_fp8_rowwise(weight)
        self.assertEqual(qweight.shape, (4096, 2048))
        self.assertEqual(qweight.dtype, torch.float8_e4m3fn)
        self.assertEqual(scales.shape, (4096, 1))
        self.assertEqual(scales.dtype, torch.float32)
        deq = qweight.float() * scales
        rel = (deq - weight.float()).norm() / weight.float().norm()
        self.assertLess(rel.item(), 0.03)
        self.assertEqual(deq[7].abs().max().item(), 0.0)


class TestFp8DraftLmHead(CustomTestCase):
    def test_gemm_matches_dequantized_reference(self):
        source = _head()
        source_copy = source.weight.data.clone()
        head = make_fp8_draft_lm_head(source)
        # Source target BF16 weight must stay untouched.
        self.assertTrue(torch.equal(source.weight.data, source_copy))
        self.assertIsNot(head.weight.data, source.weight.data)
        self.assertTrue(should_apply_lm_head_quant_method(head, head.quant_method))

        from sglang.srt.layers.quantization.fp8_utils import (
            sglang_per_token_quant_fp8,
        )

        deq = head.weight.float() * head.weight_scale
        for shape in ((1, 2048), (4, 2048), (16, 2048), (2, 3, 2048)):
            x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
            out = head.quant_method.apply(head, x).float()
            q_x, x_scale = sglang_per_token_quant_fp8(x.reshape(-1, 2048).contiguous())
            deq_x = (q_x.float() * x_scale).reshape(*shape)
            ref_q = deq_x @ deq.T
            ref_bf16 = x.float() @ source_copy.float().T
            self.assertEqual(out.shape, (*shape[:-1], 4096))
            rel_q = (out - ref_q).norm() / ref_q.norm()
            rel_bf16 = (out - ref_bf16).norm() / ref_bf16.norm()
            cos = torch.nn.functional.cosine_similarity(
                out.reshape(-1), ref_bf16.reshape(-1), dim=0
            ).item()
            self.assertLess(rel_q.item(), 1e-2, msg=f"shape={shape}")
            self.assertLess(rel_bf16.item(), 5e-2, msg=f"shape={shape}")
            self.assertGreater(cos, 0.998, msg=f"shape={shape}")

        # Empty batch returns empty output with expected trailing dim.
        empty = torch.empty((0, 2048), device="cuda", dtype=torch.bfloat16)
        empty_out = head.quant_method.apply(head, empty)
        self.assertEqual(empty_out.shape, (0, 4096))
        self.assertEqual(empty_out.dtype, torch.bfloat16)

    def test_cuda_graph_capture_and_replay(self):
        head = make_fp8_draft_lm_head(_head(seed=3))
        x = torch.randn(4, 2048, device="cuda", dtype=torch.bfloat16)
        ref = head.quant_method.apply(head, x)
        # Warm up before capture.
        _ = head.quant_method.apply(head, x)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = head.quant_method.apply(head, x)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, ref, rtol=0, atol=0)

    def test_refresh_follows_new_weights_in_place(self):
        """After an online weight update the draft reads new weights from the same buffers."""
        head = make_fp8_draft_lm_head(_head(seed=0))
        ptrs = {name: getattr(head, name).data_ptr() for name in _PARAMS}
        updated = _head(seed=1).weight.data
        refresh_fp8_draft_lm_head(head, updated)
        self.assertEqual(
            {name: getattr(head, name).data_ptr() for name in _PARAMS}, ptrs
        )
        deq = head.weight.float() * head.weight_scale
        x = torch.randn(4, 2048, device="cuda", dtype=torch.bfloat16)
        ref = x.float() @ deq.T
        out = head.quant_method.apply(head, x).float()
        self.assertLess(((out - ref).norm() / ref.norm()).item(), 5e-2)

        with self.assertRaises(ValueError):
            refresh_fp8_draft_lm_head(
                head, torch.empty(16, 2048, device="cuda", dtype=torch.bfloat16)
            )

    def test_refresh_from_target_supports_hot_token_id(self):
        head = make_fp8_draft_lm_head(_head(rows=64, cols=2048, seed=0))
        full_target = _head(rows=256, cols=2048, seed=2).weight.data
        hot_ids = torch.arange(10, 74, device="cuda", dtype=torch.long)
        target = SimpleNamespace(get_embed_and_head=lambda: (None, full_target))
        refresh_fp8_draft_lm_head_from_target(
            head=head, target_model=target, hot_token_id=hot_ids
        )
        x = torch.randn(2, 2048, device="cuda", dtype=torch.bfloat16)
        ref = x.float() @ full_target[hot_ids].float().T
        out = head.quant_method.apply(head, x).float()
        self.assertLess(((out - ref).norm() / ref.norm()).item(), 5e-2)

    def test_refresh_is_a_no_op_for_other_draft_workers(self):
        from sglang.srt.speculative.frozen_kv_mtp_worker_v2 import (
            FrozenKVMTPDraftWorker,
        )
        from sglang.srt.speculative.standalone_worker_v2 import StandaloneDraftWorker

        self.assertFalse(StandaloneDraftWorker.draft_lm_head_fp8)
        FrozenKVMTPDraftWorker.refresh_weight_copies(SimpleNamespace())
        eagle_worker_v2.EAGLEWorkerV2.refresh_weight_copies(
            SimpleNamespace(_draft_worker=None)
        )


class TestFp8DraftHeadPlacement(CustomTestCase):
    def test_direct_update_skips_derived_fp8_copy(self):
        model = nn.Module()
        model.lm_head = make_fp8_draft_lm_head(_head(seed=0))
        model.proj = nn.Linear(8, 8, bias=False, device="cuda")
        qweight = model.lm_head.weight.data.clone()
        new_proj = torch.randn(8, 8, device="cuda")
        _model_load_weights_direct(
            model,
            [
                ("lm_head.weight", _head(seed=1).weight.data),
                ("proj.weight", new_proj),
            ],
        )
        self.assertTrue(torch.equal(model.lm_head.weight.data, qweight))
        self.assertTrue(torch.equal(model.proj.weight.data, new_proj))

    def test_fp8_copy_lives_in_weights_region(self):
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
            make_fp8_draft_lm_head(_head(), memory_saver_adapter=Adapter())
        self.assertEqual(regions, [(GPU_MEMORY_TYPE_WEIGHTS, True)])

    def test_eligibility_guards(self):
        # Construct a mock head with >= _MIN_HEAD_ELEMENTS (256M elements).
        big_head = SimpleNamespace(
            weight=SimpleNamespace(
                is_cuda=True,
                dtype=torch.bfloat16,
                dim=lambda: 2,
                shape=(65536, 4096),
                device=torch.device("cuda:0"),
            ),
            bias=None,
            quant_method=None,
        )
        small_head = _head(rows=4096, cols=2048)
        exec_ok = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        )
        exec_det = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=True)
        )

        with (
            mock.patch(
                "sglang.srt.layers.vocab_parallel_embedding.ParallelLMHead",
                (SimpleNamespace, nn.Module),
            ),
            mock.patch(
                "sglang.srt.layers.logits_processor.should_apply_lm_head_quant_method",
                return_value=False,
            ),
            mock.patch("sglang.srt.runtime_context.get_exec", return_value=exec_ok),
            mock.patch(
                "torch.cuda.mem_get_info", return_value=(16 * 1024**3, 48 * 1024**3)
            ),
        ):
            for cap, expected in (
                ((8, 0), False),
                ((8, 6), False),
                ((8, 9), True),
                ((9, 0), True),
                ((10, 0), True),
                ((10, 3), True),
                ((12, 1), True),
            ):
                with mock.patch("torch.cuda.get_device_capability", return_value=cap):
                    self.assertIs(
                        fp8_draft_lm_head_applies(big_head), expected, msg=f"cap={cap}"
                    )

            # Small heads skip to avoid launch overhead.
            with mock.patch("torch.cuda.get_device_capability", return_value=(10, 0)):
                self.assertFalse(fp8_draft_lm_head_applies(small_head))

            # Tight free VRAM skips to keep KV / graph headroom safe.
            with (
                mock.patch("torch.cuda.get_device_capability", return_value=(10, 0)),
                mock.patch(
                    "torch.cuda.mem_get_info", return_value=(1024**3, 24 * 1024**3)
                ),
            ):
                self.assertFalse(fp8_draft_lm_head_applies(big_head))

        # Deterministic inference disables FP8 draft head.
        with (
            mock.patch(
                "sglang.srt.layers.vocab_parallel_embedding.ParallelLMHead",
                SimpleNamespace,
            ),
            mock.patch("sglang.srt.runtime_context.get_exec", return_value=exec_det),
            mock.patch("torch.cuda.get_device_capability", return_value=(10, 0)),
        ):
            self.assertFalse(fp8_draft_lm_head_applies(big_head))


if __name__ == "__main__":
    sys.exit(unittest.main())
