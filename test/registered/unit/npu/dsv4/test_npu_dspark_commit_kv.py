"""SWA cache and MXFP8 layout checks for the DSpark commit integration."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.dsv4 import dsv4_memory_pool as commit_mod
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=3, suite="extra-a-test-npu")


def _attention_inputs(width=128):
    attentions, weights, scales, gammas = [], [], [], []
    for stage in range(3):
        weight = torch.zeros(512, width)
        rows = torch.arange(512)
        weight[rows, (rows * 7 + stage) % width] = 1
        weight = weight.to(torch.float8_e4m3fn)
        scale = torch.full((512, width // 64, 2), 127 + stage, dtype=torch.uint8)
        gamma = torch.ones(512, dtype=torch.bfloat16)
        gamma[stage * 64 : (stage + 1) * 64] = 0
        attentions.append(
            SimpleNamespace(
                layer_id=stage + 3,
                head_dim=512,
                rope_head_dim=64,
                eps=1e-6,
                wkv=SimpleNamespace(
                    weight=weight.t(), weight_scale_inv=scale.transpose(0, 1)
                ),
                kv_norm=SimpleNamespace(weight=gamma),
            )
        )
        weights.append(weight)
        scales.append(scale)
        gammas.append(gamma)
    return attentions, weights, scales, gammas


def _pool(device, row_bytes=608, size=16, pages=2, *, paged=False, reserve_sink=False):
    physical_rows = pages * 16
    backing = [
        torch.full(
            (physical_rows + int(reserve_sink), row_bytes),
            0x55,
            dtype=torch.uint8,
            device=device,
        )
        for _ in range(3)
    ]
    buffers = [
        cache[:physical_rows].view(torch.float8_e4m3fn).view(pages, 16, 1, row_bytes)
        for cache in backing
    ]
    pool = SimpleNamespace(
        swa_req_ring_size=None if paged else 16,
        request_window=None,
        swa_kv_pool=SimpleNamespace(
            size=size,
            layout=NPUDSV4KVLayout.V4_FP8,
            kernel_page_size=16,
            get_dspark_commit_buffer=lambda layer_id: (
                backing[layer_id] if reserve_sink else None
            ),
        ),
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        get_swa_raw_buffer=lambda layer_id: buffers[layer_id - 3],
        _swa_local_layer_id=lambda layer_id: layer_id - 3,
    )
    return pool, buffers


class TestNPUDSparkCommitKV(unittest.TestCase):
    def test_old_wheel_and_other_architectures_fall_back(self):
        attns, *_ = _attention_inputs()
        with patch.object(commit_mod, "is_npu_arch35", return_value=False):
            self.assertIsNone(commit_mod.NPUDSparkCommitKV.maybe_create(attns))
        with (
            patch.object(commit_mod, "is_npu_arch35", return_value=True),
            patch.object(commit_mod, "_uses_npu_mxfp8", return_value=True),
            patch.dict(sys.modules, {"sgl_kernel_npu.operators.speculative": None}),
        ):
            self.assertIsNone(commit_mod.NPUDSparkCommitKV.maybe_create(attns))

    def test_stack_preserves_checkpoint_bytes_and_stage_order(self):
        attns, weights, scales, gammas = _attention_inputs()
        helper = commit_mod.NPUDSparkCommitKV(attns, Mock())
        weight, scale, gamma = helper._stack_weights(128, torch.device("cpu"))
        self.assertTrue(weight.is_contiguous())
        self.assertTrue(scale.is_contiguous())
        self.assertTrue(
            torch.equal(
                weight.view(torch.uint8),
                torch.cat([w.view(torch.uint8) for w in weights]),
            )
        )
        self.assertTrue(torch.equal(scale, torch.cat(scales)))
        self.assertTrue(torch.equal(gamma, torch.stack(gammas)))
        attns[1].wkv.weight_scale_inv = torch.ones(2, 512, dtype=torch.float32)
        self.assertIsNone(helper._stack_weights(128, torch.device("cpu")))

    def test_ring_views_use_first_padding_row_without_copying(self):
        attns, *_ = _attention_inputs()
        helper = commit_mod.NPUDSparkCommitKV(attns, Mock())
        pool, buffers = _pool("cpu")
        views = helper._cache_views(pool, torch.device("cpu"))
        for view, original in zip(views, buffers):
            self.assertEqual(view.shape, (17, 608))
            self.assertEqual(view.data_ptr(), original.data_ptr())
            view[16, 0] = 0
            physical = original.view(torch.uint8).view(-1, 608)
            self.assertEqual(physical[16, 0].item(), 0)
            self.assertEqual(physical[17, 0].item(), 0x55)
        pool.layer_shard_enabled = True
        self.assertIsNone(helper._cache_views(pool, torch.device("cpu")))
        pool.layer_shard_enabled = False
        pool.swa_req_ring_size = None
        self.assertIsNone(helper._cache_views(pool, torch.device("cpu")))
        pool, _ = _pool("cpu", row_bytes=640)
        self.assertIsNone(helper._cache_views(pool, torch.device("cpu")))
        pool, _ = _pool("cpu", pages=1)
        self.assertIsNone(helper._cache_views(pool, torch.device("cpu")))
        pool, _ = _pool("cpu")
        pool.swa_kv_pool.layout = NPUDSV4KVLayout.V41_SWA_FP8
        self.assertIsNone(helper._cache_views(pool, torch.device("cpu")))

    def test_paged_views_keep_last_allocatable_row_and_private_sink(self):
        attns, *_ = _attention_inputs()
        helper = commit_mod.NPUDSparkCommitKV(attns, Mock())
        pool, buffers = _pool("cpu", paged=True, reserve_sink=True)
        views = helper._cache_views(pool, torch.device("cpu"))
        for view, original in zip(views, buffers):
            physical = original.view(torch.uint8).view(-1, 608)
            self.assertEqual(view.shape, (33, 608))
            self.assertEqual(physical.shape, (32, 608))
            self.assertEqual(view.data_ptr(), physical.data_ptr())
            view[31, 0] = 0x12
            view[32, 0] = 0x34
            self.assertEqual(physical[31, 0].item(), 0x12)
            self.assertEqual(view[32, 0].item(), 0x34)
        slots = torch.tensor([-1, 0, 15, 16, 31, 40], dtype=torch.int32)
        expected = torch.tensor([-1, -1, -1, 16, 31, 40], dtype=torch.int32)
        self.assertTrue(torch.equal(helper._commit_slots(pool, slots), expected))
        ring, _ = _pool("cpu")
        self.assertTrue(torch.equal(helper._commit_slots(ring, slots), slots))
        unreserved, _ = _pool("cpu", paged=True)
        self.assertIsNone(helper._cache_views(unreserved, torch.device("cpu")))

    def test_model_entrypoint_uses_prepared_input_on_fallback(self):
        from sglang.srt.models import deepseek_v4_dspark as model_mod

        x, slots, positions, pool = object(), object(), object(), object()
        main_x, linears, kvs = object(), object(), object()
        for fused in (True, False):
            with self.subTest(fused=fused):
                model = SimpleNamespace(
                    _npu_fused_commit_kv=SimpleNamespace(
                        try_commit=Mock(return_value=fused)
                    ),
                    _prepare_commit_kv_input=Mock(
                        return_value=(main_x, linears, False)
                    ),
                    _project_prepared_commit_kv=Mock(return_value=kvs),
                    project_commit_kv=Mock(),
                    store_commit_kv=Mock(),
                )
                with patch.object(
                    model_mod, "is_unified_kv_triton", return_value=False
                ):
                    model_mod.DeepseekV4ForCausalLMDSpark.write_target_hidden_kv(
                        model,
                        main_hidden=x,
                        swa_loc=slots,
                        positions=positions,
                        pool=pool,
                    )
                model._prepare_commit_kv_input.assert_called_once_with(x)
                model._npu_fused_commit_kv.try_commit.assert_called_once_with(
                    main_x, slots, positions, pool
                )
                model.project_commit_kv.assert_not_called()
                if fused:
                    model._project_prepared_commit_kv.assert_not_called()
                    model.store_commit_kv.assert_not_called()
                else:
                    model._project_prepared_commit_kv.assert_called_once_with(
                        main_x, linears, pool, False
                    )
                    model.store_commit_kv.assert_called_once_with(
                        kvs=kvs, swa_loc=slots, positions=positions, pool=pool
                    )


if __name__ == "__main__":
    unittest.main()
