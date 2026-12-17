"""Unit tests for the DeepSeek-V4.1-Flash-1214 non-BOS MoE router guard."""

from __future__ import annotations

import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.multimodal.dsv41.vl_routing as vr
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@contextmanager
def _temp_env(**updates):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _make_fake_moe(
    layer_id: int = 20,
    model_type: str = "deepseek_v41",
    is_nextn: bool = False,
    num_experts: int = 384,
    num_hidden_layers: int = 40,
):
    torch.manual_seed(1234 + layer_id)
    bias = torch.randn(num_experts, dtype=torch.float32) * 0.2
    bias_vl = torch.randn(num_experts, dtype=torch.float32) * 0.2
    topk_config = SimpleNamespace(
        top_k=6,
        num_shared_topk_slots=0,
        renormalize=True,
        routed_scaling_factor=2.5,
        apply_routed_scaling_factor_on_output=True,
        scoring_func="sqrtsoftplus",
        shared_experts=None,
        runner_backend=None,
    )
    topk = SimpleNamespace(
        topk_config=topk_config,
        routing_inputs=lambda: (None, None),
    )
    gate = SimpleNamespace(
        e_score_correction_bias=bias,
        e_score_correction_bias_vl=bias_vl,
    )
    config = SimpleNamespace(
        model_type=model_type,
        num_hidden_layers=num_hidden_layers,
        bos_token_id=0,
        image_token_id=129264,
    )
    return SimpleNamespace(
        layer_id=layer_id,
        is_nextn=is_nextn,
        config=config,
        gate=gate,
        topk=topk,
    )


class TestDSV41NonBosExpertGuard(CustomTestCase):
    def test_mask_table_invariants(self):
        table = vr._DSV41_1214_NON_BOS_EXPERT_MASK
        self.assertEqual(sum(len(v) for v in table.values()), 22)
        self.assertEqual(len(table), 19)
        for layer_id, experts in table.items():
            self.assertGreaterEqual(layer_id, 15)
            self.assertLessEqual(layer_id, 37)
            self.assertEqual(len(experts), len(set(experts)))
            for eid in experts:
                self.assertGreaterEqual(eid, 0)
                self.assertLess(eid, 384)
        # True BOS spine experts present; pruned non-BOS layers & L36 E370 untouched
        self.assertEqual(table[15], (355,))
        self.assertEqual(table[16], (3,))
        self.assertEqual(table[18], (147,))
        self.assertEqual(table[20], (180,))
        self.assertEqual(table[26], (170,))
        self.assertEqual(table[29], (18, 243))
        self.assertEqual(table[30], (50,))
        self.assertEqual(table[35], (282, 316, 364))
        self.assertEqual(table[37], (290,))
        self.assertNotIn(234, table[20])
        self.assertNotIn(299, table[21])
        for untouched in (0, 14, 17, 19, 32, 36, 38, 39):
            self.assertNotIn(untouched, table)

    def test_checkpoint_name_detection_and_env_gating(self):
        moe20 = _make_fake_moe(layer_id=20)
        moe14 = _make_fake_moe(layer_id=14)
        moe19 = _make_fake_moe(layer_id=19)
        moe36 = _make_fake_moe(layer_id=36)
        moe38 = _make_fake_moe(layer_id=38)
        moe_draft = _make_fake_moe(layer_id=20, is_nextn=True)
        moe_other = _make_fake_moe(layer_id=20, model_type="deepseek_v3")
        moe_60l = _make_fake_moe(layer_id=20, num_hidden_layers=60)
        moe_256e = _make_fake_moe(layer_id=20, num_experts=256)

        for off_val in ("0", "false", "off", ""):
            with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD=off_val):
                self.assertFalse(vr.non_bos_expert_guard_active(moe20))

        for on_val in ("1", "true", "on"):
            with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD=on_val):
                self.assertTrue(vr.non_bos_expert_guard_active(moe20))
                self.assertFalse(vr.non_bos_expert_guard_active(moe14))
                self.assertFalse(vr.non_bos_expert_guard_active(moe19))
                self.assertFalse(vr.non_bos_expert_guard_active(moe36))
                self.assertFalse(vr.non_bos_expert_guard_active(moe38))
                self.assertFalse(vr.non_bos_expert_guard_active(moe_draft))
                self.assertFalse(vr.non_bos_expert_guard_active(moe_other))
                self.assertFalse(vr.non_bos_expert_guard_active(moe_60l))
                self.assertFalse(vr.non_bos_expert_guard_active(moe_256e))

        auto_cases = [
            ("deepseek-ai/DeepSeek-V4.1-Flash-1214", None, True),
            ("/home/admin/DeepSeek-V4.1-Flash-1214/", None, True),
            ("nvidia/DeepSeek-V4.1-Flash-1214-NVFP4", None, True),
            ("/mnt/local-model", "DeepSeek-V4.1-Flash-1214", True),
            ("deepseek-ai/DeepSeek-V4.1-Flash", None, False),
            ("deepseek-ai/DeepSeek-V4.1-Flash-1017", None, False),
            ("/tmp/exp_1214/DeepSeek-V4.1-Flash-1017", None, False),
            ("deepseek-ai/DeepSeek-V4.1-Flash-12140", None, False),
            ("/mnt/local-model", "DeepSeek-V4.1-Flash", False),
        ]
        for model_path, served_name, expected in auto_cases:
            with (
                self.subTest(model_path=model_path, served_name=served_name),
                _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="auto"),
                mock.patch.object(
                    vr,
                    "get_model",
                    return_value=SimpleNamespace(model_path=model_path),
                ),
                mock.patch.object(
                    vr,
                    "get_serving",
                    return_value=SimpleNamespace(served_model_name=served_name),
                ),
            ):
                self.assertEqual(vr.non_bos_expert_guard_active(moe20), expected)

        with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="invalid_mode"):
            with self.assertRaises(ValueError):
                vr.non_bos_expert_guard_active(moe20)

    def test_bias_cache_pointer_stability_and_invalidation(self):
        moe = _make_fake_moe(layer_id=20)
        b = moe.gate.e_score_correction_bias
        bvl = moe.gate.e_score_correction_bias_vl
        with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="1"):
            pair1 = vr._get_non_bos_masked_biases(moe, b, bvl)
            pair2 = vr._get_non_bos_masked_biases(moe, b, bvl)
            self.assertIsNotNone(pair1)
            self.assertIs(pair1[0], pair2[0])
            self.assertIs(pair1[1], pair2[1])
            self.assertEqual(pair1[0][180].item(), vr._NON_BOS_MASK_PENALTY)
            self.assertEqual(pair1[0][234].item(), b[234].item())
            self.assertEqual(pair1[1][180].item(), vr._NON_BOS_MASK_PENALTY)
            self.assertEqual(pair1[0][0].item(), b[0].item())
            # In-place mutation increments _version and rebuilds cache
            b[0] += 0.5
            pair3 = vr._get_non_bos_masked_biases(moe, b, bvl)
            self.assertIsNot(pair1[0], pair3[0])
            self.assertAlmostEqual(pair3[0][0].item(), b[0].item(), places=6)

    def test_pytorch_routing_preserves_bos_and_masks_non_bos(self):
        moe20 = _make_fake_moe(layer_id=20)
        torch.manual_seed(7)
        logits = torch.randn(4, 384, dtype=torch.float32)
        logits[:, 180] = 100.0
        logits[:, 234] = 90.0
        input_ids = torch.tensor([0, 42, 129264, 999], dtype=torch.int32)

        def fake_finish(_moe, _logits, w, idx, _ntnp, _info, padded_rows_masked=False):
            return w, idx

        with (
            mock.patch.object(vr, "is_cuda", return_value=False),
            mock.patch.object(vr, "_finish_vision_topk", side_effect=fake_finish),
            mock.patch.object(
                vr,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_megamoe=lambda: False),
            ),
        ):
            with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="0"):
                out_base = vr.vision_topk(moe20, logits, input_ids)
            with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="1"):
                out_guard = vr.vision_topk(moe20, logits, input_ids)

            # Row 0 (BOS): bitwise identical to unpatched baseline, still selects 180 & 234
            self.assertTrue(torch.equal(out_guard.topk_ids[0], out_base.topk_ids[0]))
            self.assertTrue(
                torch.equal(out_guard.topk_weights[0], out_base.topk_weights[0])
            )
            self.assertIn(180, out_guard.topk_ids[0].tolist())
            self.assertIn(234, out_guard.topk_ids[0].tolist())

            # Rows 1, 2 (image), 3 (text): never select masked 180; unmasked 234 stays
            # selectable; weights stay renormalized to route_scale=2.5
            for row in (1, 2, 3):
                ids = out_guard.topk_ids[row].tolist()
                self.assertNotIn(180, ids)
                self.assertIn(234, ids)
                self.assertAlmostEqual(
                    float(out_guard.topk_weights[row].sum().item()), 2.5, places=4
                )

            # Multi-expert guarded layer L35: masks all three (282, 316, 364) for non-BOS
            moe35 = _make_fake_moe(layer_id=35)
            logits35 = torch.randn(3, 384, dtype=torch.float32)
            for eid in (282, 316, 364):
                logits35[:, eid] = 100.0
            with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="1"):
                out35 = vr.vision_topk(
                    moe35, logits35, torch.tensor([0, 42, 99], dtype=torch.int32)
                )
            self.assertTrue({282, 316, 364}.issubset(set(out35.topk_ids[0].tolist())))
            for row in (1, 2):
                self.assertTrue(
                    {282, 316, 364}.isdisjoint(set(out35.topk_ids[row].tolist()))
                )

            # Decode with input_ids=None still applies non-BOS mask
            decode_fb = SimpleNamespace(
                forward_mode=SimpleNamespace(is_extend=lambda: False)
            )
            with (
                _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="1"),
                mock.patch.object(
                    vr,
                    "get_forward",
                    return_value=SimpleNamespace(forward_batch=decode_fb),
                ),
            ):
                out_dec = vr.vision_topk(moe20, logits[:2], None)
            for row in (0, 1):
                self.assertNotIn(180, out_dec.topk_ids[row].tolist())

    def test_cuda_dispatch_single_kernel_and_multimodal_bos_restore(self):
        moe = _make_fake_moe(layer_id=20)
        # 6 rows = 2 DP slots x 3 rows/slot.
        # Slot 0: rows 0 (live BOS), 1 (live text), 2 (DP padded zero -> MUST NOT restore BOS)
        # Slot 1: rows 3 (live image), 4 (live BOS), 5 (trailing padded zero -> MUST NOT restore BOS)
        logits = torch.randn(6, 384, dtype=torch.float32)
        input_ids = torch.tensor([0, 42, 0, 129264, 0, 0], dtype=torch.int32)
        num_non_padded = torch.tensor(5, dtype=torch.int32)
        dp_real_rows = torch.tensor([2, 2], dtype=torch.int64)

        calls = []

        def fake_fused_gate(scores, bias, **kwargs):
            calls.append((scores.shape, bias, kwargs))
            m = scores.shape[0]
            w = torch.ones((m, kwargs["topk"]), dtype=torch.float32)
            tag = 180 if bias[180].item() > -1000.0 else 7
            idx = torch.full((m, kwargs["topk"]), tag, dtype=torch.int32)
            if kwargs.get("packed_out") is not None:
                kwargs["packed_out"].fill_(tag)
            return w, idx

        def fake_finish(_moe, _logits, w, idx, _ntnp, _info, padded_rows_masked=False):
            return w, idx

        with (
            _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="1"),
            mock.patch.object(vr, "is_cuda", return_value=True),
            mock.patch.object(vr, "_finish_vision_topk", side_effect=fake_finish),
            mock.patch.object(
                vr,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_megamoe=lambda: False),
            ),
            mock.patch(
                "sglang.kernels.ops.moe.moe_fused_gate.moe_fused_gate",
                side_effect=fake_fused_gate,
            ),
        ):
            # Case 1: Text-only batch -> single moe_fused_gate call with bias_alt=orig, bos_token_id=0
            calls.clear()
            with mock.patch.object(vr, "_batch_has_vision_tokens", return_value=False):
                vr.vision_topk(
                    moe, logits, input_ids, num_token_non_padded=num_non_padded
                )
            self.assertEqual(len(calls), 1)
            _, bias_used, kw = calls[0]
            self.assertEqual(bias_used[180].item(), vr._NON_BOS_MASK_PENALTY)
            self.assertIs(kw["bias_alt"], moe.gate.e_score_correction_bias)
            self.assertEqual(kw["bias_alt_token_id"], 0)

            # Case 2: Multimodal prefill -> restores ONLY live BOS rows 0 and 4
            # (excludes DP-padded row 2 and trailing-padded row 5)
            calls.clear()
            mm_fb = SimpleNamespace(
                forward_mode=SimpleNamespace(is_extend=lambda: True),
                contains_image_inputs=lambda: True,
                contains_video_inputs=lambda: False,
                moe_dp_real_rows=lambda: dp_real_rows,
            )
            moe.topk.topk_config.runner_backend = SimpleNamespace(
                is_flashinfer_mxfp4=lambda: True
            )
            with mock.patch.object(
                vr, "get_forward", return_value=SimpleNamespace(forward_batch=mm_fb)
            ):
                out_mm = vr.vision_topk(
                    moe, logits, input_ids, num_token_non_padded=num_non_padded
                )
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][2]["bias_alt_token_id"], 129264)
            self.assertEqual(
                calls[0][2]["bias_alt"][180].item(), vr._NON_BOS_MASK_PENALTY
            )
            self.assertEqual(calls[1][0], (2, 384))
            self.assertIs(calls[1][1], moe.gate.e_score_correction_bias)
            for row, expected_tag in (
                (0, 180),
                (1, 7),
                (2, 7),
                (3, 7),
                (4, 180),
                (5, 7),
            ):
                self.assertEqual(out_mm.topk_ids[row, 0].item(), expected_tag)
                self.assertEqual(out_mm.packed_topk_ids[row, 0].item(), expected_tag)

    def test_mega_gate_skips_only_guarded_layers(self):
        import sglang.srt.layers.moe.mega_gate as mg

        def _prep_mega_moe(layer_id: int):
            moe = _make_fake_moe(layer_id=layer_id)
            moe.topk.enable_waterfill = False
            moe.num_fused_shared_experts = 0
            moe.is_hash = False
            moe.gate.weight = torch.empty((384, 5120), dtype=torch.bfloat16)
            moe.config.num_experts_per_tok = 6
            moe.topk.topk_config.sqrtsoftplus_log1p = True
            moe.topk.topk_config.use_grouped_topk = False
            moe.topk.topk_config.custom_routing_function = None
            moe.topk.topk_config.torch_native = False
            return moe

        moe20 = _prep_mega_moe(20)
        moe19 = _prep_mega_moe(19)
        moe36 = _prep_mega_moe(36)

        det_exec = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        )
        with (
            mock.patch.object(mg, "_device_sm", 100),
            mock.patch.object(mg, "get_exec", return_value=det_exec),
        ):
            with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="0"):
                self.assertTrue(mg.mega_gate_supported(moe20))
            with _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD="1"):
                self.assertFalse(mg.mega_gate_supported(moe20))
                self.assertTrue(mg.mega_gate_supported(moe19))
                self.assertTrue(mg.mega_gate_supported(moe36))

    def test_bos_massive_activation_suppression_simulation(self):
        """Simulate L20 E180 massive-activation sink: BOS preserved, non-BOS protected."""
        moe20 = _make_fake_moe(layer_id=20)
        torch.manual_seed(42)
        hidden_dim = 64
        # Expert 180 produces a ~100x massive activation along dim 0 (BOS sink);
        # all other 383 experts produce unit-scale outputs.
        expert_outputs = torch.randn(384, hidden_dim, dtype=torch.float32) * 0.1
        expert_outputs[180] = 0.0
        expert_outputs[180, 0] = 100.0

        # Two tokens: row 0 is BOS (id=0), row 1 is an early non-BOS token (id=42)
        # whose router logits mistakenly peak on L20 E180 (the collapse trigger).
        logits = torch.randn(2, 384, dtype=torch.float32) * 0.5
        logits[0, 180] = 12.0
        logits[1, 180] = 10.0
        input_ids = torch.tensor([0, 42], dtype=torch.int32)

        def fake_finish(_moe, _logits, w, idx, _ntnp, _info, padded_rows_masked=False):
            return w, idx

        def run_moe_output(guard_val: str) -> torch.Tensor:
            with (
                _temp_env(SGLANG_DSV41_NON_BOS_EXPERT_GUARD=guard_val),
                mock.patch.object(vr, "is_cuda", return_value=False),
                mock.patch.object(vr, "_finish_vision_topk", side_effect=fake_finish),
                mock.patch.object(
                    vr,
                    "get_moe_a2a_backend",
                    return_value=SimpleNamespace(is_megamoe=lambda: False),
                ),
            ):
                out = vr.vision_topk(moe20, logits, input_ids)
            selected = expert_outputs[out.topk_ids.long()]  # [2, top_k, hidden_dim]
            return (selected * out.topk_weights.unsqueeze(-1)).sum(dim=1)

        y_base = run_moe_output("0")
        y_guard = run_moe_output("1")

        # Without guard: both BOS and non-BOS explode into the massive-activation sink
        self.assertGreater(y_base[0].norm().item(), 50.0)
        self.assertGreater(y_base[1].norm().item(), 50.0)

        # With guard: BOS retains bitwise-identical massive-activation sink;
        # non-BOS avoids E180 and stays at normal activation scale.
        self.assertTrue(torch.equal(y_guard[0], y_base[0]))
        self.assertLess(y_guard[1].norm().item(), 5.0)


if __name__ == "__main__":
    unittest.main()
