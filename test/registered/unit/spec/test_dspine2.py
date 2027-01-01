# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.speculative.dspine2 import (
    FP8LinearWeight,
    choose_qsa_split_k,
    gdn_state_wy7_gated_norm_npu,
    max_qsa_split_rows,
)
from sglang.kernels.ops.speculative.dspine2_tail import (
    _filter_full_vocab_row_step,
    _sample_categorical_from_cdf,
)
from sglang.srt.configs.dspine2 import (
    Qwen4DSpine2Config,
    is_qwen4_dspine2_draft_config,
)
from sglang.srt.models.qwen4_dspine2 import (
    QSAKVPoolDesc,
    Qwen4DSpine2DraftModel,
    _checkpoint_weight_schema,
)
from sglang.srt.speculative.dspine2_worker import (
    _draft_graph_api,
    _supports_sampling_batch,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def make_dspine2_hf_config(**overrides):
    dspine2_cfg = {
        "version": 2,
        "hidden_size": 2048,
        "vocab_size": 248320,
        "num_hidden_layers": 5,
        "intermediate_size": 6144,
        "num_proposals": 7,
        "block_size": 8,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000_000.0,
        "target_layer_ids": [19, 23, 27, 31, 35],
        "qsa_target_layers": [23, 27, 31, 35, 39],
        "gdn_layer_map": [None, None, 34, 34, 38],
        "gdn_modes": ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
    }
    dspine2_cfg.update(overrides.pop("dspine2_config", {}))
    dflash_cfg = {
        "block_size": 8,
        "zero_draft_kv": True,
        "mask_token_id": 248077,
        "target_layer_ids": [19, 23, 27, 31, 35],
    }
    dflash_cfg.update(overrides.pop("dflash_config", {}))
    fields = {
        "architectures": ["Qwen4DSpine2DraftModel"],
        "model_type": "qwen3",
        "dspine2_config": dspine2_cfg,
        "dflash_config": dflash_cfg,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestDSpine2ConfigAndAlgorithm(unittest.TestCase):
    def test_config_detection_and_parsing(self):
        hf_cfg = make_dspine2_hf_config()
        self.assertTrue(is_qwen4_dspine2_draft_config(hf_cfg))
        self.assertTrue(is_qwen4_dspine2_draft_config(vars(hf_cfg)))
        self.assertFalse(is_qwen4_dspine2_draft_config(None))
        self.assertFalse(
            is_qwen4_dspine2_draft_config(
                SimpleNamespace(architectures=["DFlashDraftModel"])
            )
        )

        cfg = Qwen4DSpine2Config.from_hf_config(hf_cfg)
        self.assertEqual(cfg.block_size, 8)
        self.assertEqual(cfg.num_proposals, 7)
        self.assertEqual(cfg.required_qsa_layers, (23, 27, 31, 35, 39))
        self.assertEqual(cfg.required_gdn_layers, (34, 38))

    def test_config_rejects_invalid_geometry(self):
        with self.assertRaisesRegex(ValueError, "version-2"):
            Qwen4DSpine2Config.from_hf_config(
                make_dspine2_hf_config(dspine2_config={"version": 1})
            )
        with self.assertRaisesRegex(ValueError, "8-token block"):
            Qwen4DSpine2Config.from_hf_config(
                make_dspine2_hf_config(
                    dspine2_config={"block_size": 16, "num_proposals": 15}
                )
            )
        with self.assertRaisesRegex(ValueError, "zero draft KV"):
            Qwen4DSpine2Config.from_hf_config(
                make_dspine2_hf_config(dflash_config={"zero_draft_kv": False})
            )
        with self.assertRaisesRegex(ValueError, "Unsupported DSPINE2 hidden_size"):
            Qwen4DSpine2Config.from_hf_config(
                make_dspine2_hf_config(dspine2_config={"hidden_size": 1024})
            )

    def test_speculative_algorithm_predicates(self):
        algo = SpeculativeAlgorithm.from_string("DSPINE2")
        self.assertTrue(algo.is_dspine2())
        self.assertTrue(algo.is_dflash())
        self.assertTrue(algo.is_dflash_family())
        self.assertTrue(algo.uses_block_verify())
        self.assertFalse(algo.supports_ragged_verify())
        self.assertFalse(algo.supports_watermark_block_verify())
        self.assertFalse(algo.has_draft_kv())
        self.assertFalse(algo.has_draft_model())
        self.assertFalse(algo.supports_mixed_chunk())
        self.assertFalse(algo.supports_decode_radix_cache())

    def test_qsa_split_k_bounds(self):
        for num_sms in (40, 78, 108, 132, 148):
            for num_kv_heads in (1, 2):
                cap = max_qsa_split_rows(64, num_sms, num_kv_heads)
                for bs in range(1, 65):
                    sk = choose_qsa_split_k(bs, num_sms, num_kv_heads)
                    self.assertIn(sk, (1, 2, 4, 8, 16, 32))
                    self.assertLessEqual(bs * num_kv_heads * sk, cap)


class TestDSpine2AscendContracts(unittest.TestCase):
    def test_npu_graph_dispatch(self):
        device = SimpleNamespace(type="npu", index=0)
        api = Mock()
        api.current_device.return_value = 0
        with patch.object(torch, "npu", api, create=True), patch(
            "sglang.srt.speculative.dspine2_worker.is_cuda",
            side_effect=AssertionError("unexpected CUDA probe"),
        ):
            self.assertEqual(_draft_graph_api(device), (api, api.NPUGraph))
            api.NPUGraph = None
            with self.assertRaises(RuntimeError):
                _draft_graph_api(device)

    def test_bf16_pack(self):
        w = torch.ones(16, 16, dtype=torch.bfloat16)
        pack = FP8LinearWeight.from_bf16(w, use_fp8=False)
        self.assertFalse(pack.use_fp8)
        self.assertIsNone(pack.w_fp8_row)
        self.assertIsNone(pack.scale_2d)
        torch.testing.assert_close(pack.w_bf16, w)

    def test_page_views(self):
        def describe(k, v):
            return QSAKVPoolDesc.from_npu_bf16(
                k, v, heads=2, page_size=128, device=k.device
            )

        k = torch.empty(3, 129, 2, 256, dtype=torch.bfloat16)[:, :128]
        for x in (k, k.transpose(1, 2)):
            desc = describe(x, x)
            self.assertEqual(desc.k_buf.data_ptr(), k.data_ptr())
            self.assertEqual(desc.stride_ks, 129 * 2 * 256)
            self.assertEqual(desc.stride_kh, 256)
            self.assertEqual(desc.stride_kp, 512)
            self.assertEqual(desc.page_size, 128)
        self.assertFalse(describe(k[0], k[0]).is_hnd)
        with self.assertRaises(ValueError):
            describe(k, k.to(torch.int8))
        with self.assertRaises(ValueError):
            describe(k[:, :127], k[:, :127])

    def test_gdn_state_wy7_gated_norm_npu_parity(self):
        torch.manual_seed(0)
        c, n_hv = 2, 2
        scale = 128.0**-0.5
        q_hv = torch.randn(c, n_hv, 7, 128, dtype=torch.float32) * 0.2
        k_hv = torch.nn.functional.normalize(
            torch.randn(c, n_hv, 7, 128, dtype=torch.float32), dim=-1
        )
        v_hv = torch.randn(c, n_hv, 7, 128, dtype=torch.float32) * 0.2
        g = -torch.rand(c, n_hv, 7, dtype=torch.float32) * 0.3
        beta = torch.rand(c, n_hv, 7, dtype=torch.float32) * 0.5
        z_off = 16
        z_in = torch.randn(c * 7, z_off + n_hv * 128, dtype=torch.bfloat16)
        ssm_pool = (torch.randn(4, n_hv, 128, 128, dtype=torch.float32) * 0.1).to(
            torch.bfloat16
        )
        mamba_slots = torch.tensor([1, -1], dtype=torch.int32)
        valid_prev = torch.tensor([True, True], dtype=torch.bool)
        norm_w = torch.randn(128, dtype=torch.bfloat16)

        for is_wy in (False, True):
            o_out = torch.empty((c * 7, n_hv * 128), dtype=torch.bfloat16)
            gdn_state_wy7_gated_norm_npu(
                q_hv,
                k_hv,
                v_hv,
                g,
                beta,
                z_in,
                ssm_pool,
                mamba_slots,
                valid_prev,
                norm_w,
                o_out,
                z_off,
                1e-6,
                is_wy=is_wy,
                k_last=True,
                direct_batch_state=False,
            )
            ref = torch.zeros_like(o_out)
            for m in range(c):
                raw_sl = int(mamba_slots[m].item())
                sv = bool(valid_prev[m].item()) and raw_sl >= 0
                for h in range(n_hv):
                    s_cur = ssm_pool[max(raw_sl, 0), h].float().t().clone() if sv else torch.zeros((128, 128))
                    o7 = torch.zeros((7, 128), dtype=torch.float32)
                    if not is_wy:
                        o7 = (q_hv[m, h] @ s_cur) * scale
                    else:
                        for t in range(7):
                            s_cur = s_cur * torch.exp(g[m, h, t])
                            err = (v_hv[m, h, t] - k_hv[m, h, t] @ s_cur) * beta[m, h, t]
                            s_cur = s_cur + torch.outer(k_hv[m, h, t], err)
                            o7[t] = (q_hv[m, h, t] * scale) @ s_cur
                    for t in range(7):
                        row = m * 7 + t
                        z_s = z_in[row, z_off + h * 128 : z_off + (h + 1) * 128].float()
                        inv_o = torch.rsqrt((o7[t] * o7[t]).mean() + 1e-6)
                        ref[row, h * 128 : (h + 1) * 128] = (
                            o7[t] * inv_o * norm_w.float() * torch.sigmoid(z_s)
                        ).to(torch.bfloat16)
            self.assertLess((o_out.float() - ref.float()).abs().max().item(), 5e-2)


class TestDSpine2ModelSchemaAndSampling(unittest.TestCase):
    def test_load_weights_validation(self):
        model = Qwen4DSpine2DraftModel(make_dspine2_hf_config())
        schema = _checkpoint_weight_schema()
        self.assertIn("bridge.core_ids", schema)
        self.assertIn("layers.4.gdn_reader.A_log", schema)
        self.assertNotIn("layers.2.gdn_reader.A_log", schema)

        with self.assertRaisesRegex(ValueError, "Unexpected DSPINE2"):
            model.load_weights([("unexpected.weight", torch.zeros(1))])

        with self.assertRaisesRegex(ValueError, "expected"):
            model.load_weights([("norm.weight", torch.zeros((16,), dtype=torch.bfloat16))])

        good = torch.zeros((2048,), dtype=torch.bfloat16)
        loaded = model.load_weights([("model.norm.weight", good)])
        self.assertEqual(loaded, {"model.norm.weight"})
        with self.assertRaisesRegex(ValueError, "Duplicate DSPINE2"):
            model.load_weights([("norm.weight", good)])

        with self.assertRaisesRegex(ValueError, "Missing DSPINE2"):
            model._validate_weights()

    def test_supports_sampling_batch(self):
        def _make_batch(reqs, *, all_greedy=False):
            info = SimpleNamespace(
                facts=SimpleNamespace(all_greedy=all_greedy),
                temperatures=torch.ones(len(reqs)),
                top_ks=torch.full((len(reqs),), 20, dtype=torch.int32),
            )
            return SimpleNamespace(sampling_info=info, reqs=reqs)

        ok_req = SimpleNamespace(
            sampling_params=SimpleNamespace(temperature=0.7, top_k=20)
        )
        self.assertTrue(_supports_sampling_batch(_make_batch([ok_req] * 4), 4))
        self.assertFalse(_supports_sampling_batch(_make_batch([ok_req] * 9), 9))
        self.assertFalse(
            _supports_sampling_batch(_make_batch([ok_req], all_greedy=True), 1)
        )
        greedy_req = SimpleNamespace(
            sampling_params=SimpleNamespace(temperature=0.0, top_k=1)
        )
        self.assertFalse(_supports_sampling_batch(_make_batch([ok_req, greedy_req]), 2))
        wide_k_req = SimpleNamespace(
            sampling_params=SimpleNamespace(temperature=0.7, top_k=128)
        )
        self.assertFalse(_supports_sampling_batch(_make_batch([wide_k_req]), 1))

    def test_filter_full_vocab_and_cdf_sampling(self):
        logits = torch.tensor(
            [
                [1.0, 5.0, 3.0, 2.0, 0.0],
                [4.0, 4.0, 2.0, 1.0, 0.0],
            ],
            dtype=torch.float32,
        )
        temps = torch.tensor([1.0, 1.0], dtype=torch.float32)
        top_ks = torch.tensor([2, 1], dtype=torch.int32)
        top_ps = torch.tensor([1.0, 1.0], dtype=torch.float32)
        min_ps = torch.tensor([0.0, 0.0], dtype=torch.float32)
        is_greedy = torch.tensor([False, True], dtype=torch.bool)

        probs = _filter_full_vocab_row_step(
            logits,
            temps,
            top_ks,
            top_ps,
            min_ps,
            is_greedy,
            need_sort=True,
        )
        # Row 0: top_k=2 keeps tokens 1 (5.0) and 2 (3.0)
        self.assertGreater(probs[0, 1].item(), 0.0)
        self.assertGreater(probs[0, 2].item(), 0.0)
        self.assertEqual(probs[0, 0].item(), 0.0)
        self.assertEqual(probs[0, 3].item(), 0.0)
        self.assertAlmostEqual(probs[0].sum().item(), 1.0, places=6)
        # Row 1: greedy tie between token 0 and 1 picks lowest token id (0)
        self.assertEqual(probs[1, 0].item(), 1.0)
        self.assertEqual(probs[1, 1:].sum().item(), 0.0)

        u = torch.tensor([[0.01], [0.99]], dtype=torch.float32)
        chosen = _sample_categorical_from_cdf(probs, u)
        self.assertEqual(chosen[0].item(), 1)
        self.assertEqual(chosen[1].item(), 0)

    def test_from_npu_bf16_accepts_fia_4d_layout(self):
        from sglang.srt.models.qwen4_dspine2 import QSAKVPoolDesc

        k = torch.zeros((16, 1, 2, 256), dtype=torch.bfloat16)
        v = torch.zeros((16, 1, 2, 256), dtype=torch.bfloat16)
        desc = QSAKVPoolDesc.from_npu_bf16(
            k, v, heads=2, page_size=1, device=torch.device("cpu")
        )
        self.assertFalse(desc.is_hnd)
        self.assertEqual(desc.k_buf.shape, (16, 2, 256))

    def test_gdn_state_wy7_npu_pre_masks_invalid_and_nan_slots(self):
        from sglang.kernels.ops.speculative.dspine2 import gdn_state_wy7_gated_norm_npu

        c, n_hv = 2, 2
        q_hv = torch.randn(c, n_hv, 7, 128)
        k_hv = torch.randn(c, n_hv, 7, 128)
        v_hv = torch.randn(c, n_hv, 7, 128)
        g = torch.zeros(c, n_hv, 7)
        beta = torch.full((c, n_hv, 7), 0.1)
        z_in = torch.randn(c * 7, n_hv * 128, dtype=torch.bfloat16)
        ssm_pool = torch.full((4, n_hv, 128, 128), float("nan"), dtype=torch.bfloat16)
        # Row 0 invalid via valid_prev=False with OOB slot 99; row 1 invalid via slot -1.
        mamba_slots = torch.tensor([99, -1], dtype=torch.int32)
        valid_prev = torch.tensor([False, True], dtype=torch.bool)
        norm_w = torch.ones(128, dtype=torch.bfloat16)
        o_out = torch.empty(c * 7, n_hv * 128, dtype=torch.bfloat16)
        gdn_state_wy7_gated_norm_npu(
            q_hv,
            k_hv,
            v_hv,
            g,
            beta,
            z_in,
            ssm_pool,
            mamba_slots,
            valid_prev,
            norm_w,
            o_out,
            0,
            1e-6,
            is_wy=True,
            k_last=False,
            direct_batch_state=False,
        )
        self.assertTrue(torch.isfinite(o_out).all())


if __name__ == "__main__":
    unittest.main()
