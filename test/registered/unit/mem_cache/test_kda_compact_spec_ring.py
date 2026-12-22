"""Spec-only KDA keeps its fold window when omitting decode records."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.configs.mamba_utils import KimiLinearCacheParams, KimiLinearStateShape
from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.runner_backend_utils import replay_hooks
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def params():
    return KimiLinearCacheParams(
        shape=KimiLinearStateShape.create(tp_world_size=1, num_heads=2, head_dim=16),
        layers=[0, 1],
    )


def build(decode=False, spec=True):
    cfg = params()
    return MambaPool(
        size=4,
        spec_state_size=2,
        cache_params=cfg,
        mamba_layer_ids=cfg.layers,
        device="cpu",
        speculative_num_draft_tokens=6,
        enable_linear_replayssm_spec=spec,
        enable_linear_replayssm=decode,
    )


class TestCompactKDA(unittest.TestCase):
    def test_baseline(self):
        with envs.SGLANG_ROCM_KDA_COMPACT_SPEC_RING.override(False):
            pool = build()
        self.assertIsNotNone(pool.mamba_cache.replayssm_d)
        self.assertIsNotNone(pool.mamba_cache.replayssm_k)
        self.assertIsNone(pool.replayssm_write_pos)

    def test_spec_only(self):
        with (
            patch.object(torch.version, "hip", "test"),
            envs.SGLANG_ROCM_KDA_COMPACT_SPEC_RING.override(True),
        ):
            pool = build()
            s = pool.mamba_cache
            self.assertIsNone(s.replayssm_d)
            self.assertIsNone(s.replayssm_k)
            self.assertIsNone(pool.replayssm_write_pos)
            self.assertTrue(pool.replayssm_spec_fold)
            self.assertFalse(pool.replayssm_request_ring)
            self.assertIsNotNone(pool.replayssm_pending_accept_len)
            self.assertEqual(tuple(s.replayssm_g.shape), (2, 5, 2, 16, 16))
            self.assertEqual(tuple(s.replayssm_beta.shape), (2, 5, 2, 16))
            self.assertEqual(s.replayssm_g.dtype, torch.float32)
            self.assertEqual(s.replayssm_rawv.dtype, torch.bfloat16)
            self.assertEqual(s.replayssm_rawv.shape, s.replayssm_rawk.shape)
            self.assertEqual(s.replayssm_rawv.shape, s.replayssm_g.shape)
            n = sum(
                v.nbytes
                for v in (
                    s.replayssm_g,
                    s.replayssm_beta,
                    s.replayssm_rawv,
                    s.replayssm_rawk,
                )
            )
            self.assertEqual(
                n, 5 * params().replayssm_ring_bytes_per_req(16, decode=False)
            )
            with (
                patch.object(replay_hooks, "_HOOKS", [lambda: True]),
                self.assertRaisesRegex(RuntimeError, "ReplaySSM"),
            ):
                replay_hooks.save_recurrent_state(
                    SimpleNamespace(mamba_pool=pool), torch.tensor([1])
                )

    def test_plain_replay(self):
        with (
            patch.object(torch.version, "hip", "test"),
            envs.SGLANG_ROCM_KDA_COMPACT_SPEC_RING.override(True),
        ):
            p = build(decode=True, spec=False)
            self.assertIsNotNone(p.replayssm_write_pos)
            self.assertIsNotNone(p.mamba_cache.replayssm_d)
            self.assertIsNotNone(p.mamba_cache.replayssm_k)

    def test_non_hip(self):
        with (
            patch.object(torch.version, "hip", None),
            envs.SGLANG_ROCM_KDA_COMPACT_SPEC_RING.override(True),
        ):
            self.assertIsNotNone(build().mamba_cache.replayssm_d)

    def test_production_bytes(self):
        cfg = KimiLinearCacheParams(
            shape=KimiLinearStateShape.create(
                tp_world_size=8, num_heads=96, head_dim=128
            ),
            layers=list(range(69)),
        )
        with (
            patch.object(torch.version, "hip", "test"),
            envs.SGLANG_ROCM_KDA_COMPACT_SPEC_RING.override(True),
        ):
            full = cfg.replayssm_ring_bytes_per_req(16, decode=True)
            self.assertEqual(full, cfg.replayssm_ring_bytes_per_req(16))
            self.assertEqual(
                full - cfg.replayssm_ring_bytes_per_req(16, decode=False), 6782976
            )

    def test_kda_routes_spec_only_to_same_packed_path(self):
        from unittest.mock import Mock

        from sglang.srt.layers.attention.linear import kda_backend

        class Layer:
            layer_id = 0
            _k3_deferred_f_b = True
            head_k_dim = head_v_dim = 16
            num_v_heads = 2
            conv_weights = bias = A_log = dt_bias = lower_bound = None

            @property
            def _k3_fused_decode_args(self):
                raise AssertionError("KDA unexpectedly entered fused decode")

        for flag in (True, False):
            with (
                self.subTest(flag=flag),
                patch.object(torch.version, "hip", "test"),
                envs.SGLANG_ROCM_KDA_COMPACT_SPEC_RING.override(flag),
            ):
                pool = build()
                inst = SimpleNamespace(
                    state_layer_cache=pool.mamba_cache.at_layer_idx,
                    forward_metadata=SimpleNamespace(
                        query_start_loc=None, mamba_cache_indices=torch.tensor([1, 2])
                    ),
                    kernel_dispatcher=SimpleNamespace(
                        supports_packed_decode=True,
                        packed_decode=Mock(return_value="packed"),
                    ),
                    track_mamba_state_decode=Mock(),
                    _maybe_flush_kda_lazy_fold=Mock(),
                )
                x = torch.ones(2, 96)
                with (
                    patch.object(kda_backend, "causal_conv1d_update", return_value=x),
                    patch.object(
                        kda_backend,
                        "is_gfx95_supported",
                        side_effect=AssertionError("unexpected fused branch"),
                    ),
                ):
                    self.assertEqual(
                        kda_backend.KDAAttnBackend.forward_decode(
                            inst, Layer(), object(), x, x, x
                        ),
                        "packed",
                    )
                kw = inst.kernel_dispatcher.packed_decode.call_args.kwargs
                self.assertIsNotNone(kw["replayssm_g"])
                self.assertEqual(kw["replayssm_d"] is None, flag)
                self.assertEqual(kw["replayssm_k"] is None, flag)
                self.assertIsNone(kw["replayssm_write_pos"])
                inst.track_mamba_state_decode.assert_called_once()
                inst._maybe_flush_kda_lazy_fold.assert_called_once()

    def test_both_modes_keep_decode_records(self):
        with (
            patch.object(torch.version, "hip", "test"),
            envs.SGLANG_ROCM_KDA_COMPACT_SPEC_RING.override(True),
        ):
            cache = build(decode=True, spec=True).mamba_cache
            self.assertIsNotNone(cache.replayssm_d)
            self.assertIsNotNone(cache.replayssm_k)
            self.assertIsNotNone(cache.replayssm_rawk)
            self.assertIsNotNone(cache.replayssm_rawv)


if __name__ == "__main__":
    unittest.main()
