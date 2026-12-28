"""Unit tests for Ascend 950 DeepSeek-V4.1 FlashMLA prefill helpers and gating."""

import types
import unittest

import torch

from sglang.srt.environ import envs
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")

maybe_stub_npu()  # must precede any import that pulls in torch_npu

from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    LowRatioCompressAscendBackendMixin,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE


class _FlashMLAPrefillHarness(LowRatioCompressAscendBackendMixin):
    def __init__(self, sliding_window: int = 128, enabled: bool = True):
        self._dsv4_sliding_window_size = sliding_window
        self._dsv41_prefill_gather = {}
        self.use_dsv41_flashmla_prefill = enabled
        self.forward_metadata = types.SimpleNamespace(dsv4_cp_full_fields=None)


def _make_stub_backend(sliding_window: int = 128, enabled: bool = True):
    return _FlashMLAPrefillHarness(sliding_window=sliding_window, enabled=enabled)


class _FakeMode:
    def __init__(self, extend_no_spec: bool):
        self._extend_no_spec = extend_no_spec

    def is_extend_without_speculative(self) -> bool:
        return self._extend_no_spec


class TestNpuDsv41FlashMLAPrefill(CustomTestCase):
    def test_rope_cos_sin_cache(self):
        angles = torch.linspace(0.0, 3.0, 16 * 32).view(16, 32)
        freqs = torch.complex(angles.cos(), angles.sin())
        rope = Dsv4NpuRoPE(freqs)
        cache = rope.ensure_cos_sin_cache()
        self.assertEqual(tuple(cache.shape), (16, 64))
        self.assertEqual(cache.dtype, torch.float32)
        self.assertTrue(torch.allclose(cache[:, :32], angles.cos()))
        self.assertTrue(torch.allclose(cache[:, 32:], angles.sin()))
        # Cached hit returns identical tensor object
        self.assertIs(rope.ensure_cos_sin_cache(allow_build=False), cache)

    def test_cpu_int_list_rejects_non_cpu_tensor(self):
        self.assertEqual(
            LowRatioCompressAscendBackendMixin._dsv41_cpu_int_list(
                torch.tensor([128, 256], dtype=torch.int32)
            ),
            [128, 256],
        )
        # Non-CPU torch.Tensor must return None rather than triggering D2H sync
        meta_tensor = torch.empty((2,), dtype=torch.int32, device="meta")
        self.assertIsNone(
            LowRatioCompressAscendBackendMixin._dsv41_cpu_int_list(meta_tensor)
        )

    def test_fused_config_gating_and_fallbacks(self):
        be = _make_stub_backend(enabled=True)
        angles = torch.linspace(0.0, 1.0, 16 * 32).view(16, 32)
        freqs = torch.complex(angles.cos(), angles.sin())
        positions = torch.arange(8, dtype=torch.int32)
        fb = types.SimpleNamespace(
            forward_mode=_FakeMode(True),
            seq_lens_cpu=torch.tensor([128], dtype=torch.int32),
        )
        base_kwargs = dict(
            forward_batch=fb,
            positions=positions,
            freqs_cis=freqs,
            rotary_emb=None,
            n_local_heads=64,
            n_local_groups=8,
            head_dim=512,
            q_head_norm=False,
            rms_norm_eps=1e-6,
            num_tokens=8,
            q_padded=False,
            lora_active=False,
            in_bcg=False,
            cp_active=False,
        )
        with envs.SGLANG_NPU_DSV41_FUSED_FLASHMLA_PREFILL.override(True):
            cfg = be.dsv41_fused_flashmla_prefill_config(**base_kwargs)
            self.assertIsNotNone(cfg)
            self.assertEqual(cfg.n_wv_group, 8)
            self.assertFalse(cfg.enable_q_norm)
            self.assertEqual(tuple(cfg.cos_sin.shape), (16, 64))

            # Fallback cases: feature off, CP, BCG, LoRA, q_padded, decode, over-limit
            for override in (
                {"cp_active": True},
                {"in_bcg": True},
                {"lora_active": True},
                {"q_padded": True},
                {"num_tokens": 0},
                {"n_local_heads": 32},
                {
                    "forward_batch": types.SimpleNamespace(
                        forward_mode=_FakeMode(False),
                        seq_lens_cpu=torch.tensor([128], dtype=torch.int32),
                    )
                },
                {
                    "forward_batch": types.SimpleNamespace(
                        forward_mode=_FakeMode(True),
                        seq_lens_cpu=[be._DSV41_FLASHMLA_DIRECT_MAX_CMP_ROWS + 1],
                    )
                },
            ):
                kw = dict(base_kwargs, **override)
                self.assertIsNone(be.dsv41_fused_flashmla_prefill_config(**kw))

        with envs.SGLANG_NPU_DSV41_FUSED_FLASHMLA_PREFILL.override(False):
            self.assertIsNone(be.dsv41_fused_flashmla_prefill_config(**base_kwargs))

        be_off = _make_stub_backend(enabled=False)
        with envs.SGLANG_NPU_DSV41_FUSED_FLASHMLA_PREFILL.override(True):
            self.assertIsNone(be_off.dsv41_fused_flashmla_prefill_config(**base_kwargs))

    def test_prefill_swa_plan_paged_bs1_and_bs2(self):
        be = _make_stub_backend(sliding_window=128)
        page = 128
        win_cache = torch.empty((16, page, 1, 544), dtype=torch.uint8)

        # bs=1: seq_len=300, q_len=100 -> first_pos=200 -> min_pos=73, last_pos=299
        fm = types.SimpleNamespace(
            request_window_layout=None,
            swa_page_table=torch.tensor([[3, 7, 11, 0]], dtype=torch.int32),
            actual_seq_lengths_q_pa_cpu=[0, 100],
            dsv41_win_sparse_indices=torch.full((100, 1, 128), 200, dtype=torch.int32),
        )
        fb = types.SimpleNamespace(
            seq_lens_cpu=[300],
            extend_seq_lens_cpu=[100],
            extend_prefix_lens_cpu=[200],
        )
        win_size, segs, win_idx = be._dsv41_prefill_swa_plan(fm, fb, win_cache, 100)
        self.assertEqual(win_size, 299 - 73 + 1)
        expected_segs = torch.tensor(
            [[3, 73, 128, 0], [7, 0, 128, 55], [11, 0, 44, 183]], dtype=torch.int32
        )
        self.assertTrue(torch.equal(segs, expected_segs))
        self.assertTrue(
            torch.equal(win_idx, torch.full((100, 128), 200 - 73, dtype=torch.int32))
        )

        # bs=2 multi-request
        fm2 = types.SimpleNamespace(
            request_window_layout=None,
            swa_page_table=torch.tensor([[1, 2, 0], [4, 5, 6]], dtype=torch.int32),
            actual_seq_lengths_q_pa_cpu=[0, 40, 100],
            dsv41_win_sparse_indices=torch.cat(
                [
                    torch.full((40, 1, 128), 10, dtype=torch.int32),
                    torch.full((60, 1, 128), 250, dtype=torch.int32),
                ],
                dim=0,
            ),
        )
        fb2 = types.SimpleNamespace(
            seq_lens_cpu=[150, 300],
            extend_seq_lens_cpu=[40, 60],
            extend_prefix_lens_cpu=[110, 240],
        )
        win_size2, segs2, win_idx2 = be._dsv41_prefill_swa_plan(
            fm2, fb2, win_cache, 100
        )
        # req0: [0, 149] -> 150 rows; req1: [113, 299] -> 187 rows
        self.assertEqual(win_size2, 150 + 187)
        self.assertEqual(int(win_idx2[0, 0]), 10)
        self.assertEqual(int(win_idx2[40, 0]), 150 + (250 - 113))
        self.assertEqual(int(segs2.shape[0]), 2 + 3)

    def test_compact_gather_shared_pages_and_holes(self):
        be = _make_stub_backend()
        fm = types.SimpleNamespace(
            c2_page_table=torch.tensor([[3, 4, 5], [3, 1, 2]], dtype=torch.int32),
            actual_seq_lengths_q_pa_cpu=[0, 1, 3],
            dsv41_cmp_topk_length_c2=torch.tensor([4, 3, 0]),
        )
        fb = types.SimpleNamespace(seq_lens_cpu=[24, 24])
        cache = torch.empty((6, 4, 1, 320), dtype=torch.uint8)
        topk = torch.tensor(
            [[3, 4, 4, -1], [3, 6, 12, 1], [1, 2, 3, 4]], dtype=torch.int32
        )
        plan = be._dsv41_prefill_compressed_kv(fm, fb, 2, cache, topk, 3)
        size, segments, ids = plan
        self.assertEqual(size, 3)
        self.assertEqual(segments.tolist(), [[1, 2, 3, 0], [3, 3, 4, 1], [4, 0, 1, 2]])
        self.assertEqual(ids.tolist(), [[1, 2, 2, -1], [1, 0, -1, -1], [-1] * 4])
        self.assertIs(be._dsv41_prefill_compressed_kv(fm, fb, 2, cache, topk, 3), plan)
        empty = torch.full_like(topk, -1)
        size, segments, ids = be._dsv41_prefill_compressed_kv(
            fm, fb, 2, cache, empty, 3
        )
        self.assertEqual(size, 0)
        self.assertEqual(segments.shape, (0, 4))
        self.assertTrue(torch.equal(ids, empty))

    def test_prefill_cmp_plan_bs1_and_bs2(self):
        be = _make_stub_backend()
        page = 128
        cmp_cache = torch.empty((16, page, 1, 320), dtype=torch.uint8)
        fm = types.SimpleNamespace(
            c2_page_table=torch.tensor([[2, 9, 0], [5, 6, 0]], dtype=torch.int32),
            actual_seq_lengths_q_pa_cpu=[0, 32, 80],
        )
        fb = types.SimpleNamespace(
            seq_lens_cpu=[300, 400],  # cmp_lens = [150, 200]
            extend_seq_lens_cpu=[32, 48],
        )
        topk = torch.arange(8, dtype=torch.int32).expand(80, -1)
        fm.dsv41_cmp_topk_length_c2 = torch.full((80,), 7, dtype=torch.int32)
        cmp_size, segs, ids = be._dsv41_prefill_compressed_kv(
            fm, fb, 2, cmp_cache, topk, 80
        )
        self.assertEqual(cmp_size, 350)
        self.assertEqual(int(ids[0, 0]), 0)
        self.assertEqual(int(ids[32, 0]), 150)
        self.assertEqual(int(ids[32, 7]), -1)
        expected_segs = torch.tensor(
            [[2, 0, 128, 0], [9, 0, 22, 128], [5, 0, 128, 150], [6, 0, 72, 278]],
            dtype=torch.int32,
        )
        self.assertTrue(torch.equal(segs, expected_segs))


if __name__ == "__main__":
    unittest.main()
