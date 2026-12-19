from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.qsa import mqa as mqa_module
from sglang.srt.layers.attention.qsa import qsa_indexer as qsa_indexer_module
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeCudaTensor:
    """Minimal CPU-backed stand-in with ``is_cuda = True`` for dispatch tests."""

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def shape(self):
        return self._tensor.shape

    @property
    def dtype(self):
        return self._tensor.dtype

    @property
    def device(self):
        return self._tensor.device

    def __getitem__(self, item):
        return _FakeCudaTensor(self._tensor[item])

    def to(self, *args, **kwargs):
        return self._tensor.to(*args, **kwargs)


class TestQSAIndexerPrefillDispatch(CustomTestCase):
    def _run_select(
        self,
        *,
        q_dtype: torch.dtype = torch.float8_e4m3fn,
        block_topk: int = 512,
        max_row_keys: int = 1025,
        sm120: bool = True,
        batch_invariant: bool = False,
        topk_v2_mode: int = 2,
    ):
        rows = 4
        q = _FakeCudaTensor(torch.zeros((rows, 4, 128), dtype=q_dtype))
        compressed_keys = torch.zeros((max_row_keys, 1, 128), dtype=q_dtype)
        row_starts = torch.zeros(rows, dtype=torch.int32)
        row_ends = torch.tensor([0, 17, max_row_keys, max_row_keys], dtype=torch.int32)
        query_positions = torch.tensor([0, 67, 4099, 4099], dtype=torch.long)
        seq_lens = torch.tensor([1, 68, 4100, 4100], dtype=torch.int32)
        indexer = SimpleNamespace(
            token_topk=block_topk * 4, compress_ratio=4, block_topk=block_topk
        )

        score_calls = []
        v2_calls = []
        fast_calls = []

        def fake_relative(
            q_chunk, k, starts, ends, width, score_scale=None, *, min_scored_len=0
        ):
            score_calls.append({"width": width, "min_scored_len": min_scored_len})
            return torch.zeros((q_chunk.shape[0], width), dtype=torch.float32)

        def fake_topk_v2(scores, seq_lens, *, out_offsets, out_indices):
            v2_calls.append(
                {
                    "scores_shape": tuple(scores.shape),
                    "seq_lens": seq_lens.tolist(),
                    "out_offsets": out_offsets.tolist(),
                }
            )
            out_indices.fill_(0)

        def fake_fast_topk(logits, starts, lengths, topk):
            fast_calls.append({"logits_shape": tuple(logits.shape), "topk": topk})
            return torch.zeros((logits.shape[0], topk), dtype=torch.int32)

        fake_topk_mod = SimpleNamespace(topk_transform_ragged_v2=fake_topk_v2)

        with (
            patch.object(qsa_indexer_module, "_is_npu", False),
            patch.object(qsa_indexer_module, "HAS_TILELANG", True),
            patch.object(qsa_indexer_module, "is_sm120", return_value=sm120),
            patch.object(
                qsa_indexer_module,
                "is_batch_invariant_mode_enabled",
                return_value=batch_invariant,
            ),
            patch.object(
                qsa_indexer_module.envs.SGLANG_TOPK_V2_MODE,
                "get",
                return_value=topk_v2_mode,
            ),
            patch.object(
                qsa_indexer_module,
                "qsa_mqa_prefill_relative",
                side_effect=fake_relative,
            ),
            patch.object(
                qsa_indexer_module, "qsa_fast_topk", side_effect=fake_fast_topk
            ),
            patch.dict(
                "sys.modules",
                {"sglang.kernels.ops.attention.dsv4.topk": fake_topk_mod},
            ),
        ):
            out = QSAIndexer.select_prefill_tokens(
                indexer,
                q,
                compressed_keys,
                row_starts,
                row_ends,
                query_positions,
                seq_lens,
                max_row_keys=max_row_keys,
                defer_expansion=True,
            )
        return out, score_calls, v2_calls, fast_calls

    def test_sm120_fp8_uses_streaming_topk_and_aligned_width(self):
        out, score_calls, v2_calls, fast_calls = self._run_select(max_row_keys=1025)
        self.assertEqual(tuple(out.shape), (4, 512))
        self.assertEqual(score_calls, [{"width": 1028, "min_scored_len": 512}])
        self.assertEqual(len(v2_calls), 1)
        self.assertEqual(v2_calls[0]["scores_shape"], (4, 1028))
        self.assertEqual(v2_calls[0]["seq_lens"], [0, 17, 1025, 1025])
        self.assertEqual(v2_calls[0]["out_offsets"], [0, 0, 0, 0])
        self.assertEqual(fast_calls, [])

    def test_guardrails_fall_back_to_qsa_fast_topk(self):
        fallback_cases = [
            {"sm120": False},
            {"q_dtype": torch.bfloat16},
            {"block_topk": 256},
            {"batch_invariant": True},
            {"topk_v2_mode": 0},
        ]
        for kwargs in fallback_cases:
            with self.subTest(**kwargs):
                _, score_calls, v2_calls, fast_calls = self._run_select(
                    max_row_keys=1025, **kwargs
                )
                self.assertEqual(score_calls, [{"width": 1025, "min_scored_len": 0}])
                self.assertEqual(v2_calls, [])
                self.assertEqual(len(fast_calls), 1)

    def test_sm120_fp8_relative_kernel_selects_256_threads(self):
        recorded = []

        def fake_kernel_builder(**kwargs):
            recorded.append(kwargs)
            return lambda *args: None

        q_fp8 = torch.zeros((4, 4, 128), dtype=torch.float8_e4m3fn)
        k_fp8 = torch.zeros((64, 1, 128), dtype=torch.float8_e4m3fn)
        q_bf16 = torch.zeros((4, 4, 128), dtype=torch.bfloat16)
        k_bf16 = torch.zeros((64, 1, 128), dtype=torch.bfloat16)
        starts = torch.zeros(4, dtype=torch.int32)
        ends = torch.full((4,), 64, dtype=torch.int32)

        with (
            patch.object(mqa_module, "HAS_TILELANG", True),
            patch.object(mqa_module, "_prefill_key_splits", return_value=1),
            patch.object(mqa_module, "_prefill_num_stages", return_value=2),
            patch.object(
                mqa_module,
                "_tilelang_qsa_mqa_prefill_relative_kernel",
                side_effect=fake_kernel_builder,
            ),
            patch.object(mqa_module, "is_sm120", return_value=True),
        ):
            mqa_module.tilelang_qsa_mqa_prefill_relative(
                q_fp8, k_fp8, starts, ends, width=64, min_scored_len=512
            )
            mqa_module.tilelang_qsa_mqa_prefill_relative(
                q_bf16, k_bf16, starts, ends, width=64
            )
        with (
            patch.object(mqa_module, "HAS_TILELANG", True),
            patch.object(mqa_module, "_prefill_key_splits", return_value=1),
            patch.object(mqa_module, "_prefill_num_stages", return_value=2),
            patch.object(
                mqa_module,
                "_tilelang_qsa_mqa_prefill_relative_kernel",
                side_effect=fake_kernel_builder,
            ),
            patch.object(mqa_module, "is_sm120", return_value=False),
        ):
            mqa_module.tilelang_qsa_mqa_prefill_relative(
                q_fp8, k_fp8, starts, ends, width=64
            )

        self.assertEqual(recorded[0]["threads"], 256)
        self.assertEqual(recorded[0]["min_scored_len"], 512)
        self.assertEqual(recorded[1]["threads"], 512)
        self.assertEqual(recorded[1]["min_scored_len"], 0)
        self.assertEqual(recorded[2]["threads"], 512)


if __name__ == "__main__":
    import unittest

    unittest.main()
