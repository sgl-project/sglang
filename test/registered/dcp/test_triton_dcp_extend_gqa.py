"""Unit test for Triton DCP extend prefix KV head count preservation."""

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestTritonDcpExtendPrefixHeads(CustomTestCase):
    def test_prefix_extend_preserves_full_kv_head_count_when_tp_k_heads_gt_1(self):
        """Regression test: slicing k/v for current-chunk attention must not shrink
        the empty_k/empty_v head dim passed to prefix extend_attention_fwd."""
        backend = object.__new__(TritonAttnBackend)
        backend.dcp_size = 2
        backend.dcp_rank = 0
        backend.mla_dcp_window_verify = None

        recorded_calls = []

        def fake_extend_attention_fwd(
            q_extend,
            k_extend,
            v_extend,
            o_extend,
            k_buffer,
            v_buffer,
            *args,
            **kwargs,
        ):
            recorded_calls.append(
                {
                    "q_heads": q_extend.shape[1],
                    "k_heads": k_extend.shape[1],
                    "v_heads": v_extend.shape[1],
                    "k_buf_heads": k_buffer.shape[1],
                    "skip_prefix": kwargs.get("skip_prefix", False),
                    "skip_extend": kwargs.get("skip_extend", False),
                }
            )

        backend.extend_attention_fwd = fake_extend_attention_fwd
        backend.forward_metadata = SimpleNamespace(
            custom_mask=None,
            kv_indptr=torch.tensor([0, 4], dtype=torch.int32),
            kv_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            qo_indptr=torch.tensor([0, 2], dtype=torch.int32),
            max_extend_len=2,
        )

        # TP2 / DCP2 on a 24-Q / 4-KV GQA model: each rank holds 12 Q heads and 4 KV heads.
        k_buf = torch.zeros((8, 4, 64), dtype=torch.bfloat16)
        v_buf = torch.zeros((8, 4, 64), dtype=torch.bfloat16)
        fake_kv_layers = SimpleNamespace(
            read=lambda _layer_id: SimpleNamespace(key=lambda: k_buf, value=lambda: v_buf)
        )

        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=12,
            tp_k_head_num=4,
            qk_head_dim=64,
            v_head_dim=64,
            sliding_window_size=None,
            k_scale=None,
            v_scale=None,
            scaling=1.0 / 8.0,
            xai_temperature_len=-1,
        )

        group = MagicMock()
        group.rank_in_group = 0
        group.world_size = 2
        group.all_gather = lambda x, dim=1: torch.cat([x, x], dim=dim)

        q = torch.randn((2, 12 * 64), dtype=torch.bfloat16)
        k = torch.randn((2, 4, 64), dtype=torch.bfloat16)
        v = torch.randn((2, 4, 64), dtype=torch.bfloat16)

        with (
            patch.object(
                TritonAttnBackend,
                "kv_layers",
                new_callable=unittest.mock.PropertyMock,
                return_value=fake_kv_layers,
            ),
            patch(
                "sglang.srt.layers.attention.triton_backend.get_parallel",
                return_value=SimpleNamespace(dcp_group=group),
            ),
            patch(
                "sglang.srt.layers.attention.triton_backend.cp_lse_ag_out_rs_mha",
                side_effect=lambda out, lse, _g, return_lse=False: (
                    (out[:, :12], lse[:, :12]) if return_lse else out[:, :12]
                ),
            ),
        ):
            backend._forward_extend_dcp(
                q=q,
                k=k,
                v=v,
                layer=layer,
                forward_batch=SimpleNamespace(),
                causal=True,
                logits_soft_cap=0.0,
                sinks=None,
            )

        self.assertEqual(len(recorded_calls), 2)
        # Current-chunk stage: 12 local Q heads against 2 local K/V heads -> GQA group = 6
        self.assertTrue(recorded_calls[0]["skip_prefix"])
        self.assertEqual(recorded_calls[0]["q_heads"], 12)
        self.assertEqual(recorded_calls[0]["k_heads"], 2)
        self.assertEqual(recorded_calls[0]["v_heads"], 2)
        # Prefix stage: 24 gathered Q heads against 4 k_buffer heads -> GQA group = 6 (NOT 12!)
        self.assertTrue(recorded_calls[1]["skip_extend"])
        self.assertEqual(recorded_calls[1]["q_heads"], 24)
        self.assertEqual(recorded_calls[1]["k_heads"], 4)
        self.assertEqual(recorded_calls[1]["v_heads"], 4)
        self.assertEqual(
            recorded_calls[1]["q_heads"] // recorded_calls[1]["k_heads"],
            recorded_calls[0]["q_heads"] // recorded_calls[0]["k_heads"],
        )


if __name__ == "__main__":
    unittest.main()
