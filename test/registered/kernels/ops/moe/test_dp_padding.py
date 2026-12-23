import unittest
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.moe.dp_padding import zero_moe_padding_rows
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import _dp_gather_via_all_gather
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class TestDpPaddingRows(CustomTestCase):
    def test_real_rows_and_strided_storage_are_unchanged(self):
        count = torch.tensor([3], dtype=torch.int32, device="cuda")
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for hidden in (255, 6144):
                with self.subTest(dtype=dtype, hidden=hidden):
                    storage = torch.randn(8, hidden * 2, dtype=dtype, device="cuda")
                    expected = storage.clone()
                    expected[3:, ::2] = 0
                    zero_moe_padding_rows(storage[:, ::2], count)
                    torch.testing.assert_close(storage, expected, rtol=0, atol=0)

    def test_graph_replay_uses_updated_count(self):
        count = torch.tensor([4], dtype=torch.int64, device="cuda")
        hidden = torch.randn(8, 6144, device="cuda", dtype=torch.bfloat16)
        zero_moe_padding_rows(hidden, count)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            zero_moe_padding_rows(hidden, count)
        for next_count in (0, 1, 7, 8):
            fresh = torch.randn_like(hidden)
            hidden.copy_(fresh)
            count.fill_(next_count)
            expected = fresh.clone()
            expected[next_count:] = 0
            graph.replay()
            torch.testing.assert_close(hidden, expected, rtol=0, atol=0)

    def test_gather_uses_local_count_when_global_counts_are_padded(self):
        class Gather:
            world_size = 2
            ca_comm = None

            def all_gather_into_tensor(self, output, local):
                output[:4].copy_(local)
                output[4:].copy_(local)

        batch = SimpleNamespace(
            num_token_non_padded=torch.tensor([3], device="cuda", dtype=torch.int32),
            global_num_tokens_gpu=torch.tensor([4, 4], device="cuda"),
        )
        local = torch.randn(4, 6144, device="cuda", dtype=torch.bfloat16)
        output = torch.empty(8, 6144, device="cuda", dtype=local.dtype)
        with (
            envs.SGLANG_OPT_ZERO_DP_PAD_MOE.override(True),
            get_flags().dp.override(use_world_group_for_gather=False),
            get_parallel().override(attn_tp_size=1, tp_group=Gather()),
        ):
            _dp_gather_via_all_gather(output, local, batch, is_partial=False)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _dp_gather_via_all_gather(output, local, batch, is_partial=False)
            for count in (0, 1, 4):
                fresh = torch.randn_like(local)
                local.copy_(fresh)
                batch.num_token_non_padded.fill_(count)
                graph.replay()
                fresh[count:] = 0
                torch.testing.assert_close(output, fresh.repeat(2, 1), rtol=0, atol=0)

    def test_rejects_incompatible_count(self):
        hidden = torch.ones(4, 256, device="cuda")
        with self.assertRaises(ValueError):
            zero_moe_padding_rows(hidden, torch.tensor([1, 2], device="cuda"))
        zero_moe_padding_rows(hidden[:0], torch.tensor([0], device="cuda"))


if __name__ == "__main__":
    unittest.main()
