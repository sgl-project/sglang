import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_v4_dspark import DSparkAttention
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.dp_spec_prefill_coordination import (
    DPSpecPrefillCoordinationPlan,
)
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockProposer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MODULE = "sglang.srt.speculative.dspark_components.dspark_worker_v2"


class TestDSparkDPSpecPrefillCoordination(CustomTestCase):
    def test_v4_idle_draft_attention_returns_empty_rows_without_kv_work(self):
        """A peer prefill has no local draft KV rows or attention metadata.

        Its empty HC output can have arbitrary strides; sending it through
        MXFP8 projection fails before the rank can join the peer's MoE pass.
        """
        attention = object.__new__(DSparkAttention)
        hidden = torch.empty_strided((0, 5120), (1, 1), dtype=torch.bfloat16)
        output = attention.forward(
            torch.empty(0, dtype=torch.int64),
            hidden,
            SimpleNamespace(forward_mode=ForwardMode.IDLE),
        )
        self.assertEqual(output.shape, hidden.shape)
        self.assertEqual(output.dtype, hidden.dtype)
        self.assertEqual(output.device, hidden.device)

    def test_cake_draft_uses_the_same_head_width_for_query_and_sink(self):
        attention = object.__new__(DSparkAttention)
        torch.nn.Module.__init__(attention)
        attention.n_local_heads = 8
        attention.head_dim = 512
        attention.rope_head_dim = 64
        attention.attn_tp_size = 1
        attention.attn_sink = torch.zeros(8)
        attention.alt_streams = None
        attention._is_npu_arch22 = False
        attention.attn = object()
        q = torch.zeros((1, 8, 512), dtype=torch.bfloat16)
        kv = torch.zeros((1, 512), dtype=torch.bfloat16)
        attention.kv_proj_only = Mock(return_value=kv)
        attention._compute_q = Mock(return_value=q)
        attention._store_block_kv = Mock()
        pool = SimpleNamespace(kv_layout=KVLayout.V4_NVFP4)
        # Stop at the adapter: this test checks its ABI without running CUDA
        # attention or the output projection.
        backend = SimpleNamespace(forward=Mock(side_effect=StopIteration))
        with (
            patch(
                "sglang.srt.models.deepseek_v4_dspark._resolve_dspark_pool",
                return_value=pool,
            ),
            patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=backend,
            ),
            get_context().override_server_args(dsv4_attn_backend="cake"),
            self.assertRaises(StopIteration),
        ):
            attention.forward(
                torch.tensor([0]),
                torch.zeros((1, 5120), dtype=torch.bfloat16),
                SimpleNamespace(forward_mode=ForwardMode.DECODE),
            )

        backend.forward.assert_called_once()
        call = backend.forward.call_args.kwargs
        self.assertIs(call["q"], q)
        self.assertIs(call["attn_sink"], attention.attn_sink)
        self.assertFalse(call["save_kv_cache"])

    def test_draft_counts_are_not_scaled_twice(self):
        for width in (6, 7):
            for rank, local_tokens in ((0, 0), (1, 3 * width), (2, 0)):
                with self.subTest(width=width, rank=rank):
                    plan = DPSpecPrefillCoordinationPlan(
                        [8192, 3, 0], [1, 3, 0], torch.tensor([1, 0, 0]), width, 7
                    )
                    batch = SimpleNamespace()
                    plan.apply(batch, "draft", rank, local_only=False)
                    proposer = object.__new__(DraftBlockProposer)
                    proposer._dp_moe_sync = True
                    proposer._num_token_non_padded = None
                    proposer._dp_meta_host = None
                    proposer._dp_meta_device = None
                    proposer._dp_meta_copied = []
                    proposer._dp_meta_slot = 0
                    proposer.draft_model_runner = SimpleNamespace(device="cpu")
                    proposer._draft_block_spec_info = SimpleNamespace(
                        num_tokens_per_req=width, num_tokens_for_logprob_per_req=1
                    )
                    forward = SimpleNamespace(input_ids=torch.arange(local_tokens))
                    with patch(
                        "sglang.srt.speculative.dspark_components.dspark_draft.enable_num_token_non_padded",
                        return_value=True,
                    ):
                        proposer._fill_dp_moe_sync_metadata(forward, batch)
                    self.assertEqual(forward.global_num_tokens_cpu, [0, 3 * width, 0])
                    self.assertEqual(
                        forward.global_num_tokens_for_logprob_cpu, [0, 3 * width, 0]
                    )
                    self.assertEqual(
                        forward.global_num_tokens_gpu.tolist(), [0, 3 * width, 0]
                    )
                    self.assertEqual(
                        forward.global_num_tokens_for_logprob_gpu.tolist(),
                        [0, 3 * width, 0],
                    )
                    self.assertTrue(forward.dp_spec_prefill_coordination_applied)
                    self.assertTrue(forward.is_extend_in_batch)
                    self.assertFalse(forward.can_run_decode_cuda_graph)
                    plan.apply(batch, "target", rank, local_only=False)
                    self.assertEqual(batch.global_num_tokens, [8192, 21, 0])
                    self.assertEqual(batch.global_num_tokens_for_logprob, [1, 21, 0])


if __name__ == "__main__":
    unittest.main()
