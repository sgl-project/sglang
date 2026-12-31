"""A retained NextN embedding must not mix rank-local decode token IDs.

Regression: sharing a replicated target Parameter with a CP-started, TP-sharded
draft wrapper retained the draft's mask/offset and cross-rank all-reduce.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.models import deepseek_v4_nextn
from sglang.srt.runtime_context import (
    ParallelContext,
    get_context,
    get_flags,
    get_parallel,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


class TestNextNEmbedding(CustomTestCase):
    def test_default_nonlocal_wrapper_keeps_tp_shard_and_mask(self):
        config = SimpleNamespace(
            vocab_size=512, hidden_size=2, rms_norm_eps=1e-6, hc_eps=1e-6, hc_mult=2
        )
        with (
            get_context().override_server_args(model_path="dummy"),
            get_parallel().override(
                tp_size=4,
                tp_rank=1,
                tp_group=SimpleNamespace(),
                attn_tp_size=4,
                attn_dp_size=1,
                attn_cp_size=1,
                moe_ep_size=4,
            ),
            get_flags().dp.override(enabled=False),
            patch.object(
                deepseek_v4_nextn, "DeepseekV4DecoderLayer", return_value=nn.Identity()
            ),
        ):
            self.assertFalse(get_parallel().requires_rank_local_token_rows())
            draft = deepseek_v4_nextn.DeepseekV4ModelNextN(config)
            embedding = draft.embed_tokens
            self.assertEqual(embedding.tp_size, 4)
            self.assertEqual(embedding.shard_indices.org_vocab_start_index, 128)
            self.assertEqual(embedding.shard_indices.org_vocab_end_index, 256)
            weight = nn.Parameter(torch.arange(256.0).reshape(128, 2))
            embedding.weight = weight
            # Stub only the distributed sum: this rank contributes its own rows
            # and zeros for IDs belonging to another shard.
            with patch(
                "sglang.srt.layers.vocab_parallel_embedding.tensor_model_parallel_all_reduce",
                side_effect=lambda value: value,
            ):
                actual = embedding(torch.tensor([128, 129, 400]))
            torch.testing.assert_close(
                actual, torch.stack((weight[0], weight[1], torch.zeros(2)))
            )

    def test_cp_startup_retains_rank_local_embedding_geometry(self):
        config = SimpleNamespace(
            vocab_size=128, hidden_size=2, rms_norm_eps=1e-6, hc_eps=1e-6, hc_mult=2
        )
        # The decoder is unrelated to embedding construction and needs GPU kernels.
        with (
            get_context().override_server_args(model_path="dummy"),
            get_parallel().override(
                tp_size=4,
                tp_rank=1,
                tp_group=SimpleNamespace(),
                attn_tp_size=1,
                attn_dp_size=1,
                attn_cp_size=4,
                moe_ep_size=4,
            ),
            get_flags().dp.override(enabled=False),
            patch.object(
                ParallelContext, "requires_rank_local_token_rows", return_value=True
            ),
            patch.object(
                deepseek_v4_nextn, "DeepseekV4DecoderLayer", return_value=nn.Identity()
            ),
        ):
            draft = deepseek_v4_nextn.DeepseekV4ModelNextN(config)
            # This is the native set_embed_and_head sharing operation: replace only
            # the Parameter, not the wrapper or its construction-time geometry.
            weight = nn.Parameter(torch.arange(256.0).reshape(128, 2))
            draft.embed_tokens.weight = weight
            self.assertIs(draft.embed_tokens.weight, weight)
            self.assertEqual(draft.embed_tokens.tp_size, 1)
            self.assertEqual(draft.embed_tokens.shard_indices.org_vocab_start_index, 0)
            ids = torch.tensor([7, 40, 100])
            # No collective may run: every rank consumes its own decode token IDs.
            with patch(
                "sglang.srt.layers.vocab_parallel_embedding.tensor_model_parallel_all_reduce",
                side_effect=AssertionError("rank-local embedding crossed ranks"),
            ):
                torch.testing.assert_close(draft.embed_tokens(ids), weight[ids])


if __name__ == "__main__":
    unittest.main()
