"""Regression tests for Qwen3 embedding pooling under LayerNorm SP."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.pooler import Pooler, PoolingType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.srt.models.qwen3_embedding import Qwen3Model as Qwen3EmbeddingModel
from sglang.srt.runtime_context import get_flags, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _ShardedBackbone(nn.Module):
    def __init__(self, local_rows: torch.Tensor):
        super().__init__()
        self.local_rows = local_rows

    def forward(self, *args, **kwargs):
        return self.local_rows


class TestQwen3EmbeddingLayerNormSP(CustomTestCase):
    def setUp(self):
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.addCleanup(reset_context)

    def _make_wrapper(self, wrapper_cls):
        wrapper = wrapper_cls.__new__(wrapper_cls)
        nn.Module.__init__(wrapper)
        wrapper.model = _ShardedBackbone(self.local_shard)
        wrapper.pooler = Pooler(PoolingType.LAST, normalize=False)
        if wrapper_cls is Qwen3ForCausalLM:
            wrapper.pp_group = SimpleNamespace(is_last_rank=True)
            wrapper.capture_aux_hidden_states = False
        return wrapper

    def test_embedding_gathers_sequence_shards_before_pooling(self):
        """LAST pooling indexes the full prompt, not this rank's token shard."""
        full_hidden = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        padded_hidden = torch.cat([full_hidden, torch.zeros(1, 4)])
        self.local_shard = padded_hidden[:3].clone()

        def all_gather_into_tensor(output, local):
            torch.testing.assert_close(local, self.local_shard)
            output.copy_(padded_hidden)

        group = SimpleNamespace(
            world_size=2,
            rank_in_group=0,
            all_gather_into_tensor=all_gather_into_tensor,
        )
        parallel = SimpleNamespace(tp_group=group, layernorm_sp_min_tokens=0)
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens=torch.tensor([2, 3]),
            dimensions=None,
        )
        input_ids = torch.arange(5)
        positions = torch.arange(5)
        expected = full_hidden[torch.tensor([1, 4])]

        with (
            get_flags().sp.override(enabled=True),
            patch.object(layernorm_sp, "get_parallel", return_value=parallel),
        ):
            for wrapper_cls in (Qwen3ForCausalLM, Qwen3EmbeddingModel):
                with self.subTest(wrapper=wrapper_cls.__name__):
                    wrapper = self._make_wrapper(wrapper_cls)
                    output = wrapper(
                        input_ids,
                        positions,
                        forward_batch,
                        get_embedding=True,
                    )
                    torch.testing.assert_close(output.embeddings, expected)


if __name__ == "__main__":
    unittest.main()
