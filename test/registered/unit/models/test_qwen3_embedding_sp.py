"""Regression tests for Qwen3 embedding pooling under LayerNorm SP (#53319)."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.pooler import Pooler, PoolingType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.srt.models.qwen3_embedding import Qwen3Model as Qwen3EmbeddingModel
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TP_SIZE = 2
HIDDEN = 4


class _Backbone(nn.Module):
    """Stand-in for the Qwen3 decoder stack, returning fixed hidden states."""

    def __init__(self, hidden_states: torch.Tensor):
        super().__init__()
        self.hidden_states = hidden_states

    def forward(self, *args, **kwargs):
        return self.hidden_states


class TestQwen3EmbeddingLayerNormSP(CustomTestCase):
    def setUp(self):
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.addCleanup(reset_context)

    def _initialize_sp(self, *, enable: bool, arch: str, min_tokens: int = 0):
        publish(
            ServerArgs(
                model_path="dummy",
                enable_layernorm_sp=enable,
                layernorm_sp_min_tokens=min_tokens,
            ),
            role="tokenizer",
        )
        layernorm_sp.initialize_layernorm_sp(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=[arch])
            )
        )
        if enable and arch == "Qwen3Model":
            # "Qwen3Model" is not on the SP allowlist today, so initialization
            # leaves SP off. Force it on to pin the wrapper's exit gather for
            # when the bare-backbone embedding arch is validated for SP.
            from sglang.srt.runtime_context import get_flags

            get_flags().sp.enabled = True

    def _make_wrapper(self, wrapper_cls, backbone_output):
        wrapper = wrapper_cls.__new__(wrapper_cls)
        nn.Module.__init__(wrapper)
        wrapper.model = _Backbone(backbone_output)
        wrapper.pooler = Pooler(PoolingType.LAST, normalize=False)
        if wrapper_cls is Qwen3ForCausalLM:
            wrapper.pp_group = SimpleNamespace(is_last_rank=True)
            wrapper.capture_aux_hidden_states = False
        return wrapper

    def _run(self, wrapper_cls, backbone_output, seq_lens, num_tokens, group):
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens=torch.tensor(seq_lens),
            dimensions=None,
        )
        input_ids = torch.arange(num_tokens)
        wrapper = self._make_wrapper(wrapper_cls, backbone_output)
        # Only the TP group is faked; the threshold stays the published one.
        parallel = SimpleNamespace(
            tp_group=group,
            layernorm_sp_min_tokens=layernorm_sp.get_parallel().layernorm_sp_min_tokens,
        )
        with patch.object(layernorm_sp, "get_parallel", return_value=parallel):
            output = wrapper(input_ids, input_ids, forward_batch, get_embedding=True)
        return output.embeddings

    def _check_sp_matches_full(self, seq_lens, arch_by_wrapper):
        num_tokens = sum(seq_lens)
        full_hidden = torch.arange(num_tokens * HIDDEN, dtype=torch.float32).reshape(
            num_tokens, HIDDEN
        )
        expected = full_hidden[torch.cumsum(torch.tensor(seq_lens), 0) - 1]
        padded_rows = -(-num_tokens // TP_SIZE) * TP_SIZE
        padded = torch.cat(
            [full_hidden, torch.full((padded_rows - num_tokens, HIDDEN), -1.0)]
        )
        shards = list(padded.tensor_split(TP_SIZE, dim=0))

        for wrapper_cls, arch in arch_by_wrapper.items():
            for rank in range(TP_SIZE):
                with self.subTest(
                    wrapper=wrapper_cls.__name__, rank=rank, seq_lens=seq_lens
                ):
                    self._initialize_sp(enable=True, arch=arch)
                    local = shards[rank].clone()

                    def all_gather_into_tensor(output, inp, shards=shards):
                        torch.testing.assert_close(inp, local)
                        output.copy_(torch.cat(shards, dim=0))

                    group = SimpleNamespace(
                        world_size=TP_SIZE,
                        rank_in_group=rank,
                        all_gather_into_tensor=MagicMock(
                            side_effect=all_gather_into_tensor
                        ),
                    )
                    got = self._run(wrapper_cls, local, seq_lens, num_tokens, group)
                    group.all_gather_into_tensor.assert_called_once()
                    torch.testing.assert_close(got, expected)

    def test_sp_gathers_shards_before_last_pooling(self):
        """Issue repro: lengths [2, 3], TP2 -> 3-row shards, LAST rows [1, 4]."""
        self._check_sp_matches_full(
            [2, 3],
            {Qwen3ForCausalLM: "Qwen3ForCausalLM", Qwen3EmbeddingModel: "Qwen3Model"},
        )

    def test_sp_even_batch_without_padding(self):
        self._check_sp_matches_full(
            [1, 4, 3],
            {Qwen3ForCausalLM: "Qwen3ForCausalLM", Qwen3EmbeddingModel: "Qwen3Model"},
        )

    def test_sp_padded_shard_single_request(self):
        self._check_sp_matches_full(
            [7],
            {Qwen3ForCausalLM: "Qwen3ForCausalLM", Qwen3EmbeddingModel: "Qwen3Model"},
        )

    def _check_no_gather(self, *, enable, min_tokens):
        seq_lens = [2, 3]
        num_tokens = sum(seq_lens)
        full_hidden = torch.arange(num_tokens * HIDDEN, dtype=torch.float32).reshape(
            num_tokens, HIDDEN
        )
        expected = full_hidden[torch.tensor([1, 4])]
        for wrapper_cls, arch in {
            Qwen3ForCausalLM: "Qwen3ForCausalLM",
            Qwen3EmbeddingModel: "Qwen3Model",
        }.items():
            with self.subTest(wrapper=wrapper_cls.__name__):
                self._initialize_sp(enable=enable, arch=arch, min_tokens=min_tokens)
                group = SimpleNamespace(
                    world_size=TP_SIZE,
                    rank_in_group=0,
                    all_gather_into_tensor=MagicMock(
                        side_effect=AssertionError("exit gather must not run")
                    ),
                )
                got = self._run(
                    wrapper_cls, full_hidden.clone(), seq_lens, num_tokens, group
                )
                group.all_gather_into_tensor.assert_not_called()
                torch.testing.assert_close(got, expected)

    def test_sp_disabled_is_unchanged(self):
        self._check_no_gather(enable=False, min_tokens=0)

    def test_sp_below_min_tokens_is_unchanged(self):
        # 5 tokens <= threshold 16: the entry never sharded, so no exit gather.
        self._check_no_gather(enable=True, min_tokens=16)


if __name__ == "__main__":
    unittest.main()
