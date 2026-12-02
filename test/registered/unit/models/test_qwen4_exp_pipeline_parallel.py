import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.models import qwen4_exp, qwen4_exp_mtp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQwenExpContextParallelRows(CustomTestCase):
    def setUp(self):
        self.hidden = torch.arange(8).reshape(4, 2)
        self.positions = torch.arange(4)
        self.batch = SimpleNamespace(mm_input_embeds=None)
        self.model = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=False),
            has_ple=False,
            start_layer=0,
            end_layer=0,
        )
        self.enterContext(
            patch.object(qwen4_exp, "_shards_rows_over_cp", return_value=True)
        )
        self.shard = self.enterContext(
            patch.object(qwen4_exp, "cp_shard_hidden_states", side_effect=self._shard)
        )
        self.shard_positions = self.enterContext(
            patch.object(qwen4_exp, "cp_shard_position_ids", side_effect=self._shard)
        )
        residual = self.enterContext(patch.object(qwen4_exp, "residual_batch"))
        residual.to_pp.side_effect = lambda rows, batch: {"hidden_states": rows}

    @staticmethod
    def _shard(rows, batch):
        return rows[::2]

    def forward(self, **kwargs):
        return qwen4_exp.Qwen4ExpModel.forward(
            self.model, self.positions, self.positions, self.batch, **kwargs
        )["hidden_states"]

    def test_later_pipeline_stage_keeps_proxy_rows(self):
        self.model.pp_group.is_first_rank = False
        local_rows = self._shard(self.hidden, self.batch)
        from_pp = Mock(return_value=local_rows)
        self.model.layers = [
            SimpleNamespace(attn_boundary=SimpleNamespace(from_pp=from_pp))
        ]
        proxy = SimpleNamespace(tensors={"hidden_states": local_rows})

        result = self.forward(pp_proxy_tensors=proxy)

        from_pp.assert_called_once_with(proxy, self.batch)
        self.shard.assert_not_called()
        self.shard_positions.assert_called_once_with(self.positions, self.batch)
        self.assertIs(result, local_rows)

    def test_mtp_fuses_matching_local_rows(self):
        target = self.hidden + 100
        self.batch.spec_info = SimpleNamespace(hidden_states=target)
        fuse = Mock(side_effect=torch.add)

        result = self.forward(inputs_embeds=self.hidden, mtp_input_fusion=fuse)

        fuse.assert_called_once()
        embeddings, target_states = fuse.call_args.args
        torch.testing.assert_close(embeddings, self.hidden[::2])
        torch.testing.assert_close(target_states, target[::2])
        torch.testing.assert_close(result, (self.hidden + target)[::2])

    def test_mtp_graph_input_embeds_uses_token_width(self):
        """The replay input is the pre-fusion token stream, not the HC stream."""
        config = SimpleNamespace(
            hidden_size=8,
            hc_count=4,
            num_hidden_layers=1,
            layer_types=[],
            full_attention_interval=1,
            ple_layer_ids=[],
            vocab_size=32,
            rms_norm_eps=1e-6,
        )
        with (
            patch.object(qwen4_exp_mtp, "Qwen4ExpModel"),
            patch.object(qwen4_exp_mtp, "ParallelLMHead"),
            patch.object(qwen4_exp_mtp, "LogitsProcessor"),
            patch.object(qwen4_exp_mtp, "get_parallel") as parallel,
        ):
            parallel.return_value.pp_group = SimpleNamespace(is_last_rank=False)
            parallel.return_value.enable_dp_lm_head = False
            model = qwen4_exp_mtp.Qwen4ExpForCausalLMMTP(config)

        self.assertEqual(model.input_embeds_hidden_size, config.hidden_size)


if __name__ == "__main__":
    unittest.main()
