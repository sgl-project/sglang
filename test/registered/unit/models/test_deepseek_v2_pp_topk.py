"""Exercise the DSA shared-indexer contract across an actual PP model boundary."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.buffers import allocate_pp_proxy_tensors
from sglang.srt.models import deepseek_v2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestDeepseekV2PPTopK(CustomTestCase):
    def test_skip_topk_crosses_pp_boundary(self):
        for mode, shard_q_bounds, rows, expected_keys in (
            (ForwardMode.DECODE, None, 2, {"topk_indices", "dcp_topk_length"}),
            (ForwardMode.TARGET_VERIFY, None, 2, {"topk_indices", "dcp_topk_length"}),
            (ForwardMode.EXTEND, None, 2, set()),
            (ForwardMode.EXTEND, [0, 1, 2], 2, {"topk_indices"}),
            (ForwardMode.IDLE, None, 0, {"topk_indices", "dcp_topk_length"}),
        ):
            with self.subTest(mode=mode, shard_q_bounds=shard_q_bounds):
                self._run_boundary(mode, shard_q_bounds, rows, expected_keys)

    def _run_boundary(self, mode, shard_q_bounds, rows, expected_keys):
        config = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            index_topk=4,
            indexer_types=["full", "shared"],
            num_hidden_layers=2,
        )
        batch = SimpleNamespace(
            forward_mode=mode,
            can_run_tbo=False,
            reuse_dsa_topk_indices=False,
            spec_info=None,
        )
        positions = torch.arange(rows)
        hidden = torch.zeros(rows, 8)
        topk = torch.arange(rows * 4, dtype=torch.int32).reshape(rows, 4)
        lengths = torch.arange(rows, dtype=torch.int32) + 1
        backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
        backend.dsa_shards_index_k = True
        backend.use_mha = False
        producer_counts = backend._dcp_topk_length_buffer(mode, lengths)
        consumer_counts = backend._dcp_topk_length_buffer(mode, lengths)
        if producer_counts is not None:
            consumer_counts.fill_(-1)

        def producer(*args, **kwargs):
            if producer_counts is not None:
                producer_counts.copy_(lengths)
            return hidden, topk if rows else None

        def consumer(*args, prev_topk_indices, **kwargs):
            torch.testing.assert_close(prev_topk_indices, topk)
            if consumer_counts is not None:
                torch.testing.assert_close(consumer_counts, lengths)
                self.assertEqual(
                    backend.forward_metadata.dcp_topk_length.data_ptr(), data_ptr
                )
            return hidden, prev_topk_indices

        consumer.attn_boundary = SimpleNamespace(
            from_pp=lambda proxy, _: proxy["hidden_states"]
        )

        def stage(layer_index, layer):
            model = deepseek_v2.DeepseekV2Model.__new__(deepseek_v2.DeepseekV2Model)
            torch.nn.Module.__init__(model)
            model.config = config
            model.use_dsa = True
            model.start_layer = layer_index
            model.end_layer = layer_index + 1
            model.layers = {layer_index: layer}
            model.layers_to_capture = ()
            model.next_full_attention_layer_id = {}
            model.llama_4_scaling_config = None
            model.norm = None
            model.pp_group = SimpleNamespace(
                is_first_rank=layer_index == 0, is_last_rank=layer_index == 1
            )
            return model

        residual = SimpleNamespace(
            start=lambda *_: None,
            to_pp=lambda value, _: PPProxyTensors({"hidden_states": value}),
            complete_output=lambda value, _: value,
            final_norm=lambda value, *_, **__: value,
        )
        with (
            patch.object(
                deepseek_v2,
                "get_attn_backend",
                return_value=SimpleNamespace(resolve=lambda _: backend),
            ),
            patch.object(deepseek_v2, "residual_batch", residual),
            patch.object(deepseek_v2, "check_cuda_graph_backend", return_value=False),
            patch.object(
                deepseek_v2,
                "get_global_expert_distribution_recorder",
                return_value=SimpleNamespace(
                    with_current_layer=lambda _: nullcontext()
                ),
            ),
        ):
            backend.forward_metadata = SimpleNamespace(
                dcp_topk_length=producer_counts, shard_q_bounds=shard_q_bounds
            )
            proxy = stage(0, producer).forward(
                positions, positions, batch, input_embeds=hidden
            )
            self.assertEqual(proxy.no_all_gather_keys, expected_keys)
            self.assertEqual(proxy[:rows].no_all_gather_keys, expected_keys)
            torch.testing.assert_close(proxy["topk_indices"], topk)
            if producer_counts is not None:
                torch.testing.assert_close(proxy["dcp_topk_length"], lengths)

            if consumer_counts is not None and rows:
                # Capture gets a stable proxy slot. Replay copies the received
                # values into it before the model copies them into metadata.
                capture_proxy = allocate_pp_proxy_tensors(
                    max_num_tokens=rows,
                    max_hidden_tokens=rows,
                    hidden_size=hidden.shape[1],
                    dtype=hidden.dtype,
                    pp_proxy_topk_size=topk.shape[1],
                )
                for key, value in proxy.tensors.items():
                    capture_proxy[key].copy_(value)
                proxy = PPProxyTensors(capture_proxy)
            backend.forward_metadata = SimpleNamespace(
                dcp_topk_length=consumer_counts, shard_q_bounds=shard_q_bounds
            )
            data_ptr = (
                consumer_counts.data_ptr() if consumer_counts is not None else None
            )
            result = stage(1, consumer).forward(
                positions, positions, batch, pp_proxy_tensors=proxy
            )
            torch.testing.assert_close(result, hidden)


if __name__ == "__main__":
    unittest.main()
