"""Exercise the DSA shared-indexer contract across an actual PP model boundary."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa.dsa_metadata_manager import (
    DSAMetadataManagementMixin,
)
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    enable_breakable_cuda_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.models import deepseek_v2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestDeepseekV2PPTopK(CustomTestCase):
    def test_skip_topk_crosses_pp_boundary(self):
        for mode, bounds, rows, keys in (
            (ForwardMode.DECODE, None, 2, set()),
            (ForwardMode.TARGET_VERIFY, None, 2, set()),
            (ForwardMode.IDLE, None, 0, set()),
            (ForwardMode.EXTEND, None, 4096, set()),
            (ForwardMode.EXTEND, [0, 2161, 4096], 4096, {"topk_indices"}),
        ):
            with self.subTest(mode=mode, bounds=bounds):
                self._run_boundary(mode, bounds, rows, keys)

    def test_prefill_graph_shard_q_min_rows(self):
        """Only buckets large enough for a ShardQ replay need full top-k."""
        with enable_breakable_cuda_graph():
            for impl, minimum in (("prims_ts", 2048), ("trtllm", 512)):
                for rows in (256, minimum - 1, minimum):
                    with self.subTest(impl=impl, rows=rows):
                        self._run_boundary(
                            ForwardMode.EXTEND,
                            None,
                            rows,
                            {"topk_indices"} if rows == minimum else set(),
                            prefill_impl=impl,
                        )
            self._run_boundary(ForwardMode.EXTEND, None, 4096, set(), prefill_impl=None)

    def test_full_indexer_ignores_incoming_topk(self):
        self._run_boundary(
            ForwardMode.DECODE, None, 2, set(), consumer_skips_topk=False
        )

    def test_proxy_key_marking_and_slicing_compile_fullgraph(self):
        def make_proxy(hidden):
            proxy = PPProxyTensors({"hidden_states": hidden}, ["inherited"])
            proxy["topk_indices"] = hidden.to(torch.int32)
            proxy.mark_no_all_gather("topk_indices")
            return proxy[:2]

        hidden = torch.arange(12.0).reshape(3, 4)
        compiled = torch.compile(make_proxy, backend="eager", fullgraph=True)
        result = compiled(hidden)
        self.assertIsInstance(result.no_all_gather_keys, tuple)
        self.assertEqual(result.no_all_gather_keys, ("inherited", "topk_indices"))
        torch.testing.assert_close(result["hidden_states"], hidden[:2])
        torch.testing.assert_close(result["topk_indices"], hidden[:2].to(torch.int32))

    def _run_boundary(
        self,
        mode,
        shard_q_bounds,
        rows,
        expected_keys,
        *,
        consumer_skips_topk=True,
        prefill_impl="prims_ts",
    ):
        config = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            index_topk=4,
            indexer_types=["full", "shared" if consumer_skips_topk else "full"],
            num_hidden_layers=2,
            hidden_size=8,
            pad_token_id=0,
            vocab_size=16,
            first_k_dense_replace=0,
            num_experts_per_tok=1,
            rms_norm_eps=1e-6,
        )
        batch = SimpleNamespace(
            forward_mode=mode,
            can_run_tbo=False,
            reuse_dsa_topk_indices=False,
            spec_info=None,
        )
        positions = torch.arange(rows)
        hidden = torch.zeros(rows, config.hidden_size)
        topk = torch.arange(rows * 4, dtype=torch.int32).reshape(rows, 4)
        backend = DSAMetadataManagementMixin()
        backend._is_in_breakable_cuda_graph = is_in_breakable_cuda_graph
        backend._prims_ts_prefill_shard_q = prefill_impl == "prims_ts"
        backend._trtllm_prefill_shard_q = prefill_impl == "trtllm"
        backend.use_mha = False
        backend.forward_metadata = SimpleNamespace(shard_q_bounds=shard_q_bounds)

        def producer(*args, **kwargs):
            return hidden, topk if rows else None

        def consumer(*args, prev_topk_indices, **kwargs):
            if consumer_skips_topk:
                torch.testing.assert_close(prev_topk_indices, topk)
            else:
                self.assertIsNone(prev_topk_indices)
            return hidden, prev_topk_indices

        consumer.attn_boundary = SimpleNamespace(
            from_pp=lambda proxy, _: proxy["hidden_states"]
        )

        def stage(layer_index):
            pp_group = SimpleNamespace(
                is_first_rank=layer_index == 0, is_last_rank=layer_index == 1
            )
            with (
                patch.object(
                    deepseek_v2,
                    "get_parallel",
                    return_value=SimpleNamespace(pp_group=pp_group),
                ),
                patch.object(
                    deepseek_v2,
                    "get_spec",
                    return_value=SimpleNamespace(speculative_algorithm=None),
                ),
                patch.object(
                    deepseek_v2, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE
                ),
                patch.object(deepseek_v2, "get_embedding_tp_kwargs", return_value={}),
                patch.object(deepseek_v2, "VocabParallelEmbedding", torch.nn.Embedding),
                patch.object(
                    deepseek_v2,
                    "make_pp_layers",
                    return_value=([producer, consumer], layer_index, layer_index + 1),
                ),
            ):
                return deepseek_v2.DeepseekV2Model(config)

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
            proxy = stage(0)(positions, positions, batch, input_embeds=hidden)
            self.assertIsInstance(proxy.no_all_gather_keys, tuple)
            self.assertEqual(set(proxy.no_all_gather_keys), expected_keys)
            self.assertEqual(proxy[:rows].no_all_gather_keys, proxy.no_all_gather_keys)
            if consumer_skips_topk:
                torch.testing.assert_close(proxy["topk_indices"], topk)
            else:
                self.assertEqual(set(proxy.tensors), {"hidden_states"})
                proxy["topk_indices"] = topk
            result = stage(1)(positions, positions, batch, pp_proxy_tensors=proxy)
            torch.testing.assert_close(result, hidden)


if __name__ == "__main__":
    unittest.main()
