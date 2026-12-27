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
        ):
            with self.subTest(mode=mode, shard_q_bounds=shard_q_bounds):
                self._run_boundary(mode, shard_q_bounds, rows, expected_keys)

    def test_prefill_graph_without_bounds_uses_shard_q_config(self):
        with enable_breakable_cuda_graph():
            for shard_q, keys in ((True, {"topk_indices"}), (False, set())):
                with self.subTest(shard_q=shard_q):
                    self._run_boundary(
                        ForwardMode.EXTEND, None, 2, keys, prefill_shard_q=shard_q
                    )

    def test_idle_counts_match_topk_rows(self):
        for rows, producer_rows in ((0, 0), (2, 2), (2, 0)):
            with self.subTest(rows=rows, producer_rows=producer_rows):
                self._run_boundary(
                    ForwardMode.IDLE,
                    None,
                    rows,
                    {"topk_indices", "dcp_topk_length"},
                    producer_rows=producer_rows,
                )

    def test_short_counts_clear_consumer_padding_in_place(self):
        self._run_boundary(
            ForwardMode.DECODE,
            None,
            2,
            {"topk_indices", "dcp_topk_length"},
            consumer_rows=4,
        )

    def test_full_indexer_ignores_incoming_topk_and_counts(self):
        self._run_boundary(
            ForwardMode.DECODE,
            None,
            2,
            set(),
            consumer_skips_topk=False,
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
        producer_rows=None,
        consumer_rows=None,
        consumer_skips_topk=True,
        prefill_shard_q=True,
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
        if producer_rows is None:
            producer_rows = rows
        if consumer_rows is None:
            consumer_rows = rows
        lengths = torch.arange(producer_rows, dtype=torch.int32) + 1
        exported_lengths = torch.zeros(rows, dtype=torch.int32)
        if not mode.is_idle():
            exported_lengths[:producer_rows] = lengths
        expected_consumer_counts = torch.zeros(consumer_rows, dtype=torch.int32)
        expected_consumer_counts[:rows] = exported_lengths
        if not consumer_skips_topk:
            expected_consumer_counts.fill_(-1)
        backend = DSAMetadataManagementMixin()
        backend.dsa_shards_index_k = True
        backend._is_in_breakable_cuda_graph = is_in_breakable_cuda_graph
        backend._prims_ts_prefill_shard_q = prefill_shard_q
        backend._trtllm_prefill_shard_q = False
        backend.use_mha = False
        producer_counts = backend._dcp_topk_length_buffer(mode, lengths)
        consumer_counts = backend._dcp_topk_length_buffer(
            mode, expected_consumer_counts
        )
        if producer_counts is not None:
            consumer_counts.fill_(-1)

        def producer(*args, **kwargs):
            if producer_counts is not None:
                if not mode.is_idle():
                    producer_counts.copy_(lengths)
                else:
                    # The eager idle indexer returns invalid slots without scoring.
                    torch.testing.assert_close(
                        producer_counts, torch.zeros_like(lengths)
                    )
            return hidden, topk if rows else None

        def consumer(*args, prev_topk_indices, **kwargs):
            if consumer_skips_topk:
                torch.testing.assert_close(prev_topk_indices, topk)
            else:
                self.assertIsNone(prev_topk_indices)
            if consumer_counts is not None:
                torch.testing.assert_close(consumer_counts, expected_consumer_counts)
                self.assertEqual(
                    backend.forward_metadata.dcp_topk_length.data_ptr(), data_ptr
                )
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
            backend.forward_metadata = SimpleNamespace(
                dcp_topk_length=producer_counts, shard_q_bounds=shard_q_bounds
            )
            proxy = stage(0)(positions, positions, batch, input_embeds=hidden)
            self.assertIsInstance(proxy.no_all_gather_keys, tuple)
            self.assertEqual(set(proxy.no_all_gather_keys), expected_keys)
            self.assertEqual(proxy[:rows].no_all_gather_keys, proxy.no_all_gather_keys)
            if consumer_skips_topk:
                torch.testing.assert_close(proxy["topk_indices"], topk)
                if producer_counts is not None:
                    torch.testing.assert_close(
                        proxy["dcp_topk_length"], exported_lengths
                    )
            else:
                self.assertEqual(set(proxy.tensors), {"hidden_states"})
                # Inject stale inputs to check that a full indexer ignores them.
                proxy["topk_indices"] = topk
                proxy["dcp_topk_length"] = exported_lengths

            if consumer_counts is not None and rows and consumer_rows == rows:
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
            result = stage(1)(positions, positions, batch, pp_proxy_tensors=proxy)
            torch.testing.assert_close(result, hidden)


if __name__ == "__main__":
    unittest.main()
