"""Breakable prefill CUDA graphs under decode context parallelism.

Replay re-runs the break functions with their capture-time arguments, so the
DCP extend gather must take the live batch from the forward context, and the
runner must hand every replayed batch a gather buffer planned for that batch,
so prefix hits replay too.

    python -m pytest test/registered/unit/model_executor/test_prefill_cuda_graph_dcp.py -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.dcp.metadata import DecodeContextParallelMetadata
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_utils.forward_batch import set_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

KV_LORA_RANK = 4
ROPE_DIM = 2


def _metadata(num_tokens):
    return DecodeContextParallelMetadata(
        dcp_kv_indptr=torch.zeros(2, dtype=torch.int32),
        dcp_kv_buffer=torch.zeros((num_tokens, 1, KV_LORA_RANK + ROPE_DIM)),
        dcp_kv_indices=torch.arange(num_tokens, dtype=torch.int32),
        dcp_local_prefix_kv_indices=torch.zeros(0, dtype=torch.int32),
        dcp_extend_prefix_lens_sum=0,
    )


def _batch(num_tokens, prefix_lens):
    return SimpleNamespace(
        batch_size=len(prefix_lens),
        input_ids=torch.zeros(num_tokens, dtype=torch.int64),
        input_embeds=None,
        replace_embeds=None,
        forward_mode=SimpleNamespace(is_target_verify=lambda: False),
        capture_hidden_mode=CaptureHiddenMode.NULL,
        global_num_tokens_cpu=None,
        return_logprob=False,
        contains_mm_inputs=lambda: False,
        extend_prefix_lens_cpu=prefix_lens,
        extend_prefix_lens=torch.tensor(prefix_lens),
        seq_lens=torch.tensor([num_tokens]),
        extend_seq_lens=torch.tensor([num_tokens]),
        req_pool_indices=torch.zeros(1, dtype=torch.int64),
        seq_lens_sum=num_tokens,
        attn_dcp_metadata=None,
    )


def _runner(dcp_active):
    runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
    runner._capture_req_slots = 4
    runner.enable_lora = False
    runner.capture_hidden_mode = CaptureHiddenMode.NULL
    runner.max_num_tokens = 32
    runner.capture_num_tokens = [8]
    runner.max_context_size = None
    runner.max_seq_len = None
    runner.backend = SimpleNamespace()
    runner.prefill_backend_name = Backend.BREAKABLE
    runner.has_mha_companion_layers = False
    runner._is_full_backend = False
    runner._capture_chunked_prefix = False
    runner.use_captured_attn_metadata = False
    runner._dcp_extend_active = dcp_active
    return runner


class TestDcpReplayMetadata(unittest.TestCase):
    def test_replay_uses_the_live_plan(self):
        runner = _runner(dcp_active=True)
        planned = []

        def plan(*args):
            planned.append(_metadata(num_tokens=5))
            return planned[-1]

        attn_backend = SimpleNamespace(
            skips_prefill_metadata_on_idle_dp_rank=False,
            req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros((1, 8))),
            token_to_kv_pool=SimpleNamespace(
                get_kv_buffer_shape=lambda: (torch.Size([64, 1, 6]), None)
            ),
            init_forward_metadata=lambda batch: None,
            resolve_prefill_shared_read_ends=lambda batch, **kwargs: None,
        )
        runner.model_runner = SimpleNamespace(
            attn_backend=attn_backend,
            model=SimpleNamespace(prepare_context_parallel_metadata_for_dcp=plan),
            kv_cache_dtype=torch.float32,
            device="cpu",
        )
        live = _batch(5, [0])
        static = _batch(8, [0])
        runner._prepare_forward_metadata_for_replay(live, static, ShapeKey(size=8))

        self.assertEqual(len(planned), 1)
        self.assertIs(static.attn_dcp_metadata, live.attn_dcp_metadata)
        self.assertIs(static.attn_dcp_metadata, planned[0])


class TestKdaReplayReductionRoute(unittest.TestCase):
    def test_dp_shared_bucket_rechecks_every_ranks_logical_tokens(self):
        from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
        from sglang.srt.layers.moe.utils import MoeA2ABackend
        from sglang.srt.model_executor import forward_batch_info as fbi
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = KDAAttnBackend.__new__(KDAAttnBackend)
        backend._prefill_graph_min_engine_seqs = 5  # 16 heads on 148 SMs.
        graph_runner = _runner(dcp_active=False)
        graph_runner.capture_num_tokens = [2, 8]
        graph_runner._backend_prefill_graph_replay_matches_eager = (
            backend.prefill_graph_replay_matches_eager
        )
        runner = MagicMock(enable_elastic_ep=False, is_draft_worker=False)
        runner.prefill_cuda_graph_runner = graph_runner
        runner.attn_tp_sequence_sharded.return_value = False
        runner.attn_backend.late_layer_num_tokens.return_value = None
        config = SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(prefill=SimpleNamespace(bs=[2, 8]))
            )
        )
        for counts, admitted, missing_runner in (
            ([2, 8], False, False),
            ([8, 2], False, False),
            ([5, 8], True, False),
            ([5, 8], False, True),
        ):
            runner.prefill_cuda_graph_runner = None if missing_runner else graph_runner
            runner.is_draft_worker = missing_runner
            for rank, tokens in enumerate(counts):
                with self.subTest(
                    counts=counts, rank=rank, missing_runner=missing_runner
                ):
                    # Both local votes pass before the all-gather resolves bucket 8.
                    self.assertTrue(
                        graph_runner.can_replay_locally(
                            batch_size=1,
                            num_tokens=tokens,
                            input_embeds=None,
                            replace_embeds=None,
                            prefix_lens=[0],
                            is_target_verify=False,
                            capture_hidden_mode=None,
                            return_logprob=False,
                        )
                    )
                    batch = fbi.ForwardBatch(
                        forward_mode=ForwardMode.EXTEND,
                        batch_size=1,
                        input_ids=torch.arange(tokens),
                        req_pool_indices=torch.zeros(1, dtype=torch.int64),
                        seq_lens=torch.tensor([tokens]),
                        out_cache_loc=torch.arange(tokens),
                        seq_lens_sum=tokens,
                        positions=torch.arange(tokens),
                        is_extend_in_batch=True,
                        can_run_dp_prefill_cuda_graph=True,
                        global_num_tokens_cpu=list(counts),
                        global_num_tokens_for_logprob_cpu=list(counts),
                        global_num_tokens_gpu=torch.tensor(counts),
                    )
                    with (
                        patch.multiple(
                            fbi,
                            get_parallel=lambda: SimpleNamespace(attn_tp_size=1),
                            get_exec=lambda: config,
                            dp_slot_in=lambda _: rank,
                            set_dp_buffer_len_from_batch=lambda *_: None,
                            set_is_extend_in_batch=lambda *_: None,
                            prefill_graph_tolerates_sum_len=lambda: False,
                            _is_cpu=True,
                        ),
                        patch(
                            "sglang.srt.layers.dp_attention.dp_gather_width",
                            return_value=2,
                        ),
                        patch(
                            "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                            return_value=MoeA2ABackend.NONE,
                        ),
                        patch.object(fbi.ForwardBatch, "_pad_inputs_to_size"),
                        patch(
                            "sglang.srt.batch_overlap.two_batch_overlap.TboForwardBatchPreparer.prepare"
                        ),
                    ):
                        batch.prepare_mlp_sync_batch(runner)
                    self.assertEqual(
                        batch.global_num_tokens_cpu, [8, 8] if admitted else counts
                    )
                    self.assertEqual(batch.can_run_dp_prefill_cuda_graph, admitted)
                    if not admitted:
                        self.assertFalse(graph_runner.can_run_graph(batch))

    def test_short_extend_does_not_cross_the_captured_reduction_route(self):
        from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
        from sglang.srt.layers.attention.linear.kda_flashinfer_prefill_graph import (
            FlashInferKDAPrefillGraph,
        )

        backend = KDAAttnBackend.__new__(KDAAttnBackend)
        backend.device = "cuda"
        backend.kernel_dispatcher = SimpleNamespace(
            extend_kernel=SimpleNamespace(prefill_graph_wrapper_cls=object)
        )
        backend.state_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(
                temporal=SimpleNamespace(shape=(1, 16, 128, 128))
            )
        )
        runner = _runner(dcp_active=False)
        runner._backend_prefill_graph_replay_matches_eager = (
            backend.prefill_graph_replay_matches_eager
        )
        with patch(
            "torch.cuda.get_device_properties",
            return_value=SimpleNamespace(multi_processor_count=148),
        ) as properties:
            for tokens, batch_size, bucket, admitted in (
                (2, 1, 8, False),
                (5, 1, 8, True),
                (23, 1, 24, True),
                (2, 1, 2, True),
                (4, 4, 8, False),
            ):
                with self.subTest(tokens=tokens, bucket=bucket, batch_size=batch_size):
                    runner.capture_num_tokens = [bucket]
                    decision = runner.can_replay_locally(
                        batch_size=batch_size,
                        num_tokens=tokens,
                        input_embeds=None,
                        replace_embeds=None,
                        prefix_lens=[8] * batch_size,
                        is_target_verify=False,
                        capture_hidden_mode=None,
                        return_logprob=False,
                    )
                    self.assertEqual(decision, admitted)
                    graph = FlashInferKDAPrefillGraph(
                        wrapper_cls=object,
                        num_tokens=bucket,
                        max_seqs=min(bucket, 4),
                        num_heads=16,
                        track=False,
                        device="cpu",
                    )
                    eager_rows = max(batch_size, min(tokens, 5))
                    if admitted:
                        self.assertEqual(eager_rows >= 5, graph.route_seqs >= 5)
                    if tokens == 2 and bucket == 8:
                        self.assertEqual((eager_rows, graph.route_seqs), (2, 5))
            # The backend's boundary is cached; the other calls construct graph plans.
            self.assertEqual(properties.call_count, 6)


class TestDcpExtendGatherBreak(unittest.TestCase):
    def test_bailing_fa3_allocates_latent_kv_only_when_absorbed_mla_gathers(self):
        from sglang.srt.layers.dcp import planner
        from sglang.srt.models import bailing_moe_v3
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla,
        )
        from sglang.srt.runtime_context import get_parallel

        class Kernel:
            def __getitem__(self, grid):
                return lambda *args: None

        backend = SimpleNamespace(
            fa_impl_ver=3,
            runner_ids=SimpleNamespace(translate_dcp_read_ids=lambda ids: ids),
        )
        pool = SimpleNamespace(
            dtype=torch.float32,
            get_kv_buffer_shape=lambda: (torch.Size([64, 1, 6]), None),
        )
        model = bailing_moe_v3.BailingMoeV3ForCausalLM.__new__(
            bailing_moe_v3.BailingMoeV3ForCausalLM
        )
        with (
            get_parallel().override(
                dcp_enabled=True,
                attn_dcp_size=2,
                attn_dcp_rank=0,
                dcp_size=2,
                dcp_rank=0,
            ),
            patch.object(
                planner, "get_device", return_value=SimpleNamespace(device="cpu")
            ),
            patch.object(planner, "get_attn_backend", return_value=backend),
            patch.object(bailing_moe_v3, "get_attn_backend", return_value=backend),
            patch.object(planner, "create_dcp_kv_indices", Kernel()),
        ):
            for prefix in (0, 2):
                with self.subTest(prefix=prefix):
                    batch = _batch(5, [prefix])
                    batch.attn_dcp_metadata = (
                        model.prepare_context_parallel_metadata_for_dcp(
                            batch.seq_lens,
                            torch.tensor([prefix]),
                            [prefix],
                            torch.tensor([5 - prefix]),
                            batch.req_pool_indices,
                            torch.zeros((1, 8), dtype=torch.int64),
                            5,
                            torch.Size([64, 1, 6]),
                            pool.dtype,
                            "cpu",
                            Kernel(),
                        )
                    )
                    self.assertIsNone(batch.attn_dcp_metadata.dcp_kv_buffer)
                    with patch.object(
                        forward_mla, "all_gather_kv_cache_for_mla_extend"
                    ) as gather:
                        forward_mla.bcg_dcp_extend_kv_gather(
                            pool,
                            None,
                            batch,
                            KV_LORA_RANK,
                            torch.ones(5 - prefix, 1, 4),
                            torch.ones(5 - prefix, 1, 2),
                        )
                    buffer = batch.attn_dcp_metadata.dcp_kv_buffer
                    self.assertEqual(buffer.shape, (5, 1, 6))
                    if prefix:
                        self.assertIs(gather.call_args.args[5], buffer)
                    else:
                        torch.testing.assert_close(buffer, torch.ones_like(buffer))
                        gather.assert_not_called()

    def test_gather_writes_the_forward_context_batch(self):
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
            bcg_dcp_extend_kv_gather,
        )

        capture_batch = _batch(8, [0])
        capture_batch.attn_dcp_metadata = _metadata(8)
        live_batch = _batch(5, [0])
        live_batch.attn_dcp_metadata = _metadata(5)
        k_nope = torch.ones((8, 1, KV_LORA_RANK))
        k_pe = torch.full((8, 1, ROPE_DIM), 2.0)
        with set_forward_batch(live_batch), prefill_graph_scope(full_graph=False):
            # Replay re-supplies the capture-time batch as the argument.
            bcg_dcp_extend_kv_gather(
                None, None, capture_batch, KV_LORA_RANK, k_nope, k_pe
            )
        self.assertTrue(
            torch.all(
                live_batch.attn_dcp_metadata.dcp_kv_buffer[..., :KV_LORA_RANK] == 1.0
            )
        )
        self.assertTrue(
            torch.all(
                live_batch.attn_dcp_metadata.dcp_kv_buffer[..., KV_LORA_RANK:] == 2.0
            )
        )
        self.assertTrue(torch.all(capture_batch.attn_dcp_metadata.dcp_kv_buffer == 0.0))


if __name__ == "__main__":
    unittest.main()
