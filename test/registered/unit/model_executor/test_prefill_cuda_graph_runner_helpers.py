"""Unit tests for prefill CUDA graph wrapper helpers."""

import unittest
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.graph_utils import _zero_padded_tokens
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    build_prefill_registry,
)
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner_components.misc_utils import (
    resolve_pp_proxy_dspark_hidden_size,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
    _build_layer_model_forward_kwargs,
    _resolve_transformer_layer_model,
    get_prefill_num_tokens_to_capture,
)
from sglang.srt.model_executor.runner_utils.buffers import PrefillInputBuffers
from sglang.srt.model_loader.utils import resolve_language_model
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _LayerModel:
    def __init__(self):
        self.layers = [object()]

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        return input_embeds


def _make_pp_buffers_and_registry():
    base = torch.zeros(3, dtype=torch.int64)
    buffers = SimpleNamespace(
        **{name: base.clone() for name in ("input_ids", "positions", "out_cache_loc")},
        pp_proxy_tensors={
            key: torch.zeros((3, 2)) for key in ("hidden_states", "residual")
        },
    )
    registry = build_prefill_registry(
        device=base.device,
        max_bs=1,
        max_num_token=len(base),
        cache_loc_dtype=torch.int64,
        share_pool=False,
        source=buffers,
    )
    return buffers, registry


def _make_breakable_capture_recorder():
    callbacks = []
    recorder = SimpleNamespace(
        end_current_segment=lambda: None,
        begin_next_segment=lambda: None,
        register_eager_call=callbacks.append,
        retain_for_replay=lambda value: value,
    )
    return recorder, callbacks


class TestPrefillCudaGraphRunnerHelpers(CustomTestCase):
    def test_attention_padding_respects_cuda_moe_and_quantization(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._is_full_backend = True
        runner.attention_layers = []
        runner.moe_fusions = []
        runner.dsa_indexers = None
        runner.mha_companion_layers = None
        for cuda, moe_layers, quant_config, quantization, zero_tail in (
            (True, [], None, None, False),
            (True, [None, None], None, None, False),
            (True, [None, object()], None, None, True),
            (True, [], object(), None, True),
            (True, [], None, "fp8", True),
            (False, [], None, None, True),
            (False, [None, object()], None, None, True),
        ):
            with self.subTest(
                cuda=cuda,
                moe_layers=moe_layers,
                quant_config=quant_config,
                quantization=quantization,
            ):
                runner.model_runner = SimpleNamespace(
                    attn_backend=object(),
                    model_config=SimpleNamespace(quantization=quantization),
                )
                runner.quant_config = quant_config
                runner.moe_layers = moe_layers
                output = torch.ones(4, 2)
                with (
                    patch(
                        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner.is_cuda",
                        return_value=cuda,
                    ),
                    runner._prefill_forward_context(
                        SimpleNamespace(moe_num_token_non_padded=lambda: None),
                        num_tokens=4,
                        raw_num_tokens=2,
                    ),
                ):
                    _zero_padded_tokens(output, 2)
                torch.testing.assert_close(output[:2], torch.ones(2, 2))
                torch.testing.assert_close(
                    output[2:], torch.zeros(2, 2) if zero_tail else torch.ones(2, 2)
                )

    def test_capture_buckets_keep_tp_shards_equal(self):
        override = get_context().override_server_args(
            enable_two_batch_overlap=False,
        )
        override.install()
        self.addCleanup(override.restore)
        for attn_tp_size, dense_tp_size, expected in (
            (8, 1, [8, 16, 24, 32]),
            (4, 1, [4, 8, 12, 16, 20, 24, 28, 32]),
            (1, 1, [4, 8, 12, 16, 20, 24, 28, 32]),
            (8, None, [4, 8, 12, 16, 20, 24, 28, 32]),
        ):
            with (
                self.subTest(attn_tp_size=attn_tp_size, dense_tp_size=dense_tp_size),
                patch(
                    "sglang.srt.runtime_context.process_model_config",
                    return_value=SimpleNamespace(
                        hf_config=SimpleNamespace(engram_layer_ids=())
                    ),
                ),
                get_parallel().override(
                    tp_size=8,
                    moe_ep_size=1,
                    moe_dp_size=1,
                    moe_tp_size=8,
                    attn_tp_size=attn_tp_size,
                    attn_dp_size=8 // attn_tp_size,
                    attn_cp_size=1,
                    num_dp_ranks=8 // attn_tp_size,
                    attn_dp_enabled=attn_tp_size < 8,
                    moe_dense_tp_size=dense_tp_size,
                    disable_attn_tp_gather=False,
                    enable_dp_lm_head=True,
                ),
                get_flags().moe.override(a2a_backend=MoeA2ABackend.NONE),
            ):
                buckets = get_prefill_num_tokens_to_capture(list(range(4, 33, 4)))
                self.assertEqual(buckets, expected)
                if dense_tp_size == 1:
                    replay_tokens = PrefillCudaGraphRunner._pad_to_bucket(28, buckets)
                    shards = torch.arange(replay_tokens).tensor_split(attn_tp_size)
                    self.assertEqual(len({shard.numel() for shard in shards}), 1)

    def test_capture_ceiling_rounds_up_for_sequence_sharding(self):
        override = get_context().override_server_args(enable_two_batch_overlap=False)
        override.install()
        self.addCleanup(override.restore)
        with (
            get_parallel().override(
                tp_size=8,
                moe_ep_size=1,
                moe_dp_size=1,
                moe_tp_size=8,
                attn_tp_size=8,
                attn_dp_size=1,
                attn_cp_size=1,
                num_dp_ranks=1,
                attn_dp_enabled=False,
                moe_dense_tp_size=1,
                disable_attn_tp_gather=False,
            ),
            get_flags().moe.override(a2a_backend=MoeA2ABackend.NONE),
        ):
            buckets = get_prefill_num_tokens_to_capture([4, 12, 28])
            self.assertEqual(buckets, [8, 16, 32])
            self.assertEqual(PrefillCudaGraphRunner._pad_to_bucket(28, buckets), 32)

    def test_qwen_hc_restore_round_trip(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._qwen_bcg_hc_sidechannel = True
        hidden = torch.ones((8, 4))
        runner.layer_model = SimpleNamespace(last_hc_hidden_states=hidden)
        captured = runner._pack_qwen_bcg_hc_output(hidden)
        runner.layer_model.last_hc_hidden_states = None
        self.assertIs(runner._restore_qwen_bcg_hc_output(captured), hidden)
        self.assertIs(runner.layer_model.last_hc_hidden_states, hidden)

    def test_ple_prefetch_buffer_does_not_grow_under_breakable_replay(self):
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
            enable_breakable_cuda_graph,
        )
        from sglang.srt.models import qwen4_exp

        ple = qwen4_exp.Qwen4ExpPLELayer.__new__(qwen4_exp.Qwen4ExpPLELayer)
        ple._graph_prefetch_buffers, ple._eager_prefetch_buffer = {}, None
        ple._allocate_prefetch_buffer = lambda n, ids: torch.empty((n, 2))
        ids = torch.zeros(1, dtype=torch.int64)
        with patch.object(qwen4_exp, "get_is_capture_mode", return_value=True):
            with enable_breakable_cuda_graph():
                for n in (1000, 1001, 1234):
                    self.assertEqual(ple._get_prefetch_buffer(n, ids).shape[0], n)
            self.assertEqual(ple._graph_prefetch_buffers, {})
            self.assertEqual(ple._get_prefetch_buffer(16, ids).shape[0], 16)
            self.assertEqual(list(ple._graph_prefetch_buffers), [16])

    def test_qsa_capture_reuses_the_warmup_bridge(self):
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            breakable_cuda_graph as bcg,
        )
        from sglang.srt.models import qwen4_exp

        batch = SimpleNamespace(rows=8, forward_mode=ForwardMode.EXTEND)
        context = SimpleNamespace(forward_batch=batch)
        layer = SimpleNamespace(_qsa_prefill_topk_bridges=[])
        layer._compute_qsa_topk_indices_eager = (
            lambda hidden_states, forward_batch, **kw: hidden_states[
                : forward_batch.rows
            ]
        )
        call = partial(
            qwen4_exp.Qwen4ExpAttentionDecoderLayer._compute_qsa_topk_indices,
            layer,
            positions=None,
            forward_batch=batch,
        )
        capture, callbacks = _make_breakable_capture_recorder()
        x = torch.full((8, 2), 3, dtype=torch.int32)
        with (
            patch.object(
                qwen4_exp, "get_tc_piecewise_forward_context", return_value=context
            ),
            patch.object(qwen4_exp, "is_in_breakable_cuda_graph", return_value=True),
        ):
            call(x)  # warmup allocates
            with patch.object(bcg, "_current_capture_var") as active:
                active.get.return_value = capture
                captured = call(x[:6])
            batch.rows = 2
            x.fill_(5)
            callbacks[0]()
        self.assertEqual(len(layer._qsa_prefill_topk_bridges), 1)
        self.assertEqual(captured.tolist(), [[5, 5]] * 2 + [[0, 0]] * 4)

    def test_qsa_idle_replay_clears_bridge_without_reading_stale_metadata(self):
        from sglang.srt.models import qwen4_exp

        # DP sync fabricates an EXTEND request for an idle rank. The full-attn
        # backend intentionally retains the preceding nonempty batch's metadata.
        layer = SimpleNamespace(_compute_qsa_topk_indices_eager=Mock())
        for previous_rows in (923, 967):
            with self.subTest(previous_rows=previous_rows):
                layer._compute_qsa_topk_indices_eager.side_effect = RuntimeError(
                    f"positions=48, mapping={previous_rows}"
                )
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    _original_forward_mode=ForwardMode.IDLE,
                    global_num_token_non_padded_cpu=0,
                )
                bridge = torch.full((48, 8), 7, dtype=torch.int32)
                with patch.object(
                    qwen4_exp,
                    "get_tc_piecewise_forward_context",
                    return_value=SimpleNamespace(forward_batch=batch),
                ):
                    qwen4_exp._breakable_qsa_indexer.run_eager(
                        layer, torch.empty(48, 4), torch.arange(48), bridge
                    )
                self.assertEqual(torch.count_nonzero(bridge).item(), 0)
        layer._compute_qsa_topk_indices_eager.assert_not_called()

    def test_ple_replay_uses_live_request_layout(self):
        from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            breakable_cuda_graph as bcg,
        )
        from sglang.srt.models import qwen4_exp

        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            tbo_parent_token_range=None,
            spec_algorithm=None,
            spec_info=None,
            out_cache_loc=None,
            _original_forward_mode=None,
            global_num_token_non_padded_cpu=None,
        )
        context = SimpleNamespace(forward_batch=batch)
        capture, callbacks = _make_breakable_capture_recorder()
        pool = SimpleNamespace(
            state_sub_pool="mamba", get_mamba_indices=lambda indices: indices
        )
        # Each replay's resolved slots: the identity map of its request rows.
        linear_backend = SimpleNamespace(
            forward_state_slots=lambda n, track_ids: SimpleNamespace(
                working=context.forward_batch.req_pool_indices[:n], track=None
            )
        )
        backend = SimpleNamespace(
            req_to_token_pool=pool,
            runner_ids=RunnerIds(
                req_to_token=torch.zeros((3, 8), dtype=torch.int32),
                token_to_kv_pool_allocator=None,
                token_to_kv_pool=SimpleNamespace(id_spaces=lambda: {}),
                page_size=1,
                device="cpu",
            ),
            linear_attn_backend=linear_backend,
            forward_state_slots=linear_backend.forward_state_slots,
        )
        cases = [
            (
                [8],
                [0] * 8,
                list(range(8)),
                [0, 8],
            ),
            (
                [3, 0, 2, 3],
                [0, 0, 0, 2, 2, 3, 3, 3],
                [0, 1, 2, 0, 1, 0, 1, 2],
                [0, 3, 3, 5, 8],
            ),
        ]
        with (
            forward_context(ForwardContext(attn_backend=backend)),
            patch.object(bcg, "_current_capture_var") as active,
            patch.object(
                qwen4_exp, "get_tc_piecewise_forward_context", return_value=context
            ),
        ):
            active.get.return_value = capture
            for lengths, expected_reqs, expected_offsets, expected_starts in cases:
                context.forward_batch = batch = SimpleNamespace(**vars(batch))
                batch.extend_seq_lens = torch.tensor(lengths)
                batch.extend_seq_lens_cpu = lengths
                batch.req_pool_indices = torch.arange(1, len(lengths) + 1)
                if lengths == [8]:
                    holder = qwen4_exp._BreakablePLEBatch()
                    qwen4_exp._breakable_prepare_ple_batch(
                        input_ids=torch.arange(8),
                        ngram_size=None,
                        ngram_eos_token_id=None,
                        holder=holder,
                    )
                    self.assertIsNone(holder.batch)
                for replay in callbacks:
                    replay()
                self.assertEqual(holder.batch.lengths.tolist(), lengths)
                self.assertEqual(holder.batch.processed_tokens, sum(lengths))
                self.assertEqual(holder.batch.req_indices.tolist(), expected_reqs)
                self.assertEqual(holder.batch.token_offsets.tolist(), expected_offsets)
                self.assertEqual(holder.batch.query_start_loc.tolist(), expected_starts)
                self.assertEqual(
                    holder.batch.state_indices.tolist(),
                    [
                        index if length else 0
                        for index, length in enumerate(lengths, start=1)
                    ],
                )

    def test_dspark_proxy_width_requires_receiving_stage_and_model_support(self):
        class Model:
            def get_pp_proxy_dspark_hidden_size(self):
                return 16

        for model, pp_size, pp_rank, expected in (
            (Model(), 1, 0, 0),
            (Model(), 2, 0, 0),
            (Model(), 2, 1, 16),
            (object(), 2, 1, 0),
        ):
            with self.subTest(pp_size=pp_size, pp_rank=pp_rank, expected=expected):
                self.assertEqual(
                    resolve_pp_proxy_dspark_hidden_size(
                        model=model, pp_size=pp_size, pp_rank=pp_rank
                    ),
                    expected,
                )

    def test_cp_pp_replay_clears_previous_larger_shard(self):
        # A graph reads its whole CP-local bucket, even when the next PP
        # message carries fewer rows or omits an auxiliary field.
        buffers = SimpleNamespace(
            pp_proxy_tensors={
                "hidden_states": torch.full((8, 2), 41.0),
                "residual": torch.full((8, 3, 2), 42.0),
                "dspark_hidden_states": torch.full((8, 4), 43.0),
            }
        )
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.buffers = buffers
        runner.prefill_cp_bcg_input = SimpleNamespace(bucket_local_tokens={8: 4})
        for rows in (4, 1):
            with self.subTest(received_rows=rows):
                received = PPProxyTensors(
                    {"hidden_states": torch.full((rows, 2), float(rows))}
                )
                if rows == 4:
                    for name in ("residual", "dspark_hidden_states"):
                        received.tensors[name] = torch.full_like(
                            buffers.pp_proxy_tensors[name][:rows], 7.0
                        )
                for name, value in received.tensors.items():
                    buffers.pp_proxy_tensors[name][:rows].copy_(value)
                runner._zero_stale_cp_pp_proxy_rows(received, 8)
                replay_input = buffers.pp_proxy_tensors["hidden_states"][:4]
                torch.testing.assert_close(
                    replay_input[:rows], received["hidden_states"]
                )
                self.assertTrue(torch.all(replay_input[rows:] == 0))
                for name in ("residual", "dspark_hidden_states"):
                    expected = 7.0 if rows == 4 else 0.0
                    self.assertTrue(
                        torch.all(buffers.pp_proxy_tensors[name][:4] == expected)
                    )
        # Clearing a local graph bucket must not modify unrelated capacity.
        self.assertTrue(torch.all(buffers.pp_proxy_tensors["hidden_states"][4:] == 41))

    def test_pp_proxy_stable_buffers_accept_full_and_hidden_only_contracts(self):
        buffers, registry = _make_pp_buffers_and_registry()
        full_proxy = PPProxyTensors(
            {
                "hidden_states": torch.full((3, 2), 2.0),
                "residual": torch.full((3, 2), 3.0),
            }
        )
        values = torch.arange(3)
        fill = partial(
            registry.fill_from,
            SimpleNamespace(input_ids=values, positions=values, out_cache_loc=values),
            raw_bs=1,
            padded_bs=1,
            raw_num_tokens=3,
            padded_num_tokens=3,
        )
        fill(pp_proxy_tensors=full_proxy)

        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.buffers = buffers
        runner.model_runner = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=False)
        )
        capture_proxy = runner._capture_pp_proxy_tensors(3)
        torch.testing.assert_close(capture_proxy.tensors, full_proxy.tensors)
        self.assertEqual(
            capture_proxy["hidden_states"].data_ptr(),
            buffers.pp_proxy_tensors["hidden_states"].data_ptr(),
        )

        hidden_only_proxy = PPProxyTensors({"hidden_states": torch.full((3, 2), 4.0)})
        fill(pp_proxy_tensors=hidden_only_proxy)
        torch.testing.assert_close(
            buffers.pp_proxy_tensors["hidden_states"][:3],
            hidden_only_proxy["hidden_states"],
        )

    def test_layer_model_kwargs_bind_optional_inputs_by_signature(self):
        def proxy_before_embeds(a, b, c, pp_proxy_tensors=None, inputs_embeds=None):
            pass

        cases = (
            (_LayerModel(), {"input_embeds": "embeds"}),
            (
                SimpleNamespace(forward=proxy_before_embeds),
                {"inputs_embeds": "embeds", "pp_proxy_tensors": "proxy"},
            ),
        )
        forward_batch = SimpleNamespace(input_embeds="embeds")
        for layer_model, expected in cases:
            with self.subTest(signature=layer_model.forward.__name__):
                kwargs = _build_layer_model_forward_kwargs(
                    layer_model, forward_batch, "proxy"
                )
                self.assertEqual(kwargs, expected)
                layer_model.forward(None, None, forward_batch, **kwargs)

    def test_finalize_pp_proxy_trims_padded_token_rows(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.raw_num_tokens = 3
        output = PPProxyTensors({"hidden_states": torch.arange(10).reshape(5, 2)})
        trimmed = runner._finalize_execute_output(output)
        self.assertIsInstance(trimmed, PPProxyTensors)
        self.assertEqual(tuple(trimmed["hidden_states"].shape), (3, 2))
        torch.testing.assert_close(
            trimmed["hidden_states"][-1], output["hidden_states"][2]
        )

    def test_resolve_layer_model_from_language_model_wrapper(self):
        layer_model = _LayerModel()
        model = SimpleNamespace(language_model=SimpleNamespace(model=layer_model))

        self.assertIs(_resolve_transformer_layer_model(model), layer_model)

    def test_resolve_layer_model_from_nested_model_wrapper(self):
        layer_model = _LayerModel()
        model = SimpleNamespace(model=SimpleNamespace(model=layer_model))

        self.assertIs(_resolve_transformer_layer_model(model), layer_model)

    def test_resolve_layer_model_rejects_wrapper_without_layers(self):
        model = SimpleNamespace()
        model.model = model

        with self.assertRaisesRegex(RuntimeError, "without layers"):
            _resolve_transformer_layer_model(model)

    def test_resolve_language_model_accepts_asr_style_wrapper(self):
        language_model = object()
        self.assertIs(
            resolve_language_model(SimpleNamespace(language_model=language_model)),
            language_model,
        )

    def test_resolve_language_model_accepts_omni_style_wrapper(self):
        language_model = object()
        omni_model = type("Qwen3OmniMoeForConditionalGeneration", (), {})()
        omni_model.thinker = SimpleNamespace(model=language_model)
        self.assertIs(resolve_language_model(omni_model), language_model)

    def test_resolve_language_model_rejects_non_language_wrapper(self):
        with self.assertRaises(AttributeError):
            resolve_language_model(SimpleNamespace())

    def test_prefill_buffers_allocate_pipeline_proxy_token_rows(self):
        buffers = PrefillInputBuffers.create(
            device=torch.device("cpu"),
            max_bs=4,
            max_num_tokens=16,
            cache_loc_dtype=torch.int64,
            is_multimodal=False,
            hidden_size=8,
            dtype=torch.bfloat16,
            enable_mamba_track=False,
            pp_size=2,
            is_first_pp_rank=False,
            pp_proxy_residual_num_blocks=3,
            pp_proxy_dspark_hidden_size=16,
        )

        self.assertEqual(
            {
                key: tuple(value.shape)
                for key, value in buffers.pp_proxy_tensors.items()
            },
            {
                "hidden_states": (16, 8),
                "attn_res_bank": (16, 3, 8),
                "dspark_hidden_states": (16, 16),
            },
        )

    def test_dspark_proxy_width_respects_deferred_k3_boundary_capture(self):
        from sglang.srt.models.kimi_k3 import (
            KimiK3ForConditionalGeneration,
            KimiK3LinearForCausalLM,
        )
        from sglang.srt.models.kimi_linear import KimiLinearForCausalLM

        for start, k3_count, linear_count in [
            (0, 0, 0),
            (8, 0, 1),
            (24, 1, 2),
            (52, 2, 3),
        ]:
            model = SimpleNamespace(
                config=SimpleNamespace(hidden_size=8),
                model=SimpleNamespace(
                    start_layer=start, dspark_layers_to_capture=[7, 23, 51]
                ),
            )
            self.assertEqual(
                KimiK3LinearForCausalLM.get_pp_proxy_dspark_hidden_size(model),
                k3_count * 8,
            )
            self.assertEqual(
                KimiLinearForCausalLM.get_pp_proxy_dspark_hidden_size(model),
                linear_count * 8,
            )
            model.get_pp_proxy_dspark_hidden_size = lambda: (
                KimiK3LinearForCausalLM.get_pp_proxy_dspark_hidden_size(model)
            )
            self.assertEqual(
                KimiK3ForConditionalGeneration.get_pp_proxy_dspark_hidden_size(
                    SimpleNamespace(language_model=model)
                ),
                k3_count * 8,
            )

    def test_body_replay_uses_plural_embeds_and_skips_embedding_on_later_pp_stage(self):
        for first_rank in (True, False):
            for positional in (True, False):
                with self.subTest(first_rank=first_rank, positional=positional):
                    runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
                    runner._is_full_backend = False
                    runner.is_dsv41_model = False
                    runner._qwen_bcg_hc_sidechannel = False
                    runner._qwen_bcg_mtp_draft = False
                    runner._input_embeds_arg_idx = 3
                    backing = torch.zeros(4, 8)
                    supplied = torch.full((4, 8), 7.0) if first_rank else None
                    runner.buffer_registry = SimpleNamespace(
                        has_slot=lambda name: name == "input_embeds",
                        get_slot=lambda _: SimpleNamespace(
                            slice_for=lambda *args: backing
                        ),
                    )
                    layer = SimpleNamespace(forward=lambda *args, **kwargs: None)
                    original = layer.forward
                    runner.layer_model = layer
                    sentinel = object()
                    runner.backend = SimpleNamespace(
                        replay=lambda *args, **kwargs: sentinel
                    )
                    runner._prefill_forward_context = lambda *args, **kwargs: (
                        nullcontext()
                    )

                    def outer_forward(ids, positions, batch):
                        if positional:
                            return layer.forward(None, positions, batch, supplied)
                        return layer.forward(
                            None, positions, batch, inputs_embeds=supplied
                        )

                    runner.model_runner = SimpleNamespace(
                        pp_group=SimpleNamespace(is_first_rank=first_rank),
                        model=SimpleNamespace(forward=outer_forward),
                    )
                    batch = SimpleNamespace(
                        input_ids=torch.arange(4),
                        positions=torch.arange(4),
                        mm_input_embeds=None,
                    )
                    result = runner._execute_body_capture(batch, batch, 4, 4, None)
                    self.assertIs(result, sentinel)
                    self.assertIs(layer.forward, original)
                    if first_rank:
                        torch.testing.assert_close(backing, supplied)
                    else:
                        self.assertEqual(torch.count_nonzero(backing).item(), 0)

    def test_dspark_proxy_replay_updates_features_and_clears_padding(self):
        buffers = PrefillInputBuffers.create(
            device=torch.device("cpu"),
            max_bs=1,
            max_num_tokens=8,
            cache_loc_dtype=torch.int64,
            is_multimodal=False,
            hidden_size=4,
            dtype=torch.float32,
            enable_mamba_track=False,
            pp_size=2,
            pp_proxy_dspark_hidden_size=8,
        )
        registry = build_prefill_registry(
            device=torch.device("cpu"),
            max_bs=1,
            max_num_token=8,
            cache_loc_dtype=torch.int64,
            share_pool=False,
            source=buffers,
        )
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.buffers = buffers
        runner.model_runner = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=False)
        )
        captured = runner._capture_pp_proxy_tensors(8)["dspark_hidden_states"]
        ptr = captured.data_ptr()
        for count, value in [(7, 2.0), (3, 5.0)]:
            tokens = torch.arange(count)
            proxy = PPProxyTensors(
                {
                    "hidden_states": torch.zeros(count, 4),
                    "residual": torch.zeros(count, 4),
                    "dspark_hidden_states": torch.full((count, 8), value),
                }
            )
            registry.fill_from(
                SimpleNamespace(
                    input_ids=tokens, positions=tokens, out_cache_loc=tokens
                ),
                raw_bs=1,
                padded_bs=1,
                raw_num_tokens=count,
                padded_num_tokens=8,
                pp_proxy_tensors=proxy,
            )
            self.assertEqual(captured.data_ptr(), ptr)
            torch.testing.assert_close(captured[:count], proxy["dspark_hidden_states"])
            self.assertEqual(torch.count_nonzero(captured[count:]).item(), 0)

    def test_pipeline_proxy_output_is_supported(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.raw_num_tokens = 3
        output = PPProxyTensors({"hidden_states": torch.zeros((8, 8))})

        finalized = runner._finalize_execute_output(output)
        self.assertEqual(finalized["hidden_states"].shape, (3, 8))

    def test_bcg_eager_tail_uses_live_multimodal_embeddings(self):
        for live_embeds in (object(), None):
            self._check_bcg_eager_tail(live_embeds=live_embeds)

    def _check_bcg_eager_tail(self, live_embeds):
        live_batch = SimpleNamespace(mm_input_embeds=live_embeds)
        static_batch = SimpleNamespace(
            input_ids=None,
            positions=None,
            mm_input_embeds=None,
        )

        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._is_full_backend = False
        runner.is_dsv41_model = False
        runner._qwen_bcg_hc_sidechannel = False
        runner._qwen_bcg_mtp_draft = True
        runner._input_embeds_arg_idx = None
        runner.buffer_registry = SimpleNamespace(has_slot=lambda _name: False)
        runner.backend = SimpleNamespace(replay=lambda *_args, **_kwargs: None)
        runner.layer_model = SimpleNamespace(forward=lambda *_args, **_kwargs: None)
        runner.model_runner = SimpleNamespace(
            model=SimpleNamespace(
                forward=lambda _ids, _positions, batch, **_kwargs: batch.mm_input_embeds
            )
        )
        runner._prefill_forward_context = lambda *_args, **_kwargs: nullcontext()

        output = runner._execute_body_capture(
            live_batch,
            static_batch,
            static_num_tokens=1 if live_embeds is not None else 8,
            raw_num_tokens=1,
            shape_key=object(),
        )

        self.assertIs(output, live_embeds)

    def test_qwen_mtp_capture_fuses_target_hidden_states(self):
        """Capture must vary with target states even for fixed token embeddings."""
        embeddings = torch.tensor([[1.0, 2.0]])
        outputs = []
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._qwen_bcg_mtp_draft = True
        runner._qwen_bcg_hc_sidechannel = False
        runner.enable_cp_bcg_capture = False
        runner._uses_eager_prefill_tail = lambda: True
        runner._capture_pp_proxy_tensors = lambda _num_tokens: None
        runner._get_layer_model_positions = lambda batch: batch.positions
        runner._prefill_forward_context = lambda batch: nullcontext()
        runner.model_runner = SimpleNamespace(
            model=SimpleNamespace(_mtp_input_fusion=torch.add)
        )

        def forward(
            input_ids,
            positions,
            forward_batch,
            input_embeds=None,
            mtp_input_fusion=None,
        ):
            del input_ids, positions
            if mtp_input_fusion is None:
                return input_embeds
            return mtp_input_fusion(input_embeds, forward_batch.spec_info.hidden_states)

        runner.layer_model = SimpleNamespace(forward=forward)
        with (
            patch(
                "sglang.srt.model_executor.runner.prefill_cuda_graph_runner.set_dp_buffer_len"
            ),
            patch(
                "sglang.srt.model_executor.runner.prefill_cuda_graph_runner.set_is_extend_in_batch"
            ),
        ):
            for target_value in (0.0, 3.0):
                batch = SimpleNamespace(
                    input_ids=None,
                    positions=None,
                    input_embeds=embeddings,
                    spec_info=SimpleNamespace(
                        hidden_states=torch.full_like(embeddings, target_value)
                    ),
                    global_dp_buffer_len=None,
                    dp_padding_mode=SimpleNamespace(is_max_len=lambda: False),
                    global_num_tokens_cpu=None,
                )
                outputs.append(runner._run_forward(batch, 1))

        torch.testing.assert_close(outputs[0], embeddings)
        torch.testing.assert_close(outputs[1], embeddings + 3.0)

    def test_bcg_mtp_draft_replay_fills_token_width_input_embeds_slot(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._is_full_backend = False
        runner.is_dsv41_model = False
        runner._qwen_bcg_hc_sidechannel = False
        runner._qwen_bcg_mtp_draft = True
        runner._input_embeds_arg_idx = 3
        runner.buffer_registry = SimpleNamespace(has_slot=lambda _name: True)
        slot = torch.empty((8, 2))
        runner._fill_input_embeds_slot = Mock(
            side_effect=lambda args, *_: slot[:1].copy_(args[3])
        )
        runner.backend = SimpleNamespace(replay=lambda *_args, **_kwargs: "replayed")
        runner.layer_model = SimpleNamespace(forward=None)
        runner.model_runner = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=True),
            model=SimpleNamespace(
                # The body receives token embeddings before fusion with the HC stream.
                forward=lambda ids, positions, batch, **_kwargs: (
                    runner.layer_model.forward(
                        ids, positions, batch, torch.zeros((1, 2))
                    )
                )
            ),
        )
        runner._prefill_forward_context = lambda *_args, **_kwargs: nullcontext()
        batch = SimpleNamespace(input_ids=None, positions=None, mm_input_embeds=None)

        output = runner._execute_body_capture(
            batch, batch, static_num_tokens=8, raw_num_tokens=1, shape_key=object()
        )
        self.assertEqual(output, "replayed")
        runner._fill_input_embeds_slot.assert_called_once()
        self.assertEqual(
            runner._fill_input_embeds_slot.call_args.args[0][3].shape[1], slot.shape[1]
        )


if __name__ == "__main__":
    unittest.main()
