import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.beam_search.paged_kv import (
    GRPagedBatchMetadata,
)
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.layers.attention.gr_paged_backend import (
    validate_gr_paged_configuration,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels.gr_paged_attention import (
    batched_decode_case,
    graph_backend,
    layout,
    make_backend,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestGRPagedAttention(CustomTestCase):
    def test_batched_backend_preserves_scheduler_row_order(self):
        q, _, key, value, meta = batched_decode_case()
        backend = graph_backend(max_context_len=1024, max_rows=len(q))
        backend.forward_metadata = meta
        backend.token_to_kv_pool = SimpleNamespace(
            get_kv_buffer=Mock(return_value=(key, value))
        )
        backend._decode_attention = Mock(
            side_effect=lambda query, *args, **kwargs: query
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=2,
            head_dim=2,
            scaling=1.0,
            is_cross_attention=False,
            logit_cap=0,
            sliding_window_size=-1,
        )
        actual = backend.forward_decode(
            q, None, None, layer, SimpleNamespace(), save_kv_cache=False
        )
        expected = q.reshape(len(q), -1)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        query = backend._decode_attention.call_args.args[0]
        self.assertEqual(query.shape, (8, 5, 2, 2))
        torch.testing.assert_close(query.reshape_as(q), q, atol=0, rtol=0)
        self.assertEqual(query.data_ptr(), q.data_ptr())

    def test_prefill_consumes_previously_written_kv(self):
        context_k = torch.zeros(3, 1, 2)
        context_v = torch.tensor([2.0, 4.0, 6.0])[:, None, None].expand_as(context_k)
        beam_k = torch.zeros(1, 2, 1, 2)
        beam_v = torch.tensor([8.0, 10.0])[None, :, None, None].expand_as(beam_k)
        key, value, meta = layout(
            context_k, context_v, beam_k, beam_v, 16, torch.tensor([[0], [1]])
        )
        backend = make_backend(16)
        backend.token_to_kv_pool = SimpleNamespace(
            get_kv_buffer=Mock(return_value=(key, value)), set_kv_buffer=Mock()
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=4,
            head_dim=2,
            scaling=1.0,
            is_cross_attention=False,
            logit_cap=0,
            sliding_window_size=-1,
        )
        backend.forward_metadata = SimpleNamespace(
            context_pages=meta.context_pages, context_len=3, prefix_len=0
        )
        # Keep this CPU test focused on the fused writer's KV ownership.
        expected = torch.tensor([2.0, 3.0, 4.0])[:, None].expand(3, 8)
        backend._prefill_attention = Mock(return_value=expected.reshape(3, 4, 2))
        q = torch.zeros_like(expected)
        # Absent or stale input K/V must not replace a fused writer's data.
        for kv in (None, torch.full((len(expected), 1, 2), torch.nan)):
            with self.subTest(missing_kv=kv is None):
                actual = backend.forward_extend(
                    q,
                    kv,
                    kv,
                    layer,
                    SimpleNamespace(_attn_output=None),
                    save_kv_cache=False,
                )
                torch.testing.assert_close(actual, expected)
                query, key_arg, value_arg, metadata_arg, scale = (
                    backend._prefill_attention.call_args.args
                )
                self.assertEqual(query.shape, (3, 4, 2))
                self.assertIs(key_arg, key)
                self.assertIs(value_arg, value)
                self.assertIs(metadata_arg, backend.forward_metadata)
                self.assertEqual(scale, layer.scaling)
        backend.token_to_kv_pool.set_kv_buffer.assert_not_called()

    def test_configuration_scope(self):
        base = dict(
            enable_gr=True,
            attention_backend="gr_paged",
            page_size=16,
            disable_overlap_schedule=True,
            chunked_prefill_size=-1,
            cuda_graph_backend_decode="disabled",
            cuda_graph_backend_prefill="disabled",
        )
        for tp in (1, 2, 4):
            for disable_overlap in (False, True):
                for prefill_graph in ("disabled", "breakable"):
                    for decode_graph in ("disabled", "full"):
                        validate_gr_paged_configuration(
                            {
                                **base,
                                "tp_size": tp,
                                "disable_overlap_schedule": disable_overlap,
                                "cuda_graph_backend_prefill": prefill_graph,
                                "cuda_graph_backend_decode": decode_graph,
                            }
                        )
        for key, value in dict(
            enable_gr=False,
            page_size=0,
            tp_size=8,
            pp_size=2,
            dcp_size=2,
            attn_cp_size=2,
            enable_hierarchical_cache=True,
            enable_lora=True,
            chunked_prefill_size=256,
            decode_attention_backend="flashinfer",
            cuda_graph_backend_decode="breakable",
            cuda_graph_backend_prefill="full",
            quantization="fp8",
        ).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_gr_paged_configuration({**base, key: value})


class TestGRPagedGraphMetadata(CustomTestCase):
    def test_batched_native_provider_keeps_fixed_addresses_and_refreshes_rows(self):
        from sglang.srt.beam_search.gr_graph_inputs import GRPagedBeamGraphInputs

        q, _, _, _, meta = batched_decode_case()
        backend = graph_backend(max_context_len=1024, max_rows=len(q))
        provider = GRPagedBeamGraphInputs(backend, 5, 3, max_groups=8)
        captured = provider.prepare_capture_inputs(len(q))
        buffers = (*captured.decode_views, captured.context_lens, captured.history_lens)
        pointers = [x.data_ptr() for x in (*buffers, captured.row_indices)]
        self.assertEqual(captured.batch_size, 8)
        self.assertEqual(captured.row_indices.shape, (8, 5))
        self.assertFalse(provider.can_replay(meta, graph_size=len(q) + 5))
        reversed_meta = GRPagedBatchMetadata.from_groups(reversed(meta.groups))
        reversed_meta.row_indices.copy_(meta.row_indices.roll(1, dims=0))
        for source in (meta, reversed_meta):
            with patch(
                "sglang.srt.beam_search.gr_graph_inputs._load_gr_graph_inputs"
            ) as pack:
                self.assertIs(provider.load_replay_inputs(source), captured)
            calls = pack.__getitem__.return_value.call_args_list
            self.assertEqual(len(calls), 8)
            self.assertEqual(
                [call.args[4:6] for call in calls],
                [(group.context_len, group.step + 1) for group in source.groups],
            )
            self.assertEqual(
                [call.args[6] for call in calls],
                [int(group.persist_current) for group in source.groups],
            )
            self.assertEqual(len({call.args[3].data_ptr() for call in calls}), 8)
            current = (
                *captured.decode_views,
                captured.context_lens,
                captured.history_lens,
            )
            self.assertEqual(
                [x.data_ptr() for x in (*current, captured.row_indices)], pointers
            )
            torch.testing.assert_close(captured.row_indices, source.row_indices)
            self.assertIs(backend._loaded_beam_graph_inputs[0], source)
        single = provider.prepare_capture_inputs(5)
        self.assertEqual(single.batch_size, 1)
        self.assertIsNone(single.row_indices)
        self.assertIs(provider.prepare_capture_inputs(40), captured)

    def test_fixed_width_generic_graph_loads_ragged_groups(self):
        q, _, _, _, meta = batched_decode_case()
        with patch(
            "sglang.srt.layers.attention.gr_paged_backend."
            "envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH.get",
            return_value=5,
        ):
            backend = graph_backend(max_context_len=1024, max_rows=len(q))
        captured = backend.prepare_beam_graph_inputs(len(q), 3)
        buffers = (*captured.decode_views, captured.context_lens, captured.history_lens)
        pointers = [x.data_ptr() for x in (*buffers, captured.row_indices)]
        for source in (meta, GRPagedBatchMetadata.from_groups(reversed(meta.groups))):
            self.assertIs(backend.load_beam_graph_inputs(source, len(q), 3), captured)
            self.assertEqual(
                captured.context_lens.tolist(), [x.context_len for x in source.groups]
            )
            self.assertEqual(
                captured.history_lens.tolist(), [x.step + 1 for x in source.groups]
            )
            self.assertEqual(
                captured.persist_current.tolist(),
                [int(x.persist_current) for x in source.groups],
            )
            self.assertEqual(captured.beam_widths.tolist(), [5] * len(source.groups))
            pages, beam_pages, ancestors = captured.decode_views
            for b, group in enumerate(source.groups):
                steps = group.step + 1
                torch.testing.assert_close(
                    pages[b, : group.context_pages.numel()], group.context_pages
                )
                torch.testing.assert_close(
                    beam_pages[b, :steps], group.beam_pages[:steps]
                )
                torch.testing.assert_close(ancestors[b, :, :steps], group.topk_indices)
            torch.testing.assert_close(captured.row_indices, source.row_indices)
            current = (
                *captured.decode_views,
                captured.context_lens,
                captured.history_lens,
            )
            self.assertEqual(
                [x.data_ptr() for x in (*current, captured.row_indices)], pointers
            )

    def test_provider_snapshot_survives_parent_padded_replay_view(self):
        from sglang.srt.beam_search.gr_graph_inputs import GRPagedBeamGraphInputs

        backend = graph_backend()
        provider = GRPagedBeamGraphInputs(backend, 4, 3)
        captured = provider.prepare_capture_inputs(4)
        context = torch.zeros(17, 1, 2)
        beam = torch.zeros(2, 4, 1, 2)
        ancestry = torch.arange(4)[:, None].expand(4, 2).clone()
        _, _, meta = layout(context, context, beam, beam, 16, ancestry)
        # This CPU regression checks the provider/backend handoff, not GPU packing.
        with patch(
            "sglang.srt.beam_search.gr_graph_inputs._load_gr_graph_inputs"
        ) as pack:
            self.assertIs(provider.load_replay_inputs(meta), captured)
        pack.__getitem__.return_value.assert_called_once()
        self.assertIs(backend._loaded_beam_graph_inputs[0], meta)
        pointers = [tensor.data_ptr() for tensor in captured.decode_views]
        backend.load_beam_graph_inputs = Mock(
            side_effect=AssertionError("provider inputs must not be copied twice")
        )
        backend.prepare_beam_graph_inputs = Mock(
            side_effect=AssertionError("provider inputs must not be reset")
        )
        # The unmodified parent runner creates a padded view without .beam.
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=4,
            beam=None,
            gr_paged_metadata=meta,
        )
        for _ in range(2):
            backend.forward_metadata = None
            backend.context_lens = torch.tensor([-1])
            backend.history_lens = torch.tensor([-1])
            backend.init_forward_metadata_out_graph(batch)
            self.assertIs(backend.forward_metadata, captured)
            self.assertIs(backend.context_lens, captured.context_lens)
            self.assertIs(backend.history_lens, captured.history_lens)
            self.assertIs(batch.gr_paged_metadata, meta)
            self.assertEqual(
                [tensor.data_ptr() for tensor in captured.decode_views], pointers
            )
        backend.load_beam_graph_inputs.assert_not_called()
        backend.prepare_beam_graph_inputs.assert_not_called()

    def test_new_source_cannot_reuse_provider_snapshot(self):
        from sglang.srt.beam_search.gr_graph_inputs import GRPagedBeamGraphInputs

        backend = graph_backend()
        legacy = backend.prepare_beam_graph_inputs(4, 3)
        provider = GRPagedBeamGraphInputs(backend, 4, 3)
        context = torch.zeros(17, 1, 2)
        beam = torch.zeros(2, 4, 1, 2)
        ancestry = torch.arange(4)[:, None].expand(4, 2).clone()
        _, _, source = layout(context, context, beam, beam, 16, ancestry)
        backend.bind_beam_graph_inputs(provider.snapshot, source=source)
        backend.load_beam_graph_inputs = Mock(wraps=backend.load_beam_graph_inputs)
        # Equal-valued metadata is still a new replay source, as is a new request.
        equal_source = replace(source)
        context = torch.zeros(33, 1, 2)
        beam = torch.zeros(1, 4, 1, 2)
        _, _, new_request = layout(context, context, beam, beam, 16, ancestry[:, :1])
        for meta in (equal_source, new_request, source):
            with self.subTest(context=meta.context_len, history=meta.step + 1):
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=4,
                    beam=None,
                    gr_paged_metadata=meta,
                )
                backend.init_forward_metadata_out_graph(batch)
                self.assertIs(backend.forward_metadata, legacy)
                self.assertIsNot(backend.forward_metadata, provider.snapshot)
                self.assertIsNone(backend._loaded_beam_graph_inputs)
                self.assertEqual(backend.context_lens.tolist(), [meta.context_len])
                self.assertEqual(backend.history_lens.tolist(), [meta.step + 1])
                backend.load_beam_graph_inputs.assert_called_with(meta, 4)
        self.assertEqual(backend.load_beam_graph_inputs.call_count, 3)

    def test_capture_binds_nested_provider_snapshot_before_warmup(self):
        from sglang.srt.beam_search.forward_inputs import BeamForwardInputs
        from sglang.srt.beam_search.gr_graph_inputs import GRPagedBeamGraphInputs

        backend = graph_backend()
        provider = GRPagedBeamGraphInputs(backend, 4, 3)
        captured = provider.prepare_capture_inputs(4)
        backend.prepare_beam_graph_inputs = Mock(
            side_effect=AssertionError("capture must use the provider snapshot")
        )
        backend.load_beam_graph_inputs = Mock(
            side_effect=AssertionError("capture has no runtime metadata to load")
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=4,
            beam=BeamForwardInputs(gr_paged_metadata=captured),
            gr_paged_metadata=None,
        )
        backend.init_forward_metadata_out_graph(batch, in_capture=True)
        self.assertIs(backend.forward_metadata, captured)
        self.assertIs(backend.context_lens, captured.context_lens)
        self.assertIs(backend.history_lens, captured.history_lens)
        self.assertEqual(backend.context_lens.tolist(), [1])
        self.assertEqual(backend.history_lens.tolist(), [0])
        backend.prepare_beam_graph_inputs.assert_not_called()
        backend.load_beam_graph_inputs.assert_not_called()

    def test_only_native_beam_runner_attaches_gr_beam_inputs(self):
        from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
            BeamDecodeCudaGraphRunner,
        )
        from sglang.srt.beam_search.forward_inputs import build_beam_forward_inputs

        meta = object()
        batch = SimpleNamespace(gr_paged_metadata=meta)
        runner = SimpleNamespace(decode_cuda_graph_runner=None)
        with (
            patch(
                "sglang.srt.beam_search.forward_inputs.build_trie_row_levels",
                return_value=None,
            ),
            patch(
                "sglang.srt.beam_search.forward_inputs.shared_context_attention.build_metadata",
                return_value=None,
            ),
        ):
            self.assertIsNone(build_beam_forward_inputs(batch, runner))
            runner.decode_cuda_graph_runner = Mock(spec=BeamDecodeCudaGraphRunner)
            inputs = build_beam_forward_inputs(batch, runner)
        self.assertIs(inputs.gr_paged_metadata, meta)
        self.assertIsNone(inputs.trie_levels)
        self.assertIsNone(inputs.attention_metadata)
        self.assertIs(batch.gr_paged_metadata, meta)

    def test_beam_graph_binds_loaded_inputs_without_loading_or_resetting_again(self):
        backend = graph_backend()
        captured = backend.prepare_beam_graph_inputs(4, 3)
        context = torch.zeros(17, 1, 2)
        beam = torch.zeros(2, 4, 1, 2)
        ancestry = torch.arange(4)[:, None].expand(4, 2).clone()
        _, _, meta = layout(context, context, beam, beam, 16, ancestry)
        backend.load_beam_graph_inputs = Mock(wraps=backend.load_beam_graph_inputs)
        self.assertIs(backend.load_beam_graph_inputs(meta, 4, 3), captured)
        expected = [tensor.clone() for tensor in captured.decode_views]
        pointers = [tensor.data_ptr() for tensor in captured.decode_views]
        # The runner attaches the already loaded snapshot to its capture/replay view.
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            beam=None,
            batch_size=4,
            gr_paged_metadata=captured,
        )
        backend.prepare_beam_graph_inputs = Mock(
            side_effect=AssertionError("loaded graph inputs must not be reset")
        )
        for in_capture in (True, False):
            backend.context_lens = torch.tensor([-1])
            backend.history_lens = torch.tensor([-1])
            backend.init_forward_metadata_out_graph(batch, in_capture=in_capture)
            self.assertIs(backend.forward_metadata, captured)
            self.assertIs(backend.context_lens, captured.context_lens)
            self.assertIs(backend.history_lens, captured.history_lens)
            self.assertEqual(backend.context_lens.tolist(), [17])
            self.assertEqual(backend.history_lens.tolist(), [2])
            self.assertEqual(
                [tensor.data_ptr() for tensor in captured.decode_views], pointers
            )
            for actual, before in zip(captured.decode_views, expected):
                torch.testing.assert_close(actual, before)
        backend.load_beam_graph_inputs.assert_called_once_with(meta, 4, 3)

    def test_beam_graph_rejects_wrong_width_or_history_beyond_capacity(self):
        backend = graph_backend()
        backend.prepare_beam_graph_inputs(4, 2)
        for width, steps in ((4, 3), (2, 2)):
            with self.subTest(width=width, history=steps):
                context = torch.zeros(17, 1, 2)
                beam = torch.zeros(steps, width, 1, 2)
                ancestry = torch.arange(width)[:, None].expand(width, steps).clone()
                _, _, meta = layout(context, context, beam, beam, 16, ancestry)
                with self.assertRaisesRegex(ValueError, "decode graph capacity"):
                    backend.load_beam_graph_inputs(meta, 4, 2)

    def test_replay_refreshes_pages_ancestry_and_lengths_at_fixed_addresses(self):
        backend = graph_backend()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            beam=None,
            batch_size=8,
            gr_paged_metadata=None,
        )
        backend.init_forward_metadata_out_graph(batch, in_capture=True)
        captured = backend.forward_metadata
        pointers = [tensor.data_ptr() for tensor in captured.decode_views]
        length_pointers = (
            backend.context_lens.data_ptr(),
            backend.history_lens.data_ptr(),
        )
        self.assertEqual((captured.beam_width, captured.page_size), (8, 16))

        # Long -> short -> long covers stale pages and ancestry from prior requests.
        for context_len, width, steps in ((35, 5, 3), (1, 2, 1), (49, 3, 2)):
            with self.subTest(context=context_len, width=width, history=steps):
                context = torch.zeros(context_len, 1, 2)
                beam = torch.zeros(steps, width, 1, 2)
                ancestry = torch.arange(width)[:, None].expand(width, steps).clone()
                ancestry[:, 0] = 0
                _, _, meta = layout(context, context, beam, beam, 16, ancestry)
                batch.gr_paged_metadata = meta
                backend.init_forward_metadata_out_graph(batch)
                self.assertIs(backend.forward_metadata, captured)
                self.assertEqual(
                    [tensor.data_ptr() for tensor in captured.decode_views], pointers
                )
                self.assertEqual(
                    (backend.context_lens.data_ptr(), backend.history_lens.data_ptr()),
                    length_pointers,
                )
                self.assertEqual(backend.context_lens.tolist(), [context_len])
                self.assertEqual(backend.history_lens.tolist(), [steps])
                context_pages, beam_pages, ancestors = captured.decode_views
                torch.testing.assert_close(
                    context_pages[0, : meta.context_pages.numel()],
                    meta.context_pages,
                    check_dtype=False,
                )
                torch.testing.assert_close(
                    beam_pages[0, :steps, : meta.beam_pages.shape[1]],
                    meta.beam_pages[:steps],
                    check_dtype=False,
                )
                torch.testing.assert_close(
                    ancestors[0, :width, :steps], ancestry, check_dtype=False
                )
                self.assertEqual(torch.count_nonzero(ancestors[0, width:, :steps]), 0)

    def test_missing_runtime_metadata_is_not_treated_as_a_dummy(self):
        backend = graph_backend()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            beam=None,
            batch_size=8,
            gr_paged_metadata=None,
        )
        backend.init_forward_metadata_out_graph(batch, in_capture=True)
        with self.assertRaises(ValueError):
            backend.init_forward_metadata_out_graph(batch)

    def test_dummy_warmup_initializes_metadata_before_graph_state_exists(self):
        backend = make_backend(16)
        backend.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.zeros(8, 64, dtype=torch.int64), row_width=64
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            beam=None,
            batch_size=4,
            gr_paged_metadata=None,
        )
        backend.init_dummy_forward_metadata(batch)
        self.assertEqual(backend.forward_metadata.beam_width, 4)
        self.assertGreater(backend.context_lens.item(), 0)
        self.assertEqual(backend.history_lens.item(), 0)

    def test_decode_metadata_read_end_uses_explicit_selection_fence(self):
        backend = graph_backend()
        self.assertTrue(backend.requires_eager_metadata)
        self.assertEqual(backend.get_cuda_graph_seq_len_fill_value(), 1)
        self.assertIs(
            backend.shared_read_ends(ForwardMode.DECODE), SharedReadEnds.IN_REPLAY
        )
        self.assertEqual(
            backend.shared_read_ends(ForwardMode.EXTEND), SharedReadEnds.UNKNOWN
        )


if __name__ == "__main__":
    unittest.main()
