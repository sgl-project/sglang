"""CPU coverage for chunked-prefix Full prefill CUDA-graph state."""

import threading
import unittest
from types import MappingProxyType, SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.model_executor.model_runner_components.cuda_graph_setup as graph_setup
import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as runner_module
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.scheduler_components.dp_attn import (
    _local_prefill_cuda_graph_vote,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
)
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    PPProxyTensors,
    has_custom_prefill_readout,
    has_custom_prefill_readout_reqs,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.graph_memory_usage import summarize_graph_memory_usage
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    capture_prefill_graph,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    PrefillAttentionBreaks,
    PrefillAttentionState,
    captured_mha_companion_layers,
    note_prefill_attention_break,
    prefill_attention_replay_scope,
    record_prefill_attention_breaks,
    restore_prefill_attention_state,
    restoring_prefill_attention_breaks,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


def _static_pool_translator():
    """A static pool's runner_ids: its plans hand every batch its own ids."""
    return RunnerIds(
        req_to_token=torch.zeros((1, 8), dtype=torch.int32),
        token_to_kv_pool_allocator=None,
        token_to_kv_pool=SimpleNamespace(
            id_spaces=lambda: {IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, None))}
        ),
        page_size=1,
        device="cpu",
    )


class _FakeAttentionBackend:
    supports_full_cuda_graph_chunked_prefix = True

    def __init__(self):
        self.calls = []

    def prepare_full_cuda_graph_chunked_prefix(self, forward_batch, *, in_capture):
        self.calls.append((forward_batch, in_capture))


class _FakeKVIndexKernel:
    def __getitem__(self, grid):
        del grid

        def run(
            req_to_token,
            req_pool_indices,
            starts,
            seq_lens,
            cu_seq_lens,
            output,
            req_to_token_stride,
        ):
            del cu_seq_lens, req_to_token_stride
            cursor = 0
            for row in range(seq_lens.numel()):
                seq_len = int(seq_lens[row])
                start = int(starts[row])
                req = int(req_pool_indices[row])
                output[cursor : cursor + seq_len].copy_(
                    req_to_token[req, start : start + seq_len]
                )
                cursor += seq_len

        return run


class _FakeGraphSlot:
    def __init__(self, buffer):
        self.buffer = buffer

    def slice_for(self, _batch_size, num_tokens):
        return self.buffer[:num_tokens]


class _FakeBatchRegistry:
    def __init__(self):
        self.slots = {
            "input_ids": _FakeGraphSlot(torch.arange(4, dtype=torch.int64)),
            "positions": _FakeGraphSlot(torch.arange(4, dtype=torch.int64)),
            "out_cache_loc": _FakeGraphSlot(torch.arange(4, dtype=torch.int64)),
        }

    def fill_from(self, *_args, **_kwargs):
        return None

    def has_slot(self, name):
        return name in self.slots

    def get_slot(self, name):
        return self.slots[name]


def _load_batch_runner(backend):
    """A runner with the state load_batch reads, over one 4-token bucket."""
    runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
    runner.capture_num_tokens = [4]
    runner.max_context_size = None
    runner.max_seq_len = None
    runner._capture_chunked_prefix = False
    runner.buffer_registry = _FakeBatchRegistry()
    runner.model_runner = SimpleNamespace(
        attn_tp_sequence_sharded=lambda _: False,
        prepare_dummy_forward_batch=lambda batch: batch,
        runner_ids=_static_pool_translator(),
    )
    runner.enable_cp_bcg_capture = False
    runner._is_full_backend = False
    runner._is_breakable_backend = isinstance(backend, BreakableCudaGraphBackend)
    runner.backend = backend
    runner._prefill_static_buffers = None
    runner.static_draft_hidden_states = None
    runner.capture_return_pooled_hidden_states = False
    runner._next_token_logits_buffer = lambda _rows: None
    runner._prefill_logits_buffer_rows = lambda _batch: 1
    runner._prepare_forward_metadata_for_replay = lambda *_args: None
    return runner


def _three_token_extend(runner, **fields):
    """Three tokens of one request behind a 5-token prefix, bound to the
    runner's ids."""
    forward_batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        input_ids=torch.arange(3, dtype=torch.int64),
        req_pool_indices=torch.zeros(1, dtype=torch.int64),
        seq_lens=torch.tensor([8], dtype=torch.int32),
        out_cache_loc=torch.arange(3, dtype=torch.int64),
        seq_lens_sum=8,
        positions=torch.arange(5, 8, dtype=torch.int64),
        seq_lens_cpu=torch.tensor([8], dtype=torch.int32),
        extend_seq_lens=torch.tensor([3], dtype=torch.int32),
        extend_prefix_lens=torch.full((1,), 5, dtype=torch.int32),
        extend_start_loc=torch.zeros(1, dtype=torch.int32),
        extend_seq_lens_cpu=[3],
        extend_prefix_lens_cpu=[5],
        mm_inputs=None,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        global_forward_mode=ForwardMode.EXTEND,
        **fields,
    )
    runner.model_runner.runner_ids.bind_own_plan(forward_batch)
    return forward_batch


class TestPrefillCudaGraphRunnerChunkedPrefix(CustomTestCase):
    def test_dummy_batch_sharding_tracks_forward_token_width(self):
        """Warmup must use the runner's SP policy, including embedding widths."""

        class TokenGatedRunner(ModelRunner):
            def attn_tp_sequence_sharded(self, num_tokens):
                return num_tokens == 4

        runner = TokenGatedRunner.__new__(TokenGatedRunner)
        for num_ids, num_embeds, expected in (
            (4, None, True),
            (5, None, False),
            (5, 4, True),
            (4, 5, False),
            (0, None, False),
        ):
            with self.subTest(num_ids=num_ids, num_embeds=num_embeds):
                batch = ForwardBatch(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=1,
                    input_ids=torch.arange(num_ids),
                    input_embeds=(
                        torch.empty(num_embeds, 8) if num_embeds is not None else None
                    ),
                    req_pool_indices=torch.tensor([0]),
                    seq_lens=torch.tensor([num_ids]),
                    out_cache_loc=torch.arange(num_ids),
                    seq_lens_sum=num_ids,
                    attn_tp_sequence_sharded=not expected,
                )

                self.assertIs(runner.prepare_dummy_forward_batch(batch), batch)
                self.assertEqual(batch.attn_tp_sequence_sharded, expected)

    def _capture_runner(self, *, prefill_backend_name, capture_req_slots):
        class Slot:
            def __init__(self, buffer):
                self.buffer = buffer

            def slice_for(self, _bs, num_tokens):
                return self.buffer[:num_tokens]

        slots = {
            "input_ids": Slot(torch.zeros(4, dtype=torch.int64)),
            "out_cache_loc": Slot(torch.zeros(4, dtype=torch.int64)),
            "positions": Slot(torch.zeros(4, dtype=torch.int64)),
        }
        registry = SimpleNamespace(
            has_slot=lambda name: name in slots,
            get_slot=lambda name: slots[name],
        )
        prepared = []
        captured = []
        attention_backend = object()
        model_runner = SimpleNamespace(
            model_config=SimpleNamespace(context_len=8),
            pp_group=SimpleNamespace(is_last_rank=False),
            ngram_embedding_manager=SimpleNamespace(enabled=False),
            prepare_dummy_forward_batch=lambda batch: prepared.append(batch) or batch,
            attn_tp_sequence_sharded=lambda _: False,
            attn_backend=attention_backend,
            runner_ids=_static_pool_translator(),
        )
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.model_runner = model_runner
        runner.device = torch.device("cpu")
        runner.prefill_backend_name = prefill_backend_name
        runner.max_context_size = None
        runner.max_seq_len = None
        runner._capture_req_slots = capture_req_slots
        runner.max_bs = 4
        runner._prefill_static_buffers = None
        runner.buffer_registry = registry
        runner.require_mlp_tp_gather = False
        runner.require_attn_tp_gather = False
        runner._capture_lora = False
        runner.capture_hidden_mode = CaptureHiddenMode.NULL
        runner.static_draft_hidden_states = None
        runner.capture_return_pooled_hidden_states = False
        runner._next_token_logits_buffer = lambda _rows: None
        runner._build_capture_spec_info = lambda _num_tokens: None
        runner._capture_num_token_non_padded = lambda _num_tokens: None
        runner.tbo_plugin = SimpleNamespace(
            capture_one_batch_size=lambda batch, **_: captured.append(batch)
        )
        return runner, prepared, captured, attention_backend

    def test_capture_prepare_marks_full_prefill_capture(self):
        """Only Full capture batches carry zero-length padding request slots.

        A model that selects rows per request reads the flag to keep those
        slots out of the selection; a Breakable capture has no such slots.
        """
        for backend_name, expected in (
            (Backend.FULL, True),
            (Backend.BREAKABLE, False),
        ):
            with self.subTest(backend=backend_name):
                runner, _, _, _ = self._capture_runner(
                    prefill_backend_name=backend_name, capture_req_slots=2
                )
                batch, _ = runner.capture_prepare(4)
                self.assertEqual(batch.full_prefill_cuda_graph_capture, expected)
                self.assertEqual(batch.batch_size, 2 if expected else 1)

    def test_trim_logits_output_preserves_input_logprobs(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.model_runner = SimpleNamespace(
            spec_algorithm=SimpleNamespace(is_speculative=lambda: False),
        )
        runner.raw_bs = 1
        runner._is_full_backend = True
        # Per request, not per padded token: the scheduler reads each of them
        # off the replayed output.
        untrimmed = LogitsProcessorOutput(
            next_token_logits=torch.zeros((4, 8)),
            input_token_logprobs=object(),
            input_top_logprobs_val=object(),
            input_top_logprobs_idx=object(),
            input_top_logprobs_weights=object(),
            input_token_ids_logprobs_val=object(),
            input_token_ids_logprobs_idx=object(),
            input_logprobs_copy_done=object(),
        )
        output = runner._trim_logits_output(untrimmed)

        self.assertIs(output.input_token_logprobs, untrimmed.input_token_logprobs)
        self.assertIs(output.input_top_logprobs_val, untrimmed.input_top_logprobs_val)
        self.assertIs(output.input_top_logprobs_idx, untrimmed.input_top_logprobs_idx)
        self.assertIs(
            output.input_top_logprobs_weights, untrimmed.input_top_logprobs_weights
        )
        self.assertIs(
            output.input_token_ids_logprobs_val,
            untrimmed.input_token_ids_logprobs_val,
        )
        self.assertIs(
            output.input_token_ids_logprobs_idx,
            untrimmed.input_token_ids_logprobs_idx,
        )
        self.assertIs(
            output.input_logprobs_copy_done, untrimmed.input_logprobs_copy_done
        )

    def test_no_fitting_capture_size_falls_back_to_eager(self):
        """When every prefill bucket exceeds what a capture batch can hold, the
        caller must get an eager capture record, not a startup AttributeError."""
        eager_runner = object()
        override = get_context().override_server_args(
            enable_lora=False,
            enable_prefill_cp=False,
            pp_size=1,
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(bs=[4096], backend=Backend.BREAKABLE)
            ),
        )
        override.install()
        self.addCleanup(override.restore)
        model_runner = SimpleNamespace(
            device="cuda",
            is_draft_worker=False,
            lora_manager=None,
            spec_algorithm=SimpleNamespace(is_eagle=lambda: False),
            server_args=SimpleNamespace(),
            model=SimpleNamespace(),
            attn_backend=AttentionBackend(),
            # One request of 512 tokens is the largest capture batch.
            model_config=SimpleNamespace(context_len=512),
            req_to_token_pool=SimpleNamespace(size=1),
        )

        with (
            patch.object(graph_setup, "check_cuda_graph_backend", return_value=False),
            patch.object(
                graph_setup, "resolve_language_model", return_value=SimpleNamespace()
            ),
        ):
            runner = capture_prefill_graph(
                model_runner=model_runner,
                eager_runner=eager_runner,
            )

        self.assertIs(runner, eager_runner)
        self.assertEqual(summarize_graph_memory_usage([runner])["prefill"], 0)

    def test_prefill_capture_respects_backend_token_limit_after_alignment(self):
        """Check that the backend limit applies to padded capture buckets."""
        prefill = SimpleNamespace(bs=[256, 257], backend=Backend.BREAKABLE)
        model_runner = SimpleNamespace(
            device="cuda",
            is_draft_worker=False,
            lora_manager=None,
            spec_algorithm=SimpleNamespace(is_eagle=lambda: False),
            model=SimpleNamespace(language_model=object()),
            attn_backend=AttentionBackend(),
            model_config=SimpleNamespace(context_len=512),
            req_to_token_pool=SimpleNamespace(size=1),
        )
        model_runner.attn_backend.prefill_cuda_graph_max_tokens = 260
        with (
            get_context().override_server_args(
                enable_prefill_cp=False,
                cuda_graph_config=SimpleNamespace(prefill=prefill),
            ),
            patch.object(
                graph_setup, "get_cuda_graph_batch_size_alignment", return_value=8
            ),
        ):
            capture_prefill_graph(model_runner=model_runner, eager_runner=object())

        # The 257-token bucket rounds up to 264, exceeding the limit.
        self.assertEqual(prefill.bs, [256])

    def test_pp_proxy_output_is_trimmed_to_raw_prefill_tokens(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.raw_num_tokens = 3
        output = PPProxyTensors(
            {
                "hidden_states": torch.arange(32).view(8, 4),
                "residual": torch.arange(32, 64).view(8, 4),
            }
        )

        trimmed = runner._finalize_execute_output(output)

        self.assertIsInstance(trimmed, PPProxyTensors)
        self.assertEqual(tuple(trimmed["hidden_states"].shape), (3, 4))
        self.assertEqual(tuple(trimmed["residual"].shape), (3, 4))

    def test_static_batch_preserves_consumed_multimodal_embeddings(self):
        runner = _load_batch_runner(SimpleNamespace())
        mm_input_embeds = torch.randn(3, 8)
        forward_batch = _three_token_extend(runner, mm_input_embeds=mm_input_embeds)

        for original_mode in (None, ForwardMode.IDLE, ForwardMode.DECODE):
            with self.subTest(original_mode=original_mode):
                forward_batch._original_forward_mode = original_mode
                static_batch, _ = runner.load_batch(forward_batch)
                self.assertIs(static_batch.mm_input_embeds, mm_input_embeds)
                self.assertIs(static_batch._original_forward_mode, original_mode)

    def test_breakable_static_batch_carries_the_input_logprob_request(self):
        """A Breakable replay runs the logits processor on the static batch,
        which must ask it for what the raw batch asks."""
        runner = _load_batch_runner(
            BreakableCudaGraphBackend.__new__(BreakableCudaGraphBackend)
        )
        selectors = [object()]
        forward_batch = _three_token_extend(
            runner,
            return_logprob=True,
            extend_logprob_start_lens_cpu=[1],
            top_logprobs_nums=[5],
            input_candidate_selectors=selectors,
            token_ids_logprobs=[[7]],
        )

        static_batch, _ = runner.load_batch(forward_batch)

        self.assertTrue(static_batch.return_logprob)
        self.assertEqual(static_batch.extend_prefix_lens_cpu, [5])
        self.assertEqual(static_batch.extend_logprob_start_lens_cpu, [1])
        self.assertEqual(static_batch.top_logprobs_nums, [5])
        self.assertIs(static_batch.input_candidate_selectors, selectors)
        self.assertEqual(static_batch.token_ids_logprobs, [[7]])

    @staticmethod
    def _state_batch(state):
        batch = SimpleNamespace(
            mha_one_shot=state.mha_one_shot,
            mha_return_lse=state.mha_return_lse,
            attn_attend_prefix_cache=state.attn_attend_prefix_cache,
        )
        batch.set_attn_attend_prefix_cache = lambda value: setattr(
            batch, "attn_attend_prefix_cache", value
        )
        return batch

    def test_breakable_static_batch_starts_each_replay_in_the_default_attention_state(
        self,
    ):
        """Replay skips the restore for graphs whose breaks all saw the default
        attention state. That holds because load_batch builds every static batch
        in it, even from a serving batch an eager forward left fields set on."""
        runner = _load_batch_runner(SimpleNamespace())
        runner._is_breakable_backend = True
        forward_batch = _three_token_extend(runner)
        PrefillAttentionState(
            mha_one_shot=True, mha_return_lse=True, attn_attend_prefix_cache=True
        ).apply(forward_batch)

        static_batch, _ = runner.load_batch(forward_batch)

        self.assertEqual(
            PrefillAttentionState.of(static_batch), PrefillAttentionState()
        )

    def test_breakable_capture_keeps_only_graphs_that_restore_state(self):
        """Each graph keeps the states its own breaks saw, in order; a graph
        whose breaks all saw the default state is left out, so it replays
        without the restore."""
        layer = object()
        mha = PrefillAttentionState(
            mha_one_shot=True, mha_return_lse=False, attn_attend_prefix_cache=False
        )
        states_by_size = {
            8: [mha, PrefillAttentionState()],
            16: [PrefillAttentionState(), PrefillAttentionState()],
        }
        captured = {}
        for size, states in states_by_size.items():
            # A breakable capture notes each break it registers, once.
            with record_prefill_attention_breaks() as breaks:
                for state in states:
                    note_prefill_attention_break(layer, self._state_batch(state))
            captured[ShapeKey(size=size)] = breaks

        restoring = restoring_prefill_attention_breaks(captured)

        self.assertEqual(
            {key.size: breaks.states for key, breaks in restoring.items()},
            {8: {layer: states_by_size[8]}},
        )
        self.assertEqual(captured_mha_companion_layers(captured, [None]), [])

    def test_breakable_capture_detects_the_mha_companion(self):
        """A captured MHA companion break, in any graph, marks the capture; a
        companion layer that no graph broke at does not."""
        mla_layer, mha_layer, unused_layer = object(), object(), object()
        mla, mha = PrefillAttentionState(), PrefillAttentionState(mha_one_shot=True)
        default_only = {
            ShapeKey(size=8): PrefillAttentionBreaks(states={mla_layer: [mla]}),
        }
        self.assertEqual(restoring_prefill_attention_breaks(default_only), {})
        self.assertEqual(
            captured_mha_companion_layers(default_only, [None, mha_layer]), []
        )

        with_companion = {
            **default_only,
            ShapeKey(size=16): PrefillAttentionBreaks(
                states={mla_layer: [mla], mha_layer: [mha]}
            ),
        }
        self.assertEqual(
            set(restoring_prefill_attention_breaks(with_companion)),
            {ShapeKey(size=16)},
        )
        self.assertEqual(
            captured_mha_companion_layers(
                with_companion, [None, mha_layer, unused_layer]
            ),
            [mha_layer],
        )

    def test_breakable_replay_restores_only_graphs_that_need_it(self):
        """A graph that restores state replays inside the restore and gets its
        own captured state back at each break; every other graph, and every
        full-graph replay, replays without it."""
        layer = object()
        mha = PrefillAttentionState(
            mha_one_shot=True, mha_return_lse=False, attn_attend_prefix_cache=False
        )
        restoring = {ShapeKey(size=8): PrefillAttentionBreaks(states={layer: [mha]})}

        def replay(restoring, size):
            # load_batch builds a new static batch, in the default state, for
            # every replay.
            static_batch = self._state_batch(PrefillAttentionState())
            with prefill_attention_replay_scope(restoring, ShapeKey(size=size)):
                restore_prefill_attention_state(layer, static_batch)
            return PrefillAttentionState.of(static_batch)

        self.assertEqual(
            [replay(restoring, size) for size in (8, 16, 8)],
            [mha, PrefillAttentionState(), mha],
        )
        # Full graphs record no breaks, so nothing is published for them.
        self.assertEqual(replay(MappingProxyType({}), 8), PrefillAttentionState())

    def test_prefix_chunk_capacity_is_aggregate_and_can_be_overridden(self):
        graph_config = SimpleNamespace(
            prefill=SimpleNamespace(full_prefill_prefix_chunk_tokens=None, max_bs=8)
        )
        # Both leaves come from the bags; the published object is this one, so
        # the cases below still drive them by mutating it.
        override = get_context().override_server_args(
            chunked_prefill_size=16, cuda_graph_config=graph_config
        )
        override.install()
        self.addCleanup(override.restore)
        model_runner = SimpleNamespace(
            server_args=SimpleNamespace(),
            # Wider than the token table, so the table is the binding limit.
            model_config=SimpleNamespace(context_len=4096),
            req_to_token_pool=SimpleNamespace(row_width=32),
        )

        self.assertEqual(
            PrefillCudaGraphRunner._resolve_prefix_chunk_shape(model_runner, 4),
            (4, 16),
        )

        get_context().override("test", chunked_prefill_size=-1)
        self.assertEqual(
            PrefillCudaGraphRunner._resolve_prefix_chunk_shape(model_runner, 4),
            (2, 8),
        )
        get_context().override("test", chunked_prefill_size=16)

        graph_config.prefill.full_prefill_prefix_chunk_tokens = 24
        self.assertEqual(
            PrefillCudaGraphRunner._resolve_prefix_chunk_shape(model_runner, 4),
            (6, 24),
        )

        graph_config.prefill.full_prefill_prefix_chunk_tokens = 256
        self.assertEqual(
            PrefillCudaGraphRunner._resolve_prefix_chunk_shape(model_runner, 4),
            (32, 128),
        )

        # At least one token is reserved per request lane even if the requested
        # aggregate capacity is smaller than the fixed request-slot count.
        graph_config.prefill.full_prefill_prefix_chunk_tokens = 2
        self.assertEqual(
            PrefillCudaGraphRunner._resolve_prefix_chunk_shape(model_runner, 4),
            (1, 4),
        )

        # A context shorter than the token table binds instead: a draft runner
        # capped at the target's context, or a short --context-length.
        model_runner.model_config.context_len = 8
        graph_config.prefill.full_prefill_prefix_chunk_tokens = 256
        self.assertEqual(
            PrefillCudaGraphRunner._resolve_prefix_chunk_shape(model_runner, 4),
            (8, 32),
        )

        graph_config.prefill.full_prefill_prefix_chunk_tokens = 0
        with self.assertRaisesRegex(ValueError, "must be positive"):
            PrefillCudaGraphRunner._resolve_prefix_chunk_shape(model_runner, 4)

    def test_buffers_are_shared_across_token_buckets(self):
        backend = _FakeAttentionBackend()
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._capture_req_slots = 3
        runner._prefix_chunk_len = 2
        runner._prefix_chunk_capacity = 6
        runner._prefix_max_len = 8
        runner._prefix_capture_variants = (1, 2, 4)
        runner.device = torch.device("cpu")
        runner._prefill_static_buffers = {
            "extend_prefix_lens": torch.zeros(3, dtype=torch.int64),
            "req_pool_indices": torch.tensor([2, 0, 1], dtype=torch.int64),
        }
        runner._prefix_capture_batches = {}
        runner._prefix_capture_buffers = runner._create_chunked_prefix_buffers()
        runner.model_runner = SimpleNamespace(
            attn_backend=backend,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(24, dtype=torch.int32).view(3, 8)
            ),
        )

        first = SimpleNamespace()
        second = SimpleNamespace()
        first_key = ShapeKey(size=8, variant_label="chunked_prefix:4")
        second_key = ShapeKey(size=16, variant_label="chunked_prefix:4")

        with patch.object(
            runner_module,
            "create_chunked_prefix_cache_kv_indices",
            _FakeKVIndexKernel(),
        ):
            runner._prepare_chunked_prefix_capture(first, first_key, 4)
            runner._prepare_chunked_prefix_capture(second, second_key, 4)

            buffers = runner._prefix_capture_buffers
            self.assertIsNotNone(buffers)
            # Chunk starts are constant and prefilled at allocation.
            self.assertEqual(
                buffers.starts_cpu.tolist(),
                [[0, 0, 0], [2, 2, 2], [4, 4, 4], [6, 6, 6]],
            )
            self.assertEqual(first.extend_prefix_lens_cpu, [8, 8, 8])
            self.assertEqual(first.prefix_chunk_num_tokens, [6, 6, 6, 6])
            self.assertIs(first.prefix_chunk_starts, buffers.starts)
            self.assertIs(first.prefix_chunk_seq_lens, buffers.seq_lens)
            self.assertIs(first.prefix_chunk_cu_seq_lens, buffers.cu_seq_lens)
            self.assertIs(first.prefix_chunk_starts, second.prefix_chunk_starts)
            self.assertIs(first.prefix_chunk_seq_lens, second.prefix_chunk_seq_lens)
            self.assertIs(
                first.prefix_chunk_cu_seq_lens,
                second.prefix_chunk_cu_seq_lens,
            )
            # Per-chunk KV indices are views of one shared 2-D buffer; what
            # capture bakes into the graph is the address, so compare pointers.
            for kv_chunk_idx in (0, 3):
                self.assertEqual(
                    first.prefix_chunk_kv_indices[kv_chunk_idx].data_ptr(),
                    buffers.kv_indices[kv_chunk_idx].data_ptr(),
                )
                self.assertEqual(
                    first.prefix_chunk_kv_indices[kv_chunk_idx].data_ptr(),
                    second.prefix_chunk_kv_indices[kv_chunk_idx].data_ptr(),
                )

            runner._prepare_chunked_prefix_replay(
                second_key,
                SimpleNamespace(batch_size=2, extend_prefix_lens_cpu=[5, 1]),
            )

        self.assertEqual(
            second.prefix_chunk_seq_lens.tolist(),
            [[2, 1, 0], [2, 0, 0], [1, 0, 0], [0, 0, 0]],
        )
        self.assertEqual(
            second.prefix_chunk_kv_indices[0].tolist(),
            [16, 17, 0, 0, 0, 0],
        )
        self.assertEqual(
            second.prefix_chunk_kv_indices[1].tolist(),
            [18, 19, 0, 0, 0, 0],
        )
        self.assertEqual(
            second.prefix_chunk_kv_indices[2].tolist(),
            [20, 0, 0, 0, 0, 0],
        )
        self.assertEqual(second.prefix_chunk_kv_indices[3].tolist(), [0] * 6)
        self.assertEqual(
            backend.calls,
            [(first, True), (second, True), (second, False)],
        )

    def test_multimodal_batch_cannot_replay_text_only_graph(self):
        """Multimodal prefill must fall back before text-only graph replay.

        Both the DP vote and forward-time gate reject multimodal batches;
        image batches are rejected before image_token_ranges is installed.
        """
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._capture_req_slots = 4
        runner.enable_lora = False
        runner._qwen_bcg_hc_sidechannel = False
        runner._qwen_bcg_mtp_draft = False
        runner.capture_hidden_mode = CaptureHiddenMode.NULL
        runner.max_num_tokens = 4
        runner.capture_num_tokens = [4]
        runner.max_context_size = None
        runner.max_seq_len = None
        runner._capture_chunked_prefix = False

        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            input_ids=torch.zeros(4, dtype=torch.int64),
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([2, 2]),
            out_cache_loc=torch.arange(4),
            seq_lens_sum=4,
            extend_prefix_lens_cpu=[0, 0],
        )
        image = MultimodalInputs(
            mm_items=[MultimodalDataItem(modality=Modality.IMAGE, offsets=[(0, 1)])]
        )
        audio = MultimodalInputs(mm_items=[MultimodalDataItem(modality=Modality.AUDIO)])
        video = MultimodalInputs(mm_items=[MultimodalDataItem(modality=Modality.VIDEO)])
        for backend, fa4, text_only in (
            (Backend.FULL, True, False),
            (Backend.FULL, False, False),
            (Backend.BREAKABLE, True, False),
            (Backend.BREAKABLE, False, True),
            (Backend.TC_PIECEWISE, True, False),
        ):
            runner.prefill_backend_name = backend
            runner._is_full_backend = backend == Backend.FULL
            runner._fa4_prefill = fa4
            runner._text_only_bcg = text_only
            # Text -> mixed text/image -> text also checks that the fallback
            # is per batch, not a permanent disabling of captured graphs.
            for mm_inputs in (None, [None, image], [None, audio], [None, video], None):
                with self.subTest(
                    backend=backend, fa4=fa4, text_only=text_only, mm_inputs=mm_inputs
                ):
                    batch.mm_inputs = mm_inputs
                    expected = not (
                        (text_only or (backend == Backend.FULL and fa4))
                        and mm_inputs is not None
                    )
                    self.assertEqual(runner.can_run_graph(batch), expected)
                    schedule_batch = SimpleNamespace(
                        forward_mode=ForwardMode.EXTEND,
                        batch_size=lambda: 2,
                        extend_num_tokens=4,
                        input_embeds=None,
                        replace_embeds=None,
                        prefix_lens=[0, 0],
                        return_logprob=False,
                        multimodal_inputs=mm_inputs,
                        reqs=[],
                        has_bidir_reqs=False,
                    )
                    self.assertEqual(
                        _local_prefill_cuda_graph_vote(
                            local_batch=schedule_batch,
                            num_tokens=4,
                            prefill_graph_runner=runner,
                            coordinated_prefill=True,
                            breakable_prefill=backend == Backend.BREAKABLE,
                            spec_algorithm=None,
                            model_config=None,
                        ),
                        expected,
                    )

    def test_prefix_gate_only_applies_to_chunked_prefix_variant(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._capture_req_slots = 4
        runner.enable_lora = False
        runner.capture_hidden_mode = CaptureHiddenMode.NULL
        runner.max_num_tokens = 32
        runner.capture_num_tokens = [4]
        runner.max_context_size = None
        runner.max_seq_len = None
        runner.backend = SimpleNamespace()
        runner.prefill_backend_name = Backend.FULL
        runner._prefix_chunk_len = 2
        runner._prefix_capture_variants = (1, 2, 4)

        forward_batch = SimpleNamespace(
            batch_size=1,
            input_ids=torch.zeros(4, dtype=torch.int64),
            input_embeds=None,
            replace_embeds=None,
            forward_mode=SimpleNamespace(is_target_verify=lambda: False),
            capture_hidden_mode=CaptureHiddenMode.NULL,
            global_num_tokens_cpu=None,
            dp_prefill_cuda_graph_max_prefix_len=0,
            contains_mm_inputs=lambda: False,
            return_logprob=False,
            extend_prefix_lens_cpu=[8],
            bidir_blocks=None,
        )

        # Prefix hits in BCG/TC-piecewise and ordinary non-MLA FullCG use the
        # normal graph topology and must retain their existing eligibility.
        runner._capture_chunked_prefix = False
        for is_full_backend in (False, True):
            with self.subTest(is_full_backend=is_full_backend):
                runner._is_full_backend = is_full_backend
                self.assertTrue(runner.can_run_graph(forward_batch))

        # The dedicated chunked-prefix topology has a fixed captured capacity.
        runner._is_full_backend = True
        runner._capture_chunked_prefix = True
        self.assertTrue(runner.can_run_graph(forward_batch))
        self.assertEqual(
            runner._shape_key(4, forward_batch).variant_label,
            "chunked_prefix:4",
        )
        forward_batch.batch_size = 2
        # Capacity is per request, not a sum: three real chunks round up to the
        # four-chunk graph even though the aggregate prefix has eight tokens.
        forward_batch.extend_prefix_lens_cpu = [5, 3]
        self.assertTrue(runner.can_run_graph(forward_batch))
        self.assertEqual(
            runner._shape_key(4, forward_batch).variant_label,
            "chunked_prefix:4",
        )
        forward_batch.extend_prefix_lens_cpu = [9, 1]
        self.assertFalse(runner.can_run_graph(forward_batch))

    def test_bidir_blocks_force_eager_prefill_and_dp_vote(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._capture_req_slots = 4
        runner.enable_lora = False
        runner.capture_hidden_mode = CaptureHiddenMode.NULL
        runner.max_num_tokens = 32
        runner.capture_num_tokens = [4]
        runner.max_context_size = None
        runner.max_seq_len = None
        runner.backend = SimpleNamespace()
        runner.prefill_backend_name = Backend.BREAKABLE
        runner._is_full_backend = False
        runner._fa4_prefill = False
        runner._qwen_bcg_hc_sidechannel = False
        runner._qwen_bcg_mtp_draft = False
        runner._capture_chunked_prefix = False

        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.zeros(4, dtype=torch.int64),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([4]),
            out_cache_loc=torch.arange(4),
            seq_lens_sum=4,
            extend_prefix_lens_cpu=[0],
            bidir_blocks=[(2, 4)],
        )
        self.assertFalse(runner.can_run_graph(batch))
        batch.bidir_blocks = None
        self.assertTrue(runner.can_run_graph(batch))

        schedule_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=lambda: 1,
            extend_num_tokens=4,
            input_embeds=None,
            replace_embeds=None,
            prefix_lens=[0],
            return_logprob=False,
            multimodal_inputs=None,
            reqs=[SimpleNamespace(bidir_prefix_len=2)],
            has_bidir_reqs=True,
            decoding_reqs=None,
        )
        self.assertFalse(
            _local_prefill_cuda_graph_vote(
                local_batch=schedule_batch,
                num_tokens=4,
                prefill_graph_runner=runner,
                coordinated_prefill=True,
                breakable_prefill=True,
                spec_algorithm=None,
                model_config=None,
            )
        )
        schedule_batch.reqs = [SimpleNamespace(bidir_prefix_len=-1)]
        schedule_batch.has_bidir_reqs = False
        self.assertTrue(
            _local_prefill_cuda_graph_vote(
                local_batch=schedule_batch,
                num_tokens=4,
                prefill_graph_runner=runner,
                coordinated_prefill=True,
                breakable_prefill=True,
                spec_algorithm=None,
                model_config=None,
            )
        )


class TestExtendForwardKwargs(CustomTestCase):
    def test_input_embeds_take_the_model_dtype(self):
        """A fixed bfloat16 would reach the layers of a model that runs another dtype."""
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                runner = ModelRunner.__new__(ModelRunner)
                runner.support_pp = False
                runner.is_generation = True
                runner.dtype = dtype
                batch = ForwardBatch(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=1,
                    input_ids=torch.arange(2),
                    input_embeds=torch.zeros(2, 8, dtype=torch.float32),
                    req_pool_indices=torch.tensor([0]),
                    seq_lens=torch.tensor([2]),
                    out_cache_loc=torch.arange(2),
                    seq_lens_sum=2,
                )

                kwargs = runner._extend_forward_kwargs(batch, pp_proxy_tensors=None)

                self.assertEqual(kwargs["input_embeds"].dtype, dtype)


class TestPrefillCudaGraphRunnerLayerLoads(CustomTestCase):
    @staticmethod
    def _runner(counter, is_full_backend=True, layer_split=False):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._is_full_backend = is_full_backend
        pool = (
            runner_module.LayerSplitDSATokenToKVPool.__new__(
                runner_module.LayerSplitDSATokenToKVPool
            )
            if layer_split
            else SimpleNamespace()
        )
        pool.layer_transfer_counter = counter
        runner.model_runner = SimpleNamespace(
            token_to_kv_pool=pool,
            model=torch.nn.Module(),
        )
        return runner

    def test_replay_waits_for_every_layer_of_an_inflight_load(self):
        """Replay skips per-layer waits, so it must not start while the batch's
        layer-wise load is still writing its last layer."""
        counter = LayerWiseLoadCounter(num_layers=3)
        counter.set_consumer(counter.update_producer())
        counter.complete(0, 0)
        counter.complete(0, 1)
        waiter = threading.Thread(
            target=self._runner(counter)._wait_for_layer_loads,
            daemon=True,
        )
        waiter.start()
        waiter.join(timeout=0.2)
        self.assertTrue(waiter.is_alive())

        counter.complete(0, 2)
        waiter.join(timeout=5)
        self.assertFalse(waiter.is_alive())

    def test_breakable_replay_keeps_per_layer_load_overlap(self):
        counter = LayerWiseLoadCounter(num_layers=3)
        counter.set_consumer(counter.update_producer())
        waiter = threading.Thread(
            target=self._runner(counter, is_full_backend=False)._wait_for_layer_loads,
            daemon=True,
        )
        waiter.start()
        waiter.join(timeout=5)
        self.assertFalse(waiter.is_alive())

    def test_layer_split_breakable_replay_uses_counter_registered_after_capture(self):
        runner = self._runner(None, is_full_backend=False, layer_split=True)
        runner._wait_for_layer_loads()
        counter = LayerWiseLoadCounter(num_layers=3)
        counter.set_consumer(counter.update_producer())
        runner.model_runner.token_to_kv_pool.layer_transfer_counter = counter
        replayed = threading.Event()

        def replay():
            runner._wait_for_layer_loads()
            replayed.set()

        waiter = threading.Thread(target=replay, daemon=True)
        waiter.start()
        for layer in range(2):
            counter.complete(0, layer)
        self.assertFalse(replayed.wait(timeout=0.2))
        counter.complete(0, 2)
        waiter.join(timeout=5)
        self.assertFalse(waiter.is_alive())
        self.assertTrue(replayed.is_set())

    def test_breakable_replay_of_an_external_body_waits_for_every_layer(self):
        counter = LayerWiseLoadCounter(num_layers=3)
        counter.set_consumer(counter.update_producer())
        runner = self._runner(counter, is_full_backend=False)
        runner_module.set_external_prefill_body(runner.model_runner.model, object())
        waiter = threading.Thread(target=runner._wait_for_layer_loads, daemon=True)
        waiter.start()
        waiter.join(timeout=0.2)
        self.assertTrue(waiter.is_alive())
        for layer in range(3):
            counter.complete(0, layer)
        waiter.join(timeout=5)
        self.assertFalse(waiter.is_alive())


class _FakeMropeSlot(_FakeGraphSlot):
    def slice_for(self, _batch_size, num_tokens):
        return self.buffer[:, :num_tokens]


class _FakeMISBatchRegistry(_FakeBatchRegistry):
    def __init__(self, max_tokens: int):
        self.slots = {
            "input_ids": _FakeGraphSlot(torch.zeros(max_tokens, dtype=torch.int64)),
            "positions": _FakeGraphSlot(torch.zeros(max_tokens, dtype=torch.int64)),
            "out_cache_loc": _FakeGraphSlot(torch.zeros(max_tokens, dtype=torch.int64)),
            "mrope_positions": _FakeMropeSlot(
                torch.zeros((3, max_tokens), dtype=torch.int64)
            ),
        }

    def fill_from(self, forward_batch, *, raw_num_tokens, padded_num_tokens, **_kwargs):
        self.slots["input_ids"].buffer[:raw_num_tokens].copy_(forward_batch.input_ids)
        self.slots["positions"].buffer[:raw_num_tokens].copy_(forward_batch.positions)
        self.slots["positions"].buffer[raw_num_tokens:padded_num_tokens].zero_()
        self.slots["out_cache_loc"].buffer[:raw_num_tokens].copy_(
            forward_batch.out_cache_loc
        )
        if forward_batch.mrope_positions is not None:
            self.slots["mrope_positions"].buffer[:, :raw_num_tokens].copy_(
                forward_batch.mrope_positions
            )
            self.slots["mrope_positions"].buffer[
                :, raw_num_tokens:padded_num_tokens
            ].zero_()


class TestPrefillCudaGraphRunnerMISAndReadout(CustomTestCase):
    @staticmethod
    def _make_load_batch_runner(
        *,
        prefill_backend: Backend = Backend.BREAKABLE,
        capture_return_pooled_hidden_states: bool = False,
    ):
        runner = _load_batch_runner(SimpleNamespace())
        runner.capture_num_tokens = [8]
        runner.prefill_backend_name = prefill_backend
        runner.buffer_registry = _FakeMISBatchRegistry(max_tokens=8)
        runner_ids = runner.model_runner.runner_ids
        runner._is_full_backend = prefill_backend == Backend.FULL
        runner.capture_return_pooled_hidden_states = capture_return_pooled_hidden_states
        return runner, runner_ids

    def test_load_batch_syncs_mis_positions_and_preserves_padded_tail_zeros(self):
        runner, runner_ids = self._make_load_batch_runner()
        fb = _make_mis_forward_batch(
            runner_ids=runner_ids, num_tokens=5, with_mrope=True
        )
        rewritten = torch.tensor([0, 1, 1, 2, 1], dtype=torch.int64)
        rewritten_mrope = rewritten.unsqueeze(0).repeat(3, 1)

        def fake_prepare(metadata_fb, _static_fb, _shape_key):
            # Mirror FlashInfer rewriting only positions while leaving 3D M-RoPE
            # offsets at their packed values.
            metadata_fb.positions.copy_(rewritten)
            return None

        runner._prepare_forward_metadata_for_replay = fake_prepare
        static_fb, _ = runner.load_batch(fb)

        torch.testing.assert_close(static_fb.positions[:5], rewritten, rtol=0, atol=0)
        torch.testing.assert_close(
            static_fb.positions[5:], torch.zeros(3, dtype=torch.int64), rtol=0, atol=0
        )
        torch.testing.assert_close(
            static_fb.mrope_positions[:, :5], rewritten_mrope, rtol=0, atol=0
        )
        torch.testing.assert_close(
            static_fb.mrope_positions[:, 5:],
            torch.zeros((3, 3), dtype=torch.int64),
            rtol=0,
            atol=0,
        )
        self.assertIs(static_fb.token_indices_to_pool, fb.token_indices_to_pool)
        self.assertIs(static_fb.decision_layouts, fb.decision_layouts)

    def test_load_batch_preserves_return_pooled_hidden_states_for_eager_tail(self):
        for backend, requested, expected in (
            (Backend.BREAKABLE, False, False),
            (Backend.BREAKABLE, True, True),
            (Backend.TC_PIECEWISE, False, True),
        ):
            with self.subTest(backend=backend, requested=requested):
                runner, runner_ids = self._make_load_batch_runner(
                    prefill_backend=backend,
                    capture_return_pooled_hidden_states=True,
                )
                fb = _make_mis_forward_batch(
                    runner_ids=runner_ids,
                    num_tokens=5,
                    with_mrope=False,
                    return_pooled_hidden_states=requested,
                )
                static_fb, _ = runner.load_batch(fb)
                self.assertEqual(static_fb.return_pooled_hidden_states, expected)

    def test_has_custom_prefill_readout_helpers(self):
        self.assertFalse(has_custom_prefill_readout(SimpleNamespace()))
        self.assertFalse(
            has_custom_prefill_readout(
                SimpleNamespace(
                    multi_item_delimiter_indices=None,
                    token_indices_to_pool=None,
                    decision_layouts=None,
                )
            )
        )
        for field in (
            "multi_item_delimiter_indices",
            "token_indices_to_pool",
            "decision_layouts",
        ):
            with self.subTest(fb_field=field):
                self.assertTrue(
                    has_custom_prefill_readout(SimpleNamespace(**{field: [[1]]}))
                )

        self.assertFalse(has_custom_prefill_readout_reqs(()))
        self.assertFalse(
            has_custom_prefill_readout_reqs(
                [
                    SimpleNamespace(
                        multi_item_delimiter_indices=None,
                        token_indices_to_pool=None,
                        decision_layout=None,
                    )
                ]
            )
        )
        for field in (
            "multi_item_delimiter_indices",
            "token_indices_to_pool",
            "decision_layout",
        ):
            with self.subTest(req_field=field):
                self.assertTrue(
                    has_custom_prefill_readout_reqs([SimpleNamespace(**{field: [1]})])
                )

    def test_custom_prefill_readout_gate_and_dp_vote(self):
        cases = (
            ("multi_item_delimiter_indices", "multi_item_delimiter_indices", [2, 4]),
            ("token_indices_to_pool", "token_indices_to_pool", [1, 3]),
            ("decision_layouts", "decision_layout", [1, 2]),
        )
        for fb_field, req_field, value in cases:
            for backend in (Backend.BREAKABLE, Backend.TC_PIECEWISE):
                with self.subTest(field=fb_field, backend=backend):
                    runner = _load_batch_runner(SimpleNamespace())
                    runner._is_full_backend = False
                    runner.enable_lora = False
                    runner._capture_chunked_prefix = False
                    runner._captured_attn_metadata_max_bs = None
                    runner._qwen_bcg_hc_sidechannel = False
                    runner._qwen_bcg_mtp_draft = False
                    runner.prefill_backend_name = backend
                    runner.has_mha_companion_layers = False
                    runner.prefer_eager_mixed_prefill = False
                    runner._backend_vote_prefill_cuda_graph = None
                    runner.capture_hidden_mode = CaptureHiddenMode.NULL
                    runner.capture_num_tokens = [4]
                    runner.max_context_size = None
                    runner.max_seq_len = None
                    runner.max_num_tokens = 4

                    fb = SimpleNamespace(
                        batch_size=1,
                        input_ids=torch.zeros(4, dtype=torch.int64),
                        input_embeds=None,
                        replace_embeds=None,
                        extend_prefix_lens_cpu=[0],
                        forward_mode=ForwardMode.EXTEND,
                        capture_hidden_mode=CaptureHiddenMode.NULL,
                        return_logprob=False,
                        global_num_tokens_cpu=None,
                        contains_mm_inputs=lambda: False,
                        bidir_blocks=None,
                        **{fb_field: [value]},
                    )
                    req = SimpleNamespace(**{req_field: value})
                    schedule_batch = SimpleNamespace(
                        forward_mode=ForwardMode.EXTEND,
                        batch_size=lambda: 1,
                        extend_num_tokens=4,
                        input_embeds=None,
                        replace_embeds=None,
                        prefix_lens=[0],
                        return_logprob=False,
                        is_prefill_only=True,
                        multimodal_inputs=None,
                        reqs=[req],
                        has_bidir_reqs=False,
                    )
                    expected = backend == Backend.BREAKABLE
                    self.assertEqual(runner.can_run_graph(fb), expected)
                    expected_vote = expected and req_field != "token_indices_to_pool"
                    self.assertEqual(
                        _local_prefill_cuda_graph_vote(
                            local_batch=schedule_batch,
                            num_tokens=4,
                            prefill_graph_runner=runner,
                            coordinated_prefill=True,
                            breakable_prefill=expected,
                            spec_algorithm=None,
                            model_config=None,
                        ),
                        expected_vote,
                    )

    def test_eager_tail_backends_skip_custom_readout_checks(self):
        class _FailIfIteratedReqs:
            def __iter__(self):
                raise AssertionError(
                    "Eager-tail DP vote must not walk local_batch.reqs"
                )

        for backend in (Backend.BREAKABLE, Backend.FULL):
            with self.subTest(backend=backend):
                runner = _load_batch_runner(SimpleNamespace())
                runner._is_full_backend = backend == Backend.FULL
                runner._fa4_prefill = False
                runner._capture_req_slots = 4
                runner.enable_lora = False
                runner._capture_chunked_prefix = False
                runner._captured_attn_metadata_max_bs = None
                runner._qwen_bcg_hc_sidechannel = False
                runner._qwen_bcg_mtp_draft = False
                runner.prefill_backend_name = backend
                runner.has_mha_companion_layers = False
                runner.prefer_eager_mixed_prefill = False
                runner._backend_vote_prefill_cuda_graph = None
                runner._backend_can_run_prefill_cuda_graph = None
                runner.capture_hidden_mode = CaptureHiddenMode.NULL
                runner.capture_num_tokens = [4]
                runner.max_context_size = None
                runner.max_seq_len = None
                runner.max_num_tokens = 4

                fb = SimpleNamespace(
                    batch_size=1,
                    input_ids=torch.zeros(4, dtype=torch.int64),
                    input_embeds=None,
                    replace_embeds=None,
                    extend_prefix_lens_cpu=[0],
                    forward_mode=ForwardMode.EXTEND,
                    capture_hidden_mode=CaptureHiddenMode.NULL,
                    return_logprob=False,
                    global_num_tokens_cpu=None,
                    contains_mm_inputs=lambda: False,
                    bidir_blocks=None,
                    multi_item_delimiter_indices=[[2, 4]],
                )
                schedule_batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=lambda: 1,
                    extend_num_tokens=4,
                    input_embeds=None,
                    replace_embeds=None,
                    prefix_lens=[0],
                    return_logprob=False,
                    multimodal_inputs=None,
                    reqs=_FailIfIteratedReqs(),
                    has_bidir_reqs=False,
                )
                with (
                    patch(
                        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner"
                        ".has_custom_prefill_readout",
                        side_effect=AssertionError(
                            "Eager-tail can_run_graph must skip has_custom_prefill_readout"
                        ),
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_components.dp_attn"
                        ".has_custom_prefill_readout_reqs",
                        side_effect=AssertionError(
                            "Eager-tail DP vote must skip has_custom_prefill_readout_reqs"
                        ),
                    ),
                ):
                    self.assertTrue(runner.can_run_graph(fb))
                    self.assertTrue(
                        _local_prefill_cuda_graph_vote(
                            local_batch=schedule_batch,
                            num_tokens=4,
                            prefill_graph_runner=runner,
                            coordinated_prefill=True,
                            breakable_prefill=(backend == Backend.BREAKABLE),
                            spec_algorithm=None,
                            model_config=None,
                        )
                    )


def _make_mis_forward_batch(
    *,
    runner_ids,
    num_tokens: int = 5,
    with_mrope: bool = True,
    return_pooled_hidden_states: bool = False,
):
    delims = [torch.tensor([2, 4], dtype=torch.int64)]
    token_indices = [torch.tensor([1, 3], dtype=torch.int64)]
    decision_layouts = [[1, 2]]
    fb = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        input_ids=torch.arange(num_tokens, dtype=torch.int64),
        req_pool_indices=torch.zeros(1, dtype=torch.int64),
        seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
        out_cache_loc=torch.arange(num_tokens, dtype=torch.int64),
        seq_lens_sum=num_tokens,
        positions=torch.arange(num_tokens, dtype=torch.int64),
        mrope_positions=(
            torch.arange(num_tokens, dtype=torch.int64).unsqueeze(0).repeat(3, 1)
            if with_mrope
            else None
        ),
        seq_lens_cpu=torch.tensor([num_tokens], dtype=torch.int32),
        extend_seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
        extend_prefix_lens=torch.zeros(1, dtype=torch.int32),
        extend_start_loc=torch.zeros(1, dtype=torch.int32),
        extend_seq_lens_cpu=[num_tokens],
        extend_prefix_lens_cpu=[0],
        multi_item_delimiter_indices=delims,
        token_indices_to_pool=token_indices,
        decision_layouts=decision_layouts,
        return_pooled_hidden_states=return_pooled_hidden_states,
        mm_inputs=None,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        global_forward_mode=ForwardMode.EXTEND,
    )
    runner_ids.bind_own_plan(fb)
    return fb


if __name__ == "__main__":
    unittest.main()
