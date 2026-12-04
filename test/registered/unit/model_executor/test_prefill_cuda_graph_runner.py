"""CPU coverage for chunked-prefix Full prefill CUDA-graph state."""

import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch

import sglang.srt.model_executor.forward_batch_info as forward_batch_module
import sglang.srt.model_executor.model_runner_components.cuda_graph_setup as graph_setup
import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as runner_module
from sglang.srt.environ import envs
from sglang.srt.layers import qwen3_attention_mlp_pipeline as q3_pipeline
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
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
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
from sglang.srt.models import qwen35_moe_ar2_overlap as q35_ar2
from sglang.srt.multimodal.modality import Modality
from sglang.srt.prefill_overlap_plans import QWEN3, QWEN4, QWEN35
from sglang.srt.prefill_overlap_policy import (
    PrefillOverlapRequest,
    resolve_prefill_overlap_request,
)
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
    runner.has_mha_companion_layers = False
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
            capture = capture_prefill_graph(
                model_runner=model_runner,
                eager_runner=eager_runner,
            )

        self.assertIs(capture.runner, eager_runner)
        self.assertEqual(capture.memory_usage, {"prefill": 0})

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

        static_batch, _ = runner.load_batch(forward_batch)

        self.assertIs(static_batch.mm_input_embeds, mm_input_embeds)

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

    def test_fa4_multimodal_batch_cannot_replay_text_only_full_graph(self):
        """FA4 multimodal prefill must fall back before full graph replay.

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
        runner.has_mha_companion_layers = False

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
        for backend, fa4 in (
            (Backend.FULL, True),
            (Backend.FULL, False),
            (Backend.BREAKABLE, True),
            (Backend.TC_PIECEWISE, True),
        ):
            runner.prefill_backend_name = backend
            runner._is_full_backend = backend == Backend.FULL
            runner._fa4_prefill = fa4
            # Text -> mixed text/image -> text also checks that the fallback
            # is per batch, not a permanent disabling of captured graphs.
            for mm_inputs in (None, [None, image], [None, audio], [None, video], None):
                with self.subTest(backend=backend, fa4=fa4, mm_inputs=mm_inputs):
                    batch.mm_inputs = mm_inputs
                    expected = not (
                        backend == Backend.FULL and fa4 and mm_inputs is not None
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
        runner.has_mha_companion_layers = False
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
        runner.has_mha_companion_layers = False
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
    def _runner(counter, is_full_backend=True):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._is_full_backend = is_full_backend
        runner.model_runner = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(layer_transfer_counter=counter),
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


class TestPrefillOverlapRequest(CustomTestCase):
    def test_master_switch_selects_defaults_or_exact_compatible_plan(self):
        graph = SimpleNamespace(enable_tp_chunk_overlap_prefill=True)
        for architecture, tp, expected in (
            (QWEN3, 2, PrefillOverlapRequest("default", mode="parallel4")),
            (QWEN3, 4, PrefillOverlapRequest("default", mode="parallel4_tp4")),
            (
                QWEN35,
                4,
                PrefillOverlapRequest(
                    "default", ar1="parallel", ar2="parallel", allow_tp4=True
                ),
            ),
            (QWEN4, 2, PrefillOverlapRequest("default", mode="ar1-ar2")),
            (QWEN4, 4, PrefillOverlapRequest("unsupported")),
            ("OtherModel", 2, PrefillOverlapRequest("unsupported")),
        ):
            with self.subTest(architecture=architecture, tp=tp):
                self.assertEqual(
                    resolve_prefill_overlap_request(architecture, graph, tp), expected
                )
        self.assertEqual(
            resolve_prefill_overlap_request(
                QWEN3, graph, 2, plan_mode="parallel2_2"
            ).mode,
            "parallel4",
        )
        for architecture, tp, mode, field, value in (
            (QWEN3, 2, "parallel", "mode", "parallel"),
            (QWEN3, 4, "parallel2_2", "mode", "parallel2_2"),
            (QWEN35, 2, "ar1-4096", "ar1_rows", 4096),
            (QWEN35, 4, "ar2-2048", "ar2_rows", 2048),
            (QWEN4, 2, "ar1-ar2-2048", "mode", "ar1-ar2-2048"),
        ):
            with self.subTest(architecture=architecture, tp=tp):
                request = resolve_prefill_overlap_request(
                    architecture, graph, tp, plan_mode=mode
                )
                self.assertEqual(request.source, "calibrated")
                self.assertEqual(getattr(request, field), value)
                for value in (False, None):
                    disabled = SimpleNamespace(enable_tp_chunk_overlap_prefill=value)
                    self.assertEqual(
                        resolve_prefill_overlap_request(
                            architecture, disabled, tp, plan_mode=mode
                        ),
                        PrefillOverlapRequest(),
                    )
        self.assertEqual(
            resolve_prefill_overlap_request(QWEN4, graph, 2, plan_mode="off"),
            PrefillOverlapRequest("calibrated"),
        )


class TestQwen3PrefillCaptureEligibility(CustomTestCase):
    def test_tp_specific_modes_and_off_needs_no_device_query(self):
        # Exercise the public variant gate with a qualifying CPU-only context;
        # no model, stream, event, communicator, or CUDA tensor is constructed.
        class Qwen3ForCausalLM:
            pass

        class BreakableCudaGraphBackend:
            pass

        runner = SimpleNamespace(
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(
                        model_type="qwen3",
                        hidden_size=4096,
                        intermediate_size=12288,
                        num_hidden_layers=36,
                    )
                ),
                model=Qwen3ForCausalLM(),
                device="cuda",
                dtype=torch.bfloat16,
                is_draft_worker=False,
            ),
            capture_num_tokens=(8192,),
            backend=BreakableCudaGraphBackend(),
            enable_lora=False,
        )
        parallel = SimpleNamespace(
            tp_size=2,
            attn_tp_size=2,
            pp_size=1,
            attn_dp_size=1,
            attn_cp_size=1,
            attn_dcp_size=1,
            moe_ep_size=1,
            moe_dp_size=1,
            enable_cp_tp_group_sharing=False,
        )
        execution = SimpleNamespace(
            comm=SimpleNamespace(
                enable_symm_mem=False,
                enable_mscclpp=False,
                enable_torch_symm_mem=False,
                enable_quant_communications=False,
                flashinfer_allreduce_fusion_backend=None,
            ),
            graph=SimpleNamespace(debug_cuda_graph=False),
            features=SimpleNamespace(enable_mis=False),
            deterministic=SimpleNamespace(rl_on_policy_target=None),
        )
        flags = SimpleNamespace(
            sp=SimpleNamespace(enabled=False),
            moe=SimpleNamespace(tbo_enabled=False, sbo_enabled=False),
        )
        with (
            patch.object(q3_pipeline, "get_parallel", return_value=parallel),
            patch.object(q3_pipeline, "get_exec", return_value=execution),
            patch.object(q3_pipeline, "get_flags", return_value=flags),
            patch.object(q3_pipeline, "get_fused_op_backend", return_value=None),
            patch.object(
                q3_pipeline, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(
                q3_pipeline,
                "get_spec",
                return_value=SimpleNamespace(speculative_algorithm=None),
            ),
            patch.object(
                q3_pipeline,
                "attention_backends",
                return_value=("flashinfer",),
            ) as attention_backends,
            patch.object(
                torch.cuda,
                "get_device_capability",
                return_value=(12, 0),
            ) as capability,
        ):
            for tp, attn_tp, selected, variant in (
                (2, 2, "parallel", "qwen3_attn2_mlp4_parallel"),
                (4, 4, "parallel2_2", "qwen3_attn2_mlp2_parallel"),
                (4, 4, "parallel", None),
                (4, 4, "parallel4", None),
                (4, 2, "parallel2_2", None),
                (2, 4, "parallel", None),
                (2, 2, "parallel2_2", None),
                (8, 8, "parallel2_2", None),
            ):
                with self.subTest(tp=tp, attn_tp=attn_tp, mode=selected):
                    parallel.tp_size, parallel.attn_tp_size = tp, attn_tp
                    request = PrefillOverlapRequest("calibrated", mode=selected)
                    self.assertEqual(
                        q3_pipeline.capture_variant(runner, request), variant
                    )
            parallel.tp_size = parallel.attn_tp_size = 4
            capability.reset_mock()
            self.assertIsNone(
                q3_pipeline.capture_variant(runner, PrefillOverlapRequest())
            )
            capability.assert_not_called()
            request = PrefillOverlapRequest("calibrated", mode="parallel2_2")
            for dtype, expected in (
                (torch.bfloat16, "qwen3_attn2_mlp2_parallel"),
                (torch.float32, None),
            ):
                with self.subTest(dtype=dtype):
                    runner.model_runner.dtype = dtype
                    self.assertEqual(
                        q3_pipeline.capture_variant(runner, request), expected
                    )

            request = PrefillOverlapRequest("calibrated", mode="parallel4_tp4")
            runner.model_runner.dtype = torch.float16
            self.assertIsNone(q3_pipeline.capture_variant(runner, request))
            runner.model_runner.dtype = torch.bfloat16
            self.assertEqual(
                q3_pipeline.capture_variant(runner, request),
                "qwen3_attn4_mlp4_tp4_parallel",
            )
            attention_backends.return_value = ("triton",)
            self.assertIsNone(q3_pipeline.capture_variant(runner, request))
            attention_backends.return_value = ("flashinfer",)
            parallel.tp_size = parallel.attn_tp_size = 2
            self.assertIsNone(q3_pipeline.capture_variant(runner, request))
            request = PrefillOverlapRequest("default", mode="parallel4")
            runner.model_runner.dtype = torch.float16
            self.assertIsNone(q3_pipeline.capture_variant(runner, request))
            runner.model_runner.dtype = torch.bfloat16
            self.assertEqual(
                q3_pipeline.capture_variant(runner, request),
                "qwen3_attn4_mlp4_parallel",
            )


class TestQwen3AttentionMLPPipelineEligibility(CustomTestCase):
    def test_capture_variants_use_the_expected_partition(self):
        runner = SimpleNamespace(model_runner=SimpleNamespace(dtype=torch.bfloat16))
        with (
            patch.object(
                q3_pipeline, "_capture_eligible", return_value=True
            ) as eligible,
            patch.object(q3_pipeline, "get_fused_op_backend", return_value=None),
            patch.object(
                q3_pipeline, "is_batch_invariant_mode_enabled", return_value=False
            ),
        ):
            self.assertIsNone(
                q3_pipeline.capture_variant(runner, PrefillOverlapRequest())
            )
            eligible.assert_not_called()
            for value, variant, partition in (
                ("parallel", "qwen3_attn2_mlp4_parallel", (2, 4096, 2048)),
                ("parallel4", "qwen3_attn4_mlp4_parallel", (2, 2048, 2048)),
                ("parallel2_2", "qwen3_attn2_mlp2_parallel", (4, 4096, 4096)),
                ("parallel4_tp4", "qwen3_attn4_mlp4_tp4_parallel", (4, 2048, 2048)),
            ):
                request = PrefillOverlapRequest("calibrated", mode=value)
                self.assertEqual(q3_pipeline.capture_variant(runner, request), variant)
                self.assertEqual(q3_pipeline._CAPTURE_VARIANTS[variant], partition)

    def test_whole_attention_and_mlp_shapes_all_require_native_nccl(self):
        whole = torch.empty((8192, 4096), dtype=torch.float16, device="meta")
        for routes, expected in (
            ((None, None, None), True),
            (("ca", None, None), False),
            ((None, "pcie_ipc", None), False),
            ((None, None, "ca"), False),
        ):
            with self.subTest(routes=routes):
                resolver = Mock(side_effect=routes)
                group = SimpleNamespace(
                    get_available_pynccl_comm=lambda: SimpleNamespace(disabled=False),
                    _resolve_outplace_all_reduce_method=resolver,
                )
                self.assertEqual(
                    q3_pipeline._native_routes(group, whole, 2, 4096, 2048), expected
                )
                if expected:
                    self.assertEqual(
                        [call.args[0].shape[0] for call in resolver.call_args_list],
                        [8192, 4096, 2048],
                    )
        group.get_available_pynccl_comm = lambda: SimpleNamespace(disabled=True)
        resolver.reset_mock()
        self.assertFalse(q3_pipeline._native_routes(group, whole, 2, 4096, 2048))
        resolver.assert_not_called()

    def test_tp4_requires_validated_nccl_version_and_both_message_sizes(self):
        whole = torch.empty((8192, 4096), dtype=torch.float16, device="meta")

        def resolve(tensor):
            return "ca" if tensor.shape[0] == custom_rows else None

        comm = SimpleNamespace(disabled=False, nccl_version=22809)
        group = SimpleNamespace(
            get_available_pynccl_comm=lambda: comm,
            _resolve_outplace_all_reduce_method=resolve,
        )
        for chunk_rows in (4096, 2048):
            for version, custom_rows, expected in (
                (22809, None, True),
                (22809, 8192, False),
                (22809, chunk_rows, False),
                (23007, None, False),
            ):
                with self.subTest(
                    chunk_rows=chunk_rows, version=version, custom_rows=custom_rows
                ):
                    comm.nccl_version = version
                    self.assertEqual(
                        q3_pipeline._native_routes(
                            group, whole, 4, chunk_rows, chunk_rows
                        ),
                        expected,
                    )


class TestQwenPrefillCaptureConsensus(CustomTestCase):
    def test_multinode_skips_overlap_plan_and_rank_votes(self):
        for model_type in ("Qwen3ForCausalLM", "Qwen3_5MoeForConditionalGeneration"):
            group = Mock()
            runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
            runner.model_runner = SimpleNamespace(model=type(model_type, (), {})())
            runner._prefill_tp_candidates = ()
            runner._resolve_overlap_plan = Mock()
            with (
                self.subTest(model_type=model_type),
                patch.object(
                    runner_module,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        tp_group=group, tp_size=4, tp_rank=0, nnodes=2
                    ),
                ),
                patch.object(
                    runner_module,
                    "get_exec",
                    return_value=SimpleNamespace(
                        graph=SimpleNamespace(enable_tp_chunk_overlap_prefill=True)
                    ),
                ),
            ):
                runner._select_tp_prefill_overlap()
                self.assertEqual(runner._prefill_tp_candidates, ())
                runner._resolve_overlap_plan.assert_not_called()
                group.all_gather_object.assert_not_called()

    def test_variant_disagreement_rejects_both_ranks(self):
        variants = [None, "qwen3_attn4_mlp4_parallel"]
        votes = [(((), ()), None), (((variants[1],), ()), None)]
        group = SimpleNamespace(
            world_size=2,
            all_gather_object=Mock(return_value=votes),
        )
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.model_runner = SimpleNamespace(model=type("Qwen3ForCausalLM", (), {})())
        runner._prefill_tp_candidates = ()
        runner._resolve_overlap_plan = Mock(
            return_value=PrefillOverlapRequest("default", mode="parallel4")
        )
        with (
            patch.object(
                runner_module,
                "get_parallel",
                return_value=SimpleNamespace(
                    tp_group=group, tp_size=2, tp_rank=1, nnodes=1
                ),
            ),
            patch.object(
                runner_module,
                "get_exec",
                return_value=SimpleNamespace(
                    graph=SimpleNamespace(enable_tp_chunk_overlap_prefill=True)
                ),
            ),
            patch.object(
                runner_module, "qwen3_pipeline_capture_variant", side_effect=variants
            ),
        ):
            for _ in variants:
                runner._select_tp_prefill_overlap()
                self.assertEqual(runner._prefill_tp_candidates, ())
        self.assertEqual(
            group.all_gather_object.call_args_list, [call(v) for v in votes]
        )

    def test_graph_persistence_and_dedup_keep_the_ordinary_graph(self):
        group = Mock()
        group.all_gather_object.return_value = [(((), ()), None)] * 2
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.model_runner = SimpleNamespace(model=type("Qwen3ForCausalLM", (), {})())
        runner._prefill_tp_candidates = ()
        runner._resolve_overlap_plan = Mock(
            return_value=PrefillOverlapRequest("default", mode="parallel4")
        )
        for persistent, dedup in ((True, False), (False, True)):
            with (
                self.subTest(persistent=persistent, dedup=dedup),
                patch.object(
                    runner_module,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        tp_group=group, tp_size=2, tp_rank=1, nnodes=1
                    ),
                ),
                patch.object(
                    runner_module,
                    "get_exec",
                    return_value=SimpleNamespace(
                        graph=SimpleNamespace(enable_tp_chunk_overlap_prefill=True)
                    ),
                ),
                patch.object(
                    runner_module,
                    "get_foundry_adapter",
                    return_value=SimpleNamespace(enabled=persistent),
                ),
                patch.object(
                    runner_module,
                    "qwen3_pipeline_capture_variant",
                    return_value="qwen3_attn4_mlp4_parallel",
                ),
                envs.SGLANG_ENABLE_CUDA_GRAPH_DEDUP.override(dedup),
            ):
                runner._select_tp_prefill_overlap()
                self.assertEqual(runner._prefill_tp_candidates, ())
                group.all_gather_object.assert_called_with((((), ()), None))

    def test_boundary_disagreement_skips_before_extra_forward(self):
        for peer_routes in ((None, "pcie_ipc"), ("pynccl", "pcie_ipc")):
            for route in peer_routes:
                self._assert_capture_disagreement(peer_routes, route)

    def test_partition_disagreement_skips_before_extra_forward(self):
        for peer_rows in (
            ((2048, 2048), (4096, 2048)),
            ((4096, 2048), (4096, 4096)),
        ):
            for chunk_rows in peer_rows:
                self._assert_capture_disagreement(
                    ("pynccl", "pynccl"),
                    "pynccl",
                    peer_rows=peer_rows,
                    chunk_rows=chunk_rows,
                )

    def _assert_capture_disagreement(
        self, peer_routes, route, *, peer_rows=None, chunk_rows=(2048, 2048)
    ):
        if peer_rows is None:
            peer_rows = ((2048, 2048),) * len(peer_routes)
        local_overlap = (
            SimpleNamespace(
                communication_backend=route,
                attention_rows=chunk_rows[0],
                piece_tokens=chunk_rows[1],
            )
            if route is not None
            else None
        )
        local_choice = (route, chunk_rows) if local_overlap is not None else None
        route_votes = [
            ((peer, sizes) if peer is not None else None, None)
            for peer, sizes in zip(peer_routes, peer_rows, strict=True)
        ]
        group = SimpleNamespace(
            world_size=2,
            all_gather_object=Mock(side_effect=[[(True, None)] * 2, route_votes]),
        )
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.capture_prepare = lambda size: (
            SimpleNamespace(lora_ids=None),
            SimpleNamespace(),
        )
        runner.model_runner = SimpleNamespace(model=SimpleNamespace())
        runner.enable_cp_bcg_capture = False
        with (
            patch.object(
                runner_module,
                "get_parallel",
                return_value=SimpleNamespace(tp_group=group),
            ),
            patch.object(
                runner_module,
                "make_qwen3_pipeline",
                return_value=local_overlap,
            ),
        ):
            self.assertFalse(
                runner.capture_one_shape(
                    8192, attention_variant="qwen3_attn4_mlp4_parallel"
                )
            )
        self.assertEqual(
            group.all_gather_object.call_args_list,
            [call((True, None)), call((local_choice, None))],
        )

    def test_optional_setup_failure_is_shared_before_extra_forward(self):
        local_overlap = SimpleNamespace(
            communication_backend="pynccl", attention_rows=2048, piece_tokens=2048
        )
        for error, expected_vote in (
            (torch.OutOfMemoryError("no memory"), (None, None)),
            (RuntimeError("broken route"), (None, "RuntimeError: broken route")),
        ):
            for failed_rank in (0, 1):
                with self.subTest(error=type(error), failed_rank=failed_rank):
                    group = Mock()
                    ready_vote = (("pynccl", (2048, 2048)), None)
                    votes = [ready_vote, ready_vote]
                    votes[failed_rank] = expected_vote
                    for rank in (0, 1):
                        group.all_gather_object.side_effect = [
                            [(True, None)] * 2,
                            votes,
                        ]
                        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
                        runner.capture_prepare = Mock(
                            return_value=(SimpleNamespace(lora_ids=None), Mock())
                        )
                        runner.model_runner = SimpleNamespace(model=SimpleNamespace())
                        runner.enable_cp_bcg_capture = False
                        runner.backend = Mock()
                        with (
                            patch.object(
                                runner_module,
                                "get_parallel",
                                return_value=SimpleNamespace(tp_group=group),
                            ),
                            patch.object(
                                runner_module,
                                "make_qwen3_pipeline",
                                side_effect=error if rank == failed_rank else None,
                                return_value=local_overlap,
                            ),
                        ):
                            kwargs = {"attention_variant": "qwen3_attn4_mlp4_parallel"}
                            if expected_vote[1] is None:
                                self.assertFalse(
                                    runner.capture_one_shape(8192, **kwargs)
                                )
                            else:
                                with self.assertRaisesRegex(
                                    RuntimeError, "broken route"
                                ):
                                    runner.capture_one_shape(8192, **kwargs)
                        runner.backend.capture_one.assert_not_called()
                        group.all_gather_object.assert_called_with(votes[rank])

    def test_optional_batch_oom_skips_pipeline_construction_on_all_ranks(self):
        votes = [(True, None), (None, None)]
        for rank in (0, 1):
            group = Mock()
            group.all_gather_object.return_value = votes
            runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
            runner._prepare_shape_capture_batch = Mock(
                return_value=(object(), object()),
                side_effect=torch.OutOfMemoryError("no memory") if rank == 1 else None,
            )
            with (
                patch.object(
                    runner_module,
                    "get_parallel",
                    return_value=SimpleNamespace(tp_group=group),
                ),
                patch.object(runner_module, "make_qwen3_pipeline") as build,
            ):
                self.assertFalse(
                    runner.capture_one_shape(
                        8192, attention_variant="qwen3_attn4_mlp4_parallel"
                    )
                )
            group.all_gather_object.assert_called_once_with(votes[rank])
            build.assert_not_called()


class TestQwen35OverlapGraphEligibility(CustomTestCase):
    def test_capture_checks_resolved_gdn_and_moe_backends(self):
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
            TritonGDNKernel,
        )

        class GDNAttnBackend(SimpleNamespace):
            pass

        class Qwen3_5MoeForConditionalGeneration:
            pass

        class BreakableCudaGraphBackend:
            pass

        linear = GDNAttnBackend(
            state_pool=SimpleNamespace(
                mamba_cache=SimpleNamespace(
                    temporal=torch.empty(0, device="meta", dtype=torch.float32)
                )
            ),
            kernel_dispatcher=SimpleNamespace(
                extend_kernel=object.__new__(TritonGDNKernel)
            ),
            supports_prefill_graph_extend=lambda: True,
        )
        runner = SimpleNamespace(
            model_runner=SimpleNamespace(
                model=Qwen3_5MoeForConditionalGeneration(),
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(
                        model_type="qwen3_5_moe_text",
                        hidden_size=2048,
                        num_hidden_layers=40,
                    ),
                    context_len=8192,
                ),
                attn_backend=SimpleNamespace(linear_attn_backend=linear),
                device="cuda",
                dtype=torch.bfloat16,
                is_draft_worker=False,
            ),
            use_captured_attn_metadata=True,
            backend=BreakableCudaGraphBackend(),
            enable_lora=False,
            mamba_track_enabled=False,
            capture_num_tokens=(8192,),
        )
        parallel = SimpleNamespace(
            tp_size=2,
            attn_tp_size=2,
            pp_size=1,
            attn_dp_size=1,
            attn_cp_size=1,
            attn_dcp_size=1,
            moe_ep_size=1,
            moe_dp_size=1,
            enable_cp_tp_group_sharing=False,
        )
        execution = SimpleNamespace(
            comm=SimpleNamespace(
                enable_symm_mem=False,
                enable_mscclpp=False,
                enable_torch_symm_mem=False,
                enable_quant_communications=False,
                flashinfer_allreduce_fusion_backend=None,
            ),
            graph=SimpleNamespace(debug_cuda_graph=False),
            moe=SimpleNamespace(enable_paged_experts=False),
            features=SimpleNamespace(enable_mis=False),
        )
        flags = SimpleNamespace(
            sp=SimpleNamespace(enabled=False),
            moe=SimpleNamespace(tbo_enabled=False, sbo_enabled=False),
        )
        moe = SimpleNamespace(is_auto=lambda: False, is_triton=Mock(return_value=True))
        request = PrefillOverlapRequest("default", ar1="parallel", ar2="parallel")
        with (
            patch.object(q35_ar2, "get_parallel", return_value=parallel),
            patch.object(q35_ar2, "get_exec", return_value=execution),
            patch.object(q35_ar2, "get_flags", return_value=flags),
            patch.object(
                q35_ar2,
                "get_spec",
                return_value=SimpleNamespace(speculative_algorithm=None),
            ),
            patch.object(
                q35_ar2,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_none=lambda: True),
            ),
            patch.object(q35_ar2, "get_moe_runner_backend", return_value=moe),
            patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
        ):
            self.assertEqual(
                q35_ar2.capture_variants(runner, request),
                (
                    "qwen35_ar1_parallel_ar2_parallel_4096",
                    "qwen35_ar2_parallel_4096",
                    "qwen35_ar1_parallel",
                ),
            )
            triton = linear.kernel_dispatcher.extend_kernel
            linear.kernel_dispatcher.extend_kernel = object()
            self.assertEqual(q35_ar2.capture_variants(runner, request), ())
            linear.kernel_dispatcher.extend_kernel = triton
            moe.is_triton.return_value = False
            self.assertEqual(q35_ar2.capture_variants(runner, request), ())

    def test_ar1_rejects_default_cutlass_projection(self):
        from sglang.srt.layers.quantization import fp8_utils
        from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
        from sglang.srt.models.qwen35_gdn_ar1_overlap import supports_output_projection

        method = object.__new__(Fp8LinearMethod)
        method.quant_config = object.__new__(Fp8Config)
        method.quant_config.scale_fmt = None
        method.weight_block_size = [128, 128]
        method.use_marlin = method.use_mxfp8 = method.block_fp8_as_mxfp8 = False
        projection = SimpleNamespace(quant_method=method)
        backend = Mock()
        backend.is_flashinfer_cutlass.return_value = True
        with patch.object(
            fp8_utils, "get_fp8_gemm_runner_backend", return_value=backend
        ):
            method.w8a8_block_fp8_linear = (
                fp8_utils.cutlass_w8a8_block_fp8_linear_with_fallback
            )
            self.assertFalse(supports_output_projection(projection))
            method.w8a8_block_fp8_linear = (
                fp8_utils.flashinfer_gemm_w8a8_block_fp8_linear_with_fallback
            )
            self.assertTrue(supports_output_projection(projection))
            backend.is_flashinfer_cutlass.return_value = False
            self.assertFalse(supports_output_projection(projection))

    def test_off_does_not_access_model_or_device(self):
        self.assertEqual(q35_ar2.capture_variants(None, PrefillOverlapRequest()), ())

    def test_combined_capture_rejection_retains_ar2(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        combined = "qwen35_ar1_parallel_ar2_parallel_4096"
        ar2 = "qwen35_ar2_parallel_4096"
        runner._prefill_tp_variant = None
        runner._prefill_tp_candidates = (combined, ar2, "qwen35_ar1_parallel")
        runner.capture_one_shape = Mock(side_effect=(False, True))
        with patch.object(
            runner_module, "get_parallel", return_value=SimpleNamespace(tp_rank=1)
        ):
            runner._capture_tp_prefill_overlap()
        self.assertEqual(runner._prefill_tp_variant, ar2)
        self.assertEqual(
            runner.capture_one_shape.call_args_list,
            [call(8192, attention_variant=combined), call(8192, attention_variant=ar2)],
        )

    def test_ipc_requires_prepared_workspace(self):
        comm = SimpleNamespace(disabled=False, nccl_version=23007)
        resolver = Mock(return_value="pcie_ipc")
        ipc = SimpleNamespace(disabled=False, _workspace=None)
        group = SimpleNamespace(
            world_size=2,
            get_available_pynccl_comm=lambda: comm,
            pcie_ipc_comm=ipc,
            _resolve_outplace_all_reduce_method=resolver,
        )
        self.assertIsNone(q35_ar2._communication_backend(group, None, allow_tp4=False))
        resolver.assert_not_called()
        ipc._workspace = object()
        self.assertEqual(
            q35_ar2._communication_backend(group, None, allow_tp4=False), "pcie_ipc"
        )
        resolver.return_value = "ca"
        self.assertIsNone(q35_ar2._communication_backend(group, None, allow_tp4=False))

    def test_tp4_requires_qualified_nccl_and_native_route(self):
        comm = SimpleNamespace(disabled=False, nccl_version=23007)
        resolver = Mock(return_value=None)
        group = SimpleNamespace(
            world_size=4,
            get_available_pynccl_comm=lambda: comm,
            _resolve_outplace_all_reduce_method=resolver,
        )
        self.assertIsNone(q35_ar2._communication_backend(group, None, allow_tp4=False))
        resolver.assert_not_called()
        self.assertEqual(
            q35_ar2._communication_backend(group, None, allow_tp4=True), "pynccl"
        )
        resolver.return_value = "pcie_ipc"
        self.assertIsNone(q35_ar2._communication_backend(group, None, allow_tp4=True))
        resolver.return_value = None
        comm.nccl_version = 22809
        self.assertIsNone(q35_ar2._communication_backend(group, None, allow_tp4=True))

    def test_both_ar2_segments_must_use_the_whole_bf16_route(self):
        whole = torch.empty((8192, 2048), device="meta", dtype=torch.bfloat16)
        for world, backend, route, other in (
            (2, "pcie_ipc", "pcie_ipc", "ca"),
            (4, "pynccl", None, "pcie_ipc"),
        ):
            group = SimpleNamespace(world_size=world)
            for segment_route, reasons in ((route, []), (other, ["segment_route"])):
                with (
                    self.subTest(world=world, segment_route=segment_route),
                    patch.object(
                        q35_ar2, "post_experts_sum_is_one_all_reduce", return_value=True
                    ),
                    patch.object(
                        q35_ar2, "post_experts_reduction_group", return_value=group
                    ),
                    patch.object(
                        q35_ar2, "_layer_checks", return_value={"ordinary": True}
                    ),
                ):
                    group._resolve_outplace_all_reduce_method = Mock(
                        side_effect=(route, route, segment_route)
                    )
                    self.assertEqual(
                        q35_ar2.graph_rejection(
                            [None] * 40, object(), group, whole, backend, (4096, 4096)
                        ),
                        reasons,
                    )
                    views = [
                        request.args[0]
                        for request in group._resolve_outplace_all_reduce_method.call_args_list
                    ]
                    self.assertEqual(
                        [view.shape[0] for view in views], [8192, 4096, 4096]
                    )
                    self.assertEqual(
                        [view.storage_offset() for view in views], [0, 0, 4096 * 2048]
                    )

    def test_rank_disagreement_skips_extra_capture(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.capture_prepare = lambda size: (
            SimpleNamespace(lora_ids=None),
            SimpleNamespace(),
        )
        runner.model_runner = SimpleNamespace(model=SimpleNamespace())
        runner.enable_cp_bcg_capture = False
        runner._prefill_overlap_request = PrefillOverlapRequest(
            "default", ar1="parallel", ar2="parallel", allow_tp4=True
        )
        overlap = SimpleNamespace(
            communication_backend="pynccl", ar1_rows=4096, ar2_rows=(4096, 4096)
        )
        vote = (("pynccl", (4096, (4096, 4096))), None)
        group = SimpleNamespace(
            world_size=4,
            all_gather_object=Mock(
                side_effect=[
                    [(True, None)] * 4,
                    [vote] * 3 + [(("pynccl", (None, (4096, 4096))), None)],
                ]
            ),
        )
        with (
            patch.object(
                runner_module,
                "get_parallel",
                return_value=SimpleNamespace(tp_group=group),
            ),
            patch.object(
                q35_ar2, "make_capture_overlap", return_value=overlap
            ) as make_overlap,
        ):
            self.assertFalse(
                runner.capture_one_shape(
                    8192, attention_variant="qwen35_ar1_parallel_ar2_parallel_4096"
                )
            )
        self.assertEqual(
            group.all_gather_object.call_args_list, [call((True, None)), call(vote)]
        )
        self.assertTrue(make_overlap.call_args.kwargs["allow_tp4"])


class TestQwenPrefillGraphRoutes(CustomTestCase):
    def test_overlap_captures_once_after_ordinary_shapes(self):
        captures = Mock()
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.capture_num_tokens = [4096, 8192]
        runner.max_context_size = None
        runner.model_runner = SimpleNamespace(device="cuda", gpu_id=0)
        runner._capture_shape = captures.ordinary
        runner._prefill_tp_candidates = ("qwen3_attn4_mlp4_parallel",)
        runner.capture_one_shape = captures.overlap
        captures.overlap.return_value = True
        with (
            patch.object(runner_module, "get_available_gpu_memory", return_value=1),
            patch.object(
                runner_module, "get_parallel", return_value=SimpleNamespace(tp_rank=1)
            ),
        ):
            runner._capture_one_stream()
        self.assertEqual(
            captures.mock_calls,
            [
                call.ordinary(8192),
                call.ordinary(4096),
                call.overlap(8192, attention_variant="qwen3_attn4_mlp4_parallel"),
            ],
        )

    @staticmethod
    def _batch():
        return SimpleNamespace(
            batch_size=1,
            input_ids=torch.empty(8192, device="meta"),
            global_num_token_non_padded_cpu=8192,
            forward_mode=ForwardMode.EXTEND,
            logical_forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[8192],
            extend_prefix_lens_cpu=[0],
            req_pool_indices=torch.empty(1, device="meta"),
            spec_info=None,
            contains_mm_inputs=lambda: False,
            replace_embeds=None,
            input_embeds=None,
            mamba_track_mask=None,
            num_running_decode_reqs=0,
            rids=["test-prompt"],
            dp_prefill_cuda_graph_max_prefix_len=0,
        )

    def test_declined_recapture_retires_previous_overlap_graph(self):
        for variant, captured_metadata in (
            ("qwen3_attn2_mlp4_parallel", False),
            ("qwen35_ar2_parallel_4096", True),
        ):
            with self.subTest(variant=variant):
                runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
                calls = Mock()
                runner.backend = calls.backend
                runner.device_module = calls.device
                runner._qwen4_overlap = None
                runner._capture_chunked_prefix = False
                runner._prefill_tp_variant = variant
                runner._prefill_tp_candidates = (variant,)
                ordinary = ShapeKey(size=8192)
                overlap = ShapeKey(size=8192, attention_variant=variant)
                owner = object()
                runner._prefill_tp_overlaps = {overlap: owner}
                runner.attn_metadata_buffers = (
                    {ordinary: 1, overlap: 2} if captured_metadata else None
                )
                runner.capture_one_shape = Mock(return_value=False)

                def discard_shape(key):
                    self.assertIs(runner._prefill_tp_overlaps[key], owner)

                runner.backend.discard_shape.side_effect = discard_shape
                self.assertEqual(runner._shape_key(8192, self._batch()), overlap)
                runner.release_prefill_overlap()
                runner._capture_tp_prefill_overlap()
                runner.release_prefill_overlap()

                self.assertEqual(
                    calls.mock_calls,
                    [call.device.synchronize(), call.backend.discard_shape(overlap)],
                )
                runner.capture_one_shape.assert_called_once_with(
                    8192, attention_variant=variant
                )
                self.assertFalse(runner._prefill_tp_overlaps)
                self.assertEqual(
                    runner.attn_metadata_buffers,
                    {ordinary: 1} if captured_metadata else None,
                )
                self.assertEqual(runner._shape_key(8192, self._batch()), ordinary)

    def test_shape_key_uses_ordinary_graph_when_qwen3_decode_is_live(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._capture_chunked_prefix = False
        batch = self._batch()
        for variant, with_decode in (
            ("qwen3_attn2_mlp4_parallel", None),
            ("qwen35_ar2_parallel_4096", "qwen35_ar2_parallel_4096"),
        ):
            runner._prefill_tp_variant = variant
            runner._prefill_tp_overlaps = {
                ShapeKey(size=8192, attention_variant=variant): object()
            }
            for live_decode, wanted in ((0, variant), (4, with_decode)):
                with self.subTest(variant=variant, live_decode=live_decode):
                    batch.num_running_decode_reqs = live_decode
                    self.assertEqual(
                        runner._shape_key(8192, batch).attention_variant, wanted
                    )
            batch.extend_prefix_lens_cpu = [128]
            self.assertIsNone(runner._shape_key(8192, batch).attention_variant)
            batch.extend_prefix_lens_cpu = [0]
            batch.batch_size = 2
            self.assertIsNone(runner._shape_key(8192, batch).attention_variant)
            batch.batch_size = 1

    def test_route_logging_is_opt_in_and_correlates_requests(self):
        batch = self._batch()
        batch.num_running_decode_reqs = 4
        flag = forward_batch_module.envs.SGLANG_LOG_PREFILL_GRAPH_ROUTE
        with (
            flag.override(False),
            patch.object(forward_batch_module, "logger") as logger,
        ):
            ForwardBatch.log_prefill_graph_route(batch, "ordinary", 8192)
            logger.info.assert_not_called()

        with (
            flag.override(True),
            patch.object(
                forward_batch_module,
                "get_parallel",
                return_value=SimpleNamespace(tp_rank=1),
            ),
            self.assertLogs(forward_batch_module.logger, level="INFO") as logs,
        ):
            ForwardBatch.log_prefill_graph_route(batch, "ordinary", 8192)
        payload = json.loads(logs.output[0].split("PREFILL_GRAPH_ROUTE ", 1)[1])
        self.assertEqual(payload["route"], "ordinary")
        self.assertEqual(payload["bucket"], 8192)
        self.assertEqual(payload["running_decode"], 4)
        self.assertEqual(payload["tp_rank"], 1)
        self.assertEqual(payload["extend_lens"], [8192])
        self.assertEqual(
            payload["rids"],
            [forward_batch_module._stable_hash_str_to_i64("test-prompt")],
        )


if __name__ == "__main__":
    unittest.main()
