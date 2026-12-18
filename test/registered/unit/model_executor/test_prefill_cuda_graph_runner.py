"""CPU coverage for chunked-prefix Full prefill CUDA-graph state."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch

import sglang.srt.model_executor.model_runner_components.cuda_graph_setup as graph_setup
import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as runner_module
from sglang.srt.layers.cp.base import init_cp_strategy
from sglang.srt.layers.cp.bcg.interleave_bcg import InterleaveCPBCGInput
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.mm_utils import prepare_mm_inputs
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
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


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


class TestPrefillCudaGraphRunnerChunkedPrefix(CustomTestCase):
    def test_full_backend_accepts_mixed_chunks(self):
        """Full pads the token and request axes and refreshes attention
        metadata on every replay, so the mixed-chunk startup guard must not
        reject it; it used to accept Breakable only."""
        with (
            get_context().override_server_args(
                enable_mixed_chunk=True,
                cuda_graph_config=SimpleNamespace(
                    prefill=SimpleNamespace(backend=Backend.FULL)
                ),
            ),
            patch.object(
                runner_module.BaseCudaGraphRunner,
                "__init__",
                side_effect=RuntimeError("reached base initialization"),
            ),
            self.assertRaisesRegex(RuntimeError, "reached base initialization"),
        ):
            PrefillCudaGraphRunner(object())

    @patch(
        "sglang.srt.model_executor.model_runner.require_gathered_buffer",
        return_value=True,
    )
    def test_default_attn_tp_sequence_sharded_uses_runtime_predicate(
        self, mock_require_gathered_buffer
    ):
        runner = ModelRunner.__new__(ModelRunner)
        runner.server_args = object()

        self.assertTrue(runner.attn_tp_sequence_sharded(num_tokens=4))
        mock_require_gathered_buffer.assert_called_once_with()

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

    def test_capture_prepare_applies_model_runner_batch_hook(self):
        runner, prepared, captured, attention_backend = self._capture_runner(
            prefill_backend_name=Backend.BREAKABLE, capture_req_slots=1
        )

        batch, backend = runner.capture_prepare(4)

        self.assertEqual(prepared, [batch])
        self.assertEqual(captured, [batch])
        self.assertIs(backend, attention_backend)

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

    def test_trim_logits_output_preserves_customized_info(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.model_runner = SimpleNamespace(
            spec_algorithm=SimpleNamespace(is_speculative=lambda: False),
        )
        runner.raw_bs = 1
        runner._is_full_backend = True
        customized_info = {"per_request": [object()]}
        output = runner._trim_logits_output(
            LogitsProcessorOutput(
                next_token_logits=torch.zeros((4, 8)),
                customized_info=customized_info,
            )
        )

        self.assertIs(output.customized_info, customized_info)

    def test_low_free_memory_still_captures_prefill_graph(self):
        eager_runner = object()
        prefill_runner = object()
        # The capture decision reads the graph configuration and the LoRA flag
        # out of the bags.
        override = get_context().override_server_args(
            enable_lora=False,
            enable_prefill_cp=False,
            pp_size=1,
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(bs=[1], backend=Backend.BREAKABLE)
            ),
        )
        override.install()
        self.addCleanup(override.restore)
        model_runner = SimpleNamespace(
            device="cuda",
            gpu_id=0,
            is_draft_worker=False,
            # A real ModelRunner always has this attribute; the prefill gate
            # reads it rather than the process-wide LoRA config.
            lora_manager=None,
            spec_algorithm=SimpleNamespace(is_eagle=lambda: False),
            server_args=SimpleNamespace(),
            model=SimpleNamespace(),
            model_config=SimpleNamespace(context_len=8192, num_hidden_layers=1),
            layer_info=SimpleNamespace(start_layer=0, end_layer=1),
            req_to_token_pool=SimpleNamespace(size=1),
            get_cuda_graph_layers=lambda _layer_model: (
                [object()],
                [],
                [],
                [],
                [None],
            ),
        )
        language_model = SimpleNamespace(layers=[object()])

        with (
            patch.object(graph_setup, "check_cuda_graph_backend", return_value=False),
            patch.object(
                graph_setup, "resolve_language_model", return_value=language_model
            ),
            patch.object(
                graph_setup,
                "get_available_gpu_memory",
                side_effect=[3.99, 3.5],
            ),
            patch.object(
                graph_setup,
                "PrefillCudaGraphRunner",
                return_value=prefill_runner,
            ),
        ):
            capture = capture_prefill_graph(
                model_runner=model_runner,
                eager_runner=eager_runner,
            )

        self.assertIs(capture.runner, prefill_runner)

    def test_eagle_target_tc_piecewise_skips_last_mode_capture(self):
        eager_runner = object()
        # The server-side hidden-state ceiling and graph config are bag leaves.
        override = get_context().override_server_args(
            enable_return_hidden_states=True,
            return_hidden_states_mode="last",
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(backend=Backend.TC_PIECEWISE)
            ),
        )
        override.install()
        self.addCleanup(override.restore)
        model_runner = SimpleNamespace(
            is_draft_worker=False,
            spec_algorithm=SimpleNamespace(is_eagle=lambda: True),
        )

        capture = capture_prefill_graph(
            model_runner=model_runner,
            eager_runner=eager_runner,
        )

        self.assertIs(capture.runner, eager_runner)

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
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.capture_num_tokens = [4]
        runner.max_context_size = None
        runner.max_seq_len = None
        runner._capture_chunked_prefix = False
        runner.buffer_registry = _FakeBatchRegistry()
        runner_ids = _static_pool_translator()
        runner.model_runner = SimpleNamespace(
            attn_tp_sequence_sharded=lambda _: False,
            prepare_dummy_forward_batch=lambda batch: batch,
            runner_ids=runner_ids,
        )
        runner.enable_cp_bcg_capture = False
        runner._is_full_backend = False
        runner.backend = SimpleNamespace()
        runner.has_mha_companion_layers = False
        runner._prefill_static_buffers = None
        runner.static_draft_hidden_states = None
        runner.capture_return_pooled_hidden_states = False
        runner._next_token_logits_buffer = lambda _rows: None
        runner._prefill_logits_buffer_rows = lambda _batch: 1
        runner._prepare_forward_metadata_for_replay = lambda *_args: None

        mm_input_embeds = torch.randn(3, 8)
        forward_batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(3, dtype=torch.int64),
            req_pool_indices=torch.zeros(1, dtype=torch.int64),
            seq_lens=torch.tensor([3], dtype=torch.int32),
            out_cache_loc=torch.arange(3, dtype=torch.int64),
            seq_lens_sum=3,
            positions=torch.arange(3, dtype=torch.int64),
            seq_lens_cpu=torch.tensor([3], dtype=torch.int32),
            extend_seq_lens=torch.tensor([3], dtype=torch.int32),
            extend_prefix_lens=torch.zeros(1, dtype=torch.int32),
            extend_start_loc=torch.zeros(1, dtype=torch.int32),
            extend_seq_lens_cpu=[3],
            extend_prefix_lens_cpu=[0],
            mm_inputs=None,
            mm_input_embeds=mm_input_embeds,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            global_forward_mode=ForwardMode.EXTEND,
        )
        runner_ids.bind_own_plan(forward_batch)

        static_batch, _ = runner.load_batch(forward_batch)

        self.assertIs(static_batch.mm_input_embeds, mm_input_embeds)

    def test_eagle_target_full_reaches_graph_construction(self):
        override = get_context().override_server_args(
            enable_return_hidden_states=True,
            return_hidden_states_mode="last",
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(backend=Backend.FULL)
            ),
        )
        override.install()
        self.addCleanup(override.restore)
        model_runner = SimpleNamespace(
            is_draft_worker=False,
            lora_manager=None,
            model=object(),
            spec_algorithm=SimpleNamespace(is_eagle=lambda: True),
        )

        with (
            patch.object(
                graph_setup,
                "resolve_language_model",
                side_effect=RuntimeError("reached graph construction"),
            ),
            self.assertRaisesRegex(RuntimeError, "reached graph construction"),
        ):
            capture_prefill_graph(
                model_runner=model_runner,
                eager_runner=object(),
            )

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
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.empty((1, 32), dtype=torch.int32)
            ),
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

    def test_cp_multimodal_load_preserves_mtp_and_refreshes_static_buffers(self):
        """CP replay must consume visual embeddings and retain global MTP rows.

        Exercise real multimodal composition and CP splitting with CPU tensors;
        substitute the encoder/cache boundary and graph/attention execution.
        Different pictures with the same shape must update the captured input
        address, without overwriting embeddings retained for an earlier MTP.
        """
        embedding = torch.nn.Embedding(32, 2)
        embedding.weight.data.copy_(torch.arange(64).reshape(32, 2))
        model = SimpleNamespace(
            is_mrope_enabled=False,
            get_input_embeddings=lambda: embedding,
            # get_embedding_and_mask is the encoder/cache boundary below.
            get_image_feature=lambda _: None,
            get_video_feature=lambda _: None,
        )

        def prepare_inputs(batch):
            return (
                prepare_mm_inputs(
                    batch.input_ids, batch, model, {}, multimodal_model=model
                ),
                batch.positions,
                {},
            )

        def encode(*, embedding_items, placeholder_tensor, input_ids, **_kwargs):
            mask = torch.isin(input_ids, placeholder_tensor).unsqueeze(-1)
            return embedding_items[0].feature, mask, input_ids

        model.prepare_cp_inputs = prepare_inputs
        self.addCleanup(
            init_cp_strategy, enable_prefill_cp=False, cp_size=1, cp_strategy="zigzag"
        )
        for cp_size in (4, 8):
            init_cp_strategy(
                enable_prefill_cp=True, cp_size=cp_size, cp_strategy="interleave"
            )
            for rank, bootstrap in (
                (rank, bootstrap)
                for rank in range(cp_size)
                for bootstrap in (False, True)
            ):
                runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
                runner.capture_num_tokens = [16, 18]
                runner.max_context_size = None
                runner._capture_chunked_prefix = False
                runner.buffer_registry = _FakeBatchRegistry()
                for name in runner.buffer_registry.slots:
                    runner.buffer_registry.slots[name] = _FakeGraphSlot(
                        torch.zeros(18, dtype=torch.int64)
                    )

                def fill(batch, **_kwargs):
                    for name, slot in runner.buffer_registry.slots.items():
                        slot.buffer.zero_()
                        value = getattr(batch, name)
                        slot.buffer[: len(value)].copy_(value)

                runner.buffer_registry.fill_from = fill
                translator = _static_pool_translator()
                runner.model_runner = SimpleNamespace(
                    model=model,
                    is_draft_worker=False,
                    model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(
                            architectures=["Glm5NextForConditionalGeneration"]
                        )
                    ),
                    attn_tp_sequence_sharded=lambda _: False,
                    prepare_dummy_forward_batch=lambda batch: batch,
                    runner_ids=translator,
                    pp_group=SimpleNamespace(is_first_rank=True),
                )
                runner.enable_cp_bcg_capture = True
                runner.prefill_cp_bcg_input = InterleaveCPBCGInput(
                    input_embeds=torch.zeros(8, 2),
                    positions=torch.zeros(8, dtype=torch.int64),
                    bucket_local_tokens={16: 4 if cp_size == 4 else 8, 18: 8},
                )
                runner.prefill_cp_bcg_input.input_ids_global = torch.zeros(
                    64, dtype=torch.int64
                )
                runner.prefill_cp_bcg_input.moe_local_token_count = torch.zeros(
                    (), dtype=torch.int32
                )
                pool = SimpleNamespace(
                    pd_mtp_hidden_pool=SimpleNamespace(
                        kv_buffer=[torch.zeros(32, 1, 4)]
                    )
                )
                runner.model_runner.token_to_kv_pool = pool
                runner._is_full_backend = False
                runner._use_draft_input_embeds = False
                runner.backend = SimpleNamespace()
                runner.buffers = SimpleNamespace(pp_proxy_tensors=None)
                runner.has_mha_companion_layers = False
                runner._prefill_static_buffers = None
                runner.static_draft_hidden_states = None
                runner.capture_return_pooled_hidden_states = False
                runner._next_token_logits_buffer = lambda _rows: None
                runner._prefill_logits_buffer_rows = lambda _batch: 2
                runner._prepare_forward_metadata_for_replay = lambda *_args: None
                pointer = runner.prefill_cp_bcg_input.input_embeds.data_ptr()
                retained = []
                for n, modality, feature_value in (
                    (18, Modality.IMAGE, 100),
                    (18, Modality.IMAGE, 200),
                    (15, Modality.VIDEO, 300),
                    (16, None, 0),
                ):
                    lengths = [5, n - 5]
                    ids = torch.arange(n, dtype=torch.int64)
                    expected = embedding(ids).detach()
                    mm_inputs = None
                    if modality is not None:
                        # Hashed visual placeholders are deliberately outside
                        # the text vocabulary: a direct lookup must fail.
                        ids[[7, 11, 14]] = 1000
                        expected[[7, 11, 14]] = feature_value
                        mm_inputs = [
                            None,
                            MultimodalInputs(
                                mm_items=[
                                    MultimodalDataItem(
                                        modality=modality,
                                        pad_value=1000,
                                        offsets=[(34, 34), (38, 38), (41, 41)],
                                        feature=torch.full(
                                            (3, 2), float(feature_value)
                                        ),
                                    )
                                ]
                            ),
                        ]
                    positions = torch.cat([torch.arange(5), torch.arange(n - 5) + 32])
                    batch = ForwardBatch(
                        forward_mode=ForwardMode.EXTEND,
                        batch_size=2,
                        input_ids=ids,
                        req_pool_indices=torch.tensor([0, 1]),
                        seq_lens=torch.tensor([5, n - 5 + 32]),
                        seq_lens_cpu=torch.tensor([5, n - 5 + 32]),
                        out_cache_loc=torch.arange(n),
                        seq_lens_sum=n + 32,
                        positions=positions,
                        extend_num_tokens=n,
                        extend_seq_lens=torch.tensor(lengths),
                        extend_prefix_lens=torch.tensor([0, 32]),
                        extend_start_loc=torch.tensor([0, 5]),
                        extend_seq_lens_cpu=lengths,
                        extend_prefix_lens_cpu=[0, 32],
                        mm_inputs=mm_inputs,
                        spec_algorithm=SimpleNamespace(is_eagle=lambda: not bootstrap),
                        capture_hidden_mode=CaptureHiddenMode.FULL,
                        global_forward_mode=ForwardMode.EXTEND,
                    )
                    translator.bind_own_plan(batch)
                    with (
                        self.subTest(
                            cp_size=cp_size,
                            rank=rank,
                            bootstrap=bootstrap,
                            n=n,
                            modality=modality,
                            feature_value=feature_value,
                        ),
                        get_context().override_server_args(
                            model_path="dummy",
                            disaggregation_native_mtp_bootstrap=bootstrap,
                        ),
                        patch(
                            "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                            return_value=pool,
                        ),
                        get_parallel().override(
                            tp_size=cp_size,
                            moe_tp_size=cp_size,
                            attn_cp_rank=rank,
                            attn_cp_size=cp_size,
                            enable_cp_tp_group_sharing=True,
                        ),
                        patch(
                            "sglang.srt.managers.mm_utils.get_embedding_and_mask",
                            encode,
                        ),
                        patch(
                            "sglang.srt.runtime_context.process_model_config",
                            return_value=runner.model_runner.model_config,
                        ),
                    ):
                        static, _ = runner.load_batch(batch)
                        live = len(expected[rank::cp_size])
                        self.assertEqual(static.input_embeds.data_ptr(), pointer)
                        torch.testing.assert_close(
                            static.input_embeds[:live], expected[rank::cp_size]
                        )
                        torch.testing.assert_close(
                            runner.prefill_cp_bcg_input.positions[:live],
                            positions[rank::cp_size],
                        )
                        self.assertEqual(
                            torch.count_nonzero(static.input_embeds[live:]).item(), 0
                        )
                        self.assertEqual(
                            torch.count_nonzero(
                                runner.prefill_cp_bcg_input.model_positions(static)[
                                    live:
                                ]
                            ).item(),
                            0,
                        )
                        self.assertEqual(
                            static.attn_cp_metadata.moe_local_token_count.item(), live
                        )
                        self.assertEqual(
                            static.attn_cp_metadata.graph_num_tokens,
                            16 if n <= 16 else 18,
                        )
                        torch.testing.assert_close(static.positions[:n], positions)
                        self.assertIs(batch.positions, positions)
                        if bootstrap:
                            torch.testing.assert_close(
                                pool.pd_mtp_hidden_pool.kv_buffer[0][:n, 0, 2:],
                                expected,
                            )
                        self.assertIsNone(batch.input_embeds)
                        self.assertIsNone(batch.mm_inputs)
                        self.assertIsNone(static.mm_inputs)
                        if modality is None:
                            self.assertIsNone(batch.mm_input_embeds)
                        else:
                            torch.testing.assert_close(batch.mm_input_embeds, expected)
                            self.assertIs(static.mm_input_embeds, batch.mm_input_embeds)
                            retained.append((batch.mm_input_embeds, expected.clone()))
                        for previous, original in retained:
                            torch.testing.assert_close(previous, original)

    def test_cp_multimodal_gates_agree_and_preserve_text_replay(self):
        """Only qualified GLM image/video batches may bypass the eager guard.

        Scheduler and forward dispatch must agree for mixed text/MM inputs;
        audio, mRoPE, draft workers and other architectures remain eager.
        """
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._capture_req_slots = 4
        runner.enable_lora = False
        runner._qwen_bcg_hc_sidechannel = False
        runner._qwen_bcg_mtp_draft = False
        runner.prefill_backend_name = Backend.BREAKABLE
        runner._is_full_backend = False
        runner._fa4_prefill = False
        runner.max_num_tokens = 16
        runner.capture_num_tokens = [16]
        runner.max_context_size = None
        runner.max_seq_len = None
        runner._captured_attn_metadata_max_bs = None
        runner._backend_can_run_prefill_cuda_graph = None
        runner._backend_vote_prefill_cuda_graph = None
        runner._capture_chunked_prefix = False
        runner.has_mha_companion_layers = False
        runner.prefill_cp_bcg_input = InterleaveCPBCGInput(
            input_embeds=torch.zeros((8, 1)),
            positions=torch.zeros(8, dtype=torch.int64),
            bucket_local_tokens={16: 8},
        )
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            input_ids=torch.zeros(16, dtype=torch.int64),
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([8, 8]),
            out_cache_loc=torch.arange(16),
            seq_lens_sum=16,
            extend_seq_lens_cpu=[8, 8],
            extend_prefix_lens_cpu=[0, 0],
        )
        schedule_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=lambda: 2,
            extend_num_tokens=16,
            input_embeds=None,
            replace_embeds=None,
            prefix_lens=[0, 0],
            return_logprob=False,
        )
        cases = [(None, True, False), ([None, None], True, False)]
        for modality in (Modality.IMAGE, Modality.AUDIO, Modality.VIDEO):
            mm_input = MultimodalInputs(
                mm_items=[MultimodalDataItem(modality=modality)]
            )
            cases.append(([None, mm_input], False, modality != Modality.AUDIO))
        cases.append((None, True, False))
        model = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["Glm5NextForConditionalGeneration"]
            )
        )
        qualified = SimpleNamespace(
            is_draft_worker=False,
            model_config=model,
            model=SimpleNamespace(
                is_mrope_enabled=False,
                prepare_cp_inputs=lambda _: None,
                vision=object(),
            ),
        )
        unqualified = [None]
        for field, value in (("is_mrope_enabled", True), ("prepare_cp_inputs", None)):
            unqualified.append(
                SimpleNamespace(
                    **{
                        **vars(qualified),
                        "model": SimpleNamespace(
                            **{**vars(qualified.model), field: value}
                        ),
                    }
                )
            )
        unqualified.append(
            SimpleNamespace(**{**vars(qualified), "is_draft_worker": True})
        )
        unqualified.append(
            SimpleNamespace(
                **{
                    **vars(qualified),
                    "model_config": SimpleNamespace(
                        hf_config=SimpleNamespace(architectures=["OtherModel"])
                    ),
                }
            )
        )
        init_cp_strategy(enable_prefill_cp=True, cp_size=8, cp_strategy="interleave")
        self.addCleanup(
            init_cp_strategy, enable_prefill_cp=False, cp_size=1, cp_strategy="zigzag"
        )
        with (
            get_parallel().override(tp_size=8, moe_tp_size=8, attn_cp_size=8),
            patch(
                "sglang.srt.runtime_context.process_model_config", return_value=model
            ),
        ):
            for cp_enabled, model_runner in [(False, None), (True, qualified)] + [
                (True, x) for x in unqualified
            ]:
                runner.enable_cp_bcg_capture = cp_enabled
                runner.model_runner = model_runner
                for hidden_mode in (CaptureHiddenMode.NULL, CaptureHiddenMode.FULL):
                    runner.capture_hidden_mode = batch.capture_hidden_mode = hidden_mode
                    for mm_inputs, text_only, supported_modality in cases:
                        batch.mm_inputs = schedule_batch.multimodal_inputs = mm_inputs
                        self.assertIsNone(batch.mm_input_embeds)
                        expected = (
                            text_only
                            or not cp_enabled
                            or (model_runner is qualified and supported_modality)
                        )
                        for gate in ("forward", "schedule"):
                            with self.subTest(
                                cp_enabled=cp_enabled,
                                hidden_mode=hidden_mode,
                                mm_inputs=mm_inputs,
                                gate=gate,
                                model_runner=model_runner,
                            ):
                                if gate == "forward":
                                    actual = runner.can_run_graph(batch)
                                else:
                                    actual = _local_prefill_cuda_graph_vote(
                                        local_batch=schedule_batch,
                                        num_tokens=16,
                                        prefill_graph_runner=runner,
                                        coordinated_prefill=True,
                                        breakable_prefill=True,
                                        spec_algorithm=None,
                                        model_config=None,
                                    )
                                self.assertEqual(actual, expected)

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

    def test_replay_without_a_layer_transfer_counter(self):
        self._runner(None)._wait_for_layer_loads()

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


class TestPrefillCudaGraphRunnerBodyTables(CustomTestCase):
    def test_an_external_body_refills_its_tables_at_capture_and_replay(self):
        backend = MagicMock()
        backend.init_forward_metadata_for_breakable_cuda_graph_capture.return_value = (
            "meta"
        )
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._dcp_extend_active = runner._is_full_backend = False
        runner.use_captured_attn_metadata = True
        runner.attn_metadata_buffers = {}
        runner.model_runner = SimpleNamespace(
            attn_backend=backend, model=torch.nn.Module()
        )
        body = MagicMock()
        runner_module.set_external_prefill_body(runner.model_runner.model, body)
        forward_batch = SimpleNamespace(moe_num_token_non_padded=None)
        runner._init_forward_metadata_for_capture(forward_batch, "bucket")
        runner._prepare_forward_metadata_for_replay(
            forward_batch, SimpleNamespace(), "bucket"
        )
        self.assertEqual(
            body.refill_prefill_graph.call_args_list, [call("meta", forward_batch)] * 2
        )


if __name__ == "__main__":
    unittest.main()
