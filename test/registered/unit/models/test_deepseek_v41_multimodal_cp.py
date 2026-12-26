"""V4.1 image/text CP input contracts; vision and model compute are mocked."""

import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.dsv4.vision_inputs import pack_image_span
from sglang.srt.hardware_backend.npu.dsv4.vision_tower import (
    AscendViT,
    _merge_vision_patches,
)
from sglang.srt.layers.cp.bcg.dsv4_bcg import DSV4CPBCGInput
from sglang.srt.layers.cp.interleave import InterleaveCPStrategy
from sglang.srt.layers.cp.padding import pad_logical_token_to_physical
from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE, MultimodalInputs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_interfaces import LanguageModelInputPreparation
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE, MoEGate
from sglang.srt.models.deepseek_v4 import (
    DeepseekV4ForCausalLM,
    _v41_vision_a2a_supported,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


MODEL = "sglang.srt.models.deepseek_v4"
RUNNER = "sglang.srt.model_executor.runner.eager_runner"
IMAGE_ID = 129264
BCG = "sglang.srt.layers.cp.bcg.dsv4_bcg"


CP = "sglang.srt.layers.cp"


@contextmanager
def cp_context(size, rank, lengths=(3, 6), prefix_lengths=(7, 13)):
    """Keep real interleave indexing/padding; replace only runtime context."""
    strategy = InterleaveCPStrategy(size)
    parallel = NS(attn_cp_size=size, attn_cp_rank=rank, attn_cp_group=None)
    batch = NS(
        forward_mode=ForwardMode.EXTEND,
        input_ids=torch.arange(1, sum(lengths) + 1),
        positions=torch.cat(
            [
                torch.arange(prefix, prefix + length)
                for prefix, length in zip(prefix_lengths, lengths)
            ]
        ),
        extend_seq_lens_cpu=list(lengths),
        extend_prefix_lens_cpu=list(prefix_lengths),
        mm_inputs=None,
        spec_info=None,
    )
    batch.attn_cp_metadata = strategy.build_metadata(
        sum(lengths), [p + n for p, n in zip(prefix_lengths, lengths)], list(lengths)
    )
    with ExitStack() as stack:
        for module in ("base", "utils", "padding", "interleave"):
            stack.enter_context(
                patch(CP + "." + module + ".get_parallel", return_value=parallel)
            )
        stack.enter_context(patch(CP + ".utils.get_cp_strategy", return_value=strategy))
        stack.enter_context(
            patch(CP + ".padding.get_cp_padding_align_size", return_value=size)
        )
        stack.enter_context(
            patch(
                CP + ".utils.get_moe_a2a_backend", return_value=NS(is_none=lambda: True)
            )
        )
        pad_logical_token_to_physical(batch.attn_cp_metadata)
        yield strategy, batch


@contextmanager
def simulated_collective(strategy, batch, global_tensor):
    """Inject peer buffers into all-gather; retain production unpadding/reordering."""
    physical = max(batch.attn_cp_metadata.per_rank_actual_token)
    buffers = []
    for rank in range(strategy.cp_size):
        buf = global_tensor.new_zeros((physical, *global_tensor.shape[1:]))
        local = global_tensor[rank :: strategy.cp_size]
        buf[: len(local)] = local
        buffers.append(buf)

    def gather(output, local):
        torch.testing.assert_close(local, buffers[strategy.cp_rank], rtol=0, atol=0)
        output.copy_(torch.cat(buffers))

    with (
        patch(
            CP + ".interleave.use_symmetric_memory",
            side_effect=lambda *a, **k: nullcontext(),
        ),
        patch(CP + ".interleave.is_allocation_symmetric", return_value=False),
        patch(CP + ".interleave.attn_cp_all_gather_into_tensor", side_effect=gather),
    ):
        yield


class _PreparedModel(NS, LanguageModelInputPreparation):
    pass


def _recording_tower(seen, layers):
    class RecordingBlock(torch.nn.Module):
        def forward(self, x, cos, sin, metadata):
            seen.append((cos, sin, metadata))
            return x

    tower = AscendViT(
        NS(
            vision_dim=8,
            vision_n_heads=1,
            vision_rope_theta=10000.0,
            vision_patch_size=1,
            vision_n_layers=0,
        )
    )
    tower.patch_embed = tower.norm = torch.nn.Identity()
    tower.blocks.extend(RecordingBlock() for _ in range(layers))
    return tower


class TestDSV41MultimodalCP(CustomTestCase):
    def test_padding_warmup_only_for_fused_ascend_vision(self):
        precompile = DeepseekV4ForCausalLM.precompile_kernels_after_loading
        model = torch.nn.Module()
        proj = torch.nn.Linear(12, 8, dtype=torch.bfloat16)
        tower = NS(
            patch_embed=NS(proj=proj), fused_blocks=None, graph_runner=NS(capacity=0)
        )
        with patch("torch.nn.functional.pad", wraps=torch.nn.functional.pad) as pad:
            with patch(f"{MODEL}._is_npu", True):
                precompile(model)  # DSpark draft without a vision attribute.
                model.vision = None
                precompile(model)
                model.vision = tower
                precompile(model)
            tower.fused_blocks = Mock()
            with patch(f"{MODEL}._is_npu", False):
                precompile(model)
            pad.assert_not_called()
            with patch(f"{MODEL}._is_npu", True):
                precompile(model)
            pad.assert_called_once()
            grid, padding = pad.call_args.args
            self.assertEqual(grid.shape, (1, 1, proj.out_features))
            self.assertEqual(grid.dtype, proj.weight.dtype)
            self.assertEqual(padding, (0, 0, 0, 1, 0, 1))
            tower.fused_blocks.assert_not_called()

    def test_aligner_patch_order_and_zero_padding(self):
        # Include two transposed grids, a single cell and an offset into packed rows.
        for h, w in [(1, 1), (6, 9), (5, 9), (9, 5), (7, 8), (31, 41)]:
            with self.subTest(grid=(h, w)):
                storage = torch.arange((h * w + 1) * 4, dtype=torch.float32)
                rows = storage.view(-1, 4)[1:]
                image = rows.view(h, w, 4).permute(2, 0, 1)
                padded = torch.nn.functional.pad(image, (0, -w % 3, 0, -h % 3))
                expected = torch.nn.functional.unfold(padded[None], 3, stride=3)[0].T
                actual = _merge_vision_patches(rows, h, w, 3)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual(actual.stride(0), 1)
                if actual.size(0) > 1:
                    self.assertEqual(actual.stride(), expected.stride())

    def test_vision_blocks_share_current_image_cumulative_end(self):
        seen = []
        tower = _recording_tower(seen, layers=2)
        for h, w in [(2, 3), (3, 5)]:
            with self.subTest(grid=(h, w)):
                seen.clear()
                tower(torch.zeros(h * w, 8), h, w)
                (_, _, first), (_, _, second) = seen
                self.assertIs(first, second)
                self.assertEqual(first.cu_seqlens.tolist(), [0, h * w])
                self.assertEqual(first.actual_seq_lengths_cpu, [h * w])

    def test_ascend_keeps_packed_lengths_on_host_and_rotary_on_device(self):
        tower = _recording_tower([], layers=1)
        device = torch.device("meta")
        grids = ((2, 3), (1, 5))
        for ascend in (False, True):
            tower.uses_ascend_attention = ascend
            cos, sin, md = tower.prepare_grids(grids, device)
            self.assertEqual(cos.device, device)
            self.assertEqual(sin.device, device)
            self.assertEqual(md.actual_seq_lengths_cpu, [6, 11])
            self.assertEqual(md.max_seqlen, 6)
            expected = torch.device("cpu") if ascend else device
            self.assertEqual(md.cu_seqlens.device, expected)
            self.assertEqual(md.seq_lens.device, expected)
            if ascend:
                self.assertEqual(md.cu_seqlens.tolist(), [0, 6, 11])
                self.assertEqual(md.seq_lens.tolist(), [6, 5])

    def test_packed_grids_reset_rotary_and_isolate_attention(self):
        seen = []
        tower = _recording_tower(seen, layers=1)
        grids = [(2, 3), (3, 2), (1, 5)]
        patches = [torch.full((h * w, 8), i) for i, (h, w) in enumerate(grids)]
        for x, grid in zip(patches, grids):
            tower(x, *grid)
        out = tower.forward_packed(patches, grids)
        cos, sin, md = seen.pop()
        self.assertTrue(torch.equal(cos, torch.cat([r[0] for r in seen])))
        self.assertTrue(torch.equal(sin, torch.cat([r[1] for r in seen])))
        self.assertEqual(md.cu_seqlens.tolist(), [0, 6, 12, 17])
        self.assertEqual(md.actual_seq_lengths_cpu, [6, 12, 17])
        self.assertEqual(md.max_seqlen, 6)
        for x, y in zip(out, patches, strict=True):
            self.assertTrue(torch.equal(x, y))
        with self.assertRaises(ValueError):
            tower.forward_packed(patches, grids[::-1])

    def test_encoder_can_defer_feature_move(self):
        from sglang.srt.managers.mm_schedule import _move_items_to_device

        class Encoder:
            def get_image_feature(self, items):
                pass

        encoder = Encoder()
        image = NS(feature=torch.zeros(2, 3, 3, dtype=torch.uint8))
        device = torch.device("meta")
        encoder.defer_mm_feature_move = True
        _move_items_to_device([image], device, encoder.get_image_feature)
        self.assertTrue(image.feature.is_cpu)
        encoder.defer_mm_feature_move = False
        _move_items_to_device([image], device, encoder.get_image_feature)
        self.assertEqual(image.feature.device, device)

    def test_vision_megamoe_prefill_is_admitted(self):
        for backend_name, expected in (
            ("none", True),
            ("megamoe", True),
            ("deepep", False),
        ):
            with self.subTest(backend=backend_name):
                backend = NS(
                    is_none=lambda: backend_name == "none",
                    is_megamoe=lambda: backend_name == "megamoe",
                    is_ascend_ops=lambda: False,
                )
                with (
                    patch(MODEL + ".get_moe_a2a_backend", return_value=backend),
                    patch(MODEL + "._is_cuda", True),
                ):
                    self.assertEqual(_v41_vision_a2a_supported(), expected)

    def test_vision_ascend_ops_is_npu_only(self):
        for npu, backend, expected in (
            (True, "ascend_ops", True),
            (False, "ascend_ops", False),
            (True, "ascend_fuseep", False),
            (True, "deepep", False),
        ):
            with (
                self.subTest(npu=npu, backend=backend),
                patch(MODEL + "._is_cuda", False),
                patch(MODEL + "._is_npu", npu),
                patch(MODEL + ".get_moe_a2a_backend") as get_backend,
            ):
                get_backend.return_value.is_none.return_value = False
                get_backend.return_value.is_ascend_ops.return_value = (
                    backend == "ascend_ops"
                )
                self.assertEqual(_v41_vision_a2a_supported(), expected)

    def test_arch35_prefill_gate_precision_is_independent_of_image_presence(self):
        gate = NS(
            weight=torch.ones(2, 4, dtype=torch.bfloat16),
            e_score_correction_bias_vl=torch.zeros(2),
            tiny_router_gemm_max_tokens=-1,
        )
        hidden = torch.ones(2, 4, dtype=torch.bfloat16)
        batch = NS(forward_mode=ForwardMode.EXTEND, global_forward_mode=None)
        module = "sglang.srt.models.deepseek_v2"
        # CPU mm cannot request an FP32 output for BF16 input.
        with (
            patch(module + "._is_npu", True),
            patch(module + ".use_intel_amx_backend", return_value=False),
            patch(module + ".get_exec") as execution,
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35", return_value=True
            ),
            patch(
                "torch.mm",
                side_effect=lambda x, y, out_dtype: x.to(out_dtype) @ y.to(out_dtype),
            ) as mm,
        ):
            execution.return_value.deterministic.enable_deterministic_inference = False
            for embeds in (None, hidden):
                batch.mm_input_embeds = embeds
                logits = MoEGate.forward(gate, hidden, forward_batch=batch)
                self.assertEqual(logits.dtype, torch.float32)
            self.assertEqual(mm.call_count, 2)
            for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
                batch.forward_mode = mode
                logits = MoEGate.forward(gate, hidden, forward_batch=batch)
                self.assertEqual(logits.dtype, torch.bfloat16)

    def test_ascend_dispatch_routes_local_model_ids_only_for_image_prefill(self):
        # Stop at the dispatcher. Scheduler IDs still carry cache hashes here.
        hidden = torch.ones(2, 4)
        ids = torch.tensor([7, IMAGE_ID])
        batch = NS(
            input_ids=torch.tensor([7, MM_PAD_SHIFT_VALUE + 5, 8, 9]),
            forward_mode=ForwardMode.EXTEND,
            mm_input_embeds=hidden,
            moe_num_token_non_padded=lambda: None,
        )
        moe = NS(
            gate=Mock(return_value=torch.ones(2, 8)),
            is_hash=False,
            _enable_a2a_moe=True,
            _fuse_shared_experts_inside_sbo=False,
            num_fused_shared_experts=0,
            alt_stream=None,
            _forward_shared_experts=Mock(return_value=None),
            topk=Mock(),
            experts=Mock(return_value=hidden),
            routed_scaling_factor=1.5,
            routed_scaling_factor_fused_in_topk=True,
        )
        moe.forward_deepep = DeepseekV2MoE.forward_deepep.__get__(moe)
        module = "sglang.srt.models.deepseek_v2"
        with (
            patch(module + "._is_npu", True),
            patch(module + "._is_hip", False),
            patch(module + ".vision_topk") as vision,
            patch(
                "sglang.srt.layers.moe.gluon_backend.should_use_gluon_moe",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.moe.mega_moe.should_use_mega_moe", return_value=False
            ),
        ):
            DeepseekV2MoE.forward(moe, hidden, batch, input_ids_global=ids)
            moe.gate.assert_called_with(hidden, forward_batch=batch)
            vision.assert_called_once_with(moe, moe.gate.return_value, ids)
            moe.experts.assert_called_once_with(
                hidden_states=hidden, topk_output=vision.return_value
            )
            moe.topk.assert_not_called()
            with self.assertRaisesRegex(ValueError, "MoE-aligned"):
                DeepseekV2MoE.forward(moe, hidden, batch)
            batch.mm_input_embeds = None
            DeepseekV2MoE.forward(moe, hidden, batch, input_ids_global=ids)
            moe.gate.assert_called_with(hidden, forward_batch=batch)
            moe.topk.assert_called_once_with(hidden, moe.gate.return_value)
            vision.assert_called_once()

            # Non-Ascend A2A backends keep their native TopK even on a VL model.
            with patch(module + "._is_npu", False):
                for embeds, model_ids in ((None, None), (hidden, ids)):
                    batch.mm_input_embeds = embeds
                    moe.topk.reset_mock()
                    DeepseekV2MoE.forward(
                        moe, hidden, batch, input_ids_global=model_ids
                    )
                    moe.topk.assert_called_once_with(hidden, moe.gate.return_value)
            vision.assert_called_once()

    def test_complete_spans_preserve_row_order_and_delimiters(self):
        start, newline, end = torch.arange(12).view(3, 4).float()
        actual, expected = [], []
        for height, width in [(1, 1), (3, 2), (2, 5)]:
            rows = torch.arange(height * width * 8).float().view(-1, 8)[:, ::2]
            tokens = [start]
            for row in rows.split(width):
                tokens.extend(row)
                tokens.append(newline)
            ref = torch.stack([*tokens, end])
            span = pack_image_span(rows, height, width, start, newline, end)
            self.assertTrue(span.is_contiguous())
            actual.append(span)
            expected.append(ref)
        torch.testing.assert_close(
            torch.cat(actual), torch.cat(expected), rtol=0, atol=0
        )
        with self.assertRaises(RuntimeError):
            pack_image_span(rows[:1], height, width, start, newline, end)

    def test_bcg_router_ids_follow_moe_row_layout_across_replays(self):
        for backend_name in ("none", "megamoe"):
            with (
                self.subTest(backend=backend_name),
                cp_context(2, 1) as (
                    strategy,
                    batch,
                ),
            ):
                backend = NS(is_none=lambda: backend_name == "none")
                model = NS(
                    get_input_embeddings=lambda: lambda ids: ids[:, None].float()
                )
                runner = NS(
                    max_num_tokens=16,
                    device="cpu",
                    model_runner=NS(
                        model=model,
                        model_config=NS(hidden_size=1),
                        dtype=torch.float32,
                    ),
                )

                def prepare_metadata(fb):
                    fb.attn_cp_metadata = strategy.build_metadata(
                        len(fb.input_ids), None, fb.extend_seq_lens_cpu
                    )
                    pad_logical_token_to_physical(fb.attn_cp_metadata)

                batch.out_cache_loc = torch.arange(len(batch.input_ids))
                batch.extend_num_tokens = len(batch.input_ids)
                batch.num_token_non_padded = None
                with (
                    patch(BCG + ".get_cp_strategy", return_value=strategy),
                    patch(BCG + ".get_moe_a2a_backend", return_value=backend),
                    patch(BCG + ".prepare_cp_forward", side_effect=prepare_metadata),
                ):
                    cp_input = DSV4CPBCGInput.create(runner)
                    cp_input.prepare(runner, batch, static_num_tokens=9, capture=True)
                    captured_ids = batch.input_ids_global
                    captured_positions = batch.cp_positions
                    captured_local_ids = batch.cp_input_ids
                    self.assertEqual(
                        captured_positions.data_ptr(), cp_input.positions.data_ptr()
                    )
                    self.assertEqual(
                        captured_local_ids.data_ptr(), cp_input.input_ids.data_ptr()
                    )
                    self.assertEqual(
                        captured_ids.shape[0], 12 if backend_name == "none" else 6
                    )

                    batch.input_ids = torch.tensor([7, IMAGE_ID, 9, 10, 11, 12, 13])
                    batch.positions = torch.arange(7)
                    batch.extend_seq_lens_cpu = [3, 4]
                    batch.extend_num_tokens = 7
                    cp_input.prepare(runner, batch, static_num_tokens=9, capture=False)
                    self.assertEqual(
                        batch.input_ids_global.data_ptr(), captured_ids.data_ptr()
                    )
                    self.assertEqual(
                        batch.cp_positions.data_ptr(), captured_positions.data_ptr()
                    )
                    self.assertEqual(
                        batch.cp_input_ids.data_ptr(), captured_local_ids.data_ptr()
                    )
                    if backend_name == "none":
                        expected = torch.tensor(
                            [7, 9, 11, 13, 0, 0, IMAGE_ID, 10, 12, 0, 0, 0]
                        )
                    else:
                        expected = torch.tensor([IMAGE_ID, 10, 12, 0, 0, 0])
                    torch.testing.assert_close(batch.input_ids_global, expected)

    def test_image_spans_cross_ranks_before_shard_and_gather(self):
        # Two image spans with distinct cache hashes; first request is text-only.
        original = torch.tensor(
            [
                7,
                8,
                9,
                MM_PAD_SHIFT_VALUE + 11,
                MM_PAD_SHIFT_VALUE + 11,
                10,
                MM_PAD_SHIFT_VALUE + 23,
                MM_PAD_SHIFT_VALUE + 23,
                12,
            ]
        )
        normalized = torch.tensor(
            [7, 8, 9, IMAGE_ID, IMAGE_ID, 10, IMAGE_ID, IMAGE_ID, 12]
        )
        full = torch.arange(36, dtype=torch.float32).reshape(9, 4)
        # Distinct image features expose using text embeddings or wrong row order.
        full[3:5] += 1000
        full[6:8] += 2000
        for size in (2, 4):
            for rank in range(size):
                with (
                    self.subTest(size=size, rank=rank),
                    cp_context(size, rank) as (strategy, batch),
                ):
                    batch.input_ids = original.clone()
                    batch.mm_inputs = [None, MultimodalInputs(mm_items=[])]
                    model = _PreparedModel(
                        vision=object(),
                        config=NS(image_token_id=IMAGE_ID),
                        get_input_embeddings=Mock(
                            side_effect=AssertionError(
                                "Raw image hashes entered text embeddings"
                            )
                        ),
                        _prepare_mm_embeddings=Mock(return_value=full),
                        capture_aux_hidden_states=False,
                        pp_group=NS(is_last_rank=True),
                        lm_head=object(),
                        logits_processor=Mock(return_value="ok"),
                    )
                    model.prepare_language_model_inputs = lambda ids, fb, emb: (
                        DeepseekV4ForCausalLM.prepare_language_model_inputs(
                            model, ids, fb, emb
                        )
                    )

                    def body(ids, positions, fb, input_embeds):
                        model._prepare_mm_embeddings.assert_called_once_with(
                            batch.input_ids, batch
                        )
                        n = len(normalized[rank::size])
                        torch.testing.assert_close(ids[:n], normalized[rank::size])
                        torch.testing.assert_close(input_embeds[:n], full[rank::size])
                        torch.testing.assert_close(
                            positions[:n], batch.positions[rank::size]
                        )
                        self.assertFalse(
                            (fb.input_ids_global >= MM_PAD_SHIFT_VALUE).any().item()
                        )
                        return input_embeds

                    model.model = body
                    with (
                        simulated_collective(strategy, batch, full),
                        patch(RUNNER + ".torch.cuda.current_stream", return_value=None),
                    ):
                        result = EagerRunner._execute_extend_cp(
                            NS(model_runner=NS(model=model)), batch, {}
                        )
                    self.assertEqual(result, "ok")
                    torch.testing.assert_close(
                        model.logits_processor.call_args.args[0], normalized
                    )
                    torch.testing.assert_close(
                        model.logits_processor.call_args.args[1], full
                    )
                    torch.testing.assert_close(batch.input_ids, original)
                    self.assertNotIn("input_ids_global", vars(batch))

    def test_vision_enabled_text_batch_skips_image_encoder(self):
        for mm_inputs in (None, [None, None], []):
            with self.subTest(mm_inputs=mm_inputs):
                ids = torch.tensor([4, 5, 6])
                model = NS(
                    vision=object(),
                    config=NS(image_token_id=IMAGE_ID),
                    _prepare_mm_embeddings=Mock(),
                )
                batch = NS(forward_mode=ForwardMode.EXTEND, mm_inputs=mm_inputs)
                result, embeds = DeepseekV4ForCausalLM.prepare_language_model_inputs(
                    model, ids, batch
                )
                torch.testing.assert_close(result, ids)
                self.assertIsNone(embeds)
                model._prepare_mm_embeddings.assert_not_called()

    def test_decode_idle_and_verify_preserve_vocab_ids(self):
        for mode in (ForwardMode.DECODE, ForwardMode.IDLE, ForwardMode.TARGET_VERIFY):
            with self.subTest(mode=mode):
                ids = torch.tensor([4, IMAGE_ID, 6])
                model = NS(
                    vision=object(),
                    config=NS(image_token_id=IMAGE_ID),
                    _prepare_mm_embeddings=Mock(),
                )
                batch = NS(forward_mode=mode, mm_inputs=None)
                result, embeds = DeepseekV4ForCausalLM.prepare_language_model_inputs(
                    model, ids, batch
                )
                self.assertIs(result, ids)
                self.assertIsNone(embeds)
                model._prepare_mm_embeddings.assert_not_called()

    def test_image_embedding_failure_does_not_mutate_scheduler_ids(self):
        ids = torch.tensor([7, MM_PAD_SHIFT_VALUE + 12, 8])
        original = ids.clone()
        batch = NS(
            rids=None,
            mm_inputs=[MultimodalInputs(mm_items=[])],
            extend_prefix_lens_cpu=[0],
            extend_seq_lens_cpu=[3],
        )
        model = NS(get_input_embeddings=lambda: object())

        def fail(**kwargs):
            kwargs["input_ids"].zero_()
            raise RuntimeError("vision failure")

        with patch(MODEL + ".embed_mm_inputs", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "vision failure"):
                DeepseekV4ForCausalLM._prepare_mm_embeddings(model, ids, batch)
        torch.testing.assert_close(ids, original)
        self.assertNotIn("mm_input_embeds", vars(batch))


class TestDSV41MultimodalInputs(CustomTestCase):
    def setUp(self):
        self.ids = torch.tensor(
            [7, MM_PAD_SHIFT_VALUE + 12, MM_PAD_SHIFT_VALUE + 12, 9, 10]
        )
        self.original = self.ids.clone()
        self.embeds = torch.arange(15, dtype=torch.float32).reshape(5, 3)
        self.model = _PreparedModel(
            vision=object(),
            config=NS(image_token_id=129264),
            _prepare_mm_embeddings=Mock(return_value=self.embeds),
        )
        self.batch = NS(
            input_ids=self.ids,
            rids=None,
            forward_mode=ForwardMode.EXTEND,
            mm_inputs=[MultimodalInputs(mm_items=[])],
        )

    def test_prepare_global_embeddings_and_normalized_ids(self):
        ids, embeds = DeepseekV4ForCausalLM.prepare_language_model_inputs(
            self.model, self.ids, self.batch
        )
        self.assertEqual(ids.tolist(), [7, 129264, 129264, 9, 10])
        self.assertIs(embeds, self.embeds)
        self.model._prepare_mm_embeddings.assert_called_once_with(self.ids, self.batch)
        self.assertTrue(torch.equal(self.ids, self.original))

    def test_embedding_does_not_mutate_scheduler_hashes(self):
        self.batch.extend_prefix_lens_cpu = [0]
        self.batch.extend_seq_lens_cpu = [5]
        self.model.get_input_embeddings = lambda: None

        def embed(**kwargs):
            kwargs["input_ids"].zero_()
            return (self.embeds, {})

        with patch("sglang.srt.models.deepseek_v4.embed_mm_inputs", side_effect=embed):
            result = DeepseekV4ForCausalLM._prepare_mm_embeddings(
                self.model, self.ids, self.batch
            )
        self.assertTrue(torch.equal(self.ids, self.original))
        self.assertIs(result, self.batch.mm_input_embeds)

    def test_cp_runner_prepares_before_sharding_and_uses_model_ids_for_logits(self):
        normalized = torch.tensor([7, 129264, 129264, 9, 10])
        self.batch.positions = torch.arange(5)
        self.model.prepare_language_model_inputs = lambda ids, batch, emb: (
            DeepseekV4ForCausalLM.prepare_language_model_inputs(
                self.model, ids, batch, emb
            )
        )
        self.model.get_input_embeddings = Mock(
            side_effect=AssertionError("Raw hashes must not enter text embedding")
        )
        self.model.model = Mock(spec=[], return_value=self.embeds[1::4])
        self.model.capture_aux_hidden_states = False
        self.model.pp_group = NS(is_last_rank=True)
        self.model.lm_head = object()
        self.model.logits_processor = Mock(return_value="ok")

        @contextmanager
        def shard(embeds, positions, batch, ids):
            self.assertIs(embeds, self.embeds)
            self.assertTrue(torch.equal(ids, normalized))
            yield (embeds[1::4], positions[1::4], ids[1::4])

        runner = NS(model_runner=NS(model=self.model))
        module = "sglang.srt.model_executor.runner.eager_runner"
        with (
            patch(module + ".cp_shard_model_inputs", side_effect=shard),
            patch(module + ".cp_gather_after_forward", return_value=self.embeds),
            patch(module + ".torch.cuda.current_stream", return_value=None),
        ):
            result = EagerRunner._execute_extend_cp(runner, self.batch, {})
        self.assertEqual(result, "ok")
        args, kwargs = self.model.model.call_args
        self.assertEqual(args[0].tolist(), [129264])
        self.assertTrue(torch.equal(kwargs["input_embeds"], self.embeds[1::4]))
        self.assertTrue(
            torch.equal(self.model.logits_processor.call_args.args[0], normalized)
        )
        self.assertTrue(torch.equal(self.batch.input_ids, self.original))


if __name__ == "__main__":
    unittest.main()
