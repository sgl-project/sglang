"""V4.1 image/text CP input contracts; vision and model compute are mocked."""

import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.cp.bcg.dsv4_bcg import DSV4CPBCGInput
from sglang.srt.layers.cp.interleave import InterleaveCPStrategy
from sglang.srt.layers.cp.padding import pad_logical_token_to_physical
from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE, MultimodalInputs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_interfaces import LanguageModelInputPreparation
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.models.deepseek_v4 import (
    DeepseekV4ForCausalLM,
)
from sglang.srt.multimodal.deepseek_v41_image_processing import image_token_types
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


MODEL = "sglang.srt.models.deepseek_v4"
RUNNER = "sglang.srt.model_executor.runner.eager_runner"
IMAGE_ID = 129264
BCG = "sglang.srt.layers.cp.bcg.dsv4_bcg"
PREFILL_GRAPH = "sglang.srt.model_executor.runner.prefill_cuda_graph_runner"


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


class TestDSV41MultimodalCP(CustomTestCase):
    def test_image_span_matches_token_layout(self):
        model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
        torch.nn.Module.__init__(model)
        model.config = NS(vision_downsample_ratio=3, hidden_size=4)
        model.use_data_parallel = False
        model.vision = Mock()
        model.aligner = Mock()
        model.image_start = torch.full((4,), -1.0)
        model.image_newline = torch.full((4,), -2.0)
        model.image_end = torch.full((4,), -3.0)
        for h, w in ((3, 3), (6, 9), (5, 7)):
            with self.subTest(h=h, w=w):
                item = NS(
                    n_vit_h=h,
                    n_vit_w=w,
                    reconstruct=Mock(),
                    model_specific_data={},
                    feature=torch.zeros(h * w, 4),
                )
                types = image_token_types((h + 2) // 3, (w + 2) // 3)
                features = torch.arange((types == 1).sum() * 4).reshape(-1, 4)
                model.aligner.return_value = features.to(torch.bfloat16)
                expected = torch.empty(len(types), 4)
                expected[types == 0] = model.image_start
                expected[types == 1] = features.float()
                expected[types == 2] = model.image_newline
                expected[types == 3] = model.image_end
                parallel = NS(attn_cp_size=1, attn_tp_group=None)
                with patch(MODEL + ".get_parallel", return_value=parallel):
                    (span,) = model.get_image_feature([item])
                torch.testing.assert_close(span, expected, rtol=0, atol=0)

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


if __name__ == "__main__":
    unittest.main()
