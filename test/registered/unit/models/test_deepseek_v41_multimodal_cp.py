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

    def test_bcg_prepare_populates_live_moe_token_bound_and_uneven_gather(self):
        from sglang.srt.layers.cp.bcg.bcg import (
            PrefillCPBCGInput,
            execute_prefill_cp_bcg,
        )

        global_hidden = torch.arange(40, dtype=torch.float32).reshape(10, 4)
        rank_outputs = {}
        rank_cp_inputs = {}
        rank_batches = {}
        for rank in range(4):
            with cp_context(4, rank, lengths=(16,), prefix_lengths=(0,)) as (
                strategy,
                batch,
            ):
                backend = NS(is_none=lambda: False)
                model = NS(
                    get_input_embeddings=lambda: (
                        lambda ids: ids[:, None].float().expand(-1, 4)
                    ),
                    capture_aux_hidden_states=False,
                    pp_group=NS(is_last_rank=True),
                    lm_head=object(),
                    logits_processor=Mock(
                        side_effect=lambda ids, h, *_a, **_k: (ids, h)
                    ),
                )
                runner = NS(
                    max_num_tokens=16,
                    device="cpu",
                    model_runner=NS(
                        model=model,
                        model_config=NS(hidden_size=4),
                        dtype=torch.float32,
                        prefill_attention_backend_str="dsv4",
                    ),
                )

                def prepare_metadata(fb, s=strategy):
                    fb.attn_cp_metadata = s.build_metadata(
                        len(fb.input_ids), None, fb.extend_seq_lens_cpu
                    )
                    pad_logical_token_to_physical(fb.attn_cp_metadata)

                batch.out_cache_loc = torch.arange(16)
                batch.extend_num_tokens = 16
                batch.num_token_non_padded = None
                with (
                    patch(BCG + ".get_cp_strategy", return_value=strategy),
                    patch(
                        "sglang.srt.layers.cp.bcg.bcg.get_cp_strategy_kind",
                        return_value=strategy.kind,
                    ),
                    patch(BCG + ".get_moe_a2a_backend", return_value=backend),
                    patch(BCG + ".prepare_cp_forward", side_effect=prepare_metadata),
                ):
                    cp_input = PrefillCPBCGInput.create(runner)
                    cp_input.prepare(runner, batch, static_num_tokens=16, capture=True)
                    captured_ptr = cp_input.num_token_non_padded.data_ptr()
                    self.assertIs(
                        batch.attn_cp_metadata.moe_local_token_count,
                        cp_input.num_token_non_padded,
                    )
                    self.assertEqual(int(cp_input.num_token_non_padded.item()), 4)

                    # Replay an uneven 10-token live batch inside the 16-token bucket:
                    # ranks 0..1 own 3 live logical tokens, ranks 2..3 own 2.
                    padded_ids = torch.zeros(16, dtype=torch.int64)
                    padded_ids[:10] = torch.arange(100, 110)
                    batch.input_ids = padded_ids
                    batch.positions = torch.arange(16)
                    batch.extend_seq_lens_cpu = [10]
                    batch.extend_num_tokens = 10
                    batch.num_token_non_padded = None
                    cp_input.prepare(runner, batch, static_num_tokens=16, capture=False)

                    expected_live = 3 if rank < 2 else 2
                    self.assertEqual(
                        cp_input.num_token_non_padded.data_ptr(), captured_ptr
                    )
                    self.assertEqual(
                        int(batch.num_token_non_padded.item()), expected_live
                    )
                    self.assertIs(
                        strategy.moe_num_token_non_padded(batch),
                        cp_input.num_token_non_padded,
                    )
                    self.assertEqual(int(batch.attn_cp_metadata.total_seq_lens), 16)
                    self.assertEqual(int(cp_input.live_cp_metadata.total_seq_lens), 10)
                    self.assertEqual(
                        cp_input.live_cp_metadata.per_rank_logical_token,
                        [3, 3, 2, 2],
                    )

                    local_buf = torch.zeros((3, 4), dtype=torch.float32)
                    local_slice = global_hidden[rank::4]
                    local_buf[: local_slice.shape[0]] = local_slice
                    rank_outputs[rank] = local_buf
                    rank_cp_inputs[rank] = cp_input
                    rank_batches[rank] = batch

        # Verify execute_prefill_cp_bcg gathers uneven live shards without rank mismatch.
        for rank in range(4):
            with cp_context(4, rank, lengths=(10,), prefix_lengths=(0,)) as (
                strategy,
                live_batch,
            ):
                live_batch.input_ids = torch.arange(100, 110)
                static_batch = rank_batches[rank]
                cp_input = rank_cp_inputs[rank]
                cp_input.live_local_tokens = 3
                model = NS(
                    capture_aux_hidden_states=True,
                    pp_group=NS(is_last_rank=True),
                    lm_head=object(),
                    logits_processor=Mock(
                        side_effect=lambda ids, h, _lm, _meta, aux, **_k: (
                            ids,
                            h,
                            aux,
                        )
                    ),
                )
                runner = NS(
                    prefill_cp_bcg_input=cp_input,
                    model_runner=NS(model=model),
                    _prefill_forward_context=lambda *_a, **_k: nullcontext(),
                    backend=NS(
                        replay=lambda *_a, **_k: (
                            rank_outputs[rank],
                            [rank_outputs[rank]],
                        )
                    ),
                )
                with (
                    simulated_collective(
                        strategy,
                        NS(attn_cp_metadata=cp_input.live_cp_metadata),
                        global_hidden,
                    ),
                    patch(
                        "sglang.srt.layers.cp.bcg.bcg.get_parallel",
                        return_value=NS(attn_cp_rank=rank, attn_cp_size=4),
                    ),
                    patch(
                        "sglang.srt.layers.cp.bcg.bcg.torch.cuda.current_stream",
                        return_value=None,
                    ),
                ):
                    ids_out, gathered_out, aux_out = execute_prefill_cp_bcg(
                        runner,
                        live_batch,
                        static_batch,
                        static_num_tokens=16,
                        raw_num_tokens=10,
                    )
                torch.testing.assert_close(ids_out, torch.arange(100, 110))
                torch.testing.assert_close(gathered_out, global_hidden)
                torch.testing.assert_close(aux_out[0], global_hidden)
                self.assertEqual(int(static_batch.attn_cp_metadata.total_seq_lens), 16)


if __name__ == "__main__":
    unittest.main()
