import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp8Config,
    ModelOptMixedPrecisionConfig,
)
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.models.ministral3 import Ministral3Model
from sglang.srt.models.nemotron_decision import (
    NemotronDecisionModel,
    NemotronDecisionRadixAttention,
    NemotronForDecision,
    PackedDecisionAttention,
)
from sglang.srt.runtime_context import get_buffer
from sglang.srt.utils.device import is_sm100_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def _layer(q_heads, kv_heads, head_dim):
    return SimpleNamespace(
        tp_q_head_num=q_heads,
        tp_k_head_num=kv_heads,
        tp_v_head_num=kv_heads,
        head_dim=head_dim,
        v_head_dim=head_dim,
        scaling=1 / math.sqrt(head_dim),
    )


def _qkv(count, q_heads, kv_heads, head_dim, generator):
    return tuple(
        torch.randn(
            count,
            heads,
            head_dim,
            generator=generator,
            device="cuda",
            dtype=torch.bfloat16,
        )
        for heads in (q_heads, kv_heads, kv_heads)
    )


class TestPackedDecisionAttention(CustomTestCase):
    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10,
        "exercises FlashInfer FA2 on Blackwell",
    )
    def test_packed_attention_keeps_existing_questions_exact(self):
        """Adding a question can change KV splits for earlier questions."""
        self._check_existing_questions_exact(
            PackedDecisionAttention(), [80, 194, 73, 77, 84, 74]
        )

    def _check_existing_questions_exact(self, packed, layout):
        positions = torch.arange(sum(layout), device="cuda")
        generator = torch.Generator(device="cuda").manual_seed(17)
        q, k, v = _qkv(len(positions), 32, 8, 128, generator)
        layer = _layer(32, 8, 128)

        def read(question_lengths):
            count = sum(question_lengths)
            packed.prepare(
                SimpleNamespace(
                    decision_layouts=[question_lengths], extend_seq_lens_cpu=[count]
                ),
                positions[:count].clone(),
            )
            return packed.run(q[:count], k[:count], v[:count], layer)

        four_questions = read(layout[:-1])
        five_questions = read(layout)
        torch.testing.assert_close(
            four_questions, five_questions[: len(four_questions)], atol=0, rtol=0
        )

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
        "requires SM120",
    )
    @torch.no_grad()
    def test_sm120_packed_fp8_projection_bypasses_token_count_dispatch(self):
        """The SM120 fast path could bypass the packed FP8 kernel choice."""
        with torch.device("cuda"):
            projection = ReplicatedLinear(
                128,
                128,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=ModelOptFp8Config(
                    is_checkpoint_fp8_serialized=True, packed_modules_mapping={}
                ),
                prefix="layers.0.projection",
            )
        projection.weight.fill_(0.5)
        projection.weight_scale.fill_(0.25)
        projection.input_scale.fill_(0.5)
        projection.quant_method.process_weights_after_loading(projection)
        self.assertTrue(projection.use_flashinfer_bmm)

        def init_one_layer(model, **kwargs):
            torch.nn.Module.__init__(model)
            attention = torch.nn.Module()
            attention.attn = RadixAttention(4, 64, 0.125, 2, 0)
            layer = torch.nn.Module()
            layer.self_attn = attention
            layer.projection = projection
            model.layers = torch.nn.ModuleList([layer])
            model.start_layer, model.end_layer = 0, 1

        def forward_one_layer(model, input_ids, positions, forward_batch, *args):
            return model.layers[0].projection(input_ids)[0]

        quant_config = Mock(
            spec=ModelOptMixedPrecisionConfig,
            quantized_layers={
                "layers.0.projection": {"quant_algo": "FP8"},
                "layers.0.other_projection": {"quant_algo": "NVFP4"},
            },
        )
        inputs = torch.full((4, 128), 0.5, dtype=torch.bfloat16, device="cuda")
        positions = torch.arange(4, device="cuda")
        packed = SimpleNamespace(decision_layouts=[[2, 2]], extend_seq_lens_cpu=[4])
        unpacked = SimpleNamespace(decision_layouts=None)
        execution = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        )

        with (
            patch.object(Ministral3Model, "__init__", init_one_layer),
            patch.object(Ministral3Model, "forward", forward_one_layer),
            patch(
                "sglang.srt.models.nemotron_decision.get_exec", return_value=execution
            ),
            patch(
                "sglang.srt.layers.quantization.modelopt_quant.get_exec",
                return_value=execution,
            ),
            patch(
                "sglang.kernels.ops.gemm.try_sm120_fp8_linear",
                return_value=torch.zeros_like(inputs),
            ) as fast_path,
            patch.object(torch, "_scaled_mm", wraps=torch._scaled_mm) as scaled_mm,
        ):
            model = NemotronDecisionModel(config=None, quant_config=quant_config)
            packed_result = model(inputs, positions, packed)
            scaled_mm.assert_called_once()
            fast_path.assert_not_called()

            model(inputs, positions, unpacked)
            fast_path.assert_called_once()
            scaled_mm.assert_called_once()

        # Each FP8 weight is 0.5 * 0.25 and every activation is 0.5.
        torch.testing.assert_close(packed_result, torch.full_like(inputs, 8))

    def test_both_layouts_keep_bidirectional_attention_and_training_window(self):
        for layout in ("state_sees_own_question", "state_sees_no_questions"):
            with self.subTest(layout=layout):
                config = SimpleNamespace(
                    is_causal=False,
                    sliding_window=None,
                    decision_attention_layout=layout,
                    state_end_token_id=101,
                    max_position_embeddings=262144,
                    rope_parameters={"original_max_position_embeddings": 16384},
                )
                attention = SimpleNamespace(
                    attn=RadixAttention(4, 64, 0.125, 2, 0),
                    max_position_embeddings=config.max_position_embeddings,
                )
                model = SimpleNamespace(
                    layers=[SimpleNamespace(self_attn=attention)],
                    start_layer=0,
                    end_layer=1,
                )
                module = "sglang.srt.models.nemotron_decision."
                with (
                    patch(module + "Ministral3Model", return_value=model) as ordinary,
                    patch(
                        module + "NemotronDecisionModel", return_value=model
                    ) as packed,
                ):
                    NemotronForDecision._init_model(None, config)
                packed.assert_called_once()
                ordinary.assert_not_called()
                self.assertEqual(attention.attn.attn_type, AttentionType.ENCODER_ONLY)
                self.assertEqual(attention.max_position_embeddings, 16384)

    def test_paged_read_matches_independent_mask_after_layout_changes(self):
        self._check_independent_mask(PackedDecisionAttention())

    @unittest.skipUnless(is_sm100_supported(), "FA4 packed reads require SM100/SM103")
    def test_fa4_matches_independent_mask_after_layout_changes(self):
        self._check_independent_mask(PackedDecisionAttention(use_fa4=True))

    def test_fa4_shared_pages_respect_copy_budget_across_replans(self):
        packed = PackedDecisionAttention(use_fa4=True)
        layer = _layer(16, 4, 128)
        kv = torch.empty(0, dtype=torch.bfloat16)
        layout = [517, 13, 49, 9, 131, 23]
        batch = SimpleNamespace(
            decision_layouts=[layout], extend_seq_lens_cpu=[sum(layout)]
        )
        # Four full state pages, a partial state page, and six question pages.
        rows = 11 * 128
        budget = rows * 2 * 4 * 128 * kv.element_size()
        for limit, shared in ((budget, True), (budget - 1, False), (budget, True)):
            with patch.object(
                envs.SGLANG_FLASHINFER_WORKSPACE_SIZE, "get", return_value=limit
            ):
                packed.prepare(batch, torch.arange(sum(layout)))
                packed._plan_fa4(kv, kv, layer)
            if not shared:
                self.assertTrue(all(c.page_table is None for c in packed.fa4_calls))
                continue
            (call,) = packed.fa4_calls
            self.assertEqual(call.key_rows.numel(), rows)
            self.assertIsNone(call.key_ptr)
            self.assertEqual(call.seqused_k.tolist(), [517, 530, 566, 526, 648, 540])
            pages = call.key_rows.view(-1, 128)
            offset = layout[0]
            for i, length in enumerate([0, *layout[1:]]):
                actual = pages[call.page_table[i]].flatten()[: call.seqused_k[i]]
                expected = list(range(layout[0])) + list(range(offset, offset + length))
                self.assertEqual(actual.tolist(), expected)
                offset += length

    @unittest.skipUnless(is_sm100_supported(), "FA4 packed reads require SM100/SM103")
    def test_fa4_shared_pages_keep_partial_state_and_questions_isolated(self):
        layouts = [[517, 13, 49, 9, 131, 23], None, [512, 7, 9, 35, 15, 27]]
        lengths = [sum(layouts[0]), 37, sum(layouts[2])]
        count = sum(lengths)
        packed = PackedDecisionAttention(use_fa4=True)
        batch = SimpleNamespace(decision_layouts=layouts, extend_seq_lens_cpu=lengths)
        packed.prepare(batch, torch.arange(count + 7, device="cuda"))
        generator = torch.Generator(device="cuda").manual_seed(60563)
        q, k, v = _qkv(count + 7, 16, 4, 128, generator)
        layer = _layer(16, 4, 128)
        actual = packed.run(q, k, v, layer).view_as(q)
        self.assertIsNotNone(packed.fa4_calls[0].page_table)
        self.assertEqual(actual[count:].count_nonzero().item(), 0)

        allowed = torch.zeros(count, count, dtype=torch.bool, device="cuda")
        offset = 0
        for layout, length in zip(layouts, lengths):
            state, *questions = layout or [length]
            allowed[offset : offset + length, offset : offset + state] = True
            offset += state
            for size in questions:
                allowed[offset : offset + size, offset : offset + size] = True
                offset += size
        expected = F.scaled_dot_product_attention(
            q[:count].float().transpose(0, 1),
            k[:count].float().repeat_interleave(4, dim=1).transpose(0, 1),
            v[:count].float().repeat_interleave(4, dim=1).transpose(0, 1),
            attn_mask=allowed,
        ).transpose(0, 1)
        torch.testing.assert_close(
            actual[:count].float(), expected, atol=0.015, rtol=0.015
        )

        v[517:530] += 10
        changed = packed.run(q, k, v, layer).view_as(q)
        self.assertTrue(torch.equal(actual[:517], changed[:517]))
        self.assertTrue(torch.equal(actual[530:], changed[530:]))
        self.assertFalse(torch.equal(actual[517:530], changed[517:530]))

    @unittest.skipUnless(is_sm100_supported(), "FA4 packed reads require SM100/SM103")
    def test_deterministic_fa4_keeps_existing_questions_exact(self):
        from sglang.kernels.ops.attention.flash_attention_v4 import (
            flash_attn_varlen_func,
        )
        from sglang.kernels.ops.attention.flash_attn.cute.batch_invariance import (
            is_batch_invariant,
            set_batch_invariant,
        )
        from sglang.srt.model_loader.utils import set_default_torch_dtype

        def init_without_weights(model, **kwargs):
            torch.nn.Module.__init__(model)
            model.layers = torch.nn.ModuleList()
            model.start_layer = model.end_layer = 0

        self.addCleanup(set_batch_invariant, is_batch_invariant())
        set_batch_invariant(False)
        execution = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=True)
        )
        with (
            patch.object(Ministral3Model, "__init__", init_without_weights),
            patch(
                "sglang.srt.models.nemotron_decision.get_exec", return_value=execution
            ),
            set_default_torch_dtype(torch.bfloat16),
        ):
            packed = NemotronDecisionModel(config=None).packed_attention

        with patch(
            "sglang.kernels.ops.attention.flash_attention_v4.flash_attn_varlen_func",
            wraps=flash_attn_varlen_func,
        ) as fa4:
            self._check_existing_questions_exact(packed, [4096, 64, 80, 96, 112, 144])

        self.assertTrue(is_batch_invariant())
        self.assertEqual(
            [call.kwargs["num_splits"] for call in fa4.call_args_list], [1, 1]
        )

    def _check_independent_mask(self, packed):
        # Keep the total token count equal so a stale plan produces wrong attention.
        cases = (
            (
                [[5, 3, 4], None, [2, 5]],
                [12, 7, 7],
                list(range(5))
                + list(range(5, 8))
                + list(range(5, 9))
                + list(range(7))
                + list(range(2))
                + list(range(2, 7)),
            ),
            (
                [[3, 2, 5], None, [4, 3]],
                [10, 9, 7],
                list(range(3))
                + list(range(3, 5))
                + list(range(3, 8))
                + list(range(9))
                + list(range(4))
                + list(range(4, 7)),
            ),
        )
        for layouts, lengths, expected_positions in cases:
            with self.subTest(layouts=layouts):
                count = sum(lengths)
                batch = SimpleNamespace(
                    decision_layouts=layouts, extend_seq_lens_cpu=lengths
                )
                positions = torch.cat([torch.arange(n, device="cuda") for n in lengths])
                packed.prepare(batch, positions)
                torch.testing.assert_close(
                    positions.cpu(), torch.tensor(expected_positions)
                )
                generator = torch.Generator(device="cuda").manual_seed(42)
                q, k, v = _qkv(count, 4, 2, 64, generator)
                layer = _layer(4, 2, 64)
                actual = packed.run(q, k, v, layer).view_as(q)
                allowed = torch.zeros(count, count, dtype=torch.bool, device="cuda")
                offset = 0
                for length, layout in zip(lengths, layouts):
                    if layout is None:
                        allowed[offset : offset + length, offset : offset + length] = (
                            True
                        )
                    else:
                        segment = torch.cat(
                            [
                                torch.full((n,), i, device="cuda")
                                for i, n in enumerate(layout)
                            ]
                        )
                        allowed[offset : offset + length, offset : offset + length] = (
                            segment[None, :] == 0
                        ) | (segment[:, None] == segment[None, :])
                    offset += length
                expected = F.scaled_dot_product_attention(
                    q.transpose(0, 1)[None],
                    k.repeat_interleave(2, dim=1).transpose(0, 1)[None],
                    v.repeat_interleave(2, dim=1).transpose(0, 1)[None],
                    attn_mask=allowed[None, None],
                )[0].transpose(0, 1)
                torch.testing.assert_close(actual, expected, atol=0.015, rtol=0.015)
                question_start = sum(layouts[0][:2])
                question_end = lengths[0]
                changed = v.clone()
                changed[question_start:question_end] += 10
                unaffected = packed.run(q, k, changed, layer).view_as(q)
                torch.testing.assert_close(
                    unaffected[:question_start], actual[:question_start], atol=0, rtol=0
                )
                torch.testing.assert_close(
                    unaffected[question_end:], actual[question_end:], atol=0, rtol=0
                )
                self.assertGreater(
                    (
                        unaffected[question_start:question_end]
                        - actual[question_start:question_end]
                    )
                    .abs()
                    .max()
                    .item(),
                    1,
                )

    @unittest.skipUnless(is_sm100_supported(), "FA4 packed reads require SM100/SM103")
    def test_fa4_bounds_and_reuses_copies_with_grouped_heads_and_padding(self):
        for query_heads, kv_heads in ((32, 8), (16, 4)):
            with self.subTest(query_heads=query_heads, kv_heads=kv_heads):
                layer = SimpleNamespace(
                    tp_q_head_num=query_heads,
                    tp_k_head_num=kv_heads,
                    tp_v_head_num=kv_heads,
                    head_dim=128,
                    v_head_dim=128,
                    scaling=128**-0.5,
                )
                batch = SimpleNamespace(
                    decision_layouts=[[16, 16, 16], [16, 16], None],
                    extend_seq_lens_cpu=[48, 32, 16],
                )
                q = torch.zeros(
                    112, query_heads, 128, device="cuda", dtype=torch.bfloat16
                )
                k = torch.zeros(112, kv_heads, 128, device="cuda", dtype=q.dtype)
                v = torch.empty_like(k)
                key_bias = (
                    16 * torch.arange(kv_heads, device="cuda", dtype=q.dtype)[:, None]
                )
                query_bias = (
                    16
                    * (torch.arange(query_heads, device="cuda") // 4).to(q.dtype)[
                        :, None
                    ]
                )
                for i, value in enumerate((1, 3, 7, 11, 13, 17, 1000)):
                    v[16 * i : 16 * (i + 1)] = value + key_bias
                # Zero Q/K gives exact means of the permitted state/question values.
                expected = torch.cat(
                    [
                        torch.full(
                            (16, query_heads, 128), value, device="cuda", dtype=q.dtype
                        )
                        + query_bias
                        for value in (1, 2, 4, 11, 12, 17)
                    ]
                    + [torch.zeros_like(q[-16:])]
                )
                attention = PackedDecisionAttention(use_fa4=True)
                positions = torch.arange(112, device="cuda")
                copy_budget = 32 * 2 * kv_heads * 128 * q.element_size()
                with patch.object(
                    envs.SGLANG_FLASHINFER_WORKSPACE_SIZE,
                    "get",
                    return_value=copy_budget,
                ):
                    small_batch = SimpleNamespace(
                        decision_layouts=[[8, 8]], extend_seq_lens_cpu=[16]
                    )
                    attention.prepare(small_batch, positions)
                    small = attention.run(q[:16], k, v, layer).view_as(expected[:16])
                    self.assertTrue(torch.equal(small, expected[:16]))
                    initial_rows = attention.fa4_keys.shape[0]
                    attention.prepare(batch, positions)
                    actual = attention.run(q, k, v, layer)
                    self.assertEqual(actual.shape, (q.shape[0], query_heads * 128))
                    actual = actual.view_as(expected)
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertGreater(attention.fa4_keys.shape[0], initial_rows)
                    self.assertGreater(attention.fa4_values.shape[0], initial_rows)
                    self.assertGreater(len(attention.fa4_calls), 1)
                    self.assertLessEqual(
                        attention.fa4_keys.nbytes + attention.fa4_values.nbytes,
                        copy_budget,
                    )
                    key_pointer = attention.fa4_keys.data_ptr()
                    value_pointer = attention.fa4_values.data_ptr()
                    next_batch = SimpleNamespace(
                        decision_layouts=[[16, 16], [16, 16, 16], None],
                        extend_seq_lens_cpu=[32, 48, 16],
                    )
                    next_expected = expected.clone()
                    next_expected[32:48] = 7 + query_bias
                    next_expected[48:64] = 9 + query_bias
                    next_expected[64:80] = 10 + query_bias
                    attention.prepare(next_batch, positions)
                    repeated = attention.run(q, k, v, layer).view_as(expected)
                    self.assertTrue(torch.equal(repeated, next_expected))
                    self.assertEqual(attention.fa4_keys.data_ptr(), key_pointer)
                    self.assertEqual(attention.fa4_values.data_ptr(), value_pointer)
                    attention.prepare(batch, positions)
                    restored = attention.run(q, k, v, layer).view_as(expected)
                    self.assertTrue(torch.equal(restored, expected))
                if query_heads == 32:
                    with patch.object(
                        envs.SGLANG_FLASHINFER_WORKSPACE_SIZE,
                        "get",
                        return_value=copy_budget // 4,
                    ):
                        fresh = PackedDecisionAttention(use_fa4=True)
                        fresh.prepare(batch, positions)
                        oversized = fresh.run(q, k, v, layer).view_as(expected)
                        self.assertTrue(torch.equal(oversized, expected))
                        copied_bytes = fresh.fa4_keys.nbytes + fresh.fa4_values.nbytes
                        self.assertGreater(copied_bytes, copy_budget // 4)
                        self.assertLessEqual(copied_bytes, copy_budget)
                changed = v.clone()
                changed[32:48] = 99 + key_bias
                result = attention.run(q, k, changed, layer).view_as(expected)
                self.assertTrue(torch.equal(result[:32], actual[:32]))
                self.assertTrue(torch.equal(result[48:], actual[48:]))
                self.assertTrue(
                    torch.equal(
                        result[32:48], torch.full_like(result[32:48], 50) + query_bias
                    )
                )

    def test_packed_to_unpacked_reset_workspace_reuse_and_padded_rows(self):
        model = object.__new__(NemotronDecisionModel)
        model.packed_attention = PackedDecisionAttention()
        seen_active = []

        def stub_forward(_self, _ids, _pos, _batch, _embeds=None, _pp=None):
            seen_active.append(model.packed_attention.active)
            return "ok"

        packed_batch = SimpleNamespace(
            decision_layouts=[[3, 2, 3]], extend_seq_lens_cpu=[8]
        )
        unpacked_batch = SimpleNamespace(decision_layouts=None)
        positions = torch.arange(8, device="cuda")
        with patch.object(Ministral3Model, "forward", stub_forward):
            model.forward(None, positions, packed_batch)
            self.assertEqual(seen_active, [True])
            self.assertEqual(positions.tolist(), list(range(8)))
            layer = _layer(4, 2, 64)
            generator = torch.Generator(device="cuda").manual_seed(7)
            q, k, v = _qkv(12, 4, 2, 64, generator)
            padded_out = model.packed_attention.run(q, k, v, layer)
            exact_out = model.packed_attention.run(q[:8], k[:8], v[:8], layer)
            self.assertEqual(tuple(padded_out.shape), (12, 256))
            torch.testing.assert_close(padded_out[:8], exact_out, atol=0, rtol=0)
            torch.testing.assert_close(
                padded_out[8:], torch.zeros_like(padded_out[8:]), atol=0, rtol=0
            )
            shared_workspace = get_buffer(
                "flashinfer_workspace",
                lambda: torch.empty(1, dtype=torch.uint8, device="cuda"),
            )
            self.assertIs(model.packed_attention.workspace, shared_workspace)
            model.forward(None, positions, unpacked_batch)
            self.assertEqual(seen_active, [True, False])
        attn = NemotronDecisionRadixAttention(
            packed=model.packed_attention,
            num_heads=4,
            head_dim=64,
            scaling=0.125,
            num_kv_heads=2,
            layer_id=0,
            attn_type=AttentionType.ENCODER_ONLY,
        )
        with patch.object(RadixAttention, "forward", return_value="unpacked") as base:
            self.assertEqual(attn.forward(q, k, v, unpacked_batch), "unpacked")
            base.assert_called_once()

    def test_deterministic_packing_fits_long_state_in_shared_workspace(self):
        shared = 16_384
        question_length = 8
        layout = [shared] + [question_length] * 8
        num_tokens = sum(layout)
        batch = SimpleNamespace(
            decision_layouts=[layout], extend_seq_lens_cpu=[num_tokens]
        )
        layer = _layer(32, 8, 128)
        packed = PackedDecisionAttention(deterministic=True)
        generator = torch.Generator(device="cuda").manual_seed(11)
        q, k, v = _qkv(num_tokens, 32, 8, 128, generator)
        workspace = torch.empty(384 * 1024**2, dtype=torch.uint8, device="cuda")
        with patch(
            "sglang.srt.models.nemotron_decision.get_buffer", return_value=workspace
        ):
            packed.prepare(batch, torch.arange(num_tokens, device="cuda"))
            first = packed.run(q, k, v, layer)
            packed.prepare(batch, torch.arange(num_tokens, device="cuda"))
            second = packed.run(q, k, v, layer)

        torch.testing.assert_close(first, second, atol=0, rtol=0)
        # The final question sees the shared state and itself.
        rows = torch.cat(
            (
                torch.arange(shared, device="cuda"),
                torch.arange(num_tokens - question_length, num_tokens, device="cuda"),
            )
        )
        expected = F.scaled_dot_product_attention(
            q[-question_length:].transpose(0, 1).unsqueeze(0),
            k[rows].transpose(0, 1).unsqueeze(0),
            v[rows].transpose(0, 1).unsqueeze(0),
            enable_gqa=True,
        )
        torch.testing.assert_close(
            first[-question_length:].reshape(question_length, 32, 128),
            expected[0].transpose(0, 1),
            atol=2e-2,
            rtol=2e-2,
        )


if __name__ == "__main__":
    unittest.main()
