"""Ascend V4.1 image spans, embedding cache and model integration."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.hardware_backend.npu.dsv4 import vision_inputs
from sglang.srt.hardware_backend.npu.dsv4.vision_tower import (
    AscendViT,
    _merge_vision_patches,
)
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.managers import mm_schedule as mm_utils
from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.mem_cache.multimodal_cache import MultiModalStaticCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE, MoEGate
from sglang.srt.models.deepseek_v4 import (
    DeepseekV4ForCausalLM,
    _v41_vision_a2a_supported,
)
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")


MODEL = "sglang.srt.models.deepseek_v4"
IMAGE_ID = 129264

_cpu_spans = partial(
    vision_inputs.get_fixed_image_spans, device=torch.device("cpu"), hidden_size=4
)


def _image(start, count, key):
    item = MultimodalDataItem(
        modality=Modality.IMAGE, offsets=[(start, start + count - 1)]
    )
    item.set_identity(bytes([key]) * 32)
    return item


def test_image_spans_distinguish_packed_patches_from_rgb():
    item = _image(0, 4, 1)
    item.feature = torch.tensor([[0, 255]], dtype=torch.uint8)
    item.model_specific_data = {"n_vit_h": 1, "n_vit_w": 1}
    model = SimpleNamespace(
        image_start=torch.zeros(2),
        image_newline=torch.zeros(2),
        image_end=torch.zeros(2),
        config=SimpleNamespace(vision_downsample_ratio=1),
        vision=lambda pixels, h, w: pixels,
        aligner=lambda features, h, w: features,
    )
    (span,) = vision_inputs.encode_image_spans(model, [item])
    torch.testing.assert_close(span[1], torch.tensor([-1.0, 1.0]))

    plan = {"height": 1, "width": 1}
    item.model_specific_data[vision_inputs.GPU_PLAN_KEY] = plan
    resized = torch.ones(1, 2)
    with patch.object(
        vision_inputs, "materialize_image_npu", return_value=resized
    ) as resize:
        (span,) = vision_inputs.encode_image_spans(model, [item])
    resize.assert_called_once_with(item.feature, plan)
    torch.testing.assert_close(span[1], resized[0])


@pytest.mark.parametrize("capacity", [24, 16, 0])
def test_fixed_image_spans_keep_unread_rows_after_eviction(capacity):
    # The first image is warm but its last three rows are in the next chunk.
    # Encoding the other request evicts it before this batch has finished.
    a, b = _image(0, 6, 1), _image(1, 4, 2)
    first = MultimodalInputs(mm_items=[a])
    second = MultimodalInputs(mm_items=[b])
    rows = torch.arange(10, dtype=torch.float32).view(-1, 1)
    features = {a.cache_key: rows[:6], b.cache_key: rows[6:]}
    encode = Mock(side_effect=lambda items: [features[it.cache_key] for it in items])
    cache = MultiModalStaticCache(capacity)
    cache.set(a.cache_key, mm_utils.EmbeddingResult(embedding=features[a.cache_key]))
    with (
        patch.object(mm_utils, "embedding_cache", cache),
        patch.object(mm_utils, "_prefill_rows", {}),
    ):
        spans = _cpu_spans(
            encode,
            [first, None, second],
            [0, 0, 0],
            [3, 2, 5],
            hidden_size=1,
            owner_rids=["a", "text", "b"],
        )
        assert [start for start, _ in spans] == [0, 6]
        assert torch.equal(spans[0][1], rows[:3])
        assert torch.equal(spans[1][1], rows[6:])
        assert cache.current_size <= capacity
        assert set(mm_utils._prefill_rows) == {"a"}
        if capacity:
            assert cache.has(b.cache_key)
        tail = _cpu_spans(encode, [first], [3], [3], hidden_size=1, owner_rids=["a"])
        assert tail[0][0] == 0 and torch.equal(tail[0][1], rows[3:6])
        encode.assert_called_once()
        assert not mm_utils._prefill_rows
        assert cache.current_size <= capacity


def test_fixed_image_spans_release_only_aborted_request():
    image = _image(0, 6, 1)
    mm = MultimodalInputs(mm_items=[image])
    rows = torch.arange(6, dtype=torch.float32).view(-1, 1)
    encode = Mock(return_value=[rows])
    with (
        patch.object(mm_utils, "embedding_cache", MultiModalStaticCache(0)),
        patch.object(mm_utils, "_prefill_rows", {}),
    ):
        _cpu_spans(
            encode, [mm, mm], [0, 0], [2, 3], hidden_size=1, owner_rids=["a", "b"]
        )
        mm_utils.release_held_video_tail("a")
        assert set(mm_utils._prefill_rows) == {"b"}
        tail = _cpu_spans(encode, [mm], [3], [3], hidden_size=1, owner_rids=["b"])
        assert torch.equal(tail[0][1], rows[3:])
        encode.assert_called_once()
        assert not mm_utils._prefill_rows


def test_fixed_image_spans_slice_and_reuse_full_entries():
    # First image starts in the prefix. Second crosses the right edge.
    # The last request repeats the first image after a text-only request.
    a, b = _image(2, 5, 1), _image(9, 3, 2)
    requests = [
        MultimodalInputs(mm_items=[a, b]),
        None,
        MultimodalInputs(mm_items=[_image(1, 5, 1)]),
    ]
    values = torch.arange(32).view(8, 4)
    encode = Mock(return_value=[values[:5], values[5:]])

    spans = partial(_cpu_spans, encode, requests)

    with patch.object(mm_utils, "embedding_cache", MultiModalStaticCache(4096)):
        first = spans([4, 0, 0], [7, 3, 6])
        assert [i for i, _ in first] == [0, 5, 11]
        for (_, actual), expected in zip(first, (values[2:5], values[5:7], values[:5])):
            torch.testing.assert_close(actual, expected)
        last = spans([11, 3, 6], [2, 1, 1])
        assert len(last) == 1 and last[0][0] == 0
        torch.testing.assert_close(last[0][1], values[7:])
        assert spans([12, 4, 6], [5, 0, 1]) == []
        encode.assert_called_once_with([a, b])


def test_fixed_image_spans_report_warm_spans_to_parallel_encoder():
    image = _image(1, 3, 1)
    mm = MultimodalInputs(mm_items=[image])
    rows = torch.arange(12).view(3, 4)
    cache = MultiModalStaticCache(4096)
    cache.set(image.cache_key, mm_utils.EmbeddingResult(embedding=rows))
    encode = Mock()
    plan = Mock(return_value=[])
    with patch.object(mm_utils, "embedding_cache", cache):
        spans = _cpu_spans(encode, [mm], [0], [4], encode_misses=plan)
    # A peer can still have a miss for the same image.
    plan.assert_called_once()
    assert plan.call_args.args[1:] == ([], [3])
    encode.assert_not_called()
    assert spans[0][0] == 1
    torch.testing.assert_close(spans[0][1], rows, check_stride=True)
    assert spans[0][1].data_ptr() == rows.data_ptr()


def test_fixed_image_spans_delegate_unsupported_layouts_before_encoding():
    encode = Mock()
    a = _image(0, 3, 1)
    b = _image(4, 3, 2)
    req = MultimodalInputs(mm_items=[a, b])

    spans = partial(_cpu_spans, encode, [req], [0], [7])

    b.offsets = [(4, 4), (6, 6)]
    assert spans() is None
    b.offsets = [(4, 6)]
    b.precomputed_embeddings = torch.ones(3, 4)
    assert spans() is None
    b.precomputed_embeddings = None
    b.offsets = [(2, 4)]
    assert spans() is None
    encode.assert_not_called()


@pytest.mark.parametrize("bad_shape", [(3, 4), (5, 4), (4, 1)])
def test_fixed_image_spans_validate_entire_batch_before_cache_admission(bad_shape):
    first, second, resident = _image(0, 4, 1), _image(4, 4, 2), _image(0, 4, 3)
    rows = torch.ones(4, 4)
    cache = MultiModalStaticCache(rows.nbytes)
    cache.set(resident.cache_key, mm_utils.EmbeddingResult(embedding=rows))
    with patch.object(mm_utils, "embedding_cache", cache):
        with pytest.raises(ValueError, match="Expected image embedding of shape"):
            req = MultimodalInputs(mm_items=[first, second])
            _cpu_spans(lambda _: [rows, torch.ones(bad_shape)], [req], [0], [8])
    assert cache.has(resident.cache_key)
    assert not cache.has(first.cache_key)
    assert not cache.has(second.cache_key)


def test_mixed_prefill_keeps_hash_ids_and_writes_only_the_visible_rows():
    image = _image(1, 4, 1)
    batch = SimpleNamespace(
        mm_inputs=[None, MultimodalInputs(mm_items=[image])],
        extend_prefix_lens_cpu=[0, 3],
        extend_seq_lens_cpu=[2, 3],
        rids=["text", "image"],
    )
    rows = torch.arange(12).reshape(4, 3)
    model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=3, image_token_id=7),
        get_image_feature=lambda items: [rows],
        get_input_embeddings=lambda: lambda ids: ids[:, None].repeat(1, 3),
    )
    ids = torch.tensor([4, 5, image.pad_value, image.pad_value, 8])
    original = ids.clone()
    with (
        patch.object(mm_utils, "embedding_cache", MultiModalStaticCache(0)),
        patch.object(
            vision_inputs,
            "get_mm",
            return_value=SimpleNamespace(mm_enable_dp_encoder=False),
        ),
    ):
        model_ids, embeds = vision_inputs.prepare_image_embeddings(model, ids, batch)

    torch.testing.assert_close(ids, original)
    assert model_ids.tolist() == [4, 5, 7, 7, 8]
    torch.testing.assert_close(embeds[2:4], rows[2:])
    assert embeds[[0, 1, 4]].tolist() == [[4] * 3, [5] * 3, [8] * 3]
    assert batch.mm_input_embeds is embeds


def _recording_tower(seen, layers):
    class RecordingBlock(torch.nn.Module):
        def forward(self, x, cos, sin, metadata):
            seen.append((cos, sin, metadata))
            return x

    tower = AscendViT(
        SimpleNamespace(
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


class TestAscendVisionIntegration(CustomTestCase):
    def test_padding_warmup_only_for_fused_ascend_vision(self):
        precompile = DeepseekV4ForCausalLM.precompile_kernels_after_loading
        model = torch.nn.Module()
        proj = torch.nn.Linear(12, 8, dtype=torch.bfloat16)
        tower = SimpleNamespace(
            patch_embed=SimpleNamespace(proj=proj),
            fused_blocks=None,
            graph_runner=SimpleNamespace(capacity=0),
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
        image = SimpleNamespace(feature=torch.zeros(2, 3, 3, dtype=torch.uint8))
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
                backend = SimpleNamespace(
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
        gate = SimpleNamespace(
            weight=torch.ones(2, 4, dtype=torch.bfloat16),
            e_score_correction_bias_vl=torch.zeros(2),
            tiny_router_gemm_max_tokens=-1,
        )
        hidden = torch.ones(2, 4, dtype=torch.bfloat16)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, global_forward_mode=None
        )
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
        batch = SimpleNamespace(
            input_ids=torch.tensor([7, MM_PAD_SHIFT_VALUE + 5, 8, 9]),
            forward_mode=ForwardMode.EXTEND,
            mm_input_embeds=hidden,
            moe_num_token_non_padded=lambda: None,
        )
        moe = SimpleNamespace(
            gate=Mock(return_value=torch.ones(2, 8)),
            is_hash=False,
            _enable_a2a_moe=True,
            moe_a2a_backend=MoeA2ABackend.ASCEND_OPS,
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
            span = vision_inputs.pack_image_span(
                rows, height, width, start, newline, end
            )
            self.assertTrue(span.is_contiguous())
            actual.append(span)
            expected.append(ref)
        torch.testing.assert_close(
            torch.cat(actual), torch.cat(expected), rtol=0, atol=0
        )
        with self.assertRaises(RuntimeError):
            vision_inputs.pack_image_span(rows[:1], height, width, start, newline, end)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
