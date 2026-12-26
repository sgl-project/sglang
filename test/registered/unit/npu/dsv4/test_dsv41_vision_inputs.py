"""CPU coverage for Ascend V4.1 chunk assembly and image-cache ownership."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.hardware_backend.npu.dsv4 import vision_inputs
from sglang.srt.managers import mm_schedule as mm_utils
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.mem_cache.multimodal_cache import MultiModalStaticCache
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="extra-test-cpu-intel")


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
