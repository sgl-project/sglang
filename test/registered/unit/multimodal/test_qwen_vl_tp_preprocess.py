"""Checks for the Qwen-VL rank-local image preprocessing protocol."""

import datetime
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image, ImageDraw
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

from sglang.srt.managers.mm_utils import wrap_shm_features
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.qwen_vl_tp_preprocess import (
    DEFERRED_IMAGE_PATCH_WIDTH_KEY,
    DEFERRED_IMAGE_SIZE_KEY,
    _decode_owner_image,
    _flush_owner_chunk,
    _sync_packed_pixels,
    encode_tp_images,
    inspect_compressed_image,
    prepare_deferred_image,
)
from sglang.srt.multimodal.transport.feature_transport import MultimodalFeatureTransport
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _encode_image(image, image_format):
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def _test_ranks(rank, rendezvous):
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=2,
        init_method=rendezvous,
        timeout=datetime.timedelta(seconds=25),
    )
    try:
        group = SimpleNamespace(
            world_size=2,
            rank_in_group=rank,
            ranks=[0, 1],
            cpu_group=dist.group.WORLD,
            device_group=dist.group.WORLD,
        )
        items = [
            SimpleNamespace(
                cache_key=bytes([i - 1]) * 32,
                feature=_encode_image(Image.new("RGB", (size, size), (i, i, i)), "PNG"),
                image_grid_thw=torch.ones((1, 3), dtype=torch.long),
                offsets=[(0, 0)],
                model_specific_data={
                    DEFERRED_IMAGE_PATCH_WIDTH_KEY: 1,
                    DEFERRED_IMAGE_SIZE_KEY: (size, size),
                },
            )
            for i, size in enumerate((2, 8, 4), start=1)
        ]

        def assert_rank_error(call, message):
            try:
                call()
            except RuntimeError as exc:
                assert message in str(exc), exc
            else:
                raise AssertionError("The TP ranks accepted an invalid plan")

        local_images = []
        fail_owner = False

        def processor(images, **kwargs):
            value = images[0].getpixel((0, 0))[0]
            if fail_owner and value == 2:
                raise ValueError("Injected owner failure")
            local_images.append(value)
            return {
                "pixel_values": torch.full((1, 1), float(value)),
                "image_grid_thw": torch.ones((1, 3), dtype=torch.long),
            }

        def encode(packed, *, grid_thw):
            return packed

        args = (
            items,
            encode,
            lambda: processor,
            {},
            torch.device("cpu"),
            torch.float32,
            group,
        )
        out = encode_tp_images(*args)
        assert [value.item() for value in out] == [1, 2, 3]
        assert local_images == ([2] if rank == 0 else [3, 1])
        local_images.clear()

        result = encode_tp_images([items[1]], *args[1:])
        assert result[0].item() == 2
        assert local_images == ([] if rank == 0 else [2])

        original_grid = items[0].image_grid_thw
        if rank:
            items[0].image_grid_thw = torch.tensor([[1, 1, 2]])
        with patch.object(
            dist, "broadcast", side_effect=AssertionError("Unsafe broadcast")
        ):
            assert_rank_error(
                lambda: encode_tp_images(*args), "disagree on the pixel broadcast plan"
            )
            items[0].image_grid_thw = original_grid
            original_feature = items[0].feature
            if rank:
                items[0].feature = None
            assert_rank_error(
                lambda: encode_tp_images(*args),
                "could not plan Qwen-VL pixel broadcasts",
            )
            items[0].feature = original_feature

        fail_owner = True
        assert_rank_error(
            lambda: encode_tp_images(*args), "A TP rank could not prepare"
        )
    finally:
        dist.destroy_process_group()


class TestQwenVLTPPreprocess(unittest.TestCase):
    def test_grid_and_pixels_match_huggingface(self):
        processor = Qwen2VLImageProcessor()
        for size in ((512, 512), (1020, 1024), (1024, 1028), (768, 2048)):
            with self.subTest(size=size):
                image = Image.new("RGB", size, (17, 31, 254))
                ImageDraw.Draw(image).rectangle(
                    (1, 19, size[0] // 3, size[1] * 2 // 3), fill=(230, 85, 6)
                )
                data = _encode_image(image, "PNG")
                source = inspect_compressed_image(data)
                grid, width = prepare_deferred_image(source, processor, {})
                original = processor(images=[image], return_tensors="pt", device="cpu")
                decoded = _decode_owner_image(source.data, torch.device("cpu"))
                deferred = processor(
                    images=[decoded], return_tensors="pt", device="cpu"
                )
                torch.testing.assert_close(
                    grid, original.image_grid_thw, rtol=0, atol=0
                )
                self.assertEqual(width, original.pixel_values.shape[1])
                torch.testing.assert_close(
                    deferred.pixel_values, original.pixel_values, rtol=0, atol=0
                )

    def test_deferred_jpeg_keeps_compressed_bytes_and_rejects_truncation(self):
        processor = Qwen2VLImageProcessor()
        data = _encode_image(Image.new("RGB", (560, 560), (8, 16, 32)), "JPEG")
        source = inspect_compressed_image(data)
        self.assertIs(source.data, data)
        self.assertEqual(source.size, (560, 560))
        grid, width = prepare_deferred_image(source, processor, {})
        decoded = _decode_owner_image(data, torch.device("cpu"))
        native = processor(images=[decoded], return_tensors="pt", device="cpu")
        self.assertEqual(width, native.pixel_values.shape[1])
        torch.testing.assert_close(grid, native.image_grid_thw)
        with self.assertRaisesRegex(ValueError, "Could not load image"):
            inspect_compressed_image(data[:-64])

    def test_prepare_deferred_image_uses_public_attrs_and_validates_kwargs(self):
        data = _encode_image(Image.new("RGB", (512, 512), (10, 20, 30)), "PNG")
        source = inspect_compressed_image(data)

        # Fake processor has none of Transformers' private kwargs helpers.
        fake_processor = SimpleNamespace(
            do_convert_rgb=True,
            do_resize=True,
            patch_size=16,
            merge_size=2,
            temporal_patch_size=2,
            size={"shortest_edge": 32 * 32, "longest_edge": 256 * 256},
        )
        grid, width = prepare_deferred_image(
            source, fake_processor, {"device": "cuda:0"}
        )
        self.assertEqual(grid.tolist(), [[1, 16, 16]])
        self.assertEqual(width, 3 * 2 * 16 * 16)

        # Unknown kwargs and ambiguous/invalid bounds fall back by returning None.
        self.assertIsNone(
            prepare_deferred_image(source, fake_processor, {"unsupported_flag": True})
        )
        self.assertIsNone(
            prepare_deferred_image(
                source,
                fake_processor,
                {
                    "size": {"shortest_edge": 32 * 32, "longest_edge": 128 * 128},
                    "min_pixels": 32 * 32,
                },
            )
        )
        self.assertIsNone(
            prepare_deferred_image(
                source,
                fake_processor,
                {"min_pixels": 256 * 256, "max_pixels": 64 * 64},
            )
        )
        self.assertIsNone(
            prepare_deferred_image(source, fake_processor, {"min_pixels": 0})
        )

        # min_pixels/max_pixels overrides match HuggingFace Qwen2VLImageProcessor.
        hf_processor = Qwen2VLImageProcessor(
            patch_size=16,
            temporal_patch_size=2,
            merge_size=2,
            size={"shortest_edge": 32 * 32, "longest_edge": 512 * 512},
        )
        overrides = {"min_pixels": 32 * 32, "max_pixels": 128 * 128}
        override_grid, override_width = prepare_deferred_image(
            source, hf_processor, overrides
        )
        native = hf_processor(
            images=[Image.open(BytesIO(data))],
            return_tensors="pt",
            device="cpu",
            **overrides,
        )
        torch.testing.assert_close(override_grid, native.image_grid_thw, rtol=0, atol=0)
        self.assertEqual(override_width, native.pixel_values.shape[1])

    def test_flush_owner_chunk_groups_same_shape_uint8_tensors(self):
        calls = []

        def fake_processor(*, images, return_tensors, device, **kwargs):
            calls.append(len(images))
            rows = [2 for _ in images]
            pixels = torch.cat(
                [torch.full((2, 4), float(im[0, 0, 0])) for im in images], dim=0
            )
            grids = torch.tensor([[1, 1, 2]] * len(images), dtype=torch.long)
            return {"pixel_values": pixels, "image_grid_thw": grids}

        items = [
            SimpleNamespace(image_grid_thw=torch.tensor([[1, 1, 2]], dtype=torch.long))
            for _ in range(3)
        ]
        images = [
            torch.full((3, 8, 8), 1, dtype=torch.uint8),
            torch.full((3, 8, 8), 2, dtype=torch.uint8),
            torch.full((3, 12, 8), 3, dtype=torch.uint8),
        ]
        targets = [torch.empty((2, 4), dtype=torch.bfloat16) for _ in range(3)]
        _flush_owner_chunk(fake_processor, items, images, targets, {}, "cpu")
        self.assertEqual(calls, [2, 1])
        self.assertEqual([float(t[0, 0]) for t in targets], [1.0, 2.0, 3.0])

    def test_sync_packed_pixels_paths(self):
        # Equal-row fast path uses all_gather_into_tensor directly.
        packed = torch.zeros((4, 2))
        spans = packed.split([2, 2])
        calls = []

        class _CudaFakeTensor:
            def __init__(self, shape):
                self.shape = shape
                self.is_cuda = True
                self.device = torch.device("cpu")
                self.dtype = torch.float32

        class _EqualGroup:
            world_size = 2
            rank_in_group = 0

            def all_gather_into_tensor(self, out, inp):
                calls.append(("all_gather_into_tensor", out.shape, inp.shape))

            def broadcast(self, tensor, src=0):
                calls.append(("broadcast", src))

        _sync_packed_pixels(_CudaFakeTensor((4, 2)), spans, [2, 2], _EqualGroup())
        self.assertEqual(calls, [("all_gather_into_tensor", (4, 2), (2, 2))])

        # Unequal rows fall back to broadcast when no pynccl all_gatherv or CUDA tensor.
        calls.clear()
        _sync_packed_pixels(packed, spans, [3, 1], _EqualGroup())
        self.assertEqual(calls, [("broadcast", 0), ("broadcast", 1)])

    def test_compressed_pixels_bypass_tensor_shm_transport(self):
        data = _encode_image(Image.new("RGB", (64, 64)), "PNG")
        item = MultimodalDataItem(modality=Modality.IMAGE, feature=data)
        request = SimpleNamespace(
            mm_inputs=SimpleNamespace(mm_items=[item], shm_model_specific_data=False)
        )
        with (
            patch(
                "sglang.srt.managers.mm_utils._get_is_default_transport",
                return_value=False,
            ),
            patch(
                "sglang.srt.managers.mm_utils.get_serving",
                return_value=SimpleNamespace(skip_tokenizer_init=False),
            ),
            patch("sglang.srt.managers.mm_utils._wrap_shm_or_inline") as wrap,
        ):
            wrap_shm_features(request)
        wrap.assert_not_called()
        wire = msgspec.msgpack.encode(item)
        restored = msgspec.msgpack.decode(wire, type=MultimodalDataItem)
        self.assertIsInstance(restored.feature, bytes)
        self.assertEqual(restored.feature, data)

    def test_cuda_ipc_only_wraps_preprocessed_tensors(self):
        data = _encode_image(Image.new("RGB", (64, 64)), "PNG")
        compressed = MultimodalDataItem(modality=Modality.IMAGE, feature=data)
        pixels = torch.zeros((4, 8))
        preprocessed = MultimodalDataItem(modality=Modality.IMAGE, feature=pixels)
        for index, item in enumerate((compressed, preprocessed), start=1):
            item.set_identity(bytes([index]) * 32)
        transport = MultimodalFeatureTransport(
            "cuda_ipc", base_gpu_id=0, skip_mm_pool=True
        )
        proxy = object()
        with patch.object(
            transport, "_wrap_tensor_for_cuda_ipc", return_value=proxy
        ) as wrap:
            transport.prepare_mm_items_for_transport([compressed, preprocessed])
        wrap.assert_called_once()
        self.assertIs(wrap.call_args.args[0], pixels)
        self.assertIs(compressed.feature, data)
        self.assertIs(preprocessed.feature, proxy)

    def test_vit_graph_miss_matches_captured_rotary_precision(self):
        from sglang.srt.models import qwen3_vl
        from sglang.srt.models.qwen3_vl import Qwen3VLMoeVisionModel

        pixels = torch.ones((4, 2), dtype=torch.bfloat16)
        cos = torch.tensor([[0.123456, 0.654321]]).expand(4, -1)
        sin = torch.tensor([[0.246813, 0.135792]]).expand(4, -1)
        cu_seqlens = torch.tensor([0, 4], dtype=torch.int32)
        geometry = SimpleNamespace(
            cu_seqlens=cu_seqlens,
            cu_seqlens_tuple=(0, 4),
            rotary_pos_emb_cos=cos,
            rotary_pos_emb_sin=sin,
        )
        observed = []

        def eager(x, geom, rotary_cos, rotary_sin):
            observed.append((rotary_cos, rotary_sin))
            return x

        # Both a cold layout and a capacity-rejected layout take this path.
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            vision = SimpleNamespace(
                use_bounded_cuda_graph=True,
                graph_runners=SimpleNamespace(
                    dtype=dtype, admit_tp_layout=lambda *args: False
                ),
                _forward_vision_blocks=eager,
            )
            with patch.object(
                qwen3_vl,
                "_prepare_graph_inputs_with_geometry",
                return_value=(pixels, geometry),
            ):
                result = Qwen3VLMoeVisionModel.forward_with_cuda_graph(
                    vision, pixels, torch.tensor([[1, 2, 2]])
                )
            self.assertIs(result, pixels)
            actual_cos, actual_sin = observed[-1]
            self.assertEqual(actual_cos.dtype, dtype)
            self.assertEqual(actual_sin.dtype, dtype)
            torch.testing.assert_close(actual_cos, cos.to(dtype), rtol=0, atol=0)
            torch.testing.assert_close(actual_sin, sin.to(dtype), rtol=0, atol=0)
        self.assertEqual(cos.dtype, torch.float32)
        self.assertEqual(sin.dtype, torch.float32)

    def test_rank_consensus_order_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            mp.spawn(_test_ranks, args=(rendezvous,), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
