"""Unit tests for Qwen3-VL / Qwen3.5 ViT temporal-patch chunking (sgl-project/sglang#59950).

When a long video's embedding fits `SGLANG_VLM_CACHE_SIZE_MB` (or runs on the
whole-video path), `Qwen3VLForConditionalGeneration._get_visual_feature` used to
upload all pixel rows at once and run the entire video in one `self.visual`
forward, causing CUDA OOM on both pixel materialization and ViT activations.

These CPU tests verify:
1. A real tiny `Qwen3VLMoeVisionModel` produces identical embeddings when a
   multi-temporal-patch video is chunked along `t` vs encoded in one call (both
   with DeepStack enabled for Qwen3-VL and disabled for Qwen3.5).
2. CPU-resident long videos slice pixels per chunk on CPU before calling
   `materialize_multimodal_features`, bounding both uploaded pixel rows and ViT
   patches per call.
3. Multi-image bursts pack into bounded calls, single oversized spatial images
   (`t == 1`) run alone, `SGLANG_MM_VIT_MAX_PATCHES_PER_CALL <= 0` disables
   chunking, and CUDA IPC borrowed proxies stay on the safe packed-slice path.
"""

import unittest
from unittest.mock import Mock, patch

import torch
from transformers import Qwen3VLVisionConfig

from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models import qwen3_vl
from sglang.srt.models.qwen3_vl import (
    _DEFAULT_VIT_MAX_PATCHES_PER_CALL,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeVisionModel,
    _plan_visual_patch_chunks,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.packed_pixels import (
    PACKED_PIXEL_PATCHES_KEY,
    make_packed_pixel_spec,
    pack_affine_pixel_patches,
)
from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy
from sglang.srt.runtime_context import get_parallel, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class _MockPPGroup:
    is_first_rank = True
    is_last_rank = True
    world_size = 1


class _RecordingVisual:
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        self.calls = []

    def __call__(self, pixel_values, *, grid_thw):
        self.calls.append((pixel_values.clone(), grid_thw.clone()))
        # Return deterministic merged-like output (4 patches -> 1 row) so callers
        # can check exact ordering and concatenation across chunks.
        return pixel_values.reshape(-1, 4, pixel_values.shape[-1]).mean(dim=1)


class _VisualOnlyModel(Qwen3VLForConditionalGeneration):
    """Lightweight subclass binding a test visual tower without `.__new__`."""

    def __init__(self, visual, *, use_data_parallel=False):
        torch.nn.Module.__init__(self)
        self.visual = visual
        self.use_data_parallel = use_data_parallel


class _MockTPGroup:
    world_size = 1
    rank_in_group = 0

    def all_reduce(self, tensor):
        return tensor

    def all_gather(self, tensor, dim=-1):
        return tensor


def _make_real_encoder_model(*, deepstack_visual_indexes):
    vision_cfg = Qwen3VLVisionConfig(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        in_channels=3,
        patch_size=2,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=32,
        num_position_embeddings=16,
        deepstack_visual_indexes=list(deepstack_visual_indexes),
    )
    visual = Qwen3VLMoeVisionModel(vision_cfg)
    with torch.no_grad():
        for name, param in visual.named_parameters():
            if "norm" in name and name.endswith("weight"):
                param.fill_(1.0)
            elif name.endswith("bias"):
                param.zero_()
            else:
                torch.nn.init.normal_(param, std=0.02)
    visual.eval()
    return _VisualOnlyModel(visual)


class TestQwen3VLVitTemporalChunking(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(
                model_path="dummy",
                mm_attention_backend="sdpa",
            ),
            role="test",
        )
        tp_group = _MockTPGroup()
        self.enterContext(
            get_parallel().override(
                pp_size=1,
                pp_rank=0,
                pp_group=_MockPPGroup(),
                tp_size=1,
                tp_rank=0,
                tp_group=tp_group,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_tp_group=tp_group,
                dp_size=1,
                dp_rank=0,
                attn_dp_size=1,
                attn_dp_rank=0,
            )
        )

    def test_plan_visual_patch_chunks_splits_long_video_and_packs_images(self):
        # 1-min 1312x736 video: grid [[30, 46, 82]], 3772 patches per temporal patch.
        chunks = _plan_visual_patch_chunks([1], [(30, 46, 82)], max_patches=32768)
        self.assertEqual([c[0][3] for c in chunks], [8, 8, 8, 6])
        self.assertEqual(
            [c[0][1] for c in chunks],
            [0, 8 * 3772, 16 * 3772, 24 * 3772],
        )
        self.assertTrue(
            all(sum(t * h * w for _, _, _, t, h, w in c) <= 32768 for c in chunks)
        )

        # Multi-image burst packs consecutive images up to the cap; a single
        # oversized t=1 image runs alone.
        chunks = _plan_visual_patch_chunks(
            [1, 1, 1, 1],
            [(1, 4, 4), (1, 4, 4), (1, 8, 8), (1, 4, 4)],
            max_patches=32,
        )
        self.assertEqual(
            [[(entry[0], entry[3], entry[4], entry[5]) for entry in c] for c in chunks],
            [
                [(0, 1, 4, 4), (1, 1, 4, 4)],
                [(2, 1, 8, 8)],
                [(3, 1, 4, 4)],
            ],
        )

        # A video whose single temporal patch exceeds max_patches splits down to
        # 1 temporal patch per call (never splitting inside a spatial frame).
        oversized_frame_chunks = _plan_visual_patch_chunks(
            [1], [(3, 8, 8)], max_patches=32
        )
        self.assertEqual(
            [[(e[1], e[3], e[4], e[5]) for e in c] for c in oversized_frame_chunks],
            [[(0, 1, 8, 8)], [(64, 1, 8, 8)], [(128, 1, 8, 8)]],
        )

    def test_real_vision_tower_chunked_video_matches_unchunked(self):
        """Real Qwen3VLMoeVisionModel outputs match when splitting a video row
        along `t`, both with DeepStack (Qwen3-VL) and without (Qwen3.5)."""
        torch.manual_seed(7)
        for deepstack_indexes in ([0], []):
            with self.subTest(deepstack=deepstack_indexes):
                model = _make_real_encoder_model(
                    deepstack_visual_indexes=deepstack_indexes
                )
                # Grid [[7, 4, 6]]: 7 temporal patches * 24 spatial patches = 168 patches.
                # patch_dim = in_channels * temporal_patch_size * patch_size^2 = 3 * 2 * 4 = 24.
                grid = torch.tensor([[7, 4, 6]], dtype=torch.int64)
                pixels = torch.randn(7 * 4 * 6, 24, dtype=torch.float32)
                item = MultimodalDataItem(
                    modality=Modality.VIDEO,
                    feature=pixels,
                    model_specific_data={"video_grid_thw": grid},
                )

                with envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(0):
                    with torch.no_grad():
                        expected = model.get_video_feature([item])

                # Cap at 50 patches => max_t = 50 // 24 = 2 => chunks of t = 2, 2, 2, 1.
                seen_grids = []

                def _record_grid(_module, _args, kwargs):
                    seen_grids.append(kwargs["grid_thw"].tolist())

                handle = model.visual.register_forward_pre_hook(
                    _record_grid, with_kwargs=True
                )
                try:
                    with envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(50):
                        with torch.no_grad():
                            actual = model.get_video_feature([item])
                finally:
                    handle.remove()

                self.assertEqual(
                    seen_grids,
                    [[[2, 4, 6]], [[2, 4, 6]], [[2, 4, 6]], [[1, 4, 6]]],
                )
                self.assertEqual(actual.shape, expected.shape)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_cpu_video_slices_pixels_per_chunk_without_full_upload(self):
        """Each ViT chunk uploads only its own temporal-patch slice through
        materialize_multimodal_features instead of uploading the whole video."""
        visual = _RecordingVisual()
        model = _VisualOnlyModel(visual)
        # Grid [[10, 2, 4]]: 10 temporal patches * 8 spatial patches = 80 patches.
        pixels = torch.arange(80 * 3, dtype=torch.float32).reshape(80, 3)
        item = MultimodalDataItem(
            modality=Modality.VIDEO,
            feature=pixels,
            model_specific_data={"video_grid_thw": torch.tensor([[10, 2, 4]])},
        )

        uploaded_rows = []
        real_materialize = qwen3_vl.materialize_multimodal_features

        def spy_materialize(features, **kwargs):
            uploaded_rows.append(sum(f.shape[0] for f in features))
            return real_materialize(features, **kwargs)

        with (
            envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(24),
            patch.object(
                qwen3_vl, "materialize_multimodal_features", side_effect=spy_materialize
            ),
        ):
            chunked_out = model.get_video_feature([item])

        # 24 // 8 = 3 temporal patches per call => t = 3, 3, 3, 1 (rows = 24, 24, 24, 8).
        self.assertEqual(uploaded_rows, [24, 24, 24, 8])
        self.assertEqual(
            [g.tolist() for _, g in visual.calls],
            [[[3, 2, 4]], [[3, 2, 4]], [[3, 2, 4]], [[1, 2, 4]]],
        )

        visual_full = _RecordingVisual()
        model_full = _VisualOnlyModel(visual_full)
        with envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(0):
            full_out = model_full.get_video_feature([item])
        self.assertEqual(len(visual_full.calls), 1)
        self.assertTrue(torch.equal(chunked_out, full_out))

    def test_multi_image_burst_and_oversized_single_image(self):
        visual = _RecordingVisual()
        model = _VisualOnlyModel(visual)
        items = [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=torch.full((16, 3), float(i)),
                model_specific_data={"image_grid_thw": torch.tensor([[1, 4, 4]])},
            )
            for i in range(3)
        ]

        # Cap 32 => images [0, 1] (32 patches) then [2] (16 patches).
        with envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(32):
            out = model.get_image_feature(items)
        self.assertEqual(
            [g.tolist() for _, g in visual.calls],
            [[[1, 4, 4], [1, 4, 4]], [[1, 4, 4]]],
        )
        self.assertEqual(out.shape, (12, 3))

        # Single t=1 image above cap runs once on the fast path.
        visual_single = _RecordingVisual()
        model_single = _VisualOnlyModel(visual_single)
        with envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(8):
            out_single = model_single.get_image_feature([items[0]])
        self.assertEqual(len(visual_single.calls), 1)
        self.assertEqual(out_single.shape, (4, 3))

    def test_packed_fallback_preserves_borrowed_cuda_ipc_offload(self):
        """When items cannot be CPU-sliced (e.g. non-tensor IPC proxy), the
        bounded path still chunks `self.visual` and preserves IPC offload."""
        visual = _RecordingVisual()
        model = _VisualOnlyModel(visual)
        packed_pixels = torch.arange(32 * 3, dtype=torch.float32).reshape(32, 3)
        ipc_items = [
            MultimodalDataItem(
                modality=Modality.VIDEO,
                feature=Mock(spec=CudaIpcTensorTransportProxy),
                model_specific_data={"video_grid_thw": torch.tensor([[4, 2, 4]])},
            )
        ]
        borrowed_sentinel = [object()]
        packed_ready = object()
        offload_mock = Mock()

        with (
            envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(16),
            patch.object(
                model,
                "_materialize_visual_items",
                return_value=(packed_pixels, borrowed_sentinel, packed_ready),
            ),
            patch.object(model, "_offload_packed_visual_inputs", offload_mock),
        ):
            out = model.get_video_feature(ipc_items)

        self.assertEqual(
            [g.tolist() for _, g in visual.calls],
            [[[2, 2, 4]], [[2, 2, 4]]],
        )
        self.assertEqual(out.shape, (8, 3))
        offload_mock.assert_called_once_with(
            packed_pixels, borrowed_sentinel, packed_ready
        )

    def test_tensor_item_with_extra_ipc_proxy_uses_materialize_path(self):
        """If `model_specific_data` carries a CudaIpcTensorTransportProxy even
        when `item.feature` is a Tensor, chunking routes through
        `_materialize_visual_items` so `item.reconstruct()` is not bypassed."""
        visual = _RecordingVisual()
        model = _VisualOnlyModel(visual)
        packed_pixels = torch.arange(32 * 3, dtype=torch.float32).reshape(32, 3)
        proxy_like = Mock(spec=CudaIpcTensorTransportProxy)
        item = MultimodalDataItem(
            modality=Modality.VIDEO,
            feature=packed_pixels,
            model_specific_data={
                "video_grid_thw": torch.tensor([[4, 2, 4]]),
                "extra_ipc_tensor": proxy_like,
            },
        )
        materialize_mock = Mock(return_value=(packed_pixels, [], None))

        with (
            envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(16),
            patch.object(model, "_materialize_visual_items", materialize_mock),
        ):
            out = model.get_video_feature([item])

        materialize_mock.assert_called_once()
        self.assertEqual(
            [g.tolist() for _, g in visual.calls],
            [[[2, 2, 4]], [[2, 2, 4]]],
        )
        self.assertEqual(out.shape, (8, 3))

    def test_packed_uint8_image_patches_unpack_per_chunk(self):
        """Lossless uint8-packed image items unpack per chunk on the CPU-slice
        path and match the unchunked output bit-for-bit."""
        lut = torch.linspace(-1.0, 1.0, 256, dtype=torch.float32).unsqueeze(0)
        spec = make_packed_pixel_spec(
            lut, channels=3, temporal_repeat=2, patch_elems=4
        )
        raw_indices = torch.randint(
            0, 256, (16, 3, 1, 4), generator=torch.Generator().manual_seed(11)
        )
        unpacked_img0 = (
            lut[0, raw_indices].expand(16, 3, 2, 4).reshape(16, 24).contiguous()
        )
        packed_img0 = pack_affine_pixel_patches(
            unpacked_img0,
            lut_target=lut,
            channels=3,
            temporal_repeat=2,
            patch_elems=4,
        )
        self.assertIsNotNone(packed_img0)
        unpacked_img1 = torch.linspace(-0.5, 0.5, 16 * 24, dtype=torch.float32).reshape(
            16, 24
        )
        items = [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=packed_img0,
                model_specific_data={
                    "image_grid_thw": torch.tensor([[1, 4, 4]]),
                    PACKED_PIXEL_PATCHES_KEY: spec,
                },
            ),
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=unpacked_img1,
                model_specific_data={"image_grid_thw": torch.tensor([[1, 4, 4]])},
            ),
        ]

        visual_chunked = _RecordingVisual()
        model_chunked = _VisualOnlyModel(visual_chunked)
        with envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(16):
            chunked_out = model_chunked.get_image_feature(items)

        visual_full = _RecordingVisual()
        model_full = _VisualOnlyModel(visual_full)
        with envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(0):
            full_out = model_full.get_image_feature(items)

        self.assertEqual(len(visual_chunked.calls), 2)
        self.assertEqual(len(visual_full.calls), 1)
        self.assertTrue(torch.equal(chunked_out, full_out))
        self.assertIn(PACKED_PIXEL_PATCHES_KEY, items[0].model_specific_data)

    def test_default_and_non_positive_max_patches_contract(self):
        """Unset env var matches the 40960 prefill image cap (keeping 5x 1080p
        images unsplit while splitting larger videos), and <= 0 disables chunking."""
        self.assertEqual(_DEFAULT_VIT_MAX_PATCHES_PER_CALL, 40960)

        # 5x 1080p Qwen-VL images (5 * 8160 = 40,800 patches) stay in one call.
        visual_five = _RecordingVisual()
        model_five = _VisualOnlyModel(visual_five)
        five_1080p = [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=torch.zeros((8160, 3), dtype=torch.float32),
                model_specific_data={"image_grid_thw": torch.tensor([[1, 68, 120]])},
            )
            for _ in range(5)
        ]
        with envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(None):
            out_five = model_five.get_image_feature(five_1080p)
        self.assertEqual(len(visual_five.calls), 1)
        self.assertEqual(out_five.shape, (10200, 3))

        # <= 0 disables whole-item ViT chunking even above the default ceiling.
        long_video = MultimodalDataItem(
            modality=Modality.VIDEO,
            feature=torch.zeros((12 * 68 * 60, 3), dtype=torch.float32),
            model_specific_data={"video_grid_thw": torch.tensor([[12, 68, 60]])},
        )
        for disabled_val in (0, -1):
            with (
                self.subTest(max_patches=disabled_val),
                envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(disabled_val),
            ):
                visual_disabled = _RecordingVisual()
                model_disabled = _VisualOnlyModel(visual_disabled)
                out_disabled = model_disabled.get_video_feature([long_video])
                self.assertEqual(len(visual_disabled.calls), 1)
                self.assertEqual(out_disabled.shape, (12240, 3))


if __name__ == "__main__":
    unittest.main()
