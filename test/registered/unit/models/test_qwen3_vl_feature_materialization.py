"""Regression tests for Qwen3-VL multimodal feature materialization."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.packed_pixels import (
    PACKED_PIXEL_PATCHES_KEY,
    has_packed_pixel_patches,
    make_packed_pixel_spec,
    materialize_pixel_features,
)
from sglang.srt.multimodal.transport.cuda_ipc import (
    BORROW_CUDA_IPC_FEATURE_KEY,
    CUDA_IPC_FEATURE_COPY_EVENT_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _RecordingVisual:
    device = torch.device("meta")
    dtype = torch.bfloat16

    def __init__(self):
        self.pixel_values = None
        self.grid_thw = None

    def __call__(self, pixel_values, *, grid_thw):
        self.pixel_values = pixel_values
        self.grid_thw = grid_thw
        return pixel_values


class TestQwen3VLFeatureMaterialization(CustomTestCase):
    def setUp(self):
        # The transport decision is read from the `mm` bag.
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="test")

    @staticmethod
    def _model(visual, *, use_data_parallel):
        model = Qwen3VLForConditionalGeneration.__new__(Qwen3VLForConditionalGeneration)
        torch.nn.Module.__init__(model)
        model.visual = visual
        model.use_data_parallel = use_data_parallel
        return model

    def test_retract_reprefill_waits_for_preserved_visual_input(self):
        visual = Mock()
        visual.device = torch.device("cuda:0")
        visual.dtype = torch.bfloat16
        visual.side_effect = lambda pixel_values, *, grid_thw: pixel_values
        model = self._model(visual, use_data_parallel=False)

        proxy = CudaIpcTensorTransportProxy.__new__(CudaIpcTensorTransportProxy)
        proxy.total_consumer_count = 1
        borrowed_feature = torch.ones(2, 3)
        packed_ready = Mock()
        host_ready = Mock()
        current_stream = Mock()
        copy_stream = Mock()
        proxy.reconstruct_on_target_device = Mock()
        proxy.borrow_on_target_device = Mock(return_value=borrowed_feature)
        proxy.release_borrowed_on_current_stream = Mock()
        proxy.release_without_reconstruction = Mock()
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=proxy,
            model_specific_data={BORROW_CUDA_IPC_FEATURE_KEY: True},
        )
        item.image_grid_thw = torch.tensor([[1, 1, 2]])

        with (
            patch(
                "sglang.srt.models.qwen3_vl.get_parallel",
                return_value=SimpleNamespace(tp_size=1),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.materialize_multimodal_features",
                side_effect=lambda features, **_kwargs: torch.cat(features),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.current_stream",
                return_value=current_stream,
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.Event",
                side_effect=(packed_ready, host_ready),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.Stream",
                return_value=copy_stream,
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.stream",
                return_value=nullcontext(),
            ),
        ):
            first = model.get_image_feature([item])
            second = model.get_image_feature([item])

        self.assertIsNot(item.feature, borrowed_feature)
        self.assertTrue(torch.equal(item.feature, borrowed_feature))
        self.assertTrue(torch.equal(first, second))
        proxy.reconstruct_on_target_device.assert_not_called()
        proxy.borrow_on_target_device.assert_called_once_with(0)
        proxy.release_borrowed_on_current_stream.assert_called_once_with()
        proxy.release_without_reconstruction.assert_not_called()
        packed_ready.record.assert_called_once_with(current_stream)
        copy_stream.wait_event.assert_called_once_with(packed_ready)
        host_ready.record.assert_called_once_with(copy_stream)
        current_stream.wait_event.assert_called_once_with(host_ready)
        self.assertEqual(visual.call_count, 2)

        MultimodalInputs(mm_items=[item]).release_features()

        proxy.release_without_reconstruction.assert_not_called()
        self.assertIsNone(item.feature)
        self.assertNotIn(CUDA_IPC_FEATURE_COPY_EVENT_KEY, item.model_specific_data)

    def test_retract_reprefill_clears_packed_metadata_on_borrowed_item(self):
        visual = Mock()
        visual.device = torch.device("cuda:0")
        visual.dtype = torch.bfloat16
        visual.side_effect = lambda pixel_values, *, grid_thw: pixel_values
        model = self._model(visual, use_data_parallel=False)

        lut = torch.linspace(-1.0, 1.0, 256, dtype=torch.bfloat16).unsqueeze(0)
        spec = make_packed_pixel_spec(lut, channels=3, temporal_repeat=2, patch_elems=1)
        packed_feature = torch.tensor(
            [[0, 64, 128], [192, 224, 255]], dtype=torch.uint8
        )
        expected = materialize_pixel_features(
            [
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=packed_feature,
                    model_specific_data={PACKED_PIXEL_PATCHES_KEY: spec},
                )
            ],
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )

        class _BorrowedProxy(CudaIpcTensorTransportProxy):
            def __init__(self, borrowed):
                self.total_consumer_count = 1
                self.reconstruct_on_target_device = Mock()
                self.borrow_on_target_device = Mock(return_value=borrowed)
                self.release_borrowed_on_current_stream = Mock()
                self.release_without_reconstruction = Mock()

        proxy = _BorrowedProxy(packed_feature)
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=proxy,
            model_specific_data={
                BORROW_CUDA_IPC_FEATURE_KEY: True,
                PACKED_PIXEL_PATCHES_KEY: spec,
            },
        )
        item.image_grid_thw = torch.tensor([[1, 1, 2]])

        with (
            patch(
                "sglang.srt.models.qwen3_vl.get_parallel",
                return_value=SimpleNamespace(tp_size=1),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.materialize_pixel_features",
                side_effect=lambda items, *, features=None, device, dtype: (
                    materialize_pixel_features(
                        items,
                        features=features,
                        device=torch.device("cpu"),
                        dtype=dtype,
                    )
                ),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.materialize_multimodal_features",
                side_effect=lambda features, **_kwargs: torch.cat(features),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.is_available",
                return_value=False,
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.current_stream",
                return_value=Mock(),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.Event",
                side_effect=(Mock(), Mock()),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.Stream",
                return_value=Mock(),
            ),
            patch(
                "sglang.srt.models.qwen3_vl.torch.cuda.stream",
                return_value=nullcontext(),
            ),
        ):
            first = model.get_image_feature([item])
            self.assertFalse(has_packed_pixel_patches(item))
            second = model.get_image_feature([item])

        self.assertTrue(torch.equal(first, expected))
        self.assertTrue(torch.equal(second, expected))
        MultimodalInputs(mm_items=[item]).release_features()

    def test_image_features_are_packed_on_the_visual_device(self):
        visual = _RecordingVisual()
        model = self._model(visual, use_data_parallel=False)
        items = [
            SimpleNamespace(
                feature=torch.ones(2, 3),
                image_grid_thw=torch.tensor([[1, 1, 2]]),
            ),
            SimpleNamespace(
                feature=torch.ones(1, 3),
                image_grid_thw=torch.tensor([[1, 1, 1]]),
            ),
        ]
        output = model.get_image_feature(items)

        self.assertIs(visual.pixel_values, output)
        self.assertEqual(output.shape, (3, 3))
        self.assertEqual(output.device, visual.device)
        self.assertEqual(output.dtype, visual.dtype)

    def test_video_features_are_packed_on_the_visual_device(self):
        visual = _RecordingVisual()
        model = self._model(visual, use_data_parallel=False)
        items = [
            SimpleNamespace(
                feature=torch.ones(3, 4),
                video_grid_thw=torch.tensor([[1, 1, 3]]),
            ),
            SimpleNamespace(
                feature=torch.ones(2, 4),
                video_grid_thw=torch.tensor([[1, 1, 2]]),
            ),
        ]
        output = model.get_video_feature(items)

        self.assertIs(visual.pixel_values, output)
        self.assertEqual(output.shape, (5, 4))
        self.assertEqual(output.device, visual.device)
        self.assertEqual(output.dtype, visual.dtype)
        self.assertTrue(
            torch.equal(visual.grid_thw, torch.tensor([[1, 1, 3], [1, 1, 2]]))
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
