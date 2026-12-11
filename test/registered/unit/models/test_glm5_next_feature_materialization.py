"""Regression tests for GLM-5-Next multimodal feature materialization."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.mm_schedule import _can_skip_pre_embed_feature_move
from sglang.srt.models import glm5_next
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _RecordingVisual:
    device = torch.device("cpu")
    dtype = torch.bfloat16

    def __call__(self, pixel_values, *, grid_thw):
        self.pixel_values = pixel_values
        self.grid_thw = grid_thw
        return pixel_values


def _item(feature, grid, *, video=False):
    key = "video_grid_thw" if video else "image_grid_thw"
    return SimpleNamespace(feature=feature, **{key: torch.tensor([grid])})


class TestGlm5NextFeatureMaterialization(CustomTestCase):
    @staticmethod
    def _model(visual, *, use_data_parallel=False):
        model = Glm5NextForConditionalGeneration.__new__(
            Glm5NextForConditionalGeneration
        )
        torch.nn.Module.__init__(model)
        model.visual = visual
        model.use_data_parallel = use_data_parallel
        return model

    def test_single_item_materializes_without_cat(self):
        visual = _RecordingVisual()
        model = self._model(visual)
        img, vid = torch.randn(4, 6), torch.randn(8, 6)
        mat_fn = glm5_next.materialize_multimodal_features

        with (
            patch("torch.cat", wraps=torch.cat) as mock_cat,
            patch.object(
                glm5_next, "materialize_multimodal_features", wraps=mat_fn
            ) as mock_mat,
        ):
            out_img = model.get_image_feature([_item(img, [1, 2, 2])])
            out_vid = model.get_video_feature([_item(vid, [2, 2, 2], video=True)])

        mock_cat.assert_not_called()
        self.assertEqual(mock_mat.call_count, 2)
        self.assertTrue(torch.equal(out_img, img.type(visual.dtype)))
        self.assertTrue(torch.equal(out_vid, vid.type(visual.dtype)))
        self.assertEqual(visual.grid_thw.tolist(), [[1, 2, 2], [1, 2, 2]])

    def test_multi_item_concatenation_matches_reference(self):
        visual = _RecordingVisual()
        model = self._model(visual)
        f0, f1 = torch.randn(4, 6), torch.randn(2, 6)
        out = model.get_image_feature([_item(f0, [1, 2, 2]), _item(f1, [1, 1, 2])])
        self.assertTrue(torch.equal(out, torch.cat([f0, f1], dim=0).type(visual.dtype)))
        self.assertEqual(visual.grid_thw.tolist(), [[1, 2, 2], [1, 1, 2]])

    def test_single_matching_item_reuses_buffer_zero_copy(self):
        visual = _RecordingVisual()
        model = self._model(visual)
        ready = torch.randn(4, 6, dtype=visual.dtype)
        non_contig = torch.randn(6, 4, dtype=visual.dtype).t()
        mat_fn = glm5_next.materialize_multimodal_features

        with (
            patch("torch.cat", wraps=torch.cat) as mock_cat,
            patch.object(
                glm5_next, "materialize_multimodal_features", wraps=mat_fn
            ) as mock_mat,
        ):
            reused = model.get_image_feature([_item(ready, [1, 2, 2])])
            mock_cat.assert_not_called()
            mock_mat.assert_not_called()
            self.assertEqual(reused.data_ptr(), ready.data_ptr())
            copied = model.get_image_feature([_item(non_contig, [1, 2, 2])])
            self.assertTrue(copied.is_contiguous())
            self.assertEqual(mock_mat.call_count, 1)

    def test_dp_path_defers_materialization_to_local_shard(self):
        visual = _RecordingVisual()
        model = self._model(visual, use_data_parallel=True)
        img0, img1 = torch.randn(4, 6), torch.randn(2, 6)
        vid0, vid1 = torch.randn(8, 6), torch.randn(6, 6)
        mat_fn = glm5_next.materialize_multimodal_features
        calls = []

        def fake_dp(vision_model, pixel_values, grid_thw_list, **kwargs):
            self.assertEqual(mock_mat.call_count, sum(calls))
            loader = kwargs["load_local_pixel_values"]
            if len(grid_thw_list) == 5:
                calls.append(2)
                return loader([0, 2, 3]), loader([1, 4])
            calls.append(1)
            return loader([1])

        with (
            patch("torch.cat", wraps=torch.cat) as mock_cat,
            patch.object(
                glm5_next, "materialize_multimodal_features", wraps=mat_fn
            ) as mock_mat,
            patch.object(
                glm5_next, "run_dp_sharded_mrope_vision_model", side_effect=fake_dp
            ) as mock_dp,
        ):
            local_img = model.get_image_feature(
                [_item(img0, [1, 2, 2]), _item(img1, [1, 1, 2])]
            )
            local_vid = model.get_video_feature([_item(vid0, [2, 2, 2], video=True)])
            rank0_vids, rank1_vids = model.get_video_feature(
                [
                    _item(vid0, [2, 2, 2], video=True),
                    _item(vid1, [3, 1, 2], video=True),
                ]
            )

        self.assertTrue(torch.equal(local_img, img1.type(visual.dtype)))
        self.assertTrue(torch.equal(local_vid, vid0[4:8].type(visual.dtype)))
        self.assertTrue(
            torch.equal(
                rank0_vids, torch.cat([vid0[0:4], vid1[0:4]], dim=0).type(visual.dtype)
            )
        )
        self.assertTrue(
            torch.equal(
                rank1_vids, torch.cat([vid0[4:8], vid1[4:6]], dim=0).type(visual.dtype)
            )
        )
        self.assertEqual(mock_mat.call_count, 4)
        self.assertTrue(
            all(
                t.dtype == torch.int64
                for call in mock_cat.call_args_list
                for t in call.args[0]
            )
        )
        for call in mock_dp.call_args_list:
            self.assertIsNone(call.args[1])
            self.assertEqual(call.kwargs["pixel_values_device"], visual.device)
            self.assertEqual(call.kwargs["pixel_values_dtype"], visual.dtype)

    def test_pre_embed_feature_move_is_deferred(self):
        model = self._model(_RecordingVisual())
        self.assertTrue(_can_skip_pre_embed_feature_move(model.get_image_feature))
        self.assertTrue(_can_skip_pre_embed_feature_move(model.get_video_feature))

    def test_dp_path_tp1_rejects_mismatched_item_rows(self):
        from sglang.srt.multimodal import mm_utils as mm_utils_mod

        visual = _RecordingVisual()
        model = self._model(visual, use_data_parallel=True)
        good_a, good_b = torch.randn(4, 6), torch.randn(2, 6)
        bad_a = torch.randn(5, 6)
        parallel = SimpleNamespace(attn_tp_size=1, attn_tp_rank=0)

        with patch.object(mm_utils_mod, "get_parallel", return_value=parallel):
            out = model.get_image_feature(
                [_item(good_a, [1, 2, 2]), _item(good_b, [1, 1, 2])]
            )
            self.assertTrue(
                torch.equal(out, torch.cat([good_a, good_b], dim=0).type(visual.dtype))
            )
            with self.assertRaisesRegex(ValueError, "does not match image_grid_thw"):
                model.get_image_feature(
                    [_item(bad_a, [1, 2, 2]), _item(good_b, [1, 1, 2])]
                )

    def test_detach_shm_features_clones_mmap_views_only(self):
        from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
        from sglang.srt.multimodal.modality import Modality

        base = torch.randn(6, 4)
        base._shm_mmap_backed = True
        view_done = base.reshape(3, 8)[:2]
        view_future = base.reshape(3, 8)[2:3]
        plain = torch.randn(2, 8)
        item_done = MultimodalDataItem(
            feature=view_done, modality=Modality.IMAGE, offsets=[(0, 3)]
        )
        item_future = MultimodalDataItem(
            feature=view_future, modality=Modality.IMAGE, offsets=[(10, 15)]
        )
        item_plain = MultimodalDataItem(feature=plain, modality=Modality.IMAGE)
        mm_inputs = MultimodalInputs(mm_items=[item_done, item_future, item_plain])

        # Chunk 1 ending at token 8 detaches completed items but keeps future chunks.
        mm_inputs.detach_shm_features(max_token_pos=8)

        self.assertIsNot(item_done.feature, view_done)
        self.assertNotEqual(item_done.feature.data_ptr(), view_done.data_ptr())
        self.assertIsNone(item_done.feature._base)
        self.assertFalse(getattr(item_done.feature, "_shm_mmap_backed", False))
        self.assertTrue(torch.equal(item_done.feature, view_done))
        self.assertIs(item_future.feature, view_future)
        self.assertIs(item_plain.feature, plain)
        self.assertEqual(item_plain.feature.data_ptr(), plain.data_ptr())

        # Final chunk / turn completion detaches remaining future items.
        mm_inputs.detach_shm_features(max_token_pos=16)
        self.assertIsNot(item_future.feature, view_future)
        self.assertIsNone(item_future.feature._base)
        self.assertTrue(torch.equal(item_future.feature, view_future))

    def test_mm_input_validator_rejects_mismatched_rows_before_forward(self):
        from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
        from sglang.srt.multimodal.mm_input_validation import (
            ValidatesMultimodalInputs,
        )
        from sglang.srt.multimodal.modality import Modality
        from sglang.srt.multimodal.transport.cuda_ipc import (
            CudaIpcTensorTransportProxy,
        )

        self.assertTrue(
            issubclass(Glm5NextForConditionalGeneration, ValidatesMultimodalInputs)
        )
        hf_cfg = SimpleNamespace(
            vision_config=SimpleNamespace(
                in_channels=3, temporal_patch_size=2, patch_size=1
            )
        )
        validator = Glm5NextForConditionalGeneration.build_mm_input_validator(hf_cfg)
        self.assertIsNotNone(validator)
        good_item = MultimodalDataItem(
            feature=torch.randn(4, 6),
            modality=Modality.IMAGE,
            model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
        )
        validator(MultimodalInputs(mm_items=[good_item]))

        ipc_good = CudaIpcTensorTransportProxy.__new__(CudaIpcTensorTransportProxy)
        ipc_good.proxy_state = {"ipc_extra": {"recons_shape": (4, 6)}}
        validator(
            MultimodalInputs(
                mm_items=[
                    MultimodalDataItem(
                        feature=ipc_good,
                        modality=Modality.IMAGE,
                        model_specific_data={
                            "image_grid_thw": torch.tensor([[1, 2, 2]])
                        },
                    )
                ]
            )
        )

        ipc_bad = CudaIpcTensorTransportProxy.__new__(CudaIpcTensorTransportProxy)
        ipc_bad.proxy_state = {"ipc_extra": {"recons_shape": (5, 6)}}
        for label, item, pattern in (
            (
                "row_mismatch",
                MultimodalDataItem(
                    feature=torch.randn(5, 6),
                    modality=Modality.IMAGE,
                    model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
                ),
                "does not match image_grid_thw",
            ),
            (
                "ipc_row_mismatch",
                MultimodalDataItem(
                    feature=ipc_bad,
                    modality=Modality.IMAGE,
                    model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
                ),
                "does not match image_grid_thw",
            ),
            (
                "patch_width_mismatch",
                MultimodalDataItem(
                    feature=torch.randn(4, 8),
                    modality=Modality.IMAGE,
                    model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
                ),
                "patch width",
            ),
            (
                "zero_dim_grid",
                MultimodalDataItem(
                    feature=torch.randn(0, 6),
                    modality=Modality.IMAGE,
                    model_specific_data={"image_grid_thw": torch.tensor([[0, 2, 2]])},
                ),
                "Non-positive dimension",
            ),
        ):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, pattern):
                validator(MultimodalInputs(mm_items=[item]))


if __name__ == "__main__":
    unittest.main()
