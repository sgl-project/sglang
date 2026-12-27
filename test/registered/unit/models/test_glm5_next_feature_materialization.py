"""Regression tests for GLM-5-Next multimodal feature materialization."""

import copy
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


class _StubGlm5NextModel(Glm5NextForConditionalGeneration):
    def __init__(self, visual, *, use_data_parallel=False):
        torch.nn.Module.__init__(self)
        self.visual = visual
        self.use_data_parallel = use_data_parallel


class TestGlm5NextFeatureMaterialization(CustomTestCase):
    @staticmethod
    def _model(visual, *, use_data_parallel=False):
        return _StubGlm5NextModel(visual, use_data_parallel=use_data_parallel)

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
        # _can_skip_pre_embed_feature_move matches owner.__class__.__name__.
        model_cls = type(
            Glm5NextForConditionalGeneration.__name__, (_StubGlm5NextModel,), {}
        )
        model = model_cls(_RecordingVisual())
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
            with self.assertRaisesRegex(ValueError, "expected integer torch.Tensor"):
                model.get_image_feature([_item(good_a, [1.5, 2.0, 2.0])])
            with self.assertRaisesRegex(ValueError, "Non-positive dimension"):
                model.get_image_feature([_item(good_a, [-1, -2, 2])])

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

        def _cuda_ipc_proxy(shape):
            tensor = torch.empty(shape)
            return CudaIpcTensorTransportProxy(
                data=tensor,
                info_data=tensor,
                pool_ipc_handle=None,
                pool_byte_offset=0,
                ready_byte_offset=0,
                ack_byte_offset=0,
                generation=0,
                total_consumer_count=1,
                use_pool_handle_cache=False,
            )

        ipc_good = _cuda_ipc_proxy((4, 6))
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

        ipc_bad = _cuda_ipc_proxy((5, 6))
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
            (
                "float_grid",
                MultimodalDataItem(
                    feature=torch.randn(4, 6),
                    modality=Modality.IMAGE,
                    model_specific_data={
                        "image_grid_thw": torch.tensor([[1.5, 2.0, 2.0]])
                    },
                ),
                "expected integer torch.Tensor",
            ),
            (
                "bool_grid",
                MultimodalDataItem(
                    feature=torch.randn(1, 6),
                    modality=Modality.IMAGE,
                    model_specific_data={
                        "image_grid_thw": torch.tensor([[True, True, True]])
                    },
                ),
                "expected integer torch.Tensor",
            ),
            (
                "complex_grid",
                MultimodalDataItem(
                    feature=torch.randn(4, 6),
                    modality=Modality.IMAGE,
                    model_specific_data={
                        "image_grid_thw": torch.tensor(
                            [[1 + 0j, 2 + 0j, 2 + 0j]], dtype=torch.complex64
                        )
                    },
                ),
                "expected integer torch.Tensor",
            ),
            (
                "negative_dim_grid",
                MultimodalDataItem(
                    feature=torch.randn(4, 6),
                    modality=Modality.IMAGE,
                    model_specific_data={"image_grid_thw": torch.tensor([[-1, -2, 2]])},
                ),
                "Non-positive dimension",
            ),
        ):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, pattern):
                validator(MultimodalInputs(mm_items=[item]))

    def test_non_dp_paths_skip_unit_span_metadata(self):
        visual = _RecordingVisual()
        model = self._model(visual, use_data_parallel=False)
        img = torch.randn(4, 6)
        vid_single = torch.randn(4, 6)
        vid_multi = torch.randn(8, 6)
        grid_single = torch.tensor([[1, 2, 2]])

        with patch.object(
            Glm5NextForConditionalGeneration,
            "_build_item_unit_spans",
            side_effect=AssertionError("non-DP path must not build unit spans"),
        ):
            model.get_image_feature([_item(img, [1, 2, 2])])
            self.assertEqual(visual.grid_thw.tolist(), [[1, 2, 2]])

            single_vid_item = SimpleNamespace(
                feature=vid_single, video_grid_thw=grid_single
            )
            model.get_video_feature([single_vid_item])
            self.assertIs(visual.grid_thw, grid_single)

            model.get_video_feature([_item(vid_multi, [2, 2, 2], video=True)])
            self.assertEqual(visual.grid_thw.tolist(), [[1, 2, 2], [1, 2, 2]])

            with self.assertRaisesRegex(ValueError, "does not match image_grid_thw"):
                model.get_image_feature([_item(torch.randn(5, 6), [1, 2, 2])])
            with self.assertRaisesRegex(ValueError, "expected integer torch.Tensor"):
                model.get_image_feature([_item(img, [1.5, 2.0, 2.0])])
            with self.assertRaisesRegex(ValueError, "Non-positive dimension"):
                model.get_image_feature([_item(img, [-1, -2, 2])])

    @staticmethod
    def _mm_processor(mm_input_validator):
        from sglang.srt.managers.scheduler_components.mm_request_processor import (
            MultimodalRequestProcessor,
        )

        return MultimodalRequestProcessor(mm_input_validator=mm_input_validator)

    def test_ingress_validation_reused_for_unchanged_items_and_rechecked_on_mutation(
        self,
    ):
        from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
        from sglang.srt.multimodal.modality import Modality

        hf_cfg = SimpleNamespace(
            vision_config=SimpleNamespace(
                in_channels=3, temporal_patch_size=2, patch_size=1
            )
        )
        validator = Glm5NextForConditionalGeneration.build_mm_input_validator(hf_cfg)
        grid = torch.tensor([[1, 2, 2]])
        feat = torch.randn(4, 6)
        item = MultimodalDataItem(
            feature=feat,
            modality=Modality.IMAGE,
            model_specific_data={"image_grid_thw": grid},
        )
        identity_before = item.cache_key
        validator(MultimodalInputs(mm_items=[item]))
        self.assertEqual(set(item.model_specific_data.keys()), {"image_grid_thw"})
        item.clear_identity()
        self.assertEqual(item.cache_key, identity_before)
        # Ensure pickling for PP relay does not fail on cached __dict__ state.
        import pickle

        unpickled = pickle.loads(pickle.dumps(item))
        self.assertEqual(unpickled.image_grid_thw.tolist(), [[1, 2, 2]])

        visual = _RecordingVisual()
        non_dp_model = self._model(visual, use_data_parallel=False)
        dp_model = self._model(visual, use_data_parallel=True)

        with patch.object(
            Glm5NextForConditionalGeneration,
            "_validate_item_grid_and_feature",
            side_effect=AssertionError("unchanged prevalidated item must skip recheck"),
        ):
            out = non_dp_model.get_image_feature([item])
            self.assertTrue(torch.equal(out, feat.type(visual.dtype)))
            with patch.object(
                glm5_next,
                "run_dp_sharded_mrope_vision_model",
                side_effect=lambda _v, _p, _g, **kw: kw["load_local_pixel_values"]([0]),
            ):
                dp_out = dp_model.get_image_feature([item])
                self.assertTrue(torch.equal(dp_out, feat.type(visual.dtype)))

        # Copy+slice (as in _expand_mm_items) drops __dict__ and re-validates.
        sliced_copy = copy.copy(item)
        sliced_copy.feature = feat[:3]
        with self.assertRaisesRegex(ValueError, "does not match image_grid_thw"):
            non_dp_model.get_image_feature([sliced_copy])

        # In-place feature slice with signature still present must fail row-count check.
        item.feature = feat[:3]
        with self.assertRaisesRegex(ValueError, "does not match image_grid_thw"):
            non_dp_model.get_image_feature([item])
        item.feature = feat

        # In-place grid replacement with signature still present must fail identity check.
        item.model_specific_data = {"image_grid_thw": torch.tensor([[-1, -2, 2]])}
        with self.assertRaisesRegex(ValueError, "Non-positive dimension"):
            non_dp_model.get_image_feature([item])
        item.model_specific_data = {"image_grid_thw": grid}

        # In-place mutation bumps grid._version and invalidates the cached signature.
        grid[0, 0] = -1
        grid[0, 1] = -2
        with self.assertRaisesRegex(ValueError, "Non-positive dimension"):
            non_dp_model.get_image_feature([item])
        with self.assertRaisesRegex(ValueError, "Non-positive dimension"):
            dp_model.get_image_feature([item])

    def test_ingress_validation_handles_inference_mode_grid_tensors(self):
        from array import array

        from sglang.srt.managers.io_struct import (
            MMInputsProcessError,
            TokenizedGenerateReqInput,
        )
        from sglang.srt.managers.req_types import (
            MultimodalDataItem,
            MultimodalInputs,
            MultimodalProcessorOutput,
        )
        from sglang.srt.multimodal.modality import Modality
        from sglang.srt.sampling.sampling_params import SamplingParams

        hf_cfg = SimpleNamespace(
            vision_config=SimpleNamespace(
                in_channels=3, temporal_patch_size=2, patch_size=1
            )
        )
        validator = Glm5NextForConditionalGeneration.build_mm_input_validator(hf_cfg)
        processor = self._mm_processor(validator)

        with torch.inference_mode():
            img_grid = torch.tensor([[1, 2, 2]])
            img_feat = torch.randn(4, 6)
            vid_grid = torch.tensor([[2, 2, 2]])
            vid_feat = torch.randn(8, 6)
            bad_grid = torch.tensor([[0, 2, 2]])

        self.assertTrue(img_grid.is_inference())
        self.assertTrue(vid_grid.is_inference())

        img_item = MultimodalDataItem(
            feature=img_feat,
            modality=Modality.IMAGE,
            model_specific_data={"image_grid_thw": img_grid},
        )
        vid_item = MultimodalDataItem(
            feature=vid_feat,
            modality=Modality.VIDEO,
            model_specific_data={"video_grid_thw": vid_grid},
        )
        mm_out = MultimodalProcessorOutput(mm_items=[img_item, vid_item])
        req = TokenizedGenerateReqInput(
            rid="inference-mode-mm",
            input_text="describe",
            input_ids=array("q", [1, 2, 3]),
            input_embeds=None,
            mm_inputs=mm_out,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=4),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            bootstrap_port=1,
        )

        with patch(
            "sglang.srt.managers.scheduler_components.mm_request_processor.get_parallel",
            return_value=SimpleNamespace(attn_dp_enabled=False, tp_size=1),
        ):
            processor.prepare_features([req])

        self.assertIs(req.mm_inputs, mm_out)
        self.assertNotIsInstance(req.mm_inputs, MMInputsProcessError)
        self.assertNotIn(
            glm5_next._VALIDATED_GRID_SIGNATURE_ATTR,
            img_item.__dict__,
        )
        self.assertNotIn(
            glm5_next._VALIDATED_GRID_SIGNATURE_ATTR,
            vid_item.__dict__,
        )

        # Both non-DP and DP encoder paths accept inference-mode grids cleanly.
        visual = _RecordingVisual()
        non_dp_model = self._model(visual, use_data_parallel=False)
        dp_model = self._model(visual, use_data_parallel=True)

        out = non_dp_model.get_image_feature([img_item])
        self.assertTrue(torch.equal(out, img_feat.type(visual.dtype)))
        vid_out = non_dp_model.get_video_feature([vid_item])
        self.assertTrue(torch.equal(vid_out, vid_feat.type(visual.dtype)))
        with patch.object(
            glm5_next,
            "run_dp_sharded_mrope_vision_model",
            side_effect=lambda _v, _p, _g, **kw: kw["load_local_pixel_values"]([0]),
        ):
            dp_out = dp_model.get_image_feature([img_item])
            self.assertTrue(torch.equal(dp_out, img_feat.type(visual.dtype)))

        # Malformed inference-mode grids are still rejected.
        bad_item = MultimodalDataItem(
            feature=torch.randn(0, 6),
            modality=Modality.IMAGE,
            model_specific_data={"image_grid_thw": bad_grid},
        )
        with self.assertRaisesRegex(ValueError, "Non-positive dimension"):
            validator(MultimodalInputs(mm_items=[bad_item]))

        # Replacing a pre-validated normal grid with an inference tensor invalidates cache safely.
        normal_grid = torch.tensor([[1, 2, 2]])
        reused_item = MultimodalDataItem(
            feature=torch.randn(4, 6),
            modality=Modality.IMAGE,
            model_specific_data={"image_grid_thw": normal_grid},
        )
        validator(MultimodalInputs(mm_items=[reused_item]))
        self.assertIn(glm5_next._VALIDATED_GRID_SIGNATURE_ATTR, reused_item.__dict__)
        reused_item.model_specific_data = {"image_grid_thw": img_grid}
        self.assertFalse(
            Glm5NextForConditionalGeneration._has_valid_grid_signature(
                reused_item, "image_grid_thw", reused_item.feature, img_grid
            )
        )
        # Re-validating with an inference tensor clears the stale signature.
        validator(MultimodalInputs(mm_items=[reused_item]))
        self.assertNotIn(glm5_next._VALIDATED_GRID_SIGNATURE_ATTR, reused_item.__dict__)

    def test_prepare_features_returns_early_for_text_only_batch(self):
        from array import array

        from sglang.srt.managers.io_struct import (
            BatchTokenizedGenerateReqInput,
            TokenizedGenerateReqInput,
        )
        from sglang.srt.managers.req_types import (
            MultimodalDataItem,
            MultimodalProcessorOutput,
        )
        from sglang.srt.multimodal.modality import Modality
        from sglang.srt.sampling.sampling_params import SamplingParams

        def _make_req(rid: str, mm_inputs=None):
            return TokenizedGenerateReqInput(
                rid=rid,
                input_text="hello",
                input_ids=array("q", [1, 2, 3]),
                input_embeds=None,
                mm_inputs=mm_inputs,
                token_type_ids=None,
                sampling_params=SamplingParams(max_new_tokens=4),
                return_logprob=False,
                logprob_start_len=-1,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
                bootstrap_port=1,
            )

        called = []
        processor = self._mm_processor(lambda mm: called.append(mm))
        text_req = _make_req("text-only")
        text_batch = BatchTokenizedGenerateReqInput(
            batch=[_make_req("batch-text-1"), _make_req("batch-text-2")]
        )

        with (
            patch(
                "sglang.srt.managers.scheduler_components.mm_request_processor.classify_shm_features",
                side_effect=AssertionError(
                    "text-only batch must skip classify_shm_features"
                ),
            ),
            patch(
                "sglang.srt.managers.scheduler_components.mm_request_processor.torch.zeros",
                side_effect=AssertionError("text-only batch must return early"),
            ),
        ):
            processor.prepare_features([text_req, text_batch])

        self.assertEqual(called, [])
        self.assertIsNone(text_req.mm_inputs)

        # Mixed batch filters out text requests before classify_shm_features and validation.
        mm_out = MultimodalProcessorOutput(
            mm_items=[
                MultimodalDataItem(
                    feature=torch.randn(4, 6),
                    modality=Modality.IMAGE,
                    model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
                )
            ]
        )
        mm_req = _make_req("mm-1", mm_inputs=mm_out)
        seen_classify_shm = []

        def fake_classify_shm(reqs):
            seen_classify_shm.append([r.rid for r in reqs])
            return False, False

        with (
            patch(
                "sglang.srt.managers.scheduler_components.mm_request_processor.classify_shm_features",
                side_effect=fake_classify_shm,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.mm_request_processor.get_parallel",
                return_value=SimpleNamespace(attn_dp_enabled=False, tp_size=1),
            ),
        ):
            processor.prepare_features(
                [text_req, BatchTokenizedGenerateReqInput(batch=[text_req, mm_req])]
            )

        self.assertEqual(seen_classify_shm, [["mm-1"]])
        self.assertEqual(called, [mm_out])

    def test_session_append_with_bos_rejects_mm_input_process_error(self):
        from array import array
        from http import HTTPStatus

        from sglang.srt.managers.io_struct import (
            MMInputsProcessError,
            SessionParams,
            TokenizedGenerateReqInput,
        )
        from sglang.srt.managers.req import FINISH_ABORT, Req
        from sglang.srt.managers.req_types import (
            MultimodalDataItem,
            MultimodalProcessorOutput,
        )
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.multimodal.modality import Modality
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.session.session_controller import Session
        from sglang.test.test_utils import enter_scope, published_topology

        enter_scope(self, published_topology())
        hf_cfg = SimpleNamespace(
            vision_config=SimpleNamespace(
                in_channels=3, temporal_patch_size=2, patch_size=1
            )
        )
        processor = self._mm_processor(
            Glm5NextForConditionalGeneration.build_mm_input_validator(hf_cfg)
        )

        bad_item = MultimodalDataItem(
            feature=torch.randn(4, 8),
            modality=Modality.IMAGE,
            model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
        )
        recv_req = TokenizedGenerateReqInput(
            rid="turn-2",
            input_text="append",
            input_ids=array("q", [1, 7, 8]),
            input_embeds=None,
            mm_inputs=MultimodalProcessorOutput(mm_items=[bad_item]),
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=4),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            session_params=SessionParams(id="sess-1", rid="turn-1"),
            bootstrap_port=1,
        )
        with patch(
            "sglang.srt.managers.scheduler_components.mm_request_processor.get_parallel",
            return_value=SimpleNamespace(attn_dp_enabled=False, tp_size=1),
        ):
            processor.prepare_features([recv_req])
        self.assertIsInstance(recv_req.mm_inputs, MMInputsProcessError)

        # Direct _strip_bos_token also ignores MMInputsProcessError without raising.
        direct_req = TokenizedGenerateReqInput(
            rid="direct",
            input_text="append",
            input_ids=array("q", [1, 7, 8]),
            input_embeds=None,
            mm_inputs=recv_req.mm_inputs,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=4),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            bootstrap_port=1,
        )
        Session._strip_bos_token(direct_req, SimpleNamespace(bos_token_id=1))
        self.assertEqual(list(direct_req.input_ids), [7, 8])

        session = Session(capacity_of_str_len=0, session_id="sess-1")
        prev_req = Req(
            rid="turn-1",
            origin_input_text="hi",
            origin_input_ids=array("q", [1, 2, 3]),
            sampling_params=SamplingParams(max_new_tokens=4),
            vocab_size=128,
        )
        prev_req.finished_reason = SimpleNamespace()
        session.turns["turn-1"] = prev_req

        queued = []
        flushed = []

        class _SessionAbortScheduler(Scheduler):
            def __init__(self):
                self.session_controller = {"sess-1": session}
                self.enable_session_radix_cache = False
                self.model_config = SimpleNamespace(
                    hf_eos_token_id=None, vocab_size=128, token_id_vocab_size=128
                )
                self.metrics_reporter = SimpleNamespace(enable_metrics=False)
                self.kv_events_publisher = SimpleNamespace(
                    enable_kv_cache_events=False, storage_publishes_kv_events=False
                )
                self.tokenizer = SimpleNamespace(bos_token_id=1)
                self.dllm_config = None
                self._linker_ingress_pending = [object()]
                self._flush_linker_ingress_batch = lambda: flushed.append(True)
                self._maybe_namespace_elastic_radix_cache = lambda req: None
                self.init_req_max_new_tokens = lambda req: None
                self._add_request_to_queue = queued.append

        scheduler = _SessionAbortScheduler()

        with get_parallel().override(tp_rank=0):
            scheduler.handle_generate_request(recv_req)

        (req,) = queued
        self.assertIsInstance(req.to_finish, FINISH_ABORT)
        self.assertEqual(req.to_finish.status_code, HTTPStatus.INTERNAL_SERVER_ERROR)
        self.assertEqual(req.to_finish.err_type, "InternalServerError")
        self.assertIn("Failed to prepare multimodal features", req.to_finish.message)
        # Preserve MMInputsProcessError on recv_req for PP relay and flush linker batch.
        self.assertIsInstance(recv_req.mm_inputs, MMInputsProcessError)
        self.assertEqual(flushed, [True])


if __name__ == "__main__":
    unittest.main()
