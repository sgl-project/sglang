"""CPU coverage for mRoPE position and DP vision-encoder helpers."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.multimodal.mm_utils import (
    _pad_mrope_vision_embeddings_for_tp_gather,
    iter_frame_bounded_image_batches,
    run_dp_sharded_mrope_vision_model,
    run_dp_sharded_vision_model_on_items,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.mrope_rope_index import (
    get_image_mrope_positions,
    get_rope_index,
)
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    DP_ENCODER_RANK_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _RecordingGather:
    def __init__(self):
        self.input = None

    def all_gather(self, input_, dim):
        self.input = input_
        rank_zero_embeddings = torch.full_like(input_, 99)
        return torch.cat([rank_zero_embeddings, input_], dim=dim)


class _Rope2dVisionTower:
    device = torch.device("cpu")
    merge_kernel_size = (1, 1)
    config = SimpleNamespace(hidden_size=1)

    def __call__(self, pixel_values, grid_hw, max_seqlen):
        return pixel_values.reshape(-1, 1, 1)


class TestMropeVisionEncoderPadding(CustomTestCase):
    def test_frame_batches_preserve_temporal_items_and_owner_order(self):
        grids = [[3, 2, 2], [1, 2, 2], [2, 2, 2], [4, 2, 2]]
        groups = list(iter_frame_bounded_image_batches([3, 0, 2, 1], grids, 5))
        self.assertEqual(groups, [[3], [0, 2], [1]])
        with self.assertRaises(ValueError):
            list(iter_frame_bounded_image_batches([3], grids, 3))

    def test_local_encoder_can_own_preprocessing_with_tp_one(self):
        expected = torch.arange(8, dtype=torch.float32).reshape(8, 1, 1)

        def encode(indices):
            self.assertEqual(indices, [0, 1])
            return expected

        with get_parallel().override(attn_tp_size=1):
            actual = run_dp_sharded_mrope_vision_model(
                _Rope2dVisionTower(),
                None,
                [[4, 2, 2], [1, 2, 2]],
                rope_type="rope_2d",
                pool_temporal_dimension=True,
                pixel_values_device=torch.device("cpu"),
                pixel_values_dtype=torch.float32,
                encode_local_items=encode,
            )
        self.assertTrue(torch.equal(actual, expected))

    def test_local_encoder_receives_only_owned_items_before_gather(self):
        gather = _RecordingGather()

        def encode(indices):
            self.assertEqual(indices, [1])
            return torch.tensor([[[7.0]]])

        with get_parallel().override(
            attn_tp_size=2, attn_tp_rank=1, attn_tp_group=gather
        ):
            actual = run_dp_sharded_mrope_vision_model(
                _Rope2dVisionTower(),
                None,
                [[4, 2, 2], [1, 1, 1]],
                rope_type="rope_2d",
                pool_temporal_dimension=True,
                pixel_values_device=torch.device("cpu"),
                pixel_values_dtype=torch.float32,
                encode_local_items=encode,
            )
        expected = torch.tensor([[[99.0]]] * 4 + [[[7.0]]])
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(gather.input.shape, (4, 1, 1))

    def test_empty_rank_skips_local_encoding_and_receives_broadcast(self):
        class Group:
            def broadcast(self, tensor, src):
                assert src == 0
                tensor.fill_(99)

        def encode(indices):
            raise AssertionError("an empty rank must not preprocess or encode")

        with get_parallel().override(
            attn_tp_size=2, attn_tp_rank=1, attn_tp_group=Group()
        ):
            actual = run_dp_sharded_mrope_vision_model(
                _Rope2dVisionTower(),
                None,
                [[4, 2, 2]],
                rope_type="rope_2d",
                pool_temporal_dimension=True,
                pixel_values_device=torch.device("cpu"),
                pixel_values_dtype=torch.float32,
                encode_local_items=encode,
            )
        self.assertTrue(torch.equal(actual, torch.full((4, 1, 1), 99.0)))

    def test_padding_preserves_2d_embedding_prefix(self):
        embeddings = torch.arange(12, dtype=torch.float32).reshape(3, 4)

        padded = _pad_mrope_vision_embeddings_for_tp_gather(embeddings, 5)

        self.assertEqual(padded.shape, (5, 4))
        self.assertTrue(torch.equal(padded[:3], embeddings))

    def test_empty_rank_gets_a_gatherable_shape(self):
        embeddings = torch.empty((0, 3, 4), dtype=torch.bfloat16)

        padded = _pad_mrope_vision_embeddings_for_tp_gather(embeddings, 5)

        self.assertEqual(padded.shape, (5, 3, 4))
        self.assertEqual(padded.dtype, torch.bfloat16)

    def test_dp_encoder_reconstructs_an_underfilled_rope2d_rank(self):
        gather = _RecordingGather()
        pixel_values = torch.tensor([[1], [2], [3], [4], [7]], dtype=torch.float32)

        with get_parallel().override(
            attn_tp_size=2,
            attn_tp_rank=1,
            attn_tp_group=gather,
        ):
            embeddings = run_dp_sharded_mrope_vision_model(
                _Rope2dVisionTower(),
                pixel_values,
                [[2, 2], [1, 1]],
                rope_type="rope_2d",
            )

        self.assertEqual(gather.input.shape, (4, 1, 1))
        self.assertTrue(torch.equal(gather.input[:1], torch.tensor([[[7.0]]])))
        self.assertTrue(torch.equal(embeddings[:4], torch.full((4, 1, 1), 99.0)))
        self.assertTrue(torch.equal(embeddings[4:], torch.tensor([[[7.0]]])))


class _DeferredFeature(CudaIpcTensorTransportProxy):
    """A GPU feature left in the transport pool until its encoder rank takes it."""

    def __init__(self, release_error=None):
        self.releases = 0
        self.release_error = release_error

    def release_without_reconstruction(self, consumer_count=1):
        self.releases += 1
        if self.release_error is not None:
            raise self.release_error


class _Rope3dVisionTower:
    spatial_merge_size = 1
    out_hidden_size = 1
    device = torch.device("cpu")

    def __call__(self, pixel_values, grid_thw):
        return pixel_values


class _RankGroup:
    def __init__(self):
        self.broadcast_src = []

    def all_gather(self, input_, dim):
        return torch.cat([torch.full_like(input_, 99), input_], dim=dim)

    def broadcast(self, tensor, src):
        self.broadcast_src.append(src)


def _item(patches, *, deferred=True, feature=None):
    if feature is None:
        feature = _DeferredFeature() if deferred else torch.zeros(patches, 1)
    return MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=feature,
        model_specific_data={DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY: deferred},
    )


class TestDeferredItemsKeepTheirEncoderRank(CustomTestCase):
    """Rank 1 of a two-rank DP encoder; rank 0 is simulated by the gather."""

    def setUp(self):
        self.group = _RankGroup()
        self.loaded = []
        parallel = SimpleNamespace(
            attn_tp_size=2, attn_tp_rank=1, attn_tp_group=self.group
        )
        for name, value in (
            ("get_parallel", parallel),
            ("get_mm", SimpleNamespace(mm_feature_transport="cuda_ipc")),
        ):
            patcher = patch(
                f"sglang.srt.multimodal.mm_utils.{name}", return_value=value
            )
            patcher.start()
            self.addCleanup(patcher.stop)

    def _encode(self, items, grids):
        def load_local(indices):
            self.loaded.append([items[index] for index in indices])
            return torch.cat([torch.ones(grids[index][2] ** 2, 1) for index in indices])

        return run_dp_sharded_vision_model_on_items(
            items,
            _Rope3dVisionTower(),
            grids,
            rope_type="rope_3d",
            load_local_pixel_values=load_local,
            pixel_values_device=torch.device("cpu"),
            pixel_values_dtype=torch.float32,
        )

    def test_skipped_vmm_feature_releases_only_the_local_rank_slot(self):
        from sglang.srt.multimodal.transport import cuda_vmm as vmm

        pool = SimpleNamespace(memory=torch.zeros(72, dtype=torch.uint8))
        proxy = vmm.CudaVmmTensorTransportProxy(
            fabric_handle=None,
            posix_socket_path=None,
            allocation_size=72,
            data_offset=8,
            data_nbytes=64,
            control_offset=0,
            consumer_count=2,
            shape=(16, 1),
            dtype=torch.float32,
        )
        skipped = _item(16, feature=proxy)
        with (
            patch(
                "sglang.srt.multimodal.mm_utils.get_mm",
                return_value=SimpleNamespace(mm_feature_transport="cuda_vmm"),
            ),
            patch.object(vmm, "get_parallel", return_value=SimpleNamespace(tp_rank=1)),
            patch.object(proxy, "_pool", return_value=pool),
            patch.object(torch.cuda, "current_device", return_value=1),
            patch.object(torch.cuda, "device"),
        ):
            self._encode([skipped], [[1, 4, 4]])

        self.assertIsNone(skipped.feature)
        self.assertEqual(skipped.model_specific_data[DP_ENCODER_RANK_KEY], 0)
        self.assertEqual(pool.memory[:8].view(torch.int32).tolist(), [0, 1])

    def test_rank_releases_a_deferred_item_once_another_rank_encodes_it(self):
        """A rank that does not encode a deferred item must release its pool lease
        then, not hold it until the request finishes; others keep their feature."""
        elsewhere, local, not_deferred = _item(16), _item(16), _item(4, deferred=False)
        elsewhere_proxy, local_proxy = elsewhere.feature, local.feature
        plain_feature = not_deferred.feature

        # Load balancing puts the first and third items on rank 0.
        self._encode([elsewhere, local, not_deferred], [[1, 4, 4]] * 2 + [[1, 2, 2]])

        self.assertEqual(self.loaded, [[local]])
        self.assertEqual(elsewhere_proxy.releases, 1)
        self.assertIsNone(elsewhere.feature)
        self.assertEqual(local_proxy.releases, 0)
        self.assertIs(local.feature, local_proxy)
        self.assertIs(not_deferred.feature, plain_feature)
        self.assertNotIn(DP_ENCODER_RANK_KEY, not_deferred.model_specific_data)

    def test_deferred_item_is_encoded_again_by_the_rank_that_first_encoded_it(self):
        """Only the encoding rank still holds a deferred item, so a later encode of it
        (next chunk, re-prefill) must go there even when the batch around it differs."""
        on_rank_0, on_rank_1 = _item(16), _item(16)
        self._encode([on_rank_0, on_rank_1], [[1, 4, 4]] * 2)

        # Balancing alone would now give the larger new item to rank 0.
        larger = _item(64)
        self._encode([larger, on_rank_0], [[1, 8, 8], [1, 4, 4]])
        self.assertEqual(self.loaded[-1], [larger])

        # A lone item is broadcast from its rank, not from rank 0.
        embeddings = self._encode([on_rank_1], [[1, 4, 4]])
        self.assertEqual(self.loaded[-1], [on_rank_1])
        self.assertEqual(self.group.broadcast_src, [1])
        self.assertTrue(torch.equal(embeddings, torch.ones(16, 1)))

    def test_pool_full_fallback_stays_free_for_load_balancing(self):
        """A deferred item whose feature fell back to an ordinary tensor (the pool
        was full) holds no lease, so it must not be pinned to a rank."""
        fallback = _item(16, feature=torch.zeros(16, 1))
        self._encode([fallback], [[1, 4, 4]])
        self.assertNotIn(DP_ENCODER_RANK_KEY, fallback.model_specific_data)

    def test_failed_release_leaves_the_proxy_for_request_cleanup(self):
        """If releasing another rank's item fails, the item must keep its proxy so
        that request cleanup can release it."""
        proxy = _DeferredFeature(release_error=RuntimeError("pool handle closed"))
        elsewhere = _item(16, feature=proxy)
        with self.assertLogs("sglang.srt.multimodal.mm_utils", level="WARNING"):
            self._encode([elsewhere, _item(16)], [[1, 4, 4]] * 2)
        self.assertEqual(proxy.releases, 1)
        self.assertIs(elsewhere.feature, proxy)
        self.assertEqual(elsewhere.model_specific_data[DP_ENCODER_RANK_KEY], 0)


class TestDpEncoderRankIsNotTakenFromInput(CustomTestCase):
    def test_scheduler_intake_drops_a_pin_from_the_input(self):
        """Only the encoder pins items; a pin that arrives with the request (for
        example in processor output) is dropped before any encode reads it."""
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            hash=1,
            pad_value=1,
            feature=torch.zeros(4, 1),
            model_specific_data={DP_ENCODER_RANK_KEY: 7},
        )
        mm_inputs = MultimodalInputs.from_processor_output(
            MultimodalProcessorOutput(input_ids=[1], mm_items=[item])
        )
        self.assertNotIn(DP_ENCODER_RANK_KEY, mm_inputs.mm_items[0].model_specific_data)


class TestImageMropePositions(CustomTestCase):
    def test_non_square_grids_match_get_rope_index(self):
        start, video, image, end = 10, 11, 12, 13
        grids = [[1, 4, 6], [1, 6, 2]]  # 2x3 and 3x1 after merging
        ids = [1, start] + [image] * 6 + [end, 2, start] + [image] * 3 + [end, 3]
        input_ids = torch.tensor([ids])
        spans = [(2, 8), (11, 14)]

        positions, delta = get_image_mrope_positions(
            len(ids), spans, grids, 2, input_ids.dtype, input_ids.device
        )
        expected_positions, expected_delta = get_rope_index(
            spatial_merge_size=2,
            image_token_id=image,
            video_token_id=video,
            vision_start_token_id=start,
            model_type="qwen3_vl",
            input_ids=input_ids,
            image_grid_thw=torch.tensor(grids),
        )
        self.assertTrue(torch.equal(positions, expected_positions))
        self.assertTrue(torch.equal(delta, expected_delta))


class TestPerFrameVideoGrid(CustomTestCase):
    def test_intern_s2_preview_splits_the_video_grid_per_frame(self):
        """Intern-S2-preview's processor, like Qwen3-VL's, gives each temporal step of
        a video's grid its own vision block after a timestamp, so a (2, h, w) grid is
        two blocks of (1, h, w); unsplit, the second block finds no grid."""
        vision_start, video, image, vision_end = 10, 11, 12, 13
        frame = [vision_start] + [video] * 4 + [vision_end]
        input_ids = torch.tensor([[1, 2, *frame, 3, *frame, 4]])

        positions, delta = get_rope_index(
            spatial_merge_size=2,
            image_token_id=image,
            video_token_id=video,
            vision_start_token_id=vision_start,
            model_type="intern_s2_preview",
            input_ids=input_ids,
            video_grid_thw=torch.tensor([[2, 4, 4]]),
        )

        # Each frame is a 2x2 block after the merge; text after a block resumes
        # at the block's largest position plus one.
        self.assertEqual(
            positions[:, 0].tolist(),
            [
                [0, 1, 2, 3, 3, 3, 3, 5, 6, 7, 8, 8, 8, 8, 10, 11],
                [0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8, 8, 9, 9, 10, 11],
                [0, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8, 9, 8, 9, 10, 11],
            ],
        )
        self.assertEqual(delta.flatten().tolist(), [12 - 16])


if __name__ == "__main__":
    unittest.main()
