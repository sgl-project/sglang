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
    merge_kernel_size = (1, 1)
    config = SimpleNamespace(hidden_size=1)

    def __call__(self, pixel_values, grid_hw, max_seqlen):
        return pixel_values.reshape(-1, 1, 1)


class TestMropeVisionEncoderPadding(CustomTestCase):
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


def _reference_get_rope_index(
    spatial_merge_size,
    image_token_id,
    video_token_id,
    vision_start_token_id,
    model_type,
    tokens_per_second=None,
    input_ids=None,
    image_grid_thw=None,
    video_grid_thw=None,
    second_per_grid_ts=None,
):
    """Token-by-token PyTorch oracle matching the pre-vectorization contract."""
    if (
        model_type not in ("qwen2_vl", "qwen2_5_vl", "paddleocr_vl")
        and video_grid_thw is not None
    ):
        video_grid_thw = torch.repeat_interleave(
            video_grid_thw, video_grid_thw[:, 0], dim=0
        )
        video_grid_thw[:, 0] = 1

    if input_ids is not None and (
        image_grid_thw is not None or video_grid_thw is not None
    ):
        position_ids = torch.ones(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        deltas = []
        image_index, video_index = 0, 0
        for i, row in enumerate(input_ids):
            vision_starts = torch.argwhere(row == vision_start_token_id).squeeze(1)
            vision_tokens = row[vision_starts + 1]
            remain_images = int((vision_tokens == image_token_id).sum())
            remain_videos = int((vision_tokens == video_token_id).sum())
            tokens = row.tolist()
            chunks = []
            st = 0
            for _ in range(remain_images + remain_videos):
                ed_image = (
                    tokens.index(image_token_id, st)
                    if image_token_id in tokens and remain_images > 0
                    else len(tokens) + 1
                )
                ed_video = (
                    tokens.index(video_token_id, st)
                    if video_token_id in tokens and remain_videos > 0
                    else len(tokens) + 1
                )
                if ed_image < ed_video:
                    t, h, w = (int(x) for x in image_grid_thw[image_index])
                    second_per_grid_t = 0
                    image_index += 1
                    remain_images -= 1
                    ed = ed_image
                else:
                    t, h, w = (int(x) for x in video_grid_thw[video_index])
                    second_per_grid_t = (
                        second_per_grid_ts[video_index]
                        if second_per_grid_ts is not None
                        else 1.0
                    )
                    video_index += 1
                    remain_videos -= 1
                    ed = ed_video
                llm_t, llm_h, llm_w = (
                    t,
                    h // spatial_merge_size,
                    w // spatial_merge_size,
                )
                text_len = ed - st
                st_idx = chunks[-1].max() + 1 if chunks else 0
                chunks.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)
                if model_type in ("qwen2_5_vl", "paddleocr_vl"):
                    t_index = (
                        (
                            torch.arange(llm_t).view(-1, 1).expand(-1, llm_h * llm_w)
                            * second_per_grid_t
                            * tokens_per_second
                        )
                        .long()
                        .flatten()
                    )
                else:
                    t_index = (
                        torch.arange(llm_t)
                        .view(-1, 1)
                        .expand(llm_t, llm_h * llm_w)
                        .reshape(-1)
                    )
                h_index = (
                    torch.arange(llm_h)
                    .view(1, -1, 1)
                    .expand(llm_t, llm_h, llm_w)
                    .reshape(-1)
                )
                w_index = (
                    torch.arange(llm_w)
                    .view(1, 1, -1)
                    .expand(llm_t, llm_h, llm_w)
                    .reshape(-1)
                )
                chunks.append(
                    torch.stack([t_index, h_index, w_index]) + text_len + st_idx
                )
                st = ed + llm_t * llm_h * llm_w
            if st < len(tokens):
                st_idx = chunks[-1].max() + 1 if chunks else 0
                chunks.append(
                    torch.arange(len(tokens) - st).view(1, -1).expand(3, -1) + st_idx
                )
            llm_positions = torch.cat(chunks, dim=1).reshape(3, -1)
            position_ids[..., i, :] = llm_positions.to(position_ids.device)
            deltas.append(llm_positions.max() + 1 - len(row))
        return position_ids, torch.tensor(deltas, device=input_ids.device).unsqueeze(1)

    s = input_ids.shape[1]
    position_ids = torch.arange(s).unsqueeze(0).expand(3, -1, -1).to(input_ids.device)
    max_position_ids = position_ids.amax(dim=0, keepdim=False)
    return position_ids, max_position_ids.amax(-1, keepdim=True) + 1 - s


class TestGetRopeIndex(CustomTestCase):
    """Exact parity and boundary invariants for vectorized get_rope_index."""

    START, VIDEO, IMAGE, END = 10, 11, 12, 13

    def _assert_matches_reference(self, **kwargs):
        orig_inputs = {
            k: v.clone() for k, v in kwargs.items() if isinstance(v, torch.Tensor)
        }
        positions, delta = get_rope_index(**kwargs)
        expected_positions, expected_delta = _reference_get_rope_index(**kwargs)

        self.assertTrue(torch.equal(positions, expected_positions))
        self.assertTrue(torch.equal(delta, expected_delta))
        self.assertEqual(positions.dtype, expected_positions.dtype)
        self.assertEqual(positions.device, expected_positions.device)
        self.assertEqual(delta.dtype, expected_delta.dtype)
        self.assertEqual(delta.device, expected_delta.device)
        for key, before in orig_inputs.items():
            self.assertTrue(torch.equal(kwargs[key], before), f"mutated {key}")

    def test_mixed_image_and_video_matches_reference_across_model_types(self):
        """All supported M-RoPE model types match the reference on interleaved
        image + multi-frame video prompts without mutating input grid tensors."""
        all_models = (
            "qwen2_vl",
            "qwen2_5_vl",
            "paddleocr_vl",
            "qwen3_vl",
            "qwen3_vl_moe",
            "qwen3_5",
            "qwen3_5_moe",
            "qwen4_exp",
            "intern_s2_preview",
            "interns2_mobius",
            "cosmos3_omni",
            "cosmos3_edge",
        )
        for model_type in all_models:
            with self.subTest(model_type=model_type):
                img_block = [self.START] + [self.IMAGE] * 6 + [self.END]
                if model_type in ("qwen2_vl", "qwen2_5_vl", "paddleocr_vl"):
                    vid_part = [self.START] + [self.VIDEO] * 18 + [self.END]
                    spg = (
                        torch.tensor([0.3], dtype=torch.float32)
                        if model_type in ("qwen2_5_vl", "paddleocr_vl")
                        else None
                    )
                else:
                    frame = [self.START] + [self.VIDEO] * 6 + [self.END]
                    vid_part = [*frame, 20, *frame, 21, *frame]
                    spg = None
                ids = [1, *img_block, 2, *vid_part, 3, *img_block, 4]
                self._assert_matches_reference(
                    spatial_merge_size=2,
                    image_token_id=self.IMAGE,
                    video_token_id=self.VIDEO,
                    vision_start_token_id=self.START,
                    model_type=model_type,
                    tokens_per_second=25,
                    input_ids=torch.tensor([ids], dtype=torch.long),
                    image_grid_thw=torch.tensor([[1, 4, 6], [1, 6, 4]]),
                    video_grid_thw=torch.tensor([[3, 4, 6]]),
                    second_per_grid_ts=spg,
                )

    def test_scaled_time_truncation_and_second_per_grid_ts_dtypes(self):
        """Fractional second_per_grid_ts truncation matches PyTorch's exact
        dtype promotion and tracks max(t_offsets) even when t_offsets collapse to 0."""
        # Block 0: t=2, h=1, w=1 after merge (2 video tokens); 0.4 * 2 -> [0, 0]
        # so next_pos must advance by 1, not t=2.
        # Block 1: t=3, h=2, w=2 after merge (12 video tokens); exercises
        # float32 vs float64 boundary values (0.3 * 25, 1/3 * 3, 0.7 * 2).
        ids = (
            [1, self.START]
            + [self.VIDEO] * 2
            + [self.END, 2, self.START]
            + [self.VIDEO] * 12
            + [self.END, 3]
        )
        input_ids = torch.tensor([ids], dtype=torch.long)
        video_grid = torch.tensor([[2, 2, 2], [3, 4, 4]], dtype=torch.long)

        for model_type in ("qwen2_5_vl", "paddleocr_vl"):
            for spg, tps in (
                (None, 2),
                ([0.4, 0.3], 25),
                ([0.4, 1.0 / 3.0], 3),
                (torch.tensor([0.4, 0.7], dtype=torch.float32), 2),
                (torch.tensor([0.4, 0.3], dtype=torch.float64), 25),
                (torch.tensor([0.4, 0.7], dtype=torch.float16), 2),
                (torch.tensor([0.4, 0.7], dtype=torch.bfloat16), 2),
                (torch.tensor([2, 3], dtype=torch.int64), 2),
            ):
                with self.subTest(
                    model_type=model_type,
                    spg=getattr(spg, "dtype", type(spg).__name__),
                    tps=tps,
                ):
                    self._assert_matches_reference(
                        spatial_merge_size=2,
                        image_token_id=self.IMAGE,
                        video_token_id=self.VIDEO,
                        vision_start_token_id=self.START,
                        model_type=model_type,
                        tokens_per_second=tps,
                        input_ids=input_ids,
                        video_grid_thw=video_grid,
                        second_per_grid_ts=spg,
                    )

    def test_multibatch_mixed_text_only_and_dtype_preservation(self):
        """Multi-sample batches (B > 1) keep non-contiguous row writes intact,
        handle text-only rows and trailing vision blocks, and preserve input dtype."""
        row0 = [
            1,
            self.START,
            self.IMAGE,
            self.IMAGE,
            self.END,
            self.START,
            self.VIDEO,
            self.VIDEO,
            self.VIDEO,
            self.VIDEO,
            self.END,
            9,
        ]
        row1 = list(range(100, 112))  # text-only row inside a multimodal batch
        row2 = [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            self.START,
            self.VIDEO,
            self.VIDEO,
            self.VIDEO,
            self.VIDEO,
        ]  # ends directly on vision tokens (no trailing text)
        for dtype in (torch.int64, torch.int32):
            with self.subTest(dtype=dtype):
                self._assert_matches_reference(
                    spatial_merge_size=2,
                    image_token_id=self.IMAGE,
                    video_token_id=self.VIDEO,
                    vision_start_token_id=self.START,
                    model_type="qwen3_vl",
                    input_ids=torch.tensor([row0, row1, row2], dtype=dtype),
                    image_grid_thw=torch.tensor([[1, 2, 4]], dtype=dtype),
                    video_grid_thw=torch.tensor([[1, 4, 4], [1, 4, 4]], dtype=dtype),
                )

    def test_text_only_and_edge_cases(self):
        """Text-only fallback, zero-text-gap adjacent blocks, unprefixed token
        cursor order, and unknown model_type RuntimeError all preserve contract."""
        # 1. Text-only (both grids None)
        self._assert_matches_reference(
            spatial_merge_size=2,
            image_token_id=self.IMAGE,
            video_token_id=self.VIDEO,
            vision_start_token_id=self.START,
            model_type="qwen3_vl",
            input_ids=torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long),
        )

        # 2. Adjacent vision blocks with zero separating text
        ids_adjacent = [
            self.START,
            self.IMAGE,
            self.IMAGE,
            self.START,
            self.VIDEO,
            self.VIDEO,
            self.VIDEO,
            self.VIDEO,
        ]
        self._assert_matches_reference(
            spatial_merge_size=2,
            image_token_id=self.IMAGE,
            video_token_id=self.VIDEO,
            vision_start_token_id=self.START,
            model_type="qwen3_vl",
            input_ids=torch.tensor([ids_adjacent], dtype=torch.long),
            image_grid_thw=torch.tensor([[1, 2, 4]]),
            video_grid_thw=torch.tensor([[1, 4, 4]]),
        )

        # 3. Forward-cursor semantics when an image token appears before vision_start
        ids_unprefixed = [
            self.IMAGE,
            self.IMAGE,
            self.START,
            self.IMAGE,
            self.IMAGE,
            self.END,
        ]
        self._assert_matches_reference(
            spatial_merge_size=2,
            image_token_id=self.IMAGE,
            video_token_id=self.VIDEO,
            vision_start_token_id=self.START,
            model_type="qwen3_vl",
            input_ids=torch.tensor([ids_unprefixed], dtype=torch.long),
            image_grid_thw=torch.tensor([[1, 2, 4]]),
        )

        # 4. Unknown model_type raises RuntimeError
        with self.assertRaisesRegex(
            RuntimeError, "Unimplemented model type: unknown_vlm"
        ):
            get_rope_index(
                spatial_merge_size=2,
                image_token_id=self.IMAGE,
                video_token_id=self.VIDEO,
                vision_start_token_id=self.START,
                model_type="unknown_vlm",
                input_ids=torch.tensor(
                    [[self.START, self.IMAGE, self.IMAGE, self.END]]
                ),
                image_grid_thw=torch.tensor([[1, 2, 4]]),
            )


if __name__ == "__main__":
    unittest.main()
