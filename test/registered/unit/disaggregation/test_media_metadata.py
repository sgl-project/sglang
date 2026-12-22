import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.disaggregation.media_metadata import (
    MediaMetadata,
    canonical_digest,
    export_metadata,
    grid_row,
    image_mrope,
    import_metadata,
    prepare_metadata,
    validate_server_args,
)
from sglang.srt.disaggregation.utils import CustomizedInfoError, MetadataBuffers
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

IMAGE_TOKEN_ID = 99
IDENTITY = bytes(range(32))
EXPANDED_IDS = [7, *([IMAGE_TOKEN_ID] * 6), 8]


def prefill_request():
    grid, span = (1, 4, 6), (1, 6)
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        offsets=[span],
        model_specific_data={"image_grid_thw": [list(grid)]},
    )
    item.set_identity(IDENTITY)
    mm = MultimodalInputs(mm_items=[item], im_token_id=IMAGE_TOKEN_ID)
    return SimpleNamespace(
        metadata_buffer_index=0,
        origin_input_ids=[7, *item.padding_sequence(6), 8],
        multimodal_inputs=mm,
        session_id=None,
    )


def decode_request(ids=EXPANDED_IDS):
    req = SimpleNamespace(
        origin_input_ids=array("q", ids),
        output_ids=array("q"),
        multimodal_inputs=None,
        session_id=None,
    )
    req.extend_image_inputs = lambda mm: setattr(req, "multimodal_inputs", mm)
    return req


def restore(payload, req, *, expected_image_tokens=6, group=None):
    import_metadata(
        lambda: payload,
        req,
        group=group,
        merge_size=2,
        image_token_id=IMAGE_TOKEN_ID,
        expected_image_tokens=expected_image_tokens,
    )


class TestMediaMetadata(CustomTestCase):
    def test_positions_match_two_image_reference(self):
        # 2 text, 2x3 image, 1 text, 1x2 image, 2 text. Each image advances
        # the next text position by max(h, w), rather than the image token count.
        positions, delta = image_mrope(13, [(1, 4, 6), (1, 2, 4)], [(2, 7), (9, 10)], 2)
        expected = torch.tensor(
            [
                [0, 1, 2, 2, 2, 2, 2, 2, 5, 6, 6, 8, 9],
                [0, 1, 2, 2, 2, 3, 3, 3, 5, 6, 6, 8, 9],
                [0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 7, 8, 9],
            ]
        )
        torch.testing.assert_close(positions, expected)
        self.assertEqual(delta.item(), -3)

    def test_invalid_grids(self):
        for grid in ([], [1, 2], [0, 4, 4], [2, 4, 4], [1, 3, 4], [1, True, 4]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                grid_row(grid, merge_size=2)

    def test_rank_votes_precede_mutation(self):
        payload = export_metadata(prefill_request(), merge_size=2, capacity=4096)
        req = decode_request()
        result = prepare_metadata(
            payload,
            req,
            merge_size=2,
            image_token_id=IMAGE_TOKEN_ID,
            expected_image_tokens=6,
        )
        req.rid, req.bootstrap_room = "a", 12

        def gather(votes, local, *, group):
            votes[0].copy_(local)
            votes[1].copy_(local)
            votes[1][group] ^= 1

        with (
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.all_gather", side_effect=gather),
        ):
            for index in (0, 1):
                with self.subTest(index=index), self.assertRaisesRegex(
                    ValueError, "ranks"
                ):
                    restore(payload, req, group=index)
                self.assertIsNone(req.multimodal_inputs)
                self.assertEqual(list(req.origin_input_ids), EXPANDED_IDS)

        result.commit(req)
        self.assertEqual(req.multimodal_inputs.mm_items[0].identity, IDENTITY)
        with self.assertRaisesRegex(ValueError, "already committed"):
            result.commit(req)

    def test_transfer_restores_prefill_identity_without_pixels(self):
        prefill = prefill_request()
        decode = decode_request()
        restore(export_metadata(prefill, merge_size=2, capacity=4096), decode)
        self.assertEqual(list(decode.origin_input_ids), prefill.origin_input_ids)
        self.assertEqual(decode.full_untruncated_fill_ids, decode.origin_input_ids)
        item = decode.multimodal_inputs.mm_items[0]
        self.assertEqual(item.identity, IDENTITY)
        self.assertIsNone(item.feature)
        self.assertIsNone(item.precomputed_embeddings)
        self.assertEqual(decode.multimodal_inputs.mrope_position_delta.item(), -3)

    def test_prompt_mismatch_cannot_mutate_decode(self):
        before = [123, *EXPANDED_IDS[1:]]
        decode = decode_request(before)
        payload = export_metadata(prefill_request(), merge_size=2, capacity=4096)
        with self.assertRaisesRegex(ValueError, "expanded prompt"):
            restore(payload, decode)
        self.assertEqual(list(decode.origin_input_ids), before)
        self.assertIsNone(decode.multimodal_inputs)

    def test_bad_metadata_is_rejected(self):
        payload = export_metadata(prefill_request(), merge_size=2, capacity=4096)
        meta = msgspec.msgpack.decode(payload, type=MediaMetadata)
        meta.images[0].span = (1, 7)
        with self.assertRaisesRegex(ValueError, "span"):
            restore(msgspec.msgpack.encode(meta), decode_request())
        with self.assertRaisesRegex(ValueError, "Malformed"):
            restore(b"\xc1", decode_request())
        with self.assertRaisesRegex(ValueError, "token count"):
            restore(payload, decode_request(), expected_image_tokens=5)

    def test_digest_does_not_hide_an_unbound_placeholder(self):
        ids = [IMAGE_TOKEN_ID, *EXPANDED_IDS[1:]]
        payload = export_metadata(prefill_request(), merge_size=2, capacity=4096)
        meta = msgspec.msgpack.decode(payload, type=MediaMetadata)
        meta.prompt_digest = canonical_digest(ids, [], IMAGE_TOKEN_ID)
        with self.assertRaisesRegex(ValueError, "expanded image placeholders"):
            restore(msgspec.msgpack.encode(meta), decode_request(ids))

    def test_missing_metadata_is_an_error_only_for_a_media_prompt(self):
        with self.assertRaisesRegex(ValueError, "did not send"):
            restore(b"", decode_request())
        with self.assertRaisesRegex(ValueError, "did not send"):
            restore(b"", decode_request([1, 2]))
        decode = decode_request([1, 2])
        restore(b"", decode, expected_image_tokens=0)
        self.assertIsNone(decode.multimodal_inputs)

    def test_registered_buffer_slot_can_be_reused_for_text(self):
        with envs.SGLANG_PD_MEDIA_METADATA_MAX_BYTES.override(4096):
            source = MetadataBuffers(2, 16, torch.float32, 16, media_merge_size=2)
            dest = MetadataBuffers(2, 16, torch.float32, 16, media_merge_size=2)
        prefill = prefill_request()
        source._set_media_metadata(prefill)
        dest.media_metadata[1].copy_(source.media_metadata[0])
        dest.media_metadata_len[1].copy_(source.media_metadata_len[0])
        decode = decode_request()
        restore(dest.get_media_metadata(1), decode)
        self.assertEqual(list(decode.origin_input_ids), prefill.origin_input_ids)
        pointers, _, widths = source.get_buf_infos()
        self.assertEqual(widths[pointers.index(source.media_metadata.data_ptr())], 4096)

        dest.clear_slot(1)
        self.assertEqual(dest.get_media_metadata(1), b"")
        dest.media_metadata_len[1, 0] = 4097
        with self.assertRaisesRegex(ValueError, "length"):
            dest.get_media_metadata(1)
        prefill.multimodal_inputs = None
        source._set_media_metadata(prefill)
        self.assertEqual(source.get_media_metadata(0), b"")

    def test_prefill_serialization_failure_uses_request_abort_boundary(self):
        prefill = prefill_request()
        with envs.SGLANG_PD_MEDIA_METADATA_MAX_BYTES.override(64):
            buffers = MetadataBuffers(1, 16, torch.float32, 16, media_merge_size=2)
        with self.assertRaisesRegex(CustomizedInfoError, "capacity"):
            buffers.set_buf(prefill, first_output_id=123)
        self.assertEqual(buffers.bootstrap_room[0, 0].item(), 0)
        self.assertEqual(buffers.get_media_metadata(0), b"")

    def test_transfer_rejects_incompatible_decode_configuration(self):
        config = SimpleNamespace(
            model_type="qwen3_vl",
            image_token_id=IMAGE_TOKEN_ID,
            vision_config=SimpleNamespace(spatial_merge_size=2),
        )
        disagg_args = dict(
            disaggregation_mode="decode",
            disaggregation_decode_enable_radix_cache=False,
            disaggregation_transfer_backend="mooncake",
            decoupled_spec_role="null",
            enable_pd_role_switch=False,
        )
        parallel = SimpleNamespace(tp_size=1, pp_size=1, dcp_size=1, attn_dp_size=1)
        with envs.SGLANG_PD_MEDIA_METADATA_MODE.override("transfer"):
            disagg = SimpleNamespace(**disagg_args)
            self.assertEqual(
                validate_server_args(config, disagg, parallel, speculative=False), 2
            )
            for tp in (2, 4):
                parallel.tp_size = tp
                self.assertEqual(
                    validate_server_args(config, disagg, parallel, speculative=False), 2
                )
            for field in ("pp_size", "dcp_size", "attn_dp_size"):
                multi = SimpleNamespace(**(vars(parallel) | {field: 2}))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    validate_server_args(config, disagg, multi, speculative=False)
            for options, error in (
                ({"disaggregation_decode_enable_radix_cache": True}, "radix caching"),
                ({"disaggregation_transfer_backend": "fake"}, "Mooncake"),
                ({"enable_pd_role_switch": True}, "role switching"),
            ):
                with (
                    self.subTest(options=options),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    validate_server_args(
                        config,
                        SimpleNamespace(**(disagg_args | options)),
                        parallel,
                        speculative=False,
                    )
            with self.assertRaisesRegex(ValueError, "non-speculative"):
                validate_server_args(config, disagg, parallel, speculative=True)


if __name__ == "__main__":
    unittest.main()
