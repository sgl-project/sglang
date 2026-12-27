import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    _FORWARD_SUPPORTED_KWARGS,
    _sp_gather_modality_logits,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
    _build_local_logits_layout,
)


class TestMiniMaxH3SpLogits(unittest.TestCase):
    def test_forward_supported_kwargs_includes_local_logits_layout(self):
        self.assertIn("local_logits_layout", _FORWARD_SUPPORTED_KWARGS)

    def test_world_size_one_returns_none(self):
        layout = _build_local_logits_layout(
            seq_len=64,
            infer_out_pos=torch.arange(60),
            audio_pos=torch.arange(60, 64),
            world_size=1,
            rank=0,
            device=torch.device("cpu"),
        )
        self.assertIsNone(layout)

    def test_t2va_layout_uses_broadcast_for_audio_and_zerocopy_for_video(self):
        seq_len = 37888
        video_pos = torch.arange(0, 37296, dtype=torch.long)
        audio_pos = torch.arange(37296, 37710, dtype=torch.long)
        for ws in (2, 4):
            for rank in range(ws):
                layout = _build_local_logits_layout(
                    seq_len=seq_len,
                    infer_out_pos=video_pos,
                    audio_pos=audio_pos,
                    world_size=ws,
                    rank=rank,
                    device=torch.device("cpu"),
                )
                self.assertEqual(layout["audio"]["single_owner"], ws - 1)
                self.assertFalse(layout["video"]["pack_before_gather"])
                self.assertEqual(layout["video"]["global_slice"], (0, 37296))
                self.assertEqual(layout["audio"]["total"], 414)

    def test_packed_gather_restores_modality_order(self):
        ws, seq_len = 4, 65536
        local_len = seq_len // ws
        # The video layout leaves two ranks empty. Audio alternates between ranks.
        video = torch.cat([torch.arange(10000), torch.arange(32768, 42768)])
        audio = torch.tensor([16386, 16380, 16385, 16381])
        plans = [
            _build_local_logits_layout(
                seq_len=seq_len,
                infer_out_pos=video,
                audio_pos=audio,
                world_size=ws,
                rank=rank,
                device=torch.device("cpu"),
            )
            for rank in range(ws)
        ]
        self.assertTrue(plans[0]["video"]["pack_before_gather"])
        self.assertIsNone(plans[0]["audio"]["single_owner"])
        sp_group = SimpleNamespace(device_group=object())
        for modality, pos, width in (("video", video, 96), ("audio", audio, 32)):
            full = torch.arange(seq_len * width, dtype=torch.float32).view(
                seq_len, width
            )
            expected = full[pos]
            owners = pos // local_len
            packed = [expected[owners == rank] for rank in range(ws)]
            for rank, shard in enumerate(full.chunk(ws)):

                def gather(recv, send, group):
                    self.assertIs(group, sp_group.device_group)
                    rows = len(packed[rank])
                    self.assertTrue(torch.equal(send[:rows], packed[rank]))
                    for peer, buf in enumerate(recv.chunk(ws)):
                        values = send[:rows] if peer == rank else packed[peer]
                        buf[: len(values)].copy_(values)

                with (
                    self.subTest(modality=modality, rank=rank),
                    patch.object(
                        torch.distributed, "all_gather_into_tensor", side_effect=gather
                    ) as collective,
                ):
                    got = _sp_gather_modality_logits(
                        shard,
                        pos,
                        plans[rank][modality],
                        sp_group=sp_group,
                        sp_ws=ws,
                        sp_rank=rank,
                        seq_len=seq_len,
                    )
                    collective.assert_called_once()
                    self.assertTrue(torch.equal(got, expected))


if __name__ == "__main__":
    unittest.main()
