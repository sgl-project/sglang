"""Unit tests for MiniMax-H3 SP modality-split logits layout and gather."""

import unittest
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    _FORWARD_SUPPORTED_KWARGS,
    _sp_gather_modality_logits,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
    _build_local_logits_layout,
)


class _FakeSpGroup:
    def __init__(self, world_size: int, rank: int, rank_tensors: list[torch.Tensor]):
        self.world_size = world_size
        self.rank_in_group = rank
        self.ranks = list(range(world_size))
        self.device_group = (world_size, rank, rank_tensors)

    def all_gather(self, t: torch.Tensor, dim: int = 0) -> torch.Tensor:
        return torch.cat(self.device_group[2], dim=dim)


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

    def test_packed_gather_and_broadcast_match_reference_bit_exact(self):
        torch.manual_seed(0)
        ws = 4
        seq_len = 65536
        local_len = seq_len // ws
        full_v = torch.randn(seq_len, 96, dtype=torch.float32)
        full_a = torch.randn(seq_len, 32, dtype=torch.float32)
        # >30% dead AND >=16K saved rows -> triggers pack_before_gather for video
        video_pos = torch.cat([torch.arange(0, 10000), torch.arange(32768, 42768)])
        # Permuted audio spanning two ranks
        audio_pos = torch.tensor([16386, 16380, 16385, 16381], dtype=torch.long)

        ref_v = full_v.index_select(0, video_pos)
        ref_a = full_a.index_select(0, audio_pos)

        v_shards = list(full_v.chunk(ws, dim=0))
        a_shards = list(full_a.chunk(ws, dim=0))

        # Verify pack_before_gather triggered for video and multi-rank pack for audio
        plans = [
            _build_local_logits_layout(
                seq_len=seq_len,
                infer_out_pos=video_pos,
                audio_pos=audio_pos,
                world_size=ws,
                rank=r,
                device=torch.device("cpu"),
            )
            for r in range(ws)
        ]
        self.assertTrue(plans[0]["video"]["pack_before_gather"])
        self.assertIsNone(plans[0]["audio"]["single_owner"])

        # Simulate all_gather_into_tensor across all 4 ranks
        for modality, shards, pos, ref in [
            ("video", v_shards, video_pos, ref_v),
            ("audio", a_shards, audio_pos, ref_a),
        ]:
            sent = {}
            for r in range(ws):
                plan = plans[r][modality]
                sl = plan["my_local_slice"]
                cnt = plan["my_count"]
                mr = plan["max_rows"]
                buf = torch.zeros((mr, shards[r].shape[-1]), dtype=shards[r].dtype)
                if cnt:
                    if sl is not None:
                        buf[:cnt].copy_(shards[r][sl[0] : sl[1]])
                    else:
                        buf[:cnt].copy_(shards[r].index_select(0, plan["my_local_idx"]))
                sent[r] = buf
            gathered_all = torch.cat([sent[r] for r in range(ws)], dim=0)

            def _fake_ag_into(recv, send, group=None):
                recv.copy_(gathered_all)

            for r in range(ws):
                sp_group = _FakeSpGroup(ws, r, shards)
                with patch(
                    "sglang.multimodal_gen.runtime.models.dits.minimax_h3.dist.all_gather_into_tensor",
                    side_effect=_fake_ag_into,
                ):
                    got = _sp_gather_modality_logits(
                        shards[r],
                        pos,
                        plans[r][modality],
                        sp_group=sp_group,
                        sp_ws=ws,
                        sp_rank=r,
                        seq_len=seq_len,
                    )
                self.assertTrue(torch.equal(got, ref))


if __name__ == "__main__":
    unittest.main()
