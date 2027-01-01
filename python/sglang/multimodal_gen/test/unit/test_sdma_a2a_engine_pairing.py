# SPDX-License-Identifier: Apache-2.0
import unittest

from sglang.multimodal_gen.runtime.distributed.device_communicators import sdma_a2a
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
    _PipelinePlan,
)


class TestSdmaA2AEnginePairing(unittest.TestCase):
    """Unit tests for CDNA 4 SDMA hardware twin-engine pairing and gfx950 head groups."""

    def test_cdna4_preferred_twin_pairing_8gpu(self):
        # Real MI355X rank-0 HSA masks: even preferred bits (2,4,6,8,10,12,14)
        # paired with odd same-AID twins (3,5,7,9,11,13,15) in status_mask 0xfffc.
        peers = [1, 2, 3, 4, 5, 6, 7]
        preferred = {
            1: 0x1000,
            2: 0x0400,
            3: 0x0004,
            4: 0x0010,
            5: 0x4000,
            6: 0x0100,
            7: 0x0040,
        }
        status = {p: 0xFFFC for p in peers}
        res = sdma_a2a._assign_engines(peers, preferred, status, engines_per_peer=2)
        self.assertIsNotNone(res)
        primary, secondary, source = res
        self.assertEqual(source, "preferred+status")
        self.assertEqual(primary, preferred)
        for p in peers:
            self.assertEqual(secondary[p], preferred[p] << 1)
        # All 14 assigned engine bits are distinct.
        self.assertEqual(len(set(primary.values()) | set(secondary.values())), 14)

    def test_cdna4_preferred_twin_pairing_subgroup_4gpu_and_2gpu(self):
        # Wan2.2 8G (cfg=2, ulysses=4 -> 3 peers) and 4G (cfg=2, ulysses=2 -> 1 peer)
        for peers, pref in (
            ([1, 2, 3], {1: 0x1000, 2: 0x0400, 3: 0x0004}),
            ([1], {1: 0x1000}),
        ):
            status = {p: 0xFFFC for p in peers}
            primary, secondary, _ = sdma_a2a._assign_engines(
                peers, pref, status, engines_per_peer=2
            )
            for p in peers:
                self.assertEqual(primary[p], pref[p])
                self.assertEqual(secondary[p], pref[p] << 1)

    def test_odd_preferred_bit_pairs_with_right_shift_twin(self):
        peers = [1, 2]
        preferred = {1: 0x2000, 2: 0x0008}
        status = {1: 0xFFFC, 2: 0xFFFC}
        primary, secondary, _ = sdma_a2a._assign_engines(
            peers, preferred, status, engines_per_peer=2
        )
        self.assertEqual(primary, preferred)
        self.assertEqual(secondary, {1: 0x1000, 2: 0x0004})

    def test_vf_fallback_without_preferred_masks_unchanged(self):
        peers = [1, 2, 3]
        preferred = {p: 0 for p in peers}
        status = {p: 0xFFFC for p in peers}
        primary, secondary, source = sdma_a2a._assign_engines(
            peers, preferred, status, engines_per_peer=2, pairing="strided"
        )
        self.assertEqual(source, "copy_engine_status")
        self.assertEqual(len(set(primary.values()) | set(secondary.values())), 6)

    def test_gfx950_auto_sdma_group_sizes(self):
        state = sdma_a2a.SdmaA2AState()
        state._device_cus = lambda: 256
        cases = [
            # MiniMax-H3 8G, 4G, 2G
            (8, 37888 // 8, 56, (4, 3)),
            (4, 37888 // 4, 56, (7, 7)),
            (2, 37888 // 2, 56, (7, 7, 7, 7)),
            # Wan2.2 8G (cfg=2, u=4) and 4G (cfg=2, u=2)
            (4, 75600 // 4, 40, (2, 6, 2)),
            (2, 75600 // 2, 40, (2, 13, 3, 2)),
        ]
        for world, s_local, heads, expected in cases:
            plan = _PipelinePlan(
                batch=1,
                s_local=s_local,
                heads=(heads, heads, heads),
                head_dim=128,
                replicated=(0, 0, 0),
                replicated_first=True,
                world=world,
                groups=-1,
            )
            self.assertEqual(state._auto_sdma_group_sizes(plan), expected)


if __name__ == "__main__":
    unittest.main()
