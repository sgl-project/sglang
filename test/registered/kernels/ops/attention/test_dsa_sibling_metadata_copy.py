"""The fused sibling refresh writes the bytes of _copy_replay_metadata_from_sibling.

Draft steps 2..K-1 of the DSA multi-step backend (KPool metadata fusion) refresh their
replay metadata from step 1. ``fused_sibling_copy`` must leave every metadata buffer
of every sibling byte-identical to the per-sibling path, with and without the
page_size=1 table, for a sibling count that leaves a short last group.
"""

import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.sibling_metadata_copy import fused_sibling_copy
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.dsa_metadata_kit import (
    BS,
    ROUNDS,
    inputs,
    make_backend,
    tensor_buffers,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_SIBLINGS = 4  # draft steps 2..5 of a 6-step chain: one full group of 3 and one short


class TestDSASiblingMetadataCopy(CustomTestCase):
    def _check(self, drop_wide):
        mode = ForwardMode.DECODE
        seq, req = inputs(*ROUNDS[0])
        source = make_backend(mode, seq, req, drop_wide=drop_wide)
        stock = [
            make_backend(mode, seq, req, drop_wide=drop_wide) for _ in range(_SIBLINGS)
        ]
        fused = [
            make_backend(mode, seq, req, drop_wide=drop_wide) for _ in range(_SIBLINGS)
        ]
        self.assertTrue(source.experimental_kpool_metadata_fusion)
        if drop_wide:
            self.assertIsNone(source.forward_metadata.page_table_1)
        for lengths, requests in ROUNDS[1:] + ROUNDS[:1]:
            seq.copy_(torch.tensor(lengths, device="cuda"))
            req.copy_(torch.tensor(requests, device="cuda"))
            precomputed = source._precompute_replay_metadata(BS, req, seq, mode)
            source.init_forward_metadata_replay_cuda_graph_from_precomputed(
                BS, precomputed, mode
            )
            for b in stock:
                b._copy_replay_metadata_from_sibling(source, BS, precomputed, mode)
            with envs.SGLANG_OPT_DSA_DRAFT_SIBLING_METADATA_FUSED_COPY.override(True):
                self.assertTrue(
                    fused_sibling_copy(source, fused, BS, precomputed, mode)
                )
            for s, f in zip(stock, fused):
                self.assertIs(f.forward_metadata, f.decode_cuda_graph_metadata[BS])
                want, got = (
                    tensor_buffers(s.forward_metadata),
                    tensor_buffers(f.forward_metadata),
                )
                self.assertEqual(want.keys(), got.keys())
                for name, ref in want.items():
                    self.assertTrue(
                        torch.equal(got[name], ref),
                        f"{name} differs (drop_wide={drop_wide})",
                    )
        print(
            f"S5 sibling drop_wide={drop_wide}: {_SIBLINGS} siblings x "
            f"{len(ROUNDS)} rounds, every buffer byte-identical"
        )

    def test_matches_per_sibling_copy(self):
        for drop_wide in (False, True):
            with self.subTest(drop_wide=drop_wide):
                self._check(drop_wide)

    def test_off_or_mixed_geometry_declines(self):
        mode = ForwardMode.DECODE
        seq, req = inputs(*ROUNDS[0])
        source = make_backend(mode, seq, req)
        siblings = [make_backend(mode, seq, req) for _ in range(2)]
        precomputed = source._precompute_replay_metadata(BS, req, seq, mode)
        source.init_forward_metadata_replay_cuda_graph_from_precomputed(
            BS, precomputed, mode
        )
        self.assertFalse(fused_sibling_copy(source, siblings, BS, precomputed, mode))
        dropped = make_backend(mode, seq, req, drop_wide=True)
        with envs.SGLANG_OPT_DSA_DRAFT_SIBLING_METADATA_FUSED_COPY.override(True):
            self.assertFalse(
                fused_sibling_copy(
                    source, [siblings[0], dropped], BS, precomputed, mode
                )
            )


if __name__ == "__main__":
    unittest.main()
