"""Fused KPool replay and MTP sibling copies preserve captured buffer identity."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
from sglang.srt.layers.attention.dsa.kpool_fp8_index import build_pooled_page_table_64
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.dsa_metadata_kit import (
    BS,
    NEXT_N,
    POOL,
    ROUNDS,
    addresses,
    apply_metadata,
    assert_metadata_equal,
    inputs,
    make_backend,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestDSAMetadataReplay(CustomTestCase):
    def test_fusion_matches_ordinary_metadata(self):
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
        ):
            with self.subTest(mode=mode):
                seq, req = inputs(*ROUNDS[0])
                fused = make_backend(mode, seq, req)
                ordinary = make_backend(mode, seq, req, fusion=False)
                pointers = addresses(fused.forward_metadata)
                for lengths, requests in ROUNDS:
                    seq.copy_(torch.tensor(lengths, device="cuda"))
                    req.copy_(torch.tensor(requests, device="cuda"))
                    spec = None
                    if mode.is_draft_extend_v2():
                        spec = SimpleNamespace(
                            num_accept_tokens=torch.tensor(
                                [1, 2, 5, NEXT_N], device="cuda", dtype=torch.int32
                            )
                        )
                    apply_metadata(fused, mode, seq, req, spec)
                    apply_metadata(ordinary, mode, seq, req, spec)
                    assert_metadata_equal(
                        self, fused.forward_metadata, ordinary.forward_metadata
                    )
                    self.assertEqual(pointers, addresses(fused.forward_metadata))
                    if mode.is_target_verify():
                        metadata = fused.forward_metadata
                        _, _, table, _, _ = IndexerKPool._get_kpool_decode_metadata(
                            SimpleNamespace(index_kpool=POOL),
                            SimpleNamespace(attn_metadata=metadata),
                            metadata.real_page_table,
                            metadata.dsa_seqlens_expanded,
                            64,
                            build_schedule_metadata=False,
                        )
                        self.assertIs(table, metadata.pooled_real_page_table)
                        torch.testing.assert_close(
                            table,
                            build_pooled_page_table_64(metadata.real_page_table, POOL),
                            rtol=0,
                            atol=0,
                        )

    def test_spec_graphs_without_wide_table_match_wide_metadata(self):
        """SGLANG_OPT_DSA_SPEC_DROP_WIDE_PAGE_TABLE: graphs without the page_size=1
        table, filled by replay or by the MTP precompute + copy, carry the same
        consumable metadata as graphs with it."""
        modes = (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
        )
        for mode in modes:
            with self.subTest(mode=mode):
                seq, req = inputs(*ROUNDS[0])
                dropped = make_backend(
                    mode, seq, req, fusion=False, index_kpool=1, drop_wide=True
                )
                wide = make_backend(mode, seq, req, fusion=False, index_kpool=1)
                self.assertIsNone(dropped.forward_metadata.page_table_1)
                pointers = addresses(dropped.forward_metadata)
                for lengths, requests in ROUNDS:
                    seq.copy_(torch.tensor(lengths, device="cuda"))
                    req.copy_(torch.tensor(requests, device="cuda"))
                    spec = None
                    if mode.is_draft_extend_v2():
                        spec = SimpleNamespace(
                            num_accept_tokens=torch.tensor(
                                [1, 2, 5, NEXT_N], device="cuda", dtype=torch.int32
                            )
                        )
                    if mode.is_draft_extend_v2():
                        apply_metadata(dropped, mode, seq, req, spec)
                    else:
                        precomputed = dropped._precompute_replay_metadata(
                            BS, req, seq, seq.cpu(), mode
                        )
                        self.assertIsNone(precomputed.page_indices)
                        dropped.init_forward_metadata_replay_cuda_graph_from_precomputed(
                            BS, precomputed, mode
                        )
                    apply_metadata(wide, mode, seq, req, spec)
                    assert_metadata_equal(
                        self,
                        dropped.forward_metadata,
                        wide.forward_metadata,
                        ignore=("page_table_1",),
                    )
                    self.assertEqual(pointers, addresses(dropped.forward_metadata))

    def test_spec_drop_wide_table_refuses_a_wide_table_reader(self):
        """Under speculative decoding the flag either drops the table or fails startup
        naming the unmet condition; it never silently keeps a reader of a None table."""
        backend = object.__new__(DeepseekSparseAttnBackend)
        backend.physical_page_size = 64
        backend.hisparse_coordinator = None
        backend.dsa_index_kpool = 1
        backend.use_fused_topk = True
        backend.dsa_topk_backend = SimpleNamespace(should_use_topk_v2=lambda: True)
        backend.dsa_index_topk = 2048
        backend.speculative_num_draft_tokens = NEXT_N
        with envs.SGLANG_OPT_DSA_SPEC_DROP_WIDE_PAGE_TABLE.override(False):
            self.assertFalse(backend._decide_drop_wide_page_table())
        with envs.SGLANG_OPT_DSA_SPEC_DROP_WIDE_PAGE_TABLE.override(True):
            self.assertTrue(backend._decide_drop_wide_page_table())
            backend.hisparse_coordinator = object()
            with self.assertRaisesRegex(ValueError, "no hisparse"):
                backend._decide_drop_wide_page_table()

    def test_precomputed_verify_retains_live_tail(self):
        mode = ForwardMode.TARGET_VERIFY
        seq, req = inputs(*ROUNDS[0])
        fused = make_backend(mode, seq, req)
        ordinary = make_backend(mode, seq, req, fusion=False)
        pointers = addresses(fused.forward_metadata)
        for lengths, requests in ROUNDS[1:]:
            seq.copy_(torch.tensor(lengths, device="cuda"))
            req.copy_(torch.tensor(requests, device="cuda"))
            precomputed = fused._precompute_replay_metadata(
                BS, req, seq, seq.cpu(), mode
            )
            fused.init_forward_metadata_replay_cuda_graph_from_precomputed(
                BS, precomputed, mode
            )
            apply_metadata(ordinary, mode, seq, req)
            assert_metadata_equal(
                self, fused.forward_metadata, ordinary.forward_metadata
            )
            self.assertEqual(pointers, addresses(fused.forward_metadata))

    def test_precomputed_and_sibling_copy_refresh_derived_metadata(self):
        mode = ForwardMode.DECODE
        seq, req = inputs(*ROUNDS[0])
        source = make_backend(mode, seq, req)
        sibling = make_backend(mode, seq, req)
        ordinary = make_backend(mode, seq, req, fusion=False)
        pointers = addresses(sibling.forward_metadata)
        for lengths, requests in ROUNDS[1:]:
            seq.copy_(torch.tensor(lengths, device="cuda"))
            req.copy_(torch.tensor(requests, device="cuda"))
            precomputed = source._precompute_replay_metadata(
                BS, req, seq, seq.cpu(), mode
            )
            source.init_forward_metadata_replay_cuda_graph_from_precomputed(
                BS, precomputed, mode
            )
            # An eligible sibling must reuse the derived results, not silently
            # fall through to the full recomputation path.
            with patch.object(
                sibling,
                "init_forward_metadata_replay_cuda_graph_from_precomputed",
                side_effect=AssertionError("unexpected sibling fallback"),
            ):
                sibling._copy_replay_metadata_from_sibling(
                    source, BS, precomputed, mode
                )
            apply_metadata(ordinary, mode, seq, req)
            assert_metadata_equal(
                self, source.forward_metadata, ordinary.forward_metadata
            )
            assert_metadata_equal(
                self, sibling.forward_metadata, ordinary.forward_metadata
            )
            self.assertEqual(pointers, addresses(sibling.forward_metadata))
            self.assertIsNot(
                sibling.forward_metadata.kpool_write_plan,
                source.forward_metadata.kpool_write_plan,
            )


if __name__ == "__main__":
    unittest.main()
