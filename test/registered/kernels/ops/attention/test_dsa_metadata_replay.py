"""DSA graph metadata: fused KPool replay, MTP sibling copies, draft-step KV."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
from sglang.srt.layers.attention.dsa.kpool_fp8_index import build_pooled_page_table_64
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnMultiStepBackend,
    _draft_decode_len,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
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


def _draft_step_backend(seq, req, *, step_id, num_steps):
    draft_len = _draft_decode_len(
        speculative_step_id=step_id, speculative_num_steps=num_steps, topk=1
    )
    return make_backend(ForwardMode.DECODE, seq, req, draft_decode_len=draft_len)


def _eager_decode_metadata(backend, seq, req):
    backend.req_to_token_pool = SimpleNamespace(req_to_token=backend.req_to_token)
    backend._kv_shard_pool = None
    backend.use_mha = False
    backend.dsa_kv_cache_store_fp8 = False
    batch = SimpleNamespace(
        batch_size=BS,
        forward_mode=ForwardMode.DECODE,
        seq_lens=seq,
        seq_lens_cpu=seq.cpu(),
        seq_lens_sum=int(seq.sum()),
        req_pool_indices=req,
        global_num_tokens_cpu=None,
    )
    with get_parallel().override(attn_cp_size=1):
        backend.init_forward_metadata(batch)
    # Ragged extend reads the raw request lengths; decode never does.
    return replace(
        backend.forward_metadata, indexer_seq_lens=None, indexer_seq_lens_cpu=None
    )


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
        """Spec decoding graphs without the page_size=1 table, filled by replay or by
        the MTP precompute + copy, carry the same consumable metadata as graphs with it."""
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

    def test_draft_decode_steps_see_their_own_and_earlier_draft_keys(self):
        """Draft step i writes its KV at seq_lens + i. Its precomputed, captured
        and replayed metadata must equal plain decode over seq_lens + i + 1 keys,
        or the draft attends neither its own key nor the drafts before it."""
        num_steps = 5
        seq, req = inputs(*ROUNDS[0])
        with patch(
            "sglang.srt.layers.attention.dsa_backend.DeepseekSparseAttnBackend",
            side_effect=[
                _draft_step_backend(seq, req, step_id=i, num_steps=num_steps)
                for i in range(num_steps - 1)
            ],
        ):
            multi = DeepseekSparseAttnMultiStepBackend(
                SimpleNamespace(runner_ids=None),
                topk=1,
                speculative_num_steps=num_steps,
            )
        for lengths, requests in ROUNDS[1:]:
            seq.copy_(torch.tensor(lengths, device="cuda"))
            req.copy_(torch.tensor(requests, device="cuda"))
            batch = SimpleNamespace(
                batch_size=BS,
                req_pool_indices=req,
                seq_lens=seq,
                seq_lens_cpu=seq.cpu(),
            )
            multi.init_forward_metadata_out_graph(batch)
            for i, step in enumerate(multi.attn_backends):
                with self.subTest(lengths=lengths, step=i):
                    plain = make_backend(ForwardMode.DECODE, seq + i + 1, req)
                    assert_metadata_equal(
                        self, step.forward_metadata, plain.forward_metadata
                    )
                    apply_metadata(step, ForwardMode.DECODE, seq, req)
                    assert_metadata_equal(
                        self, step.forward_metadata, plain.forward_metadata
                    )

    def test_eager_draft_decode_step_sees_its_own_and_earlier_draft_keys(self):
        """The eager path (a batch no captured graph fits) must widen a draft
        step's visible KV the same way as the graph paths."""
        seq, req = inputs(*ROUNDS[1])
        step = _draft_step_backend(seq, req, step_id=2, num_steps=5)
        plain = make_backend(ForwardMode.DECODE, seq + 3, req)
        assert_metadata_equal(
            self,
            _eager_decode_metadata(step, seq, req),
            _eager_decode_metadata(plain, seq + 3, req),
        )

    def test_only_chain_draft_steps_widen_decode_visibility(self):
        """Target decode and draft extend build their backends without draft
        steps, and topk > 1 drafts are a tree; both must keep seq_lens exactly."""
        for step_id, num_steps, topk in ((0, 0, 1), (1, 3, 4)):
            self.assertEqual(
                _draft_decode_len(
                    speculative_step_id=step_id,
                    speculative_num_steps=num_steps,
                    topk=topk,
                ),
                0,
            )


if __name__ == "__main__":
    unittest.main()
