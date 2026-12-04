import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    DeepseekSparseAttnMultiStepBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_metadata(bs: int) -> SimpleNamespace:
    return SimpleNamespace(
        cache_seqlens_int32=torch.zeros(bs, dtype=torch.int32),
        page_table_1=torch.full((bs, 4), -7, dtype=torch.int32),
        paged_mqa_ctx_lens_2d=torch.full((bs, 1), -3, dtype=torch.int32),
        indexer_page_table=None,
        paged_mqa_schedule_metadata=None,
        dcp_gathered_prefill=False,
    )


def _make_backend(
    *,
    can_replay_seqlens_only: bool,
    experimental_kpool_metadata_fusion: bool = False,
) -> DeepseekSparseAttnBackend:
    backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    backend._can_replay_seqlens_only = can_replay_seqlens_only
    backend._decode_graph_indexer_bs = set()
    backend.decode_cuda_graph_metadata = {}
    backend.draft_decode_len = 0
    backend.experimental_kpool_metadata_fusion = experimental_kpool_metadata_fusion
    backend.use_fused_topk = True
    backend.hisparse_coordinator = None
    backend.dsa_topk_backend = None
    backend.dsa_packed_extend_topk = False
    backend.dsa_shards_index_k = False
    backend.attn_dcp_size = 1
    backend.dsa_prefill_impl = "trtllm"
    backend.dsa_kv_cache_store_fp8 = True
    return backend


def _make_multistep(
    backends: list[DeepseekSparseAttnBackend],
    *,
    speculative_num_steps: int,
) -> DeepseekSparseAttnMultiStepBackend:
    multi = DeepseekSparseAttnMultiStepBackend.__new__(
        DeepseekSparseAttnMultiStepBackend
    )
    multi.speculative_num_steps = speculative_num_steps
    multi.attn_backends = backends
    return multi


def _make_replay_batch(
    bs: int,
    seq_lens: torch.Tensor,
    *,
    forward_mode: ForwardMode = ForwardMode.DECODE,
) -> SimpleNamespace:
    return SimpleNamespace(
        batch_size=bs,
        seq_lens=seq_lens,
        seq_lens_cpu=None,
        req_pool_indices=torch.arange(seq_lens.shape[0], dtype=torch.int32),
        forward_mode=forward_mode,
    )


class TestDSADraftReplayMetadata(CustomTestCase):
    def test_seeded_fused_raw_fp8_replay_updates_only_cache_seqlens(self):
        bs = 4
        seq_lens = torch.tensor([17, 33, 65, 129, 999], dtype=torch.int64)
        expected = seq_lens[:bs].to(torch.int32)

        for speculative_num_steps, kpool_fusion in (
            (2, False),
            (4, False),
            (4, True),
        ):
            with self.subTest(
                speculative_num_steps=speculative_num_steps,
                kpool_fusion=kpool_fusion,
            ):
                backends = [
                    _make_backend(
                        can_replay_seqlens_only=True,
                        experimental_kpool_metadata_fusion=kpool_fusion,
                    )
                    for _ in range(speculative_num_steps - 1)
                ]
                for backend in backends:
                    backend.decode_cuda_graph_metadata[bs] = _make_metadata(bs)
                    backend.forward_metadata = None
                backends[0]._precompute_replay_metadata = MagicMock(
                    side_effect=AssertionError("full replay should not run")
                )

                multi = _make_multistep(
                    backends, speculative_num_steps=speculative_num_steps
                )
                multi.init_forward_metadata_out_graph(_make_replay_batch(bs, seq_lens))

                for backend in backends:
                    meta = backend.decode_cuda_graph_metadata[bs]
                    self.assertIs(backend.forward_metadata, meta)
                    self.assertTrue(torch.equal(meta.cache_seqlens_int32, expected))
                    self.assertTrue(torch.all(meta.page_table_1 == -7))
                    self.assertTrue(torch.all(meta.paged_mqa_ctx_lens_2d == -3))

    def test_non_decode_forward_mode_stays_on_full_replay(self):
        bs = 3
        backends = [_make_backend(can_replay_seqlens_only=True) for _ in range(2)]
        for backend in backends:
            backend.decode_cuda_graph_metadata[bs] = _make_metadata(bs)
            backend.init_forward_metadata_replay_cuda_graph_from_precomputed = (
                MagicMock()
            )
        precomputed = object()
        backends[0]._precompute_replay_metadata = MagicMock(return_value=precomputed)
        multi = _make_multistep(backends, speculative_num_steps=3)

        multi.init_forward_metadata_out_graph(
            _make_replay_batch(
                bs,
                torch.tensor([11, 22, 33], dtype=torch.int64),
                forward_mode=ForwardMode.TARGET_VERIFY,
            )
        )
        backends[0]._precompute_replay_metadata.assert_called_once()
        for backend in backends:
            backend.init_forward_metadata_replay_cuda_graph_from_precomputed.assert_called_once_with(
                bs=bs,
                precomputed=precomputed,
                forward_mode=ForwardMode.DECODE,
            )

    def test_indexer_call_during_graph_capture_disables_fast_path_for_that_bs(self):
        backends = [_make_backend(can_replay_seqlens_only=True) for _ in range(3)]
        for backend in backends:
            for bs in (4, 8):
                backend.decode_cuda_graph_metadata[bs] = _make_metadata(bs)
            backend.forward_metadata = None
        multi = _make_multistep(backends, speculative_num_steps=4)

        # Simulated graph capture on bs=4 invokes the indexer on one step backend.
        backends[1].forward_metadata = backends[1].decode_cuda_graph_metadata[4]
        backends[1].get_indexer_metadata(
            0, SimpleNamespace(batch_size=4, forward_mode=ForwardMode.DECODE)
        )

        # An eager indexer call on bs=8 uses a fresh metadata object and must
        # not disable the captured graph fast path for bs=8.
        backends[1].forward_metadata = _make_metadata(8)
        backends[1].get_indexer_metadata(
            0, SimpleNamespace(batch_size=8, forward_mode=ForwardMode.DECODE)
        )

        # bs=8 still takes the seqlens-only fast path.
        backends[0]._precompute_replay_metadata = MagicMock(
            side_effect=AssertionError("bs=8 should stay on seqlens-only path")
        )
        seq_lens_8 = torch.arange(10, 18, dtype=torch.int64)
        multi.init_forward_metadata_out_graph(_make_replay_batch(8, seq_lens_8))
        for backend in backends:
            self.assertTrue(
                torch.equal(
                    backend.decode_cuda_graph_metadata[8].cache_seqlens_int32,
                    seq_lens_8.to(torch.int32),
                )
            )

        # bs=4 falls back to the full replay path because the graph ran the indexer.
        precomputed = object()
        backends[0]._precompute_replay_metadata = MagicMock(return_value=precomputed)
        for backend in backends:
            backend.init_forward_metadata_replay_cuda_graph_from_precomputed = (
                MagicMock()
            )
        multi.speculative_num_steps = 3
        multi.attn_backends = backends[:2]
        multi.init_forward_metadata_out_graph(
            _make_replay_batch(4, torch.arange(1, 5, dtype=torch.int64))
        )
        backends[0]._precompute_replay_metadata.assert_called_once()
        for backend in multi.attn_backends:
            backend.init_forward_metadata_replay_cuda_graph_from_precomputed.assert_called_once_with(
                bs=4,
                precomputed=precomputed,
                forward_mode=ForwardMode.DECODE,
            )

    def test_eligibility_predicate_and_fallback_when_ineligible(self):
        from sglang.srt.layers.attention.dsa_backend import (
            _can_replay_draft_seqlens_only,
        )

        base = dict(
            seed_dsa_topk_from_draft_extend=True,
            use_fused_topk=True,
            dsa_decode_impl="trtllm",
            attn_dcp_size=1,
            dsa_shards_index_k=False,
            hisparse_coordinator=None,
            draft_decode_len=0,
            requires_eager_metadata=False,
        )
        self.assertTrue(_can_replay_draft_seqlens_only(**base))
        self.assertTrue(
            _can_replay_draft_seqlens_only(**{**base, "dsa_decode_impl": "prims_ts"})
        )

        disabling_overrides = {
            "seed_dsa_topk_from_draft_extend": False,
            "use_fused_topk": False,
            "dsa_decode_impl": "flashmla_sparse",
            "attn_dcp_size": 2,
            "dsa_shards_index_k": True,
            "hisparse_coordinator": object(),
            "draft_decode_len": 1,
            "requires_eager_metadata": True,
        }
        for key, value in disabling_overrides.items():
            with self.subTest(disabled_by=key):
                self.assertFalse(_can_replay_draft_seqlens_only(**{**base, key: value}))

        backends = [
            _make_backend(can_replay_seqlens_only=True),
            _make_backend(can_replay_seqlens_only=False),
        ]
        for backend in backends:
            backend.decode_cuda_graph_metadata[2] = _make_metadata(2)
            backend.init_forward_metadata_replay_cuda_graph_from_precomputed = (
                MagicMock()
            )
        precomputed = object()
        backends[0]._precompute_replay_metadata = MagicMock(return_value=precomputed)
        multi = _make_multistep(backends, speculative_num_steps=3)

        multi.init_forward_metadata_out_graph(
            _make_replay_batch(2, torch.tensor([5, 9], dtype=torch.int64))
        )
        backends[0]._precompute_replay_metadata.assert_called_once()


if __name__ == "__main__":
    unittest.main()
