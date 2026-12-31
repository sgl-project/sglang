"""Which GLM decodes shard index-K under DCP, and the prefill paths beside them."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_dcp_sharded, dsa_indexer
from sglang.srt.layers.attention.dsa import utils as dsa_utils
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import glm4_moe
from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mha
from sglang.srt.utils import device as device_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestGlmShardGate(CustomTestCase):
    def _gate(self, **changes):
        case = dict(
            hip=True,
            dcp=4,
            pure_decode=True,
            gfx95=True,
            preshuffle=True,
            backend="triton",
            kpool=1,
            broadcast=False,
            indexer_topk=False,
            fuse=True,
            mixed_chunk=False,
        )
        case.update(changes)
        execution = SimpleNamespace(
            kernel=SimpleNamespace(dsa_decode_backend=case["backend"]),
            features=SimpleNamespace(enable_return_indexer_topk=case["indexer_topk"]),
        )
        with (
            patch.object(glm4_moe, "_is_hip", case["hip"]),
            patch.object(
                glm4_moe,
                "get_parallel",
                return_value=SimpleNamespace(attn_dcp_size=case["dcp"]),
            ),
            patch.object(
                glm4_moe, "is_pure_pd_decode", return_value=case["pure_decode"]
            ),
            patch.object(glm4_moe, "get_exec", return_value=execution),
            patch.object(
                glm4_moe,
                "get_schedule",
                return_value=SimpleNamespace(enable_mixed_chunk=case["mixed_chunk"]),
            ),
            patch.object(glm4_moe, "get_dsa_index_kpool", return_value=case["kpool"]),
            patch.object(
                dsa_utils,
                "aiter_can_use_preshuffle_paged_mqa",
                return_value=case["preshuffle"],
            ),
            patch.object(
                device_utils, "is_gfx95_supported", return_value=case["gfx95"]
            ),
            envs.SGLANG_DSA_TOPK_BROADCAST.override(case["broadcast"]),
            envs.SGLANG_DSA_FUSE_TOPK.override(case["fuse"]),
        ):
            return glm4_moe._dsa_index_k_shard_layout(SimpleNamespace())

    def test_each_condition_alone_keeps_index_k_replicated(self):
        self.assertTrue(self._gate())
        for change in (
            dict(hip=False),
            dict(dcp=1),
            dict(pure_decode=False),
            dict(gfx95=False),
            dict(preshuffle=False),
            dict(backend="flashinfer"),
            dict(kpool=4),
            dict(broadcast=True),
            dict(indexer_topk=True),
            dict(fuse=False),
            dict(mixed_chunk=True),
        ):
            with self.subTest(**change):
                self.assertFalse(self._gate(**change))


class _UnreadPrefixLens:
    def __iter__(self):
        raise AssertionError("scanned extend_prefix_lens_cpu for nothing")


class TestKOnlyPrefill(CustomTestCase):
    def _k_only(self, *, sharded, prefix_lens, seq_len=512, **kwargs):
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens_cpu=prefix_lens,
            seq_lens_cpu=torch.tensor([seq_len]),
        )
        with patch.object(dsa_indexer, "dsa_shards_index_k", return_value=sharded):
            return dsa_indexer.Indexer._should_skip_logits_computation(
                SimpleNamespace(index_topk=2048), batch, **kwargs
            )

    def test_a_sharded_cached_prefix_needs_the_gathered_path_for_its_indices(self):
        self.assertFalse(self._k_only(sharded=True, prefix_lens=[256]))
        self.assertTrue(self._k_only(sharded=True, prefix_lens=[0]))
        self.assertTrue(self._k_only(sharded=True, prefix_lens=None))

    def test_without_indices_a_cached_prefix_stays_k_only(self):
        self.assertTrue(
            self._k_only(sharded=True, prefix_lens=[256], return_indices=False)
        )

    def test_long_rows_never_take_it(self):
        for sharded in (False, True):
            for return_indices in (False, True):
                self.assertFalse(
                    self._k_only(
                        sharded=sharded,
                        prefix_lens=[0],
                        seq_len=2049,
                        return_indices=return_indices,
                    )
                )

    def test_prefixes_are_scanned_only_when_they_matter(self):
        self.assertTrue(self._k_only(sharded=False, prefix_lens=_UnreadPrefixLens()))
        self.assertTrue(
            self._k_only(
                sharded=True, prefix_lens=_UnreadPrefixLens(), return_indices=False
            )
        )


class TestGatherMlaRows(CustomTestCase):
    def test_rows_and_dtypes_survive_the_gather(self):
        seq_lens = torch.tensor([5, 1, 6])
        total = int(seq_lens.sum())
        kv_a = torch.arange(total * 8, dtype=torch.bfloat16).view(total, 8)
        k_pe = -torch.arange(total * 4, dtype=torch.bfloat16).view(total, 1, 4)
        position = torch.cat([torch.arange(n) for n in seq_lens.tolist()])
        for dcp_size in (2, 4):
            owned = [position % dcp_size == rank for rank in range(dcp_size)]
            local_bytes = [
                torch.cat(
                    [
                        kv_a[mask].reshape(int(mask.sum()), 8).view(torch.uint8),
                        k_pe[mask].reshape(int(mask.sum()), 4).view(torch.uint8),
                    ],
                    dim=-1,
                )
                for mask in owned
            ]

            def gather(local_rows, lens):
                self.assertIs(lens, seq_lens)
                rank = next(
                    r for r, rows in enumerate(local_bytes) if rows.equal(local_rows)
                )
                self.assertLess(rank, dcp_size)
                out = local_rows.new_empty((total, local_rows.shape[1]))
                for mask, rows in zip(owned, local_bytes):
                    out[mask] = rows
                return out

            for rank in range(dcp_size):
                with (
                    self.subTest(dcp_size=dcp_size, rank=rank),
                    patch.object(dsa_dcp_sharded, "dcp_gather_request_rows", gather),
                ):
                    a, pe = forward_mha._dcp_gather_mla_rows(
                        kv_a[owned[rank]], k_pe[owned[rank]], seq_lens
                    )
                self.assertEqual((a.dtype, pe.dtype), (kv_a.dtype, k_pe.dtype))
                self.assertTrue(torch.equal(a, kv_a))
                self.assertTrue(torch.equal(pe, k_pe))


if __name__ == "__main__":
    unittest.main()
