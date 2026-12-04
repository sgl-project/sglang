"""Prefill lite top-k (SGLANG_OPT_USE_PREFILL_LITE_TOPK) on each rank's own indexer rows.

With SGLANG_OPT_DSA_TOKEN_SHARD_PREFILL=1 the DSA prefill indexer splits its query
rows across the attention-TP ranks (``Indexer._indexer_tp_split_bounds``) or, under
token-sharded DCP prefill, the plan's rows (``dsa_token_shard_cuda.token_shard_bounds``),
and the sampled-threshold lite top-k scores only the rank's rows. The per-rank
outputs, concatenated in rank order (what the all-gather / token-shard hand-off
sees), must be the dense top-k index sets. Pins:

- ``Indexer._prefill_lite_topk`` on row slices vs an exact dense top-k (DeepGEMM
  ``fp8_mqa_logits`` + torch top-k) on synthetic long ragged contexts, with and
  without cached prefixes, for both row splits (SM100);
- ``Indexer._get_topk_ragged`` splits the lite top-k only with the flag set:
  unset, every rank scores every row with no all-gather;
- the token-shard plan no longer refuses the lite top-k.

Usage:
    python -m pytest test_dsa_lite_topk_row_split.py -v -s
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import List, Sequence, Tuple
from unittest import mock

import torch

from sglang.srt.layers.attention.dsa import dsa_token_shard_cuda as ts
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

TOPK = 2048
HEADS = 32  # Kimi-K3.1 index heads
HEAD_DIM = 128
TP = 8


def _sm100() -> bool:
    if not torch.cuda.is_available() or torch.version.cuda is None:
        return False
    from sglang.kernels.ops.attention.dsa.litetopk_prefill import (
        is_fp8_indexer_supported,
    )

    return is_fp8_indexer_supported()


def topk_set_recall(
    lite: torch.Tensor, dense: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row index-set overlap of two [rows, k] top-k tensors (-1 = empty slot):
    (|lite & dense|, |dense|, |lite|) as int64 [rows]."""
    dense = dense.to(torch.int64)
    lite = lite.to(torch.int64)
    dense_valid = dense >= 0
    lite_valid = lite >= 0
    big = torch.iinfo(torch.int64).max
    d_sorted = torch.where(dense_valid, dense, big).sort(dim=1).values.contiguous()
    probe = torch.where(lite_valid, lite, -2).contiguous()
    pos = torch.searchsorted(d_sorted, probe).clamp_(max=d_sorted.shape[1] - 1)
    hit = (torch.gather(d_sorted, 1, pos) == probe) & lite_valid
    return hit.sum(1), dense_valid.sum(1), lite_valid.sum(1)


def _make_ragged(
    requests: Sequence[Tuple[int, int]], device="cuda"
) -> Tuple[torch.Tensor, torch.Tensor, int, List[int], List[int]]:
    """requests: (prefix, extend) per request: rows are the last ``extend`` positions
    of a ``prefix + extend`` context; row p of request b sees keys
    [cum_b, cum_b + prefix + p + 1) of the ragged (gathered) index K. Returns ks,
    ke, the key count, seq_lens and extend_lens."""
    ks: List[int] = []
    ke: List[int] = []
    cum = 0
    for prefix, ext in requests:
        for p in range(ext):
            ks.append(cum)
            ke.append(cum + prefix + p + 1)
        cum += prefix + ext
    return (
        torch.tensor(ks, dtype=torch.int32, device=device),
        torch.tensor(ke, dtype=torch.int32, device=device),
        cum,
        [p + e for p, e in requests],
        [e for _, e in requests],
    )


def _inputs(rows: int, keys: int, seed: int, device="cuda"):
    from deep_gemm.utils import per_custom_dims_cast_to_fp8

    g = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(
        rows, HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16, generator=g
    )
    kv = torch.randn(keys, HEAD_DIM, device=device, dtype=torch.bfloat16, generator=g)
    w = torch.rand(rows, HEADS, device=device, dtype=torch.float32, generator=g) + 0.1
    kv_fp8, kv_scale = per_custom_dims_cast_to_fp8(kv, (0,), False)
    return q.to(torch.float8_e4m3fn), w, kv_fp8.contiguous(), kv_scale.contiguous()


def _dense_topk(q, w, kv, kv_scale, ks, ke, offsets) -> torch.Tensor:
    """Exact top-k of DeepGEMM logits, as ``j - ks + offsets`` (-1 past the row's
    key count), in row chunks."""
    import deep_gemm

    rows = q.shape[0]
    out = torch.full((rows, TOPK), -1, dtype=torch.int32, device=q.device)
    step = 1024
    for a in range(0, rows, step):
        b = min(rows, a + step)
        logits = deep_gemm.fp8_mqa_logits(
            q[a:b], (kv, kv_scale), w[a:b], ks[a:b], ke[a:b], clean_logits=True
        )
        n = (ke[a:b] - ks[a:b]).clamp(max=TOPK)
        idx = logits.topk(TOPK, dim=1).indices.to(torch.int32)
        idx = idx - ks[a:b, None] + offsets[a:b, None]
        keep = torch.arange(TOPK, device=q.device)[None, :] < n[:, None]
        # topk over -inf-cleaned logits puts the row's own keys first
        out[a:b] = torch.where(keep, idx, torch.full_like(idx, -1))
    return out


@unittest.skipUnless(_sm100(), "needs CUDA SM100 (fp8 lite indexer)")
class TestLiteTopkOnRankRows(CustomTestCase):
    def _run(self, requests, seed=0):
        ks, ke, keys, seq_lens, ext_lens = _make_ragged(requests)
        rows = ks.shape[0]
        q, w, kv, kv_scale = _inputs(rows, keys, seed)
        # RAGGED: emitted index = key - ks + per-row offset (arbitrary, distinct per request)
        offsets = ks + 17
        meta = SimpleNamespace(
            attn_metadata=SimpleNamespace(topk_indices_offset=offsets),
            topk_transform_method=TopkTransformMethod.RAGGED,
        )
        fake = SimpleNamespace(index_topk=TOPK)
        dense = _dense_topk(q, w, kv, kv_scale, ks, ke, offsets)

        full = torch.empty((rows, TOPK), dtype=torch.int32, device="cuda")
        Indexer._prefill_lite_topk(fake, q, w, kv, kv_scale, ks, ke, meta, full)

        splits = {
            "token_shard": ts.token_shard_bounds(seq_lens, ext_lens, TP, TOPK),
            "tp_split": Indexer._indexer_tp_split_bounds(
                seq_lens_cpu=torch.tensor(seq_lens),
                extend_lens=ext_lens,
                q_offset=rows,
                tp=TP,
            ),
        }
        results = {"all_rows": full}
        for name, bounds in splits.items():
            self.assertEqual(bounds[0], 0)
            self.assertEqual(bounds[-1], rows)
            parts = []
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                dst = torch.empty((hi - lo, TOPK), dtype=torch.int32, device="cuda")
                Indexer._prefill_lite_topk(
                    fake, q, w, kv, kv_scale, ks, ke, meta, dst, row_lo=lo
                )
                parts.append(dst)
            results[name] = torch.cat(parts)  # rank order == row order

        for name, got in results.items():
            hits, dn, ln = topk_set_recall(got, dense)
            recall = hits.sum().item() / dn.sum().item()
            min_row = (hits.double() / dn.clamp(min=1).double()).min().item()
            exact = ((hits == dn) & (ln == dn)).float().mean().item()
            print(
                f"[lite row split] reqs={list(requests)} {name}: recall={recall:.6f} "
                f"min_row={min_row:.6f} exact_rows={exact:.4f}"
            )
            self.assertTrue(torch.equal(ln, dn), f"{name}: slot counts differ")
            self.assertGreaterEqual(recall, 0.999, name)
            self.assertGreaterEqual(min_row, 0.99, name)
        # the split runs score the same rows as the all-rows run
        for name in splits:
            hits, dn, _ = topk_set_recall(results[name], full)
            self.assertGreaterEqual(hits.sum().item() / dn.sum().item(), 0.9999, name)

    def test_zero_cached_single_extend(self):
        # one fresh 16k chunk: max kv == 8 x topk, the lite gate's lower edge
        self._run([(0, 16384)], seed=1)

    def test_long_cached_prefix(self):
        # >= 100k cached: the ">= 100k" pass shape (prefix 120k + 4k rows)
        self._run([(120000, 4096)], seed=2)

    def test_mixed_prefix_batch(self):
        self._run([(60000, 2048), (0, 3000), (150000, 1500)], seed=3)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestLiteTopkRowSplitNeedsTokenShard(CustomTestCase):
    """``Indexer._get_topk_ragged``'s lite top-k dispatch (the top-k itself is
    stubbed): the attention-TP row split and its all-gather only with
    SGLANG_OPT_DSA_TOKEN_SHARD_PREFILL set."""

    ROWS = 64

    def _run(self, token_shard: bool):
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.dsa import dsa_indexer

        rows, keys, dev = self.ROWS, 8 * TOPK, "cuda"
        calls = []

        def lite(q, w, k, s, ks, ke, metadata, out, row_lo=0):
            calls.append((q.shape[0], row_lo, out.shape[0]))

        group = mock.Mock()
        tp_split = mock.Mock(
            return_value=dsa_indexer._IndexerTpSplit(group, 16, 32, [16] * 4)
        )
        indexer = SimpleNamespace(
            index_topk=TOPK,
            use_prefill_lite_topk=True,
            fp4_index_k=False,
            _prefill_lite_topk=lite,
            _token_shard_plan=Indexer._token_shard_plan,
            _indexer_tp_split=tp_split,
        )
        metadata = mock.Mock(spec=dsa_indexer.DSAIndexerMetadata)
        metadata.force_unfused_topk = False
        metadata.attn_metadata = SimpleNamespace(token_shard_plan=None)
        metadata.get_logical_page_table.return_value = torch.zeros(
            (1, keys // 64), dtype=torch.int32, device=dev
        )
        ks = torch.zeros(rows, dtype=torch.int32, device=dev)
        metadata.get_indexer_kvcache_range.return_value = (ks, ks + keys)
        metadata.get_indexer_seq_len_cpu.return_value = torch.tensor([keys])
        pool = SimpleNamespace(
            index_page_size=64,
            get_index_k_scale_buffer=lambda *args: (
                torch.zeros((keys, HEAD_DIM), dtype=torch.uint8, device=dev),
                torch.zeros((keys, 4), dtype=torch.uint8, device=dev),
            ),
        )
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
            seq_lens_cpu=torch.tensor([keys]),
            extend_seq_lens_cpu=[rows],
        )
        q = torch.zeros((rows, HEADS, HEAD_DIM), device=dev).to(torch.float8_e4m3fn)
        weights = torch.ones((rows, HEADS, 1), device=dev)
        with (
            envs.SGLANG_OPT_DSA_TOKEN_SHARD_PREFILL.override(token_shard),
            mock.patch.object(dsa_indexer, "get_token_to_kv_pool", return_value=pool),
            mock.patch.object(dsa_indexer, "dsa_shards_index_k", return_value=False),
            mock.patch.object(dsa_indexer, "_note_lite_rows"),
        ):
            Indexer._get_topk_ragged(indexer, forward_batch, 0, q, weights, metadata)
        return calls, tp_split, group

    def test_flag_unset_scores_every_row(self):
        calls, tp_split, group = self._run(token_shard=False)
        self.assertEqual(calls, [(self.ROWS, 0, self.ROWS)])
        tp_split.assert_not_called()
        group.all_gatherv.assert_not_called()

    def test_flag_set_scores_this_ranks_rows(self):
        calls, tp_split, group = self._run(token_shard=True)
        self.assertEqual(calls, [(self.ROWS, 16, 16)])
        tp_split.assert_called_once()
        group.all_gatherv.assert_called_once()
        self.assertEqual(group.all_gatherv.call_args.kwargs["sizes"], [16] * 4)


class TestTokenShardPlanAcceptsLite(CustomTestCase):
    def test_plan_built_with_lite_topk_on(self):
        from sglang.srt.layers.attention import dsa_backend
        from sglang.srt.model_executor.forward_mode import ForwardMode

        if not dsa_backend._is_cuda or dsa_backend._is_hip:
            self.skipTest("token-shard plan is CUDA-only")
        topk_backend = SimpleNamespace(
            is_sgl_kernel=lambda: True, is_flashinfer=lambda: False
        )
        backend = SimpleNamespace(
            dsa_prefill_impl="prims_ts",
            _prims_ts=object(),
            dsa_shards_index_k=True,
            use_fused_topk=True,
            dsa_topk_backend=topk_backend,
            kv_cache_dtype=torch.float8_e4m3fn,
            use_mha=False,
            dsa_index_topk=TOPK,
        )
        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=None,
            seq_lens_cpu=torch.tensor([130000]),
            extend_seq_lens_cpu=[16384],
        )
        sentinel = object()
        env = {
            "SGLANG_OPT_DSA_TOKEN_SHARD_PREFILL": "1",
            "SGLANG_OPT_USE_PREFILL_LITE_TOPK": "1",
        }
        with (
            mock.patch.dict("os.environ", env),
            mock.patch.object(
                dsa_backend, "build_token_shard_plan", return_value=sentinel
            ) as build,
            mock.patch.object(dsa_backend, "dsa_use_prefill_cp", return_value=False),
            mock.patch.object(
                dsa_backend, "get_in_autotune_dummy_run", return_value=False
            ),
        ):
            got = dsa_backend.DeepseekSparseAttnBackend._token_shard_plan(backend, fb)
        self.assertIs(got, sentinel)
        build.assert_called_once()


if __name__ == "__main__":
    unittest.main()
