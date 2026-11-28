"""Correctness tests for the split-KV EAGLE-verify attention kernel.

``verify_splitkv_fwd`` is a drop-in for ``extend_attention_fwd`` on the topk=1
causal (target-verify) path. These tests check:
  (a) numerical parity with ``extend_attention_fwd`` on the pure-causal path
      (the operative case at topk=1), across head dims / GQA ratios / prefix
      lengths / extend lengths / KV scales / attention sinks / fp8 KV buffers /
      splits left without keys / an empty prefix;
  (b) ``can_handle()`` rejects cases the kernel cannot serve bit-equivalently
      (non-causal, sliding-window, logit-cap, ragged extend, mis-shaped
      sinks), so the backend falls back to ``extend_attention_fwd``.

Without ``tree_mask`` the kernel ignores the tree custom_mask, so the backends
run that mode only at ``topk == 1``; that gate is exercised end-to-end by the
nightly ROCm spec accuracy test.

``TestVerifySplitKVTree`` covers the tree mode (``tree_mask=True``, topk > 1),
which the backends dispatch on ROCm (gfx95): numerical parity with
``extend_attention_fwd`` under random tree masks for both prefix stages (per
head and GQA-packed), and the cases it must decline.

GPU + Triton required. Runs on the CUDA PR lane and the AMD MI35x lane.
"""

import math
import random
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import verify_splitkv
from sglang.kernels.ops.attention.extend_attention import (
    extend_attention_fwd,
)
from sglang.kernels.ops.attention.verify_splitkv import (
    VerifySplitKV,
    can_handle,
    verify_splitkv_fwd,
)
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=13, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

# Split-KV accumulates the prefix in parallel splits and merges via log-sum-exp;
# it differs from the single-pass extend kernel only by reduction order. On-GPU
# (gfx950) the max abs diff across these shapes was ~2e-3 (rising to ~6e-2 only
# at much longer ctx); 2e-2 keeps a ~10x margin over the observed noise.
ATOL = 2e-2
RTOL = 1e-2


def _build_verify_inputs(
    prefix_lens,
    l_ext,
    h_q,
    h_kv,
    head_dim,
    v_head_dim,
    dtype,
    device,
    kv_buffer_dtype=None,
):
    """Build a verify-shaped problem: a constant extend length ``l_ext`` per
    sequence, with the prefix cache addressed contiguously by ``kv_indices``.
    Returns the positional args shared by extend_attention_fwd / verify_splitkv_fwd.
    """
    B = len(prefix_lens)
    prefix_lens_t = torch.tensor(prefix_lens, dtype=torch.int32, device=device)
    total_prefix = int(prefix_lens_t.sum())

    # Prefix KV cache laid out contiguously; kv_indices is just arange over it.
    # kv_indices is int64 in production (TritonAttnBackend allocates int64) -- match it.
    k_buffer = torch.randn(total_prefix, h_kv, head_dim, dtype=dtype, device=device)
    v_buffer = torch.randn(total_prefix, h_kv, v_head_dim, dtype=dtype, device=device)
    if kv_buffer_dtype is not None:
        k_buffer = k_buffer.to(kv_buffer_dtype)
        v_buffer = v_buffer.to(kv_buffer_dtype)
    kv_indptr = torch.zeros(B + 1, dtype=torch.int32, device=device)
    kv_indptr[1:] = torch.cumsum(prefix_lens_t, 0)
    kv_indices = torch.arange(total_prefix, dtype=torch.int64, device=device)

    # Draft (extend) tensors: constant l_ext rows per sequence.
    n_ext = B * l_ext
    q_extend = torch.randn(n_ext, h_q, head_dim, dtype=dtype, device=device)
    k_extend = torch.randn(n_ext, h_kv, head_dim, dtype=dtype, device=device)
    v_extend = torch.randn(n_ext, h_kv, v_head_dim, dtype=dtype, device=device)
    qo_indptr = torch.arange(0, n_ext + 1, l_ext, dtype=torch.int32, device=device)

    return (
        q_extend,
        k_extend,
        v_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        l_ext,
    )


@unittest.skipIf(not torch.cuda.is_available(), "GPU required")
class TestVerifySplitKV(CustomTestCase):
    def _run_parity(
        self,
        prefix_lens,
        l_ext=4,
        h_q=16,
        h_kv=2,
        head_dim=256,
        v_head_dim=256,
        k_scale=1.0,
        v_scale=1.0,
        dtype=torch.bfloat16,
        sinks=None,
        kv_buffer_dtype=None,
        poisoned_n_splits=None,
    ):
        device = "cuda"
        q, k, v, kb, vb, qo, kvp, kvi, mle = _build_verify_inputs(
            prefix_lens,
            l_ext,
            h_q,
            h_kv,
            head_dim,
            v_head_dim,
            dtype,
            device,
            kv_buffer_dtype=kv_buffer_dtype,
        )
        sm_scale = 1.0 / (head_dim**0.5)

        # Reference: extend_attention_fwd, pure causal (custom_mask=None) -- the
        # topk=1 operative case, with the same KV scales.
        o_ref = torch.empty(q.shape[0], h_q, v_head_dim, dtype=dtype, device=device)
        extend_attention_fwd(
            q,
            k,
            v,
            o_ref,
            kb,
            vb,
            qo,
            kvp,
            kvi,
            None,
            True,
            None,
            mle,
            k_scale,
            v_scale,
            sm_scale=sm_scale,
            sinks=sinks,
        )

        o_split = torch.empty_like(o_ref)
        if poisoned_n_splits is not None:
            # verify_splitkv_fwd picks the split count and caches its scratch,
            # so build the kernel object here to pin the count and poison it.
            vk = VerifySplitKV(
                len(prefix_lens),
                h_q,
                h_kv,
                head_dim,
                v_head_dim,
                l_ext,
                device=device,
                n_splits=poisoned_n_splits,
            )
            vk.att_out.fill_(float("nan"))
            vk.att_lse.fill_(float("nan"))
            vk(
                q,
                k,
                v,
                kb,
                vb,
                qo,
                kvp,
                kvi,
                sm_scale,
                o_out=o_split,
                k_scale=k_scale,
                v_scale=v_scale,
                sinks=sinks,
            )
            torch.testing.assert_close(o_split, o_ref, atol=ATOL, rtol=RTOL)
            return
        ran = verify_splitkv_fwd(
            q,
            k,
            v,
            o_split,
            kb,
            vb,
            qo,
            kvp,
            kvi,
            None,
            True,
            None,
            mle,
            k_scale,
            v_scale,
            sm_scale=sm_scale,
            sinks=sinks,
        )
        self.assertTrue(ran, "verify_splitkv_fwd must handle the topk=1 causal case")
        torch.testing.assert_close(o_split, o_ref, atol=ATOL, rtol=RTOL)

    def test_numerics_head_dim_256(self):
        # head_dim=256 is the validated Qwen3 value (the tuned block config).
        for prefix_lens in ([512, 512, 512], [768, 1536, 3072], [4096, 8192]):
            with self.subTest(prefix_lens=prefix_lens):
                self._run_parity(prefix_lens)

    def test_numerics_head_dim_128(self):
        # A head_dim without a tuned block entry must still be correct (default).
        self._run_parity([1024, 2048], head_dim=128, v_head_dim=128)

    def test_numerics_gqa_ratios(self):
        # Sweep GQA group sizes incl. MQA (h_kv=1); the kv_group_num arithmetic
        # in the kernel must be correct across ratios.
        for h_q, h_kv in ((16, 1), (8, 1), (8, 2), (8, 4), (8, 8)):
            with self.subTest(h_q=h_q, h_kv=h_kv):
                self._run_parity([1024, 2048], h_q=h_q, h_kv=h_kv)

    def test_numerics_extend_len_variants(self):
        for l_ext in (1, 2, 4, 8):
            with self.subTest(l_ext=l_ext):
                self._run_parity([1024, 1024], l_ext=l_ext)

    def test_numerics_with_kv_scales(self):
        # Exercise the k_scale/v_scale dequant-multiplier path (same multipliers
        # the fp8 KV-cache path applies); both kernels must apply them identically.
        self._run_parity([1024, 2048], k_scale=0.5, v_scale=0.25)

    @staticmethod
    def _gpt_oss_sinks(h_q, prefix_lens):
        # Centre the sink logits on the prefix log-sum-exp (~log(prefix_len) for
        # these random inputs) so the sink term ranges from negligible to dominant.
        lse = math.log(max(prefix_lens))
        sinks = lse + 2.0 * torch.randn(h_q, device="cuda")
        return sinks.to(torch.bfloat16)

    def test_numerics_with_sinks(self):
        # gpt-oss attention: head_dim 64, GQA 8, per-head sinks; 64/8 local heads
        # at TP1 and 32/4 at TP2; 2 draft tokens + 1 verified token per sequence.
        for h_q, h_kv in ((64, 8), (32, 4)):
            for prefix_lens in ([512, 1024], [7500, 8192]):
                with self.subTest(h_q=h_q, prefix_lens=prefix_lens):
                    self._run_parity(
                        prefix_lens,
                        l_ext=3,
                        h_q=h_q,
                        h_kv=h_kv,
                        head_dim=64,
                        v_head_dim=64,
                        sinks=self._gpt_oss_sinks(h_q, prefix_lens),
                    )

    def test_numerics_with_sinks_fp8_kv(self):
        # The same shape with an fp8 (e4m3) KV cache, as gpt-oss is usually served.
        prefix_lens = [7500, 8192]
        self._run_parity(
            prefix_lens,
            l_ext=3,
            h_q=32,
            h_kv=4,
            head_dim=64,
            v_head_dim=64,
            sinks=self._gpt_oss_sinks(32, prefix_lens),
            kv_buffer_dtype=torch.float8_e4m3fn,
        )

    def test_numerics_short_prefix_poisoned_scratch(self):
        """A prefix can leave trailing splits without keys;
        stale NaN in their scratch must not reach the output."""
        # At 16 splits of at least 32 keys, 15 and 5 splits get no keys here.
        self._run_parity([4, 700], poisoned_n_splits=16)

    def test_numerics_empty_prefix(self):
        """A sequence with no prefix keys attends to its draft keys only."""
        self._run_parity([0, 700])

    # --- fallback: can_handle() must reject what the kernel can't serve --------
    # (topk>1 is gated off in the backend, not here -- can_handle never inspects
    #  the tree custom_mask; see verify_splitkv.can_handle docstring.)
    def _inputs(self):
        return _build_verify_inputs(
            [512, 512], 4, 16, 2, 256, 256, torch.bfloat16, "cuda"
        )

    def test_fallback_non_causal(self):
        q, k, v, kb, vb, qo, kvp, kvi, mle = self._inputs()
        self.assertFalse(
            can_handle(q, k, v, kb, vb, qo, kvp, kvi, None, False, None, mle)
        )

    def test_sinks_accepted_and_shape_checked(self):
        # One sink per local query head is served; any other shape falls back.
        q, k, v, kb, vb, qo, kvp, kvi, mle = self._inputs()
        args = (q, k, v, kb, vb, qo, kvp, kvi, None, True, None, mle)
        self.assertTrue(can_handle(*args, sinks=torch.zeros(16, device="cuda")))
        self.assertFalse(can_handle(*args, sinks=torch.zeros(8, device="cuda")))
        self.assertFalse(can_handle(*args, sinks=torch.zeros(1, 16, device="cuda")))

    def test_fallback_exotic_features(self):
        q, k, v, kb, vb, qo, kvp, kvi, mle = self._inputs()
        self.assertFalse(
            can_handle(
                q,
                k,
                v,
                kb,
                vb,
                qo,
                kvp,
                kvi,
                None,
                True,
                None,
                mle,
                sliding_window_size=128,
            )
        )
        self.assertFalse(
            can_handle(
                q, k, v, kb, vb, qo, kvp, kvi, None, True, None, mle, logit_cap=30.0
            )
        )

    def test_fallback_ragged_extend(self):
        # q rows (bs*l_ext) inconsistent with the claimed max_len_extend -> reject.
        q, k, v, kb, vb, qo, kvp, kvi, mle = self._inputs()
        self.assertFalse(
            can_handle(q, k, v, kb, vb, qo, kvp, kvi, None, True, None, mle + 1)
        )

    def test_fallback_mla_head_dim_mismatch(self):
        # MLA (DeepSeek) has head_dim != v_head_dim (576 vs 512): the shared
        # latent KV / absorbed layout is not something the split-KV verify
        # kernel is built for -- it GPU-faults on that shape. can_handle() must
        # reject it so the backend falls back to extend_attention_fwd.
        q, k, v, kb, vb, qo, kvp, kvi, mle = _build_verify_inputs(
            [512, 512], 4, 16, 1, 576, 512, torch.bfloat16, "cuda"
        )
        self.assertEqual(q.shape[2], 576)
        self.assertEqual(v.shape[2], 512)
        self.assertFalse(
            can_handle(q, k, v, kb, vb, qo, kvp, kvi, None, True, None, mle)
        )


def _tree_rows(n, rng):
    """[n, n] bool: node i sees itself and its ancestors; node 0 is the root."""
    parent = [-1] + [rng.randrange(0, i) for i in range(1, n)]
    rows = torch.zeros(n, n, dtype=torch.bool)
    for i in range(n):
        j = i
        while j >= 0:
            rows[i, j] = True
            j = parent[j]
    return rows


def _build_tree_inputs(
    prefix_lens,
    l_ext,
    h_q,
    h_kv,
    head_dim,
    seed,
    *,
    index_dtype=torch.int64,
    mask_dtype=torch.bool,
    index_buffer=0,
    chain=False,
):
    """A tree-verify problem: ``l_ext`` draft nodes per request under a random tree
    (``chain``: a causal chain) in extend_attention_fwd's mask layout -- per request,
    ``l_ext`` rows of ``prefix + l_ext`` columns -- and the prefix addressed through
    shuffled indices in a buffer of at least ``index_buffer`` entries.
    Returns the positional args shared by extend_attention_fwd / verify_splitkv_fwd.
    """
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device, dtype = "cuda", torch.bfloat16
    bs, total = len(prefix_lens), sum(prefix_lens)
    pool = total + 64
    k_buffer = torch.randn(pool, h_kv, head_dim, dtype=dtype, device=device)
    v_buffer = torch.randn(pool, h_kv, head_dim, dtype=dtype, device=device)
    kv_indices = torch.zeros(max(index_buffer, total), dtype=index_dtype, device=device)
    kv_indices[:total] = torch.randperm(pool, device=device)[:total]
    kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device=device)
    kv_indptr[1:] = torch.cumsum(torch.tensor(prefix_lens, device=device), 0)
    qo_indptr = torch.arange(0, bs * l_ext + 1, l_ext, dtype=torch.int32, device=device)
    q = torch.randn(bs * l_ext, h_q, head_dim, dtype=dtype, device=device)
    k = torch.randn(bs * l_ext, h_kv, head_dim, dtype=dtype, device=device)
    v = torch.randn(bs * l_ext, h_kv, head_dim, dtype=dtype, device=device)
    masks, starts = [], [0]
    for prefix in prefix_lens:
        rows = torch.ones(l_ext, prefix + l_ext, dtype=torch.bool)
        rows[:, prefix:] = (
            torch.ones(l_ext, l_ext, dtype=torch.bool).tril()
            if chain
            else _tree_rows(l_ext, rng)
        )
        masks.append(rows.flatten())
        starts.append(starts[-1] + rows.numel())
    mask = torch.cat(masks).to(device=device, dtype=mask_dtype)
    # int64, as both backends allocate it
    mask_indptr = torch.tensor(starts, dtype=torch.int64, device=device)
    return (
        q,
        k,
        v,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        mask,
        mask_indptr,
        l_ext,
    )


# The per-head prefix stage for every batch size, and the GQA-packed one.
_PREFIX_STAGES = (("per-head", 1 << 30), ("gqa", 1))


@unittest.skipUnless(
    torch.cuda.is_available() and is_hip(), "tree mode is dispatched on ROCm only"
)
class TestVerifySplitKVTree(CustomTestCase):
    def setUp(self):
        verify_splitkv._VK_CACHE.clear()

    def tearDown(self):
        verify_splitkv._VK_CACHE.clear()

    @staticmethod
    def _extend(case, custom_mask=True):
        q, k, v, kb, vb, qo, kvp, kvi, mask, mask_indptr, l_ext = case
        ref = torch.empty_like(q)
        extend_attention_fwd(
            q,
            k,
            v,
            ref,
            kb,
            vb,
            qo,
            kvp,
            kvi,
            mask if custom_mask else None,
            True,
            mask_indptr if custom_mask else None,
            l_ext,
            1.0,
            1.0,
            sm_scale=q.shape[2] ** -0.5,
        )
        return ref

    def _split(self, case, gqa_min_bs, expect_ran=True):
        q, k, v, kb, vb, qo, kvp, kvi, mask, mask_indptr, l_ext = case
        out = torch.full_like(q, float("nan"))
        with patch.object(verify_splitkv, "TREE_GQA_MIN_BS", gqa_min_bs):
            ran = verify_splitkv_fwd(
                q,
                k,
                v,
                out,
                kb,
                vb,
                qo,
                kvp,
                kvi,
                mask,
                True,
                mask_indptr,
                l_ext,
                1.0,
                1.0,
                sm_scale=q.shape[2] ** -0.5,
                tree_mask=True,
            )
        self.assertEqual(ran, expect_ran)
        return out

    def _check(self, case, ref=None):
        ref = self._extend(case) if ref is None else ref
        for stage, gqa_min_bs in _PREFIX_STAGES:
            with self.subTest(prefix_stage=stage):
                out = self._split(case, gqa_min_bs)
                torch.testing.assert_close(out, ref, atol=ATOL, rtol=RTOL)

    def test_numerics_qwen_shape(self):
        # Qwen3.8-27B at TP1: 24 query heads over 4 KV heads, head dim 256.
        cases = (
            ([37], 16),
            ([1000], 16),
            ([8192], 16),
            ([32768], 64),
            ([100, 2000, 8191, 517], 16),
            ([8192] * 4, 64),
            ([1024] * 16, 16),
        )
        for seed, (prefix_lens, l_ext) in enumerate(cases):
            with self.subTest(prefix_lens=prefix_lens, l_ext=l_ext):
                self._check(_build_tree_inputs(prefix_lens, l_ext, 24, 4, 256, seed))

    def test_numerics_against_torch(self):
        """Both prefix stages against fp32 attention in torch, so that the mask
        layout is not only what the extend kernel also assumes."""
        prefix_lens, l_ext, h_q, h_kv, head_dim = [300, 41, 1200], 24, 12, 4, 64
        case = _build_tree_inputs(prefix_lens, l_ext, h_q, h_kv, head_dim, 13)
        q, k, v, kb, vb, qo, kvp, kvi, mask, mask_indptr, _ = case
        group = h_q // h_kv
        expected = []
        for b, prefix in enumerate(prefix_lens):
            rows = slice(b * l_ext, (b + 1) * l_ext)
            loc = kvi[int(kvp[b]) : int(kvp[b + 1])].long()
            # [h_q, keys, d]: each query head reads its KV head.
            keys = torch.cat([kb[loc], k[rows]]).float().transpose(0, 1)
            values = torch.cat([vb[loc], v[rows]]).float().transpose(0, 1)
            keys = keys.repeat_interleave(group, dim=0)
            values = values.repeat_interleave(group, dim=0)
            visible = mask[int(mask_indptr[b]) : int(mask_indptr[b + 1])]
            visible = visible.view(l_ext, prefix + l_ext).bool()
            scores = q[rows].float().transpose(0, 1) @ keys.transpose(1, 2)
            scores = (scores * head_dim**-0.5).masked_fill(~visible, float("-inf"))
            expected.append((scores.softmax(-1) @ values).transpose(0, 1))
        expected = torch.cat(expected).to(q.dtype)
        self._check(case, ref=expected)
        torch.testing.assert_close(self._extend(case), expected, atol=ATOL, rtol=RTOL)

    def test_numerics_tree_widths(self):
        # A width that is not a power of two leaves padded rows in the tile, and
        # a narrow tree runs in the 16-row tile tl.dot needs.
        for l_ext in (1, 2, 5, 12, 33, 48, 64):
            with self.subTest(l_ext=l_ext):
                self._check(
                    _build_tree_inputs([700, 3000, 129], l_ext, 24, 4, 256, l_ext)
                )

    def test_numerics_head_layouts(self):
        # GQA group sizes incl. MQA and no grouping, and head dims without a tuned
        # block config or narrower than the combine stage's output tile.
        for h_q, h_kv, head_dim in (
            (16, 4, 128),
            (8, 1, 256),
            (8, 8, 128),
            (32, 4, 32),
        ):
            with self.subTest(h_q=h_q, h_kv=h_kv, head_dim=head_dim):
                self._check(
                    _build_tree_inputs([1024, 2048, 77], 24, h_q, h_kv, head_dim, 11)
                )

    def test_numerics_graph_buffers(self):
        """A captured graph passes its whole index buffer, so the split count
        resolves from the longest context whatever the prefix is; the AITER
        backend's indices are int32, and the graph's mask buffer is uint8."""
        for index_dtype in (torch.int32, torch.int64):
            for prefix_lens in ([300], [300, 5000, 12, 900, 2048]):
                with self.subTest(index_dtype=index_dtype, bs=len(prefix_lens)):
                    self._check(
                        _build_tree_inputs(
                            prefix_lens,
                            32,
                            24,
                            4,
                            256,
                            7,
                            index_dtype=index_dtype,
                            mask_dtype=torch.uint8,
                            index_buffer=len(prefix_lens) * 65536,
                        )
                    )

    def test_numerics_int32_indices_past_2g_elements(self):
        """The AITER backend's indices are int32, and a slot times the buffer's slot
        stride passes int32 once the pool holds 2^31 elements (2M tokens at 4 KV
        heads x 256)."""
        h_q, h_kv, head_dim, l_ext = 24, 4, 256, 16
        first_slot = (1 << 31) // (h_kv * head_dim)
        pool = first_slot + 4096
        need = 2 * pool * h_kv * head_dim * 2 + (2 << 30)
        if torch.cuda.mem_get_info()[0] < need:
            self.skipTest(f"needs {need >> 30} GiB of free GPU memory")
        prefix_lens = [700, 1300, 90, 300]
        case = list(
            _build_tree_inputs(
                prefix_lens, l_ext, h_q, h_kv, head_dim, 21, index_dtype=torch.int32
            )
        )
        total = sum(prefix_lens)
        # The same prefix rows, moved to the top of a pool of 2^31 elements.
        slots = first_slot + torch.randperm(4096, device="cuda")[:total]
        for buffer in (3, 4):
            big = torch.empty(pool, h_kv, head_dim, dtype=torch.bfloat16, device="cuda")
            big[slots] = case[buffer][case[7][:total].long()]
            case[buffer] = big
        case[7] = slots.to(torch.int32)
        self._check(tuple(case))

    def test_numerics_short_prefix_poisoned_scratch(self):
        """Splits without keys leave their scratch unwritten, and a request can
        have no prefix at all; stale NaN there must not reach the output."""
        case = _build_tree_inputs([0, 40, 700], 16, 24, 4, 256, 3)
        q, k, v, kb, vb, qo, kvp, kvi, mask, mask_indptr, l_ext = case
        ref = self._extend(case)
        for gqa in (False, True):
            with self.subTest(gqa=gqa):
                vk = VerifySplitKV(
                    3, 24, 4, 256, 256, l_ext, n_splits=16, tree=True, gqa=gqa
                )
                vk.att_out.fill_(float("nan"))
                vk.att_lse.fill_(float("nan"))
                out = vk(
                    q,
                    k,
                    v,
                    kb,
                    vb,
                    qo,
                    kvp,
                    kvi,
                    256**-0.5,
                    o_out=torch.full_like(q, float("nan")),
                    custom_mask=mask,
                    mask_indptr=mask_indptr,
                )
                torch.testing.assert_close(out, ref, atol=ATOL, rtol=RTOL)

    def test_chain_shaped_tree_matches_causal_verify(self):
        # A chain is a tree: under a causal draft-draft mask the tree mode gives
        # what the causal extend kernel gives without a mask.
        case = _build_tree_inputs([1024, 3000], 8, 24, 4, 256, 5, chain=True)
        self._check(case, ref=self._extend(case, custom_mask=False))

    def test_scratch_follows_the_batch_and_keeps_outgrown_buffers(self):
        """Tree scratch is sized by the batches that ran, not by ``max_bs``; a
        captured graph may hold the buffers of a smaller batch, so they stay."""
        small = _build_tree_inputs([512], 16, 24, 4, 256, 1)
        large = _build_tree_inputs([512] * 3, 16, 24, 4, 256, 2)
        per_head = _PREFIX_STAGES[0][1]

        out = self._split(small, per_head)
        torch.testing.assert_close(out, self._extend(small), atol=ATOL, rtol=RTOL)
        (vk,) = verify_splitkv._VK_CACHE.values()
        self.assertEqual(vk.max_bs, 1)
        first = vk.att_out

        out = self._split(large, per_head)
        torch.testing.assert_close(out, self._extend(large), atol=ATOL, rtol=RTOL)
        self.assertEqual(list(verify_splitkv._VK_CACHE.values()), [vk])
        self.assertGreaterEqual(vk.max_bs, 3)
        self.assertIsNot(vk.att_out, first)
        self.assertTrue(any(kept is first for kept, _ in vk._outgrown))

        # The smaller batch still fits: nothing moves.
        current = vk.att_out
        self._split(small, per_head)
        self.assertIs(vk.att_out, current)

    def test_ignores_max_bs(self):
        # The backends pass their request pool size, thousands of rows by default.
        q, k, v, kb, vb, qo, kvp, kvi, mask, mask_indptr, l_ext = _build_tree_inputs(
            [512, 300], 16, 24, 4, 256, 4
        )
        out = torch.empty_like(q)
        self.assertTrue(
            verify_splitkv_fwd(
                q,
                k,
                v,
                out,
                kb,
                vb,
                qo,
                kvp,
                kvi,
                mask,
                True,
                mask_indptr,
                l_ext,
                1.0,
                1.0,
                max_bs=4096,
                tree_mask=True,
            )
        )
        (vk,) = verify_splitkv._VK_CACHE.values()
        self.assertEqual(vk.max_bs, 2)

    def test_declines_a_batch_over_the_scratch_cap(self):
        case = _build_tree_inputs([512, 300], 16, 24, 4, 256, 6)
        with patch.object(verify_splitkv, "TREE_MAX_SCRATCH_BYTES", 1 << 20):
            out = self._split(case, _PREFIX_STAGES[0][1], expect_ran=False)
        # Nothing written, nothing allocated: the caller runs the extend kernel.
        self.assertTrue(bool(torch.isnan(out).all()))
        self.assertEqual(len(verify_splitkv._VK_CACHE), 0)

    def test_can_handle(self):
        names = (
            "q k v k_buffer v_buffer qo_indptr kv_indptr kv_indices "
            "mask is_causal mask_indptr l_ext"
        ).split()
        case = _build_tree_inputs([512, 300], 16, 8, 2, 64, 8)
        base = dict(zip(names, (*case[:9], True, *case[9:])))

        def handles(options=None, **changed):
            args = {**base, **changed}
            return can_handle(
                *(args[name] for name in names), tree_mask=True, **(options or {})
            )

        self.assertTrue(handles())
        # The tree mask decides the draft-draft block: is_causal does not matter.
        self.assertTrue(handles(is_causal=False))
        # No mask to read.
        self.assertFalse(handles(mask=None, mask_indptr=None))
        self.assertFalse(handles(mask_indptr=None))
        # Features the tree mode does not serve.
        for options in (
            {"sinks": torch.zeros(8, device="cuda")},
            {"sliding_window_size": 128},
            {"logit_cap": 30.0},
            {"xai_temperature_len": 64},
        ):
            with self.subTest(options=list(options)):
                self.assertFalse(handles(options))
        # An fp8 KV cache.
        fp8 = torch.float8_e4m3fn
        self.assertFalse(
            handles(
                k_buffer=base["k_buffer"].to(fp8), v_buffer=base["v_buffer"].to(fp8)
            )
        )
        # A cache that is not one [slot, head, dim] row per token.
        self.assertFalse(
            handles(
                k_buffer=base["k_buffer"].unsqueeze(-1),
                v_buffer=base["v_buffer"].unsqueeze(-1),
            )
        )
        # A ragged batch.
        self.assertFalse(handles(l_ext=base["l_ext"] + 1))
        # More nodes than the draft-draft tile holds.
        wide = _build_tree_inputs([256], verify_splitkv.TREE_MAX_L_EXT + 1, 8, 2, 64, 9)
        self.assertFalse(can_handle(*wide[:9], True, *wide[9:], tree_mask=True))


if __name__ == "__main__":
    unittest.main()
