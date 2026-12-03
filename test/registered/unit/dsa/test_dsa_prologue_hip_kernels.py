"""The fused DSA prologue kernels must write exactly what the stock launches they replace
write: the index-K page bytes (FP8 preshuffled or MXFP4, DCP-owner rows only), the query
codes / scales / head-gate weights, and the fp8_ds_mla KV rows. Runs the Triton kernels
against the stock kernels on the GPU of an AMD runner, and in the Triton interpreter on
a CPU runner. The FP8 index-K reference is AITER's indexer_k_quant_and_cache (the stock
store) where AITER is installed, and index_k_norm_store (its Triton mirror) everywhere;
the KV rows' reference is the pool's stock write, _set_mla_kv_buffer_impl."""

import importlib.util
import os
import subprocess
import sys
import unittest

import torch
import triton.language as tl
from triton.runtime.interpreter import InterpretedFunction

from sglang.kernels.ops.attention.dsa import dsa_prologue_hip as fused
from sglang.kernels.ops.attention.dsa import fp4_index_hip, head_gate
from sglang.kernels.ops.attention.dsa.fp4_index_hip import store_fp4_index_k
from sglang.kernels.ops.attention.dsa.index_k_norm_store import index_k_norm_store
from sglang.kernels.ops.attention.fla.layernorm_gated import (
    _layer_norm_fwd_1pass_kernel,
)
from sglang.kernels.ops.kvcache.mla_buffer import _set_mla_kv_buffer_impl
from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache_separate
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
# the prologue is gated to gfx950: its device run is on the MI35x runner
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Triton picks the interpreter when a kernel is decorated, so TRITON_INTERPRET=1 must be set
# before triton is imported; a CPU runner that imported it first reruns the kernels in a child.
KERNELS_RUN_HERE = DEVICE == "cuda" or isinstance(tl.max, InterpretedFunction)
needs_kernels = unittest.skipUnless(
    KERNELS_RUN_HERE, "run by TestInTritonInterpreter in a fresh interpreter"
)

HAS_AITER = DEVICE == "cuda" and importlib.util.find_spec("aiter") is not None

HEADS, D, PAGE, PAGES = 32, 128, 64, 6
EPS = 1e-6
SOFTMAX = D**-0.5


def _inputs(tokens, seed, front_cols=3808):
    """Query [T, 32, 128]; key and head gate as column slices of a merged GEMM output."""
    g = torch.Generator().manual_seed(seed)
    front = (torch.randn(tokens, front_cols, generator=g) * 3).to(
        DEVICE, torch.bfloat16
    )
    key = front[:, 2112 : 2112 + D]
    gate = front[:, 2240 : 2240 + HEADS]
    query = (torch.randn(tokens, HEADS, D, generator=g) * 2).to(DEVICE, torch.bfloat16)
    w = (1 + 0.1 * torch.randn(D, generator=g)).to(DEVICE)
    b = (0.1 * torch.randn(D, generator=g)).to(DEVICE)
    return query, gate, key, w, b


def _loc(tokens, seed, dcp_size):
    g = torch.Generator().manual_seed(seed + 100)
    loc = torch.randperm(PAGES * PAGE * dcp_size, generator=g)[:tokens].to(torch.int64)
    loc[::5] = -1
    return loc.to(DEVICE)


def _local(loc, dcp_size, dcp_rank):
    # dsa_indexer_hip._localize_store_loc
    if dcp_size == 1:
        return loc
    owned = (loc >= 0) & (loc % dcp_size == dcp_rank)
    return torch.where(owned, loc // dcp_size, -1)


def _stock_q_fp8(query, gate, scale_fmt):
    """indexer_q_quant_head_gate's launch (its wrapper asserts a GPU tensor)."""
    tokens, heads, _ = query.shape
    q8 = torch.empty_like(query, dtype=torch.float8_e4m3fn)
    weights = torch.empty((tokens, heads, 1), dtype=torch.float32, device=DEVICE)
    head_gate._indexer_q_quant_head_gate_kernel[(-(-tokens * heads // 32),)](
        query,
        gate,
        q8,
        weights,
        tokens * heads,
        heads,
        gate.stride(0),
        heads**-0.5,
        SOFTMAX,
        scale_fmt is not None,
        32,
    )
    return q8, weights


def _stock_q_fp4(query, gate):
    """indexer_q_fp4_head_gate's launch."""
    tokens, heads, _ = query.shape
    payload = torch.empty((tokens, heads, 64), dtype=torch.uint8, device=DEVICE)
    scale = torch.empty((tokens, 1, 4, 16, 4), dtype=torch.uint8, device=DEVICE)
    weights = torch.empty((tokens, heads, 1), dtype=torch.float32, device=DEVICE)
    fp4_index_hip._q_fp4_head_gate_kernel[(tokens, 4)](
        query,
        gate,
        payload,
        scale,
        weights,
        heads,
        gate.stride(0),
        heads**-0.5,
        SOFTMAX,
        16,
    )
    return payload, scale, weights


def _stock_layer_norm(key, w, b):
    """Fp32LayerNormHip's launch (rms_norm_gated, no gate, one row per program)."""
    m = key.shape[0]
    out = torch.empty((m, D), dtype=key.dtype, device=DEVICE)
    stats = torch.empty(m, dtype=torch.float32, device=DEVICE)
    _layer_norm_fwd_1pass_kernel[(m, 1)](
        key,
        out,
        w,
        b,
        None,
        stats,
        stats.clone(),
        key.stride(0),
        out.stride(0),
        0,
        0,
        0,
        m,
        D,
        EPS,
        BLOCK_N=D,
        ROWS_PER_BLOCK=1,
        HAS_BIAS=True,
        HAS_Z=False,
        Z_IS_3D=False,
        Z_HEADS=1,
        NORM_BEFORE_GATE=True,
        IS_RMS_NORM=False,
        ACTIVATION="swish",
        num_warps=1,
    )
    return out


@needs_kernels
class TestIndexPrepFp8(CustomTestCase):
    def _run(self, tokens, dcp_size, dcp_rank, scale_fmt="ue8m0", seed=0):
        query, gate, key, w, b = _inputs(tokens, seed)
        loc = _loc(tokens, seed, dcp_size)
        cache = torch.randint(
            0, 255, (PAGES, PAGE * (D + 4)), dtype=torch.uint8, device=DEVICE
        )
        ref_cache = cache.clone()

        q8, weights = fused.index_qk_prep_fp8(
            query=query,
            gate=gate,
            softmax_scale=SOFTMAX,
            scale_fmt=scale_fmt,
            key=key,
            norm_weight=w,
            norm_bias=b,
            eps=EPS,
            index_k_cache=cache,
            loc=loc,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
        )
        ref_q8, ref_weights = _stock_q_fp8(query, gate, scale_fmt)
        index_k_norm_store(
            key.contiguous(),
            w,
            b,
            EPS,
            ref_cache.view(torch.float8_e4m3fn),
            _local(loc, dcp_size, dcp_rank),
        )
        self.assertTrue(torch.equal(q8.view(torch.uint8), ref_q8.view(torch.uint8)))
        self.assertTrue(torch.equal(weights, ref_weights))
        self.assertTrue(torch.equal(cache, ref_cache))
        return cache

    def test_matches_stock_launches(self):
        # verify rows 8 (C1 x 8) and 48 (C12-class), and DCP8 owner rows
        self._run(tokens=8, dcp_size=1, dcp_rank=0)
        self._run(tokens=48, dcp_size=8, dcp_rank=3, seed=1)

    @unittest.skipUnless(HAS_AITER, "the stock FP8 index-K store is AITER's (GPU)")
    def test_key_store_matches_aiter(self):
        from aiter.ops.cache import indexer_k_quant_and_cache

        for tokens, dcp_size, dcp_rank in ((8, 1, 0), (96, 8, 3)):
            with self.subTest(tokens=tokens, dcp_size=dcp_size):
                query, gate, key, w, b = _inputs(tokens, tokens)
                loc = _loc(tokens, tokens, dcp_size)
                cache, ref = (
                    torch.zeros(
                        (PAGES * dcp_size, PAGE * (D + 4)),
                        dtype=torch.uint8,
                        device=DEVICE,
                    )
                    for _ in range(2)
                )
                fused.index_qk_prep_fp8(
                    query=query,
                    gate=gate,
                    softmax_scale=SOFTMAX,
                    scale_fmt="ue8m0",
                    key=key,
                    norm_weight=w,
                    norm_bias=b,
                    eps=EPS,
                    index_k_cache=cache,
                    loc=loc,
                    dcp_size=dcp_size,
                    dcp_rank=dcp_rank,
                )
                # the stock store: k_norm, then AITER's quant + preshuffled page store
                indexer_k_quant_and_cache(
                    _stock_layer_norm(key, w, b),
                    ref.view(-1, PAGE, D + 4).view(torch.float8_e4m3fn),
                    _local(loc, dcp_size, dcp_rank),
                    D,
                    "ue8m0",
                    preshuffle=True,
                )
                self.assertGreater(int(ref.count_nonzero()), 0)
                self.assertTrue(torch.equal(cache, ref))

    def test_plain_layout_holds_the_preshuffled_bytes(self):
        # preshuffle=False: slot-major [64 x 128] fp8 then [64] fp32 scales per page;
        # the same values the preshuffled store (checked against the stock store above)
        # writes in 16 x 16 tiles
        query, gate, key, w, b = _inputs(24, 3)
        loc = _loc(24, 3, 8)
        caches = {}
        for preshuffle in (True, False):
            caches[preshuffle] = torch.zeros(
                (PAGES, PAGE * (D + 4)), dtype=torch.uint8, device=DEVICE
            )
            fused.index_qk_prep_fp8(
                query=query,
                gate=gate,
                softmax_scale=SOFTMAX,
                scale_fmt="ue8m0",
                key=key,
                norm_weight=w,
                norm_bias=b,
                eps=EPS,
                index_k_cache=caches[preshuffle],
                loc=loc,
                preshuffle=preshuffle,
                dcp_size=8,
                dcp_rank=1,
            )
        values = caches[True][:, : PAGE * D].view(PAGES, PAGE // 16, D // 16, 16, 16)
        plain = values.permute(0, 1, 3, 2, 4).reshape(PAGES, PAGE * D)
        self.assertTrue(torch.equal(caches[False][:, : PAGE * D], plain))
        self.assertTrue(
            torch.equal(caches[False][:, PAGE * D :], caches[True][:, PAGE * D :])
        )
        self.assertGreater(int(caches[False].count_nonzero()), 0)

    def test_unrounded_scale_query_matches_stock(self):
        # scale_fmt None: the query quant and head gate without ue8m0 rounding
        query, gate, key, w, b = _inputs(16, 5)
        q8, weights = fused.index_qk_prep_fp8(
            query=query,
            gate=gate,
            softmax_scale=SOFTMAX,
            scale_fmt=None,
            key=key,
            norm_weight=w,
            norm_bias=b,
            eps=EPS,
            index_k_cache=torch.zeros(
                (PAGES, PAGE * (D + 4)), dtype=torch.uint8, device=DEVICE
            ),
            loc=torch.full((16,), -1, dtype=torch.int64, device=DEVICE),
        )
        ref_q8, ref_weights = _stock_q_fp8(query, gate, None)
        self.assertTrue(torch.equal(q8.view(torch.uint8), ref_q8.view(torch.uint8)))
        self.assertTrue(torch.equal(weights, ref_weights))

    def test_non_contiguous_cache_is_rejected(self):
        query, gate, key, w, b = _inputs(8, 9)
        cache = torch.zeros(
            (PAGES, 2 * PAGE * (D + 4)), dtype=torch.uint8, device=DEVICE
        )
        with self.assertRaises(AssertionError):
            fused.index_qk_prep_fp8(
                query=query,
                gate=gate,
                softmax_scale=SOFTMAX,
                scale_fmt="ue8m0",
                key=key,
                norm_weight=w,
                norm_bias=b,
                eps=EPS,
                index_k_cache=cache[:, : PAGE * (D + 4)],
                loc=_loc(8, 9, 1),
            )

    def test_other_ranks_rows_untouched(self):
        query, gate, key, w, b = _inputs(16, 7)
        # all owned by rank 5
        loc = torch.arange(16, dtype=torch.int64, device=DEVICE) * 8 + 5
        cache = torch.zeros((PAGES, PAGE * (D + 4)), dtype=torch.uint8, device=DEVICE)
        fused.index_qk_prep_fp8(
            query=query,
            gate=gate,
            softmax_scale=SOFTMAX,
            scale_fmt="ue8m0",
            key=key,
            norm_weight=w,
            norm_bias=b,
            eps=EPS,
            index_k_cache=cache,
            loc=loc,
            dcp_size=8,
            dcp_rank=2,
        )
        self.assertEqual(int(cache.count_nonzero()), 0)


@needs_kernels
class TestIndexPrepFp4(CustomTestCase):
    def test_matches_stock_launches(self):
        for tokens, dcp_size, dcp_rank in ((8, 1, 0), (40, 8, 6)):
            query, gate, key, w, b = _inputs(tokens, tokens)
            loc = _loc(tokens, tokens, dcp_size)
            payload = torch.randint(
                0, 255, (PAGES, 4096), dtype=torch.uint8, device=DEVICE
            )
            scale = torch.randint(
                0, 255, (PAGES, 256), dtype=torch.uint8, device=DEVICE
            )
            ref_payload, ref_scale = payload.clone(), scale.clone()

            q, weights = fused.index_qk_prep_fp4(
                query=query,
                gate=gate,
                softmax_scale=SOFTMAX,
                key=key,
                norm_weight=w,
                norm_bias=b,
                eps=EPS,
                payload=payload,
                scale=scale,
                loc=loc,
                dcp_size=dcp_size,
                dcp_rank=dcp_rank,
            )
            ref_payload_q, ref_scale_q, ref_weights = _stock_q_fp4(query, gate)
            store_fp4_index_k(
                _stock_layer_norm(key, w, b),
                ref_payload,
                ref_scale,
                _local(loc, dcp_size, dcp_rank),
            )
            self.assertTrue(torch.equal(q.payload, ref_payload_q))
            self.assertTrue(torch.equal(q.scale, ref_scale_q))
            self.assertTrue(torch.equal(weights, ref_weights))
            self.assertTrue(torch.equal(payload, ref_payload))
            self.assertTrue(torch.equal(scale, ref_scale))


@needs_kernels
class TestFp8DsMlaStore(CustomTestCase):
    def _reference(self, buf, loc, nope, rope, ue8m0, dcp_size, dcp_rank):
        """The pool's stock write: quantize_k_cache_separate, then its scatter."""
        nope_b, rope_b = quantize_k_cache_separate(nope, rope, scale_ue8m0=ue8m0)
        # the stock scatter has no negative-slot check (it would write row -1); the fused
        # kernel skips padding slots, so the reference leaves them out
        keep = loc >= 0
        _set_mla_kv_buffer_impl(
            buf,
            loc[keep],
            nope_b[keep],
            rope_b[keep],
            reserved_skip_index=0,
            dcp_world_size=dcp_size,
            dcp_rank=dcp_rank,
        )

    def test_matches_stock_launches(self):
        g = torch.Generator().manual_seed(0)
        cases = ((8, True, 1, 0), (48, False, 8, 2), (24, True, 8, 0))
        for tokens, ue8m0, dcp_size, dcp_rank in cases:
            # the merged front's output: the KV columns are a view with row stride 3808
            latent = (torch.randn(tokens, 3808, generator=g) * 4).to(
                DEVICE, torch.bfloat16
            )
            nope = latent[:, 1536:2048].unsqueeze(1)
            rope = latent[:, 2048:2112].unsqueeze(1)
            loc = torch.randperm(64 * dcp_size, generator=g)[:tokens]
            loc[0] = 0  # the reserved padding slot is never written (rank 0 owns it)
            loc[1] = -1  # nor a negative (padding) slot, dcp_size 1 included
            # -N % N == 0: without the check rank 0 would write row -1
            loc[2] = -dcp_size
            loc = loc.to(DEVICE)
            # one guard row before the buffer: row -1 of a negative slot would land there
            storage = torch.randint(
                0, 255, (65, 1, 656), dtype=torch.uint8, device=DEVICE
            )
            ref_storage = storage.clone()
            buf, ref = storage[1:], ref_storage[1:]
            fused.fp8_ds_mla_store(
                buf,
                loc,
                nope,
                rope,
                scale_ue8m0=ue8m0,
                dcp_size=dcp_size,
                dcp_rank=dcp_rank,
            )
            self._reference(ref, loc, nope, rope, ue8m0, dcp_size, dcp_rank)
            self.assertTrue(torch.equal(storage, ref_storage))


def _same_bytes(a, b) -> bool:
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_same_bytes(x, y) for x, y in zip(a, b))
    if not isinstance(a, torch.Tensor):
        return a == b
    return a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


@unittest.skipUnless(HAS_AITER, "the ROCm MLA decode path runs AITER kernels (GPU)")
class TestStridedLatentDecode(CustomTestCase):
    """With the gemm part on, prepare_qkv_latent returns the first 2112 columns of the
    merged [T, 3808] GEMM output: a view with row stride 3808, where the stock GEMM
    returns a contiguous [T, 2112]. The ROCm MLA decode path splits it into q (1536) and
    the latent (576) and normalizes q and k_nope (512); each of its q / k_nope norm
    kernels must give the bytes it gives on the contiguous latent."""

    def _latents(self, tokens):
        g = torch.Generator().manual_seed(tokens)
        front = (torch.randn(tokens, 3808, generator=g) * 3).to(DEVICE, torch.bfloat16)
        strided = front[:, :2112]
        self.assertEqual(strided.stride(0), 3808)
        return strided, strided.contiguous()

    def _norm_inputs(self, latent):
        q, cache = latent.split([1536, 576], dim=-1)
        return q, cache[..., :512]

    def _check(self, run):
        for tokens in (1, 8, 91):  # decode, C1 verify, C24 verify rows (13 x 7)
            with self.subTest(tokens=tokens):
                strided, dense = self._latents(tokens)
                got = run(*self._norm_inputs(strided))
                ref = run(*self._norm_inputs(dense))
                self.assertTrue(_same_bytes(got, ref))

    def _weights(self):
        g = torch.Generator().manual_seed(7)
        wq = (1 + 0.1 * torch.randn(1536, generator=g)).to(DEVICE, torch.bfloat16)
        wk = (1 + 0.1 * torch.randn(512, generator=g)).to(DEVICE, torch.bfloat16)
        return wq, wk

    def test_bf16_qk_rmsnorm(self):
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla_rocm as rocm,
        )

        if not rocm._use_aiter:
            self.skipTest("the AITER path (SGLANG_USE_AITER=1)")
        wq, wk = self._weights()
        self._check(lambda q, k: rocm.fused_qk_rmsnorm_bf16(q, wq, 1e-6, k, wk, 1e-6))

    def test_fp8_group_quant_rmsnorm(self):
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla_rocm as rocm,
        )

        if not rocm._use_aiter_gfx95:
            self.skipTest("gfx950 kernel")
        wq, wk = self._weights()
        self._check(
            lambda q, k: rocm.fused_rms_fp8_group_quant(
                q,
                wq,
                1e-6,
                k,
                wk,
                1e-6,
                group_size=128,
                dtype_quant=torch.float8_e4m3fn,
                res1=None,
                output_unquantized_inp1=True,
            )
        )

    def test_mxfp4_quant_rmsnorm(self):
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla_rocm as rocm,
        )

        if not rocm._use_aiter_gfx95:
            self.skipTest("gfx950 kernel")
        wq, wk = self._weights()
        self._check(lambda q, k: rocm.fused_rms_mxfp4_quant(q, wq, 1e-6, k, wk, 1e-6))


if not KERNELS_RUN_HERE:
    # defined only on a CPU runner that imported triton first, so a GPU or interpreted run
    # (the checks above run in-process) reports no skip
    class TestInTritonInterpreter(CustomTestCase):
        """The kernel checks in a fresh interpreter."""

        def test_kernel_checks_pass_in_the_interpreter(self):
            child = subprocess.run(
                [
                    sys.executable,
                    os.path.abspath(__file__),
                    "TestIndexPrepFp8",
                    "TestIndexPrepFp4",
                    "TestFp8DsMlaStore",
                ],
                env={**os.environ, "TRITON_INTERPRET": "1"},
                capture_output=True,
                text=True,
                timeout=900,
            )
            self.assertEqual(child.returncode, 0, child.stderr[-4000:])


if __name__ == "__main__":
    unittest.main()
