"""Correctness and memory-leak tests for Metal paged decode attention."""

from __future__ import annotations

import gc
import importlib.util
import math
import unittest

_HAS_MLX = importlib.util.find_spec("mlx") is not None


def _has_metal_paged_decode():
    if not _HAS_MLX:
        return False
    try:
        import mlx.core  # noqa: F401 - ensure libmlx is loaded for inplace builds
        from sgl_kernel import metal
    except ImportError:
        return False
    return getattr(metal, "_metal", None) is not None and hasattr(
        metal._metal, "paged_decode_attn"
    )


def _reference_paged_decode(
    q,
    k_pool,
    v_pool,
    page_table,
    seq_lens,
    *,
    scale: float,
    sinks=None,
):
    import mlx.core as mx

    B = q.shape[0]
    outs = []
    sink_kw = {} if sinks is None else {"sinks": sinks}
    for i in range(B):
        L = int(seq_lens[i].item())
        if L == 0:
            outs.append(mx.zeros_like(q[i : i + 1]))
            continue
        slots = page_table[i, :L]
        k_i = k_pool[slots].transpose(1, 0, 2)[None]
        v_i = v_pool[slots].transpose(1, 0, 2)[None]
        q_i = q[i : i + 1, :, None, :]
        o_i = mx.fast.scaled_dot_product_attention(
            q_i, k_i, v_i, scale=scale, mask=None, **sink_kw
        )
        outs.append(o_i[:, :, 0, :])
    return mx.concatenate(outs, axis=0)


def _tolerances(dtype):
    import mlx.core as mx

    if dtype == mx.float32:
        return 1e-5, 1e-5
    if dtype == mx.float16:
        return 2e-3, 2e-3
    return 1e-2, 1e-2


def _make_poisoned_pool_inputs(
    *,
    batch_size: int,
    seq_lens_list: list[int],
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype,
    seed: int = 0,
    with_sinks: bool = False,
):
    import mlx.core as mx
    import numpy as np

    mx.random.seed(seed)
    max_seq = max(seq_lens_list)
    total_valid = sum(seq_lens_list)
    pool_size = total_valid + batch_size + 16

    # Reserve slot 0 with NaN poison to verify out-of-range page_table columns
    # are never read by 1-pass or 2-pass kernels.
    pool_k = mx.random.normal((pool_size, num_kv_heads, head_dim)).astype(dtype) * 0.5
    pool_v = mx.random.normal((pool_size, num_kv_heads, head_dim)).astype(dtype) * 0.5
    nan_slot = mx.full((1, num_kv_heads, head_dim), float("nan"), dtype=dtype)
    pool_k[0:1] = nan_slot
    pool_v[0:1] = nan_slot

    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.arange(1, pool_size, dtype=np.int32))
    table_np = np.zeros((batch_size, max_seq), dtype=np.int32)
    cursor = 0
    for i, length in enumerate(seq_lens_list):
        if length > 0:
            table_np[i, :length] = perm[cursor : cursor + length]
            cursor += length

    q = mx.random.normal((batch_size, num_qo_heads, head_dim)).astype(dtype) * 0.5
    page_table = mx.array(table_np, dtype=mx.int32)
    seq_lens = mx.array(seq_lens_list, dtype=mx.int32)
    sinks = (
        (mx.random.normal((num_qo_heads,)) * 0.5).astype(dtype) if with_sinks else None
    )
    mx.eval(q, pool_k, pool_v, page_table, seq_lens)
    if sinks is not None:
        mx.eval(sinks)
    return q, pool_k, pool_v, page_table, seq_lens, sinks


def _make_poisoned_quant_pool_inputs(
    *,
    batch_size: int,
    seq_lens_list: list[int],
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype,
    bits: int,
    group_size: int = 64,
    seed: int = 0,
    with_sinks: bool = False,
):
    import mlx.core as mx

    q, raw_k, raw_v, page_table, seq_lens, sinks = _make_poisoned_pool_inputs(
        batch_size=batch_size,
        seq_lens_list=seq_lens_list,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        seed=seed,
        with_sinks=with_sinks,
    )
    # Replace slot 0 NaNs temporarily so mx.quantize only touches valid data,
    # then poison slot 0 scales/biases with NaN to ensure slot 0 is never read.
    raw_k[0:1] = mx.zeros((1, num_kv_heads, head_dim), dtype=dtype)
    raw_v[0:1] = mx.zeros((1, num_kv_heads, head_dim), dtype=dtype)
    k_q, k_s, k_b = mx.quantize(raw_k, group_size=group_size, bits=bits)
    v_q, v_s, v_b = mx.quantize(raw_v, group_size=group_size, bits=bits)

    nan_meta = mx.full(k_s[0:1].shape, float("nan"), dtype=dtype)
    k_s[0:1] = nan_meta
    k_b[0:1] = nan_meta
    v_s[0:1] = nan_meta
    v_b[0:1] = nan_meta
    mx.eval(k_q, k_s, k_b, v_q, v_s, v_b)
    return q, k_q, k_s, k_b, v_q, v_s, v_b, page_table, seq_lens, sinks


@unittest.skipUnless(
    _has_metal_paged_decode(),
    "Requires Apple Silicon MLX and compiled sgl_kernel._metal",
)
class TestMetalPagedDecodeAttn(unittest.TestCase):
    def test_head_dims_gqa_and_dtypes_1pass(self):
        import mlx.core as mx
        from sgl_kernel.metal import paged_decode_attn

        configs = [
            (4, [1, 7, 33, 64], 8, 8, 64, mx.float32, False),
            (4, [3, 19, 64, 128], 16, 8, 128, mx.float16, False),
            (8, [1, 15, 63, 127, 128, 255, 256, 300], 32, 8, 128, mx.bfloat16, False),
            (4, [5, 16, 31, 48], 16, 2, 256, mx.float16, False),
            (4, [4, 12, 32, 64], 12, 4, 128, mx.bfloat16, True),
        ]
        for idx, (bs, slens, nq, nk, hd, dtype, with_sinks) in enumerate(configs):
            with self.subTest(
                bs=bs, nq=nq, nk=nk, hd=hd, dtype=dtype, sinks=with_sinks
            ):
                q, k_pool, v_pool, page_table, seq_lens, sinks = (
                    _make_poisoned_pool_inputs(
                        batch_size=bs,
                        seq_lens_list=slens,
                        num_qo_heads=nq,
                        num_kv_heads=nk,
                        head_dim=hd,
                        dtype=dtype,
                        seed=100 + idx,
                        with_sinks=with_sinks,
                    )
                )
                scale = 1.0 / math.sqrt(hd)
                got = paged_decode_attn(
                    q,
                    k_pool,
                    v_pool,
                    page_table,
                    seq_lens,
                    head_dim=hd,
                    num_qo_heads=nq,
                    num_kv_heads=nk,
                    scale=scale,
                    sinks=sinks,
                )
                ref = _reference_paged_decode(
                    q, k_pool, v_pool, page_table, seq_lens, scale=scale, sinks=sinks
                )
                mx.eval(got, ref)
                atol, rtol = _tolerances(dtype)
                self.assertFalse(mx.isnan(got).any().item())
                self.assertTrue(
                    mx.allclose(
                        got.astype(mx.float32),
                        ref.astype(mx.float32),
                        atol=atol,
                        rtol=rtol,
                    ).item()
                )

    def test_ragged_split_kv_2pass(self):
        import mlx.core as mx
        from sgl_kernel.metal import paged_decode_attn

        cases = [
            # Ragged across 1..4096 with multiple partition boundaries (256, 512)
            ([1, 7, 255, 256, 257, 1024, 2049, 4096], 16, 4, 128, mx.float16, False),
            ([1, 257, 513, 2048], 32, 8, 128, mx.bfloat16, True),
            ([128, 512, 1025, 1536], 16, 8, 64, mx.float32, True),
            ([64, 600, 1200, 2048], 8, 2, 256, mx.float16, False),
        ]
        for idx, (slens, nq, nk, hd, dtype, with_sinks) in enumerate(cases):
            bs = len(slens)
            with self.subTest(bs=bs, slens=slens, hd=hd, dtype=dtype, sinks=with_sinks):
                q, k_pool, v_pool, page_table, seq_lens, sinks = (
                    _make_poisoned_pool_inputs(
                        batch_size=bs,
                        seq_lens_list=slens,
                        num_qo_heads=nq,
                        num_kv_heads=nk,
                        head_dim=hd,
                        dtype=dtype,
                        seed=200 + idx,
                        with_sinks=with_sinks,
                    )
                )
                scale = 1.0 / math.sqrt(hd)
                got = paged_decode_attn(
                    q,
                    k_pool,
                    v_pool,
                    page_table,
                    seq_lens,
                    head_dim=hd,
                    num_qo_heads=nq,
                    num_kv_heads=nk,
                    scale=scale,
                    sinks=sinks,
                )
                ref = _reference_paged_decode(
                    q, k_pool, v_pool, page_table, seq_lens, scale=scale, sinks=sinks
                )
                mx.eval(got, ref)
                atol, rtol = _tolerances(dtype)
                self.assertFalse(mx.isnan(got).any().item())
                self.assertTrue(
                    mx.allclose(
                        got.astype(mx.float32),
                        ref.astype(mx.float32),
                        atol=atol,
                        rtol=rtol,
                    ).item()
                )

    def test_write_kv_fused_scatter_and_skip_sentinel(self):
        import mlx.core as mx
        from sgl_kernel.metal import paged_decode_attn_write_kv

        bs, nq, nk, hd = 4, 16, 4, 128
        dtype = mx.float16
        prefix_lens = [5, 128, 512, 1024]
        valid_lens = [length + 1 for length in prefix_lens]
        q, k_pool, v_pool, page_table, _, sinks = _make_poisoned_pool_inputs(
            batch_size=bs,
            seq_lens_list=valid_lens,
            num_qo_heads=nq,
            num_kv_heads=nk,
            head_dim=hd,
            dtype=dtype,
            seed=300,
            with_sinks=True,
        )
        # Replace the last valid slot of each request with fresh k_new/v_new via write_kv
        write_slots_list = [
            int(page_table[i, valid_lens[i] - 1].item()) for i in range(bs)
        ]
        write_slots = mx.array(write_slots_list, dtype=mx.int32)
        k_new = mx.random.normal((bs, nk, hd)).astype(dtype) * 0.5
        v_new = mx.random.normal((bs, nk, hd)).astype(dtype) * 0.5
        seq_lens = mx.array(valid_lens, dtype=mx.int32)
        mx.eval(k_new, v_new, write_slots, seq_lens)

        k_pool_ref = mx.array(k_pool)
        v_pool_ref = mx.array(v_pool)
        for i, slot in enumerate(write_slots_list):
            k_pool_ref[slot] = k_new[i]
            v_pool_ref[slot] = v_new[i]
        mx.eval(k_pool_ref, v_pool_ref)

        scale = 1.0 / math.sqrt(hd)
        got, k_pool_new, v_pool_new = paged_decode_attn_write_kv(
            q,
            k_new,
            v_new,
            k_pool,
            v_pool,
            page_table,
            seq_lens,
            write_slots,
            head_dim=hd,
            num_qo_heads=nq,
            num_kv_heads=nk,
            scale=scale,
            sinks=sinks,
        )
        ref = _reference_paged_decode(
            q,
            k_pool_ref,
            v_pool_ref,
            page_table,
            seq_lens,
            scale=scale,
            sinks=sinks,
        )
        mx.eval(got, k_pool_new, v_pool_new, ref)

        atol, rtol = _tolerances(dtype)
        self.assertTrue(
            mx.allclose(
                got.astype(mx.float32),
                ref.astype(mx.float32),
                atol=atol,
                rtol=rtol,
            ).item()
        )
        for i, slot in enumerate(write_slots_list):
            self.assertTrue(mx.allclose(k_pool_new[slot], k_new[i], atol=1e-4).item())
            self.assertTrue(mx.allclose(v_pool_new[slot], v_new[i], atol=1e-4).item())

        # Negative write_slot skips write without modifying pool
        skip_slots = mx.array([-1] * bs, dtype=mx.int32)
        before_k = mx.array(k_pool_new[write_slots_list[0]])
        mx.eval(before_k)
        _, k_pool_skip, _ = paged_decode_attn_write_kv(
            q,
            mx.zeros_like(k_new),
            mx.zeros_like(v_new),
            k_pool_new,
            v_pool_new,
            page_table,
            seq_lens,
            skip_slots,
            head_dim=hd,
            num_qo_heads=nq,
            num_kv_heads=nk,
            scale=scale,
            sinks=None,
        )
        mx.eval(k_pool_skip)
        self.assertTrue(
            mx.allclose(k_pool_skip[write_slots_list[0]], before_k, atol=1e-5).item()
        )

    def _assert_no_leak(self, *, evaluate: bool, write_kv: bool):
        import mlx.core as mx
        from sgl_kernel.metal import paged_decode_attn, paged_decode_attn_write_kv

        bs, nq, nk, hd = 4, 8, 4, 64
        slens = [16, 64, 300, 600]
        q, k_pool, v_pool, page_table, seq_lens, sinks = _make_poisoned_pool_inputs(
            batch_size=bs,
            seq_lens_list=slens,
            num_qo_heads=nq,
            num_kv_heads=nk,
            head_dim=hd,
            dtype=mx.float16,
            seed=400,
            with_sinks=True,
        )
        k_new = mx.random.normal((bs, nk, hd)).astype(mx.float16)
        v_new = mx.random.normal((bs, nk, hd)).astype(mx.float16)
        write_slots = mx.array(
            [int(page_table[i, slens[i] - 1].item()) for i in range(bs)],
            dtype=mx.int32,
        )
        mx.eval(k_new, v_new, write_slots)
        scale = 1.0 / math.sqrt(hd)

        def invoke():
            if write_kv:
                return paged_decode_attn_write_kv(
                    q,
                    k_new,
                    v_new,
                    k_pool,
                    v_pool,
                    page_table,
                    seq_lens,
                    write_slots,
                    head_dim=hd,
                    num_qo_heads=nq,
                    num_kv_heads=nk,
                    scale=scale,
                    sinks=sinks,
                )
            return paged_decode_attn(
                q,
                k_pool,
                v_pool,
                page_table,
                seq_lens,
                head_dim=hd,
                num_qo_heads=nq,
                num_kv_heads=nk,
                scale=scale,
                sinks=sinks,
            )

        for _ in range(10):
            res = invoke()
            mx.eval(*(res if isinstance(res, tuple) else (res,)))
            del res
        gc.collect()
        mx.synchronize()
        baseline = mx.get_active_memory()

        for _ in range(1000):
            res = invoke()
            if evaluate:
                mx.eval(*(res if isinstance(res, tuple) else (res,)))
            del res
        gc.collect()
        mx.synchronize()
        delta = mx.get_active_memory() - baseline
        self.assertEqual(
            delta,
            0,
            f"active memory grew by {delta} bytes (evaluate={evaluate}, write_kv={write_kv})",
        )

    def test_no_memory_leak(self):
        for evaluate in (False, True):
            for write_kv in (False, True):
                with self.subTest(evaluate=evaluate, write_kv=write_kv):
                    self._assert_no_leak(evaluate=evaluate, write_kv=write_kv)

    def test_quant_1pass_and_2pass_match_dequant_reference(self):
        import mlx.core as mx
        from sgl_kernel.metal import paged_decode_attn_quant

        configs = [
            # 1-pass cases
            (8, 4, [1, 7, 33, 64], 8, 8, 64, mx.float32, False),
            (4, 4, [3, 19, 64, 128], 16, 4, 128, mx.float16, False),
            (8, 4, [5, 16, 31, 48], 16, 2, 256, mx.float16, False),
            (4, 4, [4, 12, 32, 64], 12, 4, 128, mx.bfloat16, True),
            # 2-pass Split-KV ragged cases
            (
                8,
                8,
                [1, 7, 255, 256, 257, 1024, 2049, 4096],
                16,
                4,
                128,
                mx.float16,
                False,
            ),
            (4, 4, [1, 257, 513, 2048], 32, 8, 128, mx.bfloat16, True),
            (8, 4, [128, 512, 1025, 1536], 16, 8, 64, mx.float32, True),
            (4, 4, [64, 600, 1200, 2048], 8, 2, 256, mx.float16, False),
        ]
        for idx, (bits, bs, slens, nq, nk, hd, dtype, with_sinks) in enumerate(configs):
            with self.subTest(
                bits=bits,
                bs=bs,
                slens=slens,
                nq=nq,
                nk=nk,
                hd=hd,
                dtype=dtype,
                sinks=with_sinks,
            ):
                q, k_q, k_s, k_b, v_q, v_s, v_b, page_table, seq_lens, sinks = (
                    _make_poisoned_quant_pool_inputs(
                        batch_size=bs,
                        seq_lens_list=slens,
                        num_qo_heads=nq,
                        num_kv_heads=nk,
                        head_dim=hd,
                        dtype=dtype,
                        bits=bits,
                        seed=500 + idx,
                        with_sinks=with_sinks,
                    )
                )
                scale = 1.0 / math.sqrt(hd)
                got = paged_decode_attn_quant(
                    q,
                    k_q,
                    k_s,
                    k_b,
                    v_q,
                    v_s,
                    v_b,
                    page_table,
                    seq_lens,
                    head_dim=hd,
                    num_qo_heads=nq,
                    num_kv_heads=nk,
                    scale=scale,
                    bits=bits,
                    group_size=64,
                    sinks=sinks,
                )
                # Independent reference: dequantize valid slots and compute exact float SDPA
                k_deq = mx.dequantize(
                    k_q[1:], k_s[1:], k_b[1:], group_size=64, bits=bits
                )
                v_deq = mx.dequantize(
                    v_q[1:], v_s[1:], v_b[1:], group_size=64, bits=bits
                )
                nan_slot = mx.full((1, nk, hd), float("nan"), dtype=dtype)
                k_pool_deq = mx.concatenate([nan_slot, k_deq.astype(dtype)], axis=0)
                v_pool_deq = mx.concatenate([nan_slot, v_deq.astype(dtype)], axis=0)
                ref = _reference_paged_decode(
                    q,
                    k_pool_deq,
                    v_pool_deq,
                    page_table,
                    seq_lens,
                    scale=scale,
                    sinks=sinks,
                )
                mx.eval(got, ref)
                atol, rtol = _tolerances(dtype)
                self.assertFalse(mx.isnan(got).any().item())
                self.assertTrue(
                    mx.allclose(
                        got.astype(mx.float32),
                        ref.astype(mx.float32),
                        atol=atol,
                        rtol=rtol,
                    ).item()
                )

    def test_quant_write_kv_mx_dequantize_compatibility_and_skip_sentinel(self):
        import mlx.core as mx
        from sgl_kernel.metal import paged_decode_attn_quant_write_kv

        cases = [
            (8, 4, [5, 128, 512, 1024], 16, 4, 128, mx.float16, True),
            (4, 4, [3, 64, 300, 600], 16, 4, 128, mx.bfloat16, False),
            (8, 2, [4, 32], 8, 4, 64, mx.float32, False),
            (4, 2, [8, 40], 8, 2, 256, mx.float16, True),
        ]
        for idx, (bits, bs, prefix_lens, nq, nk, hd, dtype, with_sinks) in enumerate(
            cases
        ):
            with self.subTest(bits=bits, hd=hd, dtype=dtype, sinks=with_sinks):
                valid_lens = [length + 1 for length in prefix_lens]
                q, k_q, k_s, k_b, v_q, v_s, v_b, page_table, seq_lens, sinks = (
                    _make_poisoned_quant_pool_inputs(
                        batch_size=bs,
                        seq_lens_list=valid_lens,
                        num_qo_heads=nq,
                        num_kv_heads=nk,
                        head_dim=hd,
                        dtype=dtype,
                        bits=bits,
                        seed=600 + idx,
                        with_sinks=with_sinks,
                    )
                )
                write_slots_list = [
                    int(page_table[i, valid_lens[i] - 1].item()) for i in range(bs)
                ]
                write_slots = mx.array(write_slots_list, dtype=mx.int32)
                k_new = mx.random.normal((bs, nk, hd)).astype(dtype) * 0.5
                v_new = mx.random.normal((bs, nk, hd)).astype(dtype) * 0.5
                # Exercise constant (g_max == g_min) and all-negative groups in slot 0 of batch
                k_new[0, 0, :64] = mx.zeros((64,), dtype=dtype)
                v_new[0, 0, :64] = mx.full((64,), -1.5, dtype=dtype)
                if hd >= 128:
                    k_new[0, 0, 64:128] = -mx.abs(k_new[0, 0, 64:128]) - 0.5
                mx.eval(k_new, v_new, write_slots)

                scale = 1.0 / math.sqrt(hd)
                got, k_qn, k_sn, k_bn, v_qn, v_sn, v_bn = (
                    paged_decode_attn_quant_write_kv(
                        q,
                        k_new,
                        v_new,
                        k_q,
                        k_s,
                        k_b,
                        v_q,
                        v_s,
                        v_b,
                        page_table,
                        seq_lens,
                        write_slots,
                        head_dim=hd,
                        num_qo_heads=nq,
                        num_kv_heads=nk,
                        scale=scale,
                        bits=bits,
                        group_size=64,
                        sinks=sinks,
                    )
                )
                mx.eval(got, k_qn, k_sn, k_bn, v_qn, v_sn, v_bn)

                # Verify mx.dequantize and mx.quantized_matmul compatibility on written slots
                slots_mx = mx.array(write_slots_list, dtype=mx.int32)
                k_deq_written = mx.dequantize(
                    k_qn[slots_mx],
                    k_sn[slots_mx],
                    k_bn[slots_mx],
                    group_size=64,
                    bits=bits,
                ).astype(dtype)
                v_deq_written = mx.dequantize(
                    v_qn[slots_mx],
                    v_sn[slots_mx],
                    v_bn[slots_mx],
                    group_size=64,
                    bits=bits,
                ).astype(dtype)
                mx.eval(k_deq_written, v_deq_written)

                # Quantization accuracy bound: half-step of quantized bin width
                step_tol = (1.0 / 255.0 if bits == 8 else 1.0 / 15.0) * 4.0 + (
                    2e-2 if dtype == mx.bfloat16 else 5e-3
                )
                self.assertLess(
                    mx.max(
                        mx.abs(
                            k_deq_written.astype(mx.float32) - k_new.astype(mx.float32)
                        )
                    ).item(),
                    step_tol,
                )
                self.assertLess(
                    mx.max(
                        mx.abs(
                            v_deq_written.astype(mx.float32) - v_new.astype(mx.float32)
                        )
                    ).item(),
                    step_tol,
                )
                # Constant/zero groups must round-trip exactly
                self.assertEqual(
                    mx.max(mx.abs(k_deq_written[0, 0, :64].astype(mx.float32))).item(),
                    0.0,
                )
                self.assertAlmostEqual(
                    mx.max(
                        mx.abs(v_deq_written[0, 0, :64].astype(mx.float32) + 1.5)
                    ).item(),
                    0.0,
                    places=2,
                )

                # Compatibility with mx.quantized_matmul (RadixCache / pure-MLX fallback path)
                q_probe = q[:, :nk, None, :]
                mm_q = mx.quantized_matmul(
                    q_probe,
                    k_qn[slots_mx][:, :, None, :],
                    k_sn[slots_mx][:, :, None, :],
                    k_bn[slots_mx][:, :, None, :],
                    transpose=True,
                    group_size=64,
                    bits=bits,
                )
                mm_ref = q_probe @ k_deq_written[:, :, None, :].swapaxes(-1, -2)
                mx.eval(mm_q, mm_ref)
                atol, rtol = _tolerances(dtype)
                self.assertTrue(
                    mx.allclose(
                        mm_q.astype(mx.float32),
                        mm_ref.astype(mx.float32),
                        atol=max(atol, 5e-3),
                        rtol=rtol,
                    ).item()
                )

                # Verify attention output matches reference over the dequantized updated pool
                k_deq_all = mx.dequantize(
                    k_qn[1:], k_sn[1:], k_bn[1:], group_size=64, bits=bits
                ).astype(dtype)
                v_deq_all = mx.dequantize(
                    v_qn[1:], v_sn[1:], v_bn[1:], group_size=64, bits=bits
                ).astype(dtype)
                nan_slot = mx.full((1, nk, hd), float("nan"), dtype=dtype)
                ref = _reference_paged_decode(
                    q,
                    mx.concatenate([nan_slot, k_deq_all], axis=0),
                    mx.concatenate([nan_slot, v_deq_all], axis=0),
                    page_table,
                    seq_lens,
                    scale=scale,
                    sinks=sinks,
                )
                mx.eval(ref)
                self.assertFalse(mx.isnan(got).any().item())
                self.assertTrue(
                    mx.allclose(
                        got.astype(mx.float32),
                        ref.astype(mx.float32),
                        atol=atol,
                        rtol=rtol,
                    ).item()
                )

                # Negative write_slots sentinel skips write without modifying pool
                skip_slots = mx.array([-1] * bs, dtype=mx.int32)
                before_kq = mx.array(k_qn[write_slots_list[0]])
                before_ks = mx.array(k_sn[write_slots_list[0]])
                before_kb = mx.array(k_bn[write_slots_list[0]])
                mx.eval(before_kq, before_ks, before_kb)
                _, k_qs, k_ss, k_bs, _, _, _ = paged_decode_attn_quant_write_kv(
                    q,
                    mx.full(k_new.shape, 99.0, dtype=dtype),
                    mx.full(v_new.shape, -99.0, dtype=dtype),
                    k_qn,
                    k_sn,
                    k_bn,
                    v_qn,
                    v_sn,
                    v_bn,
                    page_table,
                    seq_lens,
                    skip_slots,
                    head_dim=hd,
                    num_qo_heads=nq,
                    num_kv_heads=nk,
                    scale=scale,
                    bits=bits,
                    group_size=64,
                    sinks=None,
                )
                mx.eval(k_qs, k_ss, k_bs)
                self.assertTrue(
                    mx.array_equal(k_qs[write_slots_list[0]], before_kq).item()
                )
                self.assertTrue(
                    mx.array_equal(k_ss[write_slots_list[0]], before_ks).item()
                )
                self.assertTrue(
                    mx.array_equal(k_bs[write_slots_list[0]], before_kb).item()
                )

    def _assert_quant_no_leak(self, *, bits: int, evaluate: bool, write_kv: bool):
        import mlx.core as mx
        from sgl_kernel.metal import (
            paged_decode_attn_quant,
            paged_decode_attn_quant_write_kv,
        )

        bs, nq, nk, hd = 4, 8, 4, 64
        slens = [16, 64, 300, 600]
        q, k_q, k_s, k_b, v_q, v_s, v_b, page_table, seq_lens, sinks = (
            _make_poisoned_quant_pool_inputs(
                batch_size=bs,
                seq_lens_list=slens,
                num_qo_heads=nq,
                num_kv_heads=nk,
                head_dim=hd,
                dtype=mx.float16,
                bits=bits,
                seed=700 + bits,
                with_sinks=True,
            )
        )
        k_new = mx.random.normal((bs, nk, hd)).astype(mx.float16)
        v_new = mx.random.normal((bs, nk, hd)).astype(mx.float16)
        write_slots = mx.array(
            [int(page_table[i, slens[i] - 1].item()) for i in range(bs)],
            dtype=mx.int32,
        )
        mx.eval(k_new, v_new, write_slots)
        scale = 1.0 / math.sqrt(hd)

        def invoke():
            if write_kv:
                return paged_decode_attn_quant_write_kv(
                    q,
                    k_new,
                    v_new,
                    k_q,
                    k_s,
                    k_b,
                    v_q,
                    v_s,
                    v_b,
                    page_table,
                    seq_lens,
                    write_slots,
                    head_dim=hd,
                    num_qo_heads=nq,
                    num_kv_heads=nk,
                    scale=scale,
                    bits=bits,
                    group_size=64,
                    sinks=sinks,
                )
            return paged_decode_attn_quant(
                q,
                k_q,
                k_s,
                k_b,
                v_q,
                v_s,
                v_b,
                page_table,
                seq_lens,
                head_dim=hd,
                num_qo_heads=nq,
                num_kv_heads=nk,
                scale=scale,
                bits=bits,
                group_size=64,
                sinks=sinks,
            )

        for _ in range(10):
            res = invoke()
            mx.eval(*(res if isinstance(res, tuple) else (res,)))
            del res
        gc.collect()
        mx.synchronize()
        baseline = mx.get_active_memory()

        for _ in range(1000):
            res = invoke()
            if evaluate:
                mx.eval(*(res if isinstance(res, tuple) else (res,)))
            del res
        gc.collect()
        mx.synchronize()
        delta = mx.get_active_memory() - baseline
        self.assertEqual(
            delta,
            0,
            f"quant active memory grew by {delta} bytes (bits={bits}, evaluate={evaluate}, write_kv={write_kv})",
        )

    def test_quant_no_memory_leak(self):
        for bits in (8, 4):
            for evaluate in (False, True):
                for write_kv in (False, True):
                    with self.subTest(bits=bits, evaluate=evaluate, write_kv=write_kv):
                        self._assert_quant_no_leak(
                            bits=bits, evaluate=evaluate, write_kv=write_kv
                        )


if __name__ == "__main__":
    unittest.main()
