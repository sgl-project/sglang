"""gfx950 DeepSeek-V4 attention-block kernels vs the stock chains they replace, bit for bit:
the wqkv_a split-K reduce + q_norm + fp8 quant (q front), the ck_tile wo_b / wq_b prefill
instances, and the bf16-input C4 / C128 compress kernels."""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

Q_LORA_RANK = 1536


def _gfx950():
    return (
        bool(torch.version.hip)
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


def _fp8_operands(m, n, k, seed, dev):
    """fp8 activations / bpreshuffled-layout weights with fp32 block scales, x_scale
    column-major as aiter_w8a8_block_fp8_linear hands it to the bpreshuffle GEMM."""
    from aiter.ops.shuffle import shuffle_weight

    g = torch.Generator(device=dev).manual_seed(seed)
    xq = (torch.randn(m, k, device=dev, generator=g) * 2).to(torch.float8_e4m3fn)
    w = (torch.randn(n, k, device=dev, generator=g) * 2).to(torch.float8_e4m3fn)
    wq = shuffle_weight(w, (16, 16))
    xs = torch.rand(m, k // 128, device=dev, generator=g) * 0.01 + 0.001
    xs = xs.t().contiguous().t()
    ws = torch.rand(n // 128, k // 128, device=dev, generator=g) * 0.01 + 0.001
    return xq, wq, xs, ws


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestDsv4AttnBlockQFront(CustomTestCase):
    def test_q_front_matches_stock_chain(self):
        from aiter import gemm_a8w8_blockscale_bpreshuffle
        from aiter.ops.triton.fused_fp8_quant import fused_rms_fp8_group_quant

        from sglang.kernels.ops.attention.dsv4.q_front_fused_hip import (
            fused_qkv_a_reduce_q_norm_quant,
        )
        from sglang.kernels.ops.gemm.dsv4_attn_blockscale_hip import (
            wqkv_a_split_k_partials,
        )

        dev = torch.device("cuda", 0)
        g = torch.Generator(device=dev).manual_seed(7)
        norm_w = (torch.rand(Q_LORA_RANK, device=dev, generator=g) + 0.5).bfloat16()
        fused_rows = 0
        for m in (1, 7, 28, 56, 77, 80, 120, 154, 200, 256):
            for transpose_scale in (True, False):
                with self.subTest(m=m, transpose_scale=transpose_scale):
                    xq, wq, xs, ws = _fp8_operands(m, 2048, 7168, m, dev)
                    stock_qkv = gemm_a8w8_blockscale_bpreshuffle(
                        xq, wq, xs, ws, dtype=torch.bfloat16
                    )
                    parts = wqkv_a_split_k_partials(xq, wq, xs, ws)
                    if parts is None:
                        continue  # the tuned table does not run Triton at this M
                    if parts.dim() == 2:
                        self.assertTrue(torch.equal(parts, stock_qkv))
                        continue
                    fused_rows += 1
                    qkv, normed, q8, bs = fused_qkv_a_reduce_q_norm_quant(
                        parts, norm_w, 1e-6, Q_LORA_RANK, transpose_scale
                    )
                    self.assertTrue(torch.equal(qkv, stock_qkv))
                    (sq8, sbs), snormed, _, _ = fused_rms_fp8_group_quant(
                        stock_qkv[:, :Q_LORA_RANK],
                        norm_w,
                        1e-6,
                        inp2=None,
                        inp2_weight=None,
                        inp2_epsilon=None,
                        group_size=128,
                        dtype_quant=torch.float8_e4m3fn,
                        res1=None,
                        output_unquantized_inp1=True,
                        transpose_scale=transpose_scale,
                    )
                    self.assertTrue(torch.equal(normed, snormed))
                    self.assertTrue(
                        torch.equal(q8.view(torch.uint8), sq8.view(torch.uint8))
                    )
                    self.assertTrue(
                        torch.equal(bs.contiguous().view(-1), sbs.contiguous().view(-1))
                    )
        self.assertGreater(fused_rows, 0, "no row count ran the split-K q front")


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestDsv4AttnBlockPrefillTiles(CustomTestCase):
    def _check(self, table, n, k, rows):
        from aiter import gemm_a8w8_blockscale_bpreshuffle

        from sglang.kernels.ops.gemm.dsv4_attn_blockscale_hip import (
            prefill_tile_gemm,
        )

        dev = torch.device("cuda", 0)
        for m in rows:
            with self.subTest(n=n, k=k, m=m):
                xq, wq, xs, ws = _fp8_operands(m, n, k, m, dev)
                out = prefill_tile_gemm(xq, wq, xs, ws, table=table)
                self.assertIsNotNone(out)
                stock = gemm_a8w8_blockscale_bpreshuffle(
                    xq, wq, xs, ws, dtype=torch.bfloat16
                )
                self.assertTrue(torch.equal(out, stock))
                del out, stock
        xq, wq, xs, ws = _fp8_operands(512, n, k, 0, dev)
        self.assertIsNone(prefill_tile_gemm(xq, wq, xs, ws, table=table))

    def test_wo_b_tiles(self):
        from sglang.kernels.ops.gemm.dsv4_attn_blockscale_hip import (
            WO_B_PREFILL_TILES,
        )

        self._check(WO_B_PREFILL_TILES, 7168, 16384, (1000, 1100, 1180, 1756, 2048))

    def test_wq_b_16k_row_split(self):
        from sglang.kernels.ops.gemm.dsv4_attn_blockscale_hip import WQ_B_16K_TILES

        self._check(WQ_B_16K_TILES, 65536, 1536, (15361, 16384))


# Exact in bf16 and far outside what the compress kernels produce from these inputs.
_UNWRITTEN = -8192.0


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestDsv4CompressBf16In(CustomTestCase):
    """compress_forward_bf16in(bf16) == compress_forward(bf16.float()) on the output and
    the state pool, across a prefill and the decode steps after it."""

    def _run(self, ratio, head_dim, out_dtype):
        from sglang.kernels.ops.attention.dsv4 import compress_forward
        from sglang.kernels.ops.attention.dsv4.compress import compress_forward_bf16in
        from sglang.test.kernels.deepseek_v4.common import (
            make_paged_context,
            make_state_pool,
            to_seq_extend,
        )

        dev = torch.device("cuda", 0)
        ctx = make_paged_context(bs=2, compress_ratio=ratio, head_dim=head_dim)
        width = head_dim * (4 if ratio == 4 else 2)
        prefix = (300, 517)
        steps = ratio + 1
        g = torch.Generator(device=dev).manual_seed(ratio * 1000 + head_dim)
        kv = (
            torch.randn(sum(prefix) + 2 * steps, width, device=dev, generator=g)
        ).bfloat16()
        ape = torch.randn(
            ratio * (2 if ratio == 4 else 1), head_dim, device=dev, generator=g
        )
        pools = [make_state_pool(ctx.num_pages, ratio, head_dim) for _ in range(2)]

        def both(plan, rows):
            num_out = plan[1].shape[0]
            outs = []
            for i, pool in enumerate(pools):
                # Rows the kernel skips (decode steps off a compress boundary) keep the
                # sentinel, so both legs compare equal there instead of on uninitialized memory.
                out = torch.full(
                    (num_out, head_dim), _UNWRITTEN, dtype=out_dtype, device=dev
                )
                if i == 0:
                    outs.append(
                        compress_forward(
                            pool,
                            rows.float(),
                            ape,
                            plan,
                            head_dim=head_dim,
                            compress_ratio=ratio,
                            out=out,
                        )
                    )
                else:
                    outs.append(
                        compress_forward_bf16in(
                            pool,
                            rows,
                            ape,
                            plan,
                            head_dim=head_dim,
                            compress_ratio=ratio,
                            out=out,
                        )
                    )
            self.assertEqual(outs[0].dtype, outs[1].dtype)
            self.assertTrue(torch.equal(outs[0], outs[1]))
            self.assertTrue(torch.equal(pools[0], pools[1]))
            return int((outs[0] != _UNWRITTEN).any(dim=1).sum())

        seq_lens, extend_lens, num_q = to_seq_extend([(p, p) for p in prefix])
        plan = ctx.make_prefill_plan(seq_lens, extend_lens, num_q)
        self.assertGreater(both(plan, kv[:num_q]), 0)
        off = num_q
        decode_written = 0
        for s in range(steps):
            seq = torch.tensor(
                [p + s + 1 for p in prefix], dtype=torch.int64, device=dev
            )
            plan = ctx.make_decode_plan(seq)
            decode_written += both(plan, kv[off : off + 2])
            off += 2
        # ratio + 1 decode steps cross a compress boundary for every request.
        self.assertGreaterEqual(decode_written, 2)

    def test_c4_core(self):
        self._run(4, 512, torch.float32)

    def test_c4_indexer_bf16_out(self):
        self._run(4, 128, torch.bfloat16)

    def test_c128(self):
        self._run(128, 512, torch.float32)


if __name__ == "__main__":
    unittest.main()
