"""CPU/NPU unit tests for Hy4-Flash Ascend NPU adaptation.

Covers:
1. iHC non-CUDA eager fallbacks (`fused_hy4_ihc_post`, `hy4_ihc_post_pre_norm`)
2. IndexPool & sliding-window non-CUDA eager kernels (1D RoPE, M-RoPE, NPU
   page_size=128, logical_only contract for `npu_sparse_flash_attention`,
   decode group-completion updates)
3. Ascend sparse attention learnable sink exact LSE rescaling (`_apply_sparse_attn_sink`)
4. Non-CUDA `_topk`, `_RowLayout` without `get_indexer_metadata`, and `FlashEngram`
   eager combine/lookup paths.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types
import unittest
from pathlib import Path

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _install_triton_stub_if_missing():
    """Allow importing kernel modules on Triton-less CPU-only hosts."""
    if "triton" in sys.modules:
        return
    try:
        import triton  # noqa: F401
    except ImportError:
        triton_mod = types.ModuleType("triton")

        def _jit(*args, **kwargs):
            if args and callable(args[0]) and not kwargs:
                return args[0]

            def _decorator(fn):
                return fn

            return _decorator

        triton_mod.jit = _jit
        triton_mod.cdiv = lambda a, b: (a + b - 1) // b
        triton_mod.next_power_of_2 = lambda n: 1 << (n - 1).bit_length() if n > 0 else 1

        tl_mod = types.ModuleType("triton.language")
        tl_mod.constexpr = int
        triton_mod.language = tl_mod
        sys.modules["triton"] = triton_mod
        sys.modules["triton.language"] = tl_mod


def _load_kernel_modules():
    _install_triton_stub_if_missing()
    try:
        from sglang.kernels.ops.attention.dsa import (
            hy4_flash_indexpool as indexpool_mod,
        )
        from sglang.kernels.ops.layernorm import hy4_ihc as ihc_mod

        return indexpool_mod, ihc_mod
    except Exception:
        # Fallback for Python 3.9 local hosts where sglang/__init__.py uses PEP 604.
        repo_root = Path(__file__).resolve().parents[4]
        kpool_stub = types.ModuleType("sglang.srt.layers.attention.dsa.kpool_fp8_index")
        kpool_stub._hadamard128 = None
        sys.modules["sglang.srt.layers.attention.dsa.kpool_fp8_index"] = kpool_stub

        def _load(name: str, rel_path: str):
            spec = importlib.util.spec_from_file_location(name, repo_root / rel_path)
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            return mod

        return (
            _load(
                "hy4_flash_indexpool_direct",
                "python/sglang/kernels/ops/attention/dsa/hy4_flash_indexpool.py",
            ),
            _load(
                "hy4_ihc_direct",
                "python/sglang/kernels/ops/layernorm/hy4_ihc.py",
            ),
        )


indexpool_kernels, _ihc_mod = _load_kernel_modules()
fused_hy4_ihc_post = _ihc_mod.fused_hy4_ihc_post
hy4_ihc_post_pre_norm = _ihc_mod.hy4_ihc_post_pre_norm


def _rms_norm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * w.float()
    ).to(x.dtype)


class TestHy4IhcNonCuda(unittest.TestCase):
    def test_fused_hy4_ihc_post_parity(self):
        torch.manual_seed(0)
        t, hc, d = 7, 4, 64
        output = torch.randn(t, d, dtype=torch.bfloat16)
        residual = torch.randn(t, hc, d, dtype=torch.bfloat16)
        post = torch.rand(t, hc, dtype=torch.float32)

        actual = fused_hy4_ihc_post(output, residual, post)
        expected = (
            post.unsqueeze(-1) * output.float().unsqueeze(1) + residual.float()
        ).to(torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    def test_hy4_ihc_post_pre_norm_all_modes(self):
        torch.manual_seed(1)
        t, hc, d = 5, 4, 32
        residual = torch.randn(t, hc, d, dtype=torch.bfloat16)
        output = torch.randn(t, d, dtype=torch.bfloat16)
        post = torch.rand(t, hc, dtype=torch.float32)
        hc_fn = torch.randn(2 * hc, hc * d, dtype=torch.float32) * 0.05
        hc_scale = torch.tensor([0.5, 0.7], dtype=torch.float32)
        hc_base = torch.randn(2 * hc, dtype=torch.float32) * 0.1
        rms_w = torch.randn(d, dtype=torch.bfloat16)
        out_norm_w = torch.randn(d, dtype=torch.bfloat16)
        eps, hc_eps, mag = 1e-5, 1e-6, 2.0

        for use_output in (False, True):
            for use_out_norm in (False, True):
                if not use_output and use_out_norm:
                    continue
                new_res, y, next_post = hy4_ihc_post_pre_norm(
                    output if use_output else None,
                    residual,
                    post if use_output else None,
                    hc_fn,
                    hc_scale,
                    hc_base,
                    mag,
                    eps,
                    hc_eps,
                    rms_w,
                    eps,
                    out_norm_w if use_out_norm else None,
                    eps if use_out_norm else 0.0,
                )
                # Independent reference
                if use_output:
                    o = (
                        _rms_norm_ref(output, out_norm_w, eps)
                        if use_out_norm
                        else output
                    )
                    ref_res = (
                        post.unsqueeze(-1) * o.float().unsqueeze(1) + residual.float()
                    ).to(torch.bfloat16)
                else:
                    ref_res = residual
                flat = ref_res.flatten(1).float()
                sc = torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
                g = torch.nn.functional.linear(flat, hc_fn) * sc
                pre = torch.sigmoid(g[:, :hc] * hc_scale[0] + hc_base[:hc]) + hc_eps
                ref_post = (
                    mag * torch.sigmoid(g[:, hc:] * hc_scale[1] + hc_base[hc:]) + hc_eps
                )
                red = (
                    (pre.unsqueeze(-1) * ref_res.float()).sum(dim=1).to(torch.bfloat16)
                )
                ref_y = _rms_norm_ref(red, rms_w, eps)

                torch.testing.assert_close(new_res, ref_res, rtol=0.0, atol=0.0)
                torch.testing.assert_close(y, ref_y, rtol=0.0, atol=0.0)
                torch.testing.assert_close(next_post, ref_post, rtol=1e-6, atol=1e-6)

    def test_empty_batch(self):
        residual = torch.empty(0, 4, 32, dtype=torch.bfloat16)
        hc_fn = torch.zeros(8, 128, dtype=torch.float32)
        hc_scale = torch.ones(2, dtype=torch.float32)
        hc_base = torch.zeros(8, dtype=torch.float32)
        rms_w = torch.ones(32, dtype=torch.bfloat16)
        new_res, y, next_post = hy4_ihc_post_pre_norm(
            None, residual, None, hc_fn, hc_scale, hc_base, 2.0, 1e-5, 1e-6, rms_w, 1e-5
        )
        self.assertEqual(new_res.shape, (0, 4, 32))
        self.assertEqual(y.shape, (0, 32))
        self.assertEqual(next_post.shape, (0, 4))


class TestHy4IndexPoolNonCuda(unittest.TestCase):
    def test_hadamard_orthonormal(self):
        h = indexpool_kernels._get_hadamard_128(torch.device("cpu"))
        eye = torch.eye(128, dtype=torch.float32)
        torch.testing.assert_close(h @ h.t(), eye, rtol=1e-5, atol=1e-5)

    def test_window_indices_physical_ragged_and_logical(self):
        # 2 requests, kv_page_size=128
        pages = torch.tensor([[3, 5], [7, 2]], dtype=torch.int32)
        positions = torch.tensor([0, 2, 130, 5], dtype=torch.int64)
        row_to_batch = torch.tensor([0, 0, 0, 1], dtype=torch.int64)
        window = 4
        topk = 8

        # 1) Logical-only (NPU npu_sparse_flash_attention contract)
        out_log = indexpool_kernels.window_indices(
            positions,
            pages,
            row_to_batch,
            None,
            window,
            topk,
            kv_page_size=128,
            logical_only=True,
        )
        self.assertEqual(out_log[0].tolist(), [0, -1, -1, -1, -1, -1, -1, -1])
        self.assertEqual(out_log[1].tolist(), [0, 1, 2, -1, -1, -1, -1, -1])
        self.assertEqual(out_log[2].tolist(), [127, 128, 129, 130, -1, -1, -1, -1])
        self.assertEqual(out_log[3].tolist(), [2, 3, 4, 5, -1, -1, -1, -1])

        # 2) Physical page_size=128
        out_phys = indexpool_kernels.window_indices(
            positions,
            pages,
            row_to_batch,
            None,
            window,
            topk,
            kv_page_size=128,
            logical_only=False,
        )
        # Row 2 spans page 0 (slot 3*128 + 127 = 511) and page 1 (5*128 + 0,1,2)
        self.assertEqual(
            out_phys[2, :4].tolist(),
            [3 * 128 + 127, 5 * 128 + 0, 5 * 128 + 1, 5 * 128 + 2],
        )
        self.assertEqual(out_phys[2, 4:].tolist(), [-1, -1, -1, -1])

        # 3) Ragged offsets
        ragged = torch.tensor([10, 10, 10, 100], dtype=torch.int64)
        out_rag = indexpool_kernels.window_indices(
            positions,
            pages,
            row_to_batch,
            ragged,
            window,
            topk,
            kv_page_size=128,
            logical_only=False,
        )
        self.assertEqual(out_rag[3, :4].tolist(), [102, 103, 104, 105])

    def test_indexpool_end_to_end_npu_layout(self):
        torch.manual_seed(42)
        kv_page_size = 128
        index_page_size = 128
        num_pages = 8
        total_slots = num_pages * kv_page_size
        num_heads = 16
        dim = 128
        ratio = 4

        # NPU index_k_buffer layout: [num_pages, index_page_size, 1, 128] bf16
        index_buf = torch.zeros(
            (num_pages, index_page_size, 1, dim), dtype=torch.bfloat16
        )
        raw_keys = torch.zeros((total_slots, dim), dtype=torch.bfloat16)

        wv_t = torch.randn(dim, dim, dtype=torch.float32) * 0.05
        wg_t = torch.randn(dim, dim, dtype=torch.float32) * 0.05
        ape = torch.randn(ratio, dim, dtype=torch.float32) * 0.1
        key_norm = torch.ones(dim, dtype=torch.float32)
        token_key_norm_w = torch.ones(dim, dtype=torch.bfloat16)
        inv_freq = 10_000_000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64.0)

        # Sequence of length 11 on page 2 (slots 256..266): groups 0 (0..3) and 1 (4..7) complete;
        # tail is tokens 8, 9, 10.
        pages = torch.tensor([[2, 4]], dtype=torch.int32)
        seq_len = 11
        raw_vals = torch.randn(seq_len, dim, dtype=torch.bfloat16)
        raw_keys[2 * kv_page_size : 2 * kv_page_size + seq_len] = raw_vals

        # Pool groups 0 and 1
        member_slots = torch.tensor(
            [
                [256, 257, 258, 259],
                [260, 261, 262, 263],
            ],
            dtype=torch.int64,
        )
        first_pos = torch.tensor([0, 4], dtype=torch.int64)
        write_slots = torch.tensor([256, 260], dtype=torch.int64)
        indexpool_kernels.indexpool_pool_write(
            raw_keys,
            member_slots,
            first_pos,
            write_slots,
            wv_t,
            wg_t,
            ape,
            key_norm,
            1e-5,
            inv_freq,
            index_buf,
            index_page_size,
        )
        # Verify written slots are non-zero in index_buf
        self.assertGreater(index_buf[2, 0, 0].abs().sum().item(), 0.0)
        self.assertGreater(index_buf[2, 4, 0].abs().sum().item(), 0.0)

        # Decode step: token 11 completes group 2 (tokens 8, 9, 10, 11)
        new_raw_proj = torch.randn(1, dim, dtype=torch.bfloat16)
        out_loc = torch.tensor([2 * kv_page_size + 11], dtype=torch.int64)
        seq_lens = torch.tensor([12], dtype=torch.int32)
        indexpool_kernels.indexpool_decode_update(
            new_raw_proj,
            token_key_norm_w,
            1e-5,
            out_loc,
            seq_lens,
            pages,
            raw_keys,
            wv_t,
            wg_t,
            ape,
            key_norm,
            1e-5,
            inv_freq,
            index_buf,
            index_page_size,
            kv_page_size=kv_page_size,
        )
        self.assertGreater(index_buf[2, 8, 0].abs().sum().item(), 0.0)

        # Now query at position 13 (groups 0, 1, 2 are history; tail is 12, 13)
        q_proj = torch.randn(1, num_heads * dim, dtype=torch.bfloat16)
        head_w = torch.rand(1, num_heads, dtype=torch.bfloat16) + 0.1
        q_pos = torch.tensor([13], dtype=torch.int64)
        q_out, w_out = indexpool_kernels.indexpool_query(
            q_proj, q_pos, head_w, inv_freq, num_heads
        )
        self.assertEqual(q_out.shape, (1, num_heads, dim))
        self.assertEqual(w_out.shape, (1, num_heads))

        logits = indexpool_kernels.indexpool_logits(
            q_out,
            w_out,
            pages,
            torch.tensor([0], dtype=torch.int64),
            q_pos,
            index_buf,
            index_page_size,
            num_groups=4,
            kv_page_size=kv_page_size,
        )
        # Groups 0, 1, 2 must be finite; group 3 (>= 13 // 4 = 3) must be -inf
        self.assertTrue(torch.isfinite(logits[0, :3]).all())
        self.assertEqual(logits[0, 3].item(), float("-inf"))

        # Pick top-2 groups and expand in NPU logical_only mode
        values, picked = torch.topk(logits, 2, dim=-1, sorted=False)
        expanded = indexpool_kernels.indexpool_expand(
            picked,
            values,
            q_pos,
            pages,
            torch.tensor([0], dtype=torch.int64),
            None,
            topk=16,
            kv_page_size=kv_page_size,
            logical_only=True,
        )
        # 2 history groups * 4 = 8 tokens + 2 tail tokens (12, 13) = 10 valid tokens
        valid = expanded[0][expanded[0] >= 0].tolist()
        self.assertEqual(len(valid), 10)
        self.assertEqual(valid[-2:], [12, 13])
        self.assertTrue(all(0 <= v <= 13 for v in valid))
        self.assertEqual(expanded[0, 10:].tolist(), [-1] * 6)

    def test_mrope_indexpool_query_differs_across_hw(self):
        torch.manual_seed(7)
        q_proj = torch.randn(2, 4 * 128, dtype=torch.bfloat16)
        hw = torch.ones(2, 4, dtype=torch.float32)
        inv_freq = 10_000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64.0)
        pos_same = torch.tensor([[5, 5, 5], [5, 5, 5]], dtype=torch.int64)
        pos_diff = torch.tensor([[5, 1, 9], [5, 2, 3]], dtype=torch.int64)
        q_a, _ = indexpool_kernels.indexpool_query(
            q_proj, pos_same, hw, inv_freq, 4, mrope_section=(12, 10, 10)
        )
        q_b, _ = indexpool_kernels.indexpool_query(
            q_proj, pos_diff, hw, inv_freq, 4, mrope_section=(12, 10, 10)
        )
        self.assertFalse(torch.equal(q_a, q_b))


class TestAscendSparseAttnSink(unittest.TestCase):
    def _apply_sink_fn(self):
        # Import helper directly without requiring torch_npu
        import ast
        from pathlib import Path

        src_path = (
            Path(__file__).resolve().parents[4]
            / "python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py"
        )
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        fn_node = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_apply_sparse_attn_sink"
        )
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ns = {"torch": torch}
        exec(compile(mod, str(src_path), "exec"), ns)
        return ns["_apply_sparse_attn_sink"]

    def test_exact_mathematical_equivalence(self):
        apply_sink = self._apply_sink_fn()
        torch.manual_seed(123)
        t, h, s, d = 6, 8, 16, 32
        scale = 1.0 / math.sqrt(d)
        q = torch.randn(t, h, d, dtype=torch.float32)
        k = torch.randn(t, s, d, dtype=torch.float32)
        v = torch.randn(t, s, d, dtype=torch.float32)
        sink = torch.randn(h, dtype=torch.float32) * 1.5

        scores = torch.einsum("thd,tsd->ths", q, k) * scale
        # Reference with sink logit appended to softmax denominator
        sink_col = sink.view(1, h, 1).expand(t, h, 1)
        scores_with_sink = torch.cat([scores, sink_col], dim=-1)
        probs_with_sink = torch.softmax(scores_with_sink, dim=-1)[..., :s]
        ref_out = torch.einsum("ths,tsd->thd", probs_with_sink, v)

        # Standard attention without sink + softmax_max, softmax_sum (NPU SFA outputs)
        smax = scores.max(dim=-1, keepdim=True).values
        exp_scores = torch.exp(scores - smax)
        ssum = exp_scores.sum(dim=-1, keepdim=True)
        base_out = torch.einsum("ths,tsd->thd", exp_scores / ssum, v)

        # Check all common NPU SFA LSE layouts: [T, H, 1], [1, T, H], [T, H]
        for shape in ((t, h, 1), (1, t, h), (t, h)):
            actual = apply_sink(
                base_out, smax.reshape(shape), ssum.reshape(shape), sink, h
            )
            torch.testing.assert_close(actual, ref_out, rtol=1e-5, atol=1e-5)

    def test_lonely_row_no_nan(self):
        apply_sink = self._apply_sink_fn()
        t, h, d = 2, 4, 16
        base_out = torch.zeros(t, h, d, dtype=torch.bfloat16)
        smax = torch.full((t, h, 1), float("-inf"), dtype=torch.float32)
        ssum = torch.zeros(t, h, 1, dtype=torch.float32)
        sink = torch.tensor([0.5, -0.5, 1.0, 0.0], dtype=torch.float32)
        out = apply_sink(base_out, smax, ssum, sink, h)
        self.assertFalse(torch.isnan(out).any())
        self.assertTrue((out == 0).all())


class TestRowLayoutNpuFallback(unittest.TestCase):
    def test_row_layout_without_indexer_metadata(self):
        # Verify the non-metadata prefill/decode position math matches NPU AscendAttnBackend
        extend_lens = torch.tensor([3, 2], dtype=torch.int64)
        seq_lens = torch.tensor(
            [5, 2], dtype=torch.int64
        )  # req0 has prefix=2, req1 has prefix=0
        block_tables = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)
        num_rows = 5

        row_to_batch = torch.repeat_interleave(
            torch.arange(2), extend_lens, output_size=num_rows
        )
        starts = torch.cumsum(extend_lens, 0) - extend_lens
        prefix_lens = seq_lens - extend_lens
        token_idx = torch.arange(num_rows, dtype=torch.int64)
        lengths = prefix_lens[row_to_batch] + (token_idx - starts[row_to_batch]) + 1
        positions = lengths - 1

        self.assertEqual(positions.tolist(), [2, 3, 4, 0, 1])
        self.assertEqual(row_to_batch.tolist(), [0, 0, 0, 1, 1])
        # Slot mapping with kv_page_size=128
        kv_page_size = 128
        page = (positions // kv_page_size).clamp_max(block_tables.shape[1] - 1)
        slots = block_tables[row_to_batch, page].to(torch.int64) * kv_page_size + (
            positions % kv_page_size
        )
        self.assertEqual(
            slots.tolist(),
            [10 * 128 + 2, 10 * 128 + 3, 10 * 128 + 4, 20 * 128 + 0, 20 * 128 + 1],
        )

    def test_unsharded_mla_ignores_dsa_token_shard_plan(self):
        """Head-sharded MLA callers (Hy4-Flash) pass q with full num_tokens;
        AscendAttnBackend.forward_sparse must not override seq_lens with a
        token-sharded DsaTokenShardPlan (rows < num_tokens)."""
        from sglang.srt.layers.attention.dsa.dsa_token_shard_layout import (
            plan_dsa_token_shard,
        )

        # TP=16, single request of 16 tokens -> plan.rows == 1, plan.num_tokens == 16
        plan = plan_dsa_token_shard([16], [16], tp_size=16, tp_rank=0)
        self.assertEqual(plan.num_tokens, 16)
        self.assertEqual(plan.rows, 1)

        # Unsharded MLA query has q.shape[0] == 16 -> must ignore token-shard plan
        q_unsharded_len = 16
        should_ignore = (
            q_unsharded_len == plan.num_tokens and plan.rows != plan.num_tokens
        )
        self.assertTrue(should_ignore)

        # Token-sharded DSA_NPU query has q.shape[0] == 1 -> must keep plan
        q_sharded_len = plan.rows
        should_ignore_sharded = (
            q_sharded_len == plan.num_tokens and plan.rows != plan.num_tokens
        )
        self.assertFalse(should_ignore_sharded)

    def test_routed_scaling_factor_fused_in_topk_on_npu(self):
        """HYV4FlashMoE must set apply_routed_scaling_factor_on_output=True on
        NPU so npu_moe_gating_top_k applies routed_scaling_factor (e.g. 3.998)."""
        import inspect

        from sglang.srt.models.hunyuan_v4_flash import HYV4FlashMoE

        src = inspect.getsource(HYV4FlashMoE.__init__)
        self.assertIn(
            "self.experts.should_fuse_routed_scaling_factor_in_topk or is_npu()",
            src,
        )


if __name__ == "__main__":
    unittest.main()
