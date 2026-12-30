"""Correctness tests for grouped-head target-verify attention."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.attention.verify_mla import verify_shared_kv_fwd
from sglang.kernels.ops.attention.verify_mla_window import WindowedVerifyMLA
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.srt.layers.attention.triton_backend import (
    TritonAttnBackend,
    _should_use_verify_shared_kv,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.utils import get_hip_version, is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DenseAttentionCase,
    build_dense_attention_fixture,
)
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=45, suite="base-b-test-1-gpu-small-amd-mi35x")
register_amd_ci(est_time=45, suite="base-b-test-1-gpu-small-amd")

_BACKEND = "sglang.srt.layers.attention.triton_backend"
BF16_ATOL = 2e-2
BF16_RTOL = 1e-2
FP8_ATOL = 8e-2
FP8_RTOL = 2e-2
FP8_KV_DTYPE = torch.float8_e4m3fnuz if is_fp8_fnuz() else torch.float8_e4m3fn


def _build_inputs(
    prefix_lens,
    l_ext,
    h_q,
    head_dim,
    v_head_dim,
    h_kv=1,
    cache_dtype=torch.bfloat16,
    spare_keys=0,
):
    """spare_keys: cache rows and indices past the last request, as a graph's buffers have."""
    device = "cuda"
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(0)
    prefix_lens_t = torch.tensor(prefix_lens, dtype=torch.int32, device=device)
    total_prefix = sum(prefix_lens) + spare_keys
    batch_size = len(prefix_lens)
    num_extend_tokens = batch_size * l_ext

    def randn(*shape):
        return torch.randn(*shape, dtype=dtype, device=device, generator=generator)

    q = randn(num_extend_tokens, h_q, head_dim)
    k = randn(num_extend_tokens, h_kv, head_dim)
    v = randn(num_extend_tokens, h_kv, v_head_dim)
    k_buffer = randn(total_prefix, h_kv, head_dim).to(cache_dtype)
    v_buffer = randn(total_prefix, h_kv, v_head_dim).to(cache_dtype)
    qo_indptr = torch.arange(
        0, num_extend_tokens + 1, l_ext, dtype=torch.int32, device=device
    )
    kv_indptr = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    kv_indptr[1:] = torch.cumsum(prefix_lens_t, dim=0)
    kv_indices = torch.arange(total_prefix, dtype=torch.int64, device=device)
    return q, k, v, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices


@unittest.skipIf(not torch.cuda.is_available(), "GPU required")
class TestVerifySharedKV(CustomTestCase):
    def test_split_partials_preserve_cancellation_residual(self):
        from sglang.kernels.ops.attention.verify_mla import VerifyMLA, block_config

        for dim in (64, 256):
            with self.subTest(head_dim=dim):
                block_h, block_n, num_warps = block_config(dim)
                prefix = 2 * block_n
                q = torch.zeros(3, 16, dim, device="cuda", dtype=torch.bfloat16)
                k = torch.zeros(3, 1, dim, device="cuda", dtype=q.dtype)
                v = torch.zeros_like(k)
                kb = torch.zeros(prefix, 1, dim, device="cuda", dtype=q.dtype)
                vb = torch.full_like(kb, -32)
                vb[:block_n] = 32
                vb[:7] = 32.25
                qo = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
                kp = torch.tensor([0, prefix], device="cuda", dtype=torch.int32)
                ids = torch.arange(prefix, device="cuda", dtype=torch.int64)
                kernel = VerifyMLA(
                    1,
                    16,
                    dim,
                    dim,
                    3,
                    block_h=block_h,
                    block_n=block_n,
                    num_warps=num_warps,
                )
                # Uniform attention: opposite V blocks leave a total of 1.75.
                ref = 1.75 / (
                    prefix + torch.arange(1, 4, device="cuda", dtype=torch.float64)
                )
                ref = ref[:, None, None].expand_as(q)
                out = kernel(q, k, v, kb, vb, qo, kp, ids, dim**-0.5)
                torch.testing.assert_close(out.double(), ref, atol=5e-5, rtol=0)
                # Growing cached scratch must retain the same precision policy.
                kernel.grow_buffers(2)
                self.assertEqual(kernel.att_out.dtype, torch.float32)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = kernel(q, k, v, kb, vb, qo, kp, ids, dim**-0.5)
                graph.replay()
                torch.testing.assert_close(out.double(), ref, atol=5e-5, rtol=0)

    def _run_parity(
        self,
        head_dim,
        v_head_dim,
        h_q=4,
        h_kv=1,
        is_causal=True,
        cache_dtype=torch.bfloat16,
        k_scale=1.0,
        v_scale=1.0,
        l_ext=4,
        atol=BF16_ATOL,
        rtol=BF16_RTOL,
        prefix_lens=(512, 2048),
        sliding_window_size=-1,
        spare_keys=0,
    ):
        inputs = _build_inputs(
            prefix_lens=list(prefix_lens),
            l_ext=l_ext,
            h_q=h_q,
            h_kv=h_kv,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            cache_dtype=cache_dtype,
            spare_keys=spare_keys,
        )
        q, k, v, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices = inputs
        output_shape = (q.shape[0], q.shape[1], v_head_dim)
        reference = torch.empty(output_shape, dtype=q.dtype, device=q.device)
        actual = torch.empty_like(reference)
        scale = head_dim**-0.5

        extend_attention_fwd(
            q,
            k,
            v,
            reference,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            is_causal,
            None,
            l_ext,
            k_scale,
            v_scale,
            sm_scale=scale,
            sliding_window_size=sliding_window_size,
        )
        ran = verify_shared_kv_fwd(
            q,
            k,
            v,
            actual,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            is_causal,
            None,
            l_ext,
            k_scale,
            v_scale,
            sm_scale=scale,
            sliding_window_size=sliding_window_size,
            max_bs=len(kv_indptr) - 1,
            allow_sliding_window=sliding_window_size > 0,
        )

        self.assertTrue(ran)
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)

    def test_qwen3_5_tp_shapes(self):
        # Qwen3.5 has 32 global query heads. TP8, TP4, and InferenceX's TP2
        # configurations expose 4, 8, and 16 local query heads respectively,
        # all sharing one TP-local KV head.
        for h_q in (4, 8, 16):
            with self.subTest(h_q=h_q):
                self._run_parity(head_dim=256, v_head_dim=256, h_q=h_q)

    def test_qwen3_5_short_verify_widths(self):
        for l_ext in (1, 2, 3):
            with self.subTest(l_ext=l_ext):
                self._run_parity(head_dim=256, v_head_dim=256, l_ext=l_ext)

    @unittest.skipIf(
        get_hip_version()[:2] == (7, 0),
        "Triton 3.4 on ROCm 7.0 aborts gfx950 fp8 KV tl.dot "
        "(triton-lang/triton#8278). Remove once the image uses Triton >= 3.6.",
    )
    def test_qwen3_5_fp8_kv_cache(self):
        self._run_parity(
            head_dim=256,
            v_head_dim=256,
            h_q=8,
            cache_dtype=torch.float8_e4m3fn,
            k_scale=0.5,
            v_scale=0.25,
            atol=FP8_ATOL,
            rtol=FP8_RTOL,
        )

    def test_kimi_k3_absorbed_mla_shape(self):
        self._run_parity(head_dim=576, v_head_dim=512)

    def test_kimi_k3_dspark_gqa_shape(self):
        self._run_parity(
            head_dim=64,
            v_head_dim=64,
            h_q=8,
            h_kv=2,
            is_causal=False,
            l_ext=7,
        )

    def test_windowed_verify_matches_the_extend_kernel(self):
        """Windowed verify must match the extend kernel at the M3.1 draft's window;
        prefix lists are pre-windowed by the backend, at most one window long."""
        for prefix_lens, window, h_q, h_kv, l_ext in (
            ((300, 4095), 4095, 16, 1, 7),
            # The short window hides 0-6 of 16 keys per query, so an off-by-one shows.
            ((16, 13), 16, 16, 1, 7),
            # Past 16 requests the combine merges several draft rows per program.
            ((300, 4095) * 9, 4095, 16, 1, 7),
            # The narrowest and the widest draft block gfx942 takes.
            ((300, 4095) * 9, 4095, 16, 1, 1),
            ((300, 4095), 4095, 16, 1, 8),
            # One TP2 and one TP8 rank.
            ((300, 4095), 4095, 32, 2, 7),
            ((300, 4095), 4095, 8, 1, 7),
        ):
            with self.subTest(window=window, h_q=h_q, bs=len(prefix_lens), l_ext=l_ext):
                self._run_parity(
                    head_dim=128,
                    v_head_dim=128,
                    h_q=h_q,
                    h_kv=h_kv,
                    is_causal=False,
                    l_ext=l_ext,
                    prefix_lens=prefix_lens,
                    sliding_window_size=window,
                )

    @unittest.skipIf(
        get_hip_version()[:2] == (7, 0),
        "Triton 3.4 on ROCm 7.0 aborts gfx950 fp8 KV tl.dot "
        "(triton-lang/triton#8278). Remove once the image uses Triton >= 3.6.",
    )
    def test_windowed_verify_fp8_kv_cache(self):
        self._run_parity(
            head_dim=128,
            v_head_dim=128,
            h_q=16,
            is_causal=False,
            l_ext=7,
            prefix_lens=(300, 4095),
            sliding_window_size=4095,
            cache_dtype=FP8_KV_DTYPE,
            k_scale=0.5,
            v_scale=0.25,
            atol=FP8_ATOL,
            rtol=FP8_RTOL,
        )

    def test_windowed_verify_without_prefix_keys(self):
        """A request whose window holds no cached key attends to its draft rows alone,
        also when others in the batch, or the preallocated index buffer, have keys."""
        # up to 16 requests, and past 16, the combine tiles the draft rows differently
        for prefix_lens in ((0, 1), (300, 0), (0, 0), (0, 300) * 8 + (0,), (0,) * 17):
            with self.subTest(prefix_lens=prefix_lens):
                self._run_parity(
                    head_dim=128,
                    v_head_dim=128,
                    h_q=16,
                    is_causal=False,
                    l_ext=7,
                    prefix_lens=prefix_lens,
                    sliding_window_size=4095,
                    spare_keys=64,
                )

    def test_windowed_scratch_is_packed_and_addressable(self):
        """The partials take what the largest launch needs, not 32 splits a request
        slot, and an int32 offset reaches every one of them past 2,048 requests."""

        def kernel(max_bs):  # one TP2 rank
            return WindowedVerifyMLA(
                max_bs, 32, 128, 128, 7, "meta", 8, 32, 8, kv_group_num=16
            )

        for slots in (48, 128):
            vk = kernel(slots)
            size = 4 * (vk._flat_out.numel() + vk._flat_lse.numel())
            self.assertEqual(size, 128 * 32 * 8 * (128 + 1) * 4)  # 128 pairs, 16 MiB
        vk = kernel(2049)
        for bs in (1, 3, 48, 128, 2048, 2049):
            for part in vk._partials(bs, vk._num_splits(bs)):
                last = sum((n - 1) * s for n, s in zip(part.shape, part.stride()))
                self.assertEqual(last, part.numel() - 1)
                self.assertLess(last, 2**31)

    def test_windowed_graph_replays_after_other_batch_sizes(self):
        """A captured launch and later ones of other sizes share one scratch buffer."""
        window = dict(sliding_window_size=4095, max_bs=17, allow_sliding_window=True)

        def launch(inputs, out):
            args = (*inputs, None, False, None, 7, 1.0, 1.0)
            self.assertTrue(verify_shared_kv_fwd(*args[:3], out, *args[3:], **window))

        shape = dict(l_ext=7, h_q=16, head_dim=128, v_head_dim=128)
        small = _build_inputs(prefix_lens=[300, 0], **shape)
        large = _build_inputs(prefix_lens=[300, 2000] * 8 + [5], **shape)
        eager, out = torch.empty_like(small[0]), torch.empty_like(small[0])
        launch(small, eager)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch(small, out)
        launch(large, torch.empty_like(large[0]))
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, eager))

    @unittest.skipUnless(is_gfx942_supported(), "gfx942's gate of the M3.1 draft")
    def test_backend_returns_the_lse_when_asked(self):
        """The windowed kernel has no merged lse, so a caller that wants it gets the
        extend kernel's output and lse."""
        from sglang.srt.layers.attention import triton_backend_hip

        prefix_lens, rows = (1, 3), 7
        case = DenseAttentionCase(
            name="m31_draft_verify_lse",
            backend="triton",
            forward_mode=ForwardMode.TARGET_VERIFY,
            num_heads=16,
            num_kv_heads=1,
            page_size=1,
            prefix_lens=prefix_lens,
            extend_lens=(rows,) * 2,
            sliding_window_size=16,
        )
        with patch.object(
            triton_backend_hip, "is_minimax_m31_dspark_draft", lambda *_: True
        ):
            fixture = build_dense_attention_fixture(
                self, case, head_dim=128, dtype=torch.bfloat16
            )
            # the kit's server args have top-k 0
            with get_spec().override(speculative_eagle_topk=1):
                backend = TritonAttnBackend(fixture.runner)
            self.assertTrue(backend.use_verify_shared_kv)
            batch = fixture.forward_batch
            batch.seq_lens = torch.tensor(prefix_lens, dtype=torch.int32, device="cuda")
            batch.seq_lens_sum = sum(prefix_lens)
            layer = fixture.actual_module.attn
            layer.attn_type = AttentionType.ENCODER_ONLY
            batch.spec_info = DFlashVerifyInput(
                draft_token=batch.input_ids,
                positions=batch.positions,
                draft_token_num=rows,
                num_tokens_per_req=rows,
            )
            _, k, v = fixture.actual_module.project_qkv(fixture.input_hidden)
            k, v = k.view(-1, 1, 128), v.view(-1, 1, 128)
            q = torch.zeros(k.shape[0], 16 * 128, dtype=k.dtype, device=k.device)
            backend.init_forward_metadata(batch)
            fast = backend.forward(q, k, v, layer, batch)
            out, lse = backend.forward(q, k, v, layer, batch, return_lse=True)
        # zero logits: every visible key, prefix and draft, adds 1 to the sum
        keys = (
            torch.tensor(prefix_lens, device=lse.device).repeat_interleave(rows) + rows
        )
        torch.testing.assert_close(lse, keys.float().log()[:, None].expand(-1, 16))
        torch.testing.assert_close(out, fast, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_strided_draft_rows_match_contiguous_rows(self):
        """K/V rows split out of a packed qkv projection (the attention hands them
        over uncopied) give the bits contiguous rows give."""
        q, k, v, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices = _build_inputs(
            prefix_lens=[300, 4095], l_ext=7, h_q=16, head_dim=128, v_head_dim=128
        )
        tokens = q.shape[0]
        qkv = torch.cat([q.reshape(tokens, -1), k[:, 0], v[:, 0]], dim=-1)
        k_rows = qkv[:, 16 * 128 : 17 * 128].view(tokens, 1, 128)
        v_rows = qkv[:, 17 * 128 :].view(tokens, 1, 128)
        self.assertFalse(v_rows.is_contiguous())
        outs = []
        for k_ext, v_ext in (
            (k_rows, v_rows),
            (k_rows.contiguous(), v_rows.contiguous()),
        ):
            out = torch.empty_like(q)
            self.assertTrue(
                verify_shared_kv_fwd(
                    q,
                    k_ext,
                    v_ext,
                    out,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    None,
                    False,
                    None,
                    7,
                    1.0,
                    1.0,
                    sm_scale=128**-0.5,
                    sliding_window_size=4095,
                    max_bs=2,
                    allow_sliding_window=True,
                )
            )
            outs.append(out)
        self.assertTrue(torch.equal(outs[0], outs[1]))

    def test_sliding_window_is_declined_unless_the_caller_opts_in(self):
        """Only the M3.1 draft opts in; every other windowed caller keeps the extend kernel."""
        q, k, v, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices = _build_inputs(
            prefix_lens=[16], l_ext=7, h_q=16, head_dim=128, v_head_dim=128
        )
        self.assertFalse(
            verify_shared_kv_fwd(
                q,
                k,
                v,
                torch.empty_like(q),
                k_buffer,
                v_buffer,
                qo_indptr,
                kv_indptr,
                kv_indices,
                None,
                False,
                None,
                7,
                1.0,
                1.0,
                sliding_window_size=16,
            )
        )

    def test_rejects_non_power_of_two_kv_group(self):
        inputs = _build_inputs(
            prefix_lens=[512],
            l_ext=4,
            h_q=6,
            h_kv=2,
            head_dim=256,
            v_head_dim=256,
        )
        q, k, v, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices = inputs
        output = torch.empty_like(q)
        self.assertFalse(
            verify_shared_kv_fwd(
                q,
                k,
                v,
                output,
                k_buffer,
                v_buffer,
                qo_indptr,
                kv_indptr,
                kv_indices,
                None,
                True,
                None,
                4,
                1.0,
                1.0,
            )
        )

    @patch(
        "sglang.srt.layers.attention.triton_backend.is_gfx95_supported",
        return_value=True,
    )
    @patch("sglang.srt.layers.attention.triton_backend.get_parallel")
    def test_backend_dispatch_gate(self, get_parallel_mock, _is_gfx95_mock):
        get_parallel_mock.return_value = SimpleNamespace(
            attn_tp_size=8, attn_dcp_size=1
        )

        def model_config(architecture, local_kv_heads=1):
            return SimpleNamespace(
                hf_config=SimpleNamespace(architectures=[architecture]),
                get_num_kv_heads=lambda _tp, _dcp: local_kv_heads,
            )

        qwen = model_config("Qwen3_5MoeForCausalLM")
        self.assertTrue(_should_use_verify_shared_kv(qwen, 1, False, True))
        self.assertFalse(_should_use_verify_shared_kv(qwen, 2, False, True))
        self.assertFalse(_should_use_verify_shared_kv(qwen, 1, False, False))
        self.assertFalse(
            _should_use_verify_shared_kv(
                model_config("Qwen3_5MoeForCausalLM", local_kv_heads=2),
                1,
                False,
                True,
            )
        )
        self.assertFalse(
            _should_use_verify_shared_kv(
                model_config("LlamaForCausalLM"), 1, False, True
            )
        )
        self.assertTrue(
            _should_use_verify_shared_kv(
                model_config("KimiK3ForConditionalGeneration"), 1, True, False
            )
        )
        with patch(
            "sglang.srt.layers.attention.triton_backend.is_gfx95_supported",
            return_value=False,
        ):
            self.assertFalse(_should_use_verify_shared_kv(qwen, 1, False, True))
            # gfx942 takes the MiniMax-M3.1 draft alone.
            m31_draft = SimpleNamespace(hf_config=SimpleNamespace())
            kimi = model_config("KimiK3ForConditionalGeneration")
            for is_gfx942, is_m31, config, topk, use_mla, window, rows, expected in (
                (True, True, m31_draft, 1, False, 4095, 7, True),
                (True, True, m31_draft, 1, False, 4095, 8, True),
                (True, True, m31_draft, 1, False, 4095, 9, False),
                (True, True, m31_draft, 1, False, None, 7, False),
                (True, True, m31_draft, 1, False, -1, 7, False),
                (True, True, m31_draft, 2, False, 4095, 7, False),
                (True, True, m31_draft, 1, True, 4095, 7, False),
                (True, False, kimi, 1, True, 4095, 7, False),
                (True, False, qwen, 1, False, 4095, 7, False),
                (False, True, m31_draft, 1, False, 4095, 7, False),
            ):
                with (
                    self.subTest(
                        is_gfx942=is_gfx942,
                        is_m31=is_m31,
                        topk=topk,
                        use_mla=use_mla,
                        window=window,
                        rows=rows,
                    ),
                    patch(f"{_BACKEND}._is_gfx942", is_gfx942),
                    # _hip exists only on ROCm builds
                    patch(
                        f"{_BACKEND}._hip",
                        SimpleNamespace(
                            is_minimax_m31_dspark_draft=lambda _cfg, r=is_m31: r
                        ),
                        create=True,
                    ),
                ):
                    self.assertEqual(
                        _should_use_verify_shared_kv(
                            config, topk, use_mla, False, window, rows
                        ),
                        expected,
                    )


if __name__ == "__main__":
    unittest.main()
