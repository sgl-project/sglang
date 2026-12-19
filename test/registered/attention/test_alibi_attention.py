"""Regression tests for CUDA/HIP ALiBi attention support (issue #54290)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.kernels.ops.attention.extend_attention import (
    build_unified_kv_indices,
    extend_attention_fwd,
    extend_attention_fwd_unified,
)
from sglang.kernels.ops.attention.score_mod import alibi_score_mod
from sglang.srt.arg_groups import model_override_base as mob
from sglang.srt.arg_groups import overrides as overrides_mod
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
from sglang.srt.layers.attention.triton_backend import (
    TritonAttnBackend,
    alibi_slopes_score_mod,
)
from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
    _require_alibi_support,
)
from sglang.srt.models.baichuan import _get_alibi_slopes
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _ref_alibi_extend(
    q: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    slopes: torch.Tensor,
    prefix_len: int,
    scale: float,
    sliding_window_size: int = -1,
) -> torch.Tensor:
    """Exact FP64 reference for causal ALiBi extend with optional cached prefix."""
    extend_len, num_q_heads, _ = q.shape
    total_len, num_kv_heads, _ = k_full.shape
    assert total_len == prefix_len + extend_len
    group = num_q_heads // num_kv_heads
    q_f = q.transpose(0, 1).double()  # [H, E, D]
    k_f = k_full.repeat_interleave(group, dim=1).transpose(0, 1).double()  # [H, T, D]
    v_f = v_full.repeat_interleave(group, dim=1).transpose(0, 1).double()  # [H, T, D]

    q_pos = torch.arange(prefix_len, total_len, device=q.device).view(1, extend_len, 1)
    k_pos = torch.arange(total_len, device=q.device).view(1, 1, total_len)
    mask = k_pos <= q_pos
    if sliding_window_size > -1:
        mask = mask & (k_pos >= q_pos - sliding_window_size)

    scores = torch.matmul(q_f, k_f.transpose(-1, -2)) * scale
    scores = scores + slopes.double().view(-1, 1, 1) * (k_pos - q_pos).double()
    scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_f).transpose(0, 1).to(q.dtype)


def _ref_alibi_decode(
    q: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    slopes: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Exact FP64 reference for single-query ALiBi decode over one sequence."""
    num_q_heads = q.shape[0]
    kv_len, num_kv_heads, _ = k_seq.shape
    group = num_q_heads // num_kv_heads
    q_f = q.unsqueeze(1).double()  # [H, 1, D]
    k_f = k_seq.repeat_interleave(group, dim=1).transpose(0, 1).double()  # [H, KV, D]
    v_f = v_seq.repeat_interleave(group, dim=1).transpose(0, 1).double()  # [H, KV, D]

    k_pos = torch.arange(kv_len, device=q.device, dtype=torch.float64).view(
        1, 1, kv_len
    )
    q_pos = float(kv_len - 1)
    scores = torch.matmul(q_f, k_f.transpose(-1, -2)) * scale
    scores = scores + slopes.double().view(-1, 1, 1) * (k_pos - q_pos)
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_f).squeeze(1).to(q.dtype)


def _alibi_model_config(use_alibi: bool = True):
    return SimpleNamespace(
        hf_config=SimpleNamespace(
            architectures=["BaichuanForCausalLM"],
            hidden_size=5120 if use_alibi else 4096,
        ),
        use_alibi=use_alibi,
        head_dim=128,
        v_head_dim=128,
        swa_head_dim=128,
        swa_v_head_dim=128,
        has_asymmetric_kv=False,
        has_attention_sinks=False,
    )


class TestAlibiAttention(CustomTestCase):
    def test_alibi_default_attn_backend_selection(self):
        cfg_alibi = _alibi_model_config(use_alibi=True)
        cfg_rope = _alibi_model_config(use_alibi=False)
        server_args = SimpleNamespace(
            speculative_algorithm=None, speculative_eagle_topk=None
        )

        platforms = [
            (
                "hopper",
                dict(
                    is_sail=False,
                    is_hopper_with_cuda_12_3=True,
                    is_sm100=False,
                    is_hip=False,
                    has_flashinfer=True,
                    is_mlu=False,
                ),
                "fa3",
            ),
            (
                "sm100",
                dict(
                    is_sail=False,
                    is_hopper_with_cuda_12_3=False,
                    is_sm100=True,
                    is_hip=False,
                    has_flashinfer=True,
                    is_mlu=False,
                ),
                "trtllm_mha",
            ),
            (
                "ampere_flashinfer",
                dict(
                    is_sail=False,
                    is_hopper_with_cuda_12_3=False,
                    is_sm100=False,
                    is_hip=False,
                    has_flashinfer=True,
                    is_mlu=False,
                ),
                "flashinfer",
            ),
            (
                "hip",
                dict(
                    is_sail=False,
                    is_hopper_with_cuda_12_3=False,
                    is_sm100=False,
                    is_hip=True,
                    has_flashinfer=False,
                    is_mlu=False,
                ),
                "aiter",
            ),
        ]

        for name, plat_kwargs, expected_rope_backend in platforms:
            with self.subTest(platform=name):
                with (
                    override_platform(**plat_kwargs),
                    patch.object(
                        mob.current_platform, "is_out_of_tree", return_value=False
                    ),
                    patch.object(mob, "is_mps", return_value=False),
                ):
                    self.assertEqual(
                        mob.get_default_attn_backend(server_args, False, cfg_alibi),
                        "triton",
                    )
                    self.assertEqual(
                        mob.get_default_attn_backend(server_args, False, cfg_rope),
                        expected_rope_backend,
                    )

        with (
            override_platform(
                is_sail=False,
                is_hopper_with_cuda_12_3=False,
                is_sm100=False,
                is_hip=False,
                has_flashinfer=False,
                is_mlu=False,
            ),
            patch.object(mob.current_platform, "is_out_of_tree", return_value=False),
            patch.object(mob, "is_mps", return_value=True),
        ):
            self.assertEqual(
                mob.get_default_attn_backend(server_args, False, cfg_alibi),
                "torch_native",
            )

    def test_deterministic_alibi_backend_selection(self):
        view = SimpleNamespace(
            enable_deterministic_inference=True,
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
            model_path="baichuan-inc/Baichuan2-13B-Base",
            speculative_algorithm=None,
            kv_cache_dtype="auto",
        )
        cfg_alibi = _alibi_model_config(use_alibi=True)
        with (
            override_platform(
                is_xpu=False, is_hip=False, is_sm100=False, is_sm120=False
            ),
            patch.object(overrides_mod, "model_config_of", return_value=cfg_alibi),
        ):
            res = overrides_mod._deterministic_attention_backend(view)
        self.assertEqual(res, {"attention_backend": "triton"})

    def test_require_alibi_support_fail_fast(self):
        class _DummyUnsupportedBackend(AttentionBackend):
            pass

        runner_alibi = SimpleNamespace(model_config=_alibi_model_config(use_alibi=True))
        runner_rope = SimpleNamespace(model_config=_alibi_model_config(use_alibi=False))

        # Supported backends pass.
        _require_alibi_support(runner_alibi, object.__new__(TritonAttnBackend))
        _require_alibi_support(runner_alibi, object.__new__(TorchNativeAttnBackend))

        # Unsupported backend fails fast for ALiBi models.
        with self.assertRaisesRegex(ValueError, "ALiBi"):
            _require_alibi_support(runner_alibi, _DummyUnsupportedBackend())

        # Non-ALiBi models are unaffected.
        _require_alibi_support(runner_rope, _DummyUnsupportedBackend())

    def test_alibi_slopes_score_mod_validation(self):
        slopes = _get_alibi_slopes(40).to(device="cuda", dtype=torch.float32)
        mod, aux = alibi_slopes_score_mod(slopes, None, None)
        self.assertIs(mod, alibi_score_mod)
        self.assertEqual(len(aux), 1)
        self.assertEqual(tuple(aux[0].shape), (1, 1, 40))
        self.assertEqual(aux[0].data_ptr(), slopes.data_ptr())

        self.assertEqual(alibi_slopes_score_mod(None, None, None), (None, None))
        with self.assertRaises(ValueError):
            alibi_slopes_score_mod(slopes, alibi_score_mod, None)
        with self.assertRaises(ValueError):
            alibi_slopes_score_mod(slopes.view(1, 40), None, None)

    def test_baichuan_attention_wires_alibi_slopes_on_cuda(self):
        from sglang.srt.models import baichuan as baichuan_mod

        fake_parallel = SimpleNamespace(tp_size=8, tp_rank=3)
        with (
            patch.object(baichuan_mod, "get_parallel", return_value=fake_parallel),
            patch.object(
                baichuan_mod, "QKVParallelLinear", return_value=torch.nn.Identity()
            ),
            patch.object(
                baichuan_mod, "RowParallelLinear", return_value=torch.nn.Identity()
            ),
            patch.object(
                baichuan_mod, "RadixAttention", return_value=torch.nn.Identity()
            ),
            patch.object(baichuan_mod, "_is_npu", False),
            patch.object(baichuan_mod, "_is_xpu", False),
        ):
            attn = baichuan_mod.BaiChuanAttention(
                hidden_size=5120,
                num_heads=40,
                position_embedding="ALIBI",
                dtype=torch.bfloat16,
            )

        self.assertIn("slopes", attn.attn_kwargs)
        slopes = attn.attn_kwargs["slopes"]
        self.assertEqual(slopes.dtype, torch.float32)
        self.assertEqual(slopes.device.type, "cuda")
        self.assertEqual(tuple(slopes.shape), (5,))
        expected = _get_alibi_slopes(40)[15:20].to(device="cuda", dtype=torch.float32)
        torch.testing.assert_close(slopes, expected, atol=0.0, rtol=0.0)

    def test_triton_extend_alibi_matches_fp64_reference(self):
        torch.manual_seed(42)
        device = "cuda"
        D = 128
        scale = D**-0.5

        cases = [
            # (name, num_heads, prefix_lens, extend_lens, unified)
            ("baichuan2_13b_prefill", 40, [0, 0], [128, 96], False),
            ("baichuan2_13b_prefix_extend", 40, [0, 64, 192], [37, 65, 48], False),
            ("baichuan2_13b_tp8_h5", 5, [32, 97], [41, 64], False),
            (
                "baichuan2_13b_unified_deterministic",
                40,
                [0, 64, 128],
                [45, 50, 32],
                True,
            ),
        ]

        for name, H, prefix_lens, extend_lens, unified in cases:
            with self.subTest(case=name):
                B = len(extend_lens)
                slopes = _get_alibi_slopes(H).to(device=device, dtype=torch.float32)
                total_extend = sum(extend_lens)
                total_prefix = sum(prefix_lens)
                total_tokens = total_prefix + total_extend

                q = torch.randn(
                    (total_extend, H, D), device=device, dtype=torch.bfloat16
                )
                k_ext = torch.randn(
                    (total_extend, H, D), device=device, dtype=torch.bfloat16
                )
                v_ext = torch.randn(
                    (total_extend, H, D), device=device, dtype=torch.bfloat16
                )
                k_buf = torch.randn(
                    (max(total_tokens, 1), H, D), device=device, dtype=torch.bfloat16
                )
                v_buf = torch.randn(
                    (max(total_tokens, 1), H, D), device=device, dtype=torch.bfloat16
                )

                qo_indptr = torch.zeros(B + 1, device=device, dtype=torch.int32)
                qo_indptr[1:] = torch.tensor(
                    extend_lens, device=device, dtype=torch.int32
                ).cumsum(0)
                kv_indptr = torch.zeros(B + 1, device=device, dtype=torch.int32)
                kv_indptr[1:] = torch.tensor(
                    prefix_lens, device=device, dtype=torch.int32
                ).cumsum(0)
                kv_indices = torch.arange(
                    total_prefix, device=device, dtype=torch.int32
                )

                o = torch.empty_like(q)
                score_mod, aux = alibi_slopes_score_mod(slopes, None, None)

                if unified:
                    # Place extend tokens right after prefix tokens in k_buf/v_buf.
                    k_buf[total_prefix : total_prefix + total_extend] = k_ext
                    v_buf[total_prefix : total_prefix + total_extend] = v_ext
                    extend_kv_indices = torch.arange(
                        total_prefix,
                        total_prefix + total_extend,
                        device=device,
                        dtype=torch.int32,
                    )
                    ext_lens_t = torch.tensor(
                        extend_lens, device=device, dtype=torch.int32
                    )
                    (
                        unified_kv_indptr,
                        unified_kv_indices,
                        unified_prefix_lens,
                    ) = build_unified_kv_indices(
                        kv_indptr,
                        kv_indices,
                        qo_indptr[:-1],
                        ext_lens_t,
                        extend_kv_indices,
                        B,
                    )
                    extend_attention_fwd_unified(
                        q,
                        o,
                        k_buf,
                        v_buf,
                        1.0,
                        1.0,
                        qo_indptr,
                        unified_kv_indptr,
                        unified_kv_indices,
                        unified_prefix_lens,
                        max(extend_lens),
                        sm_scale=scale,
                        is_causal=True,
                        score_mod=score_mod,
                        aux_tensors=aux,
                    )
                else:
                    extend_attention_fwd(
                        q,
                        k_ext,
                        v_ext,
                        o,
                        k_buf,
                        v_buf,
                        qo_indptr,
                        kv_indptr,
                        kv_indices,
                        None,
                        True,
                        None,
                        max(extend_lens),
                        1.0,
                        1.0,
                        sm_scale=scale,
                        score_mod=score_mod,
                        aux_tensors=aux,
                    )

                ref_chunks = []
                p_off, e_off = 0, 0
                for p, e in zip(prefix_lens, extend_lens):
                    k_full = torch.cat(
                        [k_buf[p_off : p_off + p], k_ext[e_off : e_off + e]], dim=0
                    )
                    v_full = torch.cat(
                        [v_buf[p_off : p_off + p], v_ext[e_off : e_off + e]], dim=0
                    )
                    ref_chunks.append(
                        _ref_alibi_extend(
                            q[e_off : e_off + e], k_full, v_full, slopes, p, scale
                        )
                    )
                    p_off += p
                    e_off += e
                ref = torch.cat(ref_chunks, dim=0)
                torch.testing.assert_close(o.float(), ref.float(), atol=2e-2, rtol=2e-2)

    def test_triton_decode_alibi_and_cuda_graph(self):
        torch.manual_seed(123)
        device = "cuda"
        D = 128
        scale = D**-0.5
        kv_lens = [17, 64, 257, 513]
        B = len(kv_lens)
        total_kv = sum(kv_lens)

        for H, H_kv in [(40, 40), (5, 5), (40, 8), (5, 1)]:
            with self.subTest(H=H, H_kv=H_kv):
                slopes = _get_alibi_slopes(H).to(device=device, dtype=torch.float32)
                score_mod, aux = alibi_slopes_score_mod(slopes, None, None)

                q = torch.randn((B, H, D), device=device, dtype=torch.bfloat16)
                k_buf = torch.randn(
                    (total_kv, H_kv, D), device=device, dtype=torch.bfloat16
                )
                v_buf = torch.randn(
                    (total_kv, H_kv, D), device=device, dtype=torch.bfloat16
                )
                o = torch.empty_like(q)
                kv_indptr = torch.zeros(B + 1, device=device, dtype=torch.int32)
                kv_indptr[1:] = torch.tensor(
                    kv_lens, device=device, dtype=torch.int32
                ).cumsum(0)
                kv_indices = torch.arange(total_kv, device=device, dtype=torch.int32)
                max_splits = 4
                attn_logits = torch.empty(
                    (B, H, max_splits, D), device=device, dtype=torch.float32
                )
                attn_lse = torch.empty(
                    (B, H, max_splits), device=device, dtype=torch.float32
                )
                num_kv_splits = torch.full(
                    (B,), max_splits, device=device, dtype=torch.int32
                )

                decode_attention_fwd(
                    q,
                    k_buf,
                    v_buf,
                    o,
                    kv_indptr,
                    kv_indices,
                    attn_logits,
                    attn_lse,
                    num_kv_splits,
                    max_splits,
                    scale,
                    1.0,
                    1.0,
                    score_mod=score_mod,
                    aux_tensors=aux,
                )

                refs = []
                off = 0
                for kv_len, i in zip(kv_lens, range(B)):
                    refs.append(
                        _ref_alibi_decode(
                            q[i],
                            k_buf[off : off + kv_len],
                            v_buf[off : off + kv_len],
                            slopes,
                            scale,
                        )
                    )
                    off += kv_len
                ref = torch.stack(refs, dim=0)
                torch.testing.assert_close(o.float(), ref.float(), atol=2e-2, rtol=2e-2)

                # Verify CUDA Graph capture + replay with static ALiBi slopes buffer.
                o_graph = torch.empty_like(q)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    decode_attention_fwd(
                        q,
                        k_buf,
                        v_buf,
                        o_graph,
                        kv_indptr,
                        kv_indices,
                        attn_logits,
                        attn_lse,
                        num_kv_splits,
                        max_splits,
                        scale,
                        1.0,
                        1.0,
                        score_mod=score_mod,
                        aux_tensors=aux,
                    )
                g.replay()
                torch.testing.assert_close(o_graph, o, atol=0.0, rtol=0.0)

    def test_torch_native_alibi_extend_and_decode(self):
        torch.manual_seed(7)
        device = "cuda"
        H, D = 8, 64
        scale = D**-0.5
        slopes = _get_alibi_slopes(H).to(device=device, dtype=torch.float32)
        backend = object.__new__(TorchNativeAttnBackend)

        # Extend with cached prefix across 2 sequences
        prefix_lens = [0, 32]
        extend_lens = [48, 24]
        seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
        B = len(seq_lens)
        total_kv = sum(seq_lens)
        total_q = sum(extend_lens)

        k_cache = torch.randn((total_kv, H, D), device=device, dtype=torch.bfloat16)
        v_cache = torch.randn((total_kv, H, D), device=device, dtype=torch.bfloat16)
        q_ext = torch.randn((total_q, H, D), device=device, dtype=torch.bfloat16)
        o_ext = torch.empty_like(q_ext)

        req_to_token = torch.zeros((B, max(seq_lens)), device=device, dtype=torch.int32)
        off = 0
        for i, sl in enumerate(seq_lens):
            req_to_token[i, :sl] = torch.arange(
                off, off + sl, device=device, dtype=torch.int32
            )
            off += sl
        req_pool_indices = torch.arange(B, device=device, dtype=torch.int32)

        backend._run_sdpa_forward_extend(
            q_ext,
            o_ext,
            k_cache,
            v_cache,
            req_to_token,
            req_pool_indices,
            torch.tensor(seq_lens, device=device, dtype=torch.int32),
            torch.tensor(prefix_lens, device=device, dtype=torch.int32),
            torch.tensor(extend_lens, device=device, dtype=torch.int32),
            scaling=scale,
            enable_gqa=False,
            causal=True,
            slopes=slopes,
        )

        ref_chunks = []
        kv_off, q_off = 0, 0
        for p, e, sl in zip(prefix_lens, extend_lens, seq_lens):
            ref_chunks.append(
                _ref_alibi_extend(
                    q_ext[q_off : q_off + e],
                    k_cache[kv_off : kv_off + sl],
                    v_cache[kv_off : kv_off + sl],
                    slopes,
                    p,
                    scale,
                )
            )
            kv_off += sl
            q_off += e
        torch.testing.assert_close(
            o_ext.float(), torch.cat(ref_chunks, dim=0).float(), atol=2e-2, rtol=2e-2
        )

        # Decode across the same 2 sequences
        q_dec = torch.randn((B, H, D), device=device, dtype=torch.bfloat16)
        o_dec = torch.empty_like(q_dec)
        backend._run_sdpa_forward_decode(
            q_dec,
            o_dec,
            k_cache,
            v_cache,
            req_to_token,
            req_pool_indices,
            torch.tensor(seq_lens, device=device, dtype=torch.int32),
            scaling=scale,
            enable_gqa=False,
            causal=False,
            slopes=slopes,
        )
        ref_dec = []
        kv_off = 0
        for i, sl in enumerate(seq_lens):
            ref_dec.append(
                _ref_alibi_decode(
                    q_dec[i],
                    k_cache[kv_off : kv_off + sl],
                    v_cache[kv_off : kv_off + sl],
                    slopes,
                    scale,
                )
            )
            kv_off += sl
        torch.testing.assert_close(
            o_dec.float(), torch.stack(ref_dec, dim=0).float(), atol=2e-2, rtol=2e-2
        )


if __name__ == "__main__":
    unittest.main()
