import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.srt.arg_groups.overrides import collect_model_override_declarations
from sglang.srt.models import baichuan
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=12, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestBaichuanAlibi(CustomTestCase):
    def test_backend_selection(self):
        def resolve(args, config):
            declarations = collect_model_override_declarations(
                "BaichuanForCausalLM", args, config
            )
            return {k: v for _, fields in declarations for k, v in fields.items()}

        args = SimpleNamespace(
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
        )
        config = SimpleNamespace(hidden_size=5120)
        with override_platform(is_cuda=True):
            self.assertEqual(resolve(args, config), {"attention_backend": "triton"})
            args.decode_attention_backend = "fa3"
            with self.assertRaisesRegex(ValueError, "ALiBi"):
                resolve(args, config)
            self.assertEqual(resolve(args, SimpleNamespace(hidden_size=4096)), {})
        with override_platform(is_cuda=False):
            self.assertEqual(resolve(args, config), {})

    def test_prefill_and_decode(self):
        # Five local heads at TP=8. Use the slopes from rank 3, not heads 0..4.
        with (
            patch.object(
                baichuan,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=8, tp_rank=3),
            ),
            patch.object(
                baichuan, "QKVParallelLinear", return_value=torch.nn.Identity()
            ),
            patch.object(
                baichuan, "RowParallelLinear", return_value=torch.nn.Identity()
            ),
            patch.object(baichuan, "RadixAttention", return_value=torch.nn.Identity()),
        ):
            attn = baichuan.BaiChuanAttention(
                hidden_size=5120,
                num_heads=40,
                position_embedding="ALIBI",
                dtype=torch.bfloat16,
            )
        slopes = baichuan._get_alibi_slopes(40)[15:20].cuda()
        self.assertIn("score_mod", attn.attn_kwargs)
        torch.testing.assert_close(attn.attn_kwargs["aux_tensors"][0].view(-1), slopes)

        tokens, heads, dim = 129, 5, 128
        gen = torch.Generator(device="cuda").manual_seed(42)
        q, k, v = torch.randn(
            3, tokens, heads, dim, device="cuda", dtype=torch.bfloat16, generator=gen
        ).unbind()
        positions = torch.arange(tokens, device="cuda")
        delta = positions[None, :] - positions[:, None]
        scores = q.transpose(0, 1).double() @ k.permute(1, 2, 0).double() * dim**-0.5
        scores += slopes.double()[:, None, None] * delta
        probs = scores.masked_fill(delta > 0, -torch.inf).softmax(-1)
        expected = (probs @ v.transpose(0, 1).double()).transpose(0, 1).to(q.dtype)

        out = torch.empty_like(q)
        indptr = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
        slots = positions.int()
        extend_attention_fwd(
            q,
            k,
            v,
            out,
            k,
            v,
            indptr,
            torch.zeros_like(indptr),
            slots[:0],
            None,
            True,
            None,
            tokens,
            1.0,
            1.0,
            sm_scale=dim**-0.5,
            **attn.attn_kwargs,
        )
        torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)
        decoded = torch.empty_like(q[-1:])
        decode_attention_fwd(
            q[-1:],
            k,
            v,
            decoded,
            indptr,
            slots,
            torch.empty((1, heads, 4, dim), device="cuda", dtype=torch.float32),
            torch.empty((1, heads, 4), device="cuda", dtype=torch.float32),
            torch.tensor([4], device="cuda", dtype=torch.int32),
            4,
            dim**-0.5,
            1.0,
            1.0,
            **attn.attn_kwargs,
        )
        torch.testing.assert_close(decoded, expected[-1:], atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
