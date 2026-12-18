"""Batch-invariant ops must give bitwise-identical results under torch.compile (as used by the
decode cuda-graph runner with --enable-deterministic-inference) and in eager mode.

Needs one CUDA GPU. Runs under pytest or as `python test_batch_invariant_compile.py`.
"""

import glob
import os
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")

H = 1536
MODE = os.environ.get("SGLANG_TORCH_COMPILE_MODE", "max-autotune-no-cudagraphs")


def _compile_kwargs():
    from sglang.srt.compilation import torch_compile_decoration as tcd

    return getattr(tcd, "compile_mode_kwargs", lambda m: {"mode": m})(MODE)


def _compiled(mod, num_tokens):
    torch._dynamo.reset()
    mod.enter_torch_compile(num_tokens=num_tokens)
    return torch.compile(mod.forward, dynamic=False, **_compile_kwargs())


def _norm_weight():
    # Real Qwen2.5-1.5B weight if cached (the bug is data dependent), else outlier-heavy random.
    pat = os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/*/model.safetensors"
    )
    files = glob.glob(pat)
    if files:
        from safetensors import safe_open

        with safe_open(files[0], "pt") as f:
            return f.get_tensor("model.layers.4.input_layernorm.weight").cuda()
    g = torch.Generator(device="cuda").manual_seed(0)
    return (torch.randn(H, device="cuda", generator=g) * 0.5 + 1).bfloat16()


def _rows(n, seed):
    # Heavy-tailed rows with a few massive-activation channels, like real residual streams.
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(n, H, device="cuda", generator=g) * 3
    x[:, torch.randint(0, H, (4,), device="cuda", generator=g)] *= 100
    return x.bfloat16()


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestBatchInvariantCompile(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.batch_invariant_ops import enable_batch_invariant_mode
        from sglang.test.test_utils import published_topology

        cls._topology = published_topology(
            enable_deterministic_inference=True, attention_backend="triton"
        )
        cls._topology.__enter__()
        enable_batch_invariant_mode()

    @classmethod
    def tearDownClass(cls):
        from sglang.srt.batch_invariant_ops import disable_batch_invariant_mode

        disable_batch_invariant_mode()
        cls._topology.__exit__(None, None, None)

    def _check_rmsnorm(self, fused_add):
        from sglang.srt.layers.layernorm import RMSNorm

        norm = RMSNorm(H, eps=1e-6).cuda()
        with torch.no_grad():
            norm.weight.copy_(_norm_weight())
            for bs in (1, 8):
                f = _compiled(norm, bs)
                bad = 0
                for seed in range(100):
                    args = (_rows(bs, seed),) + (
                        (_rows(bs, seed + 1000),) if fused_add else ()
                    )
                    want = norm(*[a.clone() for a in args])
                    got = f(*[a.clone() for a in args])
                    want, got = (want, got) if fused_add else ((want,), (got,))
                    bad += any(not torch.equal(w, g) for w, g in zip(want, got))
                norm.leave_torch_compile()
                self.assertEqual(
                    bad, 0, f"bs={bs}: {bad}/100 compiled outputs differ from eager"
                )

    def test_rmsnorm_compiled_equals_eager(self):
        self._check_rmsnorm(False)

    def test_fused_add_rmsnorm_compiled_equals_eager(self):
        self._check_rmsnorm(True)

    def test_biased_linear_compiled_batch_invariant(self):
        class Lin(torch.nn.Module):
            def __init__(self):
                super().__init__()
                g = torch.Generator(device="cuda").manual_seed(1)
                self.w = (
                    torch.randn(2048, H, device="cuda", generator=g).bfloat16() * 0.02
                )
                self.b = torch.randn(2048, device="cuda", generator=g).bfloat16()

            def forward(self, x):
                return torch.nn.functional.linear(x, self.w, self.b)

            def enter_torch_compile(self, num_tokens):
                pass

        lin = Lin()
        x = _rows(8, 7)
        with torch.no_grad():
            ref = lin(x[:1])
            out1 = _compiled(lin, 1)(x[:1].clone())
            out8 = _compiled(lin, 8)(x.clone())[:1]
        self.assertTrue(
            torch.equal(out1, out8), "compiled M=1 row differs from compiled M=8 row"
        )
        self.assertTrue(torch.equal(out1, ref), "compiled M=1 differs from eager")


if __name__ == "__main__":
    unittest.main()
