"""The fused SSMax indexer head gate must match an explicit reference.

SGLANG_ENABLE_DSA_INDEXER_FUSED_SSMAX_GATE builds the gate with one
ssmax_scale_gates launch. The result must equal
((w * q_scale) * softmax_scale) * factor in fp32, with w = proj * n_heads**-0.5
rounded to bf16 when the projection is bf16 (ROCm) and factor = log1p(pos) * s + b,
up to code-generation rounding (a few ulp). The
reference is explicit because a torch.compile'd eager chain may fuse away the
bf16 rounding, so comparing against it would depend on compile state."""

import unittest

import torch

from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

N_HEADS = 32
HEAD_DIM = 128


def _make_indexer(proj: torch.Tensor, bf16_head_gate: bool) -> Indexer:
    # Only the gate helpers run, so skip __init__ and set the fields they read.
    indexer = object.__new__(Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.n_heads = N_HEADS
    indexer.head_dim = HEAD_DIM
    indexer.softmax_scale = HEAD_DIM**-0.5
    indexer.bf16_head_gate = bf16_head_gate
    gen = torch.Generator().manual_seed(7)
    indexer.ssmax_scaling_s = torch.nn.Parameter(
        (torch.rand(N_HEADS, generator=gen) * 0.2).cuda(), requires_grad=False
    )
    # SSMax factors are positive (checked at load), so keep b well above 0.
    indexer.ssmax_scaling_b = torch.nn.Parameter(
        (torch.rand(N_HEADS, generator=gen) * 0.5 + 0.75).cuda(), requires_grad=False
    )
    # Stand-in for the weights_proj GEMM: bf16 output on ROCm, fp32 on CUDA without
    # bf16_head_gate.
    indexer._project_head_gates = lambda x: proj
    return indexer


def _reference_gate(
    indexer: Indexer,
    proj: torch.Tensor,
    q_scale: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    # A bf16 projection is rounded to bf16 after the head scale; fp32 is not.
    scaled = proj * indexer.n_heads**-0.5
    tokens = proj.shape[0]
    factor = (
        torch.log1p(positions[:tokens].float()).unsqueeze(-1) * indexer.ssmax_scaling_s
        + indexer.ssmax_scaling_b
    )
    return (
        (scaled.float().unsqueeze(-1) * q_scale) * indexer.softmax_scale
    ) * factor.unsqueeze(-1)


@unittest.skipIf(not torch.cuda.is_available(), "GPU required")
class TestDSAIndexerFusedSSMaxGate(CustomTestCase):
    def test_fused_gate_matches_reference(self):
        # bf16_head_gate=True requires a bf16 projection.
        for bf16_head_gate, proj_dtype in (
            (False, torch.bfloat16),
            (True, torch.bfloat16),
            (False, torch.float32),
        ):
            for tokens, num_positions in ((1, 1), (16, 16), (64, 67)):
                with self.subTest(
                    bf16_head_gate=bf16_head_gate,
                    proj_dtype=proj_dtype,
                    tokens=tokens,
                    num_positions=num_positions,
                ):
                    gen = torch.Generator().manual_seed(tokens)
                    proj = (torch.randn(tokens, N_HEADS, generator=gen) * 3).to(
                        device="cuda", dtype=proj_dtype
                    )
                    # act_quant scales: fp32 (tokens, heads, 1), rounded to
                    # powers of two as ue8m0 scaling produces.
                    q_scale = torch.exp2(
                        torch.round(
                            torch.log2(
                                torch.rand(tokens, N_HEADS, 1, generator=gen) * 0.05
                                + 1e-4
                            )
                        )
                    ).cuda()
                    # More positions than tokens models graph-padded decode.
                    positions = torch.randint(
                        0, 32768, (num_positions,), generator=gen
                    ).cuda()
                    x = torch.zeros(tokens, 8, dtype=torch.bfloat16, device="cuda")
                    indexer = _make_indexer(proj, bf16_head_gate)

                    fused = indexer._apply_q_scale_softmax_scale_and_ssmax(
                        indexer._project_and_scale_head_gates(x), q_scale, positions
                    )

                    self.assertEqual(fused.shape, (tokens, N_HEADS, 1))
                    self.assertEqual(fused.dtype, torch.float32)
                    # A few ulp for FMA contraction and log lowering in the kernel.
                    torch.testing.assert_close(
                        fused,
                        _reference_gate(indexer, proj, q_scale, positions),
                        rtol=4e-6,
                        atol=0,
                    )
                    if proj_dtype == torch.bfloat16:
                        # The tolerance must still see the bf16 rounding (~4e-3 relative).
                        unrounded = _reference_gate(
                            indexer, proj.float(), q_scale, positions
                        )
                        self.assertFalse(
                            torch.allclose(fused, unrounded, rtol=4e-6, atol=0)
                        )


if __name__ == "__main__":
    unittest.main()
