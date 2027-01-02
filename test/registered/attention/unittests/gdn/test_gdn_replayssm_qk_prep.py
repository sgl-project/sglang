"""GDN ReplaySSM spec verify on gfx950: past ``_VERIFY_RESIDENT_PROGRAMS`` programs
it takes the normalized q/k tiles and the ``k @ k^T`` / ``k @ q^T`` products from
``gdn_replayssm_qk_prep_kernel`` (one program per request and key head) instead of
recomputing them in every (V tile, value head) program, with bitwise equal results.
The steps below have ring history and a padding row.
"""

import math
import unittest
from unittest import mock

import torch

import sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode as spec
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

# The prep needs K = V = 128, a ring of 16 and 4 draft tokens. At 48 value heads,
# 11 rows (10 requests and a padding row) are the fewest that prep, where the verify
# has 64-wide V tiles otherwise too; at 33 rows it has 128-wide ones otherwise.
H, HV, K, V, L, D = 16, 48, 128, 128, 16, 4
REQUESTS = 32
RINGS = ("d", "k", "g", "rawv", "rawk")
NEVER = 1 << 40


class _Grids:
    """Stands in for a Triton kernel and records the grid of every launch."""

    def __init__(self, kernel):
        self.kernel, self.grids = kernel, []

    def __getitem__(self, grid):
        self.grids.append(grid)
        return self.kernel[grid]


@unittest.skipUnless(is_gfx95_supported(), "ROCm gfx95 only")
class TestGdnReplaySSMQkPrep(CustomTestCase):
    def test_prep_matches_per_program_verify(self):
        gen = torch.Generator(device="cuda").manual_seed(0)

        def rand(*shape, scale=1.0, dtype=torch.bfloat16):
            x = torch.randn(*shape, device="cuda", generator=gen) * scale
            return x.to(dtype)

        def randint(lo, hi, size):
            return torch.randint(
                lo, hi, size, device="cuda", generator=gen, dtype=torch.int32
            )

        # A server's checkpoint pool exceeds 2 GiB, so on AMD Triton compiles
        # its pointer without 32-bit offsets; this one does too.
        pool = torch.empty(1 << 30, device="cuda", dtype=torch.bfloat16)
        shape = (REQUESTS, HV, V, K)
        state = pool[: math.prod(shape)].view(shape).normal_(0, 0.1, generator=gen)

        def step(n):
            """n requests and a padding row after some steps of ring history."""
            B, T = n + 1, (n + 1) * D
            rings = {
                "d": rand(B, HV, L, V, scale=0.1),
                "k": rand(B, H, L, K, scale=0.1),
                "g": -rand(B, HV, L, scale=0.1, dtype=torch.float32).abs(),
                "rawv": rand(B, HV, L, V, scale=1e-3),
                "rawk": rand(B, H, L, K, scale=1e-3),
            }
            slots = torch.cat(
                [
                    torch.randperm(n, device="cuda", generator=gen),
                    torch.tensor([-1], device="cuda"),
                ]
            ).to(torch.int32)
            cursors = {
                "write_pos": randint(0, L - D + 1, (B,)),
                "cache_base": randint(0, L, (B,)),
                "is_flush": torch.zeros(B, device="cuda", dtype=torch.int8),
            }
            inputs = dict(
                q=rand(T, H, K),
                k=rand(T, H, K),
                v=rand(T, HV, V),
                a=rand(T, HV),
                b=rand(T, HV),
                A_log=rand(HV, dtype=torch.float32),
                dt_bias=rand(HV, dtype=torch.float32),
                query_start_loc=torch.arange(
                    0, T + 1, D, device="cuda", dtype=torch.int32
                ),
                ssm_state_indices=slots,
                replay_indices=torch.randperm(B, device="cuda", generator=gen).to(
                    torch.int32
                ),
                max_cache_len=L,
                max_spec_len=D,
                null_block_id=-1,
                launch_mode="verify",
            )
            return rings, cursors, inputs

        def verify(rings, cursors, inputs, resident):
            ring = {name: t.clone() for name, t in rings.items()}
            out = torch.zeros_like(inputs["v"])
            with (
                mock.patch.object(spec, "_VERIFY_RESIDENT_PROGRAMS", resident),
                mock.patch.object(
                    spec,
                    "gdn_replayssm_qk_prep_kernel",
                    _Grids(spec.gdn_replayssm_qk_prep_kernel),
                ) as prep,
            ):
                spec.gdn_replayssm_spec_decode(
                    **inputs,
                    checkpoint_state=state,
                    d_cache=ring["d"],
                    k_cache=ring["k"],
                    g_cache=ring["g"],
                    rawv_cache=ring["rawv"],
                    rawk_cache=ring["rawk"],
                    beta_cache=None,
                    out=out,
                    **cursors,
                )
            return out, ring, prep.grids

        for n in (10, REQUESTS):
            rings, cursors, inputs = step(n)
            out, ring, grids = verify(
                rings, cursors, inputs, spec._VERIFY_RESIDENT_PROGRAMS
            )
            self.assertEqual(grids, [(n + 1, H)])
            ref_out, ref_ring, ref_grids = verify(rings, cursors, inputs, NEVER)
            self.assertEqual(ref_grids, [])
            _, _, wide_grids = verify(
                rings,
                cursors,
                {**inputs, "num_warps": 2},
                spec._VERIFY_RESIDENT_PROGRAMS,
            )
            self.assertEqual(wide_grids, [])
            self.assertTrue(out[: n * D].flatten(1).ne(0).any(1).all())
            self.assertTrue(torch.equal(out, ref_out), n)
            for name in RINGS:
                self.assertTrue(torch.equal(ring[name], ref_ring[name]), (n, name))


if __name__ == "__main__":
    unittest.main()
