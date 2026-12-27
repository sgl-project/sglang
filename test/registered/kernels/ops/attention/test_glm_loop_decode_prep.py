"""glm_loop_decode_prep against the fused 64-head prep (set_mla_kv_concat_q_fp8 with
MRoPE, bit for bit the Triton MRoPE): the stored KV rows match byte for byte, and the
rotated bf16 query RoPE part cast to e4m3 matches that kernel's e4m3 query RoPE part."""

import types

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.glm_loop_decode_prep import glm_loop_decode_prep
from sglang.kernels.ops.attention.set_mla_kv_concat_q import set_mla_kv_concat_q_fp8
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_arch().is_sm_at_least(9),
    reason="the reference prep kernel needs SM90+",
)

POSITIONS = 4096
SLOTS = 1000


def _mrope(gen: torch.Generator):
    """The attributes of an MRoPE the ops read: a bf16 cos / sin cache and the axis
    (t, h, w) of each of the 32 rotated pairs."""
    return types.SimpleNamespace(
        cos_sin_cache=(
            torch.rand(POSITIONS, 64, generator=gen, device="cuda") * 2 - 1
        ).bfloat16(),
        axis_map=torch.tensor([j % 3 for j in range(32)]),
        _match_cos_sin_cache_dtype=lambda q: None,
    )


@pytest.mark.parametrize(
    "rows,heads,loc_dtype,pos_dtype",
    [
        (1, 8, torch.int32, torch.int64),
        (4, 16, torch.int64, torch.int32),
        (8, 8, torch.int32, torch.int32),
        (16, 16, torch.int64, torch.int64),
    ],
)
def test_matches_fused_h64_prep(rows, heads, loc_dtype, pos_dtype):
    gen = torch.Generator(device="cuda").manual_seed(rows * 131 + heads)
    rot = _mrope(gen)
    k_nope = torch.randn(rows, 512, generator=gen, device="cuda").bfloat16() * 3
    # k_rope and q_pe are strided views, as forward_mla hands them over
    latent = torch.randn(rows, 2624, generator=gen, device="cuda").bfloat16()
    k_rope = latent[:, 2048 + 512 :]
    q = torch.randn(rows, heads, 256, generator=gen, device="cuda").bfloat16()
    q_pe = q[..., 192:]
    q_nope = torch.randn(rows, heads, 512, generator=gen, device="cuda").bfloat16()
    positions = torch.randint(0, POSITIONS, (3, rows), generator=gen, device="cuda").to(
        pos_dtype
    )
    loc = torch.randperm(SLOTS, generator=gen, device="cuda")[:rows].to(loc_dtype)

    kv = torch.zeros(SLOTS, 576, dtype=torch.uint8, device="cuda")
    kv_ref = torch.zeros(SLOTS, 576, dtype=torch.uint8, device="cuda")
    padded = torch.zeros(rows, 64, 576, dtype=torch.bfloat16, device="cuda")
    glm_loop_decode_prep(
        kv, loc, k_nope, k_rope, q_pe, padded[:, :heads, 512:], rot, positions
    )
    q_ref = set_mla_kv_concat_q_fp8(
        kv_ref.view(torch.float8_e4m3fn),
        loc,
        k_nope,
        k_rope,
        q_nope,
        q_pe,
        mrope=(rot, positions),
    )
    torch.testing.assert_close(kv, kv_ref, rtol=0, atol=0)
    torch.testing.assert_close(
        padded[:, :heads, 512:].to(torch.float8_e4m3fn).view(torch.uint8),
        q_ref[..., 512:].view(torch.uint8),
        rtol=0,
        atol=0,
    )
    # nothing outside the query RoPE columns of the real heads is written
    assert not padded[:, :heads, :512].any() and not padded[:, heads:].any()


def test_skip_loc_row_not_written():
    gen = torch.Generator(device="cuda").manual_seed(7)
    rot = _mrope(gen)
    rows, heads = 4, 16
    k_nope = torch.randn(rows, 512, generator=gen, device="cuda").bfloat16()
    k_rope = torch.randn(rows, 64, generator=gen, device="cuda").bfloat16()
    q_pe = torch.randn(rows, heads, 64, generator=gen, device="cuda").bfloat16()
    q_out = torch.empty_like(q_pe)
    positions = torch.randint(0, POSITIONS, (3, rows), generator=gen, device="cuda")
    loc = torch.tensor([3, 0, 5, 9], dtype=torch.int64, device="cuda")
    kv = torch.zeros(16, 576, dtype=torch.uint8, device="cuda")
    glm_loop_decode_prep(
        kv, loc, k_nope, k_rope, q_pe, q_out, rot, positions, skip_loc=0
    )
    assert not kv[0].any()
    assert kv[3].any() and kv[5].any() and kv[9].any()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
