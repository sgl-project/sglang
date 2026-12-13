"""gfx950 DCP sliding-window MLA (dcp_window_mla_gfx950) against an FP32 reference and
the Triton kernel MlaDcpWindowVerify otherwise runs."""

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: gfx950-only HIP kernel
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")

D_V, D_ROPE = 512, 64
SCALE = (128 + 64) ** -0.5


def _case(rows, heads, keys, n_kv, seed):
    """q as the DCP verify passes it (views of one [T, H, 576] tensor), a raw FP8 KV
    cache, and each row's window: valid indices, -1 holes, and one all -1 row."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows, heads, D_V + D_ROPE, generator=gen, device="cuda")
    q = q.bfloat16()
    kv = torch.randn(n_kv, 1, D_V + D_ROPE, generator=gen, device="cuda") * 0.5
    kv = kv.to(torch.float8_e4m3fn)
    idx = torch.randint(0, n_kv, (rows, keys), generator=gen, device="cuda")
    holes = torch.rand(rows, keys, generator=gen, device="cuda") < 0.2
    idx = torch.where(holes, -1, idx).int()
    idx[3] = -1
    return q[..., :D_V], q[..., D_V:], kv, idx


def _reference(q_nope, q_rope, kv, idx):
    """FP32 softmax attention over each row's valid keys; base-2 LSE."""
    kv32 = kv.view(kv.shape[0], -1).float()
    valid = idx >= 0
    rows = kv32[idx.clamp(min=0).long()]  # [T, K, 576]
    q = torch.cat([q_nope, q_rope], dim=-1).float()  # [T, H, 576]
    s = torch.einsum("thd,tkd->thk", q, rows) * SCALE
    s = s.masked_fill(~valid[:, None, :], float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    p = torch.softmax(s, dim=-1).nan_to_num(0.0)
    out = torch.einsum("thk,tkd->thd", p, rows[..., :D_V])
    return out, lse / math.log(2)


@pytest.mark.parametrize("rows,heads,keys", [(48, 16, 256), (96, 16, 300), (72, 2, 33)])
def test_matches_fp32_attention(rows, heads, keys):
    from sglang.kernels.ops.attention.dcp_window_mla_gfx950 import (
        dcp_window_mla_gfx950,
        supports_dcp_window_mla_gfx950,
    )

    q_nope, q_rope, kv, idx = _case(rows, heads, keys, 5000, seed=rows + keys)
    assert supports_dcp_window_mla_gfx950(q_nope, q_rope, kv)
    out, lse = dcp_window_mla_gfx950(q_nope, q_rope, kv, idx, SCALE)
    ref_out, ref_lse = _reference(q_nope, q_rope, kv, idx)
    has_key = (idx >= 0).any(dim=1)
    assert bool(lse[~has_key].eq(float("-inf")).all())
    assert bool((out[~has_key] == 0).all())
    torch.testing.assert_close(lse[has_key], ref_lse[has_key], atol=2e-3, rtol=0)
    torch.testing.assert_close(out.float(), ref_out, atol=2e-2, rtol=2e-2)


def test_too_few_rows_or_heads_stay_on_triton():
    from sglang.kernels.ops.attention.dcp_window_mla_gfx950 import (
        supports_dcp_window_mla_gfx950,
    )

    q_nope, q_rope, kv, _ = _case(47, 16, 64, 100, seed=0)
    assert not supports_dcp_window_mla_gfx950(q_nope, q_rope, kv)
    q_nope, q_rope, kv, _ = _case(64, 32, 64, 100, seed=0)
    assert not supports_dcp_window_mla_gfx950(q_nope, q_rope, kv)


@pytest.mark.parametrize("use_gfx950_kernel", [False, True])
def test_window_verify_returns_base2_partials(use_gfx950_kernel, monkeypatch):
    """MlaDcpWindowVerify.forward gives the same rank-local partials on either kernel:
    the output and the base-2 LSE the DCP merge takes."""
    from sglang.srt.layers.attention.triton_draft_hip import MlaDcpWindowVerify
    from sglang.srt.model_executor.forward_mode import ForwardMode

    rows, heads, keys = 96, 16, 256
    q_nope, q_rope, kv, idx = _case(rows, heads, keys, 5000, seed=11)
    verify = MlaDcpWindowVerify.__new__(MlaDcpWindowVerify)
    verify.backend = SimpleNamespace(
        token_to_kv_pool=SimpleNamespace(get_key_buffer=lambda layer_id: kv)
    )
    verify.use_gfx950_kernel = use_gfx950_kernel
    monkeypatch.setattr(verify, "window_sparse_indices", lambda *_: (idx, None))
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=heads,
        qk_head_dim=D_V + D_ROPE,
        v_head_dim=D_V,
        scaling=SCALE,
    )
    batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
    q = torch.cat([q_nope, q_rope], dim=-1).reshape(rows, -1)
    out, lse = verify.forward(q, layer, batch, causal=True)
    ref_out, ref_lse = _reference(q_nope, q_rope, kv, idx)
    has_key = (idx >= 0).any(dim=1)
    assert out.shape == (rows, heads * D_V)
    assert bool(lse[~has_key].eq(float("-inf")).all())
    torch.testing.assert_close(lse[has_key], ref_lse[has_key], atol=2e-3, rtol=0)
    torch.testing.assert_close(
        out.view(rows, heads, D_V).float(), ref_out, atol=2e-2, rtol=2e-2
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
