"""gfx950 TLX residual-stream boundary (``layernorm.tlx.norm_residual_norm``): the optional ``stream_bf16`` output is
bitwise the new stream rounded to BF16, written into a column slice of a packed buffer (the DFLASH aux capture)
without touching its neighbours or changing the other outputs, on all three kernels (TLX, early, persistent)."""

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)
pytest.importorskip("triton.language.extra.tlx")

from sglang.kernels.ops.layernorm import tlx_norm_residual_norm  # noqa: E402
from sglang.kernels.ops.layernorm.tlx import norm_residual_norm  # noqa: E402

_H = 8192


def _rows():
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    return [8, cus, 3000]  # tlx, early, persistent at H = 8192


@pytest.mark.parametrize("rows", _rows())
@pytest.mark.parametrize("gate", ["channel", "scalar", None])
def test_stream_bf16_output(rows, gate):
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    g = torch.Generator(device="cuda").manual_seed(rows)
    stream = torch.randn(rows, _H, device="cuda", generator=g) * 5
    branch = torch.randn(rows, _H, device="cuda", generator=g).bfloat16()
    post_w = (1 + 0.1 * torch.randn(_H, device="cuda", generator=g)).bfloat16()
    pre_w = (1 + 0.1 * torch.randn(_H, device="cuda", generator=g)).bfloat16()
    alpha = beta = None
    if gate is not None:
        n = _H if gate == "channel" else 1
        alpha = torch.rand(n, device="cuda", generator=g)
        beta = torch.rand(n, device="cuda", generator=g)
    kw = dict(
        post_weight=post_w,
        post_norm_input_scale=True,
        pre_weight=pre_w,
        alpha=alpha,
        beta=beta,
        post_eps=1e-6,
        pre_eps=1e-6,
        pre_norm_bf16=False,
    )
    out_ref, stream_ref = norm_residual_norm(stream, branch, **kw)
    packed = torch.full((rows, 5 * _H), 7.0, device="cuda", dtype=torch.bfloat16)
    view = packed[:, 2 * _H : 3 * _H]
    out, new_stream = norm_residual_norm(stream, branch, **kw, stream_bf16=view)

    assert tlx_norm_residual_norm.pick_kernel(rows, _H, cus) in (
        "tlx",
        "early",
        "persistent",
    )
    assert torch.equal(out, out_ref) and torch.equal(new_stream, stream_ref)
    assert torch.equal(view, stream_ref.to(torch.bfloat16))
    assert bool((packed[:, : 2 * _H] == 7).all()) and bool(
        (packed[:, 3 * _H :] == 7).all()
    )
