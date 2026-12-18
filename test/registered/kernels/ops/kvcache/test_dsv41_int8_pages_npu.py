"""Exercise the 910B KV writers with new data on each graph replay."""

import pytest
import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv41_h128 import (
    make_h128_basis,
    quantize_h128,
)
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=45, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(
    not is_npu(), reason="Ascend graph capture requires an NPU"
)


@pytest.mark.parametrize("tokens", [1, 6, 24])
def test_replay_int8_pages(tokens):
    import torch_npu  # noqa: F401

    from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import _pack_dsv41_g64

    q_basis, k_basis = make_h128_basis(torch.device("npu"))
    rng = torch.Generator().manual_seed(17)

    def samples():
        def rows(*shape):
            return torch.randn(*shape, generator=rng).bfloat16()

        kv = rows(tokens, 512)
        kv[0, :64].zero_()
        kv[:, 448:] *= 32
        q = rows(tokens, 32, 128)
        q[0, 0].zero_()
        return kv, q, rows(tokens, 128)

    kv, q, k = [x.npu() for x in samples()]

    def encode():
        return (
            _pack_dsv41_g64(kv),
            *quantize_h128(q, q_basis),
            *quantize_h128(k, k_basis),
        )

    for _ in range(3):
        encode()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = encode()
    for _ in range(2):
        src = samples()
        for target, data in zip((kv, q, k), src):
            target.copy_(data)
        graph.replay()
        captured = [x.cpu() for x in outputs]
        for actual, expected in zip(captured, encode()):
            assert torch.equal(actual, expected.cpu())

        packed, qc, qs, kc, ks = captured
        assert packed.shape == (tokens, 544) and packed.dtype == torch.int8
        scales = packed[:, 512:].contiguous().view(torch.float32)
        values = packed[:, :512].float().reshape(tokens, 8, 64)
        original = src[0].float().reshape_as(values)
        assert scales.isfinite().all()
        error = (values * scales.unsqueeze(-1) - original).abs().amax(-1)
        assert (error <= scales * 0.51 + 1e-6).all()
        for rows, basis, codes, scale in (
            (src[1], q_basis, qc, qs),
            (src[2], k_basis, kc, ks),
        ):
            assert codes.dtype == torch.int8 and scale.dtype == torch.float16
            assert scale.shape == rows.shape[:-1] and scale.isfinite().all()
            expected = (rows.float() @ basis.cpu().float()).half().float()
            restored = codes.float() * scale.float().unsqueeze(-1)
            assert (expected - restored).norm() < expected.norm() * 0.015


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
