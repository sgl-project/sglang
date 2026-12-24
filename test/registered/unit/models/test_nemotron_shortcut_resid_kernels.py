"""The fused wide-residual block boundary vs the same steps run one at a time:
stream writes, the BF16 read, its RMSNorm and the static FP8 input quantization;
and the fused logit-space MoE routing vs its torch path."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="extra-b", runner_config="4-gpu-b200")

from sglang.srt.models.nemotron_shortcut import route_logit_space  # noqa: E402
from sglang.srt.models.nemotron_shortcut_residual import (  # noqa: E402
    WideResidualRead,
    WideResidualWrite,
    wide_residual_boundary,
)

S = 3  # the kernel's stream count
# A wide row: the row kernel's 8192-lane block with 16 warps and a masked tail,
# and a half-full last chunk on the chunked path.
H = 4608
EPS = 1e-6


class _Linear:
    def __init__(self, scale: float):
        self.input_scale = torch.tensor(scale, device="cuda")


def _read(gen, fp8_linears=()):
    return WideResidualRead(
        factors=torch.rand(S, device="cuda", generator=gen),
        norm_weight=(1 + 0.3 * torch.randn(H, device="cuda", generator=gen)).bfloat16(),
        eps=EPS,
        out_dtype=torch.bfloat16,
        fp8_linears=fp8_linears,
    )


def _write(gen, rows):
    return WideResidualWrite(
        update=torch.randn(rows, H, device="cuda", generator=gen).bfloat16(),
        retention=1 - 0.1 * torch.rand(S, device="cuda", generator=gen),
        gain=2 * torch.rand(S, device="cuda", generator=gen),
    )


def _ref_write(streams, w):
    x = streams.view(-1, S, H)
    out = x * w.retention.view(1, S, 1) + w.update.float()[:, None] * w.gain.view(
        1, S, 1
    )
    return out.view(streams.shape)


def _ref_read(streams, r):
    s = torch.einsum("k,tkh->th", r.factors, streams.view(-1, S, H)).bfloat16()
    s = s.float()
    y = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + EPS) * r.norm_weight.float()
    y = y.bfloat16()
    if not r.fp8_linears:
        return y
    return tuple(
        (y.float() / lin.input_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        for lin in r.fp8_linears
    )


def _assert_close(test, out, ref):
    if isinstance(ref, tuple):
        for o, r in zip(out, ref):
            # One E4M3 step (1/8 relative, 2^-9 subnormal) where the BF16 norm
            # outputs differ in the last bit.
            torch.testing.assert_close(o.float(), r.float(), rtol=0.13, atol=2e-3)
        return
    torch.testing.assert_close(out.float(), ref.float(), rtol=1.6e-2, atol=1e-2)


@unittest.skipUnless(torch.cuda.is_available(), "Triton kernels need a GPU")
class TestWideResidualBoundary(CustomTestCase):
    def test_chained_writes_store_and_two_reads(self):
        # A shortcut-MoE block end: the mixer write and the MoE write are both
        # applied from the block input, then the next block's two reads.
        gen = torch.Generator(device="cuda").manual_seed(0)
        fp8 = (_Linear(0.011), _Linear(0.017), _Linear(0.006))
        for rows in (1, 300):
            streams = 8 * torch.randn(rows, S * H, device="cuda", generator=gen)
            writes = (_write(gen, rows), _write(gen, rows))
            reads = (_read(gen), _read(gen, fp8))
            new, outs = wide_residual_boundary(
                streams, num_streams=S, writes=writes, reads=reads, store=True
            )
            ref = _ref_write(_ref_write(streams, writes[0]), writes[1])
            torch.testing.assert_close(new, ref, rtol=1e-6, atol=1e-5)
            for out, read in zip(outs, reads):
                _assert_close(self, out, _ref_read(ref, read))

    def test_unstored_write_and_broadcast_input(self):
        # The MoE read sees the mixer-written streams without them being stored;
        # the first block reads an embedding copied to every stream.
        gen = torch.Generator(device="cuda").manual_seed(1)
        rows = 77
        streams = 8 * torch.randn(rows, S * H, device="cuda", generator=gen)
        write, read = _write(gen, rows), _read(gen)
        new, (out,) = wide_residual_boundary(
            streams, num_streams=S, writes=(write,), reads=(read,), store=False
        )
        self.assertIsNone(new)
        _assert_close(self, out, _ref_read(_ref_write(streams, write), read))

        embeds = torch.randn(rows, H, device="cuda", generator=gen).bfloat16()
        new, (out,) = wide_residual_boundary(
            embeds, num_streams=S, writes=(), reads=(read,), store=True, broadcast=True
        )
        torch.testing.assert_close(new, embeds.float().repeat(1, S))
        _assert_close(self, out, _ref_read(new, read))

    def test_zero_rows(self):
        # An idle attention-DP rank still produces the next block's (empty) inputs.
        gen = torch.Generator(device="cuda").manual_seed(2)
        fp8 = (_Linear(0.01),) * 3
        new, (a, b) = wide_residual_boundary(
            torch.empty(0, S * H, device="cuda"),
            num_streams=S,
            writes=(_write(gen, 0),),
            reads=(_read(gen), _read(gen, fp8)),
            store=True,
        )
        self.assertEqual(new.shape, (0, S * H))
        self.assertEqual(a.shape, (0, H))
        self.assertEqual([t.dtype for t in b], [torch.float8_e4m3fn] * 3)


def _route_sorted(logits, bias, topk, renormalize):
    weights, ids = route_logit_space(
        hidden_states=torch.empty(logits.shape[0], 0, device=logits.device),
        gating_output=logits,
        topk=topk,
        renormalize=renormalize,
        bias=bias,
    )
    assert ids.dtype == torch.int32
    # The kernel and torch.topk(sorted=False) order the picks differently.
    ids, order = ids.cpu().sort(dim=1)
    return weights.cpu().gather(1, order), ids


@unittest.skipUnless(torch.cuda.is_available(), "Triton kernels need a GPU")
class TestLogitSpaceRoutingKernel(CustomTestCase):
    def test_matches_torch_path(self):
        # Non-power-of-two experts and top-k leave masked lanes and padded slots;
        # the row-sliced logits have a row stride wider than the expert count.
        gen = torch.Generator(device="cuda").manual_seed(3)
        rows, num_experts, topk = 300, 72, 6
        logits = 4 * torch.randn(rows, 80, device="cuda", generator=gen)
        logits = logits[:, :num_experts]
        bias = torch.randn(num_experts, device="cuda", generator=gen)
        for renormalize in (False, True):
            weights, ids = _route_sorted(logits, bias, topk, renormalize)
            ref_weights, ref_ids = _route_sorted(
                logits.cpu(), bias.cpu(), topk, renormalize
            )
            torch.testing.assert_close(ids, ref_ids)
            torch.testing.assert_close(weights, ref_weights)


if __name__ == "__main__":
    unittest.main()
