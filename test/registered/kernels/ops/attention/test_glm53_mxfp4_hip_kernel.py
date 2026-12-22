"""GPU unit test (gfx950) for the GLM-5.3 MXFP4 HIP attention kernels.

The KV cache is a uint8 [slots, 1, 400] ``mxfp4_ds_mla`` buffer written by
``set_mla_kv_buffer_mxfp4``; the kernels read it through ``split_kv_cache`` views.
Every plan is compared with an FP64 oracle on the torch-decoded rows
(rtol .03, atol .005, relative L2 .005).
"""

import functools
import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


def _gfx950():
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    return "gfx950" in torch.cuda.get_device_properties(0).gcnArchName


E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _decode(kv_cache):
    """FP64 NoPE [slots, 512] and RoPE [slots, 64] of uint8 [slots, 1, 400] rows."""
    rows = kv_cache.view(kv_cache.shape[0], 400)
    payload, scales = rows[:, :256], rows[:, 256:272]
    lut = torch.tensor(E2M1, dtype=torch.float64, device=rows.device)
    lo, hi = (payload & 15).long(), (payload >> 4).long()
    v = torch.stack([lut[lo], lut[hi]], -1).reshape(rows.shape[0], 512)
    s = torch.pow(2.0, scales.double() - 127).repeat_interleave(32, -1)
    rope = rows[:, 272:].contiguous().view(torch.bfloat16).double()
    return v * s, rope


def _kv_views(kv_cache):
    from sglang.kernels.ops.attention.dsa.mxfp4_glm53_validate import split_kv_cache

    return split_kv_cache(kv_cache)


def _write_cache(slots, g):
    """Rows 1..slots-1 hold BF16 latents with per-block scales of 2^-9..2^-3; slot 0 is
    padding and stays zero."""
    from sglang.kernels.ops.kvcache.dsa_quant_mxfp4 import set_mla_kv_buffer_mxfp4

    dev = "cuda"
    kv_cache = torch.zeros((slots, 1, 400), dtype=torch.uint8, device=dev)
    n = slots - 1
    scale = torch.exp2(
        torch.randint(-9, -2, (n, 16, 1), generator=g, device=dev).float()
    )
    nope = torch.randn((n, 16, 32), generator=g, device=dev) * scale * 2
    rope = torch.randn((n, 1, 64), generator=g, device=dev) * 0.5
    loc = torch.arange(1, slots, device=dev)
    set_mla_kv_buffer_mxfp4(
        kv_cache, loc, nope.view(n, 1, 512).bfloat16(), rope.bfloat16()
    )
    return kv_cache


@functools.cache
def _cached_cache(slots=262144):
    generator = torch.Generator(device="cuda").manual_seed(0)
    return _write_cache(slots, generator)


def _fixture(n, slots=262144, seed=0, context=40000, overlap=0.78):
    """Request-grouped sparse indices with realistic slot overlap.

    Queries are grouped into requests (four draft rows per decode request, one
    request per prefill chunk). Each request owns a contiguous context, and
    consecutive queries share about 78% of their 2048 selected slots; the rest
    are fresh picks from the context.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    q = (torch.randn((n, 16, 512), generator=g, device=dev) * 0.5).bfloat16()
    qr = (torch.randn((n, 16, 64), generator=g, device=dev) * 0.5).bfloat16()
    kv_cache = _cached_cache(slots)
    group = 4 if n <= 256 else n
    n_req = -(-n // group)
    base = (torch.arange(n_req, device=dev) * context) % (slots - context)
    shared = torch.rand((n_req, context), generator=g, device=dev)
    noise = torch.rand((n, context), generator=g, device=dev)
    keep = int(2048 * overlap)
    score = shared.repeat_interleave(group, 0)[:n]
    # top `keep` of the shared score are common to the request; the rest are per query
    common = score.topk(keep, dim=1).indices
    mask = torch.zeros((n, context), dtype=torch.bool, device=dev).scatter_(
        1, common, True
    )
    own = noise.masked_fill(mask, -1.0).topk(2048 - keep, dim=1).indices
    keys = torch.cat([common, own], 1).sort(dim=1).values
    idx = (keys + base.repeat_interleave(group)[:n, None]).to(torch.int32)
    idx[:, -100:] = -1  # padded tail
    return q, qr, kv_cache, idx


def _oracle(q, qr, kv_cache, idx, sm, rows):
    outs = []
    for r in rows:
        ids = idx[r][idx[r] >= 0].long()
        kv_nope, rope = _decode(kv_cache[ids])
        k = torch.cat([kv_nope, rope], -1)
        s = torch.cat([q[r], qr[r]], -1).double() @ k.T * sm
        outs.append(torch.softmax(s, -1) @ k[:, :512])
    return torch.stack(outs)


def _bounds(a, e):
    d = a.double() - e
    rel = float(d.norm() / e.norm())
    return rel, bool((d.abs() <= 0.005 + 0.03 * e.abs()).all()) and rel <= 0.005


@unittest.skipUnless(_gfx950(), "needs a gfx950 GPU")
class TestGLM53MXFP4HipKernel(CustomTestCase):
    SM = 512**-0.5

    def attend(self, inputs, out, **kw):
        from sglang.kernels.ops.attention.dsa import mxfp4_glm53_hip as hip

        q, qr, kv_cache, idx = inputs
        hip.glm53_mxfp4_hip_attention(
            q,
            qr,
            *_kv_views(kv_cache),
            idx,
            out=out,
            softmax_scale=self.SM,
            workspace=hip.glm53_hip_workspace("cuda"),
            **kw,
        )
        torch.cuda.synchronize()
        return out

    def run_plan(self, n, plan=None, role="prefill"):
        inputs = _fixture(n)
        q, qr, kv_cache, idx = inputs
        out = torch.empty((n, 16, 512), dtype=torch.bfloat16, device="cuda")
        self.attend(inputs, out, plan=plan, role=role)
        rows = list(range(min(n, 4)))
        ref = _oracle(q, qr, kv_cache, idx, self.SM, rows)
        return _bounds(out[rows], ref)

    def test_accuracy_every_plan(self):
        from sglang.kernels.ops.attention.dsa import mxfp4_glm53_hip as hip

        cases = [
            (8, (hip.KERNEL_PREFILL, 16)),
            (96, (hip.KERNEL_PREFILL, 5)),
            (300, (hip.KERNEL_PREFILL, 1)),
            (1, (hip.KERNEL_DECODE, 16)),
            (3, (hip.KERNEL_DECODE, 16)),
            (24, (hip.KERNEL_DECODE, 8)),
            (96, (hip.KERNEL_DECODE, 5)),
            (300, (hip.KERNEL_DECODE, 1)),
            (2, None),
            (64, None),
        ]
        for n, plan in cases:
            role = (
                "decode" if plan is None or plan[0] == hip.KERNEL_DECODE else "prefill"
            )
            rel, ok = self.run_plan(n, plan, role=role)
            self.assertTrue(ok, f"n={n} plan={plan} role={role} relL2={rel:.3e}")

    def test_empty_rows_produce_zeros(self):
        inputs = _fixture(2)
        inputs[3][1] = -1
        out = torch.full(
            (2, 16, 512), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        self.attend(inputs, out)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(float(out[1].abs().max()), 0.0)

    def test_short_rows_skip_padded_blocks(self):
        """Rows whose valid indices end early (kv < topk, e.g. short-prompt prefill): the prefill
        kernel splits only the blocks up to the last valid index. Every split count and a row with
        an interior -1 must still match the oracle."""
        from sglang.kernels.ops.attention.dsa import mxfp4_glm53_hip as hip

        n = 6
        q, qr, kv_cache, idx = _fixture(n)
        for r, valid in enumerate((1, 63, 64, 65, 1000, 2047)):
            idx[r, valid:] = -1
        idx[4, 10] = -1  # interior padding
        ref = _oracle(q, qr, kv_cache, idx, self.SM, list(range(n)))
        for kernel, role in (
            (hip.KERNEL_PREFILL, "prefill"),
            (hip.KERNEL_DECODE, "decode"),
        ):
            for splits in (1, 2, 5, 16):
                out = torch.empty((n, 16, 512), dtype=torch.bfloat16, device="cuda")
                self.attend(
                    (q, qr, kv_cache, idx), out, plan=(kernel, splits), role=role
                )
                rel, ok = _bounds(out, ref)
                self.assertTrue(ok, f"kernel={kernel} splits={splits} relL2={rel:.3e}")

    def test_tp2_32_heads_via_serving_entry(self):
        """TP2 holds 32 local heads; the serving entry runs two 16-head halves on strided views."""
        from sglang.kernels.ops.attention.dsa import mxfp4_glm53_hip as hip

        n = 6
        q16a, qr16a, kv_cache, idx = _fixture(n, seed=1)
        generator = torch.Generator(device="cuda").manual_seed(2)
        q16b = (
            torch.randn((n, 16, 512), generator=generator, device="cuda") * 0.5
        ).bfloat16()
        qr16b = (
            torch.randn((n, 16, 64), generator=generator, device="cuda") * 0.5
        ).bfloat16()
        q = torch.cat([q16a, q16b], 1).contiguous()
        qr = torch.cat([qr16a, qr16b], 1).contiguous()
        sink = torch.randn(32, device="cuda", dtype=torch.float32)
        out = torch.empty((n, 32, 512), dtype=torch.bfloat16, device="cuda")
        hip.glm53_mxfp4_sparse_mla(
            q,
            qr,
            *_kv_views(kv_cache),
            idx,
            out=out,
            plan=hip.select_glm53_mxfp4_hip_plan(n, 2048, "prefill"),
            softmax_scale=self.SM,
            role="prefill",
            sink=sink,
        )
        torch.cuda.synchronize()
        for r in range(n):
            ids = idx[r][idx[r] >= 0].long()
            kv, rope = _decode(kv_cache[ids])
            k = torch.cat([kv, rope], -1)
            s = torch.cat([q[r], qr[r]], -1).double() @ k.T * self.SM
            m = torch.maximum(
                s.max(-1, keepdim=True).values, sink.double()[:, None] * 1.0
            )
            e = torch.exp(s - m)
            den = e.sum(-1, keepdim=True) + torch.exp(sink.double()[:, None] - m)
            ref = (e @ k[:, :512]) / den
            rel, ok = _bounds(out[r : r + 1], ref[None])
            self.assertTrue(ok, f"row {r} relL2={rel:.3e}")


if __name__ == "__main__":
    unittest.main()
