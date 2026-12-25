"""The GPTQ/AWQ MoE kernel must keep its weight loads inside K on a partial K tile.

Also covers both int4 B loads (INT4_LOAD_PACKED_ONCE, ROCM-33951): the original
per-logical-K byte load and the packed-once load with logical-K reconstruction.
"""

import itertools
import unittest
from unittest import mock

import torch
import triton.language as tl

from sglang.kernels.ops.moe import fused_moe_triton_kernels as kernels
from sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=120, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


def _align(topk_ids, num_experts, block_m):
    """Sort routes by expert and pad each expert to whole BLOCK_SIZE_M tiles."""
    flat = topk_ids.flatten()
    sorted_ids, expert_ids = [], []
    for expert in range(num_experts):
        routes = (flat == expert).nonzero().flatten().tolist()
        routes += [flat.numel()] * (-len(routes) % block_m)
        sorted_ids += routes
        expert_ids += [expert] * (len(routes) // block_m)
    return (
        torch.tensor(sorted_ids, device="cuda", dtype=torch.int32),
        torch.tensor(expert_ids, device="cuda", dtype=torch.int32),
        torch.tensor([len(sorted_ids)], device="cuda", dtype=torch.int32),
    )


def _run(a, qweight, scale, qzeros, topk_ids, config, bits, group_size):
    m, top_k = topk_ids.shape
    sorted_ids, expert_ids, num_post_padded = _align(
        topk_ids=topk_ids,
        num_experts=qweight.shape[0],
        block_m=config["BLOCK_SIZE_M"],
    )
    output = torch.empty(
        m, top_k, qweight.shape[1], device="cuda", dtype=torch.bfloat16
    )
    invoke_fused_moe_kernel(
        A=a,
        B=qweight,
        bias=None,
        C=output,
        A_scale=None,
        B_scale=scale,
        B_zp=qzeros,
        topk_weights=torch.ones(m, top_k, device="cuda"),
        topk_ids=topk_ids,
        sorted_token_ids=sorted_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_post_padded,
        mul_routed_weight=False,
        top_k=top_k,
        config=config,
        compute_type=tl.bfloat16,
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int8_w8a16=bits == 8,
        use_int4_w4a16=bits == 4,
        per_channel_quant=False,
        block_shape=[0, group_size],
    )
    torch.cuda.synchronize()
    return output


def _reference(a, q, zp, scale, group_size):
    """a: [m, k]; q, zp, scale: per route, [m, top_k, n, ...] unpacked."""
    weight = (q.float() - zp.float().repeat_interleave(group_size, -1)) * (
        scale.float().repeat_interleave(group_size, -1)
    )
    # The kernel rounds the dequantized weight to bf16 before the dot.
    weight = weight.to(torch.bfloat16).double()
    return torch.einsum("mk,mtnk->mtn", a.double(), weight)


def _quantized_case(
    m, e, n, k, top_k, bits, group_size, has_zp, strided, seed, poison_high_nibble=True
):
    """Random weights with logical K = k, packed as the kernel expects.

    int4 packs two K values per byte (even k in the low nibble) and two N values
    per zero-point byte. With an odd k the last byte's high nibble is outside K
    and is filled with random nonzero garbage. ``strided`` returns the packed
    weight, scales and zero points as views with padded row and expert strides.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    groups = -(-k // group_size)
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g) / 4
    q = torch.randint(
        0, 2**bits, (e, n, k), device="cuda", dtype=torch.uint8, generator=g
    )
    scale = torch.rand(e, n, groups, device="cuda", generator=g) / 16 + 1 / 64
    scale = scale.to(torch.bfloat16)
    if has_zp:
        zp = torch.randint(
            0, 2**bits, (e, n, groups), device="cuda", dtype=torch.uint8, generator=g
        )
    else:
        zp = torch.full_like(scale, 2 ** (bits - 1), dtype=torch.uint8)
    if bits == 4:
        if k % 2:
            pad = torch.randint(
                1, 16, (e, n, 1), device="cuda", dtype=torch.uint8, generator=g
            )
            if not poison_high_nibble:
                pad.zero_()
            q_even = torch.cat([q, pad], dim=-1)
        else:
            q_even = q
        qweight = q_even[..., 0::2] | (q_even[..., 1::2] << 4)
        n_even = zp if n % 2 == 0 else torch.cat([zp, zp[:, :1]], dim=1)
        qzeros = n_even[:, 0::2] | (n_even[:, 1::2] << 4)
    else:
        qweight, qzeros = q, zp
    if strided:

        def view(t):
            base = torch.zeros(
                t.shape[0],
                t.shape[1] + 3,
                t.shape[2] + 48,
                device="cuda",
                dtype=t.dtype,
            )
            base[:, : t.shape[1], : t.shape[2]] = t
            return base[:, : t.shape[1], : t.shape[2]]

        qweight, scale_in, qzeros = view(qweight), view(scale), view(qzeros)
        assert not qweight.is_contiguous()
    else:
        scale_in = scale
    topk_ids = torch.stack(
        [torch.randperm(e, device="cuda", generator=g)[:top_k] for _ in range(m)]
    ).to(torch.int32)
    return dict(
        a=a,
        q=q,
        zp=zp,
        scale=scale,
        qweight=qweight,
        scale_in=scale_in,
        qzeros=qzeros if has_zp else None,
        topk_ids=topk_ids,
    )


def _case_reference(case, group_size):
    ids = case["topk_ids"].long()
    k = case["q"].shape[-1]

    def per_k(t):
        return t[ids].repeat_interleave(group_size, -1)[..., :k]

    weight = (case["q"][ids].float() - per_k(case["zp"]).float()) * per_k(
        case["scale"]
    ).float()
    weight = weight.to(torch.bfloat16).double()
    return torch.einsum("mk,mtnk->mtn", case["a"].double(), weight)


class _RecordingLaunch:
    """Stands in for fused_moe_kernel_gptq_awq; records the launch kwargs."""

    def __init__(self, real):
        self.real = real
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append(kwargs)
            return self.real[grid](*args, **kwargs)

        return launch


@unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
class TestFusedMoeGptqAwqInt4Load(CustomTestCase):
    """Both int4 B loads give the per-logical-K result, incl. partial bytes."""

    group_size = 32
    default = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 32,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
    }
    # The gfx950 int4 defaults of fused_moe_triton_config (tiny-M up, large M).
    tiny_m_up = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 16,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 1,
        "num_warps": 1,
        "num_stages": 2,
    }
    large = {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 8,
        "num_warps": 1,
        "num_stages": 1,
    }

    def _check(self, packed_once, bits, k, n, has_zp, strided, config, m=7, seed=0):
        case = _quantized_case(
            m=m,
            e=4,
            n=n,
            k=k,
            top_k=2,
            bits=bits,
            group_size=self.group_size,
            has_zp=has_zp,
            strided=strided,
            seed=seed,
        )
        with mock.patch.object(
            kernels, "_use_int4_load_packed_once", return_value=packed_once
        ):
            output = _run(
                a=case["a"],
                qweight=case["qweight"],
                scale=case["scale_in"],
                qzeros=case["qzeros"],
                topk_ids=case["topk_ids"],
                config=config,
                bits=bits,
                group_size=self.group_size,
            )
        self.assertTrue(torch.isfinite(output).all())
        torch.testing.assert_close(
            output.double(),
            _case_reference(case, self.group_size),
            rtol=1e-2,
            atol=1e-2,
        )
        return output

    def test_int4_k_and_n_tails(self):
        # Aligned K, a partial last K tile, and odd K (a partial last byte whose
        # high nibble is garbage), with and without an N tail and zero points.
        for packed_once, k, n, has_zp in itertools.product(
            (False, True), (256, 96, 97, 161), (128, 100), (False, True)
        ):
            with self.subTest(packed_once=packed_once, k=k, n=n, has_zp=has_zp):
                self._check(packed_once, 4, k, n, has_zp, False, self.default)

    def test_int4_strided_views(self):
        for packed_once, k, has_zp in itertools.product(
            (False, True), (160, 161), (False, True)
        ):
            with self.subTest(packed_once=packed_once, k=k, has_zp=has_zp):
                self._check(packed_once, 4, k, 100, has_zp, True, self.default)

    def test_int4_gfx950_default_configs(self):
        # The tiny-M up and large-M configs, incl. a partial byte and N tail.
        for packed_once, (name, config, m), k, has_zp in itertools.product(
            (False, True),
            (("tiny_m_up", self.tiny_m_up, 3), ("large", self.large, 64)),
            (256, 161),
            (False, True),
        ):
            with self.subTest(packed_once=packed_once, config=name, k=k, has_zp=has_zp):
                self._check(packed_once, 4, k, 200, has_zp, False, config, m=m)

    def test_packed_once_matches_per_k_load(self):
        # Same inputs, both loads: they must agree to the bit.
        for k, has_zp in itertools.product((160, 161), (False, True)):
            with self.subTest(k=k, has_zp=has_zp):
                outs = [
                    self._check(p, 4, k, 100, has_zp, False, self.default, seed=3)
                    for p in (False, True)
                ]
                torch.testing.assert_close(outs[0], outs[1], rtol=0, atol=0)

    def test_w8a16_control(self):
        # W8A16 shares the kernel but never takes the int4 load: the selector
        # must not change its result.
        for k, has_zp in itertools.product((96, 160), (False, True)):
            with self.subTest(k=k, has_zp=has_zp):
                outs = [
                    self._check(p, 8, k, 100, has_zp, False, self.default, seed=5)
                    for p in (False, True)
                ]
                torch.testing.assert_close(outs[0], outs[1], rtol=0, atol=0)

    def test_wrapper_selects_the_load(self):
        # invoke_fused_moe_kernel passes the selector for int4 only; on HIP
        # gfx950 it is on, elsewhere off.
        gcn = torch.cuda.get_device_properties(0).gcnArchName if is_hip() else ""
        kernels._use_int4_load_packed_once.cache_clear()
        self.assertEqual(
            kernels._use_int4_load_packed_once(), is_hip() and gcn.startswith("gfx950")
        )
        for bits in (4, 8):
            with self.subTest(bits=bits):
                spy = _RecordingLaunch(kernels.fused_moe_kernel_gptq_awq)
                case = _quantized_case(7, 4, 64, 96, 2, bits, 32, False, False, 1)
                with mock.patch.object(kernels, "fused_moe_kernel_gptq_awq", spy):
                    _run(
                        a=case["a"],
                        qweight=case["qweight"],
                        scale=case["scale_in"],
                        qzeros=None,
                        topk_ids=case["topk_ids"],
                        config=self.default,
                        bits=bits,
                        group_size=32,
                    )
                self.assertEqual(len(spy.calls), 1)
                self.assertEqual(
                    spy.calls[0]["INT4_LOAD_PACKED_ONCE"],
                    bits == 4 and kernels._use_int4_load_packed_once(),
                )


@unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
class TestFusedMoeGptqAwqKTail(CustomTestCase):
    def test_partial_k_tile(self):
        torch.manual_seed(0)
        m, e, n, top_k, group_size = 7, 4, 128, 2, 32
        config = {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 1,
        }
        for k, bits, has_zp in itertools.product((96, 160), (4, 8), (False, True)):
            with self.subTest(k=k, bits=bits, has_zp=has_zp):
                a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 4
                q = torch.randint(
                    0, 2**bits, (e, n, k), device="cuda", dtype=torch.uint8
                )
                scale = torch.rand(e, n, k // group_size, device="cuda") / 16 + 1 / 64
                scale = scale.to(torch.bfloat16)
                if has_zp:
                    zp = torch.randint(
                        0, 2**bits, (e, n, k // group_size), device="cuda"
                    ).to(torch.uint8)
                else:
                    zp = torch.full_like(scale, 2 ** (bits - 1), dtype=torch.uint8)
                # int4 packs two K values per byte (even K in the low nibble) and
                # two N values per zero-point byte.
                if bits == 4:
                    qweight = q[..., 0::2] | (q[..., 1::2] << 4)
                    qzeros = zp[:, 0::2] | (zp[:, 1::2] << 4)
                else:
                    qweight, qzeros = q, zp
                topk_ids = torch.stack(
                    [torch.randperm(e, device="cuda")[:top_k] for _ in range(m)]
                ).to(torch.int32)
                output = _run(
                    a=a,
                    qweight=qweight,
                    scale=scale,
                    qzeros=qzeros if has_zp else None,
                    topk_ids=topk_ids,
                    config=config,
                    bits=bits,
                    group_size=group_size,
                )
                ids = topk_ids.long()
                reference = _reference(
                    a=a, q=q[ids], zp=zp[ids], scale=scale[ids], group_size=group_size
                )
                torch.testing.assert_close(
                    output.double(), reference, rtol=1e-2, atol=1e-2
                )

    def test_weight_tail_at_allocation_end(self):
        """Qwen3.8-Flash-Next's int4 down projection at TP 4, at decode size.

        Its K is 160 (moe_wna16 lowers the group size to 32) and the default
        decode config uses BLOCK_SIZE_K 64, so the last K tile is partial. The
        weights are allocated last: without the K mask, the last expert's last
        row reads past the end of the allocation (illegal memory access on L40S).
        """
        torch.manual_seed(0)
        m, e, n, k, top_k, group_size = 32, 512, 2560, 160, 10, 32
        config = {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 32,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 1,
        }
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) / 4
        scale = torch.full(
            (e, n, k // group_size), 1 / 64, device="cuda", dtype=torch.bfloat16
        )
        topk_ids = torch.stack(
            [torch.randperm(e, device="cuda")[:top_k] for _ in range(m)]
        ).to(torch.int32)
        topk_ids[0, 0] = e - 1
        qweight = torch.randint(
            0, 256, (e, n, k // 2), device="cuda", dtype=torch.uint8
        )
        output = _run(
            a=a,
            qweight=qweight,
            scale=scale,
            qzeros=None,
            topk_ids=topk_ids,
            config=config,
            bits=4,
            group_size=group_size,
        )
        # Check the first token, which routes to the last expert.
        packed = qweight[topk_ids[:1].long()]
        q = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2)
        zp = torch.full_like(scale[: q.shape[1]], 8, dtype=torch.uint8)
        reference = _reference(
            a=a[:1],
            q=q,
            zp=zp.unsqueeze(0),
            scale=scale[: q.shape[1]].unsqueeze(0),
            group_size=group_size,
        )
        torch.testing.assert_close(output[:1].double(), reference, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
