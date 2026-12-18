"""Inkling2's MXFP4 experts on AITER's one-stage EMSORT stack kernel (ROCm/aiter#9625), on CPU against a stand-in for
the part of AITER the path reads. Where AITER's resolver gives that kernel for bf16 rows at 17-64 tokens, as with
#9625's config, forward() hands those calls to fused_moe as bf16 rows, with the ids shifted to this rank's experts and
no expert mask. Where it does not, as without that config or where it gives the kernel at only some of those token
counts, the MXFP4 layers keep the A4W4 path; MXFP8 layers (A8W8), other caps, other token counts and pre-quantized
input keep today's path. The lookup asks for the layer's top-k, and a call whose top-k or dtype differ from the
lookup's keeps today's path."""

import functools
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.models.inkling_common import inkling2_moe_aiter
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# one EP8 rank of Inkling-2-Small: 48 of 384 experts, hidden 4608, intermediate 2304 (FP4 packs two per byte)
LOCAL, GLOBAL, HIDDEN, INTER, EP_RANK = 48, 384, 4608, 2304, 3
STK = "_ZN5aiter56fmoe_bf16_pertokenMXfp4_g1u1_emsort_vs_situv2_16x256_stkE"
FP4X2, FP8, E8M0 = torch.float4_e2m1fn_x2, torch.float8_e4m3fn, torch.float8_e8m0fnu


class _Aiter:
    """AITER's resolver and fused_moe. The resolver gives the one-stage stack kernel for bf16 rows of this shape at
    top-k 8 and the padded token counts in ``offers`` (#9625's config: 32 and 64), and a two-stage config elsewhere.
    fused_moe records its keywords."""

    def __init__(self, offers):
        self.offers = offers
        self.lookups = []
        self.calls = []

    def get_2stage_cfgs(
        self, token, model_dim, inter_dim, expert, topk, dtype, q_dtype_a, q_dtype_w, q_type, use_g1u1, activation,
        doweight_stage1, hidden_pad, intermediate_pad, is_shuffled=True, gate_mode="separated", is_ep=False,
        situ_beta=1.0, situ_linear_beta=1.0, input_dtype=None,
    ):  # fmt: skip
        self.lookups.append(
            dict(token=token, topk=topk, dtype=dtype, q_dtype_a=q_dtype_a, is_ep=is_ep)
        )
        shape = (model_dim, inter_dim, expert, topk) == (HIDDEN, INTER, LOCAL, 8)
        if shape and q_dtype_a == torch.bfloat16 and token in self.offers:
            return SimpleNamespace(
                run_1stage=True, stage1=functools.partial(print, kernelName=STK)
            )
        return SimpleNamespace(
            run_1stage=False, stage1=functools.partial(print, kernelName="flydsl_moe1_afp4_wfp4_bf16_t32x64x256")
        )  # fmt: skip

    def fused_moe(self, **kw):
        self.calls.append(kw)
        return torch.zeros(kw["hidden_states"].shape[0], 8, dtype=torch.bfloat16)


@pytest.fixture(
    params=[(32, 64), (), (64,)], ids=["with-9625", "without-9625", "at-64-only"]
)
def aiter(request, monkeypatch):
    fake = _Aiter(offers=request.param)
    module = types.ModuleType("aiter")
    module.ActivationType = SimpleNamespace(Situv2="Situv2")
    module.QuantType = SimpleNamespace(per_1x32="per_1x32")
    module.dtypes = SimpleNamespace(
        bf16=torch.bfloat16, fp4x2=FP4X2, fp8=FP8, fp8_e8m0=E8M0
    )
    fused_moe = types.ModuleType("aiter.fused_moe")
    fused_moe.GateMode = str
    fused_moe._normalize_mxfp4_activation_params = lambda act, b, lb, limit: (
        float(b),
        float(lb),
        limit,
    )
    fused_moe.get_inter_dim = lambda w1, w2: (w1[0], w2[1], 2 * w2[2])
    fused_moe.get_padded_M = lambda m: 1 << (m - 1).bit_length()
    fused_moe.get_2stage_cfgs = fake.get_2stage_cfgs
    fused_moe.fused_moe = fake.fused_moe
    module.fused_moe = fused_moe
    monkeypatch.setitem(sys.modules, "aiter", module)
    monkeypatch.setitem(sys.modules, "aiter.fused_moe", fused_moe)
    return fake


def _experts(gate_mode="separated", caps=(4.0, 25.0), top_k=8):
    pack = 2 if gate_mode == "separated" else 1
    layout = SimpleNamespace(
        w13=torch.empty(LOCAL, 2 * INTER, HIDDEN // pack, device="meta"),
        w2=torch.empty(LOCAL, HIDDEN, INTER // pack, device="meta"),
        gate_mode=gate_mode, quant_dtype=FP4X2 if pack == 2 else FP8,
    )  # fmt: skip
    experts = SimpleNamespace(
        gate_cap=caps[0], up_cap=caps[1], ep_rank=EP_RANK, ep_size=1, top_k=top_k
    )
    stk = inkling2_moe_aiter._stk_state(experts, layout)
    experts.aiter_moe = SimpleNamespace(
        **vars(layout), w13_scale="w13_scale", w2_scale="w2_scale", expert_mask="expert_mask", stk=stk
    )  # fmt: skip
    return experts


def _routing(tokens, top_k=8, dtype=torch.bfloat16):
    """Top-k ids over all 384 experts (every rank's), so this rank's experts 144-191 and others' both appear."""
    g = torch.Generator().manual_seed(tokens)
    ids = torch.stack(
        [torch.randperm(GLOBAL, generator=g)[:top_k] for _ in range(tokens)]
    )
    return (
        torch.randn(tokens, 8, generator=g).to(dtype),
        torch.rand(tokens, top_k, generator=g),
        ids,
    )


def _assert_masked_path(call, ids, quant_dtype=FP4X2):
    """The call as without the kernel: MX-quantized rows, global ids and the expert mask."""
    assert call["quant_dtype_a"] == quant_dtype
    assert call["expert_mask"] == "expert_mask"
    assert torch.equal(call["topk_ids"], ids.int())


@pytest.mark.parametrize("tokens", [17, 32, 33, 64])
def test_mxfp4_layers_at_17_to_64_tokens_take_the_stack_kernel_where_aiter_has_it(
    aiter, tokens
):
    experts = _experts()
    assert {
        (r["token"], r["topk"], r["dtype"], r["q_dtype_a"], r["is_ep"])
        for r in aiter.lookups
    } == {(32, 8, torch.bfloat16, torch.bfloat16, False), (64, 8, torch.bfloat16, torch.bfloat16, False)}  # fmt: skip
    x, weights, ids = _routing(tokens)
    inkling2_moe_aiter.forward(experts, x, weights, ids, combine=True)
    (call,) = aiter.calls
    # the layer takes the kernel only where every padded count resolves it
    if aiter.offers != (32, 64):
        assert experts.aiter_moe.stk is None
        _assert_masked_path(call, ids)
        return
    start = EP_RANK * LOCAL
    assert experts.aiter_moe.stk.start == start
    assert call["quant_dtype_a"] == torch.bfloat16 and call["expert_mask"] is None
    shifted = call["topk_ids"]
    assert shifted.dtype == torch.int32 and torch.equal(shifted, ids.int() - start)
    # exactly this rank's experts land in [0, 48); the kernel skips the rest
    assert torch.equal(
        (shifted >= 0) & (shifted < LOCAL), (ids >= start) & (ids < start + LOCAL)
    )


@pytest.mark.parametrize("tokens", [1, 16, 65, 512])
def test_other_token_counts_keep_the_a4w4_path(aiter, tokens):
    experts = _experts()
    x, weights, ids = _routing(tokens)
    inkling2_moe_aiter.forward(experts, x, weights, ids, combine=True)
    _assert_masked_path(aiter.calls[0], ids)


def test_prequantized_rows_keep_the_a4w4_path(aiter):
    """Prefill sequence parallelism hands forward() rows it MX-quantized itself; the kernel takes bf16 rows only."""
    experts = _experts()
    _, weights, ids = _routing(33)
    q, scale = (
        torch.zeros(33, HIDDEN // 2, dtype=torch.uint8),
        torch.zeros(33, HIDDEN // 32, dtype=torch.uint8),
    )
    inkling2_moe_aiter.forward(
        experts, None, weights, ids, True, quantized=(q, scale), reduce=False
    )
    _assert_masked_path(aiter.calls[0], ids)


def test_the_lookup_asks_for_the_layers_top_k(aiter):
    """#9625's rows are for top-k 8: a top-6 layer of the same shape finds none and keeps the A4W4 path."""
    experts = _experts(top_k=6)
    assert {r["topk"] for r in aiter.lookups} == {6}
    assert experts.aiter_moe.stk is None
    x, weights, ids = _routing(33, top_k=6)
    inkling2_moe_aiter.forward(experts, x, weights, ids, combine=True)
    _assert_masked_path(aiter.calls[0], ids)


@pytest.mark.parametrize(
    "top_k,dtype", [(7, torch.bfloat16), (8, torch.float16)], ids=["top-7", "fp16"]
)
def test_calls_off_the_lookups_key_keep_the_a4w4_path(aiter, top_k, dtype):
    """A call resolves by its own top-k and dtype: one that differs from the lookup's would not reach the kernel."""
    experts = _experts()
    x, weights, ids = _routing(33, top_k=top_k, dtype=dtype)
    inkling2_moe_aiter.forward(experts, x, weights, ids, combine=True)
    _assert_masked_path(aiter.calls[0], ids)


@pytest.mark.parametrize(
    "gate_mode,caps",
    [
        ("interleave", (4.0, 25.0)),  # MXFP8 layers
        ("separated", (5.0, 25.0)),  # the kernel's SiTUv2 caps are fixed at 4 and 25
    ],
)
def test_mxfp8_layers_and_other_caps_do_not_ask_for_the_kernel(aiter, gate_mode, caps):
    experts = _experts(gate_mode, caps)
    assert experts.aiter_moe.stk is None and aiter.lookups == []
    x, weights, ids = _routing(33)
    inkling2_moe_aiter.forward(experts, x, weights, ids, combine=True)
    _assert_masked_path(aiter.calls[0], ids, experts.aiter_moe.quant_dtype)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
