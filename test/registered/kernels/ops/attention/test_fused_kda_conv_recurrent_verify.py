import sys
from types import SimpleNamespace

import pytest
import torch

import sglang.kernels.ops.attention.linear.kda_verify_gfx950_flydsl as flydsl_verify
from sglang.kernels.ops.attention.linear.fused_kda_conv_recurrent_verify import (
    fused_kda_conv_gating_verify,
    fused_kda_conv_gating_verify_layers,
)
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update,
)
from sglang.kernels.ops.attention.linear.kda_verify_gfx950_flydsl import (
    kda_verify_gfx950_supported,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    causal_conv1d_update,
)
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.linear.kda_backend_hip import kda_chain_verify_gfx950
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-large")
# backend-specific: the gfx950 product-rounding boundary must stay bit-exact.
register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")

_DEVICE = "cuda"

_CASES = [
    (1, 4, 4, 4, 128, 128, 4, False, None, False, 1),
    (1, 4, 4, 4, 128, 128, 4, True, None, False, 2),
    (1, 4, 4, 4, 128, 128, 4, True, 2.0, False, 3),
    (3, 4, 4, 4, 128, 128, 4, True, None, False, 4),
    (3, 4, 4, 4, 128, 128, 4, True, None, True, 5),
    (2, 3, 4, 4, 128, 128, 4, True, None, False, 6),
    (2, 8, 2, 2, 128, 128, 4, True, 1.5, False, 7),
    (1, 4, 8, 8, 64, 64, 4, True, None, False, 8),
]

_RING_CASES = list(_CASES)

_CASES += [
    # GLM-5.3 Flash TP4: 16 local heads, six-token EAGLE verification,
    # and a negative safe-gate lower bound.
    (1, 6, 16, 16, 128, 128, 4, False, -5.0, False, 9),
    (16, 8, 16, 16, 128, 128, 4, False, -5.0, True, 10),
]

# ReplaySSM ring-write cases add HV != H shapes, which exercise the
# per-k-head rawk vs per-v-head g/beta writer split (the GQA hazard: a wrong
# head index scribbles another head's ring silently).
_RING_CASES += [
    (2, 4, 2, 4, 128, 128, 4, True, None, False, 20),
    (1, 5, 2, 8, 64, 64, 4, True, 1.5, False, 21),
    (3, 4, 4, 8, 128, 128, 4, True, None, True, 22),
]

# Power of two >= 2 * max draft T in _RING_CASES, matching the pool invariant
# (memory_pool.py: ring length must be a power of two >= 2 * draft tokens).
_RING_LEN = 16


def _make_ring_buffers(H, HV, K, V, slots=8):
    # Garbage-filled so a full-tensor bitwise compare proves both that written
    # positions match and that neither kernel scribbles outside them.
    return {
        "rawv": torch.randn(
            slots, HV, _RING_LEN, V, device=_DEVICE, dtype=torch.bfloat16
        ),
        "rawk": torch.randn(
            slots, H, _RING_LEN, K, device=_DEVICE, dtype=torch.bfloat16
        ),
        "g": torch.randn(slots, HV, _RING_LEN, K, device=_DEVICE, dtype=torch.float32),
        "beta": torch.randn(slots, HV, _RING_LEN, device=_DEVICE, dtype=torch.float32),
    }


def _make_inputs(
    B,
    T,
    H,
    HV,
    K,
    V,
    W,
    has_bias,
    neg_slot,
    seed,
    weight_dtype=torch.bfloat16,
):
    torch.manual_seed(seed)
    dim = 2 * H * K + HV * V
    seq_len = B * T
    lines = slots = max(8, B + 2)

    inputs = {
        "mixed": torch.randn(seq_len, dim, device=_DEVICE, dtype=torch.bfloat16) * 0.5,
        "w": torch.randn(dim, W, device=_DEVICE, dtype=weight_dtype) * 0.3,
        "bias": (
            torch.randn(dim, device=_DEVICE, dtype=weight_dtype) * 0.1
            if has_bias
            else None
        ),
        "a": torch.randn(seq_len, HV * K, device=_DEVICE, dtype=torch.bfloat16) * 0.5,
        "b": torch.randn(seq_len, HV, device=_DEVICE, dtype=torch.bfloat16),
        "A_log": torch.randn(HV, device=_DEVICE, dtype=torch.float32) * 0.5,
        "dt_bias": torch.randn(HV * K, device=_DEVICE, dtype=torch.float32) * 0.5,
        # Pool layouts mirroring MambaPool: conv [lines, state_len, dim] (then
        # transposed), ssm [slots, HV, V, K] fp32, window [lines, T, W-1, dim],
        # intermediate ssm cache [lines, T, HV, V, K] fp32.
        "conv_pool": torch.randn(
            lines, W - 1, dim, device=_DEVICE, dtype=torch.bfloat16
        ),
        "ssm": torch.randn(slots, HV, V, K, device=_DEVICE, dtype=torch.float32) * 0.2,
        "win_pool": torch.zeros(
            lines, T, W - 1, dim, device=_DEVICE, dtype=torch.bfloat16
        ),
        "inter_ssm": torch.zeros(
            lines, T, HV, V, K, device=_DEVICE, dtype=torch.float32
        ),
    }
    idx_vals = list(range(2, 2 + B))
    if neg_slot and B >= 2:
        idx_vals[1] = -1
    inputs["idx_vals"] = idx_vals
    inputs["cache_indices"] = torch.tensor(idx_vals, device=_DEVICE, dtype=torch.int32)
    inputs["inter_indices"] = torch.arange(B, device=_DEVICE, dtype=torch.int32)
    return inputs


def _run_reference(inp, B, T, H, HV, K, V, lower_bound, rings=None):
    dim = 2 * H * K + HV * V
    seq_len = B * T
    conv = inp["conv_pool"].clone()
    ssm = inp["ssm"].clone()
    win = inp["win_pool"].clone()
    ic = inp["inter_ssm"].clone() if rings is None else None

    x3 = inp["mixed"].reshape(B, T, dim).transpose(1, 2)
    out3 = causal_conv1d_update(
        x3,
        conv.transpose(-1, -2),
        inp["w"],
        inp["bias"],
        activation="silu",
        conv_state_indices=inp["cache_indices"],
        intermediate_conv_window=win.transpose(-1, -2),
        intermediate_state_indices=inp["inter_indices"],
    )
    mixed_out = out3.transpose(1, 2).reshape(seq_len, dim)
    q, k, v = mixed_out.split([H * K, H * K, HV * V], dim=-1)
    q = q.unflatten(-1, (H, K)).unsqueeze(0)
    k = k.unflatten(-1, (H, K)).unsqueeze(0)
    v = v.unflatten(-1, (HV, V)).unsqueeze(0)
    cu = torch.arange(0, B + 1, device=_DEVICE, dtype=torch.int32) * T
    o = fused_sigmoid_gating_delta_rule_update(
        A_log=inp["A_log"],
        a=inp["a"],
        dt_bias=inp["dt_bias"],
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=q,
        k=k,
        v=v,
        b=inp["b"],
        initial_state_source=ssm,
        initial_state_indices=inp["cache_indices"],
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        is_kda=True,
        disable_state_update=True,
        # ReplaySSM mode (rings set) drops the per-step snapshots, exactly as
        # the production GDN/KDA backends pass None + cache_ring.
        intermediate_states_buffer=ic,
        intermediate_state_indices=inp["inter_indices"] if rings is None else None,
        cache_steps=T,
        retrieve_parent_token=None,
        lower_bound=lower_bound,
        cache_ring=rings is not None,
        replayssm_rawv=rings["rawv"] if rings is not None else None,
        replayssm_rawk=rings["rawk"] if rings is not None else None,
        replayssm_g=rings["g"] if rings is not None else None,
        replayssm_beta=rings["beta"] if rings is not None else None,
    )
    return o, conv, win, ic


def _fused_args(inp, B, T, H, HV, K, V, lower_bound, num_warps, rings=None):
    conv = inp["conv_pool"].clone()
    ssm = inp["ssm"].clone()
    win = inp["win_pool"].clone()
    ic = inp["inter_ssm"].clone() if rings is None else None

    return dict(
        mixed_qkv=inp["mixed"],
        conv_weight=inp["w"],
        conv_bias=inp["bias"],
        conv_state=conv.transpose(-1, -2),
        conv_state_indices=inp["cache_indices"],
        intermediate_conv_window=win.transpose(-1, -2),
        intermediate_state_indices=inp["inter_indices"],
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        ssm_states=ssm,
        cache_indices=inp["cache_indices"],
        intermediate_states_buffer=ic,
        scale=K**-0.5,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        lower_bound=lower_bound,
        **({"num_warps": num_warps} if num_warps is not None else {}),
        cache_ring=rings is not None,
        replayssm_rawv=rings["rawv"] if rings is not None else None,
        replayssm_rawk=rings["rawk"] if rings is not None else None,
        replayssm_g=rings["g"] if rings is not None else None,
        replayssm_beta=rings["beta"] if rings is not None else None,
    )


def _run_fused(inp, B, T, H, HV, K, V, lower_bound, num_warps, rings=None):
    args = _fused_args(inp, B, T, H, HV, K, V, lower_bound, num_warps, rings)
    o = fused_kda_conv_gating_verify(**args)
    return (
        o,
        args["conv_state"].transpose(-1, -2),
        args["intermediate_conv_window"].transpose(-1, -2),
        args["intermediate_states_buffer"],
    )


def _compare_case(case, num_warps=None, use_ring=False, weight_dtype=torch.bfloat16):
    B, T, H, HV, K, V, W, has_bias, lower_bound, neg_slot, seed = case
    inp = _make_inputs(B, T, H, HV, K, V, W, has_bias, neg_slot, seed, weight_dtype)
    if use_ring:
        template = _make_ring_buffers(H, HV, K, V, slots=max(8, B + 2))
        rings_ref = {name: buf.clone() for name, buf in template.items()}
        rings_fus = {name: buf.clone() for name, buf in template.items()}
    else:
        rings_ref = rings_fus = None
    o_ref, _, win_ref, ic_ref = _run_reference(
        inp, B, T, H, HV, K, V, lower_bound, rings=rings_ref
    )
    o_fus, conv_fus, win_fus, ic_fus = _run_fused(
        inp, B, T, H, HV, K, V, lower_bound, num_warps, rings=rings_fus
    )

    idx_vals = inp["idx_vals"]
    valid_rows = [i for i, slot in enumerate(idx_vals) if slot >= 0]

    o_ref_v = o_ref.reshape(B, T, HV, V)[valid_rows]
    o_fus_v = o_fus.reshape(B, T, HV, V)[valid_rows]
    # One bf16 ulp: the fused and reference tiles reduce K in different orders.
    torch.testing.assert_close(o_fus_v, o_ref_v, rtol=2**-7, atol=1e-7)
    # conv_state is read-only in verify; the commit scatter advances it.
    assert torch.equal(inp["conv_pool"], conv_fus)
    assert torch.equal(win_ref[valid_rows], win_fus[valid_rows])
    if use_ring:
        # Full-tensor bitwise: ring values are elementwise (conv FMA chain,
        # gate, sigmoid), upstream of every tl.sum, so they are exact at any
        # num_warps; the shared garbage init makes any out-of-slot or
        # negative-slot scribble a mismatch.
        for name in ("rawv", "rawk", "g", "beta"):
            assert torch.equal(rings_ref[name], rings_fus[name]), name
    else:
        torch.testing.assert_close(
            ic_ref[valid_rows], ic_fus[valid_rows], atol=4e-3, rtol=0
        )


@pytest.mark.parametrize("case", _CASES)
def test_matches_unfused_reference(case):
    _compare_case(case, num_warps=4)


@pytest.mark.parametrize("case_index", [8, 9])
def test_glm_fp32_weights_match_unfused_reference(case_index):
    _compare_case(_CASES[case_index], weight_dtype=torch.float32)


@pytest.mark.skipif(not torch.version.hip, reason="ROCm default launch shape")
@pytest.mark.parametrize("case_index", [8, 9])
def test_glm_fp32_weights_bit_exact_on_rocm(case_index):
    # One wave keeps the reference reduction order and separately rounded
    # conv products keep LLVM from contracting them into FMAs.
    B, T, H, HV, K, V, W, bias, lower, neg_slot, seed = _CASES[case_index]
    inp = _make_inputs(B, T, H, HV, K, V, W, bias, neg_slot, seed, torch.float32)
    o_ref, _, _, ic_ref = _run_reference(inp, B, T, H, HV, K, V, lower)
    o_fus, _, _, ic_fus = _run_fused(inp, B, T, H, HV, K, V, lower, None)
    valid = [i for i, slot in enumerate(inp["idx_vals"]) if slot >= 0]
    assert torch.equal(
        o_fus.reshape(B, T, HV, V)[valid], o_ref.reshape(B, T, HV, V)[valid]
    )
    assert torch.equal(ic_fus[valid], ic_ref[valid])


def test_output_does_not_depend_on_cta_scheduling():
    """The verify output must not change with how the CTAs happen to be
    scheduled. H=1 with HV=16 shares one Q/K history across 16 V tiles."""
    if torch.version.hip or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("green contexts need CUDA SM90 or newer")
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count

    case = (1, 6, 1, 16, 128, 128, 4, False, None, False, 1)
    B, T, H, HV, K, V, W, has_bias, lower_bound, neg_slot, seed = case
    inp = _make_inputs(B, T, H, HV, K, V, W, has_bias, neg_slot, seed)
    full = _run_fused(inp, B, T, H, HV, K, V, lower_bound, num_warps=4)[0]

    streams, _ = split_device_green_ctx_by_sm_count(torch.device("cuda:0"), [8])
    # The green stream is non-blocking, so it must be told to wait for the
    # inputs produced above; synchronize() afterwards only waits on the consumer.
    streams[0].wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(streams[0]):
        squeezed = _run_fused(inp, B, T, H, HV, K, V, lower_bound, num_warps=4)[0]
    streams[0].synchronize()
    assert torch.equal(full, squeezed)


def test_layers_match_one_launch_per_layer():
    """One launch over a layer axis has to write each layer's conv windows and
    states exactly as that layer's own launch does, padded rows skipped."""
    B, T, H, HV, K, V, W, lower_bound = 3, 8, 4, 4, 128, 128, 4, -5.0
    layers = [
        _make_inputs(B, T, H, HV, K, V, W, False, True, seed, torch.float32)
        for seed in (31, 32, 33)
    ]
    one_launch_each = [
        _run_fused(inp, B, T, H, HV, K, V, lower_bound, num_warps=None)
        for inp in layers
    ]

    def stack(name, dim=0):
        return torch.stack([inp[name] for inp in layers], dim)

    win, ic = stack("win_pool"), stack("inter_ssm")
    fused_kda_conv_gating_verify_layers(
        mixed_qkv=stack("mixed", 1).transpose(0, 1),
        conv_weight=stack("w"),
        conv_state=stack("conv_pool").transpose(-1, -2),
        intermediate_conv_window=win.transpose(-1, -2),
        a=stack("a"),
        b=stack("b", 1).transpose(0, 1),
        A_log=stack("A_log"),
        dt_bias=stack("dt_bias"),
        ssm_states=stack("ssm"),
        intermediate_states_buffer=ic,
        cache_indices=layers[0]["cache_indices"],
        intermediate_state_indices=layers[0]["inter_indices"],
        scale=K**-0.5,
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        lower_bound=lower_bound,
    )
    valid = [i for i, slot in enumerate(layers[0]["idx_vals"]) if slot >= 0]
    for layer, (_, _, win_one, ic_one) in enumerate(one_launch_each):
        assert torch.equal(win[layer][valid], win_one[valid])
        assert torch.equal(ic[layer][valid], ic_one[valid])


@pytest.mark.parametrize("case", _RING_CASES)
def test_replayssm_ring_matches_unfused(case):
    _compare_case(case, num_warps=4, use_ring=True)


def _is_gfx950():
    return bool(torch.version.hip) and torch.cuda.get_device_properties(
        0
    ).gcnArchName.startswith("gfx950")


# Shapes the gfx950 FlyDSL kernel (kda_verify_gfx950_flydsl) takes: fp32 conv
# weights, safe gate, no conv bias, T in (6, 8). B 1-4 use the 32-wide V tile, larger
# batches the 64-wide one.
_GFX950_RING_CASES = [
    (1, 6, 16, 16, 128, 128, 4, False, -5.0, False, 30),
    (6, 6, 16, 16, 128, 128, 4, False, -5.0, True, 31),
    (16, 6, 16, 16, 128, 128, 4, False, -5.0, True, 32),
    (3, 8, 16, 16, 128, 128, 4, False, -5.0, False, 33),
    (9, 8, 16, 16, 128, 128, 4, False, -5.0, True, 34),
    (5, 6, 4, 8, 128, 128, 4, False, -5.0, True, 35),
    # Kimi-K3.1's TP8 shard (12 heads, 8 draft tokens) reaches the kernel when the
    # HIP kernel declines the call, e.g. with a bf16 state pool.
    (4, 8, 12, 12, 128, 128, 4, False, -5.0, True, 36),
    (32, 8, 12, 12, 128, 128, 4, False, -5.0, True, 37),
]


@pytest.mark.skipif(not _is_gfx950(), reason="gfx950 FlyDSL kernel")
@pytest.mark.parametrize("case", _GFX950_RING_CASES)
def test_gfx950_ring_matches_unfused(case):
    B, T, H, HV, K, V, W, has_bias, lower_bound, neg_slot, seed = case
    inp = _make_inputs(B, T, H, HV, K, V, W, has_bias, neg_slot, seed, torch.float32)
    assert kda_verify_gfx950_supported(
        mixed_qkv=inp["mixed"],
        conv_weight=inp["w"],
        conv_bias=None,
        conv_state=inp["conv_pool"].transpose(-1, -2),
        intermediate_conv_window=inp["win_pool"].transpose(-1, -2),
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        ssm_states=inp["ssm"],
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=True,
    )
    _compare_case(case, use_ring=True, weight_dtype=torch.float32)


@pytest.mark.skipif(not _is_gfx950(), reason="gfx950 FlyDSL kernel")
@pytest.mark.parametrize("case", _GFX950_RING_CASES)
def test_gfx950_ring_bf16_state_matches_fp32(case):
    # A bf16 pool is widened on load, so it must match the fp32 pool holding the
    # same values bit for bit.
    B, T, H, HV, K, V, W, has_bias, lower_bound, neg_slot, seed = case
    inp = _make_inputs(B, T, H, HV, K, V, W, has_bias, neg_slot, seed, torch.float32)
    inp_bf16 = dict(inp, ssm=inp["ssm"].to(torch.bfloat16))
    inp["ssm"] = inp_bf16["ssm"].float()
    assert kda_verify_gfx950_supported(
        mixed_qkv=inp["mixed"],
        conv_weight=inp["w"],
        conv_bias=None,
        conv_state=inp["conv_pool"].transpose(-1, -2),
        intermediate_conv_window=inp["win_pool"].transpose(-1, -2),
        a=inp["a"],
        b=inp["b"],
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        ssm_states=inp_bf16["ssm"],
        T=T,
        num_q_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=True,
    )
    template = _make_ring_buffers(H, HV, K, V, slots=max(8, B + 2))
    rings32 = {name: buf.clone() for name, buf in template.items()}
    rings16 = {name: buf.clone() for name, buf in template.items()}
    o32, _, win32, _ = _run_fused(
        inp, B, T, H, HV, K, V, lower_bound, None, rings=rings32
    )
    o16, _, win16, _ = _run_fused(
        inp_bf16, B, T, H, HV, K, V, lower_bound, None, rings=rings16
    )
    valid = [i for i, slot in enumerate(inp["idx_vals"]) if slot >= 0]
    assert torch.equal(o16.reshape(B, T, HV, V)[valid], o32.reshape(B, T, HV, V)[valid])
    assert torch.equal(win16, win32)
    for name in template:
        assert torch.equal(rings16[name], rings32[name]), name


def _verify_layer(inp, H, HV, K, V, lower_bound, bias=None):
    return SimpleNamespace(
        conv_weights=inp["w"],
        bias=bias,
        A_log=inp["A_log"],
        dt_bias=inp["dt_bias"],
        num_q_heads=H,
        num_k_heads=H,
        num_v_heads=HV,
        head_q_dim=K,
        head_k_dim=K,
        head_v_dim=V,
        lower_bound=lower_bound,
    )


@pytest.mark.skipif(not _is_gfx950(), reason="gfx950 FlyDSL kernel")
def test_gfx950_flydsl_gate_matches_kernel_support():
    # kda_backend lifts the gfx950 batch cap, allows a bf16 state and skips the HIP
    # kernel only when the FlyDSL kernel takes the call.
    B, T, H, HV, K, V = 16, 6, 16, 16, 128, 128
    inp = _make_inputs(B, T, H, HV, K, V, 4, True, False, 40, torch.float32)

    def gate(lower_bound=-5.0, bias=None, inter_ssm=None, replayssm_on=True):
        return KDAAttnBackend._flydsl_ring_verify_ok(
            layer=_verify_layer(inp, H, HV, K, V, lower_bound, bias),
            mixed_qkv=inp["mixed"],
            a=inp["a"],
            b=inp["b"],
            draft_token_num=T,
            conv_states=inp["conv_pool"],
            ssm_states=inp["ssm"],
            intermediate_state_cache=inter_ssm,
            intermediate_conv_window_cache=inp["win_pool"],
            replayssm_on=replayssm_on,
        )

    assert gate()
    assert not gate(lower_bound=None)
    assert not gate(bias=inp["bias"])
    assert not gate(inter_ssm=inp["inter_ssm"])
    assert not gate(replayssm_on=False)


@pytest.mark.skipif(not _is_gfx950(), reason="gfx950 FlyDSL kernel")
@pytest.mark.parametrize(
    "B, T, H, lower_bound, state_dtype, opt_in, expected",
    [
        # GLM-5.3-Flash TP4: the FlyDSL kernel takes any batch and a bf16 state.
        (64, 6, 16, -5.0, torch.float32, False, True),
        (64, 6, 16, -5.0, torch.bfloat16, False, True),
        # Kimi-K3.1 TP8 with a bf16 state, which the HIP kernel declines.
        (32, 8, 12, -5.0, torch.bfloat16, False, True),
        # Calls the FlyDSL kernel rejects keep main's dispatch, which never takes the
        # fused ring path on ROCm, with or without SGLANG_OPT_FUSED_KDA_VERIFY.
        (64, 6, 16, None, torch.float32, False, False),
        (4, 6, 16, None, torch.float32, False, False),
        (4, 6, 16, None, torch.float32, True, False),
        (4, 6, 16, None, torch.bfloat16, True, False),
    ],
)
def test_gfx950_ring_fused_dispatch(
    monkeypatch, B, T, H, lower_bound, state_dtype, opt_in, expected
):
    if opt_in:
        monkeypatch.setenv("SGLANG_OPT_FUSED_KDA_VERIFY", "1")
    else:
        monkeypatch.delenv("SGLANG_OPT_FUSED_KDA_VERIFY", raising=False)
    HV, K, V = H, 128, 128
    inp = _make_inputs(B, T, H, HV, K, V, 4, False, False, 41, torch.float32)
    inp["ssm"] = inp["ssm"].to(state_dtype)
    rings = _make_ring_buffers(H, HV, K, V, slots=B + 2)
    backend = KDAAttnBackend.__new__(KDAAttnBackend)
    backend._fused_chain_verify_fn = fused_kda_conv_gating_verify
    ok = backend._can_run_fused_chain_verify(
        layer=_verify_layer(inp, H, HV, K, V, lower_bound),
        mixed_qkv=inp["mixed"],
        a=inp["a"],
        b=inp["b"],
        draft_token_num=T,
        conv_states=inp["conv_pool"],
        ssm_states=inp["ssm"],
        intermediate_state_cache=None,
        intermediate_conv_window_cache=inp["win_pool"],
        cache_indices=inp["cache_indices"],
        intermediate_state_indices=inp["inter_indices"],
        retrieve_next_token=None,
        retrieve_next_sibling=None,
        retrieve_parent_token=None,
        replayssm_rawv=rings["rawv"],
        replayssm_rawk=rings["rawk"],
        replayssm_g=rings["g"],
        replayssm_beta=rings["beta"],
    )
    assert ok is expected


@pytest.mark.skipif(not _is_gfx950(), reason="gfx950 FlyDSL kernel")
def test_gfx950_flydsl_build_failure_falls_back_to_triton(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("simulated FlyDSL build failure")

    monkeypatch.setattr(flydsl_verify, "create_kda_verify_kernel", broken)
    monkeypatch.setattr(flydsl_verify, "_disabled", False)
    _compare_case(
        (6, 6, 16, 16, 128, 128, 4, False, -5.0, True, 42),
        use_ring=True,
        weight_dtype=torch.float32,
    )
    assert not flydsl_verify.kda_verify_gfx950_available()


def _gfx950_case(slots, seed, H=12, T=8):
    """Kimi-K3.1's TP8 KDA shard (12 heads) with the -5 gate bound and the ReplaySSM
    ring: state at slots, conv window and outputs at batch rows."""
    B = len(slots)
    inp = _make_inputs(B, T, H, H, 128, 128, 4, False, False, seed, torch.float32)
    inp["cache_indices"] = torch.tensor(slots, device=_DEVICE, dtype=torch.int32)
    inp["win_pool"].normal_()  # untouched window rows must keep their sentinel values
    rings = _make_ring_buffers(H, H, 128, 128)
    args = _fused_args(inp, B, T, H, H, 128, 128, -5.0, None, rings)
    del args["conv_bias"], args["conv_state_indices"]
    return args


def _gfx950_srt(args):
    layer = SimpleNamespace(
        bias=None,
        conv_weights=args["conv_weight"],
        **{
            key: args[key]
            for key in (
                "A_log",
                "dt_bias",
                "num_q_heads",
                "num_v_heads",
                "head_k_dim",
                "head_v_dim",
                "lower_bound",
            )
        },
    )
    return kda_chain_verify_gfx950(
        layer,
        mixed_qkv=args["mixed_qkv"],
        a=args["a"],
        b=args["b"],
        draft_token_num=args["T"],
        conv_states=args["conv_state"].transpose(-1, -2),
        conv_state_indices=args["cache_indices"],
        ssm_states=args["ssm_states"],
        intermediate_state_cache=args["intermediate_states_buffer"],
        intermediate_conv_window_cache=args["intermediate_conv_window"].transpose(
            -1, -2
        ),
        intermediate_state_indices=args["intermediate_state_indices"],
        retrieve_next_token=None,
        retrieve_next_sibling=None,
        retrieve_parent_token=None,
        ring_kwargs={
            key: args[key]
            for key in (
                "cache_ring",
                "replayssm_rawv",
                "replayssm_rawk",
                "replayssm_g",
                "replayssm_beta",
            )
        },
    )


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")
def test_gfx950_srt_verify_matches_triton_chain_verify():
    """kda_chain_verify_gfx950 as the KDA backend calls it, against the Triton chain
    verify: no slot equals its batch row, a -1 row writes nothing, and mixed_qkv
    and b are views of the TP8 [q, k, v, g | f_a | b | pad] in-projection."""
    slots = [7, -1, 4, 0, 6, 1]
    ref, new = (_gfx950_case(slots, seed=11) for _ in range(2))
    B, H, T = len(slots), new["num_q_heads"], new["T"]
    sizes = [3 * H * 128, H * 128, 128, H]
    sizes.append(-sum(sizes) % 8)  # the in-projection's rows pad to 6288 columns
    front = torch.randn(B * T, sum(sizes), device=_DEVICE, dtype=torch.bfloat16)
    mixed_qkv, _, _, b, _ = torch.split(front, sizes, dim=-1)
    new["mixed_qkv"] = mixed_qkv.copy_(new["mixed_qkv"])
    new["b"] = b.copy_(new["b"])
    o_new = _gfx950_srt(new)
    assert o_new is not None
    o_ref = fused_kda_conv_gating_verify(
        conv_bias=None, conv_state_indices=ref["cache_indices"], **ref
    )
    for name in (
        "conv_state",
        "intermediate_conv_window",
        "ssm_states",
        "replayssm_rawv",
        "replayssm_beta",
    ):
        assert torch.equal(ref[name], new[name]), name
    torch.testing.assert_close(
        new["replayssm_rawk"], ref["replayssm_rawk"], rtol=8e-3, atol=1e-5
    )
    torch.testing.assert_close(
        new["replayssm_g"], ref["replayssm_g"], rtol=1e-5, atol=1e-6
    )
    rows = (ref["cache_indices"] >= 0).repeat_interleave(T)
    torch.testing.assert_close(
        o_new[0][rows].float(), o_ref[0][rows].float(), rtol=2e-2, atol=2e-3
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
