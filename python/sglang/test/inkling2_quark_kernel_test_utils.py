"""Reference dequantizers and synthetic packed experts for Inkling-2 Quark GPU tests."""

import contextlib
import gc
from types import SimpleNamespace

import torch

from sglang.srt.layers.quantization.kvfp4_tensor import E2M1_VALUES
from sglang.srt.runtime_context import get_parallel

AWQ_NIBBLE_TO_COL = (0, 2, 4, 6, 1, 3, 5, 7)
AWQ_COL_TO_NIBBLE = tuple(AWQ_NIBBLE_TO_COL.index(c) for c in range(8))
UINT4_GROUP_SIZE = 128
MXFP4_BLOCK_SIZE = 32
TOP_K = 8


def unpack_awq_int4(packed: torch.Tensor) -> torch.Tensor:
    """int32 [..., R, C/8] -> uint8 [..., R, C] with values 0..15."""
    if packed.dtype != torch.int32:
        raise TypeError(f"expected int32 packed words, got {packed.dtype}")
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=packed.device)
    nibbles = ((packed.unsqueeze(-1) >> shifts) & 0xF).to(torch.uint8)
    nibbles = nibbles[..., list(AWQ_COL_TO_NIBBLE)]
    return nibbles.reshape(*packed.shape[:-1], packed.shape[-1] * 8)


def dequant_uint4_g128(
    qweight, scale, zero_point, group_size=UINT4_GROUP_SIZE, out_dtype=torch.float32
):
    """qweight [..., K, N/8], scale [..., K/g, N] and zero_point [..., K/g, N/8] ->
    W [..., N, K]."""
    q = unpack_awq_int4(qweight).to(torch.float32)
    zp = unpack_awq_int4(zero_point).to(torch.float32)
    s = scale.to(torch.float32)
    k, n = q.shape[-2], q.shape[-1]
    if k % group_size or s.shape[-2] != k // group_size or s.shape[-1] != n:
        raise ValueError(
            f"inconsistent shapes: q {tuple(q.shape)} scale {tuple(s.shape)} "
            f"zp {tuple(zp.shape)} group {group_size}"
        )
    grouped = q.reshape(*q.shape[:-2], k // group_size, group_size, n)
    w = (grouped - zp.unsqueeze(-2)) * s.unsqueeze(-2)
    return w.reshape(*q.shape).transpose(-1, -2).contiguous().to(out_dtype)


def unpack_fp4_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [..., K/2] -> float32 [..., K]; low nibble = even element."""
    if packed.dtype != torch.uint8:
        raise TypeError(f"expected uint8, got {packed.dtype}")
    table = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=packed.device)
    low, high = table[(packed & 0x0F).long()], table[(packed >> 4).long()]
    return torch.stack([low, high], dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )


def dequant_mxfp4(weight, scale, block_size=MXFP4_BLOCK_SIZE, out_dtype=torch.float32):
    """weight uint8 [..., N, K/2], scale uint8 (E8M0) [..., N, K/32] -> [..., N, K]."""
    value = unpack_fp4_e2m1(weight)
    k = value.shape[-1]
    if k % block_size or scale.shape[-1] != k // block_size:
        raise ValueError(
            f"inconsistent shapes: weight {tuple(weight.shape)} scale {tuple(scale.shape)}"
        )
    blocks = value.reshape(*value.shape[:-1], k // block_size, block_size)
    # torch's E8M0 decode is exact for every byte, unlike quark.utils.e8m0_to_f32
    power = scale.view(torch.float8_e8m0fnu).to(torch.float32)
    return (blocks * power.unsqueeze(-1)).reshape(value.shape).to(out_dtype)


def dequant_uint4_experts(data: dict, chunk: int = 16) -> torch.Tensor:
    """dequant_uint4_g128 in BF16 over the experts of `data`, `chunk` at a time."""
    return torch.cat(
        [
            dequant_uint4_g128(
                data["weight"][i : i + chunk],
                data["weight_scale"][i : i + chunk],
                data["weight_zero_point"][i : i + chunk],
                out_dtype=torch.bfloat16,
            )
            for i in range(0, data["weight"].shape[0], chunk)
        ]
    )


def synth_mxfp4(
    experts: int,
    n: int,
    k: int,
    seed: int = 0,
    scale_lo: int = 100,
    scale_hi: int = 140,
    device="cpu",
) -> dict:
    """Random codes and E8M0 bytes in [scale_lo, scale_hi): weight,
    weight_scale and `expected`, the dequantized BF16 weights [E, N, K]."""
    g = torch.Generator().manual_seed(seed)
    weight = torch.randint(0, 256, (experts, n, k // 2), generator=g, dtype=torch.uint8)
    scale = torch.randint(
        scale_lo, scale_hi, (experts, n, k // 32), generator=g, dtype=torch.uint8
    )
    weight, scale = weight.to(device), scale.to(device)
    return {
        "weight": weight,
        "weight_scale": scale,
        "expected": dequant_mxfp4(weight, scale, out_dtype=torch.bfloat16),
    }


def synth_uint4(
    experts: int,
    n: int,
    k: int,
    seed: int = 0,
    scale_dtype=torch.bfloat16,
    device="cpu",
) -> dict:
    """Random words, zero points and positive scales (F32 ones with a full mantissa):
    weight, weight_scale, weight_zero_point and `expected` [E, N, K] in BF16."""
    g = torch.Generator().manual_seed(seed)

    def words(*shape):
        return torch.randint(-(2**31), 2**31, shape, generator=g, dtype=torch.int32)

    groups = k // UINT4_GROUP_SIZE
    scale = torch.rand(experts, groups, n, generator=g) * 0.06 + 0.002
    if scale_dtype == torch.float32:
        scale = scale * (1.0 + torch.rand(experts, groups, n, generator=g) * 1e-3)
    data = {
        "weight": words(experts, k, n // 8).to(device),
        "weight_scale": scale.to(scale_dtype).to(device),
        "weight_zero_point": words(experts, groups, n // 8).to(device),
    }
    data["expected"] = dequant_uint4_experts(data)
    return data


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def make_routing(tokens, num_experts, top_k=TOP_K, seed=0, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    scores = torch.rand(tokens, num_experts, generator=g, device=device)
    return scores.topk(top_k, dim=1).indices.to(torch.int32)


def reference_grouped(x, expected, ids, gather_div, start=0):
    """float64 x[r // gather_div] @ W_e(r)^T for the rows r routed to the experts
    [start, start + E) of `expected` [E, N, K]; returns (y, local mask)."""
    flat = ids.flatten().long()
    local = (flat >= start) & (flat < start + expected.shape[0])
    ref = torch.zeros(
        flat.numel(), expected.shape[1], dtype=torch.float64, device=x.device
    )
    for e in torch.unique(flat[local]).tolist():
        r = (flat == e).nonzero(as_tuple=True)[0]
        ref[r] = x[r // gather_div].double() @ expected[e - start].double().t()
    return ref, local


@contextlib.contextmanager
def ep_group(ep_size=1, ep_rank=0, all_reduce=None):
    """get_parallel() of one rank of an expert-parallel group."""
    group = SimpleNamespace(
        world_size=ep_size,
        rank_in_group=ep_rank,
        all_reduce=all_reduce or (lambda tensor: tensor),
    )
    with get_parallel().override(
        moe_tp_rank=0,
        moe_tp_size=1,
        moe_ep_rank=ep_rank,
        moe_ep_size=ep_size,
        moe_ep_group=group,
    ):
        yield


def experts_slice(experts):
    return slice(
        experts.ep_rank * experts.num_local_experts,
        (experts.ep_rank + 1) * experts.num_local_experts,
    )


def build_experts(
    config, layout, num_experts, w13, w2, prefix="model.llm.layers.0.mlp.experts."
):
    """The loaded Inkling2QuarkExperts of the current ep_group() on cuda."""
    from sglang.srt.models.inkling_common import inkling2_moe_quark

    experts = inkling2_moe_quark.Inkling2QuarkExperts(
        config, num_experts, prefix, layout
    ).to("cuda")
    part = experts_slice(experts)
    for name, data in (("w13", w13), ("w2", w2)):
        for param, key in (
            ("weight", "weight"),
            ("scale", "weight_scale"),
            ("weight_zero_point", "weight_zero_point"),
        ):
            if key in data:
                getattr(experts, f"{name}_{param}").data.copy_(data[key][part])
    experts.finalize_load()
    return experts


def make_inputs(
    tokens, hidden, num_experts, seed=0, x_scale=1.0, route_scale=8.0, outliers=False
):
    """BF16 hidden states, FP32 route weights summing to route_scale and int32 ids."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, hidden, generator=g, device="cuda") * x_scale
    if outliers:
        x = x * torch.exp(torch.randn(hidden, generator=g, device="cuda"))
    weights = torch.rand(tokens, TOP_K, generator=g, device="cuda") + 0.25
    weights = route_scale * weights / weights.sum(1, keepdim=True)
    return (
        x.bfloat16().contiguous(),
        weights.contiguous(),
        make_routing(tokens, num_experts, seed=seed),
    )


def assert_no_weight_sized_allocation(run, packed_bytes, share=0.05):
    """`run()` peaks below `share` of `packed_bytes` and frees everything."""
    gc.collect()  # garbage of earlier tests must not be freed inside the window
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = run()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del result
    kept = torch.cuda.memory_allocated() - base
    assert peak < share * packed_bytes, (
        f"the peak is {peak} bytes over the start, {peak / packed_bytes:.1%} of the "
        f"{packed_bytes} packed bytes (limit {share:.0%})"
    )
    assert kept == 0, f"{kept} bytes stay allocated after the result is dropped"
