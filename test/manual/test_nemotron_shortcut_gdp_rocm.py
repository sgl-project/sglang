"""Check gfx950 GDP inference against an independent FP32 recurrence."""

from itertools import accumulate

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not (
        torch.version.hip
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx950"
    ),
    reason="requires gfx950 ROCm",
)

H, K, V = 3, 128, 64


def _reference(query, key, value, a_log, dt_bias, a, b, state, decay_floor):
    """Apply decay once, then the rank-one updates, then read the output."""

    def normalize(x):
        x = x.float()
        return x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()

    query = normalize(query) / K**0.5
    key = normalize(key)
    log_decay = -a_log.exp() * F.softplus(a.float() + dt_bias)
    if decay_floor is not None:
        log_decay = log_decay.maximum(torch.full_like(log_decay, decay_floor))
    decay = log_decay.exp()
    beta = b.float().sigmoid().reshape_as(key[..., 0])
    output = []
    for t in range(query.shape[0]):
        state = state * decay[t, :, None, None]
        for j in range(key.shape[1]):
            k = key[t, j]
            residual = value[t, j].float() - (state * k[:, None, :]).sum(-1)
            state = state + (residual * beta[t, j, :, None]).unsqueeze(-1) * k[:, None]
        output.append((state * query[t, :, None, :]).sum(-1))
    return torch.stack(output), state


def _assert_close(actual, expected):
    relative_error = (actual.float() - expected).norm() / expected.norm()
    assert relative_error.item() < 0.02


@pytest.mark.parametrize("updates", [1, 3])
def test_gdp_rocm_chunked_prefill_then_decode(updates):
    from sglang.srt.layers.attention.linear.gdp_backend import (
        _gdp_log_gates,
        _gdp_prefill_backend,
        gdp_split_conv_output,
    )
    from sglang.srt.layers.attention.linear.gdp_fla import (
        gdp_decode_fla,
        gdp_prefill_fla,
    )

    device = torch.device("cuda:0")
    assert _gdp_prefill_backend(device) == "fla"
    gen = torch.Generator(device=device).manual_seed(7)

    def randn(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device=device, dtype=dtype, generator=gen)

    a_log = randn(H, dtype=torch.float32) * 0.5
    dt_bias = randn(H, dtype=torch.float32) - 2
    decay_floor = -20.0 if updates == 3 else None
    storage = randn(10, 2, H, V, K, dtype=torch.float32) * 0.05
    pool = storage[:, 0]  # Envelope-strided live pool. The other lane must not change.
    pool[2].zero_()  # A fresh request in the first prefill.
    expected_pool = pool.clone()
    untouched_lane = storage[:, 1].clone()

    def run(lens, slots, *, decode=False):
        before = pool.clone()
        tokens = sum(lens)
        q = randn(tokens, H, K)
        k = randn(tokens, updates, H, K)
        v = randn(tokens, updates, H, V)
        a = randn(tokens, H)
        if decay_floor is not None:
            a[0].fill_(100)
        b = randn(tokens, updates * H)
        mixed = torch.cat([x.flatten(1) for x in (v, k, q)], dim=1)
        query, key, value = gdp_split_conv_output(
            mixed, num_householder=updates, num_heads=H, head_k_dim=K, head_v_dim=V
        )
        log_decay, beta = _gdp_log_gates(
            A_log=a_log,
            dt_bias=dt_bias,
            a=a,
            b=b,
            num_householder=updates,
            decay_lower_bound=decay_floor,
        )
        if decay_floor is not None:
            assert torch.all(log_decay[0] == decay_floor)
        starts = list(accumulate(lens, initial=0))
        slot_tensor = torch.tensor(slots, device=device, dtype=torch.int32)
        if decode:
            out = gdp_decode_fla(query, key, value, log_decay, beta, pool, slot_tensor)
        else:
            out = gdp_prefill_fla(
                query,
                key,
                value,
                log_decay,
                beta,
                pool,
                slot_tensor,
                torch.tensor(starts, device=device, dtype=torch.int32),
            )
        assert out.shape == (tokens, H, V)
        assert out.dtype == q.dtype
        assert pool.dtype == torch.float32
        updated = []
        for slot, s, e in zip(slots, starts[:-1], starts[1:], strict=True):
            if s == e:
                continue
            if slot < 0:
                assert torch.count_nonzero(out[s:e]).item() == 0
                continue
            ref, state = _reference(
                q[s:e],
                k[s:e],
                v[s:e],
                a_log,
                dt_bias,
                a[s:e],
                b[s:e],
                expected_pool[slot],
                decay_floor,
            )
            _assert_close(out[s:e], ref)
            _assert_close(pool[slot], state)
            expected_pool[slot] = state
            updated.append(slot)
        idle = [idx for idx in range(pool.shape[0]) if idx not in updated]
        assert torch.equal(pool[idle], before[idle])
        assert torch.equal(storage[:, 1], untouched_lane)

    run([3, 0, 67, 1, 2], [5, 6, 2, 8, -1])
    run([1, 4], [2, 5])  # Continue two requests in a different batch order.
    run([1, 1, 1, 1], [8, -1, 5, 2], decode=True)
