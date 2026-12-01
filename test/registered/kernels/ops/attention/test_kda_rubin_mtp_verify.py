"""Rubin KDA verify (lagged state) against the stock ReplaySSM verify + post-verify fold.

Both arms run the same multi-round verify sequence through the backend entry points
(`KDAAttnBackend._run_dspark_cutedsl_mtp` + `commit_kda_replayssm_after_verify` vs
`KDAAttnBackend._run_rubin_verify` + `commit_kda_rubin_after_verify`): accepted lengths
cycle over 1..8 (0..7 drafts), each batch carries CUDA-graph padded rows (slot -1), and
extra_buffer track rows snapshot a window row into track slots. Checked per round: real-row
outputs, track-slot states and conv windows, the pending counts, and that slots outside the
batch are untouched. The last round tracks every row at its last accepted row, which
materializes the lagged state and compares it with the stock arm's committed state.

Batch sizes pick each kernel variant: 12 heads x 5 rows (cluster pair), x 8 (one CTA per tile),
x 24 (two CTAs per SM).
"""

from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
    pytest.skip("Rubin KDA verify needs SM10x (tcgen05).", allow_module_level=True)

from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (  # noqa: E402
    commit_kda_replayssm_after_verify,
)
from sglang.kernels.ops.attention.linear.kda_rubin_verify import (  # noqa: E402
    commit_kda_rubin_after_verify,
    rubin_pending_caches,
)
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend  # noqa: E402

DEV = "cuda"
H, K, W, M = 12, 128, 4, 7
T, D = M + 1, H * K
S, RING = 96, 16
TRACK0 = 64  # slots [TRACK0, S) are track slots, [1, TRACK0) request slots, 0 the padding slot
ROUNDS = 4
NUM_PAD = 2


def _rel_rms(x, ref):
    return ((x.float() - ref.float()).pow(2).mean().sqrt() / ref.float().pow(2).mean().sqrt()).item()


def _replay(h, caches, slot, steps):
    """fp32 reference of the track snapshot: h [H, V, K] over pending rows 0..steps-1."""
    h = h.clone()
    for t in range(steps):
        k = caches.k_cache[0, slot, t].float().view(H, K)
        g = caches.g_cache[0, slot, t].view(H, K)
        v = caches.v_cache[0, slot, t].float().view(H, K)
        beta = caches.beta_cache[0, slot, t].float()
        h = h * g.exp()[:, None, :]
        u = beta[:, None] * (v - torch.einsum("hvk,hk->hv", h, k))
        h = h + u[:, :, None] * k[:, None, :]
    return h


def _pool(gen):
    def rn(*s, scale=1.0, dtype=torch.float32):
        return (torch.randn(*s, generator=gen, device=DEV) * scale).to(dtype)

    return SimpleNamespace(
        temporal=rn(1, S, H, K, K, scale=0.5),
        conv=rn(1, S, W - 1, 3 * D, dtype=torch.bfloat16),
        rawv=torch.zeros(1, S, H, RING, K, device=DEV, dtype=torch.bfloat16),
        rawk=torch.zeros(1, S, H, RING, K, device=DEV, dtype=torch.bfloat16),
        g=torch.zeros(1, S, H, RING, K, device=DEV, dtype=torch.float32),
        beta=torch.zeros(1, S, H, RING, device=DEV, dtype=torch.float32),
    )


def _clone(pool):
    return SimpleNamespace(**{k: v.clone() for k, v in vars(pool).items()})


def _layer(gen, B):
    def rn(*s, scale=1.0):
        return torch.randn(*s, generator=gen, device=DEV) * scale

    return SimpleNamespace(
        layer_id=0,
        num_v_heads=H,
        q_dim=D,
        k_dim=D,
        v_dim=D,
        head_q_dim=K,
        head_k_dim=K,
        head_v_dim=K,
        # nn.Parameters in the model: they require grad.
        conv_weights=rn(3 * D, W, scale=0.3).contiguous().requires_grad_(),
        A_log=rn(H, scale=0.5).requires_grad_(),
        dt_bias=rn(D, scale=0.5).requires_grad_(),
        lower_bound=-5.0,
        _k3_fused_decode_args=(None,) * 5
        + (torch.linspace(0.75, 1.25, K, device=DEV), 1e-6),
    )


def _round_inputs(gen, rows):
    def rn(*s):
        return torch.randn(*s, generator=gen, device=DEV).to(torch.bfloat16)

    return rn(rows * T, 3 * D), rn(1, rows * T, D), rn(1, rows * T, H), rn(rows * T, D)


@pytest.mark.parametrize("num_real", [3, 6, 22])
@torch.no_grad()
def test_rubin_verify_matches_stock_verify_and_fold(num_real):
    gen = torch.Generator(device=DEV).manual_seed(num_real)
    rows = num_real + NUM_PAD
    layer = _layer(gen, rows)
    stock, rubin = _pool(gen), None
    rubin = _clone(stock)
    initial = _clone(stock)
    icw = torch.zeros(1, rows, T, W - 1, 3 * D, device=DEV, dtype=torch.bfloat16)
    caches = rubin_pending_caches(rubin.rawk, rubin.rawv, rubin.g, M)
    pending = torch.zeros(S + 1, dtype=torch.int32, device=DEV)

    slots_real = (torch.randperm(TRACK0 - 1, generator=gen, device=DEV)[:num_real] + 1).to(torch.int64)
    cache_indices = torch.cat([slots_real, torch.full((NUM_PAD,), -1, device=DEV, dtype=torch.int64)])
    qsl = torch.arange(0, rows * T + 1, T, device=DEV, dtype=torch.int32)
    rubin_self = SimpleNamespace(
        rubin_caches=caches,
        rubin_pending=pending,
        rubin_num_spec=M,
        state_layer=lambda layer_id: SimpleNamespace(view_layer_id=0),
    )
    fb = SimpleNamespace(ragged_verify_layout=None, spec_info=SimpleNamespace(draft_token_num=T))
    spec_state = SimpleNamespace(
        temporal=stock.temporal,
        conv=[stock.conv],
        intermediate_conv_window=[icw],
        replayssm_rawv=stock.rawv,
        replayssm_rawk=stock.rawk,
        replayssm_g=stock.g,
        replayssm_beta=stock.beta,
    )
    track_slots = torch.arange(TRACK0, TRACK0 + num_real, device=DEV)

    for r in range(ROUNDS):
        x, a, b, gate = _round_inputs(gen, rows)
        layer._k3_onorm_gate = gate
        out_s = KDAAttnBackend._run_dspark_cutedsl_mtp(
            layer=layer,
            mixed_qkv=x,
            a=a,
            b=b,
            conv_states=stock.conv[0],
            ssm_states=stock.temporal[0],
            intermediate_state_cache=None,
            intermediate_conv_window_cache=icw[0],
            intermediate_state_indices=torch.arange(rows, device=DEV, dtype=torch.int32),
            cache_indices=cache_indices,
            query_start_loc=qsl,
            replayssm_rawv=stock.rawv[0],
            replayssm_rawk=stock.rawk[0],
            replayssm_g=stock.g[0],
            replayssm_beta=stock.beta[0],
        )
        rubin_self.forward_metadata = SimpleNamespace(
            query_start_loc=qsl,
            mamba_cache_indices=cache_indices,
            retrieve_parent_token=None,
        )
        out_r = KDAAttnBackend._run_rubin_verify(
            rubin_self, layer, fb, x, a, b, rubin.conv[0], rubin.temporal[0]
        )
        n = num_real * T
        rel = _rel_rms(out_r[:, :n], out_s[:, :n])
        print(f"N={num_real} round {r}: output rel RMS {rel:.3e}")
        assert rel < 5e-3, f"round {r}: output rel RMS {rel:.3e}"
        torch.testing.assert_close(out_r[:, :n].float(), out_s[:, :n].float(), atol=6e-2, rtol=2e-2)

        acc = (torch.arange(num_real, device=DEV) + r * num_real) % T + 1
        if r == ROUNDS - 1:
            steps = acc - 1
        else:
            pick = torch.randint(0, 8, (num_real,), generator=gen, device=DEV) % acc
            steps = torch.where(torch.arange(num_real, device=DEV) % 3 == r % 3, pick, -1)
        commit_kda_replayssm_after_verify(
            spec_state=spec_state,
            state_batch_indices=slots_real,
            accept_lens=acc,
            last_correct_step_indices=acc - 1,
            mamba_track_indices=track_slots,
            mamba_steps_to_track=steps,
            null_block_id=-1,
        )
        commit_kda_rubin_after_verify(
            temporal=rubin.temporal,
            conv=rubin.conv,
            caches=caches,
            pending=pending,
            state_batch_indices=slots_real,
            accept_lens=acc,
            mamba_track_indices=track_slots,
            mamba_steps_to_track=steps,
        )
        assert torch.equal(pending[slots_real], (acc - 1).to(torch.int32))
        assert pending[0].item() == 0
        tracked = track_slots[steps >= 0]
        if tracked.numel():
            torch.testing.assert_close(rubin.conv[0, tracked], stock.conv[0, tracked], atol=0, rtol=0)
            rel = _rel_rms(rubin.temporal[0, tracked], stock.temporal[0, tracked])
            print(f"N={num_real} round {r}: track state vs stock rel RMS {rel:.3e}")
            assert rel < 1e-2, f"round {r}: track state rel RMS {rel:.3e}"
            for i in (steps >= 0).nonzero().flatten().tolist():
                slot, dst = slots_real[i].item(), track_slots[i].item()
                ref = _replay(rubin.temporal[0, slot], caches, slot, steps[i].item())
                rel = _rel_rms(rubin.temporal[0, dst], ref)
                assert rel < 1e-5, f"round {r} row {i}: snapshot vs fp32 replay {rel:.3e}"

    # Last round tracked every row at its last accepted row: the lagged state, materialized.
    torch.testing.assert_close(rubin.conv[0, track_slots], stock.conv[0, slots_real], atol=0, rtol=0)
    rel = _rel_rms(rubin.temporal[0, track_slots], stock.temporal[0, slots_real])
    print(f"N={num_real}: materialized state vs stock rel RMS {rel:.3e}")
    assert rel < 1e-2, f"materialized state rel RMS {rel:.3e}"

    untouched = torch.ones(S, dtype=torch.bool, device=DEV)
    untouched[0] = False
    untouched[slots_real] = False
    untouched[track_slots] = False
    for name in ("temporal", "conv"):
        assert torch.equal(getattr(rubin, name)[0, untouched], getattr(initial, name)[0, untouched]), name
