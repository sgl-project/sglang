"""Snapshot-free GDP MTP verify + one-launch replay commit (SM90) against the
snapshot path it replaces (Cake verify into the scratch, gated RMSNorm, scatter
commit), both measured against a float64 recurrence of the same math."""

import types
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)

H, K, V, N, T = 10, 128, 64, 3, 4  # Mistral 5 Flash per TP4 rank, 4 draft tokens
LAYERS = 2
POOL = 16
EPS = 1e-5
BF16_ULP = 2.0**-8


def _f64_reference(q, k, v, a, b, z, a_log, dt_bias, w, state):
    """One row: q [T,H,K], k [T,N,H,K], v [T,N,H,V], a [T,H], b [T,N,H], z [T,H*V],
    state [H,V,K]. Returns the gated-norm output [T,H*V] and the state after each
    token [T,H,V,K], in float64."""
    f = torch.float64
    s = state.to(f)
    alpha = torch.exp(
        -a_log.to(f).exp()
        * torch.nn.functional.softplus(a.to(f) + dt_bias.to(f), threshold=20.0)
    )
    beta = b.to(f).sigmoid()

    def l2n(x):
        x = x.to(f)
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)

    outs, states = [], []
    for t in range(T):
        s = s * alpha[t][:, None, None]
        for j in range(N):
            kn = l2n(k[t, j])
            u = torch.einsum("hvk,hk->hv", s, kn)
            s = (
                s
                + (beta[t, j][:, None] * (v[t, j].to(f) - u))[:, :, None] * kn[:, None]
            )
        o = torch.einsum("hvk,hk->hv", s, l2n(q[t])) * K**-0.5
        zt = z[t].to(f).view(H, V)
        x = o * zt * zt.sigmoid()
        y = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS)
        outs.append((y * w.to(f).view(H, V)).reshape(-1))
        states.append(s.clone())
    return torch.stack(outs), torch.stack(states)


def _inputs(batch, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape, scale=1.0):
        return torch.randn(*shape, generator=g, device="cuda") * scale

    bf = torch.bfloat16
    return [
        dict(
            q=rnd(batch * T, H, K).to(bf),
            k=rnd(batch * T, N, H, K).to(bf),
            v=rnd(batch * T, N, H, V).to(bf),
            a=rnd(batch * T, H).to(bf),
            b=rnd(batch * T, N * H).to(bf),
            z=rnd(batch * T, H * V).to(bf),
            A_log=torch.empty(H, device="cuda")
            .uniform_(0.0, 16.0, generator=g)
            .clamp_min(1e-3)
            .log(),
            dt_bias=rnd(H, scale=0.5) - 3.0,
            w=(1.0 + rnd(H * V, scale=0.1)).to(bf),
        )
        for _ in range(LAYERS)
    ]


@unittest.skipUnless(_SM90, "the snapshot-free GDP verify kernels are SM90 only")
class TestGDPVerifyReplay(CustomTestCase):
    # Slot -1: a padding row (graph padding sits at the end, the commit skips any).
    SLOTS = [5, 2, 9, -1, 7, 3, 12]
    ACCEPT = [0, 3, 1, 0, 2, 3, 1]
    TRACK_SLOTS = [-1, 14, -1, -1, 11, -1, -1]
    TRACK_STEPS = [-1, 2, -1, -1, 0, -1, -1]

    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.attention.linear import gdp_verify_replay_sm90

        cls.k = gdp_verify_replay_sm90
        cls.k.prewarm_gdp_verify_replay()
        torch.manual_seed(0)
        cls.pool0 = torch.randn(LAYERS, POOL, H, V, K, device="cuda") * 0.1

    def _idx(self, values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    def _workspace(self, max_batch):
        nbytes = self.k.gdp_verify_replay_workspace_bytes(LAYERS, max_batch)
        storage = torch.full((nbytes // 4 + 1,), float("nan"), device="cuda")
        return self.k.gdp_verify_replay_workspace(storage, LAYERS, max_batch)

    def _replay_path(self, layers, slots, accept, track_slots, track_steps, pool):
        ws = self._workspace(max_batch=slots.numel() + 3)
        # One output buffer for every layer, as the backend uses it.
        out = torch.zeros(slots.numel() * T, H * V, device="cuda", dtype=torch.bfloat16)
        outs = []
        for l, x in enumerate(layers):
            before = pool.clone()
            outs.append(
                self.k.gdp_verify_replay(
                    ws,
                    l,
                    q=x["q"],
                    k=x["k"],
                    v=x["v"],
                    a=x["a"],
                    b=x["b"],
                    z=x["z"],
                    A_log=x["A_log"],
                    dt_bias=x["dt_bias"],
                    norm_weight=x["w"],
                    eps=EPS,
                    live_pool=pool[l],
                    slots=slots,
                    out=out,
                ).clone()
            )
            self.assertTrue(torch.equal(pool, before), "the verify wrote the pool")
        self.k.gdp_commit_replay(
            ws,
            live_pool_all=pool,
            slots=slots,
            accept=accept,
            track_slots=track_slots,
            track_steps=track_steps,
        )
        return outs

    def _snapshot_path(self, layers, slots, accept, track_slots, track_steps, pool):
        from sglang.kernels.ops.attention.fla.layernorm_gated import layernorm_fn
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            fused_mamba_state_scatter_with_mask,
        )
        from sglang.srt.layers.attention.linear.gdp_backend import (
            gdp_verify_flashinfer,
        )

        batch = slots.numel()
        scratch = torch.zeros(LAYERS, batch + 1, T, H, V, K, device="cuda")
        rows = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
        outs = []
        for l, x in enumerate(layers):
            core = gdp_verify_flashinfer(
                layer=types.SimpleNamespace(A_log=x["A_log"], dt_bias=x["dt_bias"]),
                query=x["q"],
                key=x["k"],
                value=x["v"],
                a=x["a"],
                b=x["b"],
                ssm_states=pool[l],
                cache_indices=slots,
                scratch=scratch[l],
                scratch_rows=rows,
                num_draft_tokens=T,
            )
            outs.append(
                layernorm_fn(
                    core.reshape(-1, H * V),
                    x["w"],
                    None,
                    z=x["z"],
                    eps=EPS,
                    group_size=V,
                    norm_before_gate=False,
                    is_rms_norm=True,
                    activation="swish",
                )
            )
        fused_mamba_state_scatter_with_mask(pool, scratch, slots, accept)
        fused_mamba_state_scatter_with_mask(pool, scratch, track_slots, track_steps)
        return outs

    def _case(self, slots, accept, track_slots, track_steps, seed=0):
        return (
            _inputs(len(slots), seed),
            self._idx(slots),
            self._idx(accept),
            self._idx(track_slots),
            self._idx(track_steps),
        )

    def test_matches_snapshot_path_against_float64(self):
        layers, slots, accept, track_slots, track_steps = self._case(
            self.SLOTS, self.ACCEPT, self.TRACK_SLOTS, self.TRACK_STEPS
        )
        new_pool, old_pool = self.pool0.clone(), self.pool0.clone()
        new = self._replay_path(
            layers, slots, accept, track_slots, track_steps, new_pool
        )
        old = self._snapshot_path(
            layers, slots, accept, track_slots, track_steps, old_pool
        )
        written = set()
        for l, x in enumerate(layers):
            for i, slot in enumerate(self.SLOTS):
                if slot < 0:
                    continue
                rs = slice(i * T, (i + 1) * T)
                ref_out, ref_states = _f64_reference(
                    x["q"][rs],
                    x["k"][rs],
                    x["v"][rs],
                    x["a"][rs],
                    x["b"][rs].view(T, N, H),
                    x["z"][rs],
                    x["A_log"],
                    x["dt_bias"],
                    x["w"],
                    self.pool0[l, slot],
                )
                # The output path is bf16: within twice the snapshot path's error
                # plus one bf16 ulp of the row's magnitude.
                scale = ref_out.abs().max().item()
                err_new = (new[l][rs].double() - ref_out).abs().max().item()
                err_old = (old[l][rs].double() - ref_out).abs().max().item()
                self.assertLessEqual(err_new, 2 * err_old + BF16_ULP * scale)
                # The state path is fp32 (the commit adds in fp64): within twice
                # the snapshot path's error, floor one fp32 ulp of the magnitude.
                checks = [(slot, self.ACCEPT[i])]
                if self.TRACK_STEPS[i] >= 0:
                    checks.append((self.TRACK_SLOTS[i], self.TRACK_STEPS[i]))
                for dst, step in checks:
                    ref = ref_states[step]
                    floor = 2.0**-23 * ref.abs().max().item()
                    e_new = (new_pool[l, dst].double() - ref).abs().max().item()
                    e_old = (old_pool[l, dst].double() - ref).abs().max().item()
                    self.assertLessEqual(e_new, max(2 * e_old, floor), (l, i, dst))
                    written.add(dst)
        # Nothing else in the pool moved (the padding row, other slots, slot 0).
        others = [s for s in range(POOL) if s not in written]
        self.assertTrue(torch.equal(new_pool[:, others], self.pool0[:, others]))

    def test_accept_all_and_none_without_track(self):
        batch = 5
        slots = list(range(1, batch + 1))
        for accept in ([3] * batch, [0] * batch):
            layers, s, a, ts, tst = self._case(
                slots, accept, [-1] * batch, [-1] * batch, seed=1
            )
            new_pool, old_pool = self.pool0.clone(), self.pool0.clone()
            new = self._replay_path(layers, s, a, ts, tst, new_pool)
            old = self._snapshot_path(layers, s, a, ts, tst, old_pool)
            for l in range(LAYERS):
                rel = (new[l].float() - old[l].float()).norm() / old[l].float().norm()
                self.assertLess(rel.item(), 1e-2)
                live = new_pool[l, slots] - old_pool[l, slots]
                self.assertLess((live.norm() / old_pool[l, slots].norm()).item(), 1e-5)

    def test_deterministic_and_independent_of_batch_position(self):
        slots = [4, 8, 1, 6]
        layers, s, a, ts, tst = self._case(slots, [2, 1, 3, 2], [-1] * 4, [-1] * 4)
        # The last row repeats row 0's inputs, state and acceptance.
        for x in layers:
            for name in ("q", "k", "v", "a", "b", "z"):
                x[name][3 * T :] = x[name][:T]
        pool = self.pool0.clone()
        pool[:, 6] = pool[:, 4]
        runs = []
        for _ in range(2):
            p = pool.clone()
            outs = self._replay_path(layers, s, a, ts, tst, p)
            runs.append((outs, p))
        for l in range(LAYERS):
            self.assertTrue(torch.equal(runs[0][0][l], runs[1][0][l]))
            self.assertTrue(torch.equal(runs[0][0][l][:T], runs[0][0][l][3 * T :]))
        self.assertTrue(torch.equal(runs[0][1], runs[1][1]))
        self.assertTrue(torch.equal(runs[0][1][:, 4], runs[0][1][:, 6]))

    def test_negative_accept_keeps_live_slot(self):
        # The snapshot scatter writes nothing for a negative step; a tracked row
        # still writes its track slot.
        slots_l = [5, 2, 9, 7]
        accept_l = [-1, 2, -1, 0]
        track_slots_l = [13, -1, -1, 11]
        track_steps_l = [1, -1, -1, 0]
        layers, slots, accept, track_slots, track_steps = self._case(
            slots_l, accept_l, track_slots_l, track_steps_l, seed=3
        )
        new_pool, old_pool = self.pool0.clone(), self.pool0.clone()
        self._replay_path(layers, slots, accept, track_slots, track_steps, new_pool)
        self._snapshot_path(layers, slots, accept, track_slots, track_steps, old_pool)
        self.assertTrue(torch.equal(new_pool[:, [5, 9]], self.pool0[:, [5, 9]]))
        self.assertTrue(torch.equal(old_pool[:, [5, 9]], self.pool0[:, [5, 9]]))
        for dst in (2, 7, 13, 11):
            self.assertFalse(torch.equal(new_pool[:, dst], self.pool0[:, dst]))
            rel = (new_pool[:, dst] - old_pool[:, dst]).norm() / old_pool[:, dst].norm()
            self.assertLess(rel.item(), 1e-5)

    def test_cuda_graph_replay_matches_eager(self):
        layers, slots, accept, track_slots, track_steps = self._case(
            self.SLOTS, self.ACCEPT, self.TRACK_SLOTS, self.TRACK_STEPS, seed=2
        )
        eager_pool = self.pool0.clone()
        eager = self._replay_path(
            layers, slots, accept, track_slots, track_steps, eager_pool
        )
        ws = self._workspace(max_batch=len(self.SLOTS) + 3)
        pool = self.pool0.clone()
        outs = torch.zeros(
            LAYERS, len(self.SLOTS) * T, H * V, device="cuda", dtype=torch.bfloat16
        )

        def step():
            for l, x in enumerate(layers):
                self.k.gdp_verify_replay(
                    ws,
                    l,
                    q=x["q"],
                    k=x["k"],
                    v=x["v"],
                    a=x["a"],
                    b=x["b"],
                    z=x["z"],
                    A_log=x["A_log"],
                    dt_bias=x["dt_bias"],
                    norm_weight=x["w"],
                    eps=EPS,
                    live_pool=pool[l],
                    slots=slots,
                    out=outs[l],
                )
            self.k.gdp_commit_replay(
                ws,
                live_pool_all=pool,
                slots=slots,
                accept=accept,
                track_slots=track_slots,
                track_steps=track_steps,
            )

        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        pool.copy_(self.pool0)  # capture launched nothing, but start clean
        graph.replay()
        torch.cuda.synchronize()
        real = [i for i, s in enumerate(self.SLOTS) if s >= 0]
        rows = torch.cat([torch.arange(i * T, (i + 1) * T) for i in real])
        for l in range(LAYERS):
            self.assertTrue(torch.equal(outs[l][rows], eager[l][rows]))
        self.assertTrue(torch.equal(pool, eager_pool))


if __name__ == "__main__":
    unittest.main()
