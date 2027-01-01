"""Unit tests for Ascend NPU Bole/WY snapshot-free GDN spec-verify and commit."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.ascend_gdn_bole import (
    bole_gdn_commit_state,
    bole_gdn_spec_verify,
)
from sglang.srt.mem_cache import memory_pool
from sglang.srt.mem_cache.memory_pool import MambaPool, spec_intermediate_bytes_per_req
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=15, suite="extra-a-test-npu")


def _reference_gdn_tree_fp64(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    s0: torch.Tensor,
    parents: list[int],
    l2_norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 reference GDN recurrence for linear chains or branching trees.

    Args:
        query, key: ``[B, T, HK, K]``
        value: ``[B, T, HV, V]``
        g, beta: ``[B, T, HV]``
        s0: ``[B, HV, V, K]``
        parents: length-``T`` parent index per node (``-1`` for root, ``< i`` otherwise)

    Returns:
        ``(outputs [B, T, HV, V], states [B, T, HV, V, K])`` in FP64.
    """
    bs, seq_len, hk, dim_k = key.shape
    hv, dim_v = value.shape[2], value.shape[3]
    scale = dim_k**-0.5

    qf = query.double()
    kf = key.double()
    qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + l2_norm_eps)
    kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + l2_norm_eps)
    if hv != hk:
        rep = hv // hk
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)
    vf = value.double()
    gf = g.double()
    bf = beta.double()

    outs = torch.zeros((bs, seq_len, hv, dim_v), dtype=torch.float64)
    states = torch.zeros((bs, seq_len, hv, dim_v, dim_k), dtype=torch.float64)
    s0_d = s0.double()

    for t in range(seq_len):
        p = parents[t]
        prev = s0_d if p == -1 else states[:, p]  # [B, HV, V, K]
        decay = torch.exp(gf[:, t]).view(bs, hv, 1, 1)
        prev_dec = prev * decay
        kt = kf[:, t]  # [B, HV, K]
        qt = qf[:, t]  # [B, HV, K]
        vt = vf[:, t]  # [B, HV, V]
        bt = bf[:, t].view(bs, hv, 1)

        pred_v = torch.einsum("bhvk,bhk->bhv", prev_dec, kt)
        ut = bt * (vt - pred_v)
        st = prev_dec + torch.einsum("bhv,bhk->bhvk", ut, kt)
        output_t = scale * torch.einsum("bhvk,bhk->bhv", st, qt)
        states[:, t] = st
        outs[:, t] = output_t
    return outs, states


def _parents_to_ancestor_mask(parents: list[int]) -> torch.Tensor:
    t = len(parents)
    mask = torch.zeros((t, t), dtype=torch.bool)
    for i in range(t):
        cur = i
        while cur != -1:
            mask[i, cur] = True
            cur = parents[cur]
    return mask


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = (a.double() - b.double()).pow(2).sum().sqrt()
    denom = b.double().pow(2).sum().sqrt().clamp(min=1e-12)
    return float((diff / denom).item())


def _make_gdn_inputs(
    bs: int,
    seq_len: int,
    hk: int,
    hv: int,
    dim_k: int,
    dim_v: int,
    *,
    num_slots: int = 8,
    dtype: torch.dtype = torch.bfloat16,
    state_dtype: torch.dtype = torch.float32,
    seed: int = 0,
    device: torch.device | str = "cpu",
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((bs, seq_len, hk, dim_k), generator=gen, dtype=dtype)
    k = torch.randn((bs, seq_len, hk, dim_k), generator=gen, dtype=dtype)
    v = torch.randn((bs, seq_len, hv, dim_v), generator=gen, dtype=dtype)
    # Realistic negative GDN log-decays in [-1.8, -0.02] and sigmoid beta in (0.05, 0.95).
    g = -torch.rand((bs, seq_len, hv), generator=gen, dtype=torch.float32) * 1.78 - 0.02
    beta = torch.sigmoid(
        torch.randn((bs, seq_len, hv), generator=gen, dtype=torch.float32)
    )
    ssm_states = (
        torch.randn((num_slots, hv, dim_v, dim_k), generator=gen, dtype=torch.float32)
        * 0.25
    ).to(state_dtype)
    cache_indices = torch.arange(bs, dtype=torch.int64) + 1
    return (
        q.to(device),
        k.to(device),
        v.to(device),
        g.to(device),
        beta.to(device),
        ssm_states.to(device),
        cache_indices.to(device),
    )


class TestAscendGDNBoleVerify(CustomTestCase):
    def test_linear_chain_verify_and_commit_parity(self):
        for seq_len in (4, 6, 8, 12, 16):
            bs, hk, hv, dk, dv = 3, 2, 4, 64, 64
            q, k, v, g, beta, ssm_states, cache_idx = _make_gdn_inputs(
                bs, seq_len, hk, hv, dk, dv, dtype=torch.float32, seed=10 + seq_len
            )
            s0_before = ssm_states.clone()
            u_cache = torch.zeros((4, seq_len, hv, dv), dtype=torch.float32)
            k_cache = torch.zeros((4, seq_len, hv, dk), dtype=torch.float32)
            g_cache = torch.zeros((4, seq_len, hv), dtype=torch.float32)

            out, _, _, _ = bole_gdn_spec_verify(
                q,
                k,
                v,
                g,
                beta,
                ssm_states,
                cache_idx,
                u_cache=u_cache,
                k_cache=k_cache,
                g_cache=g_cache,
            )
            # Pre-verify states must never be mutated in place.
            self.assertTrue(torch.equal(ssm_states, s0_before))

            parents = [-1] + list(range(seq_len - 1))
            ref_out, ref_states = _reference_gdn_tree_fp64(
                q, k, v, g, beta, s0_before[cache_idx], parents
            )
            self.assertLess(_rel_l2(out, ref_out), 1e-4)

            # Verify commit across diverse accepted steps + negative skip sentinel.
            steps = torch.tensor([0, seq_len // 2, seq_len - 1], dtype=torch.int32)
            ssm_pool = ssm_states.unsqueeze(0).clone()
            bole_gdn_commit_state(
                ssm_pool,
                u_cache.unsqueeze(0),
                k_cache.unsqueeze(0),
                g_cache.unsqueeze(0),
                cache_idx,
                torch.arange(bs, dtype=torch.int64),
                steps,
                use_triton=False,
            )
            for b in range(bs):
                slot = int(cache_idx[b])
                st = int(steps[b])
                self.assertLess(_rel_l2(ssm_pool[0, slot], ref_states[b, st]), 1e-4)

    def test_branching_tree_verify_and_commit_parity(self):
        # 6-node branching DDTree: 0 -> 1 -> 2 -> 4, 0 -> 3 -> 5
        # 12-node branching DDTree with multiple depths and sibling forks.
        trees = [
            [-1, 0, 1, 0, 2, 3],
            [-1, 0, 1, 0, 2, 1, 3, 4, 5, 2, 6, 7],
        ]
        for parents in trees:
            seq_len = len(parents)
            bs, hk, hv, dk, dv = 2, 2, 4, 64, 64
            q, k, v, g, beta, ssm_states, cache_idx = _make_gdn_inputs(
                bs, seq_len, hk, hv, dk, dv, dtype=torch.float32, seed=50 + seq_len
            )
            anc_mask = _parents_to_ancestor_mask(parents)
            u_cache = torch.zeros((4, seq_len, hv, dv), dtype=torch.float32)
            k_cache = torch.zeros((4, seq_len, hv, dk), dtype=torch.float32)
            g_cache = torch.zeros((4, seq_len, hv), dtype=torch.float32)

            out, _, _, _ = bole_gdn_spec_verify(
                q,
                k,
                v,
                g,
                beta,
                ssm_states,
                cache_idx,
                u_cache=u_cache,
                k_cache=k_cache,
                g_cache=g_cache,
                ancestor_mask=anc_mask,
            )
            ref_out, ref_states = _reference_gdn_tree_fp64(
                q, k, v, g, beta, ssm_states[cache_idx], parents
            )
            self.assertFalse(torch.isnan(out).any())
            self.assertLess(_rel_l2(out, ref_out), 1e-4)

            # Commit every single node in the tree and verify state parity.
            for target_node in range(seq_len):
                ssm_pool = ssm_states.unsqueeze(0).clone()
                steps = torch.full((bs,), target_node, dtype=torch.int32)
                bole_gdn_commit_state(
                    ssm_pool,
                    u_cache.unsqueeze(0),
                    k_cache.unsqueeze(0),
                    g_cache.unsqueeze(0),
                    cache_idx,
                    torch.arange(bs, dtype=torch.int64),
                    steps,
                    ancestor_mask=anc_mask,
                    use_triton=False,
                )
                for b in range(bs):
                    slot = int(cache_idx[b])
                    self.assertLess(
                        _rel_l2(ssm_pool[0, slot], ref_states[b, target_node]), 1e-4
                    )

    def test_track_checkpoint_and_negative_step_skip(self):
        bs, seq_len, hk, hv, dk, dv = 3, 6, 2, 4, 32, 32
        q, k, v, g, beta, ssm_states, cache_idx = _make_gdn_inputs(
            bs, seq_len, hk, hv, dk, dv, num_slots=12, dtype=torch.float32, seed=99
        )
        u_cache = torch.zeros((4, seq_len, hv, dv), dtype=torch.float32)
        k_cache = torch.zeros((4, seq_len, hv, dk), dtype=torch.float32)
        g_cache = torch.zeros((4, seq_len, hv), dtype=torch.float32)
        bole_gdn_spec_verify(
            q,
            k,
            v,
            g,
            beta,
            ssm_states,
            cache_idx,
            u_cache=u_cache,
            k_cache=k_cache,
            g_cache=g_cache,
        )
        parents = [-1, 0, 1, 2, 3, 4]
        _, ref_states = _reference_gdn_tree_fp64(
            q, k, v, g, beta, ssm_states[cache_idx], parents
        )

        ssm_pool = ssm_states.unsqueeze(0).clone()
        track_slots = torch.tensor([6, 7, 8], dtype=torch.int64)
        track_steps = torch.tensor([1, -1, 3], dtype=torch.int32)
        accept_steps = torch.tensor([4, 2, 5], dtype=torch.int32)
        sentinel = ssm_pool[0, 7].clone()

        # Track commit runs before in-place working commit.
        bole_gdn_commit_state(
            ssm_pool,
            u_cache.unsqueeze(0),
            k_cache.unsqueeze(0),
            g_cache.unsqueeze(0),
            cache_idx,
            torch.arange(bs, dtype=torch.int64),
            track_steps,
            dest_indices=track_slots,
            use_triton=False,
        )
        bole_gdn_commit_state(
            ssm_pool,
            u_cache.unsqueeze(0),
            k_cache.unsqueeze(0),
            g_cache.unsqueeze(0),
            cache_idx,
            torch.arange(bs, dtype=torch.int64),
            accept_steps,
            use_triton=False,
        )

        self.assertLess(_rel_l2(ssm_pool[0, 6], ref_states[0, 1]), 1e-4)
        self.assertTrue(torch.equal(ssm_pool[0, 7], sentinel))  # step=-1 untouched
        self.assertLess(_rel_l2(ssm_pool[0, 8], ref_states[2, 3]), 1e-4)
        for b in range(bs):
            self.assertLess(
                _rel_l2(
                    ssm_pool[0, int(cache_idx[b])], ref_states[b, int(accept_steps[b])]
                ),
                1e-4,
            )

    def test_memory_footprint_reduction_accounting(self):
        # Representative Qwen3.8-27B / Qwen4 GDN shape: 36 GDN layers, HV=32, V=128, K=128.
        cache_params = SimpleNamespace(
            layers=list(range(36)),
            is_kda=False,
            shape=SimpleNamespace(
                conv=[(6144, 3)],
                temporal=(32, 128, 128),
                disable_conv_window_dedup=True,
            ),
            dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
        )
        snapshot_bytes = spec_intermediate_bytes_per_req(
            cache_params,
            8,
            speculative_eagle_topk=1,
            enable_linear_lossless_verify=False,
        )
        bole_bytes = spec_intermediate_bytes_per_req(
            cache_params,
            8,
            speculative_eagle_topk=1,
            enable_linear_lossless_verify=True,
        )
        # Total (conv + SSM) scratch drops >30x; SSM scratch alone drops ~63.75x at V=K=128.
        self.assertGreater(snapshot_bytes / bole_bytes, 25.0)
        ssm_only_params = SimpleNamespace(
            layers=list(range(36)),
            is_kda=False,
            shape=SimpleNamespace(
                conv=[],
                temporal=(32, 128, 128),
                disable_conv_window_dedup=True,
            ),
            dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
        )
        ssm_snap = spec_intermediate_bytes_per_req(
            ssm_only_params,
            8,
            speculative_eagle_topk=1,
            enable_linear_lossless_verify=False,
        )
        ssm_bole = spec_intermediate_bytes_per_req(
            ssm_only_params,
            8,
            speculative_eagle_topk=1,
            enable_linear_lossless_verify=True,
        )
        self.assertGreater(ssm_snap / ssm_bole, 60.0)

    @unittest.skipUnless(is_npu(), "Requires Ascend NPU")
    def test_npu_triton_commit_and_npu_graph_replay(self):
        device = torch.device("npu")
        bs, seq_len, hk, hv, dk, dv = 4, 8, 16, 32, 128, 128
        num_layers = 2
        q, k, v, g, beta, ssm_s, cache_idx = _make_gdn_inputs(
            bs,
            seq_len,
            hk,
            hv,
            dk,
            dv,
            num_slots=12,
            dtype=torch.bfloat16,
            state_dtype=torch.float32,
            seed=777,
            device=device,
        )
        # Branching 8-node tree mask.
        parents = [-1, 0, 1, 0, 2, 3, 4, 5]
        anc_mask = _parents_to_ancestor_mask(parents).to(device)
        ref_out, ref_states = _reference_gdn_tree_fp64(
            q.cpu(),
            k.cpu(),
            v.cpu(),
            g.cpu(),
            beta.cpu(),
            ssm_s[cache_idx].cpu(),
            parents,
        )

        ssm_pool = ssm_s.unsqueeze(0).repeat(num_layers, 1, 1, 1, 1).contiguous()
        u_pool = torch.zeros(
            (num_layers, 8, seq_len, hv, dv), dtype=torch.float32, device=device
        )
        k_pool = torch.zeros(
            (num_layers, 8, seq_len, hv, dk), dtype=torch.float32, device=device
        )
        g_pool = torch.zeros(
            (num_layers, 8, seq_len, hv), dtype=torch.float32, device=device
        )

        # Run verify per layer + Triton-Ascend commit across all layers.
        for layer_idx in range(num_layers):
            out, _, _, _ = bole_gdn_spec_verify(
                q,
                k,
                v,
                g,
                beta,
                ssm_pool[layer_idx],
                cache_idx,
                u_cache=u_pool[layer_idx],
                k_cache=k_pool[layer_idx],
                g_cache=g_pool[layer_idx],
                ancestor_mask=anc_mask,
            )
            self.assertLess(_rel_l2(out.cpu(), ref_out), 2e-3)

        steps = torch.tensor([0, 3, 6, 7], dtype=torch.int32, device=device)
        src_rows = torch.arange(bs, dtype=torch.int64, device=device)
        track_slots = torch.tensor([8, 9, 10, 11], dtype=torch.int64, device=device)
        track_steps = torch.tensor([-1, 0, 2, 5], dtype=torch.int32, device=device)

        # Warmup & verify Triton-Ascend commit vs exact FP64 tree reference.
        bole_gdn_commit_state(
            ssm_pool,
            u_pool,
            k_pool,
            g_pool,
            cache_idx,
            src_rows,
            track_steps,
            dest_indices=track_slots,
            ancestor_mask=anc_mask,
            use_triton=True,
        )
        bole_gdn_commit_state(
            ssm_pool,
            u_pool,
            k_pool,
            g_pool,
            cache_idx,
            src_rows,
            steps,
            ancestor_mask=anc_mask,
            use_triton=True,
        )
        torch.npu.synchronize()

        for layer_idx in range(num_layers):
            for b in range(bs):
                slot = int(cache_idx[b].item())
                st = int(steps[b].item())
                self.assertLess(
                    _rel_l2(ssm_pool[layer_idx, slot].cpu(), ref_states[b, st]), 3e-3
                )
            self.assertLess(
                _rel_l2(ssm_pool[layer_idx, 9].cpu(), ref_states[1, 0]), 3e-3
            )
            self.assertLess(
                _rel_l2(ssm_pool[layer_idx, 10].cpu(), ref_states[2, 2]), 3e-3
            )
            self.assertLess(
                _rel_l2(ssm_pool[layer_idx, 11].cpu(), ref_states[3, 5]), 3e-3
            )

        # Verify NPUGraph capture + replay on both verify and Triton-Ascend commit.
        ssm_g = ssm_s.unsqueeze(0).clone()
        u_g = torch.zeros((1, 8, seq_len, hv, dv), dtype=torch.float32, device=device)
        k_g = torch.zeros((1, 8, seq_len, hv, dk), dtype=torch.float32, device=device)
        g_g = torch.zeros((1, 8, seq_len, hv), dtype=torch.float32, device=device)
        dest_g = torch.tensor([8, 9, 10, 11], dtype=torch.int64, device=device)

        # Warmup once before capture.
        bole_gdn_spec_verify(
            q,
            k,
            v,
            g,
            beta,
            ssm_g[0],
            cache_idx,
            u_cache=u_g[0],
            k_cache=k_g[0],
            g_cache=g_g[0],
            ancestor_mask=anc_mask,
        )
        bole_gdn_commit_state(
            ssm_g,
            u_g,
            k_g,
            g_g,
            cache_idx,
            src_rows,
            steps,
            dest_indices=dest_g,
            ancestor_mask=anc_mask,
            use_triton=True,
        )
        torch.npu.synchronize()

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            out_g, _, _, _ = bole_gdn_spec_verify(
                q,
                k,
                v,
                g,
                beta,
                ssm_g[0],
                cache_idx,
                u_cache=u_g[0],
                k_cache=k_g[0],
                g_cache=g_g[0],
                ancestor_mask=anc_mask,
            )
            bole_gdn_commit_state(
                ssm_g,
                u_g,
                k_g,
                g_g,
                cache_idx,
                src_rows,
                steps,
                dest_indices=dest_g,
                ancestor_mask=anc_mask,
                use_triton=True,
            )
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()

        self.assertLess(_rel_l2(out_g.cpu(), ref_out), 2e-3)
        for b in range(bs):
            self.assertLess(
                _rel_l2(
                    ssm_g[0, int(dest_g[b].item())].cpu(),
                    ref_states[b, int(steps[b].item())],
                ),
                3e-3,
            )


class TestAscendGDNBoleHooks(CustomTestCase):
    def setUp(self):
        super().setUp()
        from sglang.srt.hardware_backend.npu.attention import (
            ascend_gdn_backend,
            ascend_hybrid_linear_attn_backend,
        )
        from sglang.srt.layers.attention import hybrid_linear_attn_backend as hybrid
        from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
        from sglang.srt.model_executor.forward_mode import ForwardMode

        bs, self.draft_token_num, hk, hv, dk, dv = 3, 4, 2, 4, 8, 8
        draft = self.draft_token_num
        q, k, v, g, beta, temporal, self.working_slots = _make_gdn_inputs(
            bs, draft, hk, hv, dk, dv, dtype=torch.float32, seed=42
        )
        self.gdn_inputs = q, k, v, g, beta
        self.track_slots = torch.tensor([5, 6, 7])
        q_dim, k_dim, v_dim = hk * dk, hk * dk, hv * dv
        width = q_dim + k_dim + v_dim
        self.mixed_qkv = torch.cat(
            [q.flatten(2), k.flatten(2), v.flatten(2)], dim=-1
        ).view(bs * draft, width)
        self.layer = SimpleNamespace(
            layer_id=0,
            conv_weights=torch.zeros(width, 3),
            bias=None,
            num_q_heads=hk,
            num_k_heads=hk,
            num_v_heads=hv,
            head_q_dim=dk,
            head_k_dim=dk,
            head_v_dim=dv,
            q_dim=q_dim,
            k_dim=k_dim,
            v_dim=v_dim,
            A_log=torch.zeros(hv),
            dt_bias=torch.zeros(hv),
        )
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=SimpleNamespace(draft_token_num=draft, topk=1),
            input_ids=torch.zeros(bs * draft, dtype=torch.long),
            global_num_token_non_padded_cpu=bs * draft,
        )

        self.cache = MambaPool.SpeculativeState(
            conv=[torch.full((1, temporal.shape[0], draft + 2, width), -1.0)],
            temporal=temporal.unsqueeze(0),
            intermediate_ssm=None,
            intermediate_conv_window=[torch.zeros(1, bs, draft, 2, width)],
            intermediate_ssm_u=torch.zeros(1, bs, draft, hv, dv),
            intermediate_ssm_k=torch.zeros(1, bs, draft, hv, dk),
            intermediate_ssm_g=torch.zeros(1, bs, draft, hv),
        )
        # Use the real backend constructors with a single-layer CPU state pool.
        runner = Mock(device="cpu", is_draft_worker=False)
        runner.server_args.enable_mis = False
        pool = runner.req_to_token_pool.mamba_pool
        pool.mamba_cache = self.cache
        pool.get_speculative_mamba2_params_all_layers.return_value = self.cache
        pool.mamba2_layer_cache.side_effect = self.cache.at_layer_idx
        router = runner.token_to_kv_pool.layer_router
        router.part_view.side_effect = lambda part: (
            pool if part == hybrid.STATE_PART else None
        )
        router.read.return_value = SimpleNamespace(view=pool, view_layer_id=0)
        with (
            patch.object(
                hybrid,
                "get_spec",
                return_value=SimpleNamespace(speculative_eagle_topk=1),
            ),
            patch.object(
                hybrid,
                "get_memory",
                return_value=SimpleNamespace(enable_unified_memory=False),
            ),
            patch.object(hybrid, "check_cuda_graph_backend", return_value=False),
            patch.object(ascend_gdn_backend, "bound_linear_attn_backends"),
            patch.object(ascend_gdn_backend, "GDNKernelDispatcher"),
        ):
            self.gdn = ascend_gdn_backend.AscendGDNAttnBackend(runner)
            self.hybrid = (
                ascend_hybrid_linear_attn_backend.AscendHybridLinearAttnBackend(
                    Mock(needs_cpu_seq_lens=False), self.gdn, []
                )
            )
        self.gdn.graph_mode = False
        self.gdn.forward_metadata = ForwardMetadata(
            query_start_loc=torch.arange(bs + 1, dtype=torch.int32) * draft,
            mamba_cache_indices=self.working_slots,
            mamba_track_indices=self.track_slots,
        )

        def mock_conv(mixed_qkv, weights, *, conv_states, cache_indices, **kwargs):
            # Give each working slot a distinct verify-time window.
            conv_states[cache_indices, -draft:, :] = mixed_qkv.view(bs, draft, width)
            return mixed_qkv

        self.enterContext(
            patch.object(ascend_gdn_backend, "causal_conv1d", side_effect=mock_conv)
        )
        self.enterContext(
            patch.object(ascend_gdn_backend, "fused_gdn_gating", return_value=(g, beta))
        )
        self.rollback = self.enterContext(
            patch.object(ascend_hybrid_linear_attn_backend, "conv_state_rollback")
        )

    def _verify(self):
        g, beta = self.gdn_inputs[-2:]
        return self.gdn.forward_extend(self.layer, self.batch, self.mixed_qkv, g, beta)

    def test_linear_verify_and_commit_hooks(self):
        """Checkpoint and roll back each accepted prefix from the verify-time state."""
        draft = self.draft_token_num
        temporal = self.cache.temporal[0]
        initial_temporal = temporal.clone()
        conv = self.cache.conv[0]
        skipped_conv = conv[:, self.track_slots[1]].clone()
        ref_out, ref_states = _reference_gdn_tree_fp64(
            *self.gdn_inputs,
            initial_temporal[self.working_slots],
            [-1] + list(range(draft - 1)),
        )
        out = self._verify()
        self.assertLess(_rel_l2(out.view_as(ref_out), ref_out), 1e-4)
        torch.testing.assert_close(temporal, initial_temporal, rtol=0, atol=0)
        torch.testing.assert_close(
            conv[0, self.working_slots, -draft:],
            self.mixed_qkv.view(self.working_slots.numel(), draft, -1),
        )

        accept_steps = torch.tensor([3, 2, 2], dtype=torch.int32)
        track_steps = torch.tensor([1, -1, 0], dtype=torch.int32)
        active = track_steps >= 0
        verify_windows = conv[:, self.working_slots[active]].clone()

        def check_conv_before_rollback(conv_states, slots, steps, draft_token_num):
            self.assertIs(conv_states, conv)
            torch.testing.assert_close(
                conv[:, self.track_slots[active]], verify_windows, rtol=0, atol=0
            )
            torch.testing.assert_close(
                conv[:, self.track_slots[1]], skipped_conv, rtol=0, atol=0
            )

        self.rollback.side_effect = check_conv_before_rollback
        self.hybrid.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=accept_steps,
            mamba_track_indices=self.track_slots,
            mamba_steps_to_track=track_steps,
            model=None,
        )

        for row, (slot, step) in enumerate(zip(self.working_slots, accept_steps)):
            self.assertLess(_rel_l2(temporal[slot], ref_states[row, step]), 1e-4)
        for row in active.nonzero(as_tuple=True)[0]:
            actual = temporal[self.track_slots[row]]
            self.assertLess(_rel_l2(actual, ref_states[row, track_steps[row]]), 1e-4)
        skip_slot = self.track_slots[1]
        torch.testing.assert_close(
            temporal[skip_slot], initial_temporal[skip_slot], rtol=0, atol=0
        )
        torch.testing.assert_close(conv[:, skip_slot], skipped_conv, rtol=0, atol=0)

        self.assertEqual(self.rollback.call_count, 2)
        for call, slots, steps in zip(
            self.rollback.call_args_list,
            (self.working_slots, self.track_slots),
            (accept_steps, track_steps),
        ):
            _, actual_slots, actual_steps, actual_draft = call.args
            torch.testing.assert_close(actual_slots, slots)
            torch.testing.assert_close(actual_steps, steps.to(torch.int64))
            self.assertEqual(actual_draft, draft)

    def test_tree_verify_rejected_by_forward_hook(self):
        for mask, topk in ((_parents_to_ancestor_mask([-1, 0, 0, 2]), 1), (None, 2)):
            with self.subTest(tree_mask=mask is not None, topk=topk):
                self.batch.spec_info.tree_anc_mask = mask
                self.batch.spec_info.topk = topk
                with self.assertRaisesRegex(NotImplementedError, "linear draft chains"):
                    self._verify()


class TestAscendGDNBolePoolGuard(CustomTestCase):
    def test_tree_rejected_with_bole_enabled(self):
        with (
            envs.SGLANG_NPU_GDN_BOLE_VERIFY.override("1"),
            patch.object(memory_pool, "_is_npu", True),
            self.assertRaisesRegex(ValueError, "speculative_eagle_topk == 1"),
        ):
            memory_pool.check_linear_lossless_verify(
                speculative_eagle_topk=2,
                is_kda=False,
                enable_linear_replayssm_spec=False,
            )


if __name__ == "__main__":
    unittest.main()
