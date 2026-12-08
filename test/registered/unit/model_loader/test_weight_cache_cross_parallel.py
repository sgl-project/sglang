# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Phase 3 cross-parallelism weight reuse (Tier 0 / Tier 1 / Tier 3)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

import torch
from safetensors.torch import save_file
from torch import nn

from sglang.srt.weight_cache import load_diff
from sglang.srt.weight_cache.cross_parallel import (
    HostSafetensorsSliceCache,
    assemble_composite_model,
    compute_effective_shard_key,
    export_composite_manifest,
    is_tier0_compatible,
    plan_composite_assembly,
    plan_safetensors_selective_load,
    selective_safetensors_weight_iterator,
    tier0_content_digest,
)
from sglang.srt.weight_cache.daemon_loader import DaemonRegistry
from sglang.srt.weight_cache.schema import LoadSpec, SnapshotManifest
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _make_spec(
    *,
    tp_size: int = 2,
    tp_rank: int = 0,
    pp_size: int = 1,
    pp_rank: int = 0,
    dp_size: int = 1,
    ep_size: int = 2,
    moe_ep_rank: int = 0,
    moe_dp_size: int = 1,
    attn_dp_size: int = 1,
    attn_cp_size: int = 1,
    moe_dense_tp_size=None,
    enable_dp_lm_head: bool = False,
    pp_layer_partition=None,
    quant_method: str = "",
) -> LoadSpec:
    return LoadSpec(
        checkpoint_id="deepseek-v3-toy",
        model_arch="DeepseekV3ForCausalLM",
        model_class="DeepseekV3ForCausalLM",
        hf_config_hash="hf-dsv3",
        dtype="bfloat16",
        role="target",
        draft_model_idx=None,
        quant_method=quant_method,
        quant_config_hash="",
        quant_files_hash="",
        weight_files="",
        tp_size=tp_size,
        pp_size=pp_size,
        dp_size=dp_size,
        ep_size=ep_size,
        moe_dp_size=moe_dp_size,
        attn_dp_size=attn_dp_size,
        attn_cp_size=attn_cp_size,
        moe_cp_size=1,
        moe_dense_tp_size=moe_dense_tp_size,
        enable_dp_lm_head=enable_dp_lm_head,
        pp_layer_partition=pp_layer_partition,
        tp_rank=tp_rank,
        pp_rank=pp_rank,
        moe_dp_rank=0,
        moe_ep_rank=moe_ep_rank,
        ep_num_redundant_experts=0,
        enable_eplb=False,
        init_expert_location="trivial",
        expert_placement="ep0",
        moe_a2a_backend="none",
        moe_runner_backend="auto",
        fp4_gemm_runner_backend="auto",
        fp8_gemm_runner_backend="auto",
        bf16_gemm_backend="auto",
        flashinfer_cutedsl_swap_ab=None,
        enable_fp32_lm_head=False,
        device_capability="cpu",
        torch_version="2.0",
    )


class _ToyMoELayer(nn.Module):
    def __init__(
        self,
        *,
        hidden: int = 8,
        attn_out: int = 8,
        num_local_experts: int = 4,
        expert_dim: int = 32,
        reduced_per_tensor_fp8: bool = False,
    ):
        super().__init__()
        self.input_layernorm = nn.Linear(hidden, hidden, bias=False)
        self.self_attn_qkv = nn.Linear(hidden, attn_out, bias=False)
        self.router = nn.Linear(hidden, 8, bias=False)
        # Routed experts dominate layer bytes (~90%+) just like DeepSeek-V3 / Qwen3-MoE
        self.w13_weight = nn.Parameter(torch.zeros(num_local_experts, expert_dim, hidden))
        self.w2_weight = nn.Parameter(torch.zeros(num_local_experts, hidden, expert_dim))
        if reduced_per_tensor_fp8:
            self.register_buffer("w13_input_scale", torch.tensor(0.5))


class _ToyPPStageMoE(nn.Module):
    """MoE model supporting arbitrary PP stage ranges and tied/untied lm_head."""

    def __init__(
        self,
        *,
        num_layers: int,
        has_embed: bool = True,
        has_lm_head: bool = True,
        tie_lm_head: bool = False,
        hidden: int = 8,
        attn_out: int = 8,
        num_local_experts: int = 4,
        expert_dim: int = 32,
        reduced_per_tensor_fp8: bool = False,
    ):
        super().__init__()
        if has_embed:
            self.embed_tokens = nn.Embedding(16, hidden)
        self.layers = nn.ModuleList(
            [
                _ToyMoELayer(
                    hidden=hidden,
                    attn_out=attn_out,
                    num_local_experts=num_local_experts,
                    expert_dim=expert_dim,
                    reduced_per_tensor_fp8=reduced_per_tensor_fp8,
                )
                for _ in range(num_layers)
            ]
        )
        if has_lm_head:
            self.norm = nn.Linear(hidden, hidden, bias=False)
            self.lm_head = nn.Linear(hidden, 16, bias=False)
            if tie_lm_head and has_embed:
                self.lm_head.weight = self.embed_tokens.weight

    @property
    def routed_experts_weights_of_layer(self):
        return {
            i: [layer.w13_weight, layer.w2_weight]
            for i, layer in enumerate(self.layers)
        }


class TestTier0ContentShardKey(unittest.TestCase):
    def test_pure_replica_dp_scaling_matches_zero_copy_and_registry_alias(self):
        """DP=1 <-> DP=2 <-> DP=8 produce identical Tier 0 content_digest."""
        s_dp1 = _make_spec(tp_size=4, tp_rank=1, ep_size=4, moe_ep_rank=1, dp_size=1)
        s_dp4 = _make_spec(tp_size=4, tp_rank=1, ep_size=4, moe_ep_rank=1, dp_size=4)
        s_dp8 = _make_spec(tp_size=4, tp_rank=1, ep_size=4, moe_ep_rank=1, dp_size=8)

        # Strict digest differs on dp_size, but Tier 0 content_digest matches 100%!
        self.assertNotEqual(s_dp1.digest(), s_dp4.digest())
        self.assertTrue(is_tier0_compatible(s_dp1, s_dp4))
        self.assertTrue(is_tier0_compatible(s_dp1, s_dp8))
        self.assertEqual(
            s_dp1.content_digest(include_rank=False),
            s_dp4.content_digest(include_rank=False),
        )

        # DaemonRegistry Tier 0 alias lets DP=4 client hit DP=1 snapshot zero-copy
        reg = DaemonRegistry()
        man = SnapshotManifest(
            version="v0",
            spec_digest=s_dp1.digest(),
            policy_digest="pol",
            source={"kind": "vmm_fd"},
            storages={},
            load_diff=b"",
            attestation=b"",
        )
        fake_transport = object()
        reg.stage(s_dp1.digest(), man, fake_transport)
        reg.show(s_dp1.digest(include_rank=False), "v0")
        reg.register_tier0_alias(
            tier0_tag=s_dp1.content_digest(include_rank=True),
            tier0_group_tag=s_dp1.content_digest(include_rank=False),
            primary_tag=s_dp1.digest(),
            primary_group_tag=s_dp1.digest(include_rank=False),
        )
        hit = reg.find(
            s_dp4.content_digest(include_rank=True),
            s_dp4.content_digest(include_rank=False),
        )
        self.assertIs(hit, man)
        self.assertIs(reg.transport(s_dp4.content_digest(include_rank=True), "v0"), fake_transport)

    def test_cp_only_vs_attn_dp_differentiate_embed_shard(self):
        """Spec §3.1 counterexample: VocabParallelEmbedding uses attn_tp under
        attn_dp>1, whereas CP-only (attn_dp=1, attn_cp>1) uses full tp_size."""
        s_cp = _make_spec(tp_size=4, tp_rank=2, ep_size=4, moe_ep_rank=2, attn_dp_size=1, attn_cp_size=2)
        s_adp = _make_spec(tp_size=4, tp_rank=2, ep_size=4, moe_ep_rank=2, attn_dp_size=2, attn_cp_size=1)

        k_cp = compute_effective_shard_key(s_cp)
        k_adp = compute_effective_shard_key(s_adp)
        self.assertEqual(k_cp.embed_shard, (4, 2))
        self.assertEqual(k_adp.embed_shard, (2, 0))
        self.assertFalse(is_tier0_compatible(s_cp, s_adp))
        self.assertNotEqual(
            tier0_content_digest(s_cp, include_rank=False),
            tier0_content_digest(s_adp, include_rank=False),
        )

    def test_dcp_replicate_q_and_dense_mlp_flags_change_digest(self):
        s = _make_spec(tp_size=4, tp_rank=1, ep_size=4, moe_ep_rank=1, attn_dp_size=2)
        d_base = tier0_content_digest(s)
        d_dcp = tier0_content_digest(s, dcp_replicate_q_proj=True)
        d_dense = tier0_content_digest(s, enable_dense_mlp_attn_tp=True)
        self.assertNotEqual(d_base, d_dcp)
        self.assertNotEqual(d_base, d_dense)


class TestTier1CompositeManifestPPAndCrossEP(unittest.TestCase):
    def _export(self, model, spec, *, source_id, layer_offset=0, expert_rows=None):
        base = load_diff.record_construction(model)
        with mock.patch(
            "sglang.srt.weight_cache.load_diff.export_expert_map", return_value=None
        ):
            storages, _ = load_diff.export(model=model, constructed=base, spec=spec)
        comp = export_composite_manifest(
            source_id=source_id,
            model=model,
            storages=storages,
            spec=spec,
            layer_id_offset=layer_offset,
            expert_rows=expert_rows,
        )
        return comp, storages

    def test_pp1_to_pp2_and_pp2_to_pp1_achieve_100_percent_reuse(self):
        """PP=1 (4 layers) -> PP=2 (Stage 0 layers 0..1, Stage 1 layers 2..3)
        and back PP=2 -> PP=1 achieve 100% Tier 1 reuse with 0 misses and bit-exact weights."""
        m_pp1 = _ToyPPStageMoE(num_layers=4, num_local_experts=4, tie_lm_head=True)
        with torch.no_grad():
            m_pp1.embed_tokens.weight.fill_(1.5)
            m_pp1.norm.weight.fill_(2.5)
            for i, layer in enumerate(m_pp1.layers):
                layer.input_layernorm.weight.fill_(10.0 + i)
                layer.self_attn_qkv.weight.fill_(20.0 + i)
                layer.router.weight.fill_(30.0 + i)
                for e in range(4):
                    layer.w13_weight[e].fill_(100.0 * i + e + 1)
                    layer.w2_weight[e].fill_(200.0 * i + e + 1)

        s_pp1 = _make_spec(tp_size=2, tp_rank=0, pp_size=1, pp_rank=0, ep_size=2, moe_ep_rank=0)
        comp_pp1, st_pp1 = self._export(m_pp1, s_pp1, source_id="pp1_r0")
        # Verify tied lm_head -> embed_tokens metadata was captured
        lm_comp = next(c for c in comp_pp1.components if c.kind == "lm_head")
        self.assertEqual(lm_comp.tied_to, "embed_tokens.weight")

        # Split PP=1 -> PP=2 Stage 0 (layers 0,1 + embed) and Stage 1 (layers 2,3 + lm_head)
        storage_store = {"pp1_r0": st_pp1}
        s_pp2_0 = _make_spec(tp_size=2, tp_rank=0, pp_size=2, pp_rank=0, ep_size=2, moe_ep_rank=0)
        s_pp2_1 = _make_spec(tp_size=2, tp_rank=0, pp_size=2, pp_rank=1, ep_size=2, moe_ep_rank=0)

        m_stage0 = _ToyPPStageMoE(num_layers=2, has_embed=True, has_lm_head=False, num_local_experts=4)
        m_stage1 = _ToyPPStageMoE(num_layers=2, has_embed=False, has_lm_head=True, num_local_experts=4)

        plan0 = plan_composite_assembly(
            target_spec=s_pp2_0,
            target_model=m_stage0,
            available_manifests=[comp_pp1],
            target_layer_id_offset=0,
        )
        plan1 = plan_composite_assembly(
            target_spec=s_pp2_1,
            target_model=m_stage1,
            available_manifests=[comp_pp1],
            target_layer_id_offset=2,
        )
        self.assertEqual(plan0.misses, ())
        self.assertEqual(plan1.misses, ())
        self.assertAlmostEqual(plan0.reuse_ratio, 1.0)
        self.assertAlmostEqual(plan1.reuse_ratio, 1.0)

        assemble_composite_model(
            target_model=m_stage0,
            plan=plan0,
            read_storage_fn=lambda sid, sname: storage_store[sid][sname],
            layer_id_offset=0,
        )
        assemble_composite_model(
            target_model=m_stage1,
            plan=plan1,
            read_storage_fn=lambda sid, sname: storage_store[sid][sname],
            layer_id_offset=2,
        )

        self.assertTrue(torch.equal(m_stage0.embed_tokens.weight, m_pp1.embed_tokens.weight))
        self.assertTrue(torch.equal(m_stage0.layers[1].w13_weight, m_pp1.layers[1].w13_weight))
        self.assertTrue(torch.equal(m_stage1.layers[0].w13_weight, m_pp1.layers[2].w13_weight))
        self.assertTrue(torch.equal(m_stage1.layers[1].self_attn_qkv.weight, m_pp1.layers[3].self_attn_qkv.weight))
        self.assertTrue(torch.equal(m_stage1.lm_head.weight, m_pp1.lm_head.weight))

        # Merge back PP=2 (Stage 0 + Stage 1) -> PP=1 (4 layers): 100% reuse!
        c_st0, s_st0 = self._export(m_stage0, s_pp2_0, source_id="pp2_s0", layer_offset=0)
        c_st1, s_st1 = self._export(m_stage1, s_pp2_1, source_id="pp2_s1", layer_offset=2)
        storage_store["pp2_s0"] = s_st0
        storage_store["pp2_s1"] = s_st1

        m_merged = _ToyPPStageMoE(num_layers=4, num_local_experts=4)
        plan_merge = plan_composite_assembly(
            target_spec=s_pp1,
            target_model=m_merged,
            available_manifests=[c_st0, c_st1],
            target_layer_id_offset=0,
        )
        self.assertEqual(plan_merge.misses, ())
        self.assertAlmostEqual(plan_merge.reuse_ratio, 1.0)
        assemble_composite_model(
            target_model=m_merged,
            plan=plan_merge,
            read_storage_fn=lambda sid, sname: storage_store[sid][sname],
        )
        for i in range(4):
            self.assertTrue(torch.equal(m_merged.layers[i].w13_weight, m_pp1.layers[i].w13_weight))
            self.assertTrue(torch.equal(m_merged.layers[i].w2_weight, m_pp1.layers[i].w2_weight))

    def test_pd_switch_ep2_to_ep4_reuses_over_85_percent_moe_and_tier3_fills_attn(self):
        """P<->D switch (Prefill TP=2/EP=2 -> Decode TP=4/EP=4, moe_tp=1, 8 logical experts):
        100% of routed MoE experts (~90% bytes) hit Tier 1 zero-recompute even with
        non-trivial expert permutation; ONLY mismatched attn/embed/lm_head go to Tier 3."""
        # Source: 2 Prefill EP ranks, 4 local experts each -> 8 logical experts [0..7]
        src_manifests = []
        src_storages = {}
        for r in range(2):
            m = _ToyPPStageMoE(num_layers=2, attn_out=8, num_local_experts=4, expert_dim=128)
            with torch.no_grad():
                for lid, layer in enumerate(m.layers):
                    for s in range(4):
                        global_e = r * 4 + s
                        layer.w13_weight[s].fill_(float(lid * 100 + global_e + 1))
                        layer.w2_weight[s].fill_(float(lid * 1000 + global_e + 1))
            spec = _make_spec(tp_size=2, tp_rank=r, ep_size=2, moe_ep_rank=r)
            comp, st = self._export(m, spec, source_id=f"prefill_r{r}")
            src_manifests.append(comp)
            src_storages[f"prefill_r{r}"] = st

        # Target: 4 Decode EP ranks (TP=4/EP=4, attn_out=4 -> half width!), 2 local experts each
        # Use a permuted expert placement on layer 1: [7, 0, 6, 1, 5, 2, 4, 3]
        target_rows = [[0, 1, 2, 3, 4, 5, 6, 7], [7, 0, 6, 1, 5, 2, 4, 3]]
        for r in range(4):
            m_dec = _ToyPPStageMoE(num_layers=2, attn_out=4, num_local_experts=2, expert_dim=128)
            spec_dec = _make_spec(tp_size=4, tp_rank=r, ep_size=4, moe_ep_rank=r)
            plan = plan_composite_assembly(
                target_spec=spec_dec,
                target_model=m_dec,
                available_manifests=src_manifests,
                target_expert_rows=target_rows,
            )
            # Routed experts are ~90%+ of this model's bytes and 100% hit Tier 1!
            self.assertGreater(plan.reuse_ratio, 0.90)
            # Zero moe_expert misses; ONLY embed / lm_head / layer_backbone missed
            self.assertTrue(all(ms.target_kind != "moe_expert" for ms in plan.misses))

            tier3_called_with = []

            def _tier3_fill(missed_paths):
                tier3_called_with.extend(missed_paths)
                with torch.no_grad():
                    m_dec.embed_tokens.weight.fill_(77.0)
                    for layer in m_dec.layers:
                        layer.self_attn_qkv.weight.fill_(88.0)

            assemble_composite_model(
                target_model=m_dec,
                plan=plan,
                read_storage_fn=lambda sid, sname: src_storages[sid][sname],
                tier3_load_fn=_tier3_fill,
            )
            self.assertTrue(len(tier3_called_with) > 0)
            # Verify EVERY logical expert on Decode rank r matches its exact source weight!
            for lid in range(2):
                expected = target_rows[lid][r * 2 : (r + 1) * 2]
                for slot, eid in enumerate(expected):
                    self.assertTrue(
                        torch.allclose(
                            m_dec.layers[lid].w13_weight[slot],
                            torch.full((128, 8), float(lid * 100 + eid + 1)),
                        )
                    )
                    self.assertTrue(
                        torch.allclose(
                            m_dec.layers[lid].w2_weight[slot],
                            torch.full((8, 128), float(lid * 1000 + eid + 1)),
                        )
                    )

    def test_static_per_tensor_fp8_refuses_cross_ep_reuse_and_falls_back_to_tier3(self):
        """Spec §3.2 safety gate: reduced per-tensor FP8 MoE scales are bound to
        their EP group, so EP=2 -> EP=4 refuses cross-EP expert reuse."""
        m_src = _ToyPPStageMoE(
            num_layers=1, num_local_experts=4, reduced_per_tensor_fp8=True
        )
        s_src = _make_spec(tp_size=2, tp_rank=0, ep_size=2, moe_ep_rank=0, quant_method="fp8")
        comp_src, _ = self._export(m_src, s_src, source_id="fp8_ep2")
        self.assertFalse(comp_src.experts_self_contained)

        m_dst = _ToyPPStageMoE(
            num_layers=1, num_local_experts=2, reduced_per_tensor_fp8=True
        )
        s_dst = _make_spec(tp_size=4, tp_rank=0, ep_size=4, moe_ep_rank=0, quant_method="fp8")
        plan = plan_composite_assembly(
            target_spec=s_dst,
            target_model=m_dst,
            available_manifests=[comp_src],
        )
        # No moe_expert hit; bound layer missed cleanly to Tier 3!
        self.assertEqual(plan.hits, ())
        self.assertTrue(any(ms.target_kind == "moe_layer_bound" for ms in plan.misses))


class TestTier3SelectiveSafetensorsLoader(unittest.TestCase):
    def test_index_filter_skips_expert_shards_pulls_scales_and_uses_host_cache(self):
        with tempfile.TemporaryDirectory() as ckpt:
            # 1 shard for attn/embed + 3 shards holding MoE experts (should NEVER be opened!)
            save_file(
                {
                    "model.embed_tokens.weight": torch.ones(4, 4),
                    "model.layers.0.self_attn.q_proj.weight": torch.full((4, 4), 2.0),
                    "model.layers.0.self_attn.q_proj.weight_scale_inv": torch.tensor([0.25]),
                },
                os.path.join(ckpt, "shard_attn.safetensors"),
            )
            weight_map = {
                "model.embed_tokens.weight": "shard_attn.safetensors",
                "model.layers.0.self_attn.q_proj.weight": "shard_attn.safetensors",
                "model.layers.0.self_attn.q_proj.weight_scale_inv": "shard_attn.safetensors",
            }
            for idx in range(3):
                sname = f"shard_experts_{idx}.safetensors"
                k = f"model.layers.0.mlp.experts.{idx}.gate_proj.weight"
                save_file({k: torch.full((8, 8), float(idx))}, os.path.join(ckpt, sname))
                weight_map[k] = sname

            with open(os.path.join(ckpt, "model.safetensors.index.json"), "w") as f:
                json.dump({"metadata": {}, "weight_map": weight_map}, f)

            plan = plan_safetensors_selective_load(
                ckpt,
                requested_keys=("model.layers.0.self_attn.q_proj.weight", "lm_head.weight"),
                tied_key_map={"lm_head.weight": "model.embed_tokens.weight"},
            )
            # Only shard_attn.safetensors selected; all 3 MoE expert shards skipped!
            self.assertEqual(plan.skipped_shard_count, 3)
            self.assertEqual(list(plan.shard_to_keys.keys()), ["shard_attn.safetensors"])
            self.assertEqual(
                set(plan.selected_keys),
                {
                    "model.embed_tokens.weight",
                    "model.layers.0.self_attn.q_proj.weight",
                    "model.layers.0.self_attn.q_proj.weight_scale_inv",
                },
            )

            # First load opens ONLY shard_attn.safetensors and populates HostSafetensorsSliceCache
            opened_first: list[str] = []
            cache = HostSafetensorsSliceCache()
            got1 = dict(
                selective_safetensors_weight_iterator(
                    plan, host_cache=cache, on_shard_open=opened_first.append
                )
            )
            self.assertEqual(opened_first, ["shard_attn.safetensors"])
            self.assertEqual(set(got1.keys()), set(plan.selected_keys))
            self.assertTrue(torch.allclose(got1["model.layers.0.self_attn.q_proj.weight"], torch.full((4, 4), 2.0)))

            # Second switch hits HostSafetensorsSliceCache -> opens ZERO shard files!
            opened_second: list[str] = []
            got2 = dict(
                selective_safetensors_weight_iterator(
                    plan, host_cache=cache, on_shard_open=opened_second.append
                )
            )
            self.assertEqual(opened_second, [])
            self.assertEqual(set(got2.keys()), set(plan.selected_keys))


class TestCrossParallelEdgeCasesAndSafety(unittest.TestCase):
    """Regression tests for real-model storage matching, PP coverage, FP8 bounds, and Tier 3 strict checks."""

    def test_deepseek_data_slice_with_fused_shared_tail_and_qwen_data_view(self):
        """routed_experts_weights_of_layer returning x.data[:n] (DeepSeek
        fused shared expert tail) or x.data (Qwen3-MoE) matches by storage span."""

        class _DeepSeekFusedMoE(nn.Module):
            def __init__(self):
                super().__init__()
                # 4 routed experts + 1 fused shared expert tail row = 5 rows total!
                self.layers = nn.ModuleList([nn.Module()])
                self.layers[0].w13_weight = nn.Parameter(torch.zeros(5, 8, 8))

            @property
            def routed_experts_weights_of_layer(self):
                # Distinct Python tensor object (slice view), exactly like deepseek_v2.py:1053!
                return {0: [self.layers[0].w13_weight.data[:4]]}

        m = _DeepSeekFusedMoE()
        with torch.no_grad():
            for e in range(4):
                m.layers[0].w13_weight[e].fill_(float(e + 1))
            m.layers[0].w13_weight[4].fill_(999.0)  # fused shared expert tail!

        spec = _make_spec(tp_size=2, tp_rank=0, ep_size=2, moe_ep_rank=0)
        base = load_diff.record_construction(m)
        with mock.patch(
            "sglang.srt.weight_cache.load_diff.export_expert_map", return_value=None
        ):
            storages, _ = load_diff.export(model=m, constructed=base, spec=spec)
        comp = export_composite_manifest(
            source_id="ds_fused", model=m, storages=storages, spec=spec
        )
        # 4 routed moe_expert records + 1 layer_backbone holding the #shared_tail row!
        routed_comps = [c for c in comp.components if c.kind == "moe_expert"]
        bb_comps = [c for c in comp.components if c.kind == "layer_backbone"]
        self.assertEqual(len(routed_comps), 4)
        self.assertEqual(len(bb_comps), 1)
        self.assertEqual(bb_comps[0].tensors[0].global_path, "layers.0.w13_weight#shared_tail")

        # Reassemble into a target model and verify BOTH routed experts AND shared tail match!
        m_dst = _DeepSeekFusedMoE()
        plan = plan_composite_assembly(
            target_spec=spec, target_model=m_dst, available_manifests=[comp]
        )
        self.assertEqual(plan.misses, ())
        assemble_composite_model(
            target_model=m_dst,
            plan=plan,
            read_storage_fn=lambda sid, sname: storages[sname],
        )
        self.assertTrue(torch.equal(m_dst.layers[0].w13_weight, m.layers[0].w13_weight))

    def test_pp_merge_does_not_drop_final_norm_when_stage0_has_lm_head_only(self):
        """Stage 0 having lm_head without norm MUST NOT falsely satisfy
        PP=1 target requiring both lm_head and norm."""

        class _HeadOnlyStage0(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(16, 8)
                self.lm_head = nn.Linear(8, 16, bias=False)

        class _FullHeadAndNorm(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(16, 8)
                self.norm = nn.Linear(8, 8, bias=False)
                self.lm_head = nn.Linear(8, 16, bias=False)

        s0_spec = _make_spec(tp_size=2, tp_rank=0, pp_size=2, pp_rank=0, ep_size=2, moe_ep_rank=0)
        m_s0 = _HeadOnlyStage0()
        base = load_diff.record_construction(m_s0)
        with mock.patch(
            "sglang.srt.weight_cache.load_diff.export_expert_map", return_value=None
        ):
            st_s0, _ = load_diff.export(model=m_s0, constructed=base, spec=s0_spec)
        comp_s0 = export_composite_manifest(
            source_id="s0_head_only", model=m_s0, storages=st_s0, spec=s0_spec
        )

        # Target PP=1 requires BOTH lm_head AND norm -> lm_head component MUST MISS
        # because comp_s0 does not contain norm.weight!
        m_pp1 = _FullHeadAndNorm()
        pp1_spec = _make_spec(tp_size=2, tp_rank=0, pp_size=1, pp_rank=0, ep_size=2, moe_ep_rank=0)
        plan = plan_composite_assembly(
            target_spec=pp1_spec, target_model=m_pp1, available_manifests=[comp_s0]
        )
        self.assertTrue(any(ms.target_kind == "lm_head" for ms in plan.misses))
        self.assertIn("norm.weight", plan.missed_param_paths)
        self.assertLess(plan.reuse_ratio, 1.0)

    def test_fp8_bound_layer_checks_logical_expert_order_and_packing_version(self):
        """moe_layer_bound rejects same-EP-rank expert permutation
        AND rejects mismatched snapshot_version / packing_sig."""
        m = _ToyPPStageMoE(
            num_layers=1, num_local_experts=2, reduced_per_tensor_fp8=True
        )
        s = _make_spec(tp_size=2, tp_rank=0, ep_size=2, moe_ep_rank=0, quant_method="fp8")
        base = load_diff.record_construction(m)
        with mock.patch(
            "sglang.srt.weight_cache.load_diff.export_expert_map", return_value=None
        ):
            st, _ = load_diff.export(model=m, constructed=base, spec=s)
        comp = export_composite_manifest(
            source_id="fp8_v0",
            model=m,
            storages=st,
            spec=s,
            snapshot_version="v0",
            expert_rows=[[0, 1, 2, 3]],
        )
        # Same EP rank, DIFFERENT logical experts [1, 0] -> MUST MISS moe_layer_bound!
        plan_perm = plan_composite_assembly(
            target_spec=s,
            target_model=m,
            available_manifests=[comp],
            target_snapshot_version="v0",
            target_expert_rows=[[1, 0, 2, 3]],
        )
        self.assertTrue(any(ms.target_kind == "moe_layer_bound" for ms in plan_perm.misses))
        # Different snapshot_version -> 0 hits!
        plan_ver = plan_composite_assembly(
            target_spec=s,
            target_model=m,
            available_manifests=[comp],
            target_snapshot_version="v1",
            target_expert_rows=[[0, 1, 2, 3]],
        )
        self.assertEqual(plan_ver.hits, ())

    def test_tier3_packed_qkv_segment_boundary_scale2_and_tied_prefix(self):
        """qkv_proj expands to q/k/v_proj; model.layers.1 does NOT match
        model.layers.10; .weight_scale_2 is pulled; lm_head. prefix pulls tied embed;
        0 matches raises under strict=True."""
        with tempfile.TemporaryDirectory() as ckpt:
            weight_map = {
                "model.embed_tokens.weight": "s0.safetensors",
                "model.layers.1.self_attn.q_proj.weight": "s0.safetensors",
                "model.layers.1.self_attn.k_proj.weight": "s0.safetensors",
                "model.layers.1.self_attn.v_proj.weight": "s0.safetensors",
                "model.layers.1.self_attn.q_proj.weight_scale_2": "s0.safetensors",
                "model.layers.10.self_attn.q_proj.weight": "s10.safetensors",
            }
            with open(os.path.join(ckpt, "model.safetensors.index.json"), "w") as f:
                json.dump({"metadata": {}, "weight_map": weight_map}, f)

            plan = plan_safetensors_selective_load(
                ckpt,
                requested_keys=("model.layers.1.self_attn.qkv_proj.weight",),
                requested_prefixes=("lm_head.",),
                tied_key_map={"lm_head.weight": "model.embed_tokens.weight"},
            )
            self.assertEqual(
                set(plan.selected_keys),
                {
                    "model.embed_tokens.weight",
                    "model.layers.1.self_attn.q_proj.weight",
                    "model.layers.1.self_attn.k_proj.weight",
                    "model.layers.1.self_attn.v_proj.weight",
                    "model.layers.1.self_attn.q_proj.weight_scale_2",
                },
            )
            # Layer 10 shard MUST NOT be selected by layer 1!
            self.assertNotIn("s10.safetensors", plan.shard_to_keys)

            # Segment boundary test on prefix "model.layers.1" vs "model.layers.10"
            plan_l1 = plan_safetensors_selective_load(
                ckpt, requested_prefixes=("model.layers.1",)
            )
            self.assertNotIn("model.layers.10.self_attn.q_proj.weight", plan_l1.selected_keys)

            # strict=True raises when 0 keys match
            with self.assertRaises(ValueError):
                plan_safetensors_selective_load(
                    ckpt, requested_keys=("nonexistent.weight",), strict=True
                )

    def test_tier0_unix_socket_dp1_daemon_serves_dp4_client_lookup(self):
        """End-to-end Tier 0 wire test: DP=1 daemon serves DP=4 CacheDaemonLoader
        via tier0_tag/tier0_group_tag and stamps tier0_content_digest on manifest."""
        import threading
        import time

        from sglang.srt.configs.device_config import DeviceConfig
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.weight_cache.daemon import WeightCacheDaemon
        from sglang.srt.weight_cache.daemon_loader import CacheDaemonLoader
        from sglang.srt.weight_cache.transport import VMM_FD_BACKEND, VmmAllocationPool

        s_dp1 = _make_spec(tp_size=1, tp_rank=0, ep_size=1, moe_ep_rank=0, dp_size=1)
        s_dp4 = _make_spec(tp_size=1, tp_rank=0, ep_size=1, moe_ep_rank=0, dp_size=4)
        man = SnapshotManifest(
            version="v0_dp1",
            spec_digest=s_dp1.digest(),
            policy_digest=b"pol",
            source={"kind": VMM_FD_BACKEND},
            storages={},
            load_diff=b"",
            attestation=b"",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            sock_path = os.path.join(tmpdir, "daemon.sock")
            ready_path = os.path.join(tmpdir, "daemon.ready")
            d = WeightCacheDaemon.__new__(WeightCacheDaemon)
            d.gpu_id = 0
            d.tp_rank = 0
            d.socket_path = sock_path
            d.ready_path = ready_path
            d.config = {}
            d.transport_name = VMM_FD_BACKEND
            d.registry = DaemonRegistry()
            d.packings = {}
            d._packings_by_tag = {}
            d.preloaded_weights_bytes = 4096
            d._preloaded_bytes_by_tag = {s_dp1.digest(): 4096}
            d.allocation_pool = VmmAllocationPool(release_fn=lambda h: None)
            d._selector = None
            d._ingest_worker = None
            d._ingest_futures = {}
            d._reload_fn = None
            d._running = False
            d.registry.stage(s_dp1.digest(), man, object())
            d.registry.show(s_dp1.digest(include_rank=False), "v0_dp1")
            d.registry.register_tier0_alias(
                tier0_tag=s_dp1.content_digest(include_rank=True),
                tier0_group_tag=s_dp1.content_digest(include_rank=False),
                primary_tag=s_dp1.digest(),
                primary_group_tag=s_dp1.digest(include_rank=False),
            )

            th = threading.Thread(target=d.serve, daemon=True)
            th.start()
            try:
                deadline = time.monotonic() + 5.0
                while not os.path.exists(ready_path) and time.monotonic() < deadline:
                    time.sleep(0.02)
                lc = LoadConfig(
                    weight_cache_mode="client",
                    weight_cache_socket=sock_path,
                    weight_cache_transport=VMM_FD_BACKEND,
                )
                loader = CacheDaemonLoader(lc, owner=False)
                found_man = loader.lookup(
                    spec=s_dp4, device_config=DeviceConfig(device="cpu")
                )
                self.assertIsNotNone(found_man)
                self.assertEqual(found_man.version, "v0_dp1")
                self.assertEqual(
                    found_man.source.get("tier0_content_digest"),
                    s_dp4.content_digest(include_rank=True),
                )
            finally:
                d._running = False
                th.join(timeout=5.0)

    def test_post_load_mla_materialized_dcp_kv_rank_and_strict_partial_subkeys(
        self,
    ):
        """Verifies post_load_weights materializes derived w_kc/w_vc,
        ComponentMiss expert IDs & packed QKV require ALL sub-projections under
        strict=True, non-persistent buffers are excluded from misses, and DCP>1
        disables online Tier 0 aliasing."""
        from types import SimpleNamespace

        from sglang.srt.weight_cache.cross_parallel import (
            ComponentMiss,
            is_tier0_pure_replica_dp_eligible,
        )

        # 1. DCP KV rank formula: TP=4, DCP=2, tp_rank=1 -> attn_kv_shard=(2, 0),
        #    and online Tier 0 pure-replica DP aliasing is disabled when dcp_size > 1.
        s_dcp = _make_spec(tp_size=4, tp_rank=1, ep_size=4, moe_ep_rank=1)
        eff_dcp = compute_effective_shard_key(s_dcp, dcp_size=2)
        self.assertEqual(eff_dcp.attn_kv_shard, (2, 0))
        with mock.patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(dcp_size=2),
        ):
            self.assertFalse(is_tier0_pure_replica_dp_eligible(s_dcp))
        with mock.patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(dcp_size=1),
        ):
            self.assertTrue(is_tier0_pure_replica_dp_eligible(s_dcp))

        # 2. Non-persistent buffers (e.g. rotary cos_sin_cache) are excluded from misses,
        #    and assemble_composite_model invokes post_load_weights() for w_kc/w_vc!
        m_src = _ToyPPStageMoE(num_layers=1, num_local_experts=2)
        m_dst = _ToyPPStageMoE(num_layers=1, num_local_experts=2)
        m_dst.layers[0].register_buffer(
            "cos_sin_cache", torch.ones(4, 4), persistent=False
        )
        m_dst.w_kc = None
        m_dst.post_load_weights = lambda: setattr(
            m_dst, "w_kc", m_dst.layers[0].self_attn_qkv.weight.clone()
        )
        spec = _make_spec(tp_size=2, tp_rank=0, ep_size=2, moe_ep_rank=0)
        base = load_diff.record_construction(m_src)
        with mock.patch(
            "sglang.srt.weight_cache.load_diff.export_expert_map", return_value=None
        ):
            st, _ = load_diff.export(model=m_src, constructed=base, spec=spec)
        comp = export_composite_manifest(
            source_id="s", model=m_src, storages=st, spec=spec
        )
        plan = plan_composite_assembly(
            target_spec=spec, target_model=m_dst, available_manifests=[comp]
        )
        # Non-persistent cos_sin_cache MUST NOT cause a miss!
        self.assertEqual(plan.misses, ())
        res = assemble_composite_model(
            target_model=m_dst,
            plan=plan,
            read_storage_fn=lambda sid, sname: st[sname],
        )
        self.assertTrue(res["post_load_ran"])
        self.assertIsNotNone(m_dst.w_kc)

        # 3. strict=True requires ALL sub-projections for both fused QKV and moe_expert!
        with tempfile.TemporaryDirectory() as ckpt:
            weight_map = {
                "model.layers.0.self_attn.q_proj.weight": "s0.safetensors",
                # k_proj / v_proj intentionally missing -> partial QKV MUST fail!
                "model.layers.0.mlp.experts.5.gate_proj.weight": "s5.safetensors",
                # up_proj / down_proj intentionally missing -> partial expert MUST fail!
            }
            with open(os.path.join(ckpt, "model.safetensors.index.json"), "w") as f:
                json.dump({"metadata": {}, "weight_map": weight_map}, f)

            with self.assertRaises(ValueError):
                plan_safetensors_selective_load(
                    ckpt,
                    requested_keys=("model.layers.0.self_attn.qkv_proj.weight",),
                    strict=True,
                )

            partial_miss = ComponentMiss(
                target_kind="moe_expert",
                global_layer_id=0,
                logical_expert_id=5,
                param_paths=("layers.0.w13_weight", "layers.0.w2_weight"),
                nbytes=1024,
            )
            with self.assertRaises(ValueError):
                plan_safetensors_selective_load(
                    ckpt,
                    component_misses=[partial_miss],
                    strict=True,
                )

    def test_online_tier1_find_fallback_on_mismatch_and_missing_local_daemon(self):
        """Verifies CacheDaemonLoader._find() discovers peer same-node Tier 1
        CompositeManifests both when the local daemon returns 'mismatch' (e.g.
        PP=1 daemon on GPU0 serving PP=2 engine) and when no local daemon exists
        (e.g. GPU1 of PP=2 discovering GPU0's PP=1 daemon), while preserving
        strict mismatch errors when no Tier 1 match exists."""
        from types import SimpleNamespace
        from unittest import mock

        import msgspec

        from sglang.srt.weight_cache.daemon_loader import (
            CacheDaemonLoader,
            Tier1CompositeSource,
        )
        from sglang.srt.weight_cache.schema import SnapshotManifest
        from sglang.srt.weight_cache.snapshot_loader import SNAPSHOT_POLICY_DIGEST

        spec_pp1 = _make_spec(pp_size=1, pp_rank=0, tp_size=1, tp_rank=0, ep_size=1)
        spec_pp2_r0 = _make_spec(pp_size=2, pp_rank=0, tp_size=1, tp_rank=0, ep_size=1)
        spec_pp2_r1 = _make_spec(pp_size=2, pp_rank=1, tp_size=1, tp_rank=0, ep_size=1)

        def _storages_for(m):
            out = {}
            seen = set()
            for idx, (_, t) in enumerate(m.named_parameters()):
                st = t.untyped_storage()
                if st.data_ptr() in seen:
                    continue
                seen.add(st.data_ptr())
                out[f"s{idx}"] = torch.empty(0, dtype=torch.uint8).set_(
                    st, 0, (st.nbytes(),)
                )
            return out

        m_pp1 = _ToyPPStageMoE(
            num_layers=4, num_local_experts=4, hidden=8, has_embed=True, has_lm_head=True
        )
        st_pp1 = _storages_for(m_pp1)
        cm_pp1 = export_composite_manifest(
            source_id="pp1",
            model=m_pp1,
            storages=st_pp1,
            spec=spec_pp1,
        )
        snap_m = SnapshotManifest(
            version="ver-pp1",
            spec_digest=spec_pp1.digest(),
            policy_digest=SNAPSHOT_POLICY_DIGEST,
            storages={},
            load_diff=b"",
            attestation=b"",
            source={},
        )

        def _make_loader(spec):
            ldr = CacheDaemonLoader.__new__(CacheDaemonLoader)
            ldr._owner = False
            ldr._spec = spec
            ldr._tier1_sources = None
            ldr.load_config = SimpleNamespace(
                weight_cache_mode="client",
                weight_cache_transport="auto",
            )
            ldr._socket_path = lambda _dc: "/tmp/gpu_local.sock"
            return ldr

        comp_reply = {
            "status": "found",
            "tag": spec_pp1.digest(),
            "version": "ver-pp1",
            "transport": "vmm_fd",
            "device_uuid": "GPU-0000",
            "composite_manifest": msgspec.msgpack.encode(cm_pp1),
            "manifest": msgspec.msgpack.encode(snap_m),
        }

        # Case A: GPU0 local daemon returns mismatch -> discovers Tier 1 source!
        ldr0 = _make_loader(spec_pp2_r0)
        with (
            mock.patch(
                "sglang.srt.weight_cache.protocol.discover_daemon_socket_paths",
                return_value=["/tmp/gpu0.sock"],
            ),
            mock.patch.object(
                CacheDaemonLoader,
                "_ask",
                side_effect=lambda sock, req: (
                    {"status": "mismatch", "config": {}}
                    if req["type"] == "lookup"
                    else comp_reply
                ),
            ),
        ):
            res0 = ldr0._find(
                tag=spec_pp2_r0.digest(),
                group_tag="g",
                device_config=SimpleNamespace(device="cpu"),
            )
            self.assertIsNone(res0)
            self.assertIsNotNone(ldr0._tier1_sources)
            self.assertEqual(len(ldr0._tier1_sources), 1)
            self.assertIsInstance(ldr0._tier1_sources[0], Tier1CompositeSource)
            self.assertEqual(ldr0._tier1_sources[0].socket_path, "/tmp/gpu0.sock")

        # Case B: GPU1 has NO local daemon -> discovers GPU0's peer Tier 1 source!
        ldr1 = _make_loader(spec_pp2_r1)
        with (
            mock.patch(
                "sglang.srt.weight_cache.protocol.discover_daemon_socket_paths",
                return_value=["/tmp/gpu0.sock"],
            ),
            mock.patch.object(
                CacheDaemonLoader,
                "_ask",
                side_effect=lambda sock, req: (
                    None if req["type"] == "lookup" else comp_reply
                ),
            ),
        ):
            res1 = ldr1._find(
                tag=spec_pp2_r1.digest(),
                group_tag="g",
                device_config=SimpleNamespace(device="cpu"),
            )
            self.assertIsNone(res1)
            self.assertEqual(len(ldr1._tier1_sources), 1)
            self.assertEqual(ldr1._tier1_sources[0].version, "ver-pp1")

        # Case C: Mismatch with NO matching Tier 1 source -> still raises mismatch error!
        ldr_err = _make_loader(spec_pp2_r0)
        with (
            mock.patch(
                "sglang.srt.weight_cache.protocol.discover_daemon_socket_paths",
                return_value=["/tmp/gpu0.sock"],
            ),
            mock.patch.object(
                CacheDaemonLoader,
                "_ask",
                side_effect=lambda sock, req: (
                    {"status": "mismatch", "config": {"pp_size": 1}}
                    if req["type"] == "lookup"
                    else {"status": "miss"}
                ),
            ),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                ldr_err._find(
                    tag=spec_pp2_r0.digest(),
                    group_tag="g",
                    device_config=SimpleNamespace(device="cpu"),
                )
            self.assertIn("serves other weights", str(ctx.exception))

    def test_online_tier1_load_composite_cpu_e2e_and_transport_close(self):
        """Verifies SnapshotLoader._load_tier1_composite() assembles a full
        PP=2 stage directly from a PP=1 Tier1CompositeSource with 100% byte
        reuse, exact tensor parity, and guaranteed transport.close()."""
        from types import SimpleNamespace
        from unittest import mock

        import msgspec

        from sglang.srt.configs.load_config import LoadConfig, LoadFormat
        from sglang.srt.weight_cache.daemon_loader import (
            CacheDaemonLoader,
            Tier1CompositeSource,
        )
        from sglang.srt.weight_cache.schema import SnapshotManifest
        from sglang.srt.weight_cache.snapshot_loader import SNAPSHOT_POLICY_DIGEST
        from sglang.srt.weight_cache.snapshot_loader import WeightsOrigin

        torch.manual_seed(99)
        spec_pp1 = _make_spec(pp_size=1, pp_rank=0, tp_size=1, tp_rank=0, ep_size=1)
        spec_pp2_r0 = _make_spec(pp_size=2, pp_rank=0, tp_size=1, tp_rank=0, ep_size=1)

        def _storages_for(m):
            out = {}
            seen = set()
            for idx, (_, t) in enumerate(m.named_parameters()):
                st = t.untyped_storage()
                if st.data_ptr() in seen:
                    continue
                seen.add(st.data_ptr())
                out[f"s{idx}"] = torch.empty(0, dtype=torch.uint8).set_(
                    st, 0, (st.nbytes(),)
                )
            return out

        src_model = _ToyPPStageMoE(
            num_layers=4, num_local_experts=4, hidden=8, has_embed=True, has_lm_head=True
        )
        src_storages = _storages_for(src_model)
        src_cm = export_composite_manifest(
            source_id="/tmp/gpu0.sock",
            model=src_model,
            storages=src_storages,
            spec=spec_pp1,
        )
        snap_m = SnapshotManifest(
            version="ver-pp1",
            spec_digest=spec_pp1.digest(),
            policy_digest=SNAPSHOT_POLICY_DIGEST,
            storages={},
            load_diff=b"",
            attestation=b"",
            source={},
        )

        # Target PP0 holds layers 0..1 + embed_tokens (initialized to zeros!)
        tgt_model = _ToyPPStageMoE(
            num_layers=2, num_local_experts=4, hidden=8, has_embed=True, has_lm_head=False
        )
        with torch.no_grad():
            for p in tgt_model.parameters():
                p.zero_()

        closed = []

        class _FakeRoTransport:
            def fetch_raw_ro(self, *, manifest):
                return src_storages

            def close(self):
                closed.append(True)

        ldr = CacheDaemonLoader.__new__(CacheDaemonLoader)
        ldr._owner = False
        ldr._prepared_spec = spec_pp2_r0
        ldr.load_config = LoadConfig(
            load_format=LoadFormat.AUTO,
            fallback_load_format=LoadFormat.AUTO,
            weight_cache_mode="client",
            weight_cache_transport="vmm_fd",
        )
        ldr._tier1_sources = [
            Tier1CompositeSource(
                socket_path="/tmp/gpu0.sock",
                tag=spec_pp1.digest(),
                version="ver-pp1",
                transport_name="vmm_fd",
                device_uuid="GPU-0000",
                composite_manifest=msgspec.structs.replace(
                    src_cm, source_id="/tmp/gpu0.sock"
                ),
                snapshot_manifest=snap_m,
            )
        ]
        ldr.open_tier1_transport = lambda _src: _FakeRoTransport()

        model_cfg = SimpleNamespace(dtype=torch.float32, model_path="/nonexistent")
        dev_cfg = SimpleNamespace(device="cpu")

        with (
            mock.patch(
                "sglang.srt.weight_cache.snapshot_loader._get_quantization_config",
                return_value=None,
            ),
            mock.patch(
                "sglang.srt.weight_cache.snapshot_loader._initialize_model",
                return_value=tgt_model,
            ),
        ):
            assembled, origin = ldr._load_tier1_composite(
                model_config=model_cfg, device_config=dev_cfg
            )

        self.assertIs(assembled, tgt_model)
        self.assertEqual(origin, WeightsOrigin.SNAPSHOT)
        self.assertEqual(closed, [True])
        src_params = dict(src_model.named_parameters())
        for pname, pval in assembled.named_parameters():
            self.assertTrue(
                torch.equal(pval, src_params[pname]), f"mismatch on {pname}"
            )


if __name__ == "__main__":
    unittest.main()
