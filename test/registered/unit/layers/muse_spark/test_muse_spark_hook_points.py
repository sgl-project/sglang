"""Muse Spark's named forward steps must compose back into the stock forward."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm
from sglang.srt.models import muse_spark
from sglang.srt.models.muse_spark import (
    MuseSpark1xAttention,
    MuseSpark1xModel,
    MuseSpark1xMoE,
    MuseSpark1xRouter,
    MuseSparkTextForCausalLM,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")


def _attention(**overrides):
    attn = SimpleNamespace(
        q_size=4,
        kv_size=2,
        use_o_gate=True,
        _fused_qk_norm=None,
        rotary_emb=None,
        _fused_kv_store=Mock(return_value=None),
    )
    attn.__dict__.update(overrides)
    return attn


class TestAttentionSteps(CustomTestCase):
    def test_gated_attention_runs_the_three_steps_in_order(self):
        q, k, v = torch.ones(3, 4), torch.ones(3, 2), torch.ones(3, 2)
        attended = torch.arange(12.0).view(3, 4)
        gate = -torch.arange(12.0).view(3, 4)
        calls = []
        attn = SimpleNamespace(
            qk_norm_store=Mock(
                side_effect=lambda *a: calls.append("qk") or (q, k, v, gate, True)
            ),
            attend=Mock(
                side_effect=lambda *a, **kw: calls.append("attend") or attended
            ),
            o_norm_gate=Mock(side_effect=lambda o, g: calls.append("gate") or o + g),
        )
        fb = object()
        out = MuseSpark1xAttention.gated_attention(attn, "pos", "qkv", fb)
        self.assertEqual(calls, ["qk", "attend", "gate"])
        attn.qk_norm_store.assert_called_once_with("pos", "qkv", fb)
        attn.attend.assert_called_once_with(q, k, v, fb, kv_stored=True)
        torch.testing.assert_close(out, attended + gate)

        rows = torch.tensor([2])
        out = MuseSpark1xAttention.gated_attention(attn, "pos", "qkv", fb, rows)
        output, o_gate = attn.o_norm_gate.call_args.args
        torch.testing.assert_close(output, attended[rows])
        torch.testing.assert_close(o_gate, gate[rows])

    def test_qk_norm_store_splits_without_fused_norm(self):
        qkv = torch.arange(24.0).view(2, 12)
        q, k, v, o_gate, stored = MuseSpark1xAttention.qk_norm_store(
            _attention(), None, qkv, None
        )
        torch.testing.assert_close(torch.cat([q, k, v, o_gate], -1), qkv)
        self.assertFalse(stored)

        attn = _attention(use_o_gate=False)
        q, k, v, o_gate, stored = MuseSpark1xAttention.qk_norm_store(
            attn, None, qkv[:, :8], None
        )
        self.assertIsNone(o_gate)
        self.assertEqual((q.shape[-1], k.shape[-1], v.shape[-1]), (4, 2, 2))
        attn._fused_kv_store.assert_not_called()

    def test_qk_norm_store_reports_whether_the_norm_stored_kv(self):
        qkv = torch.zeros(2, 12)
        normed = (torch.ones(2, 4), torch.ones(2, 2))
        for kv_store in (None, ("k_cache", "v_cache", "loc")):
            with self.subTest(kv_store=kv_store is not None):
                attn = _attention(
                    _fused_qk_norm=Mock(return_value=normed),
                    rotary_emb=SimpleNamespace(cos_sin_cache="cos_sin"),
                    _fused_kv_store=Mock(return_value=kv_store),
                )
                fb = object()
                q, k, _, _, stored = MuseSpark1xAttention.qk_norm_store(
                    attn, "pos", qkv, fb
                )
                attn._fused_kv_store.assert_called_once_with(fb)
                attn._fused_qk_norm.assert_called_once_with(
                    qkv, "pos", "cos_sin", kv_store=kv_store
                )
                self.assertIs(q, normed[0])
                self.assertEqual(stored, kv_store is not None)

    def test_unfused_rope_rotates_after_the_split(self):
        rotary = Mock(return_value=("q_rot", "k_rot"))
        attn = _attention(rotary_emb=rotary)
        q, k, _, _, stored = MuseSpark1xAttention.qk_norm_store(
            attn, "pos", torch.zeros(1, 12), None
        )
        self.assertEqual((q, k), ("q_rot", "k_rot"))
        self.assertFalse(stored)
        attn._fused_kv_store.assert_not_called()

    def test_attend_saves_kv_only_when_not_stored(self):
        for stored in (True, False):
            attn = SimpleNamespace(attn=Mock(return_value="out"))
            fb = object()
            self.assertEqual(
                MuseSpark1xAttention.attend(attn, "q", "k", "v", fb, kv_stored=stored),
                "out",
            )
            attn.attn.assert_called_once_with(
                "q", "k", "v", fb, save_kv_cache=not stored
            )

    def test_delegating_steps(self):
        attn = SimpleNamespace(
            _fused_o_norm_gate=Mock(return_value="gated"),
            o_proj=Mock(return_value=("projected", None)),
            _fused_kv_store=Mock(return_value="kv"),
        )
        self.assertEqual(MuseSpark1xAttention.o_norm_gate(attn, "o", "g"), "gated")
        attn._fused_o_norm_gate.assert_called_once_with("o", "g")
        self.assertEqual(MuseSpark1xAttention.output_projection(attn, "x"), "projected")
        attn.o_proj.assert_called_once_with("x")
        self.assertEqual(MuseSpark1xAttention.fused_kv_store(attn, "fb"), "kv")
        attn._fused_kv_store.assert_called_once_with("fb")


class TestMoESteps(CustomTestCase):
    def test_router_keeps_its_layer(self):
        self.assertEqual(
            MuseSpark1xRouter(8, 4, torch.float32, layer_idx=5).layer_idx, 5
        )
        self.assertIsNone(MuseSpark1xRouter(8, 4, torch.float32).layer_idx)

    def test_router_input(self):
        hidden = torch.ones(2, 8, dtype=torch.bfloat16)
        given = torch.zeros(2, 8)
        moe = SimpleNamespace(
            router_in_fp32=False,
            gate=SimpleNamespace(weight=torch.empty(4, 8, dtype=torch.float32)),
        )
        self.assertEqual(
            MuseSpark1xMoE.router_input(moe, hidden, None), (False, hidden)
        )
        self.assertIs(MuseSpark1xMoE.router_input(moe, hidden, given)[1], given)
        moe.router_in_fp32 = True
        with patch.object(muse_spark, "_use_split_bf16_router", return_value=False):
            use_split2, router_input = MuseSpark1xMoE.router_input(moe, hidden, None)
        self.assertFalse(use_split2)
        self.assertEqual(router_input.dtype, torch.float32)
        with patch.object(muse_spark, "_use_split_bf16_router", return_value=True):
            self.assertEqual(
                MuseSpark1xMoE.router_input(moe, hidden, None), (True, None)
            )
            moe.gate.weight = torch.empty(4, 8, dtype=torch.bfloat16)
            self.assertFalse(MuseSpark1xMoE.router_input(moe, hidden, None)[0])

    def test_expert_input_paths(self):
        hidden = torch.ones(2, 8)
        moe = SimpleNamespace(pre_expert_proj=None, tp_size=4)
        self.assertIs(MuseSpark1xMoE.expert_input(moe, hidden, sp_active=False), hidden)

        weight = torch.empty(16, 8)
        moe.pre_expert_proj = SimpleNamespace(weight=weight)
        with (
            patch.object(muse_spark, "_is_cpu", False),
            patch.object(muse_spark, "muse_workspace", return_value="comm"),
            patch.object(muse_spark, "_gathers_projection", return_value=True),
            patch.object(muse_spark, "gemm_ag_supported", return_value=True),
            patch.object(muse_spark, "gemm_ag", return_value="gathered") as gemm_ag,
            patch.object(
                muse_spark.glue, "sliced_prefill_projection", return_value=None
            ) as sliced,
            patch.object(
                muse_spark, "bf16_gemm_dispatch", return_value="dense"
            ) as dense,
        ):
            self.assertEqual(
                MuseSpark1xMoE.expert_input(moe, hidden, sp_active=False), "gathered"
            )
            gemm_ag.assert_called_once_with("comm", hidden, weight)
            # Sequence-parallel rows never take the gathered projection.
            self.assertEqual(
                MuseSpark1xMoE.expert_input(moe, hidden, sp_active=True), "dense"
            )
            sliced.assert_called_once_with(hidden, weight)
            dense.assert_called_once_with(hidden, weight, None)
            self.assertEqual(gemm_ag.call_count, 1)

    def test_route(self):
        routing = Mock(return_value=("scores", "ids", "packed"))
        moe = SimpleNamespace(
            top_k=2,
            gate=Mock(return_value="logits"),
            _routing_op=Mock(return_value=routing),
        )
        moe.gate.forward_split2 = Mock(return_value="split_logits")
        self.assertEqual(
            MuseSpark1xMoE.route(moe, "h", "r", use_split2=False),
            ("logits", "scores", "ids", "packed"),
        )
        moe.gate.assert_called_once_with("r")
        routing.assert_called_with(None, "logits", 2, True, want_packed=True)
        self.assertEqual(
            MuseSpark1xMoE.route(moe, "h", None, use_split2=True)[0], "split_logits"
        )
        moe.gate.forward_split2.assert_called_once_with("h")
        self.assertEqual(
            MuseSpark1xMoE.route(
                moe, "h", None, use_split2=True, router_logits="given"
            )[0],
            "given",
        )
        self.assertEqual(moe.gate.call_count, 1)
        self.assertEqual(moe.gate.forward_split2.call_count, 1)


def _model(num_layers=4, captured=()):
    def layer(idx):
        return Mock(side_effect=lambda pos, s, a, fb: (s + idx, a))

    layers = [layer(i) for i in range(num_layers)]
    layers[0].self_attn_input_norm = Mock(side_effect=lambda s: s * 10)
    layers[0].input_layernorm = "ln0"
    return SimpleNamespace(
        layers=layers,
        layers_to_capture=set(captured),
        hopper_kernels=False,
        operator_dtype=torch.float16,
        residual_dtype=torch.float32,
        embed_norm=Mock(side_effect=lambda x: x + 1),
    )


def _batch(cuda_graph=False):
    mode = MagicMock()
    mode.is_cuda_graph.return_value = cuda_graph
    return SimpleNamespace(forward_mode=mode)


class TestModelSteps(CustomTestCase):
    def test_embed_and_first_norm(self):
        model = _model()
        hidden = torch.zeros(2, 4, dtype=torch.bfloat16)
        stream, attn_in = MuseSpark1xModel.embed_and_first_norm(
            model, hidden, None, apply_embed_norm=True, sp_active=False
        )
        self.assertEqual(stream.dtype, torch.float32)
        torch.testing.assert_close(stream, torch.ones(2, 4))
        torch.testing.assert_close(attn_in, torch.full((2, 4), 10.0))

        stream, _ = MuseSpark1xModel.embed_and_first_norm(
            model, hidden, None, apply_embed_norm=False, sp_active=False
        )
        torch.testing.assert_close(stream, torch.zeros(2, 4))
        self.assertEqual(model.embed_norm.call_count, 1)

        with patch.object(
            muse_spark.layernorm_sp,
            "sp_entry_scatter",
            side_effect=lambda x: x[:1],
        ) as scatter:
            stream, attn_in = MuseSpark1xModel.embed_and_first_norm(
                model, hidden, None, apply_embed_norm=False, sp_active=True
            )
        scatter.assert_called_once()
        self.assertEqual((stream.shape[0], attn_in.shape[0]), (1, 1))

    def test_embed_and_first_norm_hopper_norms_the_embedding(self):
        model = _model()
        model.hopper_kernels = True
        hidden = torch.zeros(2, 4)
        with patch.object(
            muse_spark, "_pre_expert_rms_norm", return_value=torch.ones(2, 4)
        ) as norm:
            _, attn_in = MuseSpark1xModel.embed_and_first_norm(
                model, hidden, None, apply_embed_norm=False, sp_active=False
            )
        norm.assert_called_once_with("ln0", hidden)
        self.assertEqual(attn_in.dtype, torch.float16)

    def test_run_layers_runs_a_range_and_captures_in_order(self):
        model = _model(captured=(0, 1, 3))
        stream = torch.zeros(2, 4)
        out, attn_in, aux = MuseSpark1xModel.run_layers(
            model, "pos", stream, "a", _batch(), start=1, stop=4
        )
        torch.testing.assert_close(out, torch.full((2, 4), 6.0))
        self.assertEqual(attn_in, "a")
        self.assertEqual([t[0, 0].item() for t in aux], [1.0, 6.0])
        self.assertTrue(all(t.dtype == torch.float16 for t in aux))
        model.layers[0].assert_not_called()

    def test_run_layers_keeps_residual_dtype_for_hopper_graphs(self):
        model = _model(captured=(0,))
        model.hopper_kernels = True
        _, _, aux = MuseSpark1xModel.run_layers(
            model, "pos", torch.zeros(1, 4), "a", _batch(cuda_graph=True), stop=1
        )
        self.assertEqual(aux[0].dtype, torch.float32)

    def test_pack_taps(self):
        model = _model()
        taps = [torch.zeros(1, 4), torch.ones(1, 4)]
        with patch.object(muse_spark, "_pack_taps_supported", return_value=False):
            packed = MuseSpark1xModel.pack_taps(model, taps)
        self.assertEqual([t.dtype for t in packed], [torch.float16] * 2)
        with (
            patch.object(muse_spark, "_pack_taps_supported", return_value=True),
            patch.object(muse_spark, "_pack_taps", return_value="packed") as pack,
        ):
            self.assertEqual(MuseSpark1xModel.pack_taps(model, taps), "packed")
        pack.assert_called_once_with(taps)

    def test_forward_runs_every_layer_through_the_steps(self):
        model = _model(captured=(2,))
        model.embed_tokens = Mock(return_value=torch.zeros(2, 4))
        model.embed_and_first_norm = Mock(return_value=("stream", "attn_in"))
        model.run_layers = Mock(return_value=(torch.ones(2, 4), "next", ["tap"]))
        model.norm = Mock(side_effect=lambda x: x * 2)
        model.pack_taps = Mock(return_value="packed")
        fb = _batch()
        forward = MagicMock()
        with (
            patch.object(muse_spark.layernorm_sp, "runs_sp", return_value=False),
            patch.object(muse_spark, "get_forward", return_value=forward),
        ):
            hidden, taps = MuseSpark1xModel.forward(model, "ids", "pos", fb)
        forward.set.assert_called_once_with("sp_active", False)
        model.embed_and_first_norm.assert_called_once()
        self.assertEqual(
            model.embed_and_first_norm.call_args.kwargs,
            {"apply_embed_norm": True, "sp_active": False},
        )
        model.run_layers.assert_called_once_with("pos", "stream", "attn_in", fb, stop=4)
        torch.testing.assert_close(hidden, torch.full((2, 4), 2.0, dtype=torch.float16))
        self.assertEqual(taps, "packed")
        model.pack_taps.assert_called_once_with(["tap"])


class TestPublicDelegates(CustomTestCase):
    def test_exit_gather_taps(self):
        with patch.object(
            muse_spark.layernorm_sp, "sp_exit_gather", return_value="gathered"
        ) as gather:
            self.assertEqual(
                MuseSparkTextForCausalLM.exit_gather_taps(None, "taps", num_tokens=7),
                "gathered",
            )
        gather.assert_called_once_with("taps", num_tokens=7)

    def test_effective_weight(self):
        norm = MuseSpark1xRMSNorm(4, eps=1e-6, zero_centered_gamma=True)
        with torch.no_grad():
            norm.weight.normal_()
        torch.testing.assert_close(
            norm.effective_weight(), norm._get_effective_weight()
        )
        self.assertIsNone(MuseSpark1xRMSNorm(4, has_weight=False).effective_weight())

    def test_expert_delegates(self):
        from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import (
            MuseSpark1xBf16Experts,
        )
        from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
            MuseSpark1xFp4Experts,
        )

        kwargs = dict(num_tokens=3, post_expert_norm="norm", out_dtype=torch.bfloat16)
        fp4 = SimpleNamespace(
            _pre_norm_weight=Mock(return_value="w"),
            _finalize_deferred_output=Mock(return_value="out"),
        )
        self.assertEqual(MuseSpark1xFp4Experts.pre_norm_weight(fp4, "ln"), "w")
        fp4._pre_norm_weight.assert_called_once_with("ln")
        self.assertEqual(
            MuseSpark1xFp4Experts.finalize_deferred_output(
                fp4, "d", ar_workspace="ws", **kwargs
            ),
            "out",
        )
        fp4._finalize_deferred_output.assert_called_once_with(
            "d", ar_workspace="ws", **kwargs
        )
        bf16 = SimpleNamespace(_finalize_deferred_output=Mock(return_value="out"))
        self.assertEqual(
            MuseSpark1xBf16Experts.finalize_deferred_output(bf16, "d", **kwargs), "out"
        )
        bf16._finalize_deferred_output.assert_called_once_with("d", **kwargs)


class TestTpGates(CustomTestCase):
    def gathers(self, tp, capability, sliced=False):
        with (
            patch.object(
                muse_spark.torch.cuda, "get_device_capability", return_value=capability
            ),
            patch.object(muse_spark.glue, "sliced_projection_gpu", return_value=sliced),
        ):
            return muse_spark._gathers_projection(tp)

    def test_gathers_projection(self):
        # GB300: TP4 / TP8 / TP16.
        for tp, expected in ((1, False), (2, False), (4, True), (8, True), (16, True)):
            self.assertEqual(self.gathers(tp, (10, 3), sliced=True), expected)
        # B200: TP8 only.
        self.assertTrue(self.gathers(8, (10, 0)))
        for tp in (2, 4, 16):
            self.assertFalse(self.gathers(tp, (10, 0)))
        # Hopper with its kernels: TP4 / TP8.
        for tp, expected in ((2, False), (4, True), (8, True), (16, False)):
            self.assertEqual(self.gathers(tp, (9, 0), sliced=True), expected)
        self.assertFalse(self.gathers(8, (9, 0)))

    def test_finalize_all_reduce_eligible(self):
        def eligible(tp=8, ep=8, dp=False, capability=(10, 3)):
            return muse_spark._finalize_all_reduce_eligible(
                tp_size=tp, moe_ep_size=ep, dp_attention=dp, capability=capability
            )

        for tp, expected in ((1, False), (2, False), (4, True), (8, True), (16, True)):
            self.assertEqual(eligible(tp=tp, ep=tp), expected)
        self.assertFalse(eligible(ep=1))
        self.assertFalse(eligible(dp=True))
        self.assertFalse(eligible(capability=(9, 0)))
        self.assertTrue(eligible(capability=(10, 0)))


class TestProjectionWorldGates(CustomTestCase):
    def test_gemm_ag_supported_worlds_on_gb300(self):
        from sglang.kernels.ops.communication import muse_spark_all_gather as gather

        for world, expected in ((2, False), (4, True), (8, True), (16, True)):
            comm = SimpleNamespace(
                world_size=world,
                has_multicast=True,
                request=SimpleNamespace(push_slot_bytes=512 * 8192 * 2),
            )
            with (
                patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)),
                patch.object(gather, "current_arch") as arch,
            ):
                arch.return_value.is_sm.side_effect = lambda *sm: sm == (10, 3)
                self.assertEqual(
                    gather.gemm_ag_supported(
                        comm,
                        torch.empty(512, 64, dtype=torch.bfloat16),
                        torch.empty(4096, 64, dtype=torch.bfloat16),
                    ),
                    expected,
                    world,
                )

    def test_projection_slot_tp_worlds(self):
        from sglang.srt.layers.communication import muse_spark_gemm_ag as g

        for tp, reserved in ((1, False), (2, False), (4, True), (16, True)):
            parallel = SimpleNamespace(
                tp_size=tp, tp_group=SimpleNamespace(cpu_group=None, device=None)
            )
            with (
                patch.object(g, "_PROJECTION_SLOT_BYTES", 0),
                patch.object(g, "_LEASE", None),
                patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
                patch(
                    "sglang.srt.distributed.device_communicators.symm_workspace."
                    "is_multicast_supported",
                    return_value=True,
                ),
            ):
                g.reserve_projection_workspace(4096)
                self.assertEqual(g._PROJECTION_SLOT_BYTES > 0, reserved, f"tp={tp}")


if __name__ == "__main__":
    unittest.main()
