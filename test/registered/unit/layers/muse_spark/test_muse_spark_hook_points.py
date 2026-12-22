"""Muse Spark's named forward steps must compose back into the stock forward."""

import gc
import inspect
import types
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm
from sglang.srt.models import muse_spark
from sglang.srt.models.muse_spark import (
    MuseSpark1xAttention,
    MuseSpark1xModel,
    MuseSpark1xMoE,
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
        fused_kv_store=Mock(return_value=None),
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
            o_norm_gate=Mock(
                side_effect=lambda o, g, gate_ready=True: calls.append("gate") or o + g
            ),
        )
        fb = object()
        out = MuseSpark1xAttention.gated_attention(attn, "pos", "qkv", fb)
        self.assertEqual(calls, ["qk", "attend", "gate"])
        attn.qk_norm_store.assert_called_once_with("pos", "qkv", fb)
        attn.attend.assert_called_once_with(q, k, v, fb, kv_stored=True)
        self.assertEqual(attn.o_norm_gate.call_args.kwargs, {})
        torch.testing.assert_close(out, attended + gate)

        rows = torch.tensor([2])
        out = MuseSpark1xAttention.gated_attention(attn, "pos", "qkv", fb, rows)
        output, o_gate = attn.o_norm_gate.call_args.args
        self.assertEqual(attn.o_norm_gate.call_args.kwargs, {"gate_ready": False})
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
        attn.fused_kv_store.assert_not_called()

    def test_qk_norm_store_reports_whether_the_norm_stored_kv(self):
        qkv = torch.zeros(2, 12)
        normed = (torch.ones(2, 4), torch.ones(2, 2))
        for kv_store in (None, ("k_cache", "v_cache", "loc")):
            with self.subTest(kv_store=kv_store is not None):
                attn = _attention(
                    _fused_qk_norm=Mock(return_value=normed),
                    rotary_emb=SimpleNamespace(cos_sin_cache="cos_sin"),
                    fused_kv_store=Mock(return_value=kv_store),
                )
                fb = object()
                q, k, _, _, stored = MuseSpark1xAttention.qk_norm_store(
                    attn, "pos", qkv, fb
                )
                attn.fused_kv_store.assert_called_once_with(fb)
                attn._fused_qk_norm.assert_called_once_with(
                    qkv, "pos", "cos_sin", kv_store=kv_store, indices_ready=True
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
        attn.fused_kv_store.assert_not_called()

    def test_forward_ends_in_output_projection_on_both_paths(self):
        for fused in (False, True):
            with self.subTest(fused=fused):
                attn = SimpleNamespace(
                    qkv_proj=Mock(return_value=("qkv", None)),
                    gated_attention=Mock(return_value="gated"),
                    output_projection=Mock(return_value="projected"),
                )
                with patch.object(
                    muse_spark.glue,
                    "run_attention",
                    return_value="fused" if fused else None,
                ):
                    out = MuseSpark1xAttention.forward(
                        attn, "pos", torch.zeros(2, 4), object()
                    )
                self.assertEqual(out, "projected")
                attn.output_projection.assert_called_once_with(
                    "fused" if fused else "gated"
                )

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


class TestMoESteps(CustomTestCase):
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
            patch.object(muse_spark.glue, "sliced_projection_gpu", return_value=True),
            patch.object(
                muse_spark.torch.cuda, "get_device_capability", return_value=(10, 3)
            ),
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

    def test_forward_experts_runs_the_three_steps(self):
        hidden = torch.ones(2, 8)
        expert_in = torch.zeros(2, 16)
        moe = SimpleNamespace(
            nvfp4_checkpoint=False,
            sp_gathers=False,
            pre_expert_norm=None,
            sp_buffers=None,
            router_input=Mock(return_value=(False, "router_in")),
            expert_input=Mock(return_value=expert_in),
            route=Mock(return_value=("logits", "scores", "ids", "packed")),
            _routing_metadata=Mock(return_value="meta"),
            _run_local_experts=Mock(return_value="out"),
        )
        with (
            patch.object(muse_spark, "_is_cpu", True),
            patch.object(
                muse_spark, "get_forward", return_value=SimpleNamespace(sp_active=False)
            ),
            patch.object(muse_spark, "get_global_experts_capturer", return_value=None),
        ):
            out = MuseSpark1xMoE._forward_experts(
                moe, hidden, "given", ar_workspace="ws"
            )
        self.assertEqual(out, "out")
        moe.router_input.assert_called_once_with(hidden, "given")
        moe.expert_input.assert_called_once_with(hidden, sp_active=False)
        moe.route.assert_called_once_with(
            hidden, "router_in", use_split2=False, router_logits=None
        )
        moe._routing_metadata.assert_called_once_with("packed")
        moe._run_local_experts.assert_called_once_with(
            expert_in,
            "scores",
            "ids",
            prepared_input=None,
            packed_topk_ids="packed",
            routing_metadata="meta",
            ar_workspace="ws",
            pre_normed=False,
        )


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
        layer_input = [torch.zeros(2, 4), "a"]
        out, attn_in, aux = MuseSpark1xModel.run_layers(
            model, "pos", layer_input, _batch(), start=1, stop=4
        )
        self.assertEqual(layer_input, [])
        torch.testing.assert_close(out, torch.full((2, 4), 6.0))
        self.assertEqual(attn_in, "a")
        self.assertEqual([t[0, 0].item() for t in aux], [1.0, 6.0])
        self.assertTrue(all(t.dtype == torch.float16 for t in aux))
        model.layers[0].assert_not_called()

    def test_run_layers_keeps_residual_dtype_for_hopper_graphs(self):
        model = _model(captured=(0,))
        model.hopper_kernels = True
        _, _, aux = MuseSpark1xModel.run_layers(
            model, "pos", [torch.zeros(1, 4), "a"], _batch(cuda_graph=True), stop=1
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
        model.run_layers.assert_called_once_with(
            "pos", ["stream", "attn_in"], fb, stop=4
        )
        torch.testing.assert_close(hidden, torch.full((2, 4), 2.0, dtype=torch.float16))
        self.assertEqual(taps, "packed")
        model.pack_taps.assert_called_once_with(["tap"])

    def test_causal_lm_forward_gathers_taps_through_the_step(self):
        model = Mock(return_value=("hidden", ["tap"]))
        model.language_model = SimpleNamespace(rows_out=None)
        lm = SimpleNamespace(
            model=model,
            capture_aux_hidden_states=True,
            exit_gather_taps=Mock(return_value="gathered"),
            lm_head="lm_head",
            logits_processor=Mock(return_value="logits"),
        )
        ids, fb = torch.zeros(6, dtype=torch.long), _batch()
        with (
            patch.object(muse_spark.layernorm_sp, "runs_sp", return_value=True),
            patch.object(muse_spark, "pack_aux_hidden_states", return_value="packed"),
        ):
            out = MuseSparkTextForCausalLM.forward(lm, ids, "pos", fb)
        self.assertEqual(out, "logits")
        lm.exit_gather_taps.assert_called_once_with("packed", num_tokens=6)
        lm.logits_processor.assert_called_once_with(
            ids, "hidden", "lm_head", fb, "gathered"
        )


class TestFirstLayerInputLifetime(CustomTestCase):
    def test_forward_frees_the_first_layer_inputs(self):
        # The prefill CUDA graph pool would otherwise keep them for every layer.
        refs, alive = {}, {}

        class Layer:
            def __init__(self, idx):
                self.idx = idx

            def __call__(self, positions, stream, attn_input, forward_batch):
                if self.idx == 2:
                    gc.collect()
                    alive.update({k: r() is not None for k, r in refs.items()})
                return stream + 1, attn_input + 1

        def embed(ids):
            t = torch.zeros(4, 8, dtype=torch.float16)
            refs["embedding"] = weakref.ref(t)
            return t

        def first_norm(hidden_states, forward_batch, *, apply_embed_norm, sp_active):
            stream, attn_input = hidden_states.float(), hidden_states * 1
            refs["stream"] = weakref.ref(stream)
            refs["attn_input"] = weakref.ref(attn_input)
            return stream, attn_input

        model = _model()
        model.layers = [Layer(i) for i in range(4)]
        model.embed_tokens = embed
        model.embed_and_first_norm = first_norm
        model.run_layers = types.MethodType(MuseSpark1xModel.run_layers, model)
        model.norm = lambda x: x
        with (
            patch.object(muse_spark.layernorm_sp, "runs_sp", new=lambda *a: False),
            patch.object(muse_spark, "get_forward", return_value=MagicMock()),
        ):
            MuseSpark1xModel.forward(model, "ids", "pos", _batch())
        self.assertEqual(
            alive, {"embedding": False, "stream": False, "attn_input": False}
        )


class TestPluginFacingNames(CustomTestCase):
    def test_hooked_steps_keep_their_keyword_parameters(self):
        """Out-of-tree plugins hook and call these by name; a rename must fail here."""
        from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import (
            MuseSpark1xBf16Experts,
        )
        from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
            MuseSpark1xFp4Experts,
        )

        expected = {
            MuseSpark1xModel.embed_and_first_norm: {"apply_embed_norm", "sp_active"},
            MuseSpark1xModel.run_layers: {"start", "stop"},
            MuseSpark1xModel.pack_taps: set(),
            MuseSparkTextForCausalLM.exit_gather_taps: {"num_tokens"},
            MuseSpark1xAttention.qk_norm_store: set(),
            MuseSpark1xAttention.attend: {"kv_stored"},
            MuseSpark1xAttention.o_norm_gate: {"gate_ready"},
            MuseSpark1xAttention.output_projection: set(),
            MuseSpark1xAttention.fused_kv_store: set(),
            MuseSpark1xMoE.router_input: set(),
            MuseSpark1xMoE.expert_input: {"sp_active"},
            MuseSpark1xMoE.route: {"use_split2", "router_logits"},
            MuseSpark1xRMSNorm.effective_weight: set(),
            MuseSpark1xFp4Experts.pre_norm_weight: set(),
            MuseSpark1xFp4Experts.finalize_deferred_output: {
                "num_tokens",
                "post_expert_norm",
                "out_dtype",
                "ar_workspace",
            },
            MuseSpark1xBf16Experts.finalize_deferred_output: {
                "num_tokens",
                "post_expert_norm",
                "out_dtype",
            },
        }
        for step, keywords in expected.items():
            with self.subTest(step=step.__qualname__):
                params = inspect.signature(step).parameters.values()
                self.assertEqual(
                    {p.name for p in params if p.kind is p.KEYWORD_ONLY}, keywords
                )


if __name__ == "__main__":
    unittest.main()
