"""NexN3 model overrides on the DeepSeek-V4 runtime: dense FFN layouts and their
forward through real stage boundaries, identity hyper-connections, and the stage
facts other pipeline ranks derive from the config alone."""

import unittest
from contextlib import contextmanager, nullcontext
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.layer_boundary import append_stages, layer_stack, layout
from sglang.srt.layers.layer_boundary.contracts import ExitRows
from sglang.srt.layers.layer_boundary.facts import facts_of
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v4
from sglang.srt.models import deepseek_v4_boundary as boundary
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.models import nex_n3
from sglang.srt.models.deepseek_common.amd import deepseek_v4_fused_mhc
from sglang.srt.models.deepseek_v2 import dsv4_router_scoring_func
from sglang.srt.models.nex_n3 import NexN3DecoderLayer
from sglang.srt.runtime_context import get_context
from sglang.test import boundary_fixtures as fixture
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.communicator_patch import patch_communicator
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_HIDDEN, _INTERMEDIATE, _HC_MULT, _ROWS = 4, 4, 4, 4
_EPS = 1e-6


def _eager_ihc_pre(
    *,
    x,
    hc_fn,
    hc_scale,
    hc_base,
    magnitude,
    norm_eps,
    hc_eps,
    post_eps=None,
    batch_invariant=False,
):
    # The fused_hy4_ihc_pre contract in eager torch, for CPU tensors.
    hc_mult = x.shape[-2]
    x_flat = x.flatten(-2).float()
    mixes = F.linear(x_flat, hc_fn) * torch.rsqrt(
        x_flat.square().mean(dim=-1, keepdim=True) + norm_eps
    )
    pre = torch.sigmoid(mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + hc_eps
    post = magnitude * torch.sigmoid(
        mixes[:, hc_mult:] * hc_scale[1] + hc_base[hc_mult:]
    ) + (hc_eps if post_eps is None else post_eps)
    return (pre.unsqueeze(-1) * x.float()).sum(dim=-2).to(x.dtype), post


def _eager_ihc_post(*, output, residual, post, batch_invariant=False):
    streams = residual.float() + post.unsqueeze(-1) * output.float().unsqueeze(-2)
    return streams.to(residual.dtype)


@contextmanager
def _eager_ihc_kernels():
    # The Triton kernels need CUDA tensors; CPU tests run their contract eagerly.
    with (
        patch.object(nex_n3, "fused_hy4_ihc_pre", _eager_ihc_pre),
        patch.object(nex_n3, "fused_hy4_ihc_post", _eager_ihc_post),
    ):
        yield


def _identity_pre(*, x, hc_fn, hc_scale, hc_base):
    # What an identity checkpoint computes: a 2 * sigmoid post gate without eps.
    return _eager_ihc_pre(
        x=x,
        hc_fn=hc_fn,
        hc_scale=hc_scale,
        hc_base=hc_base,
        magnitude=2.0,
        norm_eps=_EPS,
        hc_eps=_EPS,
        post_eps=0.0,
    )


def _a2a(none: bool):
    return SimpleNamespace(is_none=lambda: none)


def _parallel(
    *, attn_dp: int, attn_tp: int, attn_cp: int = 1, input_scattered: bool = False
):
    return SimpleNamespace(
        tp_size=attn_dp * attn_tp * attn_cp,
        attn_dp_size=attn_dp,
        attn_dp_enabled=attn_dp > 1,
        attn_tp_size=attn_tp,
        attn_cp_size=attn_cp,
        enable_prefill_cp=False,
        enable_attn_tp_input_scattered=input_scattered,
    )


def _config(*, hc_residual_mode="sinkhorn", n_dense_layers=0, num_hidden_layers=43):
    return SimpleNamespace(
        hc_pre_from_prev_sublayer=False,
        hc_residual_mode=hc_residual_mode,
        n_dense_layers=n_dense_layers,
        num_hidden_layers=num_hidden_layers,
    )


@contextmanager
def _stage_planning(*, cross_layer_fusion: bool):
    # What stages() reads: the parallel layout, the MoE backend and, for the
    # config-only form, the Sinkhorn fusion switch.
    parallel = _parallel(attn_dp=8, attn_tp=1)
    with (
        patch.object(boundary, "get_moe_a2a_backend", return_value=_a2a(False)),
        patch.object(boundary, "get_parallel", return_value=parallel),
        patch.object(layout, "get_parallel", return_value=parallel),
        patch.object(
            deepseek_v4_fused_mhc,
            "is_cross_layer_mhc_fusion_enabled",
            return_value=cross_layer_fusion,
        ),
    ):
        yield


def _stage_layer(
    *,
    dense: bool,
    use_fused_mhc_post_pre: bool,
    boundary_mhc_fusions: bool = True,
):
    # The fields stages() and NexN3DecoderLayer.stage_builder read off a live layer.
    return SimpleNamespace(
        is_dense_ffn=dense,
        boundary_pre_from_prev=False,
        boundary_mhc_fusions=boundary_mhc_fusions,
        use_fused_mhc_post_pre=use_fused_mhc_post_pre,
        _bind_attention_transport=Mock(),
        _bind_moe_transport=Mock(),
    )


def _facts(declarations):
    return [facts_of(declaration) for declaration in declarations]


def _identity_hc_params():
    # (fn, scale, base) with the identity checkpoint's [pre; post] rows.
    return (
        torch.randn(2 * _HC_MULT, _HC_MULT * _HIDDEN) * 0.1,
        torch.tensor([0.7, 1.3]),
        torch.randn(2 * _HC_MULT) * 0.5,
    )


def _ffn_weights():
    return (
        torch.randn(_INTERMEDIATE, _HIDDEN) * 0.5,
        torch.randn(_INTERMEDIATE, _HIDDEN) * 0.5,
        torch.randn(_HIDDEN, _INTERMEDIATE) * 0.5,
    )


def _swiglu(*, x, weights, cols):
    gate, up, down = weights
    return (F.silu(x @ gate[cols].T) * (x @ up[cols].T)) @ down[:, cols].T


def _zero_attention(attn_tp_size):
    # Contributes nothing; as the attention does, it owes its sum only above TP 1.
    def run(hidden_states, positions, forward_batch, quantized):
        zeros = torch.zeros_like(hidden_states)
        return mhc.AttnOutput(zeros) if attn_tp_size > 1 else zeros

    return run


def _decoder_layer(*, config, layer_id, mlp, attn_tp_size):
    attn_fn, attn_scale, attn_base = _identity_hc_params()
    ffn_fn, ffn_scale, ffn_base = _identity_hc_params()
    layer = SimpleNamespace(
        config=config,
        layer_id=layer_id,
        is_dense_ffn=layer_id < config.n_dense_layers,
        mlp=mlp,
        hc_identity=True,
        batch_invariant=False,
        boundary_pre_from_prev=False,
        boundary_mhc_fusions=False,
        use_fused_mhc_post_pre=False,
        stage_builder=NexN3DecoderLayer.stage_builder,
        rms_norm_eps=_EPS,
        hc_eps=_EPS,
        hc_attn_fn=attn_fn,
        hc_attn_scale=attn_scale,
        hc_attn_base=attn_base,
        hc_ffn_fn=ffn_fn,
        hc_ffn_scale=ffn_scale,
        hc_ffn_base=ffn_base,
        input_layernorm=fixture.Norm(),
        post_attention_layernorm=fixture.Norm(),
        self_attn=SimpleNamespace(
            maybe_use_decode_attn_tp=lambda forward_batch: nullcontext()
        ),
        _run_boundary_attention=_zero_attention(attn_tp_size),
    )
    # NexN3DecoderLayer's overrides and the CUDA layer's forward, on the fields
    # above; the CPU build of NexN3DecoderLayer derives from the platform layer.
    cuda = deepseek_v4.DeepseekV4CudaDecoderLayer
    for name, owner in (
        ("hc_pre", NexN3DecoderLayer),
        ("hc_post", NexN3DecoderLayer),
        ("_run_boundary_ffn", NexN3DecoderLayer),
        ("forward", cuda),
        ("_input_norm", deepseek_v4.DeepseekV4DecoderLayerBase),
        ("_bind_attention_transport", cuda),
        ("_bind_moe_transport", cuda),
    ):
        setattr(layer, name, MethodType(getattr(owner, name), layer))
    return layer


def _run_dense_then_sparse(*, parallel, mlp, ffn_sum):
    config = _config(n_dense_layers=1, hc_residual_mode="identity", num_hidden_layers=2)
    layers = tuple(
        _decoder_layer(
            config=config,
            layer_id=layer_id,
            mlp=mlp if layer_id == 0 else None,
            attn_tp_size=parallel.attn_tp_size,
        )
        for layer_id in (0, 1)
    )
    streams = torch.randn(_ROWS, _HC_MULT, _HIDDEN)
    batch = SimpleNamespace(
        input_ids=torch.arange(_ROWS),
        forward_mode=ForwardMode.EXTEND,
        attn_cp_metadata=None,
        residual_stream=ResidualStream(streams),
    )
    with (
        fixture.planning(parallel),
        _eager_ihc_kernels(),
        patch_communicator("tensor_model_parallel_all_reduce", ffn_sum),
        patch_communicator("is_dp_attention_enabled", lambda: parallel.attn_dp_enabled),
        patch.object(boundary, "get_parallel", return_value=parallel),
        patch.object(boundary, "get_moe_a2a_backend", return_value=_a2a(True)),
        patch.object(
            boundary,
            "get_cp_decode_attn_tp_ctx",
            return_value=SimpleNamespace(use_decode_attn_tp=False),
        ),
    ):
        # As DeepseekV4CudaDecoderLayer.__init__ appends them, in one stack.
        with layer_stack(final_read=boundary.FinalRead()):
            for layer in layers:
                declarations = layer.stage_builder(
                    layer.config, layer.layer_id, layer=layer
                )
                layer.attn_boundary, layer.ffn_boundary = append_stages(
                    (declarations[0], layer.input_layernorm),
                    (declarations[1], layer.post_attention_layernorm),
                )
        dense, sparse = layers
        output = dense.forward(
            positions=None,
            hidden_states=streams,
            input_ids=batch.input_ids,
            forward_batch=batch,
            input_ids_global=batch.input_ids,
        )
        prepared = sparse.attn_boundary.prepare(
            hidden_states=output,
            forward_batch=batch,
            read_context=boundary.LayerCall(
                input_ids=batch.input_ids, input_ids_global=batch.input_ids
            ),
        )
    return layers, streams, prepared


def _expected_next_input(*, streams, layers, weights):
    dense, sparse = layers
    # The attention adds zeros, so the dense FFN reads the layer's input streams.
    y, post = _identity_pre(
        x=streams,
        hc_fn=dense.hc_ffn_fn,
        hc_scale=dense.hc_ffn_scale,
        hc_base=dense.hc_ffn_base,
    )
    # fixture.Norm doubles a lone input, for both norms.
    ffn_output = _swiglu(x=2 * y, weights=weights, cols=slice(None))
    streams = _eager_ihc_post(output=ffn_output, residual=streams, post=post)
    y, _ = _identity_pre(
        x=streams,
        hc_fn=sparse.hc_attn_fn,
        hc_scale=sparse.hc_attn_scale,
        hc_base=sparse.hc_attn_base,
    )
    return 2 * y


class TestNexN3StageFacts(CustomTestCase):
    def test_stages_match_stock_v4_without_nex_n3_features(self):
        """A Sinkhorn config without dense layers must declare exactly what the
        stock V4 stages() declares, live or config-only, so an upstream edit to
        stages() reaches NexN3 rather than leaving a stale copy behind."""
        config = _config()
        for fusion in (False, True):
            layer = _stage_layer(dense=False, use_fused_mhc_post_pre=fusion)
            with (
                self.subTest(fusion=fusion),
                _stage_planning(cross_layer_fusion=fusion),
            ):
                for live in (None, layer):
                    self.assertEqual(
                        _facts(NexN3DecoderLayer.stage_builder(config, 1, layer=live)),
                        _facts(boundary.stages(config, 1, layer=live)),
                    )

    def test_identity_neighbour_facts_match_the_live_layer(self):
        """Another pipeline rank binds a layer from the config alone. Identity
        never fuses post with pre (boundary_mhc_fusions=False), so with the
        Sinkhorn fusion switch on, the config-only facts must still match the
        live layer's, dense or sparse."""
        config = _config(hc_residual_mode="identity", n_dense_layers=1)

        class Reached(Exception):
            pass

        def fake_base_init(self, *args, **kwargs):
            raise Reached(kwargs)

        with patch.object(
            deepseek_v4.DeepseekV4DecoderLayerBase, "__init__", fake_base_init
        ):
            with self.assertRaises(Reached) as got:
                NexN3DecoderLayer(config=config, layer_id=0)
            self.assertIs(got.exception.args[0].get("boundary_mhc_fusions"), False)

            with self.assertRaises(Reached) as got:
                NexN3DecoderLayer(
                    config=_config(hc_residual_mode="sinkhorn"), layer_id=0
                )
            self.assertIs(got.exception.args[0].get("boundary_mhc_fusions"), True)

        with _stage_planning(cross_layer_fusion=True):
            # The switch is live here: the stock config-only form reports fusion.
            self.assertFalse(boundary.stages(config, 1)[1].update.applied_at_exit)
            for layer_id in (0, 1):
                layer = _stage_layer(
                    dense=layer_id < 1,
                    use_fused_mhc_post_pre=True,
                    boundary_mhc_fusions=False,
                )
                with self.subTest(layer_id=layer_id):
                    config_only = _facts(
                        NexN3DecoderLayer.stage_builder(config, layer_id)
                    )
                    self.assertEqual(
                        config_only,
                        _facts(
                            NexN3DecoderLayer.stage_builder(
                                config, layer_id, layer=layer
                            )
                        ),
                    )
                    self.assertTrue(config_only[1].update.applied_at_exit)

    def test_dense_layers_declare_no_moe_transport(self):
        """Dense layers declare no operand transport, and the last of them marks
        where a TBO split meets the first sparse layer."""
        config = _config(n_dense_layers=3)
        with _stage_planning(cross_layer_fusion=False):
            ffn = {
                layer_id: NexN3DecoderLayer.stage_builder(config, layer_id)[1]
                for layer_id in (1, 2, 3)
            }
        for layer_id in (1, 2):
            with self.subTest(layer_id=layer_id):
                self.assertFalse(ffn[layer_id].sparse)
                self.assertIsNone(ffn[layer_id].row_transport)
        self.assertIsNone(ffn[1].exit_rows)
        self.assertIs(ffn[2].exit_rows, ExitRows.TBO_SPLIT)
        self.assertTrue(ffn[3].sparse)
        self.assertIsNotNone(ffn[3].row_transport)

        all_dense = _config(n_dense_layers=3, num_hidden_layers=3)
        with _stage_planning(cross_layer_fusion=False):
            last_ffn = NexN3DecoderLayer.stage_builder(all_dense, 2)[1]
        self.assertIsNone(last_ffn.exit_rows)


class TestDenseFfnLayouts(CustomTestCase):
    def _reasons(self, *, parallel, fully_dp, a2a_none):
        config = SimpleNamespace(hc_pre_from_prev_sublayer=False)
        with (
            patch.object(nex_n3, "get_parallel", return_value=parallel),
            patch.object(nex_n3, "is_dense_ffn_fully_dp", return_value=fully_dp),
            patch.object(nex_n3, "get_moe_a2a_backend", return_value=_a2a(a2a_none)),
            # What input_scattered_configured() reads, in its own module.
            patch.object(layout, "get_parallel", return_value=parallel),
            patch.object(layout, "get_moe_a2a_backend", return_value=_a2a(a2a_none)),
            patch.object(layout, "is_dense_ffn_fully_dp", return_value=fully_dp),
        ):
            return nex_n3._unsupported_dense_ffn_reasons(config)

    def test_supported_layouts(self):
        """TP8, and DP8 attention with a2a MoE when every rank holds the FFN."""
        self.assertEqual(
            self._reasons(
                parallel=_parallel(attn_dp=1, attn_tp=8), fully_dp=False, a2a_none=True
            ),
            [],
        )
        for a2a_none in (True, False):
            with self.subTest(a2a_none=a2a_none):
                self.assertEqual(
                    self._reasons(
                        parallel=_parallel(attn_dp=8, attn_tp=1),
                        fully_dp=True,
                        a2a_none=a2a_none,
                    ),
                    [],
                )

    def test_layouts_that_would_mix_rows_raise(self):
        """A TP-sharded FFN would sum unrelated DP rows, and a local one under
        attention TP would compute on a slice of the mHC streams' rows."""
        cases = (
            (dict(parallel=_parallel(attn_dp=8, attn_tp=1), fully_dp=False), True),
            (dict(parallel=_parallel(attn_dp=1, attn_tp=8), fully_dp=False), False),
            (dict(parallel=_parallel(attn_dp=1, attn_tp=8), fully_dp=True), True),
            (dict(parallel=_parallel(attn_dp=2, attn_tp=4), fully_dp=True), True),
        )
        for kwargs, a2a_none in cases:
            with self.subTest(**{k: v for k, v in kwargs.items() if k != "parallel"}):
                self.assertNotEqual(self._reasons(a2a_none=a2a_none, **kwargs), [])

    def test_input_scattered_flag_is_refused_only_where_stages_bind_it(self):
        """The flag alone refuses nothing: TP1 never binds input-scattered
        attention. TP8 without attention DP binds it and is refused."""
        for attn_tp, expected in ((1, []), (8, ["input-scattered attention TP"])):
            with self.subTest(attn_tp=attn_tp):
                self.assertEqual(
                    self._reasons(
                        parallel=_parallel(
                            attn_dp=1, attn_tp=attn_tp, input_scattered=True
                        ),
                        fully_dp=False,
                        a2a_none=True,
                    ),
                    expected,
                )

    def test_every_pipeline_rank_checks_the_layout(self):
        """The model refuses an unsupported layout before building any layer, so a
        pipeline rank that owns no dense layer refuses it as well."""
        with (
            patch.object(
                nex_n3,
                "_unsupported_dense_ffn_reasons",
                return_value=["input-scattered attention TP"],
            ),
            self.assertRaisesRegex(NotImplementedError, "input-scattered"),
        ):
            nex_n3.NexN3Model(SimpleNamespace(n_dense_layers=3))


class TestDenseFfnForward(CustomTestCase):
    def test_tp_sharded_dense_ffn_is_summed_once_before_the_next_layer(self):
        """Under TP2 the boundary must complete the dense FFN's sum exactly once,
        before its post gate, so the next layer reads the unsharded output."""
        torch.manual_seed(0)
        weights = _ffn_weights()
        mlp = Mock(
            side_effect=lambda hidden_states, forward_batch: _swiglu(
                x=hidden_states, weights=weights, cols=slice(0, 2)
            )
        )

        def tp_all_reduce(partial):
            # The peer rank holds the other intermediate columns, on the same rows.
            peer = _swiglu(
                x=mlp.call_args.args[0], weights=weights, cols=slice(2, None)
            )
            return partial + peer

        ffn_sum = Mock(side_effect=tp_all_reduce)
        parallel = fixture.parallel_of(
            attn_dp=1,
            attn_tp=2,
            tp_group=SimpleNamespace(name="tp", ranks=[0, 1], all_reduce=ffn_sum),
            # The attention's partial is zeros, and so is its sum.
            attn_tp_group=SimpleNamespace(
                name="attn_tp", ranks=[0, 1], all_reduce=torch.zeros_like
            ),
        )
        layers, streams, prepared = _run_dense_then_sparse(
            parallel=parallel, mlp=mlp, ffn_sum=ffn_sum
        )
        ffn_sum.assert_called_once()
        torch.testing.assert_close(
            prepared,
            _expected_next_input(streams=streams, layers=layers, weights=weights),
        )

    def test_replicated_dense_ffn_runs_on_local_rows_without_a_sum(self):
        """Under DP2 with --moe-dense-tp-size 1 each rank runs the whole FFN on
        its own rows: no sum may run, and the next layer reads the local output."""
        torch.manual_seed(0)
        weights = _ffn_weights()
        mlp = Mock(
            side_effect=lambda hidden_states, forward_batch: _swiglu(
                x=hidden_states, weights=weights, cols=slice(None)
            )
        )
        ffn_sum = Mock(side_effect=lambda partial: partial)
        parallel = fixture.parallel_of(
            attn_dp=2,
            attn_tp=1,
            moe_dense_tp_size=1,
            tp_group=SimpleNamespace(name="tp", ranks=[0, 1], all_reduce=ffn_sum),
        )
        layers, streams, prepared = _run_dense_then_sparse(
            parallel=parallel, mlp=mlp, ffn_sum=ffn_sum
        )
        ffn_sum.assert_not_called()
        torch.testing.assert_close(
            prepared,
            _expected_next_input(streams=streams, layers=layers, weights=weights),
        )


class TestRouterScoring(CustomTestCase):
    def test_softmax_under_noaux_tc_keeps_the_bias_out_of_the_weights(self):
        """A NexN3 checkpoint scores softmax under noaux_tc: the correction bias
        ranks the experts only. The router's plain softmax would weight experts by
        softmax(logit + bias), so only this pair may select softmax_noaux."""
        for scoring_func, topk_method, expected in (
            ("softmax", "noaux_tc", "softmax_noaux"),
            ("softmax", "greedy", "softmax"),
            ("sqrtsoftplus", "noaux_tc", "sqrtsoftplus"),
        ):
            config = SimpleNamespace(scoring_func=scoring_func, topk_method=topk_method)
            with self.subTest(scoring_func=scoring_func, topk_method=topk_method):
                self.assertEqual(dsv4_router_scoring_func(config), expected)


class TestIdentityHyperConnections(CustomTestCase):
    def test_identity_gates_follow_the_checkpoint_contract(self):
        """An identity checkpoint's post gate is 2 * sigmoid(.) with no eps, where
        the shared iHC kernel defaults to Hunyuan-V4's gate with hc_eps added.
        Identity never mixes the streams either: hc_pre leaves the comb and the
        input norm out, and a zero sublayer output keeps every stream."""
        gen = torch.Generator().manual_seed(0)
        hc_eps = 0.25
        x = torch.randn(3, _HC_MULT, 128, generator=gen).to(torch.bfloat16)
        fn = torch.randn(2 * _HC_MULT, _HC_MULT * 128, generator=gen) * 0.01
        scale = torch.rand(2, generator=gen) + 0.5
        base = torch.randn(2 * _HC_MULT, generator=gen) * 0.1
        layer = SimpleNamespace(
            hc_identity=True,
            batch_invariant=False,
            rms_norm_eps=_EPS,
            hc_eps=hc_eps,
        )
        with _eager_ihc_kernels():
            y, post, comb, norm_fused = NexN3DecoderLayer.hc_pre(
                layer, x=x, hc_fn=fn, hc_scale=scale, hc_base=base
            )
            streams = NexN3DecoderLayer.hc_post(
                layer, x=torch.zeros_like(y), residual=x, post=post, comb=comb
            )
        x_flat = x.flatten(-2).float()
        post_mixes = F.linear(x_flat, fn[_HC_MULT:]) * torch.rsqrt(
            x_flat.square().mean(dim=-1, keepdim=True) + _EPS
        )
        torch.testing.assert_close(
            post, 2 * torch.sigmoid(post_mixes * scale[1] + base[_HC_MULT:])
        )
        self.assertIsNone(comb)
        self.assertFalse(norm_fused)
        torch.testing.assert_close(streams, x, rtol=0, atol=0)

    def test_mixing_params_follow_the_checkpoint_layout(self):
        """Identity checkpoints carry [pre; post] rows and two scales only; a
        Sinkhorn NexN3 layer keeps the stock comb rows and three scales."""
        hidden = 128
        for mode, rows, scales in (
            ("identity", 2 * _HC_MULT, 2),
            ("sinkhorn", (2 + _HC_MULT) * _HC_MULT, 3),
        ):
            config = _config(hc_residual_mode=mode)
            config.hidden_size = hidden
            config.hc_mult = _HC_MULT
            config.hc_sinkhorn_iters = 20
            config.hc_eps = config.rms_norm_eps = _EPS
            with (
                self.subTest(mode=mode),
                get_context().override_server_args(tp_size=1),
                patch.object(NexN3DecoderLayer, "_build_self_attn"),
                patch.object(NexN3DecoderLayer, "_build_mlp"),
                patch.object(deepseek_v4, "append_stages", return_value=(None, None)),
            ):
                layer = NexN3DecoderLayer(config=config, layer_id=0)
                for fn in (layer.hc_attn_fn, layer.hc_ffn_fn):
                    self.assertEqual(tuple(fn.shape), (rows, _HC_MULT * hidden))
                for base in (layer.hc_attn_base, layer.hc_ffn_base):
                    self.assertEqual(tuple(base.shape), (rows,))
                for scale in (layer.hc_attn_scale, layer.hc_ffn_scale):
                    self.assertEqual(tuple(scale.shape), (scales,))

    def test_identity_refuses_pre_mix_from_the_previous_sublayer(self):
        """The identity gates read the sublayer's own input; only the Sinkhorn
        hyper-connections implement the pre-mix from the previous sublayer."""
        for mode, pre_from_prev, refused in (
            ("identity", False, False),
            ("identity", True, True),
            ("sinkhorn", True, False),
        ):
            config = SimpleNamespace(
                hc_residual_mode=mode, hc_pre_from_prev_sublayer=pre_from_prev
            )
            with self.subTest(mode=mode, pre_from_prev=pre_from_prev):
                if refused:
                    with self.assertRaisesRegex(NotImplementedError, "pre-mix"):
                        nex_n3._check_identity_residual_supported(config)
                else:
                    nex_n3._check_identity_residual_supported(config)


if __name__ == "__main__":
    unittest.main()
