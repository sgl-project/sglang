"""Dense SwiGLU/block-FP8 integration: real MLPs, dispatch and graph replay."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.fp8_utils import Fp8GemmRunnerBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=25, stage="base-b", runner_config="4-gpu-b200")


@unittest.skipUnless(get_device_sm() in (100, 103), "Dense block-FP8 fusion on SM100")
@mock.patch.object(fp8_utils, "FP8_GEMM_RUNNER_BACKEND", Fp8GemmRunnerBackend.DEEP_GEMM)
class TestDenseSiluAndMulQuant(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist()

    def _make_mlp(self, model):
        from sglang.srt.models.llama import LlamaMLP
        from sglang.srt.models.qwen2 import Qwen2MLP

        config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        with set_default_torch_dtype(torch.bfloat16):
            mlp = {"llama": LlamaMLP, "qwen": Qwen2MLP}[model](
                512,
                768,
                "silu",
                quant_config=config,
                reduce_results=False,
            ).cuda()
        with torch.no_grad():
            for layer in (mlp.gate_up_proj, mlp.down_proj):
                weight = (
                    torch.randn(layer.weight.shape, device="cuda", dtype=torch.bfloat16)
                    * 0.02
                )
                layer.weight.copy_(weight.to(torch.float8_e4m3fn))
                layer.weight_scale_inv.fill_(1)
                layer.quant_method.process_weights_after_loading(layer)
        return mlp

    def test_mlp_parity_and_graph_replay(self):
        """Cold decode/extend dispatch and graph replay must match the unfused MLP."""
        torch.manual_seed(123)
        with torch.inference_mode():
            for model in ("llama", "qwen"):
                mlp = self._make_mlp(model)
                self.assertTrue(mlp.activation_quant.enabled)
                self.assertIsNone(mlp.dual_gemm.mode)
                self.assertIsNone(mlp.act_fn._forward_method)
                for mode in (
                    ForwardMode.DECODE,
                    ForwardMode.EXTEND,
                    ForwardMode.MIXED,
                    ForwardMode.TARGET_VERIFY,
                    ForwardMode.DLLM_EXTEND,
                ):
                    batch = SimpleNamespace(forward_mode=mode)
                    ms = (
                        (1, 3, 32, 128)
                        if mode in (ForwardMode.DECODE, ForwardMode.EXTEND)
                        else (4, 32)
                    )
                    for m in ms:
                        with self.subTest(model=model, mode=mode, m=m):
                            x = torch.randn(m, 512, device="cuda", dtype=torch.bfloat16)
                            gate_up, _ = mlp.gate_up_proj(x)
                            quantized = mlp.activation_quant.forward(
                                gate_up,
                                mlp.act_fn,
                                mlp.down_proj,
                                is_decode=mode.is_decode(),
                            )
                            self.assertIsInstance(quantized, tuple)
                            expected = mlp(x)
                            actual = mlp(x, batch)
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                actual = mlp(x, batch)
                            for amplitude in (0, 0.1, 3):
                                x.normal_().mul_(amplitude)
                                graph.replay()
                                torch.testing.assert_close(
                                    actual, mlp(x), rtol=0, atol=0
                                )

    @torch.inference_mode()
    def test_non_decode_extend_bypass(self):
        """Unsupported forward modes must avoid the helper and preserve MLP output."""
        for model in ("llama", "qwen"):
            mlp = self._make_mlp(model)
            x = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16)
            expected = mlp(x)
            with mock.patch.object(
                type(mlp.activation_quant),
                "forward",
                side_effect=AssertionError("unsupported mode entered fusion dispatch"),
            ):
                for mode in (None, *ForwardMode):
                    if mode is not None and (mode.is_decode() or mode.is_extend()):
                        continue
                    with self.subTest(model=model, mode=mode):
                        batch = (
                            SimpleNamespace(forward_mode=mode)
                            if mode is not None
                            else None
                        )
                        torch.testing.assert_close(
                            mlp(x, batch), expected, rtol=0, atol=0
                        )

    @torch.inference_mode()
    def test_decoder_handoff(self):
        """Dropping forward_batch between the decoder and real MLP must fail."""
        from sglang.srt.models.llama import LlamaDecoderLayer
        from sglang.srt.models.qwen2 import Qwen2DecoderLayer

        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        boundary = SimpleNamespace(
            prepare=lambda x, batch, **kw: x, finish=lambda x, batch: x
        )
        for model, decoder_cls in (
            ("llama", LlamaDecoderLayer),
            ("qwen", Qwen2DecoderLayer),
        ):
            mlp = self._make_mlp(model)
            x = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16)
            expected = mlp(x)
            # Only attention/communication are stubbed; run the real decoder and MLP.
            decoder = SimpleNamespace(
                attn_boundary=boundary,
                ffn_boundary=boundary,
                self_attn=lambda **kw: kw["hidden_states"],
                mlp=mlp,
            )
            with (
                self.subTest(model=model),
                mock.patch.object(
                    mlp.act_fn,
                    "forward",
                    side_effect=AssertionError("decode used separate activation"),
                ),
            ):
                actual = decoder_cls.forward(decoder, None, x, batch)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_decode_fallback_overrides_and_inputs(self):
        """Overrides and unsupported inputs must retain the original activation."""
        from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
        from sglang.kernels.spec import KernelBackend
        from sglang.srt.runtime_context import get_exec, get_forward, get_lora

        mlp = self._make_mlp("llama")
        x = torch.randn(3, 1536, device="cuda", dtype=torch.bfloat16)

        def check(*, value=x, projection=mlp.down_proj):
            actual = mlp.activation_quant.forward_decode(value, mlp.act_fn, projection)
            self.assertIsInstance(actual, torch.Tensor)
            torch.testing.assert_close(actual, mlp.act_fn(value), rtol=0, atol=0)

        with get_forward().scoped(sp_active=True):
            check()
        with get_lora().override(enable_lora=True):
            check()
        with get_exec().deterministic.override(enable_deterministic_inference=True):
            check()
        with mock.patch.object(
            mlp.act_fn, "_forward_method", mlp.act_fn.forward_native
        ):
            check()
        old_backend = get_fused_op_backend()
        try:
            set_fused_op_backend(KernelBackend.TORCH)
            check()
        finally:
            set_fused_op_backend(old_backend)
        for dtype in (torch.float16, torch.float32):
            check(value=x.to(dtype))
        # Contiguous single-row views may still have an unaligned row stride.
        check(value=x[:1].as_strided((1, 1536), (1, 1)))

        wrapped_projection = SimpleNamespace(
            quant_method=mlp.down_proj.quant_method,
            weight=mlp.down_proj.weight,
        )
        check(projection=wrapped_projection)
        actual = mlp.activation_quant.forward_decode(
            x, torch.nn.Identity(), mlp.down_proj
        )
        self.assertIs(actual, x)

        mlp.act_fn.enter_torch_compile(x.shape[0])
        try:
            check()
            compiled = torch.compile(
                lambda value: mlp.activation_quant.forward_decode(
                    value, mlp.act_fn, mlp.down_proj
                ),
                backend="eager",
                fullgraph=True,
            )
            torch.testing.assert_close(
                compiled(x), mlp.act_fn.forward_native(x), rtol=0, atol=0
            )
        finally:
            mlp.act_fn.leave_torch_compile()

    def test_constructor_gates(self):
        """Other quantization/backends must retain activation tensors for down_proj."""
        from sglang.srt.layers.activation import SiluAndMul
        from sglang.srt.layers.linear import RowParallelLinear
        from sglang.srt.layers.quantization.fp8_activation import (
            DenseSiluAndMulQuant,
            cuda_block_fp8_norm_quant_format,
        )
        from sglang.srt.lora.layers import BaseLayerWithLoRA
        from sglang.srt.runtime_context import override_platform
        from sglang.test.parallel_groups import parallel_scope

        lora_wrapped = BaseLayerWithLoRA(
            RowParallelLinear(
                768,
                512,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=Fp8Config(
                    is_checkpoint_fp8_serialized=True,
                    activation_scheme="dynamic",
                    weight_block_size=[128, 128],
                ),
            ).cuda(),
            lora_backend=None,
        )
        self.assertEqual(cuda_block_fp8_norm_quant_format(lora_wrapped), "")

        cases = [
            (None, "deep_gemm"),
            ({}, "deep_gemm"),
            ({"weight_block_size": [128, 128]}, "triton"),
            ({"use_mxfp8": True}, "auto"),
            ({"weight_block_size": [32, 32], "scale_fmt": "ue8m0"}, "auto"),
        ]
        act = SiluAndMul()
        x = torch.randn(3, 1536, device="cuda", dtype=torch.bfloat16)
        expected = act(x)
        for options, backend in cases:
            config = (
                Fp8Config(is_checkpoint_fp8_serialized=True, **options)
                if options is not None
                else None
            )
            with (
                self.subTest(config=options, backend=backend),
                mock.patch.object(
                    fp8_utils, "FP8_GEMM_RUNNER_BACKEND", Fp8GemmRunnerBackend(backend)
                ),
            ):
                layer = RowParallelLinear(
                    768,
                    512,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=config,
                ).cuda()
                helper = DenseSiluAndMulQuant(layer)
                torch.testing.assert_close(
                    helper.forward_decode(x, act, layer), expected, rtol=0, atol=0
                )
        mlp = self._make_mlp("llama")
        with parallel_scope(tp_size=2, attn_tp_size=2, moe_tp_size=2):
            tp2_helper = DenseSiluAndMulQuant(mlp.down_proj)
        self.assertTrue(tp2_helper.enabled)
        self.assertIsInstance(tp2_helper.forward(x, act, mlp.down_proj), tuple)
        with override_platform(is_sm100=False):
            non_sm100_helper = DenseSiluAndMulQuant(mlp.down_proj)
        self.assertFalse(non_sm100_helper.enabled)
        torch.testing.assert_close(
            non_sm100_helper.forward_decode(x, act, mlp.down_proj),
            expected,
            rtol=0,
            atol=0,
        )

    @torch.inference_mode()
    def test_small_m_w8a16_bypass(self):
        """small_m_w8a16 layers must keep BF16 for M <= 16 and fuse for M > 16."""
        from sglang.srt.layers.quantization.fp8_activation import (
            deepgemm_prefers_bf16_input,
        )

        mlp = self._make_mlp("qwen")
        x_small = torch.randn(16, 1536, device="cuda", dtype=torch.bfloat16)
        x_large = torch.randn(17, 1536, device="cuda", dtype=torch.bfloat16)
        with mock.patch.object(mlp.down_proj, "small_m_w8a16", True):
            self.assertTrue(deepgemm_prefers_bf16_input(mlp.down_proj, 16))
            self.assertFalse(deepgemm_prefers_bf16_input(mlp.down_proj, 17))
            out_small = mlp.activation_quant.forward(
                x_small, mlp.act_fn, mlp.down_proj, is_decode=True
            )
            out_large = mlp.activation_quant.forward(
                x_large, mlp.act_fn, mlp.down_proj, is_decode=True
            )
            self.assertIsInstance(out_small, torch.Tensor)
            self.assertIsInstance(out_large, tuple)
            torch.testing.assert_close(out_small, mlp.act_fn(x_small), rtol=0, atol=0)

    @torch.inference_mode()
    def test_tri_fusion_decoder_layer_parity(self):
        """Real Qwen3/Qwen2/Llama decoder layers must fuse both norms and SwiGLU bit-for-bit."""
        from types import SimpleNamespace as NS

        from sglang.srt.layers.layer_boundary import layer_stack
        from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
        from sglang.srt.models.llama import LlamaDecoderLayer
        from sglang.srt.models.qwen2 import Qwen2DecoderLayer
        from sglang.srt.models.qwen3 import Qwen3DecoderLayer

        config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        model_cfg = NS(
            hidden_size=512,
            intermediate_size=768,
            num_attention_heads=8,
            num_key_value_heads=8,
            head_dim=64,
            hidden_act="silu",
            rms_norm_eps=1e-6,
            max_position_embeddings=2048,
            rope_theta=10000.0,
            rope_scaling=None,
            attention_bias=False,
            bias=False,
            model_type="qwen3",
        )
        torch.manual_seed(321)
        for name, layer_cls in (
            ("qwen3", Qwen3DecoderLayer),
            ("qwen2", Qwen2DecoderLayer),
            ("llama", LlamaDecoderLayer),
        ):
            # Two-layer stack exercises both layer-0 (no prior residual) and layer-1 (fused residual add).
            with set_default_torch_dtype(torch.bfloat16), layer_stack():
                layers = [
                    layer_cls(model_cfg, layer_id=i, quant_config=config).cuda()
                    for i in range(2)
                ]
            seen_types = {}

            def _wrap_linear(tag, mod):
                orig = mod.forward

                def wrapped(inp, *args, **kwargs):
                    seen_types[tag] = type(inp)
                    return orig(inp, *args, **kwargs)

                mod.forward = wrapped

            for i, layer in enumerate(layers):
                with torch.no_grad():
                    for lin in (
                        layer.self_attn.qkv_proj,
                        layer.self_attn.o_proj,
                        layer.mlp.gate_up_proj,
                        layer.mlp.down_proj,
                    ):
                        w = (
                            torch.randn(
                                lin.weight.shape, device="cuda", dtype=torch.bfloat16
                            )
                            * 0.02
                        )
                        lin.weight.copy_(w.to(torch.float8_e4m3fn))
                        lin.weight_scale_inv.fill_(1.0)
                        lin.quant_method.process_weights_after_loading(lin)
                # Stub only RadixAttention forward so real qkv_proj, o_proj, norms, and MLP run.
                layer.self_attn.attn.forward = lambda q, k, v, fb, **kw: q.contiguous()
                _wrap_linear(f"l{i}_qkv", layer.self_attn.qkv_proj)
                _wrap_linear(f"l{i}_gate_up", layer.mlp.gate_up_proj)
                _wrap_linear(f"l{i}_down", layer.mlp.down_proj)

            for mode in (ForwardMode.DECODE, ForwardMode.EXTEND):
                for m in (4, 32):
                    with self.subTest(model=name, mode=mode, m=m):
                        x = torch.randn(m, 512, device="cuda", dtype=torch.bfloat16)
                        pos = torch.arange(m, device="cuda", dtype=torch.long)

                        # Unfused reference (disable fusion via deterministic flag).
                        from sglang.srt.runtime_context import get_exec

                        cg_cfg = NS(prefill=NS(tc_compiler="none"))
                        fb_ref = NS(
                            forward_mode=mode,
                            attn_cp_metadata=None,
                            residual_stream=ResidualStream(),
                        )
                        with (
                            get_exec().graph.override(cuda_graph_config=cg_cfg),
                            get_exec().deterministic.override(
                                enable_deterministic_inference=True
                            ),
                        ):
                            seen_types.clear()
                            h_ref = x.clone()
                            for layer in layers:
                                h_ref = layer(pos, h_ref, fb_ref)
                            r_ref = fb_ref.residual_stream.residual
                        for tag in (
                            "l0_qkv",
                            "l0_gate_up",
                            "l0_down",
                            "l1_qkv",
                            "l1_gate_up",
                            "l1_down",
                        ):
                            self.assertEqual(seen_types[tag], torch.Tensor, tag)

                        # Fused Blackwell tri-fusion path (SP off must never call runs_sp).
                        from sglang.srt.layers import layernorm_sp

                        fb_fused = NS(
                            forward_mode=mode,
                            attn_cp_metadata=None,
                            residual_stream=ResidualStream(),
                        )
                        seen_types.clear()
                        with (
                            get_exec().graph.override(cuda_graph_config=cg_cfg),
                            mock.patch.object(
                                layernorm_sp,
                                "runs_sp",
                                side_effect=AssertionError("unexpected runs_sp"),
                            ),
                        ):
                            h_fused = x.clone()
                            for layer in layers:
                                h_fused = layer(pos, h_fused, fb_fused)
                        r_fused = fb_fused.residual_stream.residual
                        for tag in (
                            "l0_qkv",
                            "l0_gate_up",
                            "l0_down",
                            "l1_qkv",
                            "l1_gate_up",
                            "l1_down",
                        ):
                            self.assertEqual(seen_types[tag], tuple, tag)
                        torch.testing.assert_close(h_fused, h_ref, rtol=0, atol=0)
                        torch.testing.assert_close(r_fused, r_ref, rtol=0, atol=0)

    @torch.inference_mode()
    def test_fixed_geometry_and_live_projection_guards(self):
        """Cache support rules, but reject changed geometry/methods and other layers."""
        from sglang.srt.layers.linear import RowParallelLinear
        from sglang.srt.layers.quantization.fp8_activation import DenseSiluAndMulQuant

        mlp = self._make_mlp("llama")
        layer = mlp.down_proj
        helper = mlp.activation_quant
        x = torch.randn(3, 1536, device="cuda", dtype=torch.bfloat16)
        expected = mlp.act_fn(x)
        # Same-shape weight reloads remain eligible without redoing support checks.
        with (
            mock.patch.object(
                layer, "weight", torch.nn.Parameter(layer.weight.clone(), False)
            ),
            mock.patch.object(
                fp8_utils, "_deepgemm_block_fp8_supported", side_effect=AssertionError
            ),
        ):
            self.assertIsInstance(helper.forward_decode(x, mlp.act_fn, layer), tuple)
        for attr, value in (
            ("weight", torch.nn.Parameter(layer.weight.reshape(1024, 384), False)),
            ("quant_method", object()),
        ):
            with self.subTest(attr=attr), mock.patch.object(layer, attr, value):
                torch.testing.assert_close(
                    helper.forward_decode(x, mlp.act_fn, layer),
                    expected,
                    rtol=0,
                    atol=0,
                )
        for n, k in ((512, 768), (513, 768), (512, 769)):
            other = RowParallelLinear(
                k,
                n,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=layer.quant_method.quant_config,
            )
            with self.subTest(n=n, k=k):
                self.assertEqual(
                    DenseSiluAndMulQuant(other).enabled, (n, k) == (512, 768)
                )
                torch.testing.assert_close(
                    helper.forward_decode(x, mlp.act_fn, other),
                    expected,
                    rtol=0,
                    atol=0,
                )

    @torch.inference_mode()
    def test_qwen3_tp2_layernorm_sp_first_prefill(self):
        """TP2 Qwen3 with --enable-layernorm-sp must keep both norm reads in BF16 on the first EXTEND."""
        from types import SimpleNamespace as NS

        from sglang.srt.layers.layer_boundary import layer_stack
        from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
        from sglang.srt.models.qwen3 import Qwen3DecoderLayer
        from sglang.srt.runtime_context import get_exec, get_flags, get_forward
        from sglang.test.parallel_groups import parallel_scope

        config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        model_cfg = NS(
            hidden_size=512,
            intermediate_size=768,
            num_attention_heads=8,
            num_key_value_heads=8,
            head_dim=64,
            hidden_act="silu",
            rms_norm_eps=1e-6,
            max_position_embeddings=2048,
            rope_theta=10000.0,
            rope_scaling=None,
            attention_bias=False,
            bias=False,
            model_type="qwen3",
        )

        def _all_gather_into_tensor(output, local):
            output.copy_(torch.cat([local, local], dim=0))

        def _reduce_scatter_tensor(output, full):
            output.copy_(full.tensor_split(2, dim=0)[0])

        tp_group = NS(
            world_size=2,
            rank_in_group=0,
            rank=0,
            all_gather_into_tensor=_all_gather_into_tensor,
            reduce_scatter_tensor=_reduce_scatter_tensor,
            all_reduce=lambda tensor: tensor,
            device_group=None,
        )
        cg_cfg = NS(prefill=NS(tc_compiler="none"))
        torch.manual_seed(456)

        with (
            parallel_scope(
                tp_size=2,
                tp_rank=0,
                tp_group=tp_group,
                attn_tp_size=2,
                attn_tp_rank=0,
                attn_tp_group=tp_group,
                moe_tp_size=2,
                moe_tp_rank=0,
                enable_layernorm_sp=True,
                layernorm_sp_min_tokens=0,
            ),
            get_flags().sp.override(enabled=True),
            get_exec().graph.override(cuda_graph_config=cg_cfg),
        ):
            with set_default_torch_dtype(torch.bfloat16), layer_stack():
                layers = [
                    Qwen3DecoderLayer(model_cfg, layer_id=i, quant_config=config).cuda()
                    for i in range(2)
                ]
            seen_types = {}

            def _wrap_linear(tag, mod):
                orig = mod.forward

                def wrapped(inp, *args, **kwargs):
                    seen_types[tag] = type(inp)
                    return orig(inp, *args, **kwargs)

                mod.forward = wrapped

            for i, layer in enumerate(layers):
                with torch.no_grad():
                    for lin in (
                        layer.self_attn.qkv_proj,
                        layer.self_attn.o_proj,
                        layer.mlp.gate_up_proj,
                        layer.mlp.down_proj,
                    ):
                        w = (
                            torch.randn(
                                lin.weight.shape, device="cuda", dtype=torch.bfloat16
                            )
                            * 0.02
                        )
                        lin.weight.copy_(w.to(torch.float8_e4m3fn))
                        lin.weight_scale_inv.fill_(1.0)
                        lin.quant_method.process_weights_after_loading(lin)
                layer.self_attn.attn.forward = lambda q, k, v, fb, **kw: q.contiguous()
                _wrap_linear(f"l{i}_qkv", layer.self_attn.qkv_proj)
                _wrap_linear(f"l{i}_gate_up", layer.mlp.gate_up_proj)
                _wrap_linear(f"l{i}_down", layer.mlp.down_proj)

            m = 32
            x = torch.randn(m, 512, device="cuda", dtype=torch.bfloat16)
            pos = torch.arange(m, device="cuda", dtype=torch.long)

            # First EXTEND enters layer 0 with sp_active=False before StageBoundary._select sets it.
            fb_ref = NS(
                forward_mode=ForwardMode.EXTEND,
                attn_cp_metadata=None,
                residual_stream=ResidualStream(),
            )
            with (
                get_forward().scoped(sp_active=False),
                get_exec().deterministic.override(enable_deterministic_inference=True),
            ):
                h_ref = x.clone()
                for layer in layers:
                    h_ref = layer(pos, h_ref, fb_ref)
                r_ref = fb_ref.residual_stream.residual

            from sglang.srt.layers import layernorm_sp

            fb_sp = NS(
                forward_mode=ForwardMode.EXTEND,
                attn_cp_metadata=None,
                residual_stream=ResidualStream(),
            )
            seen_types.clear()
            with (
                get_forward().scoped(sp_active=False),
                mock.patch.object(
                    layernorm_sp, "runs_sp", wraps=layernorm_sp.runs_sp
                ) as runs_sp_spy,
            ):
                h_sp = x.clone()
                for layer in layers:
                    h_sp = layer(pos, h_sp, fb_sp)
                sp_after_extend = get_forward().sp_active
            r_sp = fb_sp.residual_stream.residual

            # Layer 0 checks runs_sp once in _quant_formats and once in StageBoundary._select;
            # layer 1 reuses sp_active without calling runs_sp again.
            self.assertEqual(runs_sp_spy.call_count, 2)
            self.assertTrue(sp_after_extend)
            for tag in (
                "l0_qkv",
                "l0_gate_up",
                "l0_down",
                "l1_qkv",
                "l1_gate_up",
                "l1_down",
            ):
                self.assertEqual(seen_types[tag], torch.Tensor, tag)
            torch.testing.assert_close(h_sp, h_ref, rtol=0, atol=0)
            torch.testing.assert_close(r_sp, r_ref, rtol=0, atol=0)

            # Subsequent DECODE (after exit gather resets sp_active=False) still fuses all three sites
            # without calling runs_sp from _quant_formats (only StageBoundary._select checks layer 0).
            fb_dec = NS(
                forward_mode=ForwardMode.DECODE,
                attn_cp_metadata=None,
                residual_stream=ResidualStream(),
            )
            seen_types.clear()
            with (
                get_forward().scoped(sp_active=False),
                mock.patch.object(
                    layernorm_sp, "runs_sp", wraps=layernorm_sp.runs_sp
                ) as runs_sp_dec_spy,
            ):
                h_dec = x[:4].clone()
                for layer in layers:
                    h_dec = layer(pos[:4], h_dec, fb_dec)
            self.assertEqual(runs_sp_dec_spy.call_count, 1)
            for tag in (
                "l0_qkv",
                "l0_gate_up",
                "l0_down",
                "l1_qkv",
                "l1_gate_up",
                "l1_down",
            ):
                self.assertEqual(seen_types[tag], tuple, tag)

            # EXTEND at or below --layernorm-sp-min-tokens does not engage SP and still fuses.
            fb_short = NS(
                forward_mode=ForwardMode.EXTEND,
                attn_cp_metadata=None,
                residual_stream=ResidualStream(),
            )
            seen_types.clear()
            with (
                parallel_scope(layernorm_sp_min_tokens=m),
                get_forward().scoped(sp_active=False),
            ):
                h_short = x.clone()
                for layer in layers:
                    h_short = layer(pos, h_short, fb_short)
            for tag in (
                "l0_qkv",
                "l0_gate_up",
                "l0_down",
                "l1_qkv",
                "l1_gate_up",
                "l1_down",
            ):
                self.assertEqual(seen_types[tag], tuple, tag)

    @torch.inference_mode()
    def test_unfused_norm_read_skips_platform_lookup(self):
        """Empty quant_format norm reads and cached BF16 Qwen3 layers must skip get_platform()."""
        from types import SimpleNamespace as NS

        from sglang.srt.layers.layer_boundary import layer_stack
        from sglang.srt.layers.layer_boundary.residual import add_norm
        from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
        from sglang.srt.models import qwen3
        from sglang.srt.models.qwen3 import Qwen3DecoderLayer
        from sglang.srt.runtime_context import get_exec

        with mock.patch.object(
            add_norm, "get_platform", side_effect=AssertionError("unexpected lookup")
        ):
            self.assertIs(
                add_norm._norm_quant_kernel(""),
                add_norm._update_and_read_residual_plain,
            )
            self.assertIs(
                add_norm._norm_quant_kernel("fp8_ue8m0"),
                add_norm._update_and_read_residual_cuda_fp8_group,
            )

        model_cfg = NS(
            hidden_size=512,
            intermediate_size=768,
            num_attention_heads=8,
            num_key_value_heads=8,
            head_dim=64,
            hidden_act="silu",
            rms_norm_eps=1e-6,
            max_position_embeddings=2048,
            rope_theta=10000.0,
            rope_scaling=None,
            attention_bias=False,
            bias=False,
            model_type="qwen3",
        )
        cg_cfg = NS(prefill=NS(tc_compiler="none"))
        with set_default_torch_dtype(torch.bfloat16), layer_stack():
            layer = Qwen3DecoderLayer(model_cfg, layer_id=0, quant_config=None).cuda()
        layer.self_attn.attn.forward = lambda q, k, v, fb, **kw: q.contiguous()
        x = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
        pos = torch.arange(4, device="cuda", dtype=torch.long)

        # Warm first call populates _decode_quant_formats = ("", "").
        with get_exec().graph.override(cuda_graph_config=cg_cfg):
            layer(
                pos,
                x.clone(),
                NS(
                    forward_mode=ForwardMode.EXTEND,
                    attn_cp_metadata=None,
                    residual_stream=ResidualStream(),
                ),
            )
            self.assertEqual(layer._decode_quant_formats, ("", ""))
            with (
                mock.patch.object(
                    qwen3,
                    "get_platform",
                    side_effect=AssertionError("unexpected lookup"),
                ),
                mock.patch.object(
                    add_norm,
                    "get_platform",
                    side_effect=AssertionError("unexpected lookup"),
                ),
            ):
                layer(
                    pos,
                    x.clone(),
                    NS(
                        forward_mode=ForwardMode.EXTEND,
                        attn_cp_metadata=None,
                        residual_stream=ResidualStream(),
                    ),
                )

    @torch.inference_mode()
    def test_forward_hooks_bypass_fusion_in_eager_extend(self):
        """Post-warmup PyTorch forward hooks on RMSNorm and SiluAndMul must run
        and preserve hook output modifications instead of being bypassed by fusion."""
        from types import SimpleNamespace as NS

        from sglang.srt.layers.layer_boundary import layer_stack
        from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
        from sglang.srt.models.qwen3 import Qwen3DecoderLayer
        from sglang.srt.runtime_context import get_exec

        config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        model_cfg = NS(
            hidden_size=512,
            intermediate_size=768,
            num_attention_heads=8,
            num_key_value_heads=8,
            head_dim=64,
            hidden_act="silu",
            rms_norm_eps=1e-6,
            max_position_embeddings=2048,
            rope_theta=10000.0,
            rope_scaling=None,
            attention_bias=False,
            bias=False,
            model_type="qwen3",
        )
        cg_cfg = NS(prefill=NS(tc_compiler="none"))
        torch.manual_seed(77)
        with set_default_torch_dtype(torch.bfloat16), layer_stack():
            layer = Qwen3DecoderLayer(model_cfg, layer_id=0, quant_config=config).cuda()
        with torch.no_grad():
            for lin in (
                layer.self_attn.qkv_proj,
                layer.self_attn.o_proj,
                layer.mlp.gate_up_proj,
                layer.mlp.down_proj,
            ):
                w = (
                    torch.randn(lin.weight.shape, device="cuda", dtype=torch.bfloat16)
                    * 0.02
                )
                lin.weight.copy_(w.to(torch.float8_e4m3fn))
                lin.weight_scale_inv.fill_(1.0)
                lin.quant_method.process_weights_after_loading(lin)
        layer.self_attn.attn.forward = lambda q, k, v, fb, **kw: q.contiguous()

        seen_types = {}
        for tag, mod in (
            ("qkv", layer.self_attn.qkv_proj),
            ("gate_up", layer.mlp.gate_up_proj),
            ("down", layer.mlp.down_proj),
        ):
            orig = mod.forward

            def _make_wrap(name, fn):
                def _wrapped(inp, *args, **kwargs):
                    seen_types[name] = type(inp)
                    return fn(inp, *args, **kwargs)

                return _wrapped

            mod.forward = _make_wrap(tag, orig)

        x = torch.randn(32, 512, device="cuda", dtype=torch.bfloat16)
        pos = torch.arange(32, device="cuda", dtype=torch.long)

        def _run(det: bool = False):
            fb = NS(
                forward_mode=ForwardMode.EXTEND,
                attn_cp_metadata=None,
                residual_stream=ResidualStream(),
            )
            with (
                get_exec().graph.override(cuda_graph_config=cg_cfg),
                get_exec().deterministic.override(enable_deterministic_inference=det),
            ):
                out = layer(pos, x.clone(), fb)
            return out, fb.residual_stream.residual

        # 1. Warm pass confirms all 3 sites fuse when no hooks are attached.
        seen_types.clear()
        _run(det=False)
        for tag in ("qkv", "gate_up", "down"):
            self.assertEqual(seen_types[tag], tuple, tag)

        # 2. Register forward hooks after warmup (matching --forward-hooks lifecycle).
        hook_calls = {"in_norm": 0, "post_norm": 0, "act": 0}

        def _scale_hook(name, factor):
            def _hook(_mod, _inp, out):
                hook_calls[name] += 1
                if isinstance(out, tuple):
                    return (out[0] * factor, *out[1:])
                return out * factor

            return _hook

        handles = [
            layer.input_layernorm.register_forward_hook(_scale_hook("in_norm", 0.5)),
            layer.post_attention_layernorm.register_forward_hook(
                _scale_hook("post_norm", 0.5)
            ),
            layer.mlp.act_fn.register_forward_hook(_scale_hook("act", 0.5)),
        ]
        try:
            out_ref, res_ref = _run(det=True)
            hook_calls = {k: 0 for k in hook_calls}
            seen_types.clear()
            out_hooked, res_hooked = _run(det=False)
            self.assertEqual(hook_calls, {"in_norm": 1, "post_norm": 1, "act": 1})
            for tag in ("qkv", "gate_up", "down"):
                self.assertEqual(seen_types[tag], torch.Tensor, tag)
            torch.testing.assert_close(out_hooked, out_ref, rtol=0, atol=0)
            torch.testing.assert_close(res_hooked, res_ref, rtol=0, atol=0)
        finally:
            for h in handles:
                h.remove()

        # 3. Removing hooks resumes fusion cleanly.
        seen_types.clear()
        _run(det=False)
        for tag in ("qkv", "gate_up", "down"):
            self.assertEqual(seen_types[tag], tuple, tag)

        # 4. Global PyTorch forward hooks must also bypass fusion and fire on all 3 modules.
        target_mods = {
            layer.input_layernorm: "in_norm",
            layer.post_attention_layernorm: "post_norm",
            layer.mlp.act_fn: "act",
        }
        global_calls = {"in_norm": 0, "post_norm": 0, "act": 0}

        def _global_hook(mod, _inp, out):
            tag = target_mods.get(mod)
            if tag is None:
                return out
            global_calls[tag] += 1
            if isinstance(out, tuple):
                return (out[0] * 0.5, *out[1:])
            return out * 0.5

        global_handle = torch.nn.modules.module.register_module_forward_hook(
            _global_hook
        )
        try:
            out_gref, res_gref = _run(det=True)
            global_calls = {k: 0 for k in global_calls}
            seen_types.clear()
            out_ghooked, res_ghooked = _run(det=False)
            self.assertEqual(global_calls, {"in_norm": 1, "post_norm": 1, "act": 1})
            for tag in ("qkv", "gate_up", "down"):
                self.assertEqual(seen_types[tag], torch.Tensor, tag)
            torch.testing.assert_close(out_ghooked, out_gref, rtol=0, atol=0)
            torch.testing.assert_close(res_ghooked, res_gref, rtol=0, atol=0)
        finally:
            global_handle.remove()

        seen_types.clear()
        _run(det=False)
        for tag in ("qkv", "gate_up", "down"):
            self.assertEqual(seen_types[tag], tuple, tag)


@unittest.skipUnless(get_device_sm() in (120, 121), "Dense block-FP8 fusion on SM120")
@mock.patch.object(fp8_utils, "FP8_GEMM_RUNNER_BACKEND", Fp8GemmRunnerBackend.CUTLASS)
class TestDenseSiluAndMulQuantSm120(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist()

    @torch.inference_mode()
    def test_sm120_tri_fusion_decoder_layer_parity_and_graph(self):
        from types import SimpleNamespace as NS

        from sglang.srt.layers.layer_boundary import layer_stack
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.models.llama import LlamaDecoderLayer
        from sglang.srt.models.qwen2 import Qwen2DecoderLayer
        from sglang.srt.models.qwen3 import Qwen3DecoderLayer
        from sglang.srt.runtime_context import get_exec

        config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        model_cfg = NS(
            hidden_size=512,
            intermediate_size=768,
            num_attention_heads=8,
            num_key_value_heads=8,
            head_dim=64,
            hidden_act="silu",
            rms_norm_eps=1e-6,
            max_position_embeddings=2048,
            rope_theta=10000.0,
            rope_scaling=None,
            attention_bias=False,
            bias=False,
            model_type="qwen3",
        )
        final_norm = RMSNorm(512, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)

        def _make_fb(m, mode):
            ids = torch.zeros(m, device="cuda", dtype=torch.int32)
            idx = torch.arange(m, device="cuda", dtype=torch.int32)
            lens = torch.ones(m, device="cuda", dtype=torch.int32)
            loc = torch.arange(m, device="cuda", dtype=torch.int64)
            fb = ForwardBatch(
                forward_mode=mode,
                batch_size=m,
                input_ids=ids,
                req_pool_indices=idx,
                seq_lens=lens,
                out_cache_loc=loc,
                seq_lens_sum=m,
            )
            residual_batch.start(fb)
            return fb

        torch.manual_seed(321)
        for layer_cls in (Qwen3DecoderLayer, Qwen2DecoderLayer, LlamaDecoderLayer):
            with set_default_torch_dtype(torch.bfloat16), layer_stack():
                layer = layer_cls(model_cfg, layer_id=0, quant_config=config).cuda()
            seen_types = {}

            def _wrap(tag, mod):
                orig = mod.forward

                def wrapped(inp, *a, **kw):
                    seen_types[tag] = type(inp)
                    return orig(inp, *a, **kw)

                mod.forward = wrapped

            with torch.no_grad():
                for lin in (
                    layer.self_attn.qkv_proj,
                    layer.self_attn.o_proj,
                    layer.mlp.gate_up_proj,
                    layer.mlp.down_proj,
                ):
                    w = (
                        torch.randn(
                            lin.weight.shape, device="cuda", dtype=torch.bfloat16
                        )
                        * 0.02
                    )
                    lin.weight.copy_(w.to(torch.float8_e4m3fn))
                    lin.weight_scale_inv.fill_(0.01)
                    lin.quant_method.process_weights_after_loading(lin)
            _wrap("qkv", layer.self_attn.qkv_proj)
            _wrap("gate_up", layer.mlp.gate_up_proj)
            _wrap("down", layer.mlp.down_proj)
            q_size = layer.self_attn.q_size
            layer.self_attn.forward = (
                lambda positions, hidden_states, forward_batch, _sa=layer.self_attn, _qs=q_size: (
                    _sa.o_proj(_sa.qkv_proj(hidden_states)[0][:, :_qs].contiguous())[0]
                )
            )

            for m, mode, expect_type in (
                (1, ForwardMode.DECODE, tuple),
                (3, ForwardMode.DECODE, tuple),
                (64, ForwardMode.EXTEND, tuple),
                (512, ForwardMode.EXTEND, torch.Tensor),
            ):
                x = torch.randn(m, 512, device="cuda", dtype=torch.bfloat16)
                pos = torch.arange(m, device="cuda", dtype=torch.int64)
                fb_fused = _make_fb(m, mode)
                seen_types.clear()
                out_fused = layer(pos, x.clone(), fb_fused)
                res_fused = residual_batch.final_norm(
                    out_fused, fb_fused, final_norm, skip_empty=True
                )
                for tag in ("qkv", "gate_up", "down"):
                    self.assertEqual(seen_types[tag], expect_type, (m, tag))

                with get_exec().deterministic.override(
                    enable_deterministic_inference=True
                ):
                    fb_ref = _make_fb(m, mode)
                    seen_types.clear()
                    out_ref = layer(pos, x.clone(), fb_ref)
                    res_ref = residual_batch.final_norm(
                        out_ref, fb_ref, final_norm, skip_empty=True
                    )
                    for tag in ("qkv", "gate_up", "down"):
                        self.assertEqual(seen_types[tag], torch.Tensor, tag)

                torch.testing.assert_close(res_fused, res_ref, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
