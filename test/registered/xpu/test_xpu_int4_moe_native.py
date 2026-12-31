import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization import moe_wna16
from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Config, MoeWNA16Method
from sglang.srt.runtime_context import get_exec, get_lora, get_parallel
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")

EXPERTS, HIDDEN, INTERMEDIATE, TOP_K = 8, 512, 256, 2
GPTQ_CONFIG = {
    "quant_method": "gptq",
    "bits": 4,
    "group_size": 128,
    "sym": True,
    "desc_act": False,
}
AWQ_CONFIG = {
    "quant_method": "awq",
    "bits": 4,
    "group_size": 128,
    "zero_point": True,
}


def _param(tensor):
    return torch.nn.Parameter(tensor, requires_grad=False)


def _load_checkpoint(
    layer, group_size, has_zp, names=("w13", "w2"), dtype=torch.bfloat16
):
    device = torch.device("xpu")
    dense = {}
    for name, (n, k) in (
        ("w13", (2 * INTERMEDIATE, HIDDEN)),
        ("w2", (HIDDEN, INTERMEDIATE)),
    ):
        if name not in names:
            continue
        codes = torch.randint(0, 16, (EXPERTS, n, k), device=device)
        scales = torch.rand(EXPERTS, n, k // group_size, device=device) * 0.02
        scales = (scales + 0.005).to(dtype)
        if has_zp:
            zeros = torch.randint(0, 16, scales.shape, device=device)
        else:
            zeros = torch.full(scales.shape, 8, device=device)
        tensors = {
            "qweight": (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8),
            "scales": scales,
        }
        if has_zp:
            tensors["qzeros"] = (zeros[:, 0::2] | (zeros[:, 1::2] << 4)).to(torch.uint8)
        for suffix, tensor in tensors.items():
            attr = f"{name}_{suffix}"
            if attr in layer._parameters:
                layer._parameters[attr].data.copy_(tensor)
            else:
                setattr(layer, attr, _param(tensor))
        dense[name] = (
            codes.float() - zeros.float().repeat_interleave(group_size, -1)
        ) * scales.float().repeat_interleave(group_size, -1)
    return dense


class TestMoeWNA16XPUKernelSelection(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())

    def _uses_native_kernel(self, supported=True, group_size=128, **runner_options):
        method = MoeWNA16Method(MoeWNA16Config.from_config(GPTQ_CONFIG))
        method.moe_runner_config = MoeRunnerConfig(**runner_options)
        with (
            mock.patch.object(moe_wna16, "is_xpu", return_value=True),
            mock.patch.object(
                moe_wna16, "get_moe_runner_backend", return_value=MoeRunnerBackend.AUTO
            ),
            mock.patch.object(
                moe_wna16, "_xpu_int4_moe_kernel_supported", return_value=supported
            ),
        ):
            return method._use_xpu_int4_kernel(SimpleNamespace(group_size=group_size))

    def test_selects_native_kernel_for_gated_silu(self):
        self.assertTrue(self._uses_native_kernel())

    def test_falls_back_on_unsupported_device(self):
        self.assertFalse(self._uses_native_kernel(supported=False))

    def test_falls_back_for_unsupported_group_size(self):
        for group_size in (16, 512):
            with self.subTest(group_size=group_size):
                self.assertFalse(self._uses_native_kernel(group_size=group_size))

    def test_falls_back_for_unsupported_runner_options(self):
        for options in (
            {"is_gated": False},
            {"apply_router_weight_on_input": True},
            {"no_combine": True},
            {"gemm1_alpha": 1.702},
            {"gemm1_beta": 1.0},
            {"gemm1_clamp_limit": 7.0},
            {"swiglu_limit": 7.0},
        ):
            with self.subTest(**options):
                self.assertFalse(self._uses_native_kernel(**options))

    def test_falls_back_for_lora_paged_experts_and_eplb(self):
        for flags, options in (
            (get_lora(), {"enable_lora": True}),
            (get_lora(), {"lora_paths": ["adapter"]}),
            (get_exec().moe, {"enable_paged_experts": True}),
            (get_exec().moe, {"enable_eplb": True}),
        ):
            with self.subTest(**options), flags.override(**options):
                self.assertFalse(self._uses_native_kernel())

    def test_falls_back_beyond_16_experts_per_token(self):
        self.assertTrue(self._uses_native_kernel(top_k=16))
        self.assertFalse(self._uses_native_kernel(top_k=17))


@unittest.skipUnless(
    torch.xpu.is_available() and moe_wna16._xpu_int4_moe_kernel_supported(),
    "needs an Intel GPU supported by the sgl-kernel-xpu int4 MoE kernel",
)
class TestMoeWNA16XPUNativeInt4(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        tp_group = SimpleNamespace(world_size=1, device=torch.device("xpu"))
        enter_scope(self, get_parallel().override(tp_group=tp_group))

    @contextmanager
    def _native(
        self,
        method,
        layer,
        lora=False,
        dtype=torch.bfloat16,
        backend=MoeRunnerBackend.AUTO,
    ):
        with (
            mock.patch.object(
                moe_wna16, "get_moe_runner_backend", return_value=backend
            ),
            get_lora().override(enable_lora=lora),
        ):
            method.create_moe_runner(
                layer,
                MoeRunnerConfig(
                    num_experts=EXPERTS,
                    num_local_experts=EXPERTS,
                    hidden_size=HIDDEN,
                    intermediate_size_per_partition=INTERMEDIATE,
                    top_k=TOP_K,
                    params_dtype=dtype,
                    activation="silu",
                    is_gated=True,
                    inplace=False,
                ),
            )
            yield

    def _run(
        self,
        quant_config,
        group_size,
        has_zp,
        drop_slots=False,
        tokens=16,
        lora=False,
        strided=False,
        postprocess_twice=False,
        reload=None,
        dtype=torch.bfloat16,
    ):
        device = torch.device("xpu")
        torch.manual_seed(0)
        method = MoeWNA16Method(MoeWNA16Config.from_config(quant_config))
        layer = torch.nn.Module()
        layer.group_size = group_size
        dense = _load_checkpoint(layer, group_size, has_zp, dtype=dtype)

        with self._native(method, layer, lora=lora, dtype=dtype):
            method.process_weights_after_loading(layer)
            if postprocess_twice:
                method.process_weights_after_loading(layer)
            if reload is not None:
                method.restore_weights_before_loading(layer)
                dense.update(_load_checkpoint(layer, group_size, has_zp, reload, dtype))
                method.process_weights_after_loading(layer)

            width = 2 * HIDDEN if strided else HIDDEN
            x = torch.randn(tokens, width, device=device, dtype=dtype) * 0.5
            if strided:
                x = x[:, ::2]
            logits = torch.randn(tokens, EXPERTS, device=device)
            weights, ids = torch.topk(torch.softmax(logits, -1), TOP_K, dim=-1)
            weights = weights / weights.sum(-1, keepdim=True)
            if drop_slots:
                ids[::3, 1] = -1
            dispatch_output = StandardDispatchOutput(
                hidden_states=x,
                hidden_states_scale=None,
                topk_output=StandardTopKOutput(weights, ids.to(torch.int32), logits),
            )
            if lora:
                quant_info = method.get_triton_quant_info(layer)
                output = method.runner.run(dispatch_output, quant_info).hidden_states
            else:
                output = method.apply(layer, dispatch_output).hidden_states
                if has_zp:
                    quant_info = method.get_triton_quant_info(layer)
                    triton = method.runner.run(dispatch_output, quant_info)
                    if tokens:
                        agreement = (
                            triton.hidden_states.float() - output.float()
                        ).norm() / output.float().norm()
                        self.assertLess(float(agreement), 2e-2)
                else:
                    with self.assertRaises(RuntimeError):
                        method.get_triton_quant_info(layer)

        if tokens == 0:
            self.assertEqual(tuple(output.shape), (0, HIDDEN))
            return
        expected = torch.zeros(tokens, HIDDEN, device=device)
        for t in range(tokens):
            for j in range(TOP_K):
                e = int(ids[t, j])
                if e < 0:
                    continue
                gate_up = dense["w13"][e] @ x[t].float()
                act = F.silu(gate_up[:INTERMEDIATE]) * gate_up[INTERMEDIATE:]
                expected[t] += float(weights[t, j]) * (dense["w2"][e] @ act)
        error = (output.float() - expected).norm() / expected.norm()
        self.assertLess(float(error), 2e-2)

    def test_gptq_symmetric(self):
        for group_size in (32, 64, 128, 256):
            with self.subTest(group_size=group_size):
                self._run(
                    {
                        "quant_method": "gptq",
                        "bits": 4,
                        "group_size": group_size,
                        "sym": True,
                        "desc_act": False,
                    },
                    group_size,
                    has_zp=False,
                )

    def test_awq_zero_point(self):
        for group_size in (32, 64, 128, 256):
            with self.subTest(group_size=group_size):
                self._run(
                    {
                        "quant_method": "awq",
                        "bits": 4,
                        "group_size": group_size,
                        "zero_point": True,
                    },
                    group_size,
                    has_zp=True,
                )

    def test_skips_dropped_expert_slots(self):
        self._run(GPTQ_CONFIG, 128, has_zp=False, drop_slots=True)

    def test_empty_batch(self):
        self._run(GPTQ_CONFIG, 128, has_zp=False, tokens=0)

    def test_strided_hidden_states(self):
        self._run(GPTQ_CONFIG, 128, has_zp=False, strided=True)

    def test_lora_keeps_triton_weight_layout(self):
        for config, has_zp in (
            (GPTQ_CONFIG, False),
            (
                {
                    "quant_method": "awq",
                    "bits": 4,
                    "group_size": 128,
                    "zero_point": True,
                },
                True,
            ),
        ):
            with self.subTest(has_zp=has_zp):
                self._run(config, 128, has_zp=has_zp, lora=True)

    def test_postprocess_is_idempotent(self):
        for config, has_zp in ((GPTQ_CONFIG, False), (AWQ_CONFIG, True)):
            with self.subTest(has_zp=has_zp):
                self._run(config, 128, has_zp=has_zp, postprocess_twice=True)

    def test_restore_returns_checkpoint_layout(self):
        for config, has_zp in ((GPTQ_CONFIG, False), (AWQ_CONFIG, True)):
            with self.subTest(has_zp=has_zp):
                torch.manual_seed(0)
                method = MoeWNA16Method(MoeWNA16Config.from_config(config))
                layer = torch.nn.Module()
                layer.group_size = 128
                _load_checkpoint(layer, 128, has_zp)
                names = ["w13_qweight", "w2_qweight"]
                if has_zp:
                    names += ["w13_qzeros", "w2_qzeros"]
                params = {name: getattr(layer, name) for name in names}
                checkpoint = {name: p.detach().clone() for name, p in params.items()}
                with self._native(method, layer):
                    method.process_weights_after_loading(layer)
                    method.restore_weights_before_loading(layer)
                    method.restore_weights_before_loading(layer)
                for name in names:
                    self.assertIs(getattr(layer, name), params[name])
                    self.assertTrue(torch.equal(getattr(layer, name), checkpoint[name]))

    def test_reload_after_restore(self):
        for config, has_zp in ((GPTQ_CONFIG, False), (AWQ_CONFIG, True)):
            for names in (("w13", "w2"), ("w2",)):
                with self.subTest(has_zp=has_zp, reloaded=names):
                    self._run(config, 128, has_zp=has_zp, reload=names)

    def test_fp16_activations(self):
        for config, has_zp in ((GPTQ_CONFIG, False), (AWQ_CONFIG, True)):
            with self.subTest(has_zp=has_zp):
                self._run(config, 128, has_zp=has_zp, dtype=torch.float16)

    def _processed_layer(self, config, has_zp, backend=MoeRunnerBackend.AUTO):
        method = MoeWNA16Method(MoeWNA16Config.from_config(config))
        layer = torch.nn.Module()
        layer.group_size = 128
        _load_checkpoint(layer, 128, has_zp)
        checkpoint = layer.w13_qweight.detach().clone()
        with self._native(method, layer, backend=backend):
            method.process_weights_after_loading(layer)
        return method, layer, checkpoint

    def _dispatch(self, tokens=8):
        device = torch.device("xpu")
        x = torch.randn(tokens, HIDDEN, device=device, dtype=torch.bfloat16) * 0.5
        logits = torch.randn(tokens, EXPERTS, device=device)
        weights, ids = torch.topk(torch.softmax(logits, -1), TOP_K, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        return StandardDispatchOutput(
            hidden_states=x,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(weights, ids.to(torch.int32), logits),
        )

    def test_zero_point_buffers_keep_their_address(self):
        torch.manual_seed(0)
        method, layer, _ = self._processed_layer(AWQ_CONFIG, True)
        names = ("w13_xpu_zp", "w2_xpu_zp")
        buffers = {n: getattr(layer, n) for n in names}
        pointers = {n: b.data_ptr() for n, b in buffers.items()}
        before = {n: b.clone() for n, b in buffers.items()}
        with self._native(method, layer):
            method.restore_weights_before_loading(layer)
            _load_checkpoint(layer, 128, True)
            method.process_weights_after_loading(layer)
        for name, buffer in buffers.items():
            self.assertIs(getattr(layer, name), buffer)
            self.assertEqual(buffer.data_ptr(), pointers[name])
            self.assertFalse(torch.equal(buffer, before[name]))
            self.assertIn(name, layer.state_dict())
            self.assertNotIn(name, dict(layer.named_parameters()))

    def test_state_dict_load_after_processing(self):
        torch.manual_seed(0)
        method, layer, _ = self._processed_layer(AWQ_CONFIG, True)
        saved = {k: v.clone() for k, v in layer.state_dict().items()}
        dispatch_output = self._dispatch()
        with self._native(method, layer):
            expected = method.apply(layer, dispatch_output).hidden_states
        fresh_method = MoeWNA16Method(MoeWNA16Config.from_config(AWQ_CONFIG))
        fresh = torch.nn.Module()
        fresh.group_size = 128
        _load_checkpoint(fresh, 128, True)
        for name in ("w13_qzeros", "w2_qzeros"):
            getattr(fresh, name).data.zero_()
        with self._native(fresh_method, fresh):
            fresh_method.process_weights_after_loading(fresh)
            for name, tensor in fresh.state_dict().items():
                tensor.copy_(saved[name])
            output = fresh_method.apply(fresh, dispatch_output).hidden_states
        self.assertTrue(torch.equal(output, expected))

    def test_loader_keeps_repacked_layout_without_restore(self):
        torch.manual_seed(0)
        layer = SimpleNamespace(
            quant_config=SimpleNamespace(
                has_zp=False, linear_quant_method="gptq", weight_bits=4
            ),
            moe_tp_rank=0,
            intermediate_size_per_partition=INTERMEDIATE,
            group_size_div_factor=1,
        )
        checkpoint = torch.randint(
            -(2**31), 2**31 - 1, (HIDDEN // 8, INTERMEDIATE), dtype=torch.int32
        )
        received = []

        def base_loader(param, loaded_weight, *args):
            received.append(loaded_weight.cpu())

        loader = MoeWNA16Method.get_weight_loader(layer, base_loader)
        for repacked in (False, True):
            layer._xpu_int4_repacked = repacked
            loader(None, checkpoint, "experts.w13_qweight", "w1", 0)
        raw, while_repacked = received
        self.assertTrue(torch.equal(while_repacked, raw ^ 0x88))

    def test_kernel_choice_is_made_once(self):
        import sgl_kernel

        for first, later in (
            (MoeRunnerBackend.AUTO, MoeRunnerBackend.TRITON),
            (MoeRunnerBackend.TRITON, MoeRunnerBackend.AUTO),
        ):
            with self.subTest(first=first.value, later=later.value):
                torch.manual_seed(0)
                method, layer, checkpoint = self._processed_layer(
                    GPTQ_CONFIG, False, first
                )
                native = first == MoeRunnerBackend.AUTO
                with (
                    self._native(method, layer, backend=later),
                    mock.patch.object(
                        sgl_kernel, "fused_experts", wraps=sgl_kernel.fused_experts
                    ) as fused_experts,
                ):
                    method.process_weights_after_loading(layer)
                    method.apply(layer, self._dispatch())
                self.assertEqual(layer._xpu_int4_native, native)
                self.assertEqual(fused_experts.called, native)
                self.assertEqual(torch.equal(layer.w13_qweight, checkpoint), not native)


if __name__ == "__main__":
    unittest.main()
