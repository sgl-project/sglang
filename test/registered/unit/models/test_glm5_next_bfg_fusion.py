import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm import _prefer_torch_rowwise_fp8
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models import glm5_next
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.weight_cache.protocol import (
    UnsupportedQuantForIPCError,
    check_ipc_quant_support,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

PREFIX = "model.layers.0.self_attn"
QKV = ("q_proj", "k_proj", "v_proj")
BFG = ("b_proj", "f_a_proj", "g_a_proj", "f_b_proj", "g_b_proj")
KDA_FP8_INPUT_MODULES = ("qkv_proj", "f_a_proj", "g_a_proj")
KDA_FP8_ALL_MODULES = ",".join(KDA_FP8_INPUT_MODULES + ("o_proj",))


class MockQuantizedLinearMethod:
    """Keep dense storage so the test isolates routing and checkpoint loading."""

    create_weights = UnquantizedLinearMethod.create_weights

    def apply(self, layer, x, bias=None):
        return F.linear(x, layer.weight, bias)


class MockFp8Config:
    def __init__(self, ignored):
        self.ignored_layers = {f"{PREFIX}.{name}" for name in ignored}

    is_linear_unquantized = QuantizationConfig.is_linear_unquantized

    def get_name(self):
        return "fp8"

    def get_quant_method(self, layer, prefix):
        names = (
            [prefix.replace("qkv_proj", name) for name in QKV]
            if prefix.endswith(".qkv_proj")
            else [prefix]
        )
        if all(name in self.ignored_layers for name in names):
            return UnquantizedLinearMethod()
        return MockQuantizedLinearMethod()


def quark_mxfp4_config(excluded):
    """A Quark MXFP4 export that keeps `excluded` in BF16, named as the HF
    checkpoint names them and mapped the way the loader maps them."""
    from sglang.srt.layers.quantization.quark.quark import QuarkConfig

    mxfp4 = {"dtype": "fp4", "qscheme": "per_group", "group_size": 32}
    model = glm5_next.Glm5NextForConditionalGeneration
    quant = QuarkConfig.from_config(
        {
            "quant_method": "quark",
            "export": {"kv_cache_group": [], "pack_method": "reorder"},
            "global_quant_config": {
                "weight": {**mxfp4, "is_dynamic": False, "scale_format": "e8m0"},
                "input_tensors": {**mxfp4, "is_dynamic": True, "scale_format": "e8m0"},
                "output_tensors": None,
                "bias": None,
            },
            "layer_quant_config": {},
            "layer_type_quant_config": {},
            "exclude": [
                f"model.language_model.layers.0.self_attn.{name}" for name in excluded
            ],
            "packed_modules_mapping": dict(model.packed_modules_mapping),
        }
    )
    quant.apply_weight_name_mapper(model.hf_to_sglang_mapper)
    return quant


class TestGlm5NextBfgFusion(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float32)
        override = get_context().override_server_args(
            device="cpu", enable_lora=False, lora_paths=None
        )
        override.install()
        self.addCleanup(override.restore)
        patcher = patch.object(
            UnquantizedLinearMethod,
            "apply",
            MockQuantizedLinearMethod.apply,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    @torch.no_grad()
    def test_projection_loading_matches_unfused_reference(self):
        torch.manual_seed(42)
        hidden, heads, dim = 16, 4, 8
        shapes = {name: (heads * dim, hidden) for name in QKV}
        shapes.update(
            b_proj=(heads, hidden),
            f_a_proj=(dim, hidden),
            g_a_proj=(dim, hidden),
            f_b_proj=(heads * dim, dim),
            g_b_proj=(heads * dim, dim),
        )
        weights = {name: torch.randn(shape) for name, shape in shapes.items()}
        x = torch.randn(7, hidden)
        for ignored, expected_route in (
            (QKV + BFG, (True, False)),
            (BFG, (False, True)),
            ((), (False, False)),
        ):
            for attn_tp, rank in ((1, 0), (2, 0), (2, 1)):
                with (
                    self.subTest(route=expected_route, attn_tp=attn_tp, rank=rank),
                    get_parallel().override(
                        tp_size=4,
                        tp_rank=rank,
                        attn_tp_size=attn_tp,
                        attn_tp_rank=rank,
                        attn_dp_size=4 // attn_tp,
                        attn_dp_rank=0,
                        attn_cp_size=1,
                        attn_cp_rank=0,
                        moe_tp_size=4,
                    ),
                ):
                    quant = MockFp8Config(ignored)
                    attention = glm5_next.Glm5NextLinearAttention(
                        layer_idx=0,
                        hidden_size=hidden,
                        config=SimpleNamespace(
                            linear_attn_config={
                                "head_dim": dim,
                                "num_heads": heads,
                                "short_conv_kernel_size": 4,
                            }
                        ),
                        quant_config=quant,
                        prefix=PREFIX,
                    )
                    self.assertEqual(
                        (attention.do_fuse_qkvbfg, attention.fuse_bfg), expected_route
                    )
                    for parameter in attention.parameters():
                        parameter.fill_(torch.nan)
                    model = SimpleNamespace(
                        config=SimpleNamespace(n_routed_experts=0),
                        num_fused_shared_experts=0,
                        quant_config=quant,
                        named_parameters=lambda: (
                            (f"{PREFIX}.{name}", param)
                            for name, param in attention.named_parameters()
                        ),
                    )
                    with patch.object(
                        glm5_next.DeepseekV2WeightLoaderMixin, "post_load_weights"
                    ):
                        glm5_next.Glm5NextForConditionalGeneration.load_weights(
                            model,
                            [
                                (f"{PREFIX}.{name}.weight", w)
                                for name, w in weights.items()
                            ],
                        )

                    def linear(value, name):
                        weight = weights[name]
                        if name not in ("f_a_proj", "g_a_proj"):
                            weight = weight.chunk(attn_tp, dim=0)[rank]
                        return F.linear(value, weight)

                    expected = (
                        torch.cat([linear(x, name) for name in QKV], dim=-1),
                        linear(x, "b_proj"),
                        linear(linear(x, "f_a_proj"), "f_b_proj"),
                        linear(linear(x, "g_a_proj"), "g_b_proj"),
                    )
                    forward = (
                        attention.forward_qkvbfg_fused
                        if attention.do_fuse_qkvbfg
                        else attention.forward_qkvbfg
                    )
                    for actual, reference in zip(forward(x, None), expected):
                        torch.testing.assert_close(
                            actual, reference, atol=1e-5, rtol=1e-5
                        )


def kda_fp8_modules(value, fp8_gemm=True, capability=(9, 0)):
    with (
        envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(value),
        patch.object(glm5_next, "cutlass_fp8_supported", return_value=fp8_gemm),
        patch.object(glm5_next, "get_device_capability", return_value=capability),
    ):
        return glm5_next._kda_fp8_modules()


class TestGlm5NextKdaFp8Switch(CustomTestCase):
    """SGLANG_OPT_GLM53_KDA_PTPC_MODULES parsing and wiring; the FP8 numerics run on
    GPU in test/registered/kernels/ops/gemm/test_glm53_kda_fp8_projection.py."""

    def setUp(self):
        super().setUp()
        self.enterContext(envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(""))
        override = get_context().override_server_args(
            device="cpu", enable_lora=False, lora_paths=None
        )
        override.install()
        self.addCleanup(override.restore)
        self.enterContext(
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_dp_size=1,
                attn_dp_rank=0,
                attn_cp_size=1,
                attn_cp_rank=0,
                moe_tp_size=1,
            )
        )

    def build(self, modules, quant_config=None):
        with (
            envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(modules),
            patch.object(glm5_next, "cutlass_fp8_supported", return_value=True),
            patch.object(glm5_next, "get_device_capability", return_value=(9, 0)),
        ):
            return glm5_next.Glm5NextLinearAttention(
                layer_idx=0,
                hidden_size=16,
                config=SimpleNamespace(
                    linear_attn_config={
                        "head_dim": 8,
                        "num_heads": 4,
                        "short_conv_kernel_size": 4,
                    }
                ),
                quant_config=quant_config,
                prefix=PREFIX,
            )

    def test_input_projections_switch_together(self):
        # The fused input projection is one GEMM, so its parts cannot differ in dtype.
        self.assertEqual(
            kda_fp8_modules(KDA_FP8_ALL_MODULES),
            set(KDA_FP8_INPUT_MODULES) | {"o_proj"},
        )
        self.assertEqual(kda_fp8_modules("o_proj"), {"o_proj"})
        for partial in ("qkv_proj", "qkv_proj,f_a_proj", "g_a_proj,o_proj"):
            with (
                self.subTest(partial=partial),
                self.assertRaisesRegex(ValueError, "together"),
            ):
                kda_fp8_modules(partial)

    def test_switch_logs_once_that_it_is_experimental(self):
        glm5_next._warn_kda_fp8_experimental.cache_clear()
        with self.assertLogs(glm5_next.logger, "WARNING") as logs:
            for _ in range(2):  # the check runs for every KDA layer
                kda_fp8_modules("o_proj")
        self.assertEqual(len(logs.records), 1)
        self.assertIn("experimental", logs.output[0])

    def test_rejects_unknown_module_and_gpus_other_than_hopper(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            kda_fp8_modules("in_proj")
        with self.assertRaisesRegex(ValueError, "Hopper"):
            kda_fp8_modules("o_proj", fp8_gemm=False)
        for capability in ((8, 9), (10, 0), (12, 0)):
            with (
                self.subTest(capability=capability),
                self.assertRaisesRegex(ValueError, "Hopper"),
            ):
                kda_fp8_modules("o_proj", capability=capability)
        with (
            envs.SGLANG_FORCE_FP8_MARLIN.override(True),
            self.assertRaisesRegex(ValueError, "SGLANG_FORCE_FP8_MARLIN"),
        ):
            kda_fp8_modules("o_proj")
        self.assertEqual(kda_fp8_modules("", fp8_gemm=False), frozenset())

    def test_switch_selects_the_fp8_method_per_projection(self):
        for modules, in_fp8, o_fp8 in (
            ("", False, False),
            ("o_proj", False, True),
            (",".join(KDA_FP8_INPUT_MODULES), True, False),
            (KDA_FP8_ALL_MODULES, True, True),
        ):
            with self.subTest(modules=modules):
                attention = self.build(modules)
                for layer, fp8 in (
                    (attention.fused_qkvbfg_a_proj, in_fp8),
                    (attention.o_proj, o_fp8),
                ):
                    expected = (
                        glm5_next._KdaFp8LinearMethod
                        if fp8
                        else UnquantizedLinearMethod
                    )
                    self.assertIs(type(layer.quant_method), expected)

    def test_fp8_checkpoint_keeps_the_bf16_projections_for_the_switch(self):
        # GLM-5.3-Flash's block-FP8 checkpoint lists the KDA projections as unquantized.
        attention = self.build(
            KDA_FP8_ALL_MODULES, MockFp8Config(QKV + BFG + ("o_proj",))
        )
        for layer in (attention.fused_qkvbfg_a_proj, attention.o_proj):
            self.assertIs(type(layer.quant_method), glm5_next._KdaFp8LinearMethod)
        with self.assertRaisesRegex(ValueError, "needs a BF16 o_proj"):
            self.build("o_proj", MockFp8Config(QKV + BFG))

    def test_unsupported_loads_and_runtime_modes_are_rejected(self):
        # These load formats copy processed tensors into parameters built from the
        # checkpoint; a transfer-engine seed serves its FP8 tensors to such peers.
        cases = [
            ({"load_format": fmt}, fmt)
            for fmt in ("remote_instance", "sharded_state", "presharded", "remote")
        ]
        cases.append(
            (
                {"remote_instance_weight_loader_start_seed_via_transfer_engine": True},
                "transfer-engine",
            )
        )
        # Elastic EP reloads lost experts from disk and ignores the update's refusal.
        cases.append(({"elastic_ep_backend": "mooncake"}, "elastic-ep-backend"))
        # The FP8 path picks its kernel by token count.
        cases.append(
            ({"enable_deterministic_inference": True}, "deterministic-inference")
        )
        for args, error in cases:
            with self.subTest(**args):
                override = get_context().override_server_args(
                    device="cpu", enable_lora=False, lora_paths=None, **args
                )
                override.install()
                self.addCleanup(override.restore)
                with self.assertRaisesRegex(ValueError, error):
                    kda_fp8_modules("o_proj")
                self.assertEqual(kda_fp8_modules(""), frozenset())

    def test_unfused_input_projection_is_rejected(self):
        # A quant config that quantizes the input projections turns the fusion off.
        with self.assertRaisesRegex(ValueError, "fused"):
            self.build(KDA_FP8_ALL_MODULES, MockFp8Config(("o_proj",)))

    def test_lora_is_rejected(self):
        override = get_context().override_server_args(enable_lora=True)
        override.install()
        self.addCleanup(override.restore)
        with self.assertRaisesRegex(ValueError, "LoRA"):
            kda_fp8_modules("o_proj")
        self.assertEqual(kda_fp8_modules(""), frozenset())
        # As in _can_fuse_proj, adapter paths alone count as LoRA.
        with (
            patch.object(
                glm5_next,
                "get_lora",
                return_value=SimpleNamespace(enable_lora=False, lora_paths=["adapter"]),
            ),
            self.assertRaisesRegex(ValueError, "LoRA"),
        ):
            kda_fp8_modules("o_proj")

    def test_fp8_scaled_mm_keeps_the_aot_kernel_below_8192_rows(self):
        # _apply_dynamic_per_token calls the AOT kernel directly below 8192 rows, where
        # fp8_scaled_mm never prefers torch._scaled_mm.
        cuda = torch.device("cuda", 0)

        def tensor(shape, stride, dtype):
            # The predicate reads only metadata, so CUDA tensors are described, not allocated.
            return SimpleNamespace(
                shape=shape,
                ndim=len(shape),
                stride=lambda dim: stride[dim],
                dtype=dtype,
                device=cuda,
                is_contiguous=lambda: stride[-1] == 1,
                numel=lambda: shape[0] * shape[1],
            )

        def prefers_torch(m, n=24896, k=4096):
            return _prefer_torch_rowwise_fp8(
                tensor((m, k), (k, 1), torch.float8_e4m3fn),
                tensor((k, n), (1, k), torch.float8_e4m3fn),
                tensor((m, 1), (1, 1), torch.float32),
                tensor((n, 1), (1, 1), torch.float32),
                torch.bfloat16,
                None,
            )

        self.assertTrue(prefers_torch(8192))
        for n, k in ((24896, 4096), (6416, 4096), (3344, 4096), (4096, 8192)):
            with self.subTest(n=n, k=k):
                self.assertFalse(prefers_torch(8191, n, k))

    def test_ipc_weight_cache_is_rejected(self):
        # The checkpoint's quant config passes the allowlist, but the switch
        # quantizes its BF16 KDA projections at load.
        with envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override("o_proj"):
            for where in ("daemon", "client"):
                with (
                    self.subTest(where=where),
                    self.assertRaisesRegex(
                        UnsupportedQuantForIPCError, "SGLANG_OPT_GLM53_KDA_PTPC"
                    ),
                ):
                    check_ipc_quant_support(
                        "fp8", {"weight_block_size": [128, 128]}, where=where
                    )


class TestGlm5NextKdaCpTransport(CustomTestCase):
    """Tests for KDA CP o_proj AllToAll transport optimization."""

    def setUp(self):
        super().setUp()
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float32)
        self.enterContext(envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(""))
        self.enterContext(envs.SGLANG_OPT_KDA_CP_O_PROJ_ALLTOALL.override(False))
        override = get_context().override_server_args(
            device="cpu", enable_lora=False, lora_paths=None
        )
        override.install()
        self.addCleanup(override.restore)

    def test_feature_gating(self):
        base_parallel = dict(
            tp_size=16,
            tp_rank=0,
            attn_dp_size=1,
            attn_dp_rank=0,
            attn_cp_size=16,
            attn_cp_rank=0,
            attn_tp_size=1,
            attn_tp_rank=0,
            moe_ep_size=16,
            moe_dp_size=1,
            moe_tp_size=1,
            enable_prefill_cp=True,
            cp_strategy="interleave",
            cp_decode_attn_mode=None,
            enable_attn_tp_input_scattered=False,
            enable_cp_tp_group_sharing=True,
        )
        # Off by default
        with (
            patch.object(glm5_next, "is_npu", return_value=True),
            get_parallel().override(**base_parallel),
        ):
            self.assertFalse(glm5_next._kda_cp_o_proj_alltoall_enabled())

        # Flag on: CP16 supported; non-NPU, attn_dp>1, and cp=1 gated out
        with envs.SGLANG_OPT_KDA_CP_O_PROJ_ALLTOALL.override(True):
            with (
                patch.object(glm5_next, "is_npu", return_value=True),
                get_parallel().override(**base_parallel),
            ):
                self.assertTrue(glm5_next._kda_cp_o_proj_alltoall_enabled())

            for bad_load_format in (
                "remote_instance",
                "sharded_state",
                "presharded",
                "remote",
            ):
                with self.subTest(load_format=bad_load_format):
                    fmt_override = get_context().override_server_args(
                        device="cpu",
                        load_format=bad_load_format,
                        enable_lora=False,
                        lora_paths=None,
                    )
                    fmt_override.install()
                    try:
                        with (
                            patch.object(glm5_next, "is_npu", return_value=True),
                            get_parallel().override(**base_parallel),
                        ):
                            self.assertFalse(
                                glm5_next._kda_cp_o_proj_alltoall_enabled()
                            )
                    finally:
                        fmt_override.restore()

            te_override = get_context().override_server_args(
                device="cpu",
                load_format="auto",
                remote_instance_weight_loader_start_seed_via_transfer_engine=True,
                enable_lora=False,
                lora_paths=None,
            )
            te_override.install()
            try:
                with (
                    patch.object(glm5_next, "is_npu", return_value=True),
                    get_parallel().override(**base_parallel),
                ):
                    self.assertFalse(glm5_next._kda_cp_o_proj_alltoall_enabled())
            finally:
                te_override.restore()

            with (
                patch.object(glm5_next, "is_npu", return_value=False),
                get_parallel().override(**base_parallel),
            ):
                self.assertFalse(glm5_next._kda_cp_o_proj_alltoall_enabled())

            with (
                patch.object(glm5_next, "is_npu", return_value=True),
                get_parallel().override(
                    **{**base_parallel, "attn_dp_size": 2, "attn_cp_size": 8}
                ),
            ):
                self.assertFalse(glm5_next._kda_cp_o_proj_alltoall_enabled())

            with (
                patch.object(glm5_next, "is_npu", return_value=True),
                get_parallel().override(
                    **{
                        **base_parallel,
                        "tp_size": 1,
                        "moe_ep_size": 1,
                        "attn_cp_size": 1,
                    }
                ),
            ):
                self.assertFalse(glm5_next._kda_cp_o_proj_alltoall_enabled())

    def test_sharded_state_checkpoint_disables_alltoall_and_loads_cleanly(self):
        import os
        import tempfile

        from safetensors.torch import save_file

        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.layers.linear import RowParallelLinear
        from sglang.srt.model_loader.loader import ShardedStateLoader

        torch.manual_seed(7)
        cp_size, hidden, heads, dim = 4, 24, 8, 4
        cfg = SimpleNamespace(
            linear_attn_config={
                "head_dim": dim,
                "num_heads": heads,
                "short_conv_kernel_size": 4,
            }
        )
        parallel_kwargs = dict(
            tp_size=cp_size,
            tp_rank=0,
            pp_rank=0,
            attn_cp_size=cp_size,
            attn_cp_rank=0,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_dp_size=1,
            attn_dp_rank=0,
            moe_ep_size=cp_size,
            moe_dp_size=1,
            moe_tp_size=1,
            enable_prefill_cp=True,
            cp_strategy="interleave",
            cp_decode_attn_mode=None,
            enable_attn_tp_input_scattered=False,
            enable_cp_tp_group_sharing=True,
        )
        with (
            get_parallel().override(**parallel_kwargs),
            patch.object(glm5_next, "is_npu", return_value=True),
            patch.object(glm5_next, "linear_attn_parallel_group", return_value="tp"),
            patch.object(glm5_next, "linear_attn_tp_size", return_value=cp_size),
        ):
            saved = glm5_next.Glm5NextLinearAttention(
                layer_idx=0,
                hidden_size=hidden,
                config=cfg,
                quant_config=None,
                prefix=PREFIX,
                o_proj_alltoall=False,
            )
            with torch.no_grad():
                for param in saved.parameters():
                    param.copy_(torch.randn_like(param))
            saved_o_proj = saved.o_proj.weight.detach().clone()

        with tempfile.TemporaryDirectory() as tmpdir:
            loader = ShardedStateLoader(LoadConfig(load_format="sharded_state"))
            to_save = {
                k: v.detach().contiguous()
                for k, v in loader._filter_subtensors(saved.state_dict()).items()
            }
            save_file(to_save, os.path.join(tmpdir, "model-rank-0-part-0.safetensors"))

            override = get_context().override_server_args(
                device="cpu",
                load_format="sharded_state",
                enable_lora=False,
                lora_paths=None,
            )
            override.install()
            try:
                with (
                    envs.SGLANG_OPT_KDA_CP_O_PROJ_ALLTOALL.override(True),
                    get_parallel().override(**parallel_kwargs),
                    patch.object(glm5_next, "is_npu", return_value=True),
                    patch.object(
                        glm5_next, "linear_attn_parallel_group", return_value="tp"
                    ),
                    patch.object(
                        glm5_next, "linear_attn_tp_size", return_value=cp_size
                    ),
                ):
                    use_alltoall = glm5_next._kda_cp_o_proj_alltoall_enabled()
                    self.assertFalse(use_alltoall)
                    reloaded = glm5_next.Glm5NextLinearAttention(
                        layer_idx=0,
                        hidden_size=hidden,
                        config=cfg,
                        quant_config=None,
                        prefix=PREFIX,
                        o_proj_alltoall=use_alltoall,
                    )
                    reloaded.o_proj.weight.data.fill_(float("nan"))
                    self.assertIsInstance(reloaded.o_proj, RowParallelLinear)
                    self.assertEqual(reloaded.o_proj.weight.shape, saved_o_proj.shape)
                    loader._load_sharded_state_files(
                        reloaded, SimpleNamespace(is_lm_only=False), tmpdir, {}
                    )
                    self.assertTrue(torch.equal(reloaded.o_proj.weight, saved_o_proj))
            finally:
                override.restore()

    @torch.no_grad()
    def test_opt2_o_proj_alltoall_numerical_equivalence(self):
        from sglang.srt.layers.cp import base as cp_base
        from sglang.srt.layers.cp.interleave import (
            InterleaveCPStrategy,
        )
        from sglang.srt.layers.cp.padding import pad_logical_token_to_physical
        from sglang.srt.model_executor.forward_mode import ForwardMode

        torch.manual_seed(13)
        cp_size, hidden, heads, dim = 4, 24, 8, 4
        local_heads = heads // cp_size
        local_proj = local_heads * dim
        proj_size = heads * dim
        full_o_weight = torch.randn(hidden, proj_size)

        for seq_len in (13, 15):
            with self.subTest(seq_len=seq_len):
                strategy = InterleaveCPStrategy(cp_size=cp_size)
                with (
                    get_parallel().override(
                        tp_size=cp_size,
                        tp_rank=0,
                        attn_cp_size=cp_size,
                        attn_cp_rank=0,
                        attn_tp_size=1,
                        attn_tp_rank=0,
                        attn_dp_size=1,
                        attn_dp_rank=0,
                        moe_ep_size=cp_size,
                    ),
                    patch.object(cp_base, "_STRATEGY", strategy),
                ):
                    cp_meta = strategy.build_metadata(seq_len, None, [seq_len])
                    pad_logical_token_to_physical(cp_meta)

                gathered_rows = cp_size * max(cp_meta.per_rank_actual_token)
                local_rows = gathered_rows // cp_size
                seq_x = torch.randn(seq_len, hidden)

                # Reference RowParallelLinear across all cp_size ranks
                full_core_outs = [
                    torch.randn(1, seq_len, local_heads, dim) for _ in range(cp_size)
                ]
                ref_partials = []
                for r in range(cp_size):
                    with (
                        get_parallel().override(
                            tp_size=cp_size,
                            tp_rank=r,
                            attn_cp_size=cp_size,
                            attn_cp_rank=r,
                            attn_tp_size=1,
                            attn_tp_rank=0,
                            attn_dp_size=1,
                            attn_dp_rank=0,
                            moe_ep_size=cp_size,
                        ),
                        patch.object(glm5_next, "is_npu", return_value=True),
                        patch.object(
                            glm5_next, "linear_attn_parallel_group", return_value="tp"
                        ),
                        patch.object(
                            glm5_next, "linear_attn_tp_size", return_value=cp_size
                        ),
                    ):
                        ref_attn = glm5_next.Glm5NextLinearAttention(
                            layer_idx=0,
                            hidden_size=hidden,
                            config=SimpleNamespace(
                                linear_attn_config={
                                    "head_dim": dim,
                                    "num_heads": heads,
                                    "short_conv_kernel_size": 4,
                                }
                            ),
                            quant_config=None,
                            prefix=PREFIX,
                            o_proj_alltoall=False,
                        )
                        ref_attn.o_proj.weight_loader(
                            ref_attn.o_proj.weight, full_o_weight
                        )
                        flat_core = full_core_outs[r].squeeze(0).flatten(-2)
                        ref_partials.append(
                            torch.nn.functional.linear(
                                flat_core, ref_attn.o_proj.weight
                            )
                        )
                # Reference: reorder seq->rank_major per rank, reduce_scatter sum over head shards
                with patch.object(cp_base, "_STRATEGY", strategy):
                    fb0 = SimpleNamespace(
                        forward_mode=ForwardMode.EXTEND, attn_cp_metadata=cp_meta
                    )
                    reordered_partials = []
                    for r in range(cp_size):
                        with get_parallel().override(
                            tp_size=cp_size,
                            tp_rank=r,
                            attn_cp_size=cp_size,
                            attn_cp_rank=r,
                            attn_tp_size=1,
                            attn_tp_rank=0,
                            attn_dp_size=1,
                            attn_dp_rank=0,
                            moe_ep_size=cp_size,
                        ):
                            reordered_partials.append(
                                glm5_next._cp_interleave.cp_sequence_to_interleave_order(
                                    ref_partials[r], fb0, gathered_rows
                                )
                            )
                ref_sum_rank_major = torch.stack(reordered_partials, dim=0).sum(dim=0)

                # Test AllToAll replicated o_proj across all cp_size ranks
                opt_attns = []
                for r in range(cp_size):
                    with (
                        get_parallel().override(
                            tp_size=cp_size,
                            tp_rank=r,
                            attn_cp_size=cp_size,
                            attn_cp_rank=r,
                            attn_tp_size=1,
                            attn_tp_rank=0,
                            attn_dp_size=1,
                            attn_dp_rank=0,
                            moe_ep_size=cp_size,
                        ),
                        patch.object(glm5_next, "is_npu", return_value=True),
                        patch.object(
                            glm5_next, "linear_attn_parallel_group", return_value="tp"
                        ),
                        patch.object(
                            glm5_next, "linear_attn_tp_size", return_value=cp_size
                        ),
                    ):
                        a2a_attn = glm5_next.Glm5NextLinearAttention(
                            layer_idx=0,
                            hidden_size=hidden,
                            config=SimpleNamespace(
                                linear_attn_config={
                                    "head_dim": dim,
                                    "num_heads": heads,
                                    "short_conv_kernel_size": 4,
                                }
                            ),
                            quant_config=None,
                            prefix=PREFIX,
                            o_proj_alltoall=True,
                        )
                        a2a_attn.o_proj.weight_loader(
                            a2a_attn.o_proj.weight, full_o_weight
                        )
                        opt_attns.append(a2a_attn)

                # Step 1: capture send_buf on each rank before all_to_all_single
                fb_cp = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    logical_forward_mode=ForwardMode.EXTEND,
                    attn_cp_metadata=cp_meta,
                )
                # Independently derive rank-major send buffers (without calling production reorder)
                expected_send_bufs = []
                for r in range(cp_size):
                    flat_core = full_core_outs[r].squeeze(0).flatten(-2)
                    rank_slices = []
                    for dst in range(cp_size):
                        sl = flat_core[dst::cp_size]
                        if sl.shape[0] < local_rows:
                            sl = F.pad(sl, (0, 0, 0, local_rows - sl.shape[0]))
                        rank_slices.append(sl)
                    expected_send_bufs.append(torch.cat(rank_slices, dim=0))
                # Simulated all_to_all_single exchange matrix: [src_rank][dst_rank]
                recv_by_dst = [
                    torch.cat(
                        [
                            expected_send_bufs[src][
                                dst * local_rows : (dst + 1) * local_rows
                            ]
                            for src in range(cp_size)
                        ],
                        dim=0,
                    )
                    for dst in range(cp_size)
                ]

                captured_sends = []
                captured_composed_sends = []
                for r in range(cp_size):

                    def _mock_a2a(out, inp, _r=r, _log=captured_sends):
                        torch.testing.assert_close(
                            inp, expected_send_bufs[_r], atol=0, rtol=0
                        )
                        _log.append(_r)
                        out.copy_(recv_by_dst[_r])

                    mock_group = SimpleNamespace(all_to_all_single=_mock_a2a)
                    with (
                        get_parallel().override(
                            tp_size=cp_size,
                            tp_rank=r,
                            attn_cp_size=cp_size,
                            attn_cp_rank=r,
                            attn_tp_size=1,
                            attn_tp_rank=0,
                            attn_dp_size=1,
                            attn_dp_rank=0,
                            moe_ep_size=cp_size,
                            attn_cp_group=mock_group,
                        ),
                        patch.object(cp_base, "_STRATEGY", strategy),
                        patch.object(
                            opt_attns[r],
                            "forward_qkvbfg_fused",
                            return_value=(seq_x, seq_x, seq_x, seq_x),
                        ),
                        patch.object(
                            opt_attns[r].attn, "forward", return_value=full_core_outs[r]
                        ),
                        patch.object(
                            opt_attns[r].o_norm, "forward", side_effect=lambda x, _g: x
                        ),
                        patch.object(
                            glm5_next._cp_interleave,
                            "cp_interleave_to_sequence_order",
                            side_effect=lambda h, fb: h[:seq_len],
                        ),
                    ):
                        opt_attns[r].do_fuse_qkvbfg = False
                        with patch.object(
                            opt_attns[r],
                            "forward_qkvbfg",
                            return_value=(seq_x, seq_x, seq_x, seq_x),
                        ):
                            out_r = opt_attns[r].forward(
                                torch.zeros(gathered_rows, hidden), fb_cp
                            )
                    ref_r = ref_sum_rank_major[r * local_rows : (r + 1) * local_rows]
                    torch.testing.assert_close(out_r, ref_r, atol=1e-5, rtol=1e-5)

                    def _mock_a2a_composed(
                        out, inp, _r=r, _log=captured_composed_sends
                    ):
                        torch.testing.assert_close(
                            inp, expected_send_bufs[_r], atol=0, rtol=0
                        )
                        _log.append(_r)
                        out.copy_(recv_by_dst[_r])

                    composed_group = SimpleNamespace(
                        all_to_all_single=_mock_a2a_composed
                    )
                    # Also verify composing kda_cp_async_input_gather with o_proj_alltoall
                    with (
                        get_parallel().override(
                            tp_size=cp_size,
                            tp_rank=r,
                            attn_cp_size=cp_size,
                            attn_cp_rank=r,
                            attn_tp_size=1,
                            attn_tp_rank=0,
                            attn_dp_size=1,
                            attn_dp_rank=0,
                            moe_ep_size=cp_size,
                            attn_cp_group=composed_group,
                        ),
                        patch.object(cp_base, "_STRATEGY", strategy),
                        patch.object(
                            opt_attns[r],
                            "kda_cp_async_projection_weight",
                            return_value=None,
                        ),
                        patch.object(
                            glm5_next._cp_interleave,
                            "attn_cp_interleave_gather",
                            return_value=torch.zeros(gathered_rows, hidden),
                        ) as mock_gather,
                        patch.object(
                            opt_attns[r],
                            "forward_qkvbfg",
                            return_value=(seq_x, seq_x, seq_x, seq_x),
                        ),
                        patch.object(
                            opt_attns[r].attn, "forward", return_value=full_core_outs[r]
                        ),
                        patch.object(
                            opt_attns[r].o_norm, "forward", side_effect=lambda x, _g: x
                        ),
                        patch.object(
                            glm5_next._cp_interleave,
                            "cp_interleave_to_sequence_order",
                            side_effect=lambda h, fb: h[:seq_len],
                        ),
                    ):
                        opt_attns[r].kda_cp_async_input_gather = True
                        try:
                            out_composed = opt_attns[r].forward(
                                torch.zeros(local_rows, hidden), fb_cp
                            )
                        finally:
                            opt_attns[r].kda_cp_async_input_gather = False
                    mock_gather.assert_called_once()
                    torch.testing.assert_close(
                        out_composed, ref_r, atol=1e-5, rtol=1e-5
                    )
                self.assertEqual(captured_sends, list(range(cp_size)))
                self.assertEqual(captured_composed_sends, list(range(cp_size)))

        # Also test non-CP BatchVariant.ORDINARY fallback head-gather
        ord_tokens = 3
        ord_fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            logical_forward_mode=ForwardMode.DECODE,
            attn_cp_metadata=None,
        )
        full_head_tensor = torch.cat(
            [
                full_core_outs[src].squeeze(0).flatten(-2)[:ord_tokens]
                for src in range(cp_size)
            ],
            dim=0,
        )
        expected_ord = F.linear(
            full_head_tensor.view(cp_size, ord_tokens, local_proj)
            .transpose(0, 1)
            .reshape(ord_tokens, proj_size),
            full_o_weight,
        )
        with (
            get_parallel().override(
                tp_size=cp_size,
                tp_rank=0,
                attn_cp_size=cp_size,
                attn_cp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_dp_size=1,
                attn_dp_rank=0,
                moe_ep_size=cp_size,
            ),
            patch.object(
                glm5_next._cp_interleave,
                "attn_cp_all_gather_into_tensor",
                side_effect=lambda dst, _src: dst.copy_(full_head_tensor),
            ),
            patch.object(
                opt_attns[0],
                "forward_qkvbfg",
                return_value=(
                    torch.zeros(ord_tokens, hidden),
                    torch.zeros(ord_tokens, hidden),
                    torch.zeros(ord_tokens, hidden),
                    torch.zeros(ord_tokens, hidden),
                ),
            ),
            patch.object(
                opt_attns[0].attn,
                "forward",
                return_value=full_core_outs[0][:, :ord_tokens],
            ),
            patch.object(opt_attns[0].o_norm, "forward", side_effect=lambda x, _g: x),
        ):
            opt_attns[0].do_fuse_qkvbfg = False
            ord_out = opt_attns[0].forward(torch.zeros(ord_tokens, hidden), ord_fb)
        torch.testing.assert_close(ord_out, expected_ord, atol=1e-5, rtol=1e-5)

    def test_stage_facts_and_layer_stack_all_combinations(self):
        from sglang.srt.layers.layer_boundary import (
            BatchVariant,
            TokenAxis,
            append_stages,
            layer_stack,
        )
        from sglang.srt.layers.layer_boundary.facts import facts_of
        from sglang.test import boundary_fixtures as fixture

        cfg = SimpleNamespace(
            mhc=True,
            hc_mult=4,
            n_routed_experts=288,
            first_k_dense_replace=0,
            moe_layer_freq=1,
            is_kda_layer=lambda idx: idx % 4 != 3,
        )
        parallel = fixture.parallel_of(
            attn_dp=1,
            attn_tp=1,
            attn_cp=16,
            attn_dp_rank=0,
            attn_cp_rank=0,
            tp_rank=0,
            enable_prefill_cp=True,
            enable_cp_tp_group_sharing=True,
            cp_strategy="interleave",
            moe_dense_tp_size=1,
            moe_ep_size=16,
            moe_tp_size=1,
        )
        for o_a2a in (False, True):
            for async_in in (False, True):
                with self.subTest(o_a2a=o_a2a, async_in=async_in):
                    norm = fixture.Norm()
                    with (
                        fixture.planning(parallel, a2a=True, dsa_cp=True),
                        patch.object(
                            glm5_next, "kda_cp_async_tp_enabled", return_value=async_in
                        ),
                        patch.object(
                            glm5_next, "linear_attn_parallel_group", return_value="tp"
                        ),
                        layer_stack(),
                    ):
                        kda_facts = glm5_next.Glm5NextDecoderLayer.stage_facts(
                            cfg,
                            0,
                            kda_cp_o_proj_alltoall=o_a2a,
                        )

                        def _noop(*args, **kwargs):
                            return None

                        bound_mhc = glm5_next.MHCState(
                            hc_mult=cfg.hc_mult,
                            hc_attn_pre=_noop,
                            hc_ffn_pre=_noop,
                            hc_post=_noop,
                            hc_ffn_post_pre=None,
                            is_last_layer=False,
                        ).residual_ops()
                        attn_decl, ffn_decl = (
                            glm5_next.Glm5NextDecoderLayer.stage_facts(
                                cfg,
                                0,
                                mhc=bound_mhc,
                                kda_cp_o_proj_alltoall=o_a2a,
                            )
                        )
                        self.assertEqual(
                            [facts_of(d) for d in kda_facts],
                            [facts_of(attn_decl), facts_of(ffn_decl)],
                        )
                        self.assertEqual(attn_decl.gathers_attn_cp_input, async_in)
                        b_attn, b_ffn = append_stages(
                            (attn_decl, norm), (ffn_decl, norm)
                        )
                    self.assertIsNone(b_attn.declaration.row_transport)
                    cp_edge = b_attn.plan.edges[BatchVariant.CONTEXT_PARALLEL].outgoing
                    ord_edge = b_attn.plan.edges[BatchVariant.ORDINARY].outgoing
                    if o_a2a:
                        self.assertTrue(b_attn.declaration.output_complete)
                        self.assertTrue(b_attn.declaration.output_on_cp_shards)
                        self.assertIsNone(cp_edge.produced.group)
                        self.assertFalse(cp_edge.produced.always_partial)
                        self.assertIn(
                            TokenAxis.ATTN_CP, cp_edge.produced.layout.sharded
                        )
                        self.assertIsNone(ord_edge.produced.group)
                        self.assertFalse(ord_edge.produced.always_partial)
                    else:
                        self.assertFalse(b_attn.declaration.output_complete)
                        self.assertFalse(b_attn.declaration.output_on_cp_shards)
                        self.assertIsNotNone(cp_edge.produced.group)
                    self.assertIsNotNone(b_ffn.plan)


if __name__ == "__main__":
    unittest.main()
