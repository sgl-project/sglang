import sys
import types
import unittest
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends import flash_attn
from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import (
    FlashAttentionImpl,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import SDPAImpl
from sglang.multimodal_gen.runtime.layers.attention.selector import (
    _cached_get_attn_backend,
    component_attn_backend_context_manager,
    get_attn_backend,
)
from sglang.multimodal_gen.runtime.platforms.cuda import (
    CudaPlatformBase,
    _SageAttentionBackendResolver,
    _SpargeAttentionBackendResolver,
)
from sglang.multimodal_gen.runtime.platforms.interface import (
    AttentionBackendEnum,
    DeviceCapability,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase

SDPA_BACKEND_CLS_STR = (
    "sglang.multimodal_gen.runtime.layers.attention.backends.sdpa.SDPABackend"
)


class FakeCudaPlatform(CudaPlatformBase):
    is_sm120_device = False
    is_blackwell_device = False
    is_hopper_device = False
    supports_flash_attention = True
    device_capability = DeviceCapability(8, 0)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return "Fake CUDA device"

    @classmethod
    def is_sm120(cls):
        return cls.is_sm120_device

    @classmethod
    def is_blackwell(cls):
        return cls.is_blackwell_device

    @classmethod
    def is_hopper(cls):
        return cls.is_hopper_device

    @classmethod
    def has_device_capability(
        cls,
        capability: tuple[int, int] | int,
        device_id: int = 0,
    ) -> bool:
        return cls.supports_flash_attention

    @classmethod
    def get_device_capability(cls, device_id: int = 0):
        return cls.device_capability


class TestFlashInferFA2Selection(CustomTestCase):
    def test_default_fallback_and_explicit_override(self):
        """An optional model default must not swallow an explicit backend choice."""
        selector = "sglang.multimodal_gen.runtime.layers.attention.selector"
        fi = AttentionBackendEnum.FLASHINFER_FA2
        sdpa = AttentionBackendEnum.TORCH_SDPA
        module = ModuleType("flashinfer")
        module.single_prefill_with_kv_cache = Mock()
        server_args = ServerArgs.__new__(ServerArgs)
        server_args.attention_backend = None
        server_args._explicit_arg_names = set()
        self.addCleanup(_cached_get_attn_backend.cache_clear)
        with (
            patch(f"{selector}.get_global_server_args", return_value=server_args),
            patch(f"{selector}.get_global_forced_attn_backend", return_value=None),
            patch(
                "sglang.multimodal_gen.runtime.platforms.current_platform",
                FakeCudaPlatform,
            ),
            patch.object(
                FakeCudaPlatform, "_resolve_default_attn_backend", return_value=sdpa
            ),
        ):
            for capability, installed, dtype, explicit, expected in (
                ((12, 0), True, torch.bfloat16, None, fi),
                ((12, 1), True, torch.bfloat16, None, fi),
                ((12, 0), True, torch.bfloat16, sdpa, sdpa),
                ((12, 0), False, torch.bfloat16, None, sdpa),
                ((12, 0), True, torch.float32, None, sdpa),
                ((8, 0), True, torch.bfloat16, None, fi),
                ((8, 6), True, torch.float16, None, fi),
                ((8, 7), True, torch.bfloat16, None, fi),
                ((8, 0), True, torch.bfloat16, sdpa, sdpa),
                ((8, 0), False, torch.bfloat16, None, sdpa),
                ((8, 0), True, torch.float32, None, sdpa),
                ((8, 9), True, torch.bfloat16, None, fi),
                ((9, 0), True, torch.bfloat16, None, fi),
                ((10, 0), True, torch.bfloat16, None, fi),
                ((13, 0), True, torch.bfloat16, None, fi),
            ):
                with (
                    self.subTest(
                        capability=capability,
                        installed=installed,
                        dtype=dtype,
                        explicit=explicit,
                    ),
                    patch.object(
                        FakeCudaPlatform,
                        "device_capability",
                        DeviceCapability(*capability),
                    ),
                    patch.object(
                        FakeCudaPlatform, "is_sm120_device", capability[0] == 12
                    ),
                ):
                    _cached_get_attn_backend.cache_clear()
                    with patch.dict(
                        sys.modules, {"flashinfer": module if installed else None}
                    ):
                        backend = get_attn_backend(
                            128,
                            dtype,
                            supported_attention_backends={fi, sdpa},
                            default_attention_backend=fi,
                            selected_attention_backend=explicit,
                            is_cross_attention=True,
                        )
                    self.assertEqual(backend.get_enum(), expected)
            _cached_get_attn_backend.cache_clear()
            with (
                patch.dict(sys.modules, {"flashinfer": None}),
                patch.object(FakeCudaPlatform, "is_sm120_device", True),
            ):
                with self.assertRaisesRegex(ValueError, "flashinfer-python"):
                    get_attn_backend(128, torch.bfloat16, selected_attention_backend=fi)
            _cached_get_attn_backend.cache_clear()
            with (
                patch.dict(sys.modules, {"flashinfer": module}),
                patch.object(FakeCudaPlatform, "is_sm120_device", False),
                patch.object(
                    FakeCudaPlatform, "device_capability", DeviceCapability(8, 9)
                ),
            ):
                backend = get_attn_backend(
                    128, torch.bfloat16, selected_attention_backend=fi
                )
                self.assertEqual(backend.get_enum(), fi)


class TestCudaAttentionBackendSelection(unittest.TestCase):
    def setUp(self):
        FakeCudaPlatform.is_sm120_device = False
        FakeCudaPlatform.is_blackwell_device = False
        FakeCudaPlatform.is_hopper_device = False
        FakeCudaPlatform.supports_flash_attention = True
        FakeCudaPlatform.device_capability = DeviceCapability(8, 0)
        _cached_get_attn_backend.cache_clear()
        self.addCleanup(_cached_get_attn_backend.cache_clear)

    def resolve(
        self,
        selected_backend: AttentionBackendEnum | None,
        dtype: torch.dtype = torch.float16,
    ) -> str:
        return FakeCudaPlatform.get_attn_backend_cls_str(
            selected_backend=selected_backend,
            head_size=128,
            dtype=dtype,
        )

    def test_direct_torch_sdpa_selection(self):
        self.assertEqual(
            self.resolve(AttentionBackendEnum.TORCH_SDPA), SDPA_BACKEND_CLS_STR
        )

    def test_direct_aiter_selection(self):
        self.assertEqual(
            self.resolve(AttentionBackendEnum.AITER),
            "sglang.multimodal_gen.runtime.layers.attention.backends.aiter.AITerBackend",
        )

    def test_direct_cube_sparse_selection(self):
        self.assertEqual(
            self.resolve(AttentionBackendEnum.CUBE_SPARSE_ATTN),
            "sglang.multimodal_gen.runtime.layers.attention.backends."
            "cube_sparse_attn.CubeSparseAttentionBackend",
        )

    def test_blackwell_cube_selection_initializes_fa4_for_token_refiner(self):
        FakeCudaPlatform.is_blackwell_device = True
        module_name = (
            "sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn"
        )
        fake_flash_attn = ModuleType(module_name)
        fake_flash_attn.set_fa_ver = Mock()

        with patch.dict("sys.modules", {module_name: fake_flash_attn}):
            self.resolve(AttentionBackendEnum.CUBE_SPARSE_ATTN)

        fake_flash_attn.set_fa_ver.assert_called_once_with(4)

    def test_vsa_h3_on_sm120_initializes_fa4_for_token_refiner(self):
        FakeCudaPlatform.is_sm120_device = True
        FakeCudaPlatform.device_capability = DeviceCapability(12, 0)
        module = (
            "sglang.multimodal_gen.runtime.layers.attention.backends.h3.video_sparse"
        )
        with (
            patch.object(flash_attn, "set_fa_ver") as set_fa_ver,
            patch.dict(
                sys.modules,
                {module: SimpleNamespace(VideoSparseAttentionH3Backend=object)},
            ),
        ):
            self.assertEqual(
                self.resolve(AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3, torch.bfloat16),
                f"{module}.VideoSparseAttentionH3Backend",
            )
        set_fa_ver.assert_called_once_with(4)

    def test_vsa_h3_on_sm120_requires_flash_attention(self):
        FakeCudaPlatform.is_sm120_device = True
        FakeCudaPlatform.device_capability = DeviceCapability(12, 0)
        with (
            patch.object(
                FakeCudaPlatform,
                "_prepare_flash_attention_for_blackwell",
                return_value=False,
            ),
            self.assertRaisesRegex(RuntimeError, "FlashAttention"),
        ):
            self.resolve(AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3)

    def test_vsa_h3_rejects_sm121(self):
        FakeCudaPlatform.device_capability = DeviceCapability(12, 1)
        with self.assertRaisesRegex(ValueError, "12.1"):
            self.resolve(AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3)

    def test_hybrid_window_h3_on_sm120_uses_fa4(self):
        FakeCudaPlatform.is_sm120_device = True
        FakeCudaPlatform.device_capability = DeviceCapability(12, 0)
        fa_module = "sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn"
        fake_flash_attn = ModuleType(fa_module)
        fake_flash_attn.set_fa_ver = Mock()
        hybrid_module = (
            "sglang.multimodal_gen.runtime.layers.attention.backends.h3.hybrid_window"
        )
        fake_hybrid = ModuleType(hybrid_module)
        fake_hybrid.HybridWindowAttentionH3Backend = object

        with patch.dict(
            "sys.modules", {fa_module: fake_flash_attn, hybrid_module: fake_hybrid}
        ):
            self.assertEqual(
                self.resolve(AttentionBackendEnum.HYBRID_WINDOW_ATTN_H3),
                f"{hybrid_module}.HybridWindowAttentionH3Backend",
            )

        fake_flash_attn.set_fa_ver.assert_called_once_with(4)

    def test_hybrid_window_h3_on_ampere_keeps_fa3(self):
        FakeCudaPlatform.device_capability = DeviceCapability(8, 0)
        fa_module = "sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn"
        fake_flash_attn = ModuleType(fa_module)
        fake_flash_attn.set_fa_ver = Mock()
        hybrid_module = (
            "sglang.multimodal_gen.runtime.layers.attention.backends.h3.hybrid_window"
        )
        fake_hybrid = ModuleType(hybrid_module)
        fake_hybrid.HybridWindowAttentionH3Backend = object

        with patch.dict(
            "sys.modules", {fa_module: fake_flash_attn, hybrid_module: fake_hybrid}
        ):
            self.assertEqual(
                self.resolve(AttentionBackendEnum.HYBRID_WINDOW_ATTN_H3),
                f"{hybrid_module}.HybridWindowAttentionH3Backend",
            )

        fake_flash_attn.set_fa_ver.assert_not_called()

    def test_hybrid_window_h3_rejects_unsupported_capability(self):
        FakeCudaPlatform.device_capability = DeviceCapability(7, 5)

        with self.assertRaisesRegex(ValueError, "12.0"):
            self.resolve(AttentionBackendEnum.HYBRID_WINDOW_ATTN_H3)

    @patch.object(
        FakeCudaPlatform,
        "get_device_name",
        return_value="NVIDIA RTX PRO 6000 Blackwell Server Edition",
    )
    def test_default_backend_uses_cudnn_first_sdpa_on_rtx_pro_6000(self, _):
        FakeCudaPlatform.is_sm120_device = True

        self.assertEqual(
            self.resolve(None),
            "sglang.multimodal_gen.runtime.layers.attention.backends.sdpa.DynamicCudnnSDPABackend",
        )

    @patch.object(
        FakeCudaPlatform, "get_device_name", return_value="NVIDIA GeForce RTX 5090"
    )
    def test_default_backend_keeps_torch_sdpa_on_geforce_sm120(self, _):
        FakeCudaPlatform.is_sm120_device = True
        self.assertEqual(self.resolve(None), SDPA_BACKEND_CLS_STR)

    def test_default_backend_keeps_torch_sdpa_for_fp32_on_sm120(self):
        FakeCudaPlatform.is_sm120_device = True

        self.assertEqual(self.resolve(None, dtype=torch.float32), SDPA_BACKEND_CLS_STR)

    def test_requested_flash_attention_on_sm120_initializes_fa4(self):
        FakeCudaPlatform.is_sm120_device = True
        module_name = (
            "sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn"
        )
        fake_flash_attn = ModuleType(module_name)
        fake_flash_attn.set_fa_ver = Mock()

        class FakeFlashAttentionBackend:
            @staticmethod
            def get_supported_head_sizes():
                return [128]

        fake_flash_attn.FlashAttentionBackend = FakeFlashAttentionBackend
        with patch.dict("sys.modules", {module_name: fake_flash_attn}):
            self.assertEqual(
                self.resolve(AttentionBackendEnum.FA),
                f"{module_name}.FlashAttentionBackend",
            )
        fake_flash_attn.set_fa_ver.assert_called_once_with(4)

    def test_requested_flash_attention_on_sm120_retains_dtype_fallback(self):
        FakeCudaPlatform.is_sm120_device = True
        self.assertEqual(
            self.resolve(AttentionBackendEnum.FA, torch.float32), SDPA_BACKEND_CLS_STR
        )

    def test_default_backend_falls_back_for_non_flash_attention_dtype(self):
        self.assertEqual(self.resolve(None, torch.float32), SDPA_BACKEND_CLS_STR)

    def test_default_backend_falls_back_without_flash_attention_capability(self):
        FakeCudaPlatform.supports_flash_attention = False

        self.assertEqual(self.resolve(None), SDPA_BACKEND_CLS_STR)

    def test_blackwell_falls_back_when_flash_attention_prepare_fails(self):
        FakeCudaPlatform.is_blackwell_device = True

        with patch.object(
            FakeCudaPlatform,
            "_prepare_flash_attention_for_blackwell",
            return_value=False,
        ) as prepare_flash_attention:
            self.assertEqual(self.resolve(None), SDPA_BACKEND_CLS_STR)

        prepare_flash_attention.assert_called_once_with()

    def test_default_backend_prefers_dynamic_cudnn_sdpa_on_blackwell(self):
        FakeCudaPlatform.is_blackwell_device = True

        with patch.object(
            FakeCudaPlatform,
            "_prepare_flash_attention_for_blackwell",
            return_value=True,
        ):
            self.assertEqual(
                self.resolve(None),
                "sglang.multimodal_gen.runtime.layers.attention.backends.sdpa.DynamicCudnnSDPABackend",
            )

    def test_blackwell_serves_fa4_head_sizes_outside_the_fa3_list(self):
        FakeCudaPlatform.is_blackwell_device = True
        fa_cls_str = "sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn.FlashAttentionBackend"
        dynamic_cls_str = "sglang.multimodal_gen.runtime.layers.attention.backends.sdpa.DynamicCudnnSDPABackend"

        with patch.object(
            FakeCudaPlatform,
            "_prepare_flash_attention_for_blackwell",
            return_value=True,
        ):
            for head_size in (72, 80):
                with self.subTest(head_size=head_size):
                    self.assertEqual(
                        FakeCudaPlatform.get_attn_backend_cls_str(
                            None, head_size, torch.bfloat16
                        ),
                        dynamic_cls_str,
                    )
                    self.assertEqual(
                        FakeCudaPlatform.get_attn_backend_cls_str(
                            AttentionBackendEnum.FA, head_size, torch.bfloat16
                        ),
                        fa_cls_str,
                    )
            for head_size in (68, 136):
                with self.subTest(head_size=head_size):
                    self.assertEqual(
                        FakeCudaPlatform.get_attn_backend_cls_str(
                            None, head_size, torch.bfloat16
                        ),
                        SDPA_BACKEND_CLS_STR,
                    )

    def test_pre_blackwell_keeps_torch_sdpa_for_head_size_72(self):
        for selected_backend in (None, AttentionBackendEnum.FA):
            with self.subTest(selected_backend=selected_backend):
                self.assertEqual(
                    FakeCudaPlatform.get_attn_backend_cls_str(
                        selected_backend, 72, torch.bfloat16
                    ),
                    SDPA_BACKEND_CLS_STR,
                )

    def test_invalid_backend_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid attention backend"):
            self.resolve(AttentionBackendEnum.AITER_SAGE)

    def test_sage_attention_head_sizes(self):
        sage_cls_str = (
            "sglang.multimodal_gen.runtime.layers.attention.backends."
            "sage_attn.SageAttentionBackend"
        )
        sageattention = types.ModuleType("sageattention")
        sageattention.sageattn = object()
        with patch.dict(sys.modules, {"sageattention": sageattention}):
            for head_size in (32, 64, 72, 96, 128):
                with self.subTest(head_size=head_size):
                    self.assertEqual(
                        FakeCudaPlatform.get_attn_backend_cls_str(
                            AttentionBackendEnum.SAGE_ATTN, head_size, torch.float16
                        ),
                        sage_cls_str,
                    )
            for head_size in (0, 160, 256):
                with self.subTest(head_size=head_size):
                    with self.assertRaisesRegex(ValueError, f"head size {head_size}"):
                        FakeCudaPlatform.get_attn_backend_cls_str(
                            AttentionBackendEnum.SAGE_ATTN, head_size, torch.float16
                        )

    def test_sage_head_size_fallback_respects_component_policy(self):
        selector = "sglang.multimodal_gen.runtime.layers.attention.selector"
        server_args = ServerArgs.__new__(ServerArgs)
        server_args.attention_backend = "sage_attn"
        server_args._explicit_arg_names = {"attention_backend"}
        sageattention = types.ModuleType("sageattention")
        sageattention.sageattn = object()
        sage = AttentionBackendEnum.SAGE_ATTN
        sdpa = AttentionBackendEnum.TORCH_SDPA
        with (
            patch.dict(sys.modules, {"sageattention": sageattention}),
            patch(f"{selector}.get_global_server_args", return_value=server_args),
            patch(f"{selector}.get_global_forced_attn_backend", return_value=None),
            patch(
                "sglang.multimodal_gen.runtime.platforms.current_platform",
                FakeCudaPlatform,
            ),
            patch.object(
                FakeCudaPlatform, "_resolve_default_attn_backend", return_value=sdpa
            ),
        ):
            for component, override, head_size, expected in (
                ("text_encoder", None, 256, sdpa),
                ("text_encoder", sage, 256, None),
                ("transformer", None, 256, None),
                ("text_encoder", sdpa, 72, sdpa),
                ("transformer", None, 72, sage),
            ):
                with self.subTest(
                    component=component, override=override, size=head_size
                ):
                    with (
                        self.assertRaisesRegex(ValueError, "head size 256")
                        if expected is None
                        else nullcontext(),
                        component_attn_backend_context_manager(
                            override,
                            component_name=component,
                            allow_global_backend_fallback=component == "text_encoder",
                        ),
                    ):
                        backend = get_attn_backend(head_size, torch.float16)
                        self.assertEqual(backend.get_enum(), expected)

    def test_hopper_sage_attention_without_sm90_fix_falls_back(self):
        FakeCudaPlatform.is_hopper_device = True
        sageattention = types.ModuleType("sageattention")
        sageattention.__path__ = []
        sageattention.sageattn = object()
        sm90_compile = types.ModuleType("sageattention.sm90_compile")

        with patch.dict(
            sys.modules,
            {
                "sageattention": sageattention,
                "sageattention.sm90_compile": sm90_compile,
            },
        ):
            self.assertEqual(
                _SageAttentionBackendResolver.resolve(FakeCudaPlatform),
                AttentionBackendEnum.FA,
            )

    def test_sparge_attention_resolver(self):
        module = types.ModuleType("spas_sage_attn")
        module.spas_sage2_attn_meansim_topk_cuda = object()
        backend_module = (
            "sglang.multimodal_gen.runtime.layers.attention.backends.sparge_attn"
        )
        try:
            with patch.dict(sys.modules, {"spas_sage_attn": module}):
                self.assertEqual(
                    self.resolve(AttentionBackendEnum.SPARGE_ATTN),
                    f"{backend_module}.SpargeAttentionBackend",
                )
        finally:
            sys.modules.pop(backend_module, None)

    def test_sparge_attention_rejects_pre_ampere_cuda(self):
        FakeCudaPlatform.device_capability = DeviceCapability(7, 5)
        with self.assertRaisesRegex(ValueError, "found 7.5"):
            _SpargeAttentionBackendResolver.resolve(FakeCudaPlatform)

    def test_sparge_attention_rejects_unsupported_blackwell_cuda(self):
        FakeCudaPlatform.device_capability = DeviceCapability(10, 0)
        with self.assertRaisesRegex(ValueError, "found 10.0"):
            _SpargeAttentionBackendResolver.resolve(FakeCudaPlatform)

    def test_sparge_attention_missing_dependency_fails_closed(self):
        with patch.dict(sys.modules, {"spas_sage_attn": None}):
            with self.assertRaisesRegex(
                ImportError, "SpargeAttention is not installed"
            ):
                _SpargeAttentionBackendResolver.resolve(FakeCudaPlatform)

    def test_explicit_backend_is_not_rejected_by_model_preferences(self):
        class FakeAITERBackend:
            @classmethod
            def get_enum(cls):
                return AttentionBackendEnum.AITER

        with (
            patch(
                "sglang.multimodal_gen.runtime.platforms.current_platform",
                FakeCudaPlatform,
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector.resolve_name",
                return_value=FakeAITERBackend,
            ),
        ):
            backend = _cached_get_attn_backend(
                128,
                torch.float16,
                (AttentionBackendEnum.FA,),
                AttentionBackendEnum.AITER,
            )

        self.assertEqual(backend.get_enum(), AttentionBackendEnum.AITER)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestTrtllmGenSageMetadata(unittest.TestCase):
    def test_metadata_builds_inside_cuda_graph_capture(self):
        """The DiT prepares this metadata inside its forward, which breakable
        CUDA graphs capture; a host-to-device copy there failed the capture."""
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            ForwardContext,
        )

        context = ForwardContext(current_timestep=0, attn_metadata=None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            qo, kv, seq_lens = context.get_trtllm_gen_sequence_metadata(
                torch.cuda.current_device(), 2, 3, 5
            )
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(qo.tolist(), [0, 3, 6])
        self.assertEqual(kv.tolist(), [0, 5, 10])
        self.assertEqual(seq_lens.tolist(), [5, 5])
        self.assertEqual({t.dtype for t in (qo, kv, seq_lens)}, {torch.int32})
        self.assertIs(
            context.get_trtllm_gen_sequence_metadata(
                torch.cuda.current_device(), 2, 3, 5
            )[0],
            qo,
        )


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
    "Blackwell FA4 required",
)
class TestFlashAttentionForwardInto(unittest.TestCase):
    """``forward_into`` writes through a strided ``out`` exactly what ``forward``
    returns."""

    def setUp(self):
        self._fa_ver = flash_attn.fa_ver
        flash_attn.set_fa_ver(4)

    def tearDown(self):
        flash_attn.set_fa_ver(self._fa_ver)

    def test_strided_out_matches_forward_bitwise(self):
        torch.manual_seed(0)
        impl = FlashAttentionImpl(
            num_heads=4, head_size=128, causal=False, softmax_scale=128**-0.5
        )
        q, k, v = (
            torch.randn(2, 1000, 4, 128, device="cuda", dtype=torch.bfloat16)
            for _ in range(3)
        )
        self.assertTrue(impl.forward_into(q, k, v, None, None))
        # one head group inside a token-major buffer of every head
        full = torch.zeros(2, 1000, 12, 128, device="cuda", dtype=torch.bfloat16)
        out = full[:, :, 4:8]
        self.assertTrue(impl.forward_into(q, k, v, out, None))
        self.assertTrue(torch.equal(out, impl.forward(q, k, v, None)))
        self.assertFalse(full[:, :, :4].any() or full[:, :, 8:].any())


class TestFlashAttentionSingleSequence(unittest.TestCase):
    """A packed varlen call holding one live sequence runs FA3's batch kernel."""

    HEADS, HEAD_DIM = 4, 8

    def _run(self, bounds, *, padding=True, max_seqlen=None, writes_out=True):
        total = bounds[-1]
        q, k, v = (torch.randn(total, self.HEADS, self.HEAD_DIM) for _ in range(3))
        impl = SimpleNamespace(
            _request_skip_softmax_threshold=lambda: (False, None),
            softmax_scale=self.HEAD_DIM**-0.5,
            causal=False,
            packed_trailing_padding=padding,
            window_size=(-1, -1),
            sinks=None,
        )
        calls = []

        def fake(q, k, v, *, cu_seqlens_q, out=None, **kwargs):
            calls.append((tuple(q.shape), cu_seqlens_q, kwargs))
            if out is None or not writes_out:
                return torch.ones_like(q)
            return out.fill_(1)

        with (
            patch.object(flash_attn, "fa_ver", 3),
            patch.object(flash_attn, "flash_attn_varlen_func", fake),
        ):
            output = FlashAttentionImpl.forward_varlen(
                impl,
                q,
                k,
                v,
                cu_seqlens=torch.tensor(bounds, dtype=torch.int32),
                max_seqlen=max_seqlen or bounds[1],
                cu_seqlens_host=bounds,
            )
        return output, calls

    def test_one_sequence_runs_the_batch_kernel(self):
        output, [(shape, cu, kwargs)] = self._run((0, 12))
        self.assertEqual(shape, (1, 12, self.HEADS, self.HEAD_DIM))
        self.assertIsNone(cu)
        self.assertEqual(kwargs["max_seqlen_q"], 12)
        self.assertTrue((output == 1).all())

    def test_trailing_padding_runs_live_rows_and_zeroes_the_rest(self):
        output, [(shape, cu, kwargs)] = self._run((0, 10, 16))
        self.assertEqual(shape, (1, 10, self.HEADS, self.HEAD_DIM))
        self.assertIsNone(cu)
        self.assertTrue((output[:10] == 1).all())
        self.assertTrue((output[10:] == 0).all())

    def test_fallback_that_ignores_out_still_fills_the_live_rows(self):
        """A kernel that returns a fresh tensor instead of writing `out` must
        not leave the live rows uninitialized."""
        output, _ = self._run((0, 10, 16), writes_out=False)
        self.assertTrue((output[:10] == 1).all())
        self.assertTrue((output[10:] == 0).all())

    def test_several_sequences_keep_the_varlen_kernel(self):
        _, [(shape, cu, _)] = self._run((0, 6, 12), padding=False, max_seqlen=6)
        self.assertEqual(shape, (12, self.HEADS, self.HEAD_DIM))
        self.assertEqual(cu.tolist(), [0, 6, 12])

    def test_padding_is_only_dropped_where_the_layout_declares_it(self):
        _, [(shape, cu, _)] = self._run((0, 10, 16), padding=False)
        self.assertEqual(shape, (16, self.HEADS, self.HEAD_DIM))
        self.assertEqual(cu.tolist(), [0, 10, 16])


class TestForwardIntoDefault(unittest.TestCase):
    def test_backends_without_it_decline(self):
        """A backend without ``forward_into`` declines, writing nothing."""
        impl = SDPAImpl(num_heads=2, head_size=64, causal=False, softmax_scale=0.125)
        q = torch.zeros(1, 8, 2, 64)
        self.assertFalse(impl.forward_into(q, q, q, None, None))


if __name__ == "__main__":
    unittest.main()
