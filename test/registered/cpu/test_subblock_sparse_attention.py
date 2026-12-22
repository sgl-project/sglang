# SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.attention.subblock_sage_fp8_sm90 import (
    _load_sparge_attention_sm90_ops,
    _routing_plan_to_block_map,
)
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
    SubBlockSparseAttentionImpl,
    _get_subblock_sparse_attention_runner,
    _sage_key_block_size,
    _sm90_sage_fp8_sparse_attention,
    _sm90_sparse_attention,
    _sm100_sparse_attention,
    _sm120_sage_fp8_sparse_attention,
    _sm120_sparse_attention,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    _minimax_h3_attention_core_impl,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
    MiniMaxH3DenoiseBranch,
    _minimax_h3_subblock_sparse_query_block_mask,
    _minimax_h3_subblock_video_query_indices,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
    minimax_h3_packed_sequence,
    minimax_h3_packed_sequence_ref2va_blocks,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.presentation import (
    IMAGE_PAD,
    VIDEO_PAD,
    minimax_h3_ref2va_video_presentation,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.platforms.cuda import (
    _SubBlockSparseAttentionBackendResolver,
)
from sglang.multimodal_gen.runtime.platforms.interface import DeviceCapability
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(
    est_time=9,
    suite="extra-test-cpu-intel",
)


class TestSubBlockSageFp8PlanAdapter(CustomTestCase):
    def test_variable_counts_ignore_each_row_suffix(self):
        index = torch.tensor([[[[2, 0, 1, 3], [3, 1, 0, 2]]]], dtype=torch.int32)
        counts = torch.tensor([[[3, 1]]], dtype=torch.int32)

        block_map = _routing_plan_to_block_map(index, counts, 4)

        torch.testing.assert_close(
            block_map,
            torch.tensor([[[[True, True, True, False], [False, False, False, True]]]]),
        )


class TestSubBlockSageFp8DependencyLoader(CustomTestCase):
    def setUp(self):
        _load_sparge_attention_sm90_ops.cache_clear()
        self.addCleanup(_load_sparge_attention_sm90_ops.cache_clear)

    def test_missing_dependency_has_install_help(self):
        missing_modules = {
            name: None
            for name in (
                "spas_sage_attn",
                "spas_sage_attn._fused",
                "spas_sage_attn._qattn",
                "spas_sage_attn.utils",
            )
        }
        with (
            patch.dict(sys.modules, missing_modules),
            self.assertRaisesRegex(ImportError, "pip install.*SpargeAttn"),
        ):
            _load_sparge_attention_sm90_ops()

    def test_complete_dependency_exposes_required_ops(self):
        package = ModuleType("spas_sage_attn")
        package.__path__ = []
        fused = ModuleType("spas_sage_attn._fused")
        qattn = ModuleType("spas_sage_attn._qattn")
        utils = ModuleType("spas_sage_attn.utils")
        fused.transpose_pad_permute_cuda = Mock()
        fused.scale_fuse_quant_cuda = Mock()
        qattn.qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_sm90 = (
            Mock()
        )
        utils.block_map_lut_triton = Mock()
        utils.get_vanilla_qk_quant = Mock()
        package._fused = fused
        package._qattn = qattn
        package.utils = utils

        with patch.dict(
            sys.modules,
            {
                "spas_sage_attn": package,
                "spas_sage_attn._fused": fused,
                "spas_sage_attn._qattn": qattn,
                "spas_sage_attn.utils": utils,
            },
        ):
            ops = _load_sparge_attention_sm90_ops()

        self.assertEqual(
            ops,
            (
                utils.get_vanilla_qk_quant,
                utils.block_map_lut_triton,
                fused.transpose_pad_permute_cuda,
                fused.scale_fuse_quant_cuda,
                qattn.qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_sm90,
            ),
        )


class TestSubBlockSparseAttentionDispatch(CustomTestCase):
    def setUp(self):
        _get_subblock_sparse_attention_runner.cache_clear()
        self.addCleanup(_get_subblock_sparse_attention_runner.cache_clear)

    def test_dispatch_is_resolved_once_per_device(self):
        device = torch.device("cuda:0")
        with patch(
            "torch.cuda.get_device_capability", return_value=(9, 0)
        ) as get_capability:
            first = _get_subblock_sparse_attention_runner(device)
            second = _get_subblock_sparse_attention_runner(device)

        self.assertIs(first, _sm90_sparse_attention)
        self.assertIs(second, first)
        get_capability.assert_called_once_with(device)

    def test_dispatches_sm100(self):
        device = torch.device("cuda:0")
        with patch("torch.cuda.get_device_capability", return_value=(10, 0)):
            runner = _get_subblock_sparse_attention_runner(device)

        self.assertIs(runner, _sm100_sparse_attention)

    def test_dispatches_sm103(self):
        device = torch.device("cuda:0")
        with patch("torch.cuda.get_device_capability", return_value=(10, 3)):
            runner = _get_subblock_sparse_attention_runner(device)

        self.assertIs(runner, _sm100_sparse_attention)

    def test_rejects_sage_fp8_on_sm103(self):
        device = torch.device("cuda:0")
        with (
            patch("torch.cuda.get_device_capability", return_value=(10, 3)),
            self.assertRaisesRegex(RuntimeError, "does not support SubBlock"),
        ):
            _get_subblock_sparse_attention_runner(device, "sage_fp8")

    def test_dispatches_sm90_sage_fp8_independently_from_bf16(self):
        device = torch.device("cuda:0")
        with patch("torch.cuda.get_device_capability", return_value=(9, 0)):
            bf16_runner = _get_subblock_sparse_attention_runner(device, "bf16")
            sage_runner = _get_subblock_sparse_attention_runner(device, "sage_fp8")

        self.assertIs(bf16_runner, _sm90_sparse_attention)
        self.assertIs(sage_runner, _sm90_sage_fp8_sparse_attention)

    def test_rejects_sage_fp8_on_sm100(self):
        device = torch.device("cuda:0")
        with (
            patch("torch.cuda.get_device_capability", return_value=(10, 0)),
            self.assertRaisesRegex(RuntimeError, "does not support SubBlock"),
        ):
            _get_subblock_sparse_attention_runner(device, "sage_fp8")

    def test_dispatches_sm120(self):
        device = torch.device("cuda:0")
        with patch("torch.cuda.get_device_capability", return_value=(12, 0)):
            runner = _get_subblock_sparse_attention_runner(device)

        self.assertIs(runner, _sm120_sparse_attention)

    def test_sm120_sage_dispatch_and_block_geometry(self):
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_capability", return_value=(12, 0)),
        ):
            self.assertEqual(_sage_key_block_size(), 64)
            self.assertIs(
                _get_subblock_sparse_attention_runner(
                    torch.device("cuda:0"), "sage_fp8"
                ),
                _sm120_sage_fp8_sparse_attention,
            )

    def test_sm120_sage_preserves_partial_blocks_and_variable_counts(self):
        for packed in (False, True):
            for variable_counts in (False, True):
                with self.subTest(packed=packed, variable_counts=variable_counts):
                    if packed:
                        q = torch.randn(2, 65, 2, 3, 128, dtype=torch.bfloat16)[
                            ..., 0, :
                        ]
                        _, k, v = torch.randn(
                            2, 129, 2, 3, 128, dtype=torch.bfloat16
                        ).unbind(dim=3)
                    else:
                        q = torch.randn(2, 65, 2, 128, dtype=torch.bfloat16)
                        k = torch.randn(2, 129, 2, 128, dtype=torch.bfloat16)
                        v = torch.randn_like(k)
                    index = torch.tensor(
                        [[[[2, 0], [1, 0]], [[0, 2], [2, 1]]]], dtype=torch.int32
                    )
                    # CAKE needs contiguous metadata even when the routing
                    # plan is a strided view or broadcast across batches.
                    index = torch.stack((index, index), dim=-1)[..., 0].expand(
                        2, -1, -1, -1
                    )
                    counts = None
                    if variable_counts:
                        counts = torch.tensor([[[2, 1], [0, 2]]], dtype=torch.int32)
                        counts = torch.stack((counts, counts), dim=-1)[..., 0].expand(
                            2, -1, -1
                        )
                    quantized = tuple(object() for _ in range(6))
                    quantize = Mock(return_value=quantized)
                    attention = Mock(
                        side_effect=lambda *args, source=q, **kwargs: kwargs[
                            "out"
                        ].copy_(source.transpose(1, 2))
                    )
                    with patch(
                        "sglang.multimodal_gen.runtime.layers.attention.backends."
                        "subblock_sparse_attn._load_sm120_sage_ops",
                        return_value=(quantize, attention),
                    ):
                        result = _sm120_sage_fp8_sparse_attention(
                            q, k, v, index, 2, 0.125, counts
                        )
                    torch.testing.assert_close(result, q)
                    for actual, source in zip(quantize.call_args.args, (q, k, v)):
                        torch.testing.assert_close(actual, source.transpose(1, 2))
                        self.assertEqual(actual.data_ptr(), source.data_ptr())
                        self.assertEqual(
                            actual.stride(), source.transpose(1, 2).stride()
                        )
                        self.assertEqual(actual.stride(-1), 1)
                    self.assertEqual(attention.call_args.args[:6], quantized)
                    torch.testing.assert_close(attention.call_args.args[6], index)
                    self.assertTrue(attention.call_args.args[6].is_contiguous())
                    kwargs = attention.call_args.kwargs
                    torch.testing.assert_close(
                        kwargs["block_sizes"],
                        torch.tensor([64, 64, 1], dtype=torch.int32),
                    )
                    if variable_counts:
                        torch.testing.assert_close(kwargs["q2k_block_nums"], counts)
                        self.assertTrue(kwargs["q2k_block_nums"].is_contiguous())
                    else:
                        self.assertIsNone(kwargs["q2k_block_nums"])
                    self.assertEqual(kwargs["backend"], "cake")
                    self.assertEqual(kwargs["softmax_scale"], 0.125)
                    self.assertIs(kwargs["uniform_block_count"], not variable_counts)
                    self.assertIs(kwargs["contiguous_block_indices"], False)
                    self.assertEqual(kwargs["out"].shape, (2, 2, 65, 128))
                    self.assertEqual(kwargs["out"].dtype, torch.bfloat16)
                    self.assertEqual(kwargs["out"].device, q.device)
                    self.assertTrue(kwargs["out"].is_contiguous())
                    if packed:
                        self.assertEqual(result.data_ptr(), kwargs["out"].data_ptr())
                    else:
                        self.assertTrue(result.is_contiguous())
                    self.assertEqual(result.stride(-1), 1)

    def test_platform_resolver_loads_sm120_dependency(self):
        capability = Mock(major=12, minor=0)
        capability.as_version_str.return_value = "12.0"
        platform = Mock()
        platform.get_device_capability.return_value = capability

        with patch(
            "sglang.multimodal_gen.runtime.layers.attention.backends."
            "subblock_sparse.load_bsa_attn_sm120_blk64_fwd"
        ) as load_sm120:
            resolved = _SubBlockSparseAttentionBackendResolver.resolve(platform)

        self.assertEqual(
            resolved,
            "sglang.multimodal_gen.runtime.layers.attention.backends."
            "subblock_sparse_attn.SubBlockSparseAttentionBackend",
        )
        load_sm120.assert_called_once_with()

    def test_sm120_adapter_forwards_subblock_plan(self):
        q = torch.empty((1, 64, 2, 128), dtype=torch.bfloat16)
        k = torch.empty((1, 65, 2, 128), dtype=torch.bfloat16)
        v = torch.empty_like(k)
        q2k_block_index = torch.zeros((1, 2, 1, 2), dtype=torch.int32)
        block_counts = torch.tensor([[[2], [1]]], dtype=torch.int32)
        expected = torch.empty_like(q)
        kernel = Mock(return_value=(expected, None))

        with patch(
            "sglang.multimodal_gen.runtime.layers.attention.backends."
            "subblock_sparse_attn.load_bsa_attn_sm120_blk64_fwd",
            return_value=kernel,
        ):
            result = _sm120_sparse_attention(
                q,
                k,
                v,
                q2k_block_index,
                topk=2,
                softmax_scale=0.125,
                block_counts=block_counts,
            )

        self.assertIs(result, expected)
        kernel.assert_called_once()
        args, kwargs = kernel.call_args
        self.assertIs(args[0], q)
        self.assertIs(args[1], k)
        self.assertIs(args[2], v)
        self.assertIs(args[3], q2k_block_index)
        self.assertEqual(args[4], 2)
        torch.testing.assert_close(
            kwargs["block_sizes"], torch.tensor([64, 1], dtype=torch.int32)
        )
        self.assertIs(kwargs["q2k_block_nums"], block_counts)
        self.assertEqual(kwargs["softmax_scale"], 0.125)

    def test_platform_resolver_loads_sm100_dependency_for_sm103(self):
        capability = Mock(major=10, minor=3)
        capability.as_version_str.return_value = "10.3"
        platform = Mock()
        platform.get_device_capability.return_value = capability

        with patch(
            "sglang.multimodal_gen.runtime.layers.attention.backends."
            "subblock_sparse.load_bsa_attn_blk64_fwd"
        ) as load_sm100:
            resolved = _SubBlockSparseAttentionBackendResolver.resolve(platform)

        self.assertEqual(
            resolved,
            "sglang.multimodal_gen.runtime.layers.attention.backends."
            "subblock_sparse_attn.SubBlockSparseAttentionBackend",
        )
        load_sm100.assert_called_once_with()

    def test_rejects_unsupported_compute_capability(self):
        device = torch.device("cuda:0")
        with patch("torch.cuda.get_device_capability", return_value=(8, 9)):
            with self.assertRaisesRegex(
                RuntimeError,
                "supports compute capability 9.0, 10.0, 10.3, or 12.0;.*8.9 device",
            ):
                _get_subblock_sparse_attention_runner(device)


class TestSubBlockSparseAttentionModalities(CustomTestCase):
    @staticmethod
    def _subblock_server_args(compute_mode: str):
        return SimpleNamespace(
            attention_backend="subblock_sparse_attn",
            attention_backend_config={"compute_mode": compute_mode},
            performance_mode="speed",
            ring_degree=1,
            resolve_component_attention_backend=lambda *_names: (
                AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN,
                "transformer",
            ),
        )

    def test_sage_fp8_dependency_is_checked_during_server_validation(self):
        config = MiniMaxH3PipelineConfig()
        server_args = self._subblock_server_args("sage_fp8")
        loader = Mock()
        with (
            patch.object(current_platform, "is_mps", return_value=False),
            patch.object(
                current_platform,
                "get_device_capability",
                return_value=DeviceCapability(9, 0),
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector."
                "get_global_forced_attn_backend",
                return_value=None,
            ),
            patch(
                "sglang.kernels.ops.attention.subblock_sage_fp8_sm90."
                "_load_sparge_attention_sm90_ops",
                loader,
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector."
                "get_attn_backend"
            ),
        ):
            config.validate_server_args(server_args)

        loader.assert_called_once_with()

    def test_missing_sage_fp8_dependency_fails_server_validation(self):
        config = MiniMaxH3PipelineConfig()
        server_args = self._subblock_server_args("sage_fp8")
        with (
            patch.object(current_platform, "is_mps", return_value=False),
            patch.object(
                current_platform,
                "get_device_capability",
                return_value=DeviceCapability(9, 0),
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector."
                "get_global_forced_attn_backend",
                return_value=None,
            ),
            patch(
                "sglang.kernels.ops.attention.subblock_sage_fp8_sm90."
                "_load_sparge_attention_sm90_ops",
                side_effect=ImportError("Install SpargeAttention"),
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector."
                "get_attn_backend"
            ) as get_backend,
            self.assertRaisesRegex(ImportError, "Install SpargeAttention"),
        ):
            config.validate_server_args(server_args)

        get_backend.assert_not_called()

    def test_sm120_sage_dependency_is_checked_during_server_validation(self):
        config = MiniMaxH3PipelineConfig()
        server_args = self._subblock_server_args("sage_fp8")
        loader = Mock()
        with (
            patch.object(current_platform, "is_mps", return_value=False),
            patch.object(
                current_platform,
                "get_device_capability",
                return_value=DeviceCapability(12, 0),
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector."
                "get_global_forced_attn_backend",
                return_value=None,
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends."
                "subblock_sparse_attn._load_sm120_sage_ops",
                loader,
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector."
                "get_attn_backend"
            ),
        ):
            config.validate_server_args(server_args)

        loader.assert_called_once_with()

    def test_missing_sm120_sage_dependency_fails_server_validation(self):
        config = MiniMaxH3PipelineConfig()
        server_args = self._subblock_server_args("sage_fp8")
        with (
            patch.object(current_platform, "is_mps", return_value=False),
            patch.object(
                current_platform,
                "get_device_capability",
                return_value=DeviceCapability(12, 0),
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector."
                "get_global_forced_attn_backend",
                return_value=None,
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.backends."
                "subblock_sparse_attn._load_sm120_sage_ops",
                side_effect=ImportError("FlashInfer SM120 Sage backend is unavailable"),
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector."
                "get_attn_backend"
            ) as get_backend,
            self.assertRaisesRegex(
                ImportError, "FlashInfer SM120 Sage backend is unavailable"
            ),
        ):
            config.validate_server_args(server_args)

        get_backend.assert_not_called()

    def test_bf16_does_not_require_sparge_attention(self):
        config = MiniMaxH3PipelineConfig()
        server_args = self._subblock_server_args("bf16")
        loader = Mock()
        with (
            patch.object(current_platform, "is_mps", return_value=False),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector."
                "get_global_forced_attn_backend",
                return_value=None,
            ),
            patch(
                "sglang.kernels.ops.attention.subblock_sage_fp8_sm90."
                "_load_sparge_attention_sm90_ops",
                loader,
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector."
                "get_attn_backend"
            ),
        ):
            config.validate_server_args(server_args)

        loader.assert_not_called()

    def test_sage_fp8_rejects_sm100_during_server_validation(self):
        config = MiniMaxH3PipelineConfig()
        server_args = self._subblock_server_args("sage_fp8")
        with (
            patch.object(current_platform, "is_mps", return_value=False),
            patch.object(
                current_platform,
                "get_device_capability",
                return_value=DeviceCapability(10, 0),
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector."
                "get_global_forced_attn_backend",
                return_value=None,
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.selector."
                "get_attn_backend"
            ) as get_backend,
            self.assertRaisesRegex(ValueError, "requires SM90.*found 10.0"),
        ):
            config.validate_server_args(server_args)

        get_backend.assert_not_called()

    def test_transformer_subblock_with_ring_fails_admission(self):
        config = MiniMaxH3PipelineConfig()
        server_args = SimpleNamespace(
            attention_backend="fa",
            performance_mode="speed",
            ring_degree=2,
            resolve_component_attention_backend=lambda *_names: (
                AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN,
                "transformer",
            ),
        )

        with (
            patch.object(current_platform, "is_mps", return_value=False),
            self.assertRaisesRegex(ValueError, "ring parallelism requires"),
        ):
            config.validate_server_args(server_args)

    @staticmethod
    def _run_attention_core_without_query_mask(
        *,
        sparse_ready: bool,
        min_seq_len: int,
    ) -> Mock:
        impl = Mock()
        impl._sparse_ready.return_value = sparse_ready
        impl.schedule = SimpleNamespace(min_seq_len=min_seq_len)
        q = torch.zeros(4, 1, 2)
        impl.forward_varlen.return_value = torch.zeros_like(q)
        attention = SimpleNamespace(
            _attention_impl=impl,
            _attention_backend_enum=AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN,
        )
        _minimax_h3_attention_core_impl(
            attention,
            q,
            q,
            q,
            cu_seqlens=torch.tensor([0, 4], dtype=torch.int32),
            cu_seqlens_host=(0, 4),
            max_seqlen=4,
            ulysses_active=False,
            subblock_sparse_query_block_mask=None,
        )
        return impl

    def test_missing_query_mask_is_allowed_for_dense_fallback(self):
        impl = self._run_attention_core_without_query_mask(
            sparse_ready=False,
            min_seq_len=4,
        )

        impl.forward_varlen.assert_called_once()

    def test_missing_query_mask_is_allowed_when_segments_are_short(self):
        impl = self._run_attention_core_without_query_mask(
            sparse_ready=True,
            min_seq_len=8,
        )

        impl.forward_varlen.assert_called_once()

    def test_missing_query_mask_fails_only_when_sparse_attention_will_run(self):
        with self.assertRaisesRegex(
            ValueError,
            "when SubBlock sparse attention is active",
        ):
            self._run_attention_core_without_query_mask(
                sparse_ready=True,
                min_seq_len=4,
            )

    def test_fl2va_keyframe_images_remain_dense(self):
        packed = minimax_h3_packed_sequence(
            text_len=5,
            latent_t=2,
            latent_h=4,
            latent_w=4,
            audio_t=5,
            include_keyframe_cond=True,
            keyframe_frame_indices=[0, -1],
            frame_count=5,
            include_video_pos=True,
        )
        video_indices = _minimax_h3_subblock_video_query_indices(
            packed,
            None,
        )
        condition_image_indices = set(
            packed["img_pos"][~packed["update_mask"]].tolist()
        )

        torch.testing.assert_close(video_indices, packed["video_pos"])
        self.assertTrue(condition_image_indices.isdisjoint(video_indices.tolist()))

    def test_ref2va_images_are_dense_but_reference_and_target_video_are_sparse(self):
        packed = minimax_h3_packed_sequence_ref2va_blocks(
            text_len=5,
            latent_t=2,
            latent_h=4,
            latent_w=4,
            audio_t=5,
            ref_blocks=[
                {"kind": "image", "latent_h": 4, "latent_w": 4},
                {
                    "kind": "video_audio",
                    "ref_audio_t": 3,
                    "latent_t": 2,
                    "latent_h": 4,
                    "latent_w": 4,
                },
            ],
            include_video_pos=True,
        )
        text_video_mask = torch.tensor([False, True, False, True, False])
        video_indices = _minimax_h3_subblock_video_query_indices(
            packed,
            text_video_mask,
        )

        image_indices = set(packed["img_pos"].tolist()) - set(
            packed["video_pos"].tolist()
        )
        text_video_indices = set(packed["text_pos"][text_video_mask].tolist())
        text_non_video_indices = set(packed["text_pos"][~text_video_mask].tolist())

        video_index_set = set(video_indices.tolist())
        self.assertTrue(image_indices.isdisjoint(video_index_set))
        self.assertTrue(set(packed["audio_pos"].tolist()).isdisjoint(video_index_set))
        self.assertTrue(text_non_video_indices.isdisjoint(video_index_set))
        self.assertTrue(text_video_indices.issubset(video_index_set))
        self.assertTrue(set(packed["video_pos"].tolist()).issubset(video_index_set))

    def test_ref2va_presentation_marks_only_video_vision_blocks_sparse(self):
        class FakeTokenizer:
            _special_ids = {
                "<|vision_start|>": 10,
                "<|vision_end|>": 11,
                IMAGE_PAD: 12,
                VIDEO_PAD: 13,
            }

            def __call__(self, text, *, add_special_tokens):
                del add_special_tokens
                return {"input_ids": [100 + len(text)]}

            def convert_tokens_to_ids(self, token):
                return self._special_ids[token]

        ids, tags, video_mask = minimax_h3_ref2va_video_presentation(
            FakeTokenizer(),
            prompt="prompt",
            condition_labels=[("image", 1), ("video", 1)],
            image_token_count=2,
            video_block_token_counts=[[2]],
            video_block_timestamps=[[0.0]],
            return_video_mask=True,
        )

        self.assertFalse(video_mask[ids == 12].any())
        self.assertTrue(video_mask[ids == 13].all())
        self.assertFalse(video_mask[ids == 10].any())
        self.assertFalse(video_mask[ids == 11].any())
        self.assertEqual(int(video_mask.sum()), 2)
        self.assertEqual(tags[ids == 12].unique().tolist(), [0])
        self.assertEqual(tags[ids == 13].unique().tolist(), [0])

        default_result = minimax_h3_ref2va_video_presentation(
            FakeTokenizer(),
            prompt="prompt",
            condition_labels=[("video", 1)],
            image_token_count=None,
            video_block_token_counts=[[1]],
            video_block_timestamps=[[0.0]],
        )
        self.assertEqual(len(default_result), 2)

    def test_video_query_indices_validate_first_segment_bounds(self):
        for invalid in (
            torch.tensor([-1]),
            torch.tensor([5]),
            torch.tensor([2, 2]),
        ):
            with self.subTest(indices=invalid.tolist()), self.assertRaises(ValueError):
                _minimax_h3_subblock_sparse_query_block_mask(invalid, used_len=5)

    def test_ref2va_video_positions_are_subblock_only_metadata(self):
        kwargs = dict(
            text_len=3,
            latent_t=2,
            latent_h=4,
            latent_w=4,
            audio_t=3,
            ref_blocks=[
                {
                    "kind": "video",
                    "ref_audio_t": 0,
                    "latent_t": 2,
                    "latent_h": 4,
                    "latent_w": 4,
                }
            ],
        )

        ordinary = minimax_h3_packed_sequence_ref2va_blocks(**kwargs)
        subblock = minimax_h3_packed_sequence_ref2va_blocks(
            **kwargs,
            include_video_pos=True,
        )

        self.assertNotIn("video_pos", ordinary)
        self.assertIn("video_pos", subblock)
        self.assertTrue(
            set(subblock["video_pos"].tolist()).issubset(
                set(subblock["img_pos"].tolist())
            )
        )

    def test_non_subblock_branch_does_not_retain_dense_query_metadata(self):
        packed = minimax_h3_packed_sequence(
            text_len=3,
            latent_t=2,
            latent_h=4,
            latent_w=4,
            audio_t=3,
            include_keyframe_cond=False,
        )

        self.assertNotIn("video_pos", packed)
        branch = MiniMaxH3DenoiseBranch(
            packed=packed,
            text_embeddings=torch.zeros(3, 5120),
            token_tags=packed["token_tags"],
            video_query_indices=None,
            device=torch.device("cpu"),
        )

        self.assertNotIn(
            "subblock_sparse_query_block_mask",
            branch.static_kwargs,
        )

    def test_query_mask_marks_only_pure_video_blocks_sparse(self):
        sparse_query_block_mask = _minimax_h3_subblock_sparse_query_block_mask(
            torch.cat([torch.arange(64), torch.arange(128, 140)]),
            used_len=140,
        )
        torch.testing.assert_close(
            sparse_query_block_mask,
            torch.tensor([True, False, True]),
        )

    def test_hybrid_query_routing_uses_one_heterogeneous_bsa_call(self):
        impl = object.__new__(SubBlockSparseAttentionImpl)
        impl.softmax_scale = 2**-0.5
        impl.causal = False
        impl.schedule = SimpleNamespace(sparsity=0.75, compute_mode="bf16")
        plan = SimpleNamespace(
            index=torch.tensor(
                [[[[7, 1, 4], [6, 2, 0], [5, 0, 3]]]], dtype=torch.int32
            ),
            topk=3,
            num_blocks=8,
            density=3 / 8,
        )
        impl.router = Mock(route=Mock(return_value=plan))
        q = torch.zeros(1, 3 * 64, 1, 2)
        k = torch.zeros(1, 8 * 64, 1, 2)
        v = torch.zeros_like(k)
        sparse_query_block_mask = torch.tensor([True, False, True])
        impl.dense_impl = Mock()
        sparse_out = torch.ones_like(q)

        for runner, sparse_rows in (
            (_sm90_sparse_attention, ([1, 4, 7], [0, 3, 5])),
            (_sm90_sage_fp8_sparse_attention, ([7, 1, 4], [5, 0, 3])),
            (_sm100_sparse_attention, ([7, 1, 4], [5, 0, 3])),
            (_sm120_sparse_attention, ([7, 1, 4], [5, 0, 3])),
        ):
            with (
                self.subTest(runner=runner.__name__),
                patch(
                    "sglang.multimodal_gen.runtime.layers.attention.backends."
                    "subblock_sparse_attn._run_subblock_sparse_attention",
                    return_value=sparse_out,
                ) as run_sparse,
                patch(
                    "sglang.multimodal_gen.runtime.layers.attention.backends."
                    "subblock_sparse_attn._get_subblock_sparse_attention_runner",
                    return_value=runner,
                ),
            ):
                out = impl._sparse_attention(
                    q,
                    k,
                    v,
                    sparse_query_block_mask=sparse_query_block_mask,
                )

            impl.dense_impl.forward.assert_not_called()
            torch.testing.assert_close(out, sparse_out)
            routing_q = impl.router.route.call_args.args[0]
            self.assertEqual(routing_q.shape[1], 3 * 64)
            sparse_call = run_sparse.call_args.args
            self.assertEqual(sparse_call[0].shape[1], 3 * 64)
            self.assertIs(sparse_call[1], k)
            self.assertIs(sparse_call[2], v)
            self.assertEqual(sparse_call[4], 8)
            torch.testing.assert_close(
                sparse_call[6], torch.tensor([[[3, 8, 3]]], dtype=torch.int32)
            )
            block_index = sparse_call[3]
            self.assertEqual(block_index[0, 0, 0, :3].tolist(), sparse_rows[0])
            self.assertEqual(block_index[0, 0, 1].tolist(), list(range(8)))
            self.assertEqual(block_index[0, 0, 2, :3].tolist(), sparse_rows[1])


if __name__ == "__main__":
    unittest.main(verbosity=3)
