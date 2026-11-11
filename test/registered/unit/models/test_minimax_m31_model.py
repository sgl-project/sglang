"""M3.1 config resolution, DSpark draft wiring, the deferred MoE handoff and the DP vision encoder."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.arg_groups.model_overrides.minimax_m3 import _minimax_m3_overrides
from sglang.srt.arg_groups.moe_hook import (
    _validate_flashinfer_cutile_config,
    handle_moe_kernel_config,
)
from sglang.srt.configs.minimax_vl import (
    MiniMaxM3VLConfig,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.models import minimax_m3
from sglang.srt.models.dspark_minimax import DSparkMiniMaxDraftModel
from sglang.srt.models.minimax_m3 import (
    MiniMaxM3DecoderLayer,
    MiniMaxM3Model,
)
from sglang.srt.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration
from sglang.srt.models.minimax_vl_common import MiniMaxVLVisionModel
from sglang.srt.multimodal.mm_utils import run_dp_sharded_mrope_vision_model
from sglang.srt.runtime_context import get_parallel, override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")

ARCH = ["MiniMaxM3SparseForConditionalGeneration"]
NVFP4 = SimpleNamespace(
    architectures=ARCH,
    quantization_config={"quant_method": "minimax_m3_nvfp4"},
    num_key_value_heads=4,
)
MXFP8 = SimpleNamespace(
    quantization_config={"quant_method": "mxfp8"}, num_key_value_heads=4
)


QUARK_M31 = SimpleNamespace(
    quantization_config={
        "quant_method": "quark",
        "layer_quant_config": {
            "language_model.model.layers.0.self_attn.q_proj": {
                "weight": {
                    "dtype": "fp8_e4m3",
                    "qscheme": "per_block",
                    "block_size": [1, 32],
                    "scale_type": "float8_e8m0fnu",
                    "is_dynamic": False,
                }
            }
        },
    },
    num_key_value_heads=4,
)
QUARK_M3 = SimpleNamespace(
    quantization_config={"quant_method": "quark", "layer_quant_config": {}},
    num_key_value_heads=4,
)


def draft_config():
    """A small DSpark draft in the layout of the released checkpoint's dspark/ folder."""
    config = MiniMaxM3VLConfig.from_dict(
        {
            "architectures": ["DSparkMiniMaxDraftModel"],
            "quantization_config": {"quant_method": "minimax_m3_nvfp4"},
            "text_config": {
                "model_type": "",
                "num_hidden_layers": 2,
                "dflash_config": {
                    "num_hidden_layers": 2,
                    "num_target_layers": 6,
                    "target_layer_ids": [1, 5],
                    "layer_types": ["sliding_attention"] * 2,
                },
                "dspark_use_dense_ffn": True,
                "dspark_ffn_hidden_size": 256,
                "dspark_block_size": 7,
                "dspark_markov_rank": 16,
                "dspark_noise_token_id": 1,
                "dspark_target_layer_ids": [1, 5],
            },
        }
    )
    # from_dict keeps text_config a dict; tests set draft fields as attributes.
    config.text_config = PretrainedConfig(**config.text_config)
    return config


def server_args(**kwargs):
    args = dict(
        quantization=None,
        _quantization_explicitly_unset=False,
        speculative_algorithm=None,
        moe_a2a_backend="none",
        moe_runner_backend="auto",
        fp8_gemm_runner_backend="auto",
        disaggregation_mode="null",
        page_size=None,
        kv_cache_dtype="auto",
        attention_backend=None,
        prefill_attention_backend=None,
        decode_attention_backend=None,
        pp_size=1,
        speculative_draft_kv_cache_dtype=None,
        speculative_draft_attention_backend=None,
        dtype="auto",
        speculative_draft_model_quantization=None,
    )
    return SimpleNamespace(**(args | kwargs))


def cutile_server_args(**kwargs):
    """Start from a supported opt-in configuration, then vary one contract."""
    defaults = dict(
        moe_runner_backend="flashinfer_cutile",
        quantization="minimax_m3_nvfp4",
        ep_size=1,
        enable_lora=False,
        enable_paged_experts=False,
        paged_experts_enable_disk=False,
        paged_experts_host_memory_gb=None,
        cpu_offload_gb=0,
        offload_group_size=-1,
        enable_memory_saver=False,
        enable_weights_cpu_backup=False,
        load_format="auto",
    )
    return server_args(**(defaults | kwargs))


def packed_moe_hf(**quant_overrides):
    quant = {
        "quant_method": "mxfp8",
        "moe_quant_algo": "NVFP4",
        "moe_quant_format": "nvfp4-pack-quantized",
        "group_size": 16,
    }
    # None drops the field, matching checkpoints that do not carry it.
    quant = {k: v for k, v in (quant | quant_overrides).items() if v is not None}
    return SimpleNamespace(architectures=ARCH, quantization_config=quant)


class TestMiniMaxM31ConfigResolution(CustomTestCase):
    def test_marlin_preserves_explicit_settings_on_sm12x(self):
        for device_sm in (120, 121):
            for checkpoint in (NVFP4, packed_moe_hf()):
                with (
                    self.subTest(
                        sm=device_sm, checkpoint=checkpoint.quantization_config
                    ),
                    override_platform(
                        device_sm=device_sm, is_blackwell=True, is_hip=False
                    ),
                ):
                    args = server_args(
                        moe_runner_backend="marlin",
                        attention_backend="flashinfer",
                        kv_cache_dtype="bf16",
                    )
                    overrides = _minimax_m3_overrides(args, checkpoint)
                    self.assertEqual(
                        overrides,
                        dict(quantization="minimax_m3_nvfp4", page_size=128),
                    )
                    self.assertEqual(args.moe_runner_backend, "marlin")
                    self.assertEqual(args.moe_a2a_backend, "none")
                    self.assertEqual(args.attention_backend, "flashinfer")
                    self.assertEqual(args.kv_cache_dtype, "bf16")

    def test_marlin_sm12x_rejects_unsupported_model_modes(self):
        cases = (
            (dict(moe_a2a_backend="megamoe"), "moe-a2a-backend none"),
            (dict(moe_a2a_backend="deepep"), "moe-a2a-backend none"),
            (dict(page_size=64), "page-size 128"),
            (dict(speculative_algorithm="DSPARK"), "speculative decoding"),
            (dict(speculative_algorithm="DFLASH"), "speculative decoding"),
        )
        for device_sm in (120, 121):
            for settings, error in cases:
                with (
                    self.subTest(sm=device_sm, settings=settings),
                    override_platform(
                        device_sm=device_sm, is_blackwell=True, is_hip=False
                    ),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    _minimax_m3_overrides(
                        server_args(moe_runner_backend="marlin", **settings), NVFP4
                    )

    def test_cutile_preserves_explicit_backend_on_sm12x(self):
        for device_sm in (120, 121):
            for checkpoint in (NVFP4, packed_moe_hf()):
                with (
                    self.subTest(
                        sm=device_sm, checkpoint=checkpoint.quantization_config
                    ),
                    override_platform(
                        device_sm=device_sm, is_blackwell=True, is_hip=False
                    ),
                ):
                    args = server_args(moe_runner_backend="flashinfer_cutile")
                    overrides = _minimax_m3_overrides(args, checkpoint)
                    self.assertEqual(
                        overrides,
                        dict(quantization="minimax_m3_nvfp4", page_size=128),
                    )
                    self.assertEqual(args.moe_runner_backend, "flashinfer_cutile")
                    self.assertEqual(args.moe_a2a_backend, "none")

    def test_cutile_keeps_explicit_attention_and_kv_settings(self):
        with override_platform(device_sm=120, is_blackwell=True, is_hip=False):
            args = server_args(
                moe_runner_backend="flashinfer_cutile",
                attention_backend="flashinfer",
                kv_cache_dtype="bf16",
            )
            overrides = _minimax_m3_overrides(args, NVFP4)
        self.assertNotIn("attention_backend", overrides)
        self.assertNotIn("kv_cache_dtype", overrides)
        self.assertEqual(args.attention_backend, "flashinfer")
        self.assertEqual(args.kv_cache_dtype, "bf16")

    def test_cutile_rejects_unsupported_hardware(self):
        for device_sm in (0, 90, 100, 110):
            with (
                self.subTest(sm=device_sm),
                override_platform(device_sm=device_sm, is_hip=False),
                self.assertRaisesRegex(ValueError, "SM120 or SM121"),
            ):
                _minimax_m3_overrides(
                    server_args(moe_runner_backend="flashinfer_cutile"), NVFP4
                )

    def test_cutile_rejects_unsupported_model_modes(self):
        cases = (
            (dict(moe_a2a_backend="megamoe"), "moe-a2a-backend none"),
            (dict(moe_a2a_backend="deepep"), "moe-a2a-backend none"),
            (dict(page_size=64), "page-size 128"),
            (dict(speculative_algorithm="DSPARK"), "speculative decoding"),
            (dict(speculative_algorithm="DFLASH"), "speculative decoding"),
        )
        for settings, error in cases:
            with (
                self.subTest(settings=settings),
                override_platform(device_sm=120, is_blackwell=True, is_hip=False),
                self.assertRaisesRegex(ValueError, error),
            ):
                _minimax_m3_overrides(
                    server_args(moe_runner_backend="flashinfer_cutile", **settings),
                    NVFP4,
                )

    def test_cutile_opt_in_keeps_existing_auto_defaults(self):
        with override_platform(device_sm=120, is_blackwell=True, is_hip=False):
            overrides = _minimax_m3_overrides(server_args(), NVFP4)
        self.assertEqual(
            overrides,
            dict(
                quantization="minimax_m3_nvfp4",
                page_size=128,
                moe_a2a_backend="megamoe",
                moe_runner_backend="deep_gemm",
                fp8_gemm_runner_backend="flashinfer_cutlass",
                kv_cache_dtype="fp8_e4m3",
                attention_backend="trtllm_mha",
            ),
        )

    def test_cutile_config_accepts_sm12x_bf16(self):
        for device_sm in (120, 121):
            for dtype in ("auto", "bfloat16"):
                with (
                    self.subTest(sm=device_sm, dtype=dtype),
                    override_platform(device_sm=device_sm),
                ):
                    _validate_flashinfer_cutile_config(cutile_server_args(dtype=dtype))
        # The new validation does not inspect unrelated backend configurations.
        _validate_flashinfer_cutile_config(SimpleNamespace(moe_runner_backend="auto"))

    def test_cutile_memory_saver_requires_recoverable_weights(self):
        """Reject unsafe configuration before memory release can discard weights."""
        # This covers the startup guard; GPU release/resume and CPU-backup
        # restoration need a separate runtime integration test.
        cases = (
            (False, False, None),
            (False, True, None),
            (True, False, "enable-weights-cpu-backup"),
            (True, True, None),
        )
        for enable_memory_saver, enable_weights_cpu_backup, error in cases:
            with (
                self.subTest(
                    memory_saver=enable_memory_saver,
                    cpu_backup=enable_weights_cpu_backup,
                ),
                override_platform(device_sm=120),
            ):
                args = cutile_server_args(
                    enable_memory_saver=enable_memory_saver,
                    enable_weights_cpu_backup=enable_weights_cpu_backup,
                )
                if error is not None:
                    with self.assertRaisesRegex(ValueError, error):
                        _validate_flashinfer_cutile_config(args)
                else:
                    _validate_flashinfer_cutile_config(args)

    def test_cutile_lifecycle_constraints_do_not_restrict_other_backends(self):
        for backend in ("auto", "marlin"):
            with self.subTest(backend=backend):
                _validate_flashinfer_cutile_config(
                    cutile_server_args(
                        moe_runner_backend=backend,
                        enable_memory_saver=True,
                        enable_weights_cpu_backup=False,
                        load_format="presharded",
                    )
                )

    def test_cutile_config_rejects_unsupported_combinations(self):
        cases = (
            (dict(quantization="mxfp8"), "minimax_m3_nvfp4"),
            (dict(ep_size=2), "ep-size 1"),
            (dict(moe_a2a_backend="deepep"), "moe-a2a-backend none"),
            (dict(enable_lora=True), "LoRA"),
            (dict(dtype="float16"), "BF16"),
            (dict(speculative_algorithm="DSPARK"), "speculative decoding"),
            (dict(enable_paged_experts=True), "paged experts"),
            (dict(cpu_offload_gb=1), "cpu-offload-gb"),
            (dict(offload_group_size=2), "offload-group-size"),
            (dict(load_format="presharded"), "load-format presharded"),
        )
        for settings, error in cases:
            with (
                self.subTest(settings=settings),
                override_platform(device_sm=120),
                self.assertRaisesRegex(ValueError, error),
            ):
                _validate_flashinfer_cutile_config(cutile_server_args(**settings))
        for device_sm in (0, 90, 100, 110):
            with (
                self.subTest(sm=device_sm),
                override_platform(device_sm=device_sm),
                self.assertRaisesRegex(ValueError, "SM120 or SM121"),
            ):
                _validate_flashinfer_cutile_config(cutile_server_args())

    def test_cutile_rejects_incompatible_modes_before_backend_rewrite(self):
        # An explicit unsupported cuTile request must fail before the common
        # post-processing path can silently replace the selected backend.
        cases = (
            (dict(quantization="mxfp8"), "minimax_m3_nvfp4"),
            (dict(enable_memory_saver=True), "enable-weights-cpu-backup"),
            (dict(load_format="presharded"), "load-format presharded"),
        )
        for settings, error in cases:
            args = cutile_server_args(**settings)
            with (
                self.subTest(settings=settings),
                override_platform(device_sm=120),
                patch(
                    "sglang.srt.arg_groups.moe_hook.run_post_process_pass",
                    side_effect=AssertionError("backend rewrite must not run"),
                ),
                self.assertRaisesRegex(ValueError, error),
            ):
                handle_moe_kernel_config(args)
            self.assertEqual(args.moe_runner_backend, "flashinfer_cutile")


def rocm_server_args(**kwargs):
    rocm = dict(
        tp_size=4,
        attn_dp_size=1,
        attn_cp_size=1,
        ep_size=1,
        enable_aiter_allreduce_fusion=False,
    )
    return server_args(**(rocm | kwargs))


def gfx950():
    return override_platform(
        is_blackwell=False, is_sm100=False, is_hip=True, is_gfx95=True
    )


class TestMiniMaxM31Rocm(CustomTestCase):
    def test_loader_requires_every_checkpoint_weight_except_runtime_scales(self):
        model = object.__new__(DSparkMiniMaxDraftModel)
        nn.Module.__init__(model)
        model.fc = nn.Linear(2, 2, bias=False)
        model.confidence_head = None
        model.k_scale = nn.Parameter(torch.tensor(-1.0))
        model.k_scale._skip_weight_check = True
        with self.assertRaisesRegex(ValueError, "Missing.*fc.weight"):
            model.load_weights([])
        with self.assertRaisesRegex(ValueError, "Unexpected DSpark"):
            model.load_weights([("dspark.unknown.weight", torch.ones(2))])
        model.attn = nn.Module()
        model.attn.qkv_proj = nn.Linear(2, 6, bias=False)
        model.attn.qkv_proj.weight.weight_loader = lambda param, weight, shard: None
        fc = [("language_model.model.dspark.fc.weight", torch.ones(2, 2))]
        shards = [(f"dspark.attn.{s}_proj.weight", torch.ones(2, 2)) for s in "qkv"]
        with self.assertRaisesRegex(ValueError, "Missing DSpark checkpoint shards"):
            model.load_weights(fc + shards[:2])
        self.assertEqual(
            model.load_weights(fc + shards), {"fc.weight", "attn.qkv_proj.weight"}
        )


class CaptureLayer(nn.Module):
    """Adds ``1 + offset`` to the residual stream, writing it with nothing pending,
    so a capture at the layer's entry reads the full stream value."""

    def __init__(self, offset=0):
        super().__init__()
        self.offset = offset

    def forward(
        self, *, hidden_states, forward_batch, captured_last_layer_outputs, **kwargs
    ):
        if captured_last_layer_outputs is not None:
            captured_last_layer_outputs.capture(hidden_states)
        return residual_batch.set_written(
            hidden_states + 1 + self.offset, forward_batch
        )


class CaptureNorm(nn.Module):
    def forward(self, hidden_states, residual=None):
        if residual is None:
            return hidden_states + 100
        return hidden_states + residual + 100, residual


class TestMiniMaxM31Forward(CustomTestCase):
    def test_capture_includes_final_layer_before_output_norm(self):
        model = object.__new__(MiniMaxM3Model)
        nn.Module.__init__(model)
        model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        # The first layer's offset stands in for a residual already on the stream.
        model.layers = nn.ModuleList(
            [CaptureLayer(offset=10), CaptureLayer(), CaptureLayer()]
        )
        model.norm = CaptureNorm()
        model.finalize_norm = None
        model.start_layer, model.end_layer = 0, 3
        model.layers_to_capture = []
        wrapper = SimpleNamespace(pp_group=model.pp_group, model=model)
        MiniMaxM3SparseForConditionalGeneration.set_dspark_layers_to_capture(
            wrapper, [0, 2]
        )
        fb = SimpleNamespace(can_run_tbo=False)
        with patch(
            "sglang.srt.models.minimax_m3.check_cuda_graph_backend",
            return_value=True,
        ):
            output, captured = model(
                torch.tensor([0]), torch.tensor([0]), fb, input_embeds=torch.zeros(1, 2)
            )
        torch.testing.assert_close(captured[0], torch.full((1, 2), 11.0))
        torch.testing.assert_close(captured[1], torch.full((1, 2), 13.0))
        torch.testing.assert_close(output, torch.full((1, 2), 113.0))
        self.assertEqual(len(captured), 2)

    def test_binding_next_layer_keeps_parameter_names(self):
        """Binding a layer to the next layer's norm and attention must not register
        them as its submodules; that renames their parameters and the loader skips them."""
        layer = object.__new__(MiniMaxM3DecoderLayer)
        nn.Module.__init__(layer)
        layer.bind_next_for_mega_moe(nn.LayerNorm(2), nn.Linear(2, 2))
        self.assertEqual(list(layer.named_parameters()), [])

    def test_router_quant_overlap_passes_pre_quant_with_ready_event(self):
        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

        x = torch.ones(2, 16, dtype=torch.bfloat16)
        fake_event = object()
        fake_stream = SimpleNamespace(
            wait_stream=lambda s: None,
            record_event=lambda: fake_event,
        )
        fake_pre_quant = flashinfer_trtllm.Nvfp4PerTokenInputPreQuant(
            torch.zeros(2, 8, dtype=torch.uint8),
            torch.zeros(2, 1, dtype=torch.uint8),
            torch.ones(2, dtype=torch.float32),
        )
        seen_pre_quant = []

        class _FakeStreamCtx:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        moe = SimpleNamespace(
            alt_stream=fake_stream,
            shared_experts=object(),
            router_quant_overlap=True,
            _forward_shared_experts=lambda h: torch.zeros_like(h),
            _compute_router_logits=lambda h: None,
            topk=lambda h, logits: None,
            experts=lambda h, topk, pre_quant_input=None: (
                seen_pre_quant.append(pre_quant_input) or torch.zeros_like(h)
            ),
        )
        moe._forward_router_experts = partial(
            minimax_m3.MiniMaxM3MoE._forward_router_experts, moe
        )

        with (
            patch.object(
                minimax_m3,
                "get_forward",
                return_value=SimpleNamespace(defer_moe_finalize=False),
            ),
            patch.object(minimax_m3, "get_is_capture_mode", return_value=True),
            patch.object(minimax_m3, "is_in_breakable_cuda_graph", return_value=False),
            patch.object(
                minimax_m3, "is_in_tc_piecewise_cuda_graph", return_value=False
            ),
            patch.object(torch.cuda, "current_stream", return_value=fake_stream),
            patch.object(torch.cuda, "stream", return_value=_FakeStreamCtx()),
            patch.object(
                flashinfer_trtllm,
                "quantize_nvfp4_per_token_input",
                return_value=fake_pre_quant,
            ),
        ):
            minimax_m3.MiniMaxM3MoE.forward_normal(moe, x)
        self.assertEqual(len(seen_pre_quant), 1)
        self.assertIsInstance(
            seen_pre_quant[0], flashinfer_trtllm.Nvfp4PerTokenInputPreQuant
        )
        self.assertIs(seen_pre_quant[0].ready, fake_event)

        # Under TC piecewise CUDA graph, pre_quant must be skipped (not duplicated).
        seen_pre_quant.clear()
        with (
            patch.object(
                minimax_m3,
                "get_forward",
                return_value=SimpleNamespace(defer_moe_finalize=False),
            ),
            patch.object(minimax_m3, "get_is_capture_mode", return_value=True),
            patch.object(minimax_m3, "is_in_breakable_cuda_graph", return_value=False),
            patch.object(
                minimax_m3, "is_in_tc_piecewise_cuda_graph", return_value=True
            ),
            patch.object(torch.cuda, "current_stream", return_value=fake_stream),
            patch.object(torch.cuda, "stream", return_value=_FakeStreamCtx()),
            patch.object(
                flashinfer_trtllm,
                "quantize_nvfp4_per_token_input",
                side_effect=AssertionError("should not pre-quant under TC piecewise"),
            ),
        ):
            minimax_m3.MiniMaxM3MoE.forward_normal(moe, x)
        self.assertEqual(seen_pre_quant, [None])

    def test_fused_cache_store_leaves_a_scaled_index_k_to_the_pool(self):
        """The fused qk-norm/rope store writes index K unscaled; a non-unit idx_k scale
        must reach the pool's store, which divides by it before the fp8 cast."""
        from sglang.kernels.ops.attention import minimax_m3_qk_norm_rope
        from sglang.srt.models.minimax_common.amd import minimax_m3_hip

        fp8 = torch.float8_e4m3fn
        q = torch.empty(2, 128, dtype=torch.bfloat16)

        def stored_by_fusion(idx_k_scale, index_dtype):
            pool = SimpleNamespace(
                dtype=fp8,
                index_k_pool=SimpleNamespace(dtype=index_dtype),
                get_kv_buffer=lambda layer_id: (None, None),
                get_index_k_buffer=lambda layer_id: None,
            )
            attn = SimpleNamespace(
                _get_sparse_kv_pool=lambda: pool,
                _enable_hisparse=False,
                _can_use_rocm_sparse_qk_index_norm_rope=lambda *args: True,
                _sparse_qk_index_norm_rope=lambda *args: ("unfused",) * 4,
                _mark_sparse_kv_cached_by_fusion=lambda *args: None,
                attn=SimpleNamespace(
                    layer_id=0,
                    idx_k_scale_float=idx_k_scale,
                    k_scale_float=None,
                    v_scale_float=None,
                ),
                q_norm=SimpleNamespace(weight=q, variance_epsilon=1e-6),
                k_norm=SimpleNamespace(weight=q),
                index_q_norm=SimpleNamespace(weight=q),
                index_k_norm=SimpleNamespace(weight=q),
                rotary_emb=SimpleNamespace(cos_sin_cache=q, is_neox_style=True),
                head_dim=128,
                rotary_dim=64,
            )
            batch = SimpleNamespace(out_cache_loc=torch.zeros(2, dtype=torch.int64))
            with patch.object(
                minimax_m3_qk_norm_rope,
                "sparse_qk_index_gemma_rmsnorm_rope_cache",
                lambda *args, **kwargs: ("fused",) * 4,
            ):
                out = minimax_m3_hip.sparse_qk_index_norm_rope_cache(
                    attn, None, q, q, q, q, q, None, batch
                )
            return out[0] == "fused"

        self.assertTrue(stored_by_fusion(None, fp8))
        self.assertTrue(stored_by_fusion(1.0, fp8))
        self.assertFalse(stored_by_fusion(0.5, fp8))
        # a bf16 index cache ignores the scale on both paths
        self.assertTrue(stored_by_fusion(0.5, torch.bfloat16))


class TestMiniMaxM31Nvfp4Backend(CustomTestCase):
    def test_verify_replans_after_prefix_growth_without_mutating_input_lengths(self):
        from sglang.srt.layers.attention.minimax_sparse import msa_v1_backend as backend
        from sglang.srt.model_executor.forward_mode import ForwardMode

        class Plan:
            def __init__(self, **kwargs):
                self.query_length = kwargs["query_length"]
                self.fp8_attention = None
                self.page_table = self.final_seq_lens = None
                self.refreshes = 0

            def refresh(
                self,
                *,
                attention_plan,
                req_to_token,
                req_pool_indices,
                seq_lens,
                is_target_verify,
            ):
                self.refreshes += 1
                offset = self.query_length if is_target_verify else 0
                self.final_seq_lens = seq_lens.to(torch.int32) + offset

        obj = object.__new__(backend.MiniMaxSparseNvfp4AttnBackend)
        obj.speculative_num_draft_tokens = 8
        obj.page_size = obj.idx_head_dim = 128
        obj.req_to_token = torch.arange(1024).reshape(2, 512)
        obj._msa_v1_attention_workspace = None
        obj._msa_v1_q8kv4_decode_available = True
        obj._msa_v1_num_q_heads, obj._msa_v1_num_kv_heads = 32, 2
        obj._msa_v1_num_index_heads = 2
        obj._msa_v1_index_fp8_scratch = None
        obj._msa_v1_cuda_graph_plans = {}
        obj._msa_v1_cuda_graph_attention_plans = {}
        obj.forward_metadata = SimpleNamespace()
        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.tensor([126, 250]),
            req_pool_indices=torch.tensor([0, 1]),
        )
        with (
            patch.object(backend, "MSAV1DecodeIndexerPlan", Plan),
            patch.object(backend, "MSAV1DecodeAttentionPlan", Plan),
        ):
            first = obj._prepare_msa_v1_decode_plan(
                fb, use_cuda_graph=True, max_seq_len=512
            )
            self.assertEqual(first.query_length, 8)
            torch.testing.assert_close(
                first.final_seq_lens, torch.tensor([134, 258], dtype=torch.int32)
            )
            torch.testing.assert_close(fb.seq_lens, torch.tensor([126, 250]))
            fb.seq_lens += 3
            second = obj._prepare_msa_v1_decode_plan(
                fb, use_cuda_graph=True, max_seq_len=512
            )
            self.assertIs(first, second)
            torch.testing.assert_close(
                second.final_seq_lens, torch.tensor([137, 261], dtype=torch.int32)
            )
            fb.forward_mode = ForwardMode.DECODE
            decode = obj._prepare_msa_v1_decode_plan(
                fb, use_cuda_graph=True, max_seq_len=512
            )
            self.assertEqual(decode.query_length, 1)
            torch.testing.assert_close(
                decode.final_seq_lens, fb.seq_lens.to(torch.int32)
            )
        # One refresh per prepare, on the cached plan.
        self.assertEqual((first.refreshes, decode.refreshes), (2, 1))

    def test_decode_plan_pages_stay_within_indexer_limit_at_1m_context(self):
        """A 1M context with speculative headroom must not size the plan past
        the 8192 pages the MSA-v1 indexers address (server startup failed)."""
        from sglang.srt.layers.attention.minimax_sparse import msa_v1_backend as backend
        from sglang.srt.model_executor.forward_mode import ForwardMode

        class Plan:
            def __init__(self, **kwargs):
                self.max_pages = kwargs["max_pages"]
                self.fp8_attention = None
                self.page_table = self.final_seq_lens = None

            def refresh(self, **kwargs):
                pass

        obj = object.__new__(backend.MiniMaxSparseNvfp4AttnBackend)
        obj.speculative_num_draft_tokens = 8
        obj.page_size = obj.idx_head_dim = 128
        obj.req_to_token = None
        obj._msa_v1_attention_workspace = None
        obj._msa_v1_q8kv4_decode_available = True
        obj._msa_v1_num_q_heads, obj._msa_v1_num_kv_heads = 32, 2
        obj._msa_v1_num_index_heads = 2
        obj._msa_v1_index_fp8_scratch = None
        obj._msa_v1_cuda_graph_plans = {}
        obj._msa_v1_cuda_graph_attention_plans = {}
        obj.forward_metadata = SimpleNamespace()
        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.tensor([1]),
            req_pool_indices=torch.tensor([0]),
        )
        with (
            patch.object(backend, "MSAV1DecodeIndexerPlan", Plan),
            patch.object(backend, "MSAV1DecodeAttentionPlan", Plan),
        ):
            plan = obj._prepare_msa_v1_decode_plan(
                fb, use_cuda_graph=True, max_seq_len=(1 << 20) + 256
            )
        self.assertEqual(plan.max_pages, 8192)


class _TilingGather:
    def __init__(self, world_size):
        self.world_size = world_size
        self.input = None

    def all_gather(self, input_, dim):
        self.input = input_
        return torch.cat([input_] * self.world_size, dim=dim)


class TestMiniMaxVLDataParallelEncoder(CustomTestCase):
    def test_rank_without_an_image_builds_its_empty_embedding_on_the_tower_device(self):
        """A DP-encoder rank assigned no image still builds an empty embedding for
        the all-gather on `vision_model.device`, so the tower must define one."""
        tower = MiniMaxVLVisionModel.__new__(MiniMaxVLVisionModel)
        nn.Module.__init__(tower)
        tower.vision_model = nn.Module()
        tower.vision_model.embeddings = nn.Module()
        tower.vision_model.embeddings.patch_embedding = nn.Linear(1, 1, device="meta")
        tower.spatial_merge_size = 2
        tower.out_hidden_size = 4
        gather = _TilingGather(world_size=4)

        # Two images go to ranks 0 and 1 of 4, so rank 2 holds none.
        with get_parallel().override(
            attn_tp_size=4, attn_tp_rank=2, attn_tp_group=gather
        ):
            run_dp_sharded_mrope_vision_model(
                tower,
                torch.zeros(8, 3),
                [[1, 2, 2], [1, 2, 2]],
                rope_type="rope_3d",
            )

        self.assertEqual(gather.input.shape, (1, 4))
        self.assertEqual(gather.input.device, torch.device("meta"))


if __name__ == "__main__":
    unittest.main()
