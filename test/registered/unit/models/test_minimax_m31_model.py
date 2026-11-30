"""M3.1 config resolution, DSpark draft wiring, the deferred MoE handoff, the DP vision
encoder and the vision linears' aiter opt-out."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

import sglang.srt.layers.quantization.unquant as unquant
from sglang.srt.configs.minimax_vl import (
    MiniMaxM3VLConfig,
)
from sglang.srt.layers.dp_attention import initialize_dp_attention_flags
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.linear import LinearBase, ReplicatedLinear
from sglang.srt.models.dspark_minimax import DSparkMiniMaxDraftModel
from sglang.srt.models.minimax_m3 import (
    MiniMaxM3Model,
)
from sglang.srt.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration
from sglang.srt.models.minimax_vl_common import CLIPVisionConfig, MiniMaxVLVisionModel
from sglang.srt.multimodal.mm_utils import run_dp_sharded_mrope_vision_model
from sglang.srt.runtime_context import (
    SpawnRanks,
    get_parallel,
    override_platform,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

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
        obj._msa_v1_qmul4_available = True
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
        obj._msa_v1_qmul4_available = True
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


class _ReportsCuda(torch.Tensor):
    """A CPU tensor that reports is_cuda, so apply() takes the aiter branch."""

    @property
    def is_cuda(self):
        return True


class TestMiniMaxVLVisionLinearsSkipAiter(CustomTestCase):
    """The tower's token count changes with every image batch, so its linears skip
    aiter's tuned GEMMs; other layers keep them."""

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        args = ServerArgs(
            model_path="dummy",
            device="cpu",
            tp_size=1,
            mm_attention_backend="sdpa",
            mm_enable_dp_encoder=True,
        )
        publish(args, role="test", ranks=SpawnRanks(world_rank=0))
        initialize_dp_attention_flags(args)
        config = CLIPVisionConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_channels=3,
            image_size=56,
            patch_size=14,
            hidden_act="gelu",
            layer_norm_eps=1e-5,
            img_token_compression_config={
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
            },
            position_embedding_type="rope",
            rope_mode="3d",
            rope_theta=10000.0,
            vision_segment_max_frames=None,
        )
        tower = MiniMaxVLVisionModel(
            config, text_hidden_size=96, projector_hidden_size=96
        )
        self.linears = {
            name: module
            for name, module in tower.named_modules()
            if isinstance(module, LinearBase)
        }

    def test_every_vision_linear_is_flagged(self):
        # qkv, proj, fc1 and fc2 per layer, two projector and two patch-merger linears
        self.assertEqual(len(self.linears), 4 * 2 + 2 + 2)
        for name, layer in self.linears.items():
            self.assertIsInstance(layer.quant_method, unquant.UnquantizedLinearMethod)
            self.assertTrue(getattr(layer, "skip_aiter_gemm", False), name)
        other = ReplicatedLinear(64, 64, bias=False)
        self.assertFalse(hasattr(other, "skip_aiter_gemm"))

    def test_flagged_layer_bypasses_tgemm_on_the_aiter_path(self):
        calls = []

        def tgemm_mm(x, weight, bias=None, otype=None):
            calls.append(tuple(x.shape))
            return torch.zeros(x.shape[0], weight.shape[0])

        layer = self.linears["vision_model.encoder.layers.0.fc1"]
        with torch.no_grad():
            # create_weights allocates with torch.empty.
            layer.weight.copy_(torch.randn_like(layer.weight))
            layer.bias.copy_(torch.randn_like(layer.bias))
            x = torch.randn(3996, layer.weight.shape[1]).as_subclass(_ReportsCuda)
            ref = F.linear(x.as_subclass(torch.Tensor), layer.weight, layer.bias)
            with patch.multiple(
                unquant,
                create=True,  # tgemm and prefer_hipblaslt exist only with aiter
                _use_aiter=True,
                _skip_aiter_unquant=False,
                _use_tlx_gemm=False,
                _rowmajor_ok=False,
                _is_gfx1250=False,
                tgemm=SimpleNamespace(mm=tgemm_mm),
                prefer_hipblaslt=lambda *args: False,
            ):
                out = layer.quant_method.apply(layer, x, layer.bias)
                # Without the flag, the same call reaches tgemm.
                layer.skip_aiter_gemm = False
                layer.quant_method.apply(layer, x, layer.bias)

        torch.testing.assert_close(out.as_subclass(torch.Tensor), ref, rtol=0, atol=0)
        self.assertEqual(calls, [(3996, layer.weight.shape[1])])


if __name__ == "__main__":
    unittest.main()
