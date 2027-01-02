"""DeepSeek-V4 and DSpark must restore runtime state without rewriting saved weights."""

import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.kernels.ops.attention.dsv4.rope import (
    precompute_cos_sin_table,
    precompute_freqs_cis,
)
from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.arg_groups.engram_config import (
    EngramConfig,
    EngramLookup,
    EngramPlacement,
    EngramReplication,
)
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.layers import engram
from sglang.srt.layers.attention.dsv4.compressor import Compressor
from sglang.srt.layers.engram import EngramEmbedding
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import (
    Fp8GemmRunnerBackend,
    Mxfp8DenseGemmBackend,
)
from sglang.srt.model_loader.loader import PreshardedModelLoader
from sglang.srt.models import deepseek_v4
from sglang.srt.models.deepseek_v4 import (
    DeepseekV4ForCausalLM,
    DeepseekV4PlatformDecoderLayer,
    MQALayer,
)
from sglang.srt.models.deepseek_v4_dspark import (
    DeepseekV4ForCausalLMDSpark,
)
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    override_platform,
)
from sglang.srt.utils import is_hip
from sglang.srt.utils.aiter import use_aiter_bpreshuffle_gfx95
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-large")
register_amd_ci(est_time=5, suite="base-b-test-1-gpu-small-amd-mi35x")


def _norm(vals):
    norm = nn.Module()
    norm.weight = nn.Parameter(torch.tensor(vals), requires_grad=False)
    return norm


class _Attention(MQALayer):
    def __init__(self, idx, events):
        nn.Module.__init__(self)
        self.use_mega_attention = False
        self.attn_sink = nn.Parameter(
            torch.tensor([5.0, 6.0 + idx]), requires_grad=False
        )
        self._attn_sink_local_slice = slice(0, 2)
        self._attn_sink_local = torch.zeros(4)
        self.compress_ratio = 128
        self.compressor = SimpleNamespace(
            ape_converted=False,
            apply_ape_hotfix=lambda: events.append(("ape_hotfix", idx)),
        )


class _PlatformLayer(DeepseekV4PlatformDecoderLayer):
    def __init__(self, idx, events):
        nn.Module.__init__(self)
        self.input_layernorm = _norm([1.0 + idx, 2.0])
        self.post_attention_layernorm = _norm([3.0, 4.0 + idx])
        self.hc_pre_from_prev_sublayer = False
        self.self_attn = _Attention(idx, events)

    def bind_next(self, next_layer):
        self.bound_next = next_layer


class _TinyModel(DeepseekV4ForCausalLM):
    def __init__(self, events):
        nn.Module.__init__(self)
        self.quant_config = None
        self.wo_a_fp8 = False
        self._mhc_prewarmed_at_load = True
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(_PlatformLayer(i, events) for i in range(3))
        self.model.start_layer, self.model.end_layer = 0, 3


class TestDeepseekV4PreshardedPostLoad(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(torch.device("cuda"))

    def _assert_rebuilt(self, layers):
        for idx, layer in enumerate(layers):
            torch.testing.assert_close(
                layer._input_layernorm_weight_bf16,
                torch.tensor([1.0 + idx, 2.0], dtype=torch.bfloat16),
            )
            torch.testing.assert_close(
                layer._post_attention_layernorm_weight_bf16,
                torch.tensor([3.0, 4.0 + idx], dtype=torch.bfloat16),
            )
            torch.testing.assert_close(
                layer.self_attn._attn_sink_local,
                torch.tensor([5.0, 6.0 + idx, 0.0, 0.0]),
            )
        self.assertIs(layers[1].bound_next, layers[2])
        self.assertIsNone(layers[2].bound_next)

    def test_presharded_hook_matches_post_load_weights(self):
        for presharded in (False, True):
            with self.subTest(presharded=presharded):
                events = []
                model = _TinyModel(events)
                if presharded:
                    model.post_load_presharded_weights(
                        target_device=torch.device("cuda")
                    )
                else:
                    model.post_load_weights()
                self._assert_rebuilt(model.model.layers)
                self.assertEqual(
                    events, [] if presharded else [("ape_hotfix", i) for i in range(3)]
                )

    def test_nextn_presharded_hook_is_a_noop(self):
        model = _TinyModel([])
        model.model.decoder = model.model.layers[0]
        del model.model.layers
        model.post_load_presharded_weights(target_device=torch.device("cuda"))
        self.assertEqual(
            model.model.decoder.self_attn._attn_sink_local.count_nonzero(), 0
        )

    def test_presharded_finalizes_engram_and_restores_fp4_norm(self):
        model = _TinyModel([])
        embed = mock.Mock()
        embed.host_table.dirty = False
        model.model.layers[1].engram = SimpleNamespace(embed=embed)
        with (
            get_context().override_server_args(model_path="dummy"),
            get_exec().kernel.override(enable_deepseek_v4_fp4_indexer=True),
        ):
            c = Compressor(
                SimpleNamespace(hidden_size=16, rms_norm_eps=1e-6),
                layer_id=0,
                is_in_indexer=True,
                freqs_cis=torch.ones(4),
                compress_ratio=4,
                head_dim=64,
            )
        if not is_hip():
            c._init_fp4_norm_weight()
        c.norm.weight.data.fill_(3.0)
        c.ape_converted = False
        model.compressor = c
        model.post_load_presharded_weights(target_device=torch.device("cuda"))
        embed.finish_load.assert_called_once_with(label="layer 1")
        self.assertTrue(embed.host_table.dirty)
        self.assertTrue(c.ape_converted)
        torch.testing.assert_close(c.norm.fp4_weight_bf16, c.norm.weight.bfloat16())

    @staticmethod
    def _block_fp8_layer(backend, n=128, k=128):
        layer = nn.Linear(k, n, bias=False)
        method = layer.quant_method = Fp8LinearMethod(
            Fp8Config(
                is_checkpoint_fp8_serialized=True,
                weight_block_size=[32, 32],
                scale_fmt="ue8m0",
            )
        )
        method.block_fp8_as_mxfp8 = True
        method.mxfp8_dense_backend = backend
        layer.weight_scale_inv = nn.Parameter(
            torch.zeros(n // 32, k // 32), requires_grad=False
        )
        return layer

    def test_block_fp8_views_use_restored_scales(self):
        """A failed placeholder conversion must not disable MXFP8 after reload."""
        model = _TinyModel([])
        layer = model.model.layers[0].proj = self._block_fp8_layer(
            Mxfp8DenseGemmBackend.GFX95_DOT_SCALED
            if is_hip()
            else Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
        )
        model.prepare_presharded_weights(set())
        layer.quant_method._prepare_block_fp8_as_mxfp8(layer)
        self.assertFalse(layer.block_fp8_mxfp8_ready)
        saved = layer.weight.detach().clone()
        layer.weight_scale_inv.copy_(torch.exp2(torch.arange(-8, 8).float().view(4, 4)))
        model.post_load_presharded_weights(target_device=torch.device("cuda"))
        self.assertTrue(layer.block_fp8_mxfp8_ready)
        torch.testing.assert_close(layer.weight, saved)
        scales = (
            torch.arange(119, 135, dtype=torch.uint8)
            .view(4, 4)
            .repeat_interleave(32, 0)
        )
        if is_hip():
            torch.testing.assert_close(layer.weight_scale_inv_mx, scales)
        else:
            from flashinfer import block_scale_interleave

            torch.testing.assert_close(
                layer.weight_scale_inv_swizzled, block_scale_interleave(scales)
            )

    @unittest.skipIf(is_hip(), "FlashInfer requires CUDA")
    def test_offloaded_scales_are_rebuilt_on_device_then_restored(self):
        from flashinfer import block_scale_interleave

        model = _TinyModel([])
        layer = model.model.layers[0].proj = self._block_fp8_layer(
            Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
        ).cpu()
        layer.weight_scale_inv.fill_(2)
        model.post_load_presharded_weights(target_device=torch.device("cuda"))
        self.assertTrue(layer.block_fp8_mxfp8_ready)
        self.assertTrue(all(p.device.type == "cpu" for p in layer.parameters()))
        expected = block_scale_interleave(torch.full((128, 4), 128, dtype=torch.uint8))
        torch.testing.assert_close(layer.weight_scale_inv_swizzled, expected.cpu())

    @unittest.skipUnless(is_hip(), "Native gfx950 MXFP8 layout")
    def test_native_mxfp8_packs_before_copy_only_with_saved_scales(self):
        """The packed weight includes K padding. Plain checkpoints must keep their 2D layout."""
        backend = Mxfp8DenseGemmBackend.GFX95_MXFP8_NATIVE

        def build():
            model = _TinyModel([])
            proj = model.model.layers[0].proj = self._block_fp8_layer(backend, k=160)
            proj.weight.data = proj.weight.data.to(torch.float8_e4m3fn)
            return model, proj

        for packed in (True, False):
            src, original = build()
            dst, proj = build()
            original.weight_scale_inv.fill_(2 if packed else 3)
            original.quant_method._prepare_block_fp8_as_mxfp8(original)
            saved = src.state_dict()
            dst.prepare_presharded_weights(set(saved))
            proj.quant_method._prepare_block_fp8_as_mxfp8(proj)
            dst.load_state_dict(saved)
            dst.post_load_presharded_weights(target_device=torch.device("cuda"))
            self.assertEqual(proj.block_fp8_mxfp8_ready, packed)
            self.assertTrue(
                torch.equal(
                    proj.weight.view(torch.uint8), original.weight.view(torch.uint8)
                )
            )
            if packed:
                self.assertTrue(proj.mxfp8_native_ready)
                torch.testing.assert_close(
                    proj.weight_scale_mx_e8m0, original.weight_scale_mx_e8m0
                )

    def test_grouped_fp8_wo_a_layout_before_copy(self):
        model = _TinyModel([])
        layers = model.model.layers
        model.wo_a_fp8 = True
        for layer in layers:
            attn = layer.self_attn
            attn.n_local_groups = 1
            attn.o_lora_rank = 1024
            attn.wo_a = SimpleNamespace(
                weight=torch.empty(1024, 4096, device="meta"),
                weight_scale_inv=nn.Parameter(torch.empty(8, 32), requires_grad=False),
            )
        with (
            mock.patch.object(deepseek_v4, "_FP8_WO_A_UE8M0", False),
            mock.patch.object(deepseek_v4, "_wo_a_weight_scale_to_e8m0", None),
        ):
            model.prepare_presharded_weights(set())
        for layer in layers:
            scale = layer.self_attn.wo_a.weight_scale_inv
            self.assertEqual(scale.shape, (1, 8, 32))
            self.assertFalse(scale.format_ue8m0)

    @unittest.skipIf(is_hip(), "FlashInfer MegaAttention is CUDA-only")
    def test_mega_rebuild_does_not_permute_saved_query_weights(self):
        from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega

        model = _TinyModel([])
        attn = model.model.layers[0].self_attn
        attn.use_mega_attention = True
        attn.use_sm103_wo_a_einsum = False
        attn.n_local_heads = 64
        attn.n_local_groups = 1
        attn.o_lora_rank = 128
        attn.wo_a = nn.Linear(4096, 128, bias=False, dtype=torch.bfloat16)
        attn.wq_b = self._block_fp8_layer(
            Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL, n=64 * 512
        )
        method = attn.wq_b.quant_method
        model.prepare_presharded_weights(set())
        self.assertEqual(attn.wq_b.weight_scale_inv.shape, (2048, 4))
        self.assertEqual(method.weight_block_size, [16, 32])
        method._prepare_block_fp8_as_mxfp8(attn.wq_b)
        saved = attn.wq_b.weight.detach().clone()
        attn.wq_b.weight_scale_inv.fill_(2)
        model.post_load_presharded_weights(target_device=torch.device("cuda"))
        self.assertTrue(attn.wq_b.block_fp8_mxfp8_ready)
        self.assertTrue((attn.wq_b.weight_scale_inv_swizzled == 128).all())
        self.assertTrue(attn.mega_wq_b_permuted)
        expected = mega.quantize_wo_a(
            mega.interleave_output_columns(attn.wo_a.weight.view(1, 128, 4096))
        )
        for actual, want in zip(attn.mega_wo_a, expected, strict=True):
            self.assertTrue(
                torch.equal(
                    actual.contiguous().view(torch.uint8),
                    want.contiguous().view(torch.uint8),
                )
            )
        torch.testing.assert_close(attn.wq_b.weight, saved)

    def test_shared_rope_tables_stay_out_of_presharded_extras(self):
        model = _TinyModel([])
        model.attn = nn.Module()
        model.attn.register_buffer("freqs_cis", torch.ones(4), persistent=False)
        model.attn.mega_cos_sin_cache = torch.zeros(4)
        model.attn.indexer = nn.Module()
        model.attn.indexer.compressor = nn.Module()
        model.attn.compressor = nn.Module()
        for consumer in (
            model.attn.compressor,
            model.attn.indexer,
            model.attn.indexer.compressor,
        ):
            consumer.freqs_cis = model.attn.freqs_cis
        model.attn.other = torch.ones(2)
        self.assertEqual(
            set(PreshardedModelLoader._collect_extra_tensors(model)), {"attn.other"}
        )
        # Legacy dumps contain aliases; loading one must keep the constructor's table.
        loader = PreshardedModelLoader(
            LoadConfig(model_loader_extra_config={"verify_on_load": True})
        )
        name = "attn.indexer.compressor.freqs_cis"
        hashes = []
        loader._apply_presharded_file(
            items=[dict(name=name, stored_key=name, is_extra=True)],
            cached={name: torch.zeros(4, device="cpu")},
            model=model,
            state_dict={},
            target_device=torch.device("cuda"),
            loaded_param_keys=set(),
            verify_hashes=hashes,
        )
        self.assertIs(model.attn.indexer.compressor.freqs_cis, model.attn.freqs_cis)
        self.assertEqual(hashes[0][0], name)

    def test_dspark_presharded_hook_rebuilds_stage_caches(self):
        class TinyDSpark(DeepseekV4ForCausalLMDSpark):
            def __init__(self):
                nn.Module.__init__(self)
                self.stages = nn.ModuleList([_PlatformLayer(0, [])])

        model = TinyDSpark()
        model.post_load_presharded_weights(target_device=torch.device("cuda"))
        stage = model.stages[0]
        torch.testing.assert_close(
            stage._input_layernorm_weight_bf16,
            torch.tensor([1.0, 2.0], dtype=torch.bfloat16),
        )

    def _v4_block128_cache(self):
        loader = PreshardedModelLoader(LoadConfig())
        config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v4"),
            quantization="fp8",
            dtype=torch.bfloat16,
            is_draft_model=False,
            model_path=self.enterContext(tempfile.TemporaryDirectory()),
        )
        self.enterContext(get_context().override_server_args(model_path="dummy"))
        self.enterContext(
            mock.patch.object(
                loader, "_compute_structural_signature", return_value="same"
            )
        )
        self.enterContext(
            mock.patch("sglang.srt.layers.dp_attention.get_moe_cp_size", return_value=1)
        )
        self.enterContext(
            get_flags().moe.override(runner_backend=MoeRunnerBackend.TRITON)
        )
        return loader, config

    def test_v4_block128_cache_separates_preshuffled_projections(self):
        """Plain and (16, 16)-shuffled weights have identical meta shapes and dtypes."""
        loader, config = self._v4_block128_cache()

        def directory(backend):
            with mock.patch.object(fp8_utils, "FP8_GEMM_RUNNER_BACKEND", backend):
                return loader._presharded_dir(config)

        with (
            override_platform(is_gfx95=True),
            mock.patch.object(fp8_utils, "_use_aiter_ck", True),
            mock.patch(
                "sglang.srt.utils.aiter.use_aiter_bpreshuffle_gfx95", return_value=True
            ) as enabled,
        ):
            plain = directory(Fp8GemmRunnerBackend.TRITON)
            self.assertNotEqual(plain, directory(Fp8GemmRunnerBackend.AITER))
            enabled.return_value = False
            self.assertEqual(plain, directory(Fp8GemmRunnerBackend.AITER))

    def test_v4_block128_warm_projection_matches_raw(self):
        """Reload the same checkpoint with each backend's original projection layout."""
        n, k = 4096, 1024
        x = torch.randn(16, k, dtype=torch.bfloat16)
        weight = torch.randn(n, k).to(torch.float8_e4m3fn)
        scales = torch.rand(n // 128, k // 128, dtype=torch.float32) + 0.5
        quant = Fp8Config(
            is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
        )

        def build(*args):
            layer = nn.Module()
            layer.weight = nn.Parameter(torch.empty_like(weight), requires_grad=False)
            layer.weight_scale_inv = nn.Parameter(
                torch.zeros_like(scales), requires_grad=False
            )
            layer.orig_dtype = torch.bfloat16
            layer.quant_method = Fp8LinearMethod(quant)
            return layer

        backends = [Fp8GemmRunnerBackend.TRITON]
        if use_aiter_bpreshuffle_gfx95():
            backends.append(Fp8GemmRunnerBackend.AITER)
        loader, config = self._v4_block128_cache()
        with (
            mock.patch.object(loader, "model_quant_config", return_value=quant),
            mock.patch(
                "sglang.srt.model_loader.loader._initialize_model", side_effect=build
            ),
        ):
            expected = {}
            for backend in backends:
                with mock.patch.object(fp8_utils, "FP8_GEMM_RUNNER_BACKEND", backend):
                    raw = build()
                    raw.weight.copy_(weight)
                    raw.weight_scale_inv.copy_(scales)
                    raw.quant_method.process_weights_after_loading(raw)
                    expected[backend] = raw.quant_method.apply(raw, x)
                    shard = loader._collect_shard_config(config)
                    path = loader._presharded_dir(config, shard)
                    loader._ensure_presharded_dir_writable(path)
                    loader._dump_state_to_disk(raw.state_dict(), {}, path, shard)
            for backend in backends:
                with mock.patch.object(fp8_utils, "FP8_GEMM_RUNNER_BACKEND", backend):
                    warm = loader.load_model(
                        model_config=config, device_config=DeviceConfig(device="cuda")
                    )
                    torch.testing.assert_close(
                        warm.quant_method.apply(warm, x),
                        expected[backend],
                        rtol=0,
                        atol=0,
                    )

    def test_v41_layout_key_distinguishes_attention_quantization_and_group_slots(self):
        from sglang.kernels.ops.gemm import mxfp8_aiter_gfx95
        from sglang.srt.environ import envs
        from sglang.srt.layers.quantization import fp8_hip

        loader = PreshardedModelLoader(LoadConfig())
        config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41"),
            quantization="fp8",
            dtype=torch.bfloat16,
            is_draft_model=False,
        )
        with (
            get_context().override_server_args(model_path="dummy"),
            mock.patch.object(
                loader, "_compute_structural_signature", return_value="same"
            ),
            mock.patch(
                "sglang.srt.layers.dp_attention.get_moe_cp_size", return_value=1
            ),
            get_flags().moe.override(runner_backend=MoeRunnerBackend.TRITON),
            get_exec().kernel.override(dsv4_attn_backend="flashmla"),
        ):
            plain = loader._collect_shard_config(config)
            with get_exec().kernel.override(dsv4_attn_backend="flashmla_mega"):
                self.assertNotEqual(plain, loader._collect_shard_config(config))
            with (
                mock.patch(
                    "sglang.srt.layers.quantization.fp8_utils.resolve_block_fp8_mxfp8_backend",
                    return_value=Mxfp8DenseGemmBackend.GFX95_MXFP8_NATIVE,
                ) as backend,
                mock.patch.object(
                    mxfp8_aiter_gfx95, "_aiter_has_preshuffled_mxfp8"
                ) as support,
                mock.patch.object(
                    fp8_hip, "_flydsl_mxfp8_module", return_value=None
                ) as flydsl,
            ):
                native = loader._collect_shard_config(config)
                backend.return_value = Mxfp8DenseGemmBackend.GFX95_MXFP8_AITER
                support.return_value = True
                with envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE.override(False):
                    unshuffled = loader._collect_shard_config(config)
                    flydsl.return_value = object()
                    self.assertNotEqual(
                        unshuffled, loader._collect_shard_config(config)
                    )
                    flydsl.return_value = None
                self.assertNotEqual(native, unshuffled)
                with envs.SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE.override(True):
                    self.assertNotEqual(
                        unshuffled, loader._collect_shard_config(config)
                    )
                    support.return_value = False
                    self.assertEqual(unshuffled, loader._collect_shard_config(config))
            group = EngramConfig.from_dict(
                dict(replication="group_shards", group_size=4, group_store="unused")
            )
            with (
                get_exec().offload.override(engram_config=group),
                mock.patch.object(engram, "get_engram_group_slot", side_effect=[0, 1]),
            ):
                first = loader._collect_shard_config(config)
                self.assertNotEqual(first, loader._collect_shard_config(config))

    def test_meta_construction_does_not_cache_meta_rope_tables(self):
        """A meta pass cannot seed a CPU or GPU table, and only same-device calls share it."""
        args = (64, 128, 0, 10_000, 1.0, 32, 1)
        for table in (precompute_freqs_cis, precompute_cos_sin_table):
            table.cache_clear()
            self.addCleanup(table.cache_clear)
            with torch.device("meta"):
                self.assertTrue(table(*args).is_meta)
            with torch.device("cpu"):
                self.assertEqual(table(*args).device.type, "cpu")
            gpu = table(*args)
            self.assertTrue(gpu.is_cuda)
            self.assertIs(table(*args), gpu)


class TestEngramMetaHostTable(CustomTestCase):
    def _build_under_meta(self, config: EngramConfig, weight_dtype: torch.dtype):
        with (
            mock.patch.object(
                engram,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=2, tp_rank=0, tp_group=None),
            ),
            mock.patch.object(engram, "resolve_engram_config", return_value=config),
            # The real table mmaps and cudaHostRegisters the rows for the process.
            mock.patch.object(
                engram, "_HostTable", side_effect=AssertionError("host table")
            ),
            mock.patch.object(engram, "_PeerShards", side_effect=AssertionError),
            mock.patch.object(engram, "_GroupShards", side_effect=AssertionError),
            torch.device("meta"),
        ):
            return EngramEmbedding(
                num_embeddings=1024,
                dim=256,
                layer_id=0,
                column_bounds=(0, 256, 512, 768, 1024),
                weight_dtype=weight_dtype,
            )

    def test_per_rank_fp8_table_is_meta(self):
        emb = self._build_under_meta(
            EngramConfig(placement=EngramPlacement.CPU), torch.float8_e4m3fn
        )
        self.assertIsNone(emb.host_table)
        self.assertTrue(emb.weight.is_meta and emb.scale.is_meta)
        self.assertEqual(tuple(emb.weight.shape), (512, 256))
        self.assertEqual(emb.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(emb.scale.shape), (512, 256 // FP8_BLOCK_SIZE))
        self.assertEqual(emb.scale.dtype, torch.float8_e8m0fnu)

    def test_per_node_mxfp4_table_is_meta(self):
        emb = self._build_under_meta(
            EngramConfig(
                placement=EngramPlacement.CPU, replication=EngramReplication.PER_NODE
            ),
            torch.uint8,
        )
        self.assertIsNone(emb.host_table)
        self.assertTrue(emb.weight.is_meta and emb.scale.is_meta)
        self.assertEqual(tuple(emb.weight.shape), (1024, 128))
        self.assertEqual(emb.weight.dtype, torch.uint8)
        self.assertEqual(tuple(emb.scale.shape), (1024, 256 // FP8_BLOCK_SIZE))

    def test_meta_pass_never_maps_peer_or_group_shards(self):
        for config in (
            EngramConfig(lookup=EngramLookup.PEER_READ),
            EngramConfig(
                lookup=EngramLookup.PEER_READ,
                replication=EngramReplication.GROUP_SHARDS,
                group_size=4,
            ),
        ):
            with self.subTest(replication=config.replication):
                emb = self._build_under_meta(config, torch.float8_e4m3fn)
                self.assertIsNone(emb.peer)
                self.assertTrue(emb.weight.is_meta and emb.scale.is_meta)
                self.assertEqual(
                    emb.weight.shape, (1024 // (config.group_size or 2), 256)
                )


if __name__ == "__main__":
    unittest.main()
