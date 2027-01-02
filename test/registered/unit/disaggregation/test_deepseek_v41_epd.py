"""Contracts for DeepSeek-V4.1 encoder/language disaggregation, mixed-shard weight filtering, and CP BCG multimodal chunk fallback."""

import asyncio
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import safetensors
import torch
from PIL import Image
from safetensors.torch import save_file

import sglang.srt.layers.cp.bcg.dsv4_bcg as dsv4_bcg
import sglang.srt.model_executor.encoder_swa_replay as swa_replay
import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.weight_utils as weight_utils_mod
import sglang.srt.models.deepseek_v4 as dsv4
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_encoder_disaggregation
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.disaggregation.encoder.preprocessor import (
    EncoderPreprocessor,
    EncoderPreprocessResult,
)
from sglang.srt.disaggregation.encoder.server import (
    EncodeContext,
    InternalError,
    MMEncoder,
    _normalize_encoder_embeddings,
)
from sglang.srt.layers.cp.bcg.bcg import PrefillCPBCGInput
from sglang.srt.layers.cp.bcg.dsv4_bcg import DSV4CPBCGInput
from sglang.srt.layers.cp.bcg.interleave_bcg import InterleaveCPBCGInput
from sglang.srt.managers.mm_utils import (
    _collect_embedding_pool_leases,
    _record_embedding_pool_leases,
)
from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.managers.scheduler_components.dp_attn import (
    _local_prefill_cuda_graph_vote,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    image_token_types,
    num_image_tokens,
    patchify_image,
    resolve_cpu_patchify,
)
from sglang.srt.multimodal.encoder_preprocessing import (
    EncoderPreprocessOutput,
    resolve_encoder_media_processor_config,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_SERVER = "sglang.srt.disaggregation.encoder.server"
_PGR = "sglang.srt.model_executor.runner.prefill_cuda_graph_runner"


def _img_item(h: int, w: int) -> MultimodalDataItem:
    return MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=torch.zeros((h * w, 3, 4, 4)),
        model_specific_data={"n_vit_h": h, "n_vit_w": w},
    )


def _make_v41_config(**overrides):
    cfg = dict(
        model_type="deepseek_v41",
        architectures=["DeepseekV4ForCausalLM"],
        hidden_size=16,
        num_hidden_layers=2,
        n_routed_experts=4,
        n_shared_experts=1,
        q_lora_rank=8,
        vocab_size=256,
        tie_word_embeddings=False,
        vision_n_layers=1,
        vision_dim=16,
        vision_n_heads=2,
        vision_inter_dim=16,
        vision_patch_size=4,
        vision_rope_theta=10000.0,
        vision_downsample_ratio=3,
        vision_max_n_token=64,
        vision_min_pixels=16,
        vision_max_wh_ratio=None,
        image_token_id=129264,
        encoder_only=False,
        language_only=False,
        language_model_only=False,
    )
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


class _TestDeepseekV41ImageProcessor(DeepseekV41ImageProcessor):
    def __init__(self, image_token_id: int = 129264, downsample_ratio: int = 3):
        self.image_token_id = image_token_id
        self.hf_config = SimpleNamespace(
            image_token_id=image_token_id, vision_downsample_ratio=downsample_ratio
        )
        self._processor = SimpleNamespace(
            encode=lambda text: [
                image_token_id if tok == "<image>" else (10 + idx)
                for idx, tok in enumerate(text.split())
            ]
        )


class _TestMMEncoder(MMEncoder):
    def __init__(self):
        self.model_type = "deepseek_v41"
        self.cache_namespace = "sha256:" + "0" * 64
        self.mm_cache = MagicMock()
        self.mm_cache_lock = asyncio.Lock()


class _TestEncoderPreprocessor(EncoderPreprocessor):
    def __init__(self, hf_config):
        self.model_type = "deepseek_v41"
        self.model_config = SimpleNamespace(hf_config=hf_config)
        self.image_processor = None


class _TestCPBCGRunner(PrefillCudaGraphRunner):
    def __init__(self, cp_input, *, vision=None):
        self.__dict__.update(
            enable_cp_bcg_capture=True,
            prefill_cp_bcg_input=cp_input,
            _text_only_bcg=False,
            _is_full_backend=False,
            _fa4_prefill=False,
            _captured_attn_metadata_max_bs=None,
            enable_lora=False,
            prefer_eager_mixed_prefill=False,
            _captured_mha_companion=False,
            _capture_chunked_prefix=False,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            max_context_size=None,
            max_seq_len=None,
            max_num_tokens=16,
            capture_num_tokens=[4, 8, 16],
            _backend_prefill_graph_replay_matches_eager=None,
            _backend_can_run_prefill_cuda_graph=None,
            _backend_vote_prefill_cuda_graph=None,
            model_runner=SimpleNamespace(model=SimpleNamespace(vision=vision)),
        )


def _fake_parallel(pp_world_size: int = 1):
    return SimpleNamespace(
        tp_size=1,
        attn_cp_size=1,
        pp_group=SimpleNamespace(
            world_size=pp_world_size, is_first_rank=True, is_last_rank=True
        ),
        enable_dp_lm_head=False,
    )


def _build_encoder_only_model(config=None, mm_enable_dp_encoder: bool = False):
    config = config or _make_v41_config(encoder_only=True)
    vit = torch.nn.Module()
    vit.patch_embed = torch.nn.Module()
    vit.patch_embed.proj = torch.nn.Linear(48, config.vision_dim)
    blk = torch.nn.Module()
    blk.attn = torch.nn.Module()
    blk.attn.qkv_proj = torch.nn.Linear(config.vision_dim, 3 * config.vision_dim, False)
    blk.attn.proj = torch.nn.Linear(config.vision_dim, config.vision_dim, False)
    vit.blocks = torch.nn.ModuleList([blk])
    aligner = torch.nn.Linear(config.vision_dim, config.hidden_size)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        mm_cfg = SimpleNamespace(
            mm_enable_dp_encoder=mm_enable_dp_encoder,
            image_processor_backend="auto",
        )
        with (
            patch.object(dsv4, "_is_hip", False),
            patch.object(dsv4, "get_parallel", return_value=_fake_parallel()),
            patch.object(dsv4, "get_mm", return_value=mm_cfg),
            patch.object(dsv4, "get_num_fused_shared_experts", return_value=0),
            patch.object(dsv4, "ViT", return_value=vit),
            patch.object(dsv4, "Aligner", return_value=aligner),
            patch.object(dsv4, "DeepseekV4Model", side_effect=AssertionError("no LM")),
        ):
            return dsv4.DeepseekV4ForCausalLM(config)
    finally:
        torch.set_default_dtype(prev_dtype)


def _build_lm_model(
    cfg,
    *,
    with_vl_bias: bool = True,
    encoder_transfer_backend: str = "mooncake",
    allow_vision: bool = False,
):
    lm = torch.nn.Module()
    lm.start_layer, lm.end_layer = 0, 1
    layer0 = torch.nn.Module()
    if with_vl_bias:
        layer0.mlp = torch.nn.Module()
        layer0.mlp.gate = torch.nn.Module()
        layer0.mlp.gate.e_score_correction_bias_vl = torch.nn.Parameter(torch.zeros(4))
    lm.layers = torch.nn.ModuleList([layer0])
    lm.embed_tokens = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size)
    lm.get_input_embeddings = lambda: lm.embed_tokens
    tp_ctx = SimpleNamespace(init_context=lambda *a, **kw: None)
    vit_patch = (
        patch.object(dsv4, "ViT", return_value=torch.nn.Module())
        if allow_vision
        else patch.object(dsv4, "ViT", side_effect=AssertionError("no ViT"))
    )
    with (
        patch.object(dsv4, "_is_hip", False),
        patch.object(dsv4, "get_parallel", return_value=_fake_parallel()),
        patch.object(
            dsv4,
            "get_disagg",
            return_value=SimpleNamespace(
                encoder_transfer_backend=encoder_transfer_backend
            ),
        ),
        patch.object(
            dsv4,
            "get_mm",
            return_value=SimpleNamespace(mm_enable_dp_encoder=False),
        ),
        patch.object(
            dsv4,
            "resolve_cpu_patchify",
            side_effect=AssertionError("encoder-only only"),
        ),
        patch.object(dsv4, "_v41_vision_a2a_supported", return_value=True),
        patch.object(dsv4, "get_num_fused_shared_experts", return_value=0),
        patch.object(dsv4, "DeepseekV4Model", return_value=lm),
        patch.object(dsv4, "Aligner", return_value=torch.nn.Module()),
        patch.object(dsv4, "ParallelLMHead", return_value=torch.nn.Linear(16, 256)),
        patch.object(dsv4, "LogitsProcessor", return_value=torch.nn.Identity()),
        patch.object(dsv4, "lm_head_vp_group", return_value=None),
        patch.object(dsv4, "get_attn_tp_context", return_value=tp_ctx),
        vit_patch,
    ):
        return dsv4.DeepseekV4ForCausalLM(cfg)


class _StubV41(torch.nn.Module):
    vision_weight_prefixes = dsv4.DeepseekV4ForCausalLM.vision_weight_prefixes

    def __init__(self, *, include_vision: bool = True, include_lm: bool = True):
        super().__init__()
        if include_vision:
            self.vision = torch.nn.Linear(4, 4, bias=False)
            self.aligner = torch.nn.Linear(4, 4, bias=False)
            self.image_start = torch.nn.Parameter(torch.zeros(4))
        if include_lm:
            self.model = torch.nn.Linear(4, 4, bias=False)
            self.lm_head = torch.nn.Linear(4, 4, bias=False)


class _FnModule(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def forward(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


class TestDeepseekV41EncoderDisaggregationHook(CustomTestCase):
    def _run_hook(
        self,
        *,
        model_type: str = "deepseek_v41",
        vision_n_layers: int = 32,
        encoder_transfer_backend: str = "mooncake",
        **kwargs,
    ):
        sa = ServerArgs(
            model_path="dummy",
            device="cpu",
            encoder_transfer_backend=encoder_transfer_backend,
            **kwargs,
        )
        hf_cfg = SimpleNamespace(
            architectures=["DeepseekV4ForCausalLM"],
            model_type=model_type,
            vision_n_layers=vision_n_layers,
        )
        sa._model_config = SimpleNamespace(hf_config=hf_cfg)
        handle_encoder_disaggregation(sa)
        return sa

    def test_accepts_and_validates_deepseek_v41_roles(self):
        self._run_hook(encoder_only=True)
        self._run_hook(language_only=True)
        sa = self._run_hook(language_only=True, encoder_transfer_backend="auto")
        self.assertEqual(
            resolution_result(sa, "encoder_transfer_backend"), "zmq_to_scheduler"
        )
        for kwargs in (
            dict(encoder_only=True, model_type="deepseek_v4", vision_n_layers=0),
            dict(language_only=True, model_type="deepseek_v41", vision_n_layers=0),
            dict(encoder_only=True, model_type="deepseek_v41", vision_n_layers=None),
        ):
            with self.assertRaisesRegex(ValueError, "vision-enabled DeepSeek-V4.1"):
                self._run_hook(**kwargs)
        with self.assertRaisesRegex(
            ValueError, "--enable-adaptive-dispatch-to-encoder is not supported"
        ):
            self._run_hook(language_only=True, enable_adaptive_dispatch_to_encoder=True)

    def test_rejects_attn_dp_with_scheduler_mm_receiver_only(self):
        for backend in ("auto", "zmq_to_scheduler", "mooncake"):
            with (
                self.subTest(backend=backend),
                self.assertRaisesRegex(ValueError, "zmq_to_tokenizer"),
            ):
                self._run_hook(
                    language_only=True,
                    tp_size=4,
                    attn_dp_size=4,
                    encoder_transfer_backend=backend,
                )
        for kwargs in (
            dict(
                language_only=True,
                tp_size=4,
                attn_dp_size=4,
                encoder_transfer_backend="zmq_to_tokenizer",
            ),
            dict(
                language_only=True,
                tp_size=4,
                dp_size=2,
                attn_dp_size=1,
                encoder_transfer_backend="mooncake",
            ),
            dict(
                language_only=False,
                tp_size=4,
                attn_dp_size=4,
                encoder_transfer_backend="auto",
            ),
        ):
            self._run_hook(**kwargs)


class TestDeepseekV41ModelEPD(CustomTestCase):
    def test_encoder_only_init_and_lifecycle_guards(self):
        model = _build_encoder_only_model()
        self.assertIsNotNone(model.vision)
        self.assertIsNotNone(model.aligner)
        self.assertFalse(model.use_data_parallel)
        self.assertTrue(
            _build_encoder_only_model(mm_enable_dp_encoder=True).use_data_parallel
        )
        self.assertEqual(
            (model.model, model.lm_head, model.logits_processor), (None, None, None)
        )
        self.assertEqual((model.start_layer, model.end_layer), (0, 0))
        self.assertEqual(next(model.parameters()).dtype, torch.bfloat16)
        self.assertTrue(
            resolve_encoder_media_processor_config(model).preprocess_off_event_loop
        )
        self.assertFalse(model.wants_prefill_autotune())
        self.assertEqual(model.autotune_prefill_kernels(8, dtype=torch.bfloat16), 0)
        model.post_load_weights()
        model.precompile_kernels_after_loading()
        # DeepseekV4ForCausalLMDSpark aliases precompile_kernels_after_loading without `self.model`.
        dspark_stub = torch.nn.Module()
        dspark_stub.config = _make_v41_config(language_only=True)
        with patch.object(
            dsv4,
            "get_platform",
            return_value=SimpleNamespace(is_blackwell=False, is_sm90=False),
        ):
            dsv4.DeepseekV4ForCausalLM.precompile_kernels_after_loading(dspark_stub)
        with self.assertRaises(RuntimeError):
            model.forward(
                torch.zeros(1, dtype=torch.long), torch.zeros(1), SimpleNamespace()
            )
        with self.assertRaises(AttributeError):
            model.get_input_embeddings()
        with self.assertRaises(AttributeError):
            model.get_embed_and_head()

        cfg = _make_v41_config(encoder_only=True, vision_n_layers=0)
        with (
            patch.object(dsv4, "_is_hip", False),
            patch.object(dsv4, "get_parallel", return_value=_fake_parallel()),
            patch.object(dsv4, "get_num_fused_shared_experts", return_value=0),
            self.assertRaisesRegex(ValueError, "--encoder-only requires"),
        ):
            dsv4.DeepseekV4ForCausalLM(cfg)

    def test_encoder_only_shard_filter_and_load_weights(self):
        model = _build_encoder_only_model()
        for name in (
            "vision.patch_embed.proj.weight",
            "aligner.weight",
            "image_start",
            "image_end",
            "image_newline",
        ):
            self.assertFalse(model.is_unused_checkpoint_weight(name))
        for name in (
            "embed.weight",
            "layers.0.attn.wo_a.weight",
            "layers.1.engram.table.weight",
        ):
            self.assertTrue(model.is_unused_checkpoint_weight(name))

        qkv = torch.full_like(model.vision.blocks[0].attn.qkv_proj.weight, 2.0)
        wo = torch.full_like(model.vision.blocks[0].attn.proj.weight, 3.0)
        img_start = torch.full_like(model.image_start, 5.0)
        model.load_weights(
            [
                ("layers.0.attn.wo_a.weight", torch.zeros(4, 4, dtype=torch.bfloat16)),
                ("embed.weight", torch.zeros(4, 4, dtype=torch.bfloat16)),
                ("vision.blocks.0.attn.wqkv.weight", qkv),
                ("vision.blocks.0.attn.wo.weight", wo),
                ("image_start", img_start),
            ]
        )
        torch.testing.assert_close(model.vision.blocks[0].attn.qkv_proj.weight, qkv)
        torch.testing.assert_close(model.vision.blocks[0].attn.proj.weight, wo)
        torch.testing.assert_close(model.image_start, img_start)

        with tempfile.TemporaryDirectory() as tmpdir:
            s_vit = os.path.join(tmpdir, "model-00001.safetensors")
            s_img = os.path.join(tmpdir, "model-00002.safetensors")
            s_llm = os.path.join(tmpdir, "model-00003.safetensors")
            save_file({"vision.patch_embed.proj.weight": torch.zeros(2, 2)}, s_vit)
            mixed_tensors = {
                "embed.weight": torch.zeros(64, 64),
                "image_start": torch.full((2,), 7.0),
            }
            llm_tensors = {"layers.0.attn.wo_a.weight": torch.zeros(64, 64)}
            if hasattr(torch, "float8_e8m0fnu"):
                mixed_tensors["layers.0.engram.embed.scale"] = torch.tensor(
                    [127, 128], dtype=torch.uint8
                ).view(torch.float8_e8m0fnu)
                llm_tensors["layers.0.attn.wo_a.weight_scale_inv"] = torch.tensor(
                    [129, 130], dtype=torch.uint8
                ).view(torch.float8_e8m0fnu)
            save_file(mixed_tensors, s_img)
            save_file(llm_tensors, s_llm)
            src_cfg = SimpleNamespace(
                model_path=tmpdir, revision=None, hf_config=SimpleNamespace()
            )
            loader = loader_mod.DefaultModelLoader(LoadConfig())
            src = loader_mod.DefaultModelLoader.Source.init_new(src_cfg, model)
            self.assertEqual(
                loader._select_safetensors_files(src, [s_vit, s_img, s_llm]),
                [s_vit, s_img],
            )

            # Mixed vision+LLM shards (Flash-1214 layout, incl. F8_E8M0 scales)
            # yield only role-selected tensors across single-thread, multi-thread,
            # and non-mmap iterators without falling back to safe_open.
            for use_mt, disable_mmap in ((False, False), (True, False), (False, True)):
                it_loader = loader_mod.DefaultModelLoader(
                    LoadConfig(
                        load_format="safetensors",
                        model_loader_extra_config={
                            "enable_multithread_load": use_mt,
                            **({"num_threads": 2} if use_mt else {}),
                        },
                    )
                )
                with (
                    patch.object(loader_mod, "get_server_args", return_value=None),
                    patch.object(
                        loader_mod,
                        "get_model",
                        return_value=SimpleNamespace(
                            weight_loader_disable_mmap=disable_mmap,
                            weight_loader_prefetch_checkpoints=False,
                            weight_loader_prefetch_num_threads=1,
                            weight_loader_drop_cache_after_load=False,
                        ),
                    ),
                ):
                    loaded = dict(it_loader._get_all_weights(src_cfg, model))
                self.assertEqual(
                    set(loaded), {"vision.patch_embed.proj.weight", "image_start"}
                )
                torch.testing.assert_close(loaded["image_start"], torch.full((2,), 7.0))

            if hasattr(torch, "float8_e8m0fnu"):
                lang_model = _build_lm_model(_make_v41_config(language_only=True))
                with patch.object(
                    safetensors,
                    "safe_open",
                    side_effect=AssertionError("disable_mmap must not safe_open"),
                ):
                    lang_loaded = dict(
                        weight_utils_mod.safetensors_weights_iterator(
                            [s_img, s_llm],
                            disable_mmap=True,
                            is_unused_weight=lang_model.is_unused_checkpoint_weight,
                        )
                    )
                self.assertNotIn("image_start", lang_loaded)
                self.assertEqual(
                    lang_loaded["layers.0.engram.embed.scale"]
                    .view(torch.uint8)
                    .tolist(),
                    [127, 128],
                )
                self.assertEqual(
                    lang_loaded["layers.0.attn.wo_a.weight_scale_inv"]
                    .view(torch.uint8)
                    .tolist(),
                    [129, 130],
                )

            with (
                patch(
                    "sglang.srt.utils.weight_page_cache_prefetch._filesystem_type",
                    return_value="fuse.quarkfs",
                ),
                patch(
                    "sglang.srt.utils.weight_page_cache_prefetch._mount_table",
                    return_value=[],
                ),
                patch(
                    "sglang.srt.mem_cache.host_memory.host_memory_headroom_bytes",
                    return_value=1 << 40,
                ),
            ):
                self.assertFalse(
                    weight_utils_mod.should_auto_prefetch_checkpoints(
                        [s_vit, s_img],
                        is_unused_weight=model.is_unused_checkpoint_weight,
                    )
                )
                self.assertTrue(
                    weight_utils_mod.should_auto_prefetch_checkpoints(
                        [s_img, s_llm],
                        is_unused_weight=lambda name: name.startswith("vision."),
                    )
                )

    def test_language_only_skips_vision_but_keeps_vl_bias_and_mm_injection(self):
        cfg = _make_v41_config(language_only=True)
        model = _build_lm_model(cfg, with_vl_bias=True)
        self.assertIsNone(model.vision)
        for name in (
            "vision.patch_embed.proj.weight",
            "aligner.w1.weight",
            "image_start",
        ):
            self.assertTrue(model.is_unused_checkpoint_weight(name))
        self.assertFalse(
            model.is_unused_checkpoint_weight(
                "layers.0.ffn.gate.e_score_correction_bias_vl"
            )
        )
        with self.assertRaises(RuntimeError):
            model.get_image_feature([])

        vl_bias = torch.tensor([1.0, 2.0, 3.0, 4.0])
        with (
            patch.object(model, "post_load_weights"),
            patch.object(model, "_prewarm_mhc_kernels"),
        ):
            model.load_weights(
                [
                    ("vision.patch_embed.proj.weight", torch.ones(4, 4)),
                    ("aligner.w1.weight", torch.ones(4, 4)),
                    ("image_start", torch.ones(16)),
                    ("layers.0.ffn.gate.bias_vl", vl_bias),
                ]
            )
        torch.testing.assert_close(
            model.model.layers[0].mlp.gate.e_score_correction_bias_vl, vl_bias
        )

        pad_id = MM_PAD_SHIFT_VALUE + 7
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(1, 2)],
            precomputed_embeddings=torch.full((2, cfg.hidden_size), 9.0),
            pad_value=pad_id,
            pad_values=(pad_id,),
            model_specific_data={"n_vit_h": 1, "n_vit_w": 1},
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            mm_inputs=[
                MultimodalInputs(mm_items=[item], im_token_id=cfg.image_token_id)
            ],
            extend_prefix_lens_cpu=[0],
            extend_seq_lens_cpu=[4],
            rids=["req-1"],
            mm_input_embeds=None,
        )
        ids = torch.tensor([5, pad_id, pad_id, 8], dtype=torch.long)
        remapped, embeds = model.prepare_language_model_inputs(ids, batch)
        expected_ids = torch.tensor(
            [5, cfg.image_token_id, cfg.image_token_id, 8], dtype=torch.long
        )
        torch.testing.assert_close(remapped, expected_ids)
        torch.testing.assert_close(embeds[1:3], torch.full((2, cfg.hidden_size), 9.0))
        self.assertEqual(ids[1].item(), pad_id)

        dec_ids = torch.tensor([5, 6], dtype=torch.long)
        out_ids, out_embeds = model.prepare_language_model_inputs(
            dec_ids, SimpleNamespace(forward_mode=ForwardMode.DECODE, mm_inputs=None)
        )
        torch.testing.assert_close(out_ids, dec_ids)
        self.assertIsNone(out_embeds)

    def test_language_only_guards_and_language_model_only(self):
        cfg = _make_v41_config(language_only=True)
        for parallel, a2a_ok in (
            (_fake_parallel(pp_world_size=2), True),
            (_fake_parallel(), False),
        ):
            with (
                patch.object(dsv4, "_is_hip", False),
                patch.object(dsv4, "get_parallel", return_value=parallel),
                patch.object(dsv4, "_v41_vision_a2a_supported", return_value=a2a_ok),
                patch.object(dsv4, "get_num_fused_shared_experts", return_value=0),
                self.assertRaisesRegex(ValueError, "V4.1 vision supports"),
            ):
                dsv4.DeepseekV4ForCausalLM(cfg)

        lm_only = _build_lm_model(
            _make_v41_config(language_model_only=True), with_vl_bias=False
        )
        self.assertIsNone(lm_only.vision)
        with (
            patch.object(lm_only, "post_load_weights"),
            patch.object(lm_only, "_prewarm_mhc_kernels"),
        ):
            lm_only.load_weights(
                [
                    ("vision.patch_embed.proj.weight", torch.ones(4, 4)),
                    ("layers.0.ffn.gate.bias_vl", torch.ones(4)),
                ]
            )
        ids = torch.tensor([5, MM_PAD_SHIFT_VALUE + 1, 8], dtype=torch.long)
        out_ids, out_embeds = lm_only.prepare_language_model_inputs(
            ids, SimpleNamespace(forward_mode=ForwardMode.EXTEND, mm_inputs=[None])
        )
        torch.testing.assert_close(out_ids, ids)
        self.assertIsNone(out_embeds)

    def test_prepare_mm_embeddings_records_embedding_pool_leases(self):
        # Workers that can't receive pooled embeddings skip lease collection.
        for lang_only, backend, allow_vision, expected in (
            (False, "mooncake", True, False),
            (True, "zmq_to_tokenizer", False, False),
            (True, "mooncake", False, True),
            (True, "auto", False, True),
        ):
            with self.subTest(lang_only=lang_only, backend=backend):
                m = _build_lm_model(
                    _make_v41_config(language_only=lang_only),
                    encoder_transfer_backend=backend,
                    allow_vision=allow_vision,
                )
                self.assertEqual(m._can_receive_pooled_embeddings, expected)
                if not expected:
                    b = SimpleNamespace(
                        mm_inputs=[None],
                        extend_prefix_lens_cpu=[0],
                        extend_seq_lens_cpu=[2],
                        rids=["req-0"],
                        mm_input_embeds=None,
                    )
                    with (
                        patch.object(
                            dsv4,
                            "_collect_embedding_pool_leases",
                            side_effect=AssertionError("should skip"),
                        ),
                        patch.object(
                            dsv4,
                            "embed_mm_inputs",
                            return_value=(torch.zeros((2, 16)), {}),
                        ),
                    ):
                        self.assertEqual(
                            m._prepare_mm_embeddings(torch.arange(2), b).shape, (2, 16)
                        )

        # Four images sharing one Mooncake slot fence once per stream (incl. on error).
        model = _build_lm_model(_make_v41_config(language_only=True))
        for should_raise in (False, True):
            with self.subTest(should_raise=should_raise):
                call_order = []
                stream = SimpleNamespace(cuda_stream=7, synchronize=MagicMock())
                lease = SimpleNamespace(
                    record_use=MagicMock(
                        side_effect=lambda s, log=call_order: log.append(("record", s))
                    )
                )
                items = []
                for idx in range(4):
                    tensor = MagicMock(spec=torch.Tensor)
                    tensor.device = torch.device("cuda:0")
                    item = MultimodalDataItem(
                        modality=Modality.IMAGE,
                        offsets=[(idx, idx)],
                        precomputed_embeddings=tensor,
                        keep_device_embedding=True,
                    )
                    item.set_embedding_pool_lease(lease)
                    items.append(item)
                batch = SimpleNamespace(
                    mm_inputs=[MultimodalInputs(mm_items=items), None],
                    extend_prefix_lens_cpu=[0, 0],
                    extend_seq_lens_cpu=[4, 2],
                    rids=["req-1", "req-2"],
                    mm_input_embeds=None,
                )

                def _embed(*, log=call_order, fail=should_raise, **_kw):
                    log.append(("embed", None))
                    if fail:
                        raise RuntimeError("embed failed")
                    return torch.zeros((6, 16)), {}

                dev_mod = SimpleNamespace(current_stream=MagicMock(return_value=stream))
                with (
                    patch.object(dsv4, "embed_mm_inputs", side_effect=_embed),
                    patch(
                        "sglang.srt.managers.mm_utils.torch.get_device_module",
                        return_value=dev_mod,
                    ),
                ):
                    if should_raise:
                        with self.assertRaisesRegex(RuntimeError, "embed failed"):
                            model._prepare_mm_embeddings(torch.arange(6), batch)
                    else:
                        self.assertEqual(
                            model._prepare_mm_embeddings(torch.arange(6), batch).shape,
                            (6, 16),
                        )
                self.assertEqual(call_order, [("embed", None), ("record", stream)])

        # Collector deduplicates per (device, lease) and skips non-pooled items.
        recorded_streams = []
        s1 = SimpleNamespace(cuda_stream=7, synchronize=MagicMock())
        s2 = SimpleNamespace(cuda_stream=8, synchronize=MagicMock())
        shared_lease = SimpleNamespace(record_use=recorded_streams.append)
        d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
        pooled_items = []
        for idx, dev in enumerate((d0, d0, d1)):
            t = MagicMock(spec=torch.Tensor)
            t.device = dev
            it = MultimodalDataItem(
                modality=Modality.IMAGE,
                offsets=[(idx, idx)],
                precomputed_embeddings=t,
                keep_device_embedding=True,
            )
            it.set_embedding_pool_lease(shared_lease)
            pooled_items.append(it)
        collected = _collect_embedding_pool_leases(
            [MultimodalInputs(mm_items=pooled_items)]
        )
        self.assertEqual(collected, [(d0, shared_lease), (d1, shared_lease)])
        self.assertEqual(
            _collect_embedding_pool_leases(
                [MultimodalInputs(mm_items=[_img_item(1, 1)])]
            ),
            [],
        )
        dev_mod = SimpleNamespace(current_stream=lambda d: s1 if d.index == 0 else s2)
        with patch(
            "sglang.srt.managers.mm_utils.torch.get_device_module",
            return_value=dev_mod,
        ):
            _record_embedding_pool_leases(collected)
        self.assertEqual(recorded_streams, [s1, s2])

    def test_cp_bcg_mm_span_overlap_fallback_and_log_once(self):
        self.addCleanup(dsv4_bcg.logger.info_once.cache_clear)
        cp_input = DSV4CPBCGInput(
            input_embeds=torch.zeros((16, 4)),
            positions=torch.zeros((16,), dtype=torch.int64),
            bucket_local_tokens={4: 2, 8: 4, 16: 8},
        )

        def _mm(*offset_lists):
            return MultimodalInputs(
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        offsets=offsets,
                        precomputed_embeddings=torch.zeros((2, 4)),
                    )
                    for offsets in offset_lists
                ]
            )

        def _forward_batch(
            prefixes,
            extends,
            mm_inputs,
            *,
            mode=ForwardMode.EXTEND,
            num_tokens=None,
            cp_bcg_mm_replay_verified: bool = False,
            global_num_tokens_cpu=None,
            can_run_dp_prefill_cuda_graph: bool = False,
        ):
            total = sum(extends) if num_tokens is None else num_tokens
            has_mm = any(
                m is not None and m.contains_mm_input() for m in (mm_inputs or ())
            )
            return SimpleNamespace(
                global_num_tokens_cpu=global_num_tokens_cpu,
                can_run_dp_prefill_cuda_graph=can_run_dp_prefill_cuda_graph,
                batch_size=len(prefixes) if prefixes is not None else 1,
                input_ids=torch.arange(total, dtype=torch.long),
                input_embeds=None,
                replace_embeds=None,
                extend_prefix_lens_cpu=prefixes,
                extend_seq_lens_cpu=extends,
                forward_mode=mode,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                return_logprob=False,
                mm_inputs=mm_inputs,
                cp_bcg_mm_replay_verified=cp_bcg_mm_replay_verified,
                bidir_blocks=None,
                contains_mm_inputs=lambda: has_mm,
            )

        def _schedule_batch(prefixes, extends, mm_inputs, *, mode=ForwardMode.EXTEND):
            return SimpleNamespace(
                forward_mode=mode,
                batch_size=lambda: len(prefixes),
                extend_num_tokens=sum(extends),
                input_embeds=None,
                replace_embeds=None,
                prefix_lens=prefixes,
                extend_lens=extends,
                return_logprob=False,
                multimodal_inputs=mm_inputs,
                reqs=[],
                has_bidir_reqs=False,
            )

        img = _mm([(10, 15)])
        two_imgs = _mm([(2, 5)], [(14, 17)])
        empty_mm = _mm()
        cases = (
            ("earlier_text", [0], [10], [img], True),
            ("touch_start", [3], [8], [img], False),
            ("inside_span", [11], [3], [img], False),
            ("touch_end", [15], [8], [img], False),
            ("later_text", [16], [8], [img], True),
            ("prefix_cached", [20], [8], [img], True),
            ("multi_img_gap", [6], [8], [two_imgs], True),
            ("multi_img_hit", [5], [8], [two_imgs], False),
            ("empty_mm_items", [0], [8], [empty_mm], True),
            ("text_only", [0], [8], None, True),
            ("mixed_non_overlap", [0, 16], [4, 8], [None, img], True),
            ("mixed_with_overlap", [0, 16, 12], [4, 4, 4], [None, img, img], False),
        )

        with (
            patch(_PGR + ".is_cp_active", return_value=True),
            patch.object(
                dsv4_bcg,
                "get_parallel",
                return_value=SimpleNamespace(attn_cp_size=2),
            ),
            patch(
                "sglang.srt.layers.cp.bcg.bcg.get_cp_padding_align_size",
                return_value=2,
            ),
        ):
            # Both --language-only (vision=None) and colocated (vision=object()).
            for vision in (None, object()):
                runner = _TestCPBCGRunner(cp_input, vision=vision)
                for name, prefixes, extends, mm_inputs, expected in cases:
                    with self.subTest(vision=vision is not None, case=name):
                        self.assertEqual(
                            runner.can_run_graph(
                                _forward_batch(prefixes, extends, mm_inputs)
                            ),
                            expected,
                        )

            # Conservative fallbacks (incl. non-CPU tensor without sync) and CPU tensors.
            meta_len = torch.empty((1,), dtype=torch.int64, device="meta")
            for name, prefixes, extends, mm_inputs in (
                ("offsets_none", [16], [8], [_mm(None)]),
                ("offsets_empty", [16], [8], [_mm([])]),
                ("extend_none", [16], None, [img]),
                ("prefix_none", None, [8], [img]),
                ("len_mismatch_ext", [16], [8, 8], [img]),
                ("len_mismatch_pre", [16, 0], [8], [img]),
                ("mm_inputs_none", [16], [8], None),
                ("mm_inputs_empty", [16], [8], []),
                ("non_cpu_tensor", meta_len, [8], [img]),
            ):
                with self.subTest(fallback=name):
                    self.assertFalse(
                        cp_input.allows_mm_replay(prefixes, extends, mm_inputs)
                    )
            for prefix, expected in ((16, True), (12, False)):
                self.assertEqual(
                    cp_input.allows_mm_replay(
                        torch.tensor([prefix]), torch.tensor([8]), [img]
                    ),
                    expected,
                )

            # DP vote parity across EXTEND (earlier/overlap/later/offset-less) and MIXED.
            runner = _TestCPBCGRunner(cp_input, vision=None)
            for prefixes, extends, mm_inputs, mode, expected in (
                ([0], [10], [img], ForwardMode.EXTEND, True),
                ([3], [8], [img], ForwardMode.EXTEND, False),
                ([16], [8], [img], ForwardMode.EXTEND, True),
                ([16], [8], [_mm(None)], ForwardMode.EXTEND, False),
                ([16, 40], [8, 1], [img, img], ForwardMode.MIXED, True),
                ([12, 40], [8, 1], [img, img], ForwardMode.MIXED, False),
            ):
                fb = _forward_batch(prefixes, extends, mm_inputs, mode=mode)
                sb = _schedule_batch(prefixes, extends, mm_inputs, mode=mode)
                vote = _local_prefill_cuda_graph_vote(
                    local_batch=sb,
                    num_tokens=sum(extends),
                    prefill_graph_runner=runner,
                    coordinated_prefill=True,
                    breakable_prefill=True,
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    model_config=None,
                )
                self.assertEqual(vote, expected)
                self.assertEqual(runner.can_run_graph(fb), vote)

            # Vote carries cp_bcg_mm_replay_verified onto the batch so can_run_graph
            # skips allows_mm_replay on voted chunks and scans locally when unvoted.
            scan_count = 0
            orig_allows_mm = cp_input.allows_mm_replay

            def _counting_allows_mm(*args, **kwargs):
                nonlocal scan_count
                scan_count += 1
                return orig_allows_mm(*args, **kwargs)

            with patch.object(
                cp_input, "allows_mm_replay", side_effect=_counting_allows_mm
            ):
                sb = _schedule_batch([16], [8], [img])
                self.assertTrue(
                    _local_prefill_cuda_graph_vote(
                        local_batch=sb,
                        num_tokens=8,
                        prefill_graph_runner=runner,
                        coordinated_prefill=True,
                        breakable_prefill=True,
                        spec_algorithm=SpeculativeAlgorithm.NONE,
                        model_config=None,
                    )
                )
                self.assertTrue(sb.cp_bcg_mm_replay_verified)
                fb = _forward_batch(
                    [16],
                    [8],
                    [img],
                    cp_bcg_mm_replay_verified=sb.cp_bcg_mm_replay_verified,
                    global_num_tokens_cpu=[8],
                    can_run_dp_prefill_cuda_graph=True,
                )
                self.assertTrue(runner.can_run_graph(fb))
                self.assertEqual(scan_count, 1)

                # Overlapping vote clears the flag; DP verdict short-circuits can_run_graph.
                sb.prefix_lens = [12]
                self.assertFalse(
                    _local_prefill_cuda_graph_vote(
                        local_batch=sb,
                        num_tokens=8,
                        prefill_graph_runner=runner,
                        coordinated_prefill=True,
                        breakable_prefill=True,
                        spec_algorithm=SpeculativeAlgorithm.NONE,
                        model_config=None,
                    )
                )
                self.assertFalse(sb.cp_bcg_mm_replay_verified)
                self.assertFalse(
                    runner.can_run_graph(
                        _forward_batch(
                            [12],
                            [8],
                            [img],
                            cp_bcg_mm_replay_verified=sb.cp_bcg_mm_replay_verified,
                            global_num_tokens_cpu=[8],
                            can_run_dp_prefill_cuda_graph=False,
                        )
                    )
                )
                self.assertEqual(scan_count, 2)

                # Without an applicable vote, can_run_graph scans locally once per chunk.
                self.assertTrue(runner.can_run_graph(_forward_batch([24], [8], [img])))
                self.assertEqual(scan_count, 3)
                self.assertFalse(runner.can_run_graph(_forward_batch([12], [8], [img])))
                self.assertEqual(scan_count, 4)

                # Decode / prefill-disabled / text-only votes skip CP MM flag writes.
                for batch_kwargs, vote_kwargs in (
                    (
                        dict(mode=ForwardMode.DECODE),
                        dict(coordinated_prefill=False, breakable_prefill=False),
                    ),
                    (
                        dict(mode=ForwardMode.EXTEND),
                        dict(coordinated_prefill=False, breakable_prefill=False),
                    ),
                    (
                        dict(mode=ForwardMode.EXTEND, mm_inputs=None),
                        dict(coordinated_prefill=True, breakable_prefill=True),
                    ),
                ):
                    text_sb = _schedule_batch(
                        [16],
                        [8],
                        batch_kwargs.get("mm_inputs", [img]),
                        mode=batch_kwargs["mode"],
                    )
                    _local_prefill_cuda_graph_vote(
                        local_batch=text_sb,
                        num_tokens=8,
                        prefill_graph_runner=runner,
                        spec_algorithm=SpeculativeAlgorithm.NONE,
                        model_config=None,
                        **vote_kwargs,
                    )
                    self.assertFalse(hasattr(text_sb, "cp_bcg_mm_replay_verified"))

            # Log-once check: non-overlapping and oversized batches emit 0 logs;
            # repeated eligible overlapping chunks emit INFO exactly once.
            dsv4_bcg.logger.info_once.cache_clear()
            with self.assertNoLogs(dsv4_bcg.logger, level="INFO"):
                self.assertTrue(runner.can_run_graph(_forward_batch([0], [10], [img])))
                self.assertTrue(runner.can_run_graph(_forward_batch([16], [8], [img])))
                # Oversized (> max_num_tokens=16) rejects before allows_mm_replay.
                self.assertFalse(
                    runner.can_run_graph(
                        _forward_batch([10], [32], [img], num_tokens=32)
                    )
                )
            with self.assertLogs(dsv4_bcg.logger, level="INFO") as logs:
                self.assertFalse(runner.can_run_graph(_forward_batch([3], [8], [img])))
                self.assertFalse(runner.can_run_graph(_forward_batch([11], [3], [img])))
                self.assertFalse(runner.can_run_graph(_forward_batch([15], [8], [img])))
            self.assertEqual(len(logs.output), 1)
            self.assertIn("overlapping multimodal spans", logs.output[0])

        # Non-regression: base PrefillCPBCGInput and InterleaveCPBCGInput reject MM
        # batches early before bucket selection (mRoPE safety + no GLM-5.3 overhead).
        for cls in (PrefillCPBCGInput, InterleaveCPBCGInput):
            cp = cls(
                input_embeds=torch.zeros((8, 4)),
                positions=torch.zeros((8,), dtype=torch.int64),
            )
            self.assertFalse(cp.allows_replay(1, 8, [16], True))
            self.assertTrue(cp.allows_replay(1, 8, [16], False))
            non_mm_runner = _TestCPBCGRunner(cp, vision=object())
            with patch.object(
                non_mm_runner,
                "_pad_to_bucket",
                side_effect=AssertionError("should reject before bucket selection"),
            ):
                self.assertFalse(
                    non_mm_runner.can_replay_locally(
                        batch_size=1,
                        num_tokens=8,
                        input_embeds=None,
                        replace_embeds=None,
                        prefix_lens=[16],
                        extend_seq_lens=[8],
                        is_target_verify=False,
                        capture_hidden_mode=CaptureHiddenMode.NULL,
                        return_logprob=False,
                        contains_mm_inputs=True,
                        mm_inputs=[img],
                    )
                )

        # Encoder SWA _fold_batch preserves cp_bcg_mm_replay_verified when only
        # text-only requests in a mixed batch gain replay rows, and clears it
        # when a multimodal request gains replay rows.
        fake_runner = SimpleNamespace(
            device=torch.device("cpu"),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(64, dtype=torch.int32).reshape(2, 32)
            ),
        )
        reqs = [
            SimpleNamespace(full_untruncated_fill_ids=list(range(32))),
            SimpleNamespace(full_untruncated_fill_ids=list(range(32))),
        ]
        fold_base = SimpleNamespace(
            reqs=reqs,
            extend_lens=[4, 4],
            prefix_lens=[16, 16],
            req_pool_indices_cpu=torch.tensor([0, 1], dtype=torch.int64),
            input_ids=torch.arange(8, dtype=torch.int64),
            out_cache_loc=torch.arange(8, dtype=torch.int64),
            prefill_input_ids_cpu=None,
            multimodal_inputs=[None, img],
            cp_bcg_mm_replay_verified=True,
            extend_logprob_start_lens=None,
            engram_history=None,
        )
        with patch.object(swa_replay, "is_pin_memory_available", return_value=False):
            text_folded = swa_replay._fold_batch(
                batch=fold_base, runner=fake_runner, rows=[(0, 12, 16)]
            )
            self.assertTrue(text_folded.batch.cp_bcg_mm_replay_verified)
            mm_folded = swa_replay._fold_batch(
                batch=fold_base, runner=fake_runner, rows=[(1, 12, 16)]
            )
            self.assertFalse(mm_folded.batch.cp_bcg_mm_replay_verified)

    def test_sharded_and_remote_loaders_split_roles_and_reject_unexpected_keys(self):
        ssl_cls = loader_mod.ShardedStateLoader
        full_ckpt = _StubV41()
        for idx, p in enumerate(full_ckpt.parameters(), start=1):
            p.data.fill_(float(idx))
        full_state = {k: v.clone() for k, v in full_ckpt.state_dict().items()}

        def _load(state, target, hf_cfg, fmt):
            cfg = SimpleNamespace(
                is_lm_only=False, hf_config=hf_cfg, dtype=torch.float32, revision=None
            )
            load_cfg = LoadConfig(load_format=fmt)
            if fmt == "remote":
                loader = loader_mod.RemoteModelLoader(load_cfg)
                with patch.object(
                    loader, "_get_weights_iterator_kv", return_value=iter(state.items())
                ):
                    loader._load_model_from_remote_kv(target, cfg, None)
                return target
            with (
                tempfile.TemporaryDirectory() as tmpdir,
                patch.object(loader_mod, "_checkpoint_shard_rank", return_value=0),
                patch.object(loader_mod, "_initialize_model", return_value=target),
                patch.object(loader_mod, "_get_quantization_config", return_value=None),
            ):
                if state is full_state:
                    ssl_cls.save_model(full_ckpt, tmpdir)
                else:
                    fname = ssl_cls.DEFAULT_PATTERN.format(rank=0, part=0)
                    save_file(state, os.path.join(tmpdir, fname))
                cfg.model_path = tmpdir
                return ssl_cls(load_cfg).load_model(
                    model_config=cfg, device_config=DeviceConfig("cpu")
                )

        for fmt in ("sharded_state", "remote"):
            for role, inc_v, inc_lm, bad_key, drop_key in (
                ("language_only", False, True, "model.unexpected", "lm_head.weight"),
                ("encoder_only", True, False, "vision.unexpected", "image_start"),
            ):
                with self.subTest(load_format=fmt, role=role):
                    hf_cfg = SimpleNamespace(
                        language_only=(role == "language_only"),
                        encoder_only=(role == "encoder_only"),
                    )
                    target = _StubV41(include_vision=inc_v, include_lm=inc_lm)
                    _load(full_state, target, hf_cfg, fmt)
                    for name, param in target.state_dict().items():
                        torch.testing.assert_close(param, full_state[name])
                    bad = {**full_state, bad_key: torch.ones(4, 4)}
                    miss = {k: v for k, v in full_state.items() if k != drop_key}
                    with self.assertRaises(KeyError):
                        _load(
                            bad,
                            _StubV41(include_vision=inc_v, include_lm=inc_lm),
                            hf_cfg,
                            fmt,
                        )
                    with self.assertRaisesRegex(ValueError, "Missing keys"):
                        _load(
                            miss,
                            _StubV41(include_vision=inc_v, include_lm=inc_lm),
                            hf_cfg,
                            fmt,
                        )

        pred = loader_mod._sharded_weight_skip_predicate
        self.assertIsNone(
            pred(
                _StubV41(include_vision=False),
                SimpleNamespace(is_lm_only=False, hf_config=SimpleNamespace()),
                {"model.weight": torch.zeros(4, 4)},
            )
        )
        enc_cfg = SimpleNamespace(
            is_lm_only=False, hf_config=SimpleNamespace(encoder_only=True)
        )
        self.assertIsNone(pred(_StubV41(include_lm=False), enc_cfg, {}))

    def test_get_image_feature_and_encoder_normalization(self):
        cfg = _make_v41_config(encoder_only=True, hidden_size=8, vision_dim=8)
        model = _build_encoder_only_model(cfg)
        model.vision = _FnModule(lambda _p, h, w: torch.ones((h * w, 8)))
        model.aligner = _FnModule(
            lambda _x, h, w: torch.full((((h + 2) // 3) * ((w + 2) // 3), 8), 2.0)
        )
        model.image_start = torch.nn.Parameter(torch.full((8,), 10.0))
        model.image_newline = torch.nn.Parameter(torch.full((8,), 20.0))
        model.image_end = torch.nn.Parameter(torch.full((8,), 30.0))

        spans = model.get_image_feature([_img_item(4, 5), _img_item(1, 1)])
        self.assertEqual([s.shape for s in spans], [(8, 8), (4, 8)])
        types0 = image_token_types(2, 2)
        for t_id, val, n in ((0, 10.0, 1), (1, 2.0, 4), (2, 20.0, 2), (3, 30.0, 1)):
            torch.testing.assert_close(
                spans[0][types0 == t_id], torch.full((n, 8), val)
            )

        merged = _normalize_encoder_embeddings(spans)
        self.assertEqual(merged.shape, (12, 8))
        torch.testing.assert_close(merged[:8], spans[0])
        torch.testing.assert_close(merged[8:], spans[1])
        self.assertIs(_normalize_encoder_embeddings([spans[0]]), spans[0])
        self.assertEqual(
            _normalize_encoder_embeddings(torch.zeros(2, 3, 8)).shape, (6, 8)
        )
        for bad in (torch.tensor(1.0), [torch.tensor(1.0)], []):
            with self.assertRaises(ValueError):
                _normalize_encoder_embeddings(bad)
        for bad_seq, counts in (
            ([torch.ones(4, 8), torch.ones(4, 8)], [2, 2, 4]),
            ([torch.ones(5, 8), torch.ones(7, 8)], [4, 8]),
            ([torch.ones(12, 8)], [4, 8]),
        ):
            with self.assertRaises(InternalError):
                _normalize_encoder_embeddings(bad_seq, expected_counts=counts)

    def test_mm_encoder_direct_and_encode_missing_accept_list_output(self):
        enc = _TestMMEncoder()
        mm_items = [_img_item(4, 5), _img_item(1, 1)]
        grid = torch.tensor([[1, 4, 5], [1, 1, 1]])
        pv = [it.feature for it in mm_items]
        preproc_out = EncoderPreprocessOutput(
            {"pixel_values": pv, "image_grid_thw": grid}, mm_items=mm_items
        )
        preproc_res = EncoderPreprocessResult(
            mm_inputs=preproc_out, grid_thw=grid, token_counts=[8, 4]
        )

        def fake_feat(selected):
            return [
                torch.full(
                    (
                        num_image_tokens(
                            (int(it.n_vit_h) + 2) // 3, (int(it.n_vit_w) + 2) // 3
                        ),
                        8,
                    ),
                    float(i + 1),
                )
                for i, it in enumerate(selected)
            ]

        slices = enc._encode_missing(
            pv, preproc_res, [1], Modality.IMAGE, get_feature_fn=fake_feat
        )
        self.assertEqual([s.shape for s in slices], [(4, 8)])

        ctx = EncodeContext(
            req_id="HEALTH_CHECK_1",
            modality=Modality.IMAGE,
            preprocess_result=preproc_res,
            get_feature_fn=fake_feat,
            mm_feature=pv,
            num_items=2,
            items_per_req=[2],
            aux_data={},
            str_mm_hashes=None,
            use_global_cache=False,
            is_health_check=True,
        )
        seen = []
        orig_norm = _normalize_encoder_embeddings

        def spy_norm(embeddings, expected_counts=None):
            seen.append(expected_counts)
            return orig_norm(embeddings, expected_counts=expected_counts)

        no_cache = SimpleNamespace(enable_prefix_mm_cache=False)
        with (
            patch(_SERVER + ".get_mm", return_value=no_cache),
            patch(_SERVER + "._normalize_encoder_embeddings", side_effect=spy_norm),
        ):
            out = asyncio.run(enc._compute_direct_embedding(ctx, keep_on_gpu=False))
        self.assertEqual(out.shape, (12, 8))
        torch.testing.assert_close(out[:8], torch.full((8, 8), 1.0))
        torch.testing.assert_close(out[8:], torch.full((4, 8), 2.0))
        self.assertIs(seen[0], preproc_res.token_counts)

        def bad_splice(_selected):
            return [torch.ones(5, 8), torch.ones(7, 8)]

        with self.assertRaises(InternalError):
            enc._encode_missing(
                pv, preproc_res, [0, 1], Modality.IMAGE, get_feature_fn=bad_splice
            )
        ctx.get_feature_fn = bad_splice
        with (
            patch(_SERVER + ".get_mm", return_value=no_cache),
            self.assertRaises(InternalError),
        ):
            asyncio.run(enc._compute_direct_embedding(ctx, keep_on_gpu=False))


class TestDeepseekV41ProcessorGetMMData(CustomTestCase):
    def test_single_and_multi_image_odd_grids_tokenized_and_str(self):
        proc = _TestDeepseekV41ImageProcessor()
        grid = torch.tensor([[1, 1, 1], [1, 4, 5], [1, 7, 10]], dtype=torch.int64)
        embs = torch.arange(29 * 8, dtype=torch.float32).reshape(29, 8)
        out = proc.get_validated_mm_data(
            [100, 129264, 200, 300, 129264, 129264, 400],
            {Modality.IMAGE: embs},
            img_grid_thw=grid,
        )
        self.assertEqual(
            (out.im_token_id, out.im_start_id, out.im_end_id), (129264, None, None)
        )
        expected = (
            [100] + [129264] * 4 + [200, 300] + [129264] * 8 + [129264] * 17 + [400]
        )
        self.assertEqual(out.input_ids, expected)
        self.assertEqual(
            [it.offsets for it in out.mm_items], [[(1, 4)], [(7, 14)], [(15, 31)]]
        )
        self.assertEqual(
            [it.model_specific_data for it in out.mm_items],
            [
                {"n_vit_h": 1, "n_vit_w": 1},
                {"n_vit_h": 4, "n_vit_w": 5},
                {"n_vit_h": 7, "n_vit_w": 10},
            ],
        )
        torch.testing.assert_close(out.mm_items[0].precomputed_embeddings, embs[:4])
        torch.testing.assert_close(out.mm_items[1].precomputed_embeddings, embs[4:12])
        torch.testing.assert_close(out.mm_items[2].precomputed_embeddings, embs[12:29])

        out_str = proc.get_validated_mm_data(
            "hello <image> world",
            {Modality.IMAGE: embs[:8]},
            img_grid_thw=torch.tensor([1, 4, 5], dtype=torch.int32),
        )
        self.assertEqual(out_str.mm_items[0].offsets, [(1, 8)])
        self.assertEqual(
            out_str.mm_items[0].model_specific_data, {"n_vit_h": 4, "n_vit_w": 5}
        )

    def test_text_only_and_validation_errors(self):
        proc = _TestDeepseekV41ImageProcessor()
        out = proc.get_validated_mm_data([1, 2, 3], {}, img_grid_thw=None)
        self.assertEqual((out.input_ids, out.mm_items), ([1, 2, 3], []))

        for prompt, rows, grid, msg in (
            (
                [1, 129264, 2],
                8,
                torch.tensor([[1, 1, 1], [1, 1, 1]]),
                "image placeholders",
            ),
            ([129264], 3, torch.tensor([[1, 1, 1]]), "shorter"),
            ([129264], 5, torch.tensor([[1, 1, 1]]), "length mismatch"),
            ([129264], 4, [[1, 1, 1]], "Unsupported"),
            ([129264], 4, torch.empty((0, 2), dtype=torch.float32), "dtype"),
            ([129264], 4, torch.empty((0, 2), dtype=torch.int64), "shape"),
            ([129264], 4, torch.tensor([[1.0, 1.0, 1.0]]), "dtype"),
            ([129264], 4, torch.tensor([[True, True, True]]), "dtype"),
            ([129264], 4, torch.tensor([[1, 1]]), "shape"),
            ([129264], 4, torch.tensor([[2, 1, 1]]), "t=1"),
            ([129264], 4, torch.tensor([[1, 0, 1]]), "dimensions"),
        ):
            with self.assertRaisesRegex(ValueError, msg):
                proc.get_mm_data(
                    prompt, {Modality.IMAGE: torch.zeros(rows, 4)}, img_grid_thw=grid
                )
        with self.assertRaisesRegex(ValueError, "without img_grid_thw"):
            proc.get_mm_data(
                [1, 2], {Modality.IMAGE: torch.tensor(1.0)}, img_grid_thw=None
            )
        for mod, kw, msg in (
            (Modality.VIDEO, {"video_grid_thw": torch.tensor([[1, 2, 2]])}, "video"),
            (Modality.AUDIO, {"audio_feature_lens": torch.tensor([4])}, "audio"),
        ):
            with self.assertRaisesRegex(ValueError, msg):
                proc.get_mm_data([1, 2], {mod: torch.zeros(4, 4)}, **kw)


class TestDeepseekV41NativeEncoderPreprocess(CustomTestCase):
    def test_preprocess_mm_for_encoder_and_get_num_tokens(self):
        cfg = _make_v41_config(
            encoder_only=True,
            hidden_size=8,
            vision_dim=8,
            vision_patch_size=14,
            vision_max_n_token=1024,
            vision_min_pixels=196,
        )
        model = _build_encoder_only_model(cfg)
        img1 = Image.new("RGB", (45, 31), color=(64, 128, 192))
        img2 = Image.new("RGB", (28, 56), color=(10, 20, 30))
        out = model.preprocess_mm_for_encoder([img1, img2], Modality.IMAGE, {})
        self.assertIsInstance(out, EncoderPreprocessOutput)
        self.assertIsInstance(out["pixel_values"], list)
        self.assertEqual(
            [t.data_ptr() for t in out["pixel_values"]],
            [it.feature.data_ptr() for it in out.mm_items],
        )
        grid = out["image_grid_thw"]
        self.assertEqual((grid.shape, grid[:, 0].tolist()), ((2, 3), [1, 1]))

        prep = _TestEncoderPreprocessor(cfg)
        for idx, item in enumerate(out.mm_items):
            h, w = int(item.n_vit_h), int(item.n_vit_w)
            self.assertEqual(grid[idx].tolist(), [1, h, w])
            self.assertEqual(prep.get_num_patches(grid[idx], Modality.IMAGE), h * w)
            self.assertEqual(item.feature.shape, (h * w, 3, 14, 14))
            self.assertEqual(
                prep.get_num_tokens(grid[idx], Modality.IMAGE),
                num_image_tokens((h + 2) // 3, (w + 2) // 3),
            )
        with self.assertRaisesRegex(ValueError, "image input only"):
            model.preprocess_mm_for_encoder([img1], Modality.VIDEO, {})

        # Auto backend matches resolve_cpu_patchify("auto") (Rust when present),
        # while explicit backend="pil" selects PIL patchify_image on the model.
        _, auto_fn = resolve_cpu_patchify("auto")
        expected_auto, _, _, _, _ = auto_fn(img1, cfg)
        torch.testing.assert_close(out.mm_items[0].feature, expected_auto)
        pil_backend, pil_fn = resolve_cpu_patchify("pil")
        self.assertEqual(pil_backend, "cpu")
        self.assertIs(pil_fn, patchify_image)
        sentinel = torch.full_like(out.mm_items[0].feature, -0.5)
        with patch.object(
            dsv4,
            "resolve_cpu_patchify",
            return_value=(
                "rust",
                lambda _img, _cfg: (
                    sentinel,
                    int(out.mm_items[0].n_vit_h),
                    int(out.mm_items[0].n_vit_w),
                    1,
                    1,
                ),
            ),
        ):
            rust_model = _build_encoder_only_model(cfg)
        rust_out = rust_model.preprocess_mm_for_encoder([img1], Modality.IMAGE, {})
        torch.testing.assert_close(rust_out.mm_items[0].feature, sentinel)


if __name__ == "__main__":
    unittest.main()
