import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from fastapi import HTTPException
from PIL import Image

from sglang.multimodal_gen.configs.pipeline_configs.diffusers_generic import (
    DiffusersGenericPipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.zimage import ZImagePipelineConfig
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.sample.zimage import (
    ZImageSamplingParams,
    ZImageTurboSamplingParams,
)
from sglang.multimodal_gen.configs.task_type import DataType, ModelTaskType
from sglang.multimodal_gen.runtime.entrypoints.openai import utils as openai_utils
from sglang.multimodal_gen.runtime.models.dits.zimage import (
    ZImageRMSNorm,
    ZImageTransformer2DModel,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.multimodal_gen.runtime.models.vaes.common import (
    DiagonalGaussianDistribution,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.input_validation import (
    InputValidationStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.zimage import (
    ZImageImg2ImgPreparationStage,
)
from sglang.multimodal_gen.runtime.warmup.request_builder import build_warmup_reqs


def _zimage_server_args():
    config = ZImagePipelineConfig()
    config.vae_config.post_init()
    return SimpleNamespace(
        model_path="Tongyi-MAI/Z-Image-Turbo",
        model_id=None,
        backend="sglang",
        performance_mode="manual",
        pipeline_class_name=None,
        pipeline_config=config,
        output_path=None,
        comfyui_mode=True,
        enable_cfg_parallel=False,
        enable_breakable_cuda_graph=False,
        enable_torch_compile=False,
        enable_trace=False,
        attention_backend_config={},
        num_gpus=1,
        warmup_steps=1,
        warmup_num_frames=None,
    )


def _build_sampling(server_args, defaults, fields):
    with (
        patch.object(openai_utils, "get_global_server_args", return_value=server_args),
        patch.object(SamplingParams, "from_pretrained", return_value=defaults),
    ):
        return openai_utils.build_sampling_params(
            "size", prompt="a cat", request_data_type=DataType.IMAGE, **fields
        )


class TestZImagePipelineConfig(unittest.TestCase):
    def test_cfg_activation_and_default_negative_prompt(self):
        for cls in (ZImageSamplingParams, ZImageTurboSamplingParams):
            for scale in (0.0, 0.5, 1.0, 3.5):
                for negative in (None, "", "avoid blur"):
                    with self.subTest(cls=cls.__name__, scale=scale, negative=negative):
                        req = Req(
                            sampling_params=cls(
                                guidance_scale=scale, negative_prompt=negative
                            )
                        )
                        self.assertEqual(req.do_classifier_free_guidance, scale > 0)
                        self.assertEqual(req.negative_prompt, negative or "")
        self.assertFalse(
            Req(sampling_params=ZImageTurboSamplingParams()).do_classifier_free_guidance
        )

    def test_standard_cfg_activation_is_unchanged(self):
        self.assertTrue(
            Req(
                sampling_params=SamplingParams(guidance_scale=1.0),
                do_classifier_free_guidance=True,
            ).do_classifier_free_guidance
        )
        for scale, negative, true_scale, expected in (
            (1.0, "", None, False),
            (3.5, None, None, False),
            (3.5, "", None, True),
            (3.5, "", 1.0, False),
            (1.0, "", 3.5, True),
        ):
            req = Req(
                sampling_params=SamplingParams(
                    guidance_scale=scale,
                    negative_prompt=negative,
                    true_cfg_scale=true_scale,
                )
            )
            self.assertEqual(req.do_classifier_free_guidance, expected)

    def test_cfg_matches_diffusers_fp32_arithmetic(self):
        config = ZImagePipelineConfig()
        pos = torch.tensor([0.1, 0.25, -0.75], dtype=torch.bfloat16)
        neg = torch.tensor([-0.2, 0.5, 0.125], dtype=torch.bfloat16)
        # emulate the native DiT's sign inversion from diffusers' raw predictions
        for scale in (0.5, 1.0, 3.5):
            batch = SimpleNamespace(cfg_normalization=False, guidance_rescale=0.0)
            expected = -(pos.float() + scale * (pos.float() - neg.float()))
            for parallel in (False, True):
                actual = config.cfg_policy.combine(
                    [-pos, -neg], batch, scale, config, cfg_parallel=parallel
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(
            config.cfg_policy.combine([-pos], batch, 0.0, config),
            -pos,
            rtol=0,
            atol=0,
        )
        self.assertTrue(config.cfg_policy.parallel_uses_serial_arithmetic)

    def test_http_size_aligns_to_the_patch_grid(self) -> None:
        server_args = _zimage_server_args()
        config = server_args.pipeline_config
        for fields, expected in (
            ({"size": "1000x1000"}, (992, 992)),
            ({"size": "1030x776"}, (1024, 768)),
            ({"width": 1000, "height": 1344}, (992, 1344)),
            ({"size": "1024x1024"}, (1024, 1024)),
        ):
            with self.subTest(fields=fields):
                sampling = _build_sampling(
                    server_args, ZImageTurboSamplingParams(), fields
                )
                self.assertEqual((sampling.width, sampling.height), expected)
                # the DiT splits the latent into 2x2 patches
                _, _, _, height, width = config.prepare_latent_shape(
                    Req(sampling_params=sampling), 1, 1
                )
                self.assertEqual((height % 2, width % 2), (0, 0))

    def test_single_given_side_derives_an_aligned_other_side(self) -> None:
        server_args = _zimage_server_args()
        # 598 and 513 keep the latent grid main used; 1000 used to derive 562
        for fields, expected in (
            ({"width": 598}, (592, 336)),
            ({"width": 1000}, (992, 560)),
            ({"height": 513}, (912, 512)),
        ):
            with self.subTest(fields=fields):
                sampling = _build_sampling(server_args, ZImageSamplingParams(), fields)
                self.assertEqual((sampling.width, sampling.height), expected)

    def test_img2img_request_admission(self) -> None:
        server_args = _zimage_server_args()
        config = server_args.pipeline_config
        t2i = _build_sampling(server_args, ZImageTurboSamplingParams(), {})
        self.assertEqual(t2i.task_type, ModelTaskType.T2I)
        self.assertEqual(t2i.num_inference_steps, 9)
        self.assertTrue(config.supports_dynamic_batching())
        self.assertTrue(config.supports_dynamic_batching_for_request(t2i))

        form_kwargs = openai_utils.form_model_kwargs(
            {"strength": "0.4"}, ZImageTurboSamplingParams, "image"
        )
        i2i = _build_sampling(
            server_args,
            ZImageTurboSamplingParams(),
            {"image_path": ["input.png"], **form_kwargs},
        )
        self.assertEqual(i2i.task_type, ModelTaskType.I2I)
        self.assertEqual(i2i.strength, 0.4)
        self.assertFalse(config.supports_dynamic_batching_for_request(i2i))

        for strength in (0, -0.1, 1.1, float("nan"), "invalid"):
            with (
                self.subTest(strength=strength),
                self.assertRaisesRegex(HTTPException, "strength"),
            ):
                _build_sampling(
                    server_args,
                    ZImageTurboSamplingParams(),
                    {"image_path": "input.png", "strength": strength},
                )
        with self.assertRaisesRegex(HTTPException, "exactly one input image"):
            _build_sampling(
                server_args,
                ZImageTurboSamplingParams(),
                {"image_path": ["a.png", "b.png"]},
            )
        with self.assertRaisesRegex(HTTPException, "progressive_mode"):
            _build_sampling(
                server_args,
                ZImageTurboSamplingParams(),
                {"image_path": "input.png", "progressive_mode": "dct"},
            )

    def test_img2img_resolution_uses_input_unless_explicit(self) -> None:
        server_args = _zimage_server_args()
        for fields, expected in (
            ({}, (640, 480)),
            ({"size": "512x768"}, (512, 768)),
        ):
            sampling = _build_sampling(
                server_args,
                ZImageTurboSamplingParams(),
                {"image_path": "input.png", **fields},
            )
            batch = Req(sampling_params=sampling)
            sampling.apply_request_extra(batch)
            batch.condition_image = Image.new("RGB", (647, 483))
            with patch.object(PipelineStage, "__init__", return_value=None):
                stage = InputValidationStage()
            stage.preprocess_condition_image(batch, server_args, 647, 483)
            self.assertEqual((batch.width, batch.height), expected)

    def test_img2img_initial_latent_and_schedule(self) -> None:
        server_args = _zimage_server_args()
        server_args.component_precisions = {}
        server_args.disable_autocast = True
        config = server_args.pipeline_config
        config.vae_config.arch_config.scaling_factor = 0.5
        config.vae_config.arch_config.shift_factor = 0.25

        shape = (1, 16, 2, 2)
        vae = torch.nn.Module()
        vae.encode = Mock()
        vae.enable_tiling = Mock()
        module = ZImageImg2ImgPreparationStage.__module__
        with patch.object(PipelineStage, "__init__", return_value=None):
            stage = ZImageImg2ImgPreparationStage(vae)
        stage.server_args = server_args
        for strength, start, dtype in (
            (0.6, 3, torch.bfloat16),
            (1.0, 0, torch.float32),
            (0.01, 8, torch.float32),
        ):
            with self.subTest(strength=strength):
                config.vae_precision = "bf16" if dtype == torch.bfloat16 else "fp32"
                posterior = DiagonalGaussianDistribution(
                    torch.cat(
                        [
                            torch.ones(shape, dtype=dtype),
                            torch.zeros(shape, dtype=dtype),
                        ],
                        dim=1,
                    )
                )
                vae.encode.return_value = SimpleNamespace(latent_dist=posterior)
                scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
                sigmas = config.prepare_sigmas(None, 9)
                scheduler.set_timesteps(sigmas=sigmas, device="cpu")
                full_timesteps = scheduler.timesteps.clone()
                full_sigmas = scheduler.sigmas.clone()
                batch = Req(
                    sampling_params=ZImageTurboSamplingParams(
                        task_type=ModelTaskType.I2I,
                        prompt="a cat",
                        width=16,
                        height=16,
                        image_path="input.png",
                        strength=strength,
                        num_outputs_per_prompt=2,
                    ),
                    condition_image=[Image.new("RGB", (16, 16), "white")],
                    generator=[
                        torch.Generator().manual_seed(seed) for seed in (42, 43)
                    ],
                    prompt_embeds=[torch.zeros(4, 8, dtype=dtype)],
                    scheduler=scheduler,
                    timesteps=scheduler.timesteps,
                    sigmas=sigmas,
                )
                reference_generators = [
                    torch.Generator().manual_seed(seed) for seed in (42, 43)
                ]
                image_latents = (posterior.sample(reference_generators[0]) - 0.25) * 0.5
                noise = torch.cat(
                    [
                        torch.randn(shape, generator=generator, dtype=dtype)
                        for generator in reference_generators
                    ]
                ).unsqueeze(2)
                sigma = full_sigmas[start].to(dtype=dtype)
                expected = (
                    sigma * noise + (1 - sigma) * image_latents.unsqueeze(2)
                ).float()
                with patch(
                    f"{module}.get_local_torch_device", return_value=torch.device("cpu")
                ):
                    stage.forward(batch, server_args)
                torch.testing.assert_close(batch.latents, expected)
                torch.testing.assert_close(batch.timesteps, full_timesteps[start:])
                torch.testing.assert_close(scheduler.sigmas, full_sigmas)
                torch.testing.assert_close(batch.scheduler.sigmas, full_sigmas[start:])
                self.assertEqual(batch.num_inference_steps, 9 - start)
                self.assertIsNone(batch.image_latent)
                torch.testing.assert_close(
                    vae.encode.call_args.args[0], torch.ones(1, 3, 16, 16, dtype=dtype)
                )
                # The common denoiser resets the begin index. Its first step
                # must still use the retained sigma and the following sigma.
                batch.scheduler.set_begin_index(0)
                result = batch.scheduler.step(
                    torch.ones_like(expected), batch.timesteps[0], batch.latents
                ).prev_sample
                torch.testing.assert_close(
                    result, expected + full_sigmas[start + 1] - full_sigmas[start]
                )
                rebuilt = FlowMatchEulerDiscreteScheduler(shift=3.0)
                rebuilt.set_timesteps(sigmas=batch.sigmas, device="cpu")
                torch.testing.assert_close(rebuilt.sigmas, full_sigmas[start:])

        vae.encode.reset_mock()
        t2i = Req(sampling_params=ZImageTurboSamplingParams())
        self.assertIs(stage.forward(t2i, server_args), t2i)
        self.assertIsNone(t2i.latents)
        vae.encode.assert_not_called()

    def test_diffusers_backend_keeps_requested_size(self) -> None:
        server_args = _zimage_server_args()
        server_args.backend = "diffusers"
        server_args.pipeline_config = DiffusersGenericPipelineConfig()
        for fields, expected in (
            ({"width": 1024}, (1024, None)),
            ({"size": "1000x1000"}, (1000, 1000)),
        ):
            with self.subTest(fields=fields):
                sampling = _build_sampling(server_args, ZImageSamplingParams(), fields)
                self.assertEqual((sampling.width, sampling.height), expected)

    def test_warmup_resolution_aligns_to_the_patch_grid(self) -> None:
        server_args = _zimage_server_args()
        with patch(
            "sglang.multimodal_gen.runtime.warmup.request_builder.get_model_sampling_defaults",
            return_value=ZImageTurboSamplingParams(),
        ):
            reqs = build_warmup_reqs(
                server_args,
                warmup_resolutions=["1000x1000"],
                warmup_input_path=None,
                server_based_warmup=True,
            )
        self.assertEqual([(r.width, r.height) for r in reqs], [(992, 992)])

    def test_rmsnorm_native_formula(self) -> None:
        norm = ZImageRMSNorm(4, eps=1e-5)
        with torch.no_grad():
            norm.weight.copy_(torch.tensor([1.0, 0.5, 1.5, 2.0]))
        x = torch.tensor(
            [[1.25, 0.5, -0.75, 3.0], [0.1, 2.3, -4.1, 0.7]],
            dtype=torch.bfloat16,
        )

        output = norm(x)
        expected = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        expected = expected * norm.weight.to(dtype=x.dtype)

        self.assertEqual(output.dtype, x.dtype)
        self.assertTrue(torch.equal(output, expected))

    def test_explicit_sigmas(self) -> None:
        """Z-Image uses the native explicit flow sigmas schedule."""
        config = ZImagePipelineConfig()

        self.assertEqual(
            config.prepare_sigmas(None, 4).tolist(),
            [1.0, 0.75, 0.5, 0.25],
        )

    def test_autocast_disabled(self) -> None:
        """Official Z-Image runs bf16 weights without an outer autocast context."""
        self.assertFalse(ZImagePipelineConfig().enable_autocast)

    @patch("sglang.multimodal_gen.configs.pipeline_configs.zimage.get_sp_world_size")
    def test_image_rope_patch_tokens(self, mock_get_sp_world_size) -> None:
        mock_get_sp_world_size.return_value = 1

        config = ZImagePipelineConfig()
        config.vae_config.post_init()
        batch = SimpleNamespace(
            prompt_embeds=[torch.ones(113, 2560)],
            prompt_seq_lens=[[113]],
            negative_prompt_embeds=None,
            height=480,
            width=640,
        )

        def rotary_emb(pos_ids):
            return pos_ids

        _, image_pos_ids = config.prepare_pos_cond_kwargs(
            batch=batch,
            device=torch.device("cpu"),
            rotary_emb=rotary_emb,
            dtype=torch.float32,
        )["freqs_cis"]

        self.assertEqual(image_pos_ids.shape, (1216, 3))
        self.assertEqual(image_pos_ids[0].tolist(), [129, 0, 0])
        self.assertEqual(image_pos_ids[1199].tolist(), [129, 29, 39])
        self.assertEqual(image_pos_ids[-1].tolist(), [0, 0, 0])

    @torch.no_grad()
    def test_unpadded_sp_image_positions_match_spatial_shards(self) -> None:
        config = _zimage_server_args().pipeline_config
        config._allow_unpadded_sp = True
        world_size = 8
        module = ZImagePipelineConfig.__module__
        with (
            patch(f"{module}.get_sp_world_size", return_value=world_size),
            patch(f"{module}.get_ulysses_parallel_world_size", return_value=world_size),
        ):
            for height, width, axis in ((1088, 1920, -1), (1024, 1104, -2)):
                batch = Req(
                    sampling_params=ZImageSamplingParams(height=height, width=width)
                )
                batch.prompt_embeds = [torch.zeros(19, 8)]
                batch.prompt_seq_lens = [[19]]
                batch.negative_prompt_seq_lens = [[11]]
                rows, cols = height // 16, width // 16
                # Label every 2x2 latent patch with its global row-major index.
                patches = torch.arange(rows * cols, dtype=torch.int32).reshape(
                    rows, cols
                )
                image = patches.repeat_interleave(2, 0).repeat_interleave(2, 1)[
                    None, None, None
                ]
                for rank, expected in enumerate(image.chunk(world_size, dim=axis)):
                    with (
                        self.subTest(height=height, width=width, rank=rank),
                        patch(f"{module}.get_sp_parallel_rank", return_value=rank),
                    ):
                        shard, sharded = config.shard_latents_for_sp(batch, image)
                        self.assertTrue(sharded)
                        torch.testing.assert_close(shard, expected)
                        cond = config.prepare_pos_cond_kwargs(
                            batch, torch.device("cpu"), lambda ids: ids, torch.float32
                        )
                        self.assertTrue(cond["image_sp_unpadded"])
                        labels = expected[0, 0, 0, ::2, ::2].flatten()
                        expected_ids = torch.stack(
                            (
                                torch.full_like(labels, 33),
                                labels // cols,
                                labels % cols,
                            ),
                            dim=1,
                        )
                        torch.testing.assert_close(cond["freqs_cis"][1], expected_ids)

    @patch("sglang.multimodal_gen.configs.pipeline_configs.zimage.get_sp_world_size")
    def test_negative_rope_len(self, mock_get_sp_world_size) -> None:
        """Negative CFG branch should build RoPE positions from negative prompt embeds."""
        mock_get_sp_world_size.return_value = 1

        config = ZImagePipelineConfig()
        pos_seq_len = 19
        neg_seq_len = 45
        batch = SimpleNamespace(
            prompt_embeds=[torch.ones(pos_seq_len, 2560)],
            prompt_seq_lens=[[pos_seq_len]],
            negative_prompt_embeds=[torch.ones(neg_seq_len, 2560)],
            negative_prompt_seq_lens=[[neg_seq_len]],
            height=16,
            width=16,
        )

        def rotary_emb(pos_ids):
            return pos_ids

        neg_kwargs = config.prepare_neg_cond_kwargs(
            batch=batch,
            device=torch.device("cpu"),
            rotary_emb=rotary_emb,
            dtype=torch.float32,
        )

        cap_pos_ids, image_pos_ids = neg_kwargs["freqs_cis"]
        neg_cap_padded_len = 64
        self.assertEqual(cap_pos_ids.shape, (neg_cap_padded_len, 3))
        self.assertEqual(image_pos_ids[0].tolist(), [neg_cap_padded_len + 1, 0, 0])

    def test_batched_rope_offsets(self) -> None:
        model = ZImageTransformer2DModel.__new__(ZImageTransformer2DModel)

        def rotary_emb(pos_ids):
            return (
                pos_ids.to(torch.float32),
                (pos_ids + 1000).to(torch.float32),
            )

        model.rotary_emb = rotary_emb

        images = [torch.zeros(16, 1, 60, 80), torch.zeros(16, 1, 60, 80)]
        cap_feats = [torch.zeros(113, 2560), torch.zeros(177, 2560)]

        cap_freqs, image_freqs = model._build_batched_freqs_cis(
            images,
            cap_feats,
            patch_size=2,
            f_patch_size=1,
            image_target_len=1216,
            cap_target_len=192,
        )

        self.assertEqual(cap_freqs[0].shape, (2, 192, 3))
        self.assertEqual(image_freqs[0].shape, (2, 1216, 3))
        self.assertEqual(image_freqs[0][0, 0].tolist(), [129.0, 0.0, 0.0])
        self.assertEqual(image_freqs[0][1, 0].tolist(), [193.0, 0.0, 0.0])
        self.assertEqual(cap_freqs[0][0, 127].tolist(), [128.0, 0.0, 0.0])
        self.assertEqual(cap_freqs[0][0, 128].tolist(), [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
