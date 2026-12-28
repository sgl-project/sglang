import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import torch

from sglang.multimodal_gen.configs.pipeline_configs.base import maybe_unpad_latents
from sglang.multimodal_gen.configs.pipeline_configs.wan import Wan2_2_TI2V_5B_Config
from sglang.multimodal_gen.configs.sample.teacache import TeaCacheParams
from sglang.multimodal_gen.configs.sample.wan import Wan2_2_TI2V_5B_SamplingParam
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.wan_ti2v import (
    expand_wan_ti2v_timestep,
    prepare_wan_ti2v_latents,
    prepare_wan_ti2v_sp_inputs,
    prepare_wan_ti2v_teacache,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class TestWanTI2VTeaCache(unittest.TestCase):
    def setUp(self):
        self.server = SimpleNamespace(
            pipeline_config=Wan2_2_TI2V_5B_Config(),
            tp_size=1,
            sp_degree=1,
            cfg_parallel_degree=1,
            enable_breakable_cuda_graph=False,
            enable_torch_compile=False,
        )

    def prepare(self, quant=None, *, cache_dit=False, sigmas=None, **overrides):
        options: dict[str, Any] = dict(
            num_frames=81, num_inference_steps=40, enable_teacache=True
        )
        params = Wan2_2_TI2V_5B_SamplingParam(**(options | overrides))
        batch = Req(sampling_params=params, sigmas=sigmas)
        model = SimpleNamespace(proj_out=SimpleNamespace(quant_config=quant))
        prepare_wan_ti2v_teacache(
            batch=batch,
            transformer=model,
            server_args=cast(ServerArgs, self.server),
            cache_dit=cache_dit,
        )
        return batch

    def test_online_weights_share_calibration_but_not_mutable_state(self):
        from sglang.multimodal_gen.runtime.layers.quantization.mxfp4_npu import (
            NPUMXFP4Config,
        )
        from sglang.multimodal_gen.runtime.layers.quantization.mxfp8 import MXFP8Config

        reference = self.prepare().teacache_params
        self.assertGreater(reference.teacache_thresh, 0)
        self.assertEqual(reference.get_skip_step_range(40), (5, 39))
        for degree in (1, 2):
            self.server.cfg_parallel_degree = degree
            for quant in (None, MXFP8Config(), NPUMXFP4Config()):
                with self.subTest(degree=degree, quant=quant):
                    batch = self.prepare(quant)
                    self.assertTrue(batch.enable_teacache)
                    self.assertEqual(batch.teacache_params, reference)
                    batch.teacache_params.coefficients.clear()
                    self.assertTrue(reference.get_coefficients())
                    self.assertEqual(self.prepare(quant).teacache_params, reference)

    def test_unverified_sources_and_schedules_do_not_inherit_the_fit(self):
        from sglang.multimodal_gen.runtime.layers.quantization.modelslim import (
            ModelSlimConfig,
        )
        from sglang.multimodal_gen.runtime.layers.quantization.mxfp8 import MXFP8Config

        for options in (
            {"quant": ModelSlimConfig()},
            {"quant": MXFP8Config(is_checkpoint_fp8_serialized=True)},
            {"quant": object()},
            {"image_path": "frame.png"},
            {"height": 720},
            {"num_frames": 121},
            {"num_inference_steps": 50},
            {"guidance_scale": 4.0},
            {"flow_shift": 3.0},
            {"cfg_gate_step": 0.5},
            {"sigmas": [1.0, 0.5]},
            {"enable_teacache": False},
        ):
            with self.subTest(options=options):
                batch = self.prepare(**options)
                self.assertFalse(batch.enable_teacache)
                self.assertIsNone(batch.teacache_params)

    def test_server_overrides_disable_automatic_reuse(self):
        for name, value in (
            ("tp_size", 2),
            ("sp_degree", 2),
            ("cfg_parallel_degree", 4),
            ("enable_breakable_cuda_graph", True),
            ("enable_torch_compile", True),
        ):
            with self.subTest(name=name), patch.object(self.server, name, value):
                self.assertFalse(self.prepare().enable_teacache)
        self.server.pipeline_config.flow_shift = 3.0
        self.assertFalse(self.prepare().enable_teacache)

    def test_custom_fit_takes_precedence_but_cache_dit_excludes_teacache(self):
        custom = TeaCacheParams(coefficients=[1.0, 0.0], teacache_thresh=0.2)
        for steps in (40, 50):
            batch = self.prepare(num_inference_steps=steps, teacache_params=custom)
            self.assertIs(batch.teacache_params, custom)
            self.assertTrue(batch.enable_teacache)
        with self.assertRaisesRegex(ValueError, "Cache-DiT"):
            self.prepare(cache_dit=True, teacache_params=custom)

    def test_invalid_explicit_fit_never_falls_back_to_automatic_reuse(self):
        for coefficients, threshold in (
            ([], 0.5),
            ([1.0], 0.0),
            ([float("nan")], 0.5),
            ([1.0], float("inf")),
        ):
            with self.subTest(coefficients=coefficients, threshold=threshold):
                params = TeaCacheParams(
                    coefficients=coefficients, teacache_thresh=threshold
                )
                with self.assertRaisesRegex(ValueError, "teacache_params"):
                    self.prepare(teacache_params=params)


class TestWanTI2VHelpers(unittest.TestCase):
    def test_conditioning_mask_preserves_first_frame_only(self):
        latents = torch.arange(1 * 2 * 3 * 4 * 4).reshape(1, 2, 3, 4, 4).float()
        image_latent = torch.full((1, 2, 1, 4, 4), 0.25)
        vae = SimpleNamespace(
            encode=lambda image: SimpleNamespace(mean=image_latent),
            scaling_factor=1.0,
            shift_factor=None,
        )
        config = Wan2_2_TI2V_5B_Config()
        batch = SimpleNamespace(
            image_latent=None,
            condition_image=torch.zeros(1, 3, 1, 64, 64),
            num_frames=9,
            height=64,
            width=64,
        )
        with (
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.wan_ti2v.get_local_torch_device",
                return_value="cpu",
            ),
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.wan_ti2v.get_sp_world_size",
                return_value=1,
            ),
        ):
            _, _, masks = prepare_wan_ti2v_latents(
                vae,
                latents,
                torch.bfloat16,
                torch.float32,
                batch,
                SimpleNamespace(pipeline_config=config),
            )
        self.assertEqual(masks[0].dtype, torch.bfloat16)
        self.assertEqual(masks[0].shape, (2, 3, 4, 4))
        self.assertTrue(torch.all(masks[0][:, 0] == 0))
        self.assertTrue(torch.all(masks[0][:, 1:] == 1))
        torch.testing.assert_close(batch.latents[:, :, :1], image_latent)
        torch.testing.assert_close(batch.latents[:, :, 1:], latents[:, :, 1:])

    def test_conditioning_mask_covers_every_output_of_n_gt_1(self):
        # n > 1 gives one latent per output against a single conditioning image.
        latents = torch.arange(2 * 2 * 3 * 4 * 4).reshape(2, 2, 3, 4, 4).float()
        image_latent = torch.full((1, 2, 1, 4, 4), 0.25)
        vae = SimpleNamespace(
            encode=lambda image: SimpleNamespace(mean=image_latent),
            scaling_factor=1.0,
            shift_factor=None,
        )
        batch = SimpleNamespace(
            image_latent=None,
            condition_image=torch.zeros(1, 3, 1, 64, 64),
            num_frames=9,
            height=64,
            width=64,
        )
        with (
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.wan_ti2v.get_local_torch_device",
                return_value="cpu",
            ),
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.wan_ti2v.get_sp_world_size",
                return_value=1,
            ),
        ):
            _, _, masks = prepare_wan_ti2v_latents(
                vae,
                latents,
                torch.bfloat16,
                torch.float32,
                batch,
                SimpleNamespace(pipeline_config=Wan2_2_TI2V_5B_Config()),
            )
        self.assertEqual(masks[0].shape, (2, 3, 4, 4))
        self.assertEqual(batch.latents.shape, latents.shape)
        torch.testing.assert_close(
            batch.latents[:, :, :1], image_latent.expand(2, -1, -1, -1, -1)
        )
        torch.testing.assert_close(batch.latents[:, :, 1:], latents[:, :, 1:])

    def test_sp_mask_is_padded_before_sharding(self):
        mask = torch.ones(1, 21, 4, 4)
        mask[:, 0] = 0
        batch = SimpleNamespace(did_sp_shard_latents=True)

        with (
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.wan_ti2v.get_sp_world_size",
                return_value=2,
            ),
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.wan_ti2v.get_sp_parallel_rank",
                return_value=0,
            ),
        ):
            mask_rank0, _ = prepare_wan_ti2v_sp_inputs(None, [mask], batch)

        with (
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.wan_ti2v.get_sp_world_size",
                return_value=2,
            ),
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.wan_ti2v.get_sp_parallel_rank",
                return_value=1,
            ),
        ):
            mask_rank1, _ = prepare_wan_ti2v_sp_inputs(None, [mask], batch)

        self.assertEqual(mask_rank0.shape, (1, 11, 4, 4))
        self.assertEqual(mask_rank1.shape, (1, 11, 4, 4))
        self.assertTrue(torch.all(mask_rank0[:, 0] == 0))
        self.assertTrue(torch.all(mask_rank1 == 1))

    def test_expanded_timestep_uses_local_latent_shape(self):
        mask = torch.ones(1, 11, 4, 4)
        mask[:, 0] = 0
        batch = SimpleNamespace(
            raw_latent_shape=(1, 16, 21, 4, 4),
            latents=torch.empty(1, 16, 11, 4, 4),
        )

        with patch(
            "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.wan_ti2v.get_sp_parallel_rank",
            return_value=0,
        ):
            timestep = expand_wan_ti2v_timestep(
                batch,
                torch.tensor(1000.0),
                torch.float32,
                seq_len=84,
                reserved_frames_mask=mask,
                patch_size=(1, 2, 2),
            )

        self.assertEqual(timestep.shape, (1, 44))
        self.assertTrue(torch.all(timestep[:, :4] == 0))
        self.assertTrue(torch.all(timestep[:, 4:] == 1000))

    def test_every_sp_rank_expands_the_same_rounded_timestep(self):
        # 999 is not representable in bf16, which rounds it to 1000
        t = torch.tensor(999)
        mask = torch.ones(1, 4, 4, 4, dtype=torch.bfloat16)
        mask[:, 0] = 0

        def expand(rank, rank_mask):
            batch = SimpleNamespace(
                raw_latent_shape=(1, 16, 4, 4, 4),
                latents=torch.empty(1, 16, rank_mask.shape[1], 4, 4),
            )
            with patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.wan_ti2v.get_sp_parallel_rank",
                return_value=rank,
            ):
                return expand_wan_ti2v_timestep(
                    batch,
                    t,
                    torch.bfloat16,
                    seq_len=16,
                    reserved_frames_mask=rank_mask,
                    patch_size=(1, 2, 2),
                ).float()

        expected = torch.full((1, 16), 1000.0)
        expected[:, :4] = 0
        # sequence shard: every rank holds the whole mask and expands all tokens
        for rank in (0, 1):
            with self.subTest(layout="sequence_shard", rank=rank):
                torch.testing.assert_close(expand(rank, mask), expected, rtol=0, atol=0)
        with self.subTest(layout="time_shard"):
            local = [expand(rank, mask[:, 2 * rank : 2 * rank + 2]) for rank in (0, 1)]
            torch.testing.assert_close(
                torch.cat(local, dim=1), expected, rtol=0, atol=0
            )

    def test_video_latent_sp_padding_is_trimmed_on_time_dim(self):
        batch = SimpleNamespace(raw_latent_shape=(1, 16, 21, 4, 4))
        latents = torch.empty(1, 16, 22, 4, 4)

        trimmed = maybe_unpad_latents(latents, batch)

        self.assertEqual(trimmed.shape, (1, 16, 21, 4, 4))


if __name__ == "__main__":
    unittest.main()
