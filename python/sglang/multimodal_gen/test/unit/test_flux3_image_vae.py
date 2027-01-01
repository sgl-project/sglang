# SPDX-License-Identifier: Apache-2.0
"""Tests for the FLUX.3 image VAE (:class:`Flux3ImageVAE`): fused GroupNorm+SiLU
wiring and spatial-parallel decode wiring (GPU-free, no checkpoint).
"""

import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.multimodal_gen.configs.models.vaes.flux3_image import Flux3ImageVAEConfig
from sglang.multimodal_gen.runtime.models.vaes import flux3_image_vae
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    use_vae_fast_path,
)
from sglang.multimodal_gen.runtime.models.vaes.flux3_image_vae import (
    AttnBlock,
    AutoEncoder,
    AutoEncoderParams,
    Encoder,
    Flux3ImageVAE,
    Upsample,
    enable_spatial_parallel_decoder,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.flux3_image import (
    Flux3ImageConditionEncodeStage,
    Flux3ImageDecodeStage,
)


def _meta_vae() -> Flux3ImageVAE:
    with torch.device("meta"):
        return Flux3ImageVAE(Flux3ImageVAEConfig())


class TestFlux3ImageVAE(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_memory_efficient_attention_keeps_fp32_full_context(self):
        torch.manual_seed(0)
        block = AttnBlock(512, strided=True).cuda().eval()
        block.fast_path_gate = VaeFastPathGate()
        x = torch.randn(1, 512, 129, 129, device="cuda")
        allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.inference_mode():
                expected = block(x)
                block.fast_path_gate.enabled = True
                actual = block(x)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32

    def test_encoder_releases_dead_activations(self):
        encoder = Encoder(32, 3, 32, [1, 1], 1, 4).eval()
        activations = []
        encoder.conv_in.register_forward_hook(
            lambda _module, _args, output: activations.append(weakref.ref(output))
        )
        encoder.mid.block_1.register_forward_pre_hook(
            lambda _module, _args: self.assertIsNone(activations[0]())
        )
        with torch.inference_mode():
            encoder(torch.randn(1, 3, 32, 32))

    def test_component_precision_overrides_the_package_dtype(self):
        """--component-precisions.vae sets the dtype the VAE stages run in."""
        package_config = SimpleNamespace(vae=SimpleNamespace(dtype="float32"))
        pipeline_config = SimpleNamespace(flux3_keep_visual_vae_resident=False)
        for stage_cls in (Flux3ImageDecodeStage, Flux3ImageConditionEncodeStage):
            stage = stage_cls(None, package_config)
            for precisions, expected in (
                ({}, torch.float32),
                ({"vae": "bf16"}, torch.bfloat16),
            ):
                server_args = SimpleNamespace(
                    component_precisions=precisions, pipeline_config=pipeline_config
                )
                (use,) = stage.component_uses(server_args)
                self.assertIs(use.target_dtype, expected)

    def test_fused_norm_act_is_wired(self):
        """apply_group_norm_silu only fuses when handed an nn.SiLU; without it
        every GroupNorm -> swish chain silently runs eager."""
        vae = _meta_vae()
        for module in (vae.encoder, vae.decoder, vae.encoder.mid.block_1):
            self.assertIsInstance(module.act, torch.nn.SiLU)
        with use_vae_fast_path(vae, True):
            self.assertTrue(vae.decoder.mid.attn_1.fast_path_gate.enabled)
        self.assertFalse(vae.decoder.mid.attn_1.fast_path_gate.enabled)

    def test_group_norm_silu_fusion_is_off_at_exact(self):
        """The fused GroupNorm+SiLU kernel and the folded upsample are not
        bit-identical to the eager chain, so encode and decode launch them only
        while the VAE's fast-path gate is on; with the gate off
        (quality="exact") they run the eager chain."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(0)
        vae = AutoEncoder(
            AutoEncoderParams(
                resolution=32, ch=32, ch_mult=[1, 2], num_res_blocks=1, z_channels=4
            )
        )
        vae = vae.to(device).eval()
        image = torch.randn(1, 3, 32, 32, device=device)

        def eager(x, norm, act):
            return act(norm(x))

        def eager_upsample(module, x):
            x = torch.nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
            return module.conv(x)

        with torch.inference_mode():
            with mock.patch.object(
                flux3_image_vae,
                "apply_group_norm_silu",
                wraps=flux3_image_vae.apply_group_norm_silu,
            ) as fused:
                latent = vae.encode(image)
                exact = vae.decode(latent)
                self.assertEqual(fused.call_count, 0)
                with use_vae_fast_path(vae, True):
                    vae.decode(vae.encode(image))
                self.assertGreater(fused.call_count, 0)
            with (
                use_vae_fast_path(vae, True),
                mock.patch.object(
                    flux3_image_vae, "apply_group_norm_silu", side_effect=eager
                ),
                mock.patch.object(flux3_image_vae.Upsample, "forward", eager_upsample),
            ):
                reference = vae.decode(vae.encode(image))
        self.assertTrue(torch.equal(exact, reference))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_upsample_fold_fast_path_is_gated_and_follows_weights(self):
        torch.manual_seed(0)
        vae = (
            AutoEncoder(
                AutoEncoderParams(
                    resolution=32, ch=32, ch_mult=[1, 2], num_res_blocks=1, z_channels=4
                )
            )
            .to("cuda", torch.bfloat16)
            .eval()
        )
        upsample = next(m for m in vae.decoder.modules() if isinstance(m, Upsample))
        self.assertIsNotNone(upsample.fast_path_gate)
        x = torch.randn(
            1, upsample.conv.in_channels, 8, 8, device="cuda", dtype=torch.bfloat16
        )

        with torch.inference_mode():
            exact = upsample(x)
            self.assertIsNone(upsample._sgl_folded)
            with use_vae_fast_path(vae, True):
                fast = upsample(x)
                self.assertIsNotNone(upsample._sgl_folded)
                rel = (
                    fast.float() - exact.float()
                ).abs().max() / exact.float().abs().max()
                self.assertLess(float(rel), 2e-2)

                # The folded kernel must follow in-place weight updates.
                with torch.no_grad():
                    upsample.conv.weight.add_(0.05)
                with use_vae_fast_path(vae, False):
                    updated_exact = upsample(x)
                updated_fast = upsample(x)
                rel = (
                    updated_fast.float() - updated_exact.float()
                ).abs().max() / updated_exact.float().abs().max()
                self.assertLess(float(rel), 2e-2)
                self.assertFalse(torch.equal(updated_fast, fast))

                # A hook on the original conv forces the eager module path.
                with use_vae_fast_path(vae, False):
                    hooked_exact = upsample(x)
                called = []
                handle = upsample.conv.register_forward_hook(
                    lambda module, args, output: called.append(1)
                )
                try:
                    self.assertTrue(torch.equal(upsample(x), hooked_exact))
                finally:
                    handle.remove()
                self.assertEqual(len(called), 1)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_upsample_fold_cache_dropped_on_device_move(self):
        upsample = Upsample(16).to("cuda", torch.bfloat16).eval()
        folded = upsample._folded_weight()
        self.assertEqual(folded.device.type, "cuda")
        refolded = upsample.to("cpu")
        self.assertIsNone(upsample._sgl_folded)
        self.assertEqual(refolded._folded_weight().device.type, "cpu")

    def test_height_sharded_decode_is_opt_in(self):
        """A decode-parallel group alone keeps the serial decoder (vae_sp false)."""
        vae_module = "sglang.multimodal_gen.runtime.models.vaes.flux3_image_vae"
        pc = "sglang.multimodal_gen.runtime.layers.parallel_conv"
        with (
            mock.patch(f"{vae_module}.has_decode_parallel_world", return_value=True),
            mock.patch(f"{pc}.get_decode_parallel_rank", return_value=0),
            mock.patch(f"{pc}.get_decode_parallel_world_size", return_value=2),
            torch.device("meta"),
        ):
            self.assertFalse(_meta_vae()._spatial_parallel)
            opted_in = Flux3ImageVAE(Flux3ImageVAEConfig(use_parallel_decode=True))
        self.assertTrue(opted_in._spatial_parallel)
        self.assertEqual(opted_in._sp_upsamples, 3)

    def test_enable_spatial_parallel_swaps_convs(self):
        vae = _meta_vae()
        # No decode-parallel group in a plain test process: serial decoder.
        self.assertFalse(vae._spatial_parallel)
        before = set(vae.decoder.state_dict().keys())
        n_upsamples = sum(1 for m in vae.decoder.modules() if isinstance(m, Upsample))

        # Fake a world>1 decode group so SpatialParallelConv2d constructs
        # without real distributed init.
        pc = "sglang.multimodal_gen.runtime.layers.parallel_conv"
        with (
            mock.patch(f"{pc}.get_decode_parallel_rank", return_value=0),
            mock.patch(f"{pc}.get_decode_parallel_world_size", return_value=2),
            torch.device("meta"),
        ):
            returned = enable_spatial_parallel_decoder(vae.decoder)

        self.assertEqual(returned, n_upsamples)
        self.assertEqual(returned, 3)  # ch_mult=[1,2,4,4] -> 3 upsamples
        # state_dict keys unchanged (SpatialParallelConv2d subclasses nn.Conv2d).
        self.assertEqual(before, set(vae.decoder.state_dict().keys()))
        # every plain Conv2d became SpatialParallelConv2d.
        self.assertEqual(
            sum(1 for m in vae.decoder.modules() if type(m) is torch.nn.Conv2d), 0
        )


if __name__ == "__main__":
    unittest.main()
