"""CPU checks for the native Sigma checkpoint and model discovery."""

import os
import unittest
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.dllm.algorithm import get_algorithm_cls
from sglang.srt.models.nemotron_labs_sigma import NemotronLabsSigmaModel
from sglang.srt.models.registry import ModelRegistry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSigmaCheckpoint(CustomTestCase):
    def test_registration(self):
        model_cls, arch = ModelRegistry.resolve_model_cls("NemotronLabsSigmaModel")
        self.assertEqual(arch, "NemotronLabsSigmaModel")
        self.assertIs(model_cls, NemotronLabsSigmaModel)
        self.assertEqual(
            get_algorithm_cls("SigmaDiffusion").supported_architectures, (arch,)
        )

    @unittest.skipUnless(
        os.getenv("SIGMA_TEST_CHECKPOINT"),
        "Set SIGMA_TEST_CHECKPOINT to a local snapshot",
    )
    def test_released_checkpoint_and_hf_slice(self):
        from safetensors import safe_open
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        root = Path(os.environ["SIGMA_TEST_CHECKPOINT"])
        cfg = AutoConfig.from_pretrained(
            root, trust_remote_code=True, local_files_only=True
        )
        old_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            with patch(
                "sglang.srt.runtime_context.get_exec",
                return_value=SimpleNamespace(
                    dllm=SimpleNamespace(dllm_algorithm="SigmaDiffusion")
                ),
            ):
                model = NemotronLabsSigmaModel(cfg).eval()
        finally:
            torch.set_default_dtype(old_dtype)

        def weights():
            for path in sorted(root.glob("model-*.safetensors")):
                with safe_open(path, framework="pt", device="cpu") as shard:
                    for key in shard.keys():  # noqa: SIM118 (safetensors reader API)
                        yield key, shard.get_tensor(key)

        model.load_weights(weights())
        # Construct the public reference directly: this snapshot has a
        # Bernstein checkpoint inventory and a config with the legacy default.
        ref_cfg = copy(cfg)
        ref_cfg.schedule_parameterization = "projected_bernstein"
        ref_cls = get_class_from_dynamic_module(
            cfg.auto_map["AutoModel"], str(root), local_files_only=True
        )
        hf = ref_cls(ref_cfg).eval()
        ref_tensors = hf.state_dict()
        loaded = set()
        with torch.no_grad():
            for name, tensor in weights():
                ref_tensors[name].copy_(tensor)
                loaded.add(name)
        self.assertEqual(loaded, ref_tensors.keys())
        cache_cls = hf._denoise_block.__globals__["KVCache"]

        def compare(dtype):
            z = torch.randn(
                1,
                32,
                cfg.embed_dim,
                generator=torch.Generator().manual_seed(17),
                dtype=torch.float64,
            )
            previous = z.float() * 0.01
            gamma = torch.tensor(0.25, dtype=torch.float64)
            positions = torch.arange(32).unsqueeze(0)
            matrix = hf.replaid_embedding_matrix().float()
            ref, _, ref_mean, _ = hf._denoise_block(
                z,
                gamma,
                cache_cls(cfg.num_hidden_layers),
                torch.empty(1, 0, dtype=torch.bool),
                positions,
                matrix,
                previous,
                1.0,
            )
            cond, _ = model.prepare_latents(z, gamma, previous)
            pred, mean = model.readout(model.encode(cond, positions, None), z, gamma)
            print(
                f"HF {dtype} no-prefix slice: max logit delta={(ref - pred).abs().max().item():.8g}, "
                f"max mean delta={(ref_mean - mean).abs().max().item():.8g}, "
                f"argmax matches={int((ref.argmax(-1) == pred.argmax(-1)).sum())}/32",
                flush=True,
            )
            return pred, ref, mean, ref_mean

        with torch.inference_mode():
            pred, ref, mean, ref_mean = compare("FP32")
            torch.testing.assert_close(pred, ref, rtol=1e-4, atol=2e-4)
            torch.testing.assert_close(mean, ref_mean, rtol=1e-4, atol=2e-4)
            torch.testing.assert_close(pred.argmax(-1), ref.argmax(-1), rtol=0, atol=0)

            # Match the runtime layout: backbone/head BF16, latent projections,
            # prior table and rotary frequencies FP32.
            for backbone in (model, hf.encoder):
                for name in ("layers", "embed_tokens", "norm"):
                    getattr(backbone, name).to(torch.bfloat16)
            model.diffusion_head.to(torch.bfloat16)
            hf.diffusion_head.to(torch.bfloat16)
            pred, ref, mean, ref_mean = compare("BF16")
            for value in (pred, ref, mean, ref_mean):
                self.assertTrue(torch.isfinite(value).all())


if __name__ == "__main__":
    unittest.main()
