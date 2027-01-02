# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.cache.spectrum import (
    ChebyshevForecaster,
    SpectrumForecaster,
)


class TestSpectrumForecaster(unittest.TestCase):
    def test_chebyshev_fit_and_predict(self) -> None:
        """Predict returns the expected feature shape after fitting on prior steps."""
        forecaster = ChebyshevForecaster(
            M=2, K=10, lam=0.1, num_steps=10, feature_shape=(4, 8)
        )
        for step in range(6):
            forecaster.update(float(step), torch.randn(4, 8))
        predicted = forecaster.predict(6.0)
        self.assertEqual(predicted.shape, (4, 8))

    def test_chebyshev_fit_and_predict_bfloat16(self) -> None:
        """bfloat16 inputs produce bfloat16 predictions."""
        forecaster = ChebyshevForecaster(
            M=2, K=10, lam=0.1, num_steps=10, feature_shape=(4, 8)
        )
        for step in range(6):
            forecaster.update(float(step), torch.randn(4, 8, dtype=torch.bfloat16))
        predicted = forecaster.predict(6.0)
        self.assertEqual(predicted.shape, (4, 8))
        self.assertEqual(predicted.dtype, torch.bfloat16)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA autocast")
    def test_chebyshev_fit_and_predict_bfloat16_under_autocast(self) -> None:
        """CUDA bf16 autocast keeps prediction working and preserves bf16 output."""
        forecaster = ChebyshevForecaster(
            M=2, K=10, lam=0.1, num_steps=10, feature_shape=(4, 8)
        ).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for step in range(6):
                forecaster.update(
                    float(step), torch.randn(4, 8, device="cuda", dtype=torch.bfloat16)
                )
            predicted = forecaster.predict(6.0)
        self.assertEqual(predicted.shape, (4, 8))
        self.assertEqual(predicted.dtype, torch.bfloat16)

    def test_spectrum_blend_predict(self) -> None:
        """The blended Spectrum forecaster returns the expected output shape."""
        cheb = ChebyshevForecaster(
            M=2, K=10, lam=0.1, num_steps=10, feature_shape=(2, 3)
        )
        blend = SpectrumForecaster(cheb, taylor_order=1, w=0.5)
        for step in range(4):
            blend.update(float(step), torch.ones(2, 3) * step)
        out = blend.predict(4.0)
        self.assertEqual(out.shape, (2, 3))

    def test_chebyshev_prediction_error_is_bounded_on_smooth_signal(self) -> None:
        """Prediction error stays very low on a deterministic smooth signal."""

        def smooth_feature(step: float) -> torch.Tensor:
            # Linear trend should be modeled accurately by M=1 Chebyshev basis.
            base = 0.5 + 0.125 * step
            return torch.tensor(
                [[base, base + 0.1], [0.75 * base, -0.5 * base]],
                dtype=torch.float32,
            )

        forecaster = ChebyshevForecaster(
            M=1, K=16, lam=1e-6, num_steps=50, feature_shape=(2, 2)
        )
        for step in range(8):
            forecaster.update(float(step), smooth_feature(float(step)))

        target = smooth_feature(8.0)
        predicted = forecaster.predict(8.0)
        rel_l2 = torch.norm(predicted - target) / torch.norm(target)
        self.assertLess(rel_l2.item(), 1e-3)

    def test_chebyshev_tau_horizon_matches_reference(self) -> None:
        """Tau normalization matches the fixed 50-step horizon used by the reference."""
        f50 = ChebyshevForecaster(M=0, num_steps=50, feature_shape=(1,))
        f20 = ChebyshevForecaster(M=0, num_steps=20, feature_shape=(1,))
        t = torch.tensor([10.0])
        self.assertAlmostEqual(f50._taus(t).item(), -0.6, places=5)
        self.assertAlmostEqual(f20._taus(t).item(), 0.0, places=5)


class TestSpectrumCLI(unittest.TestCase):
    def test_cli_spectrum_overrides_preserve_config(self) -> None:
        """CLI Spectrum overrides must keep unrelated config fields."""
        from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
        from sglang.multimodal_gen.runtime.entrypoints.cli import (
            generate as cli_generate,
        )

        config = {
            "enable_spectrum": True,
            "spectrum_params": {"window_size": 4.0, "warmup_steps": 7, "w": 0.6},
        }
        parser = SamplingParams.add_cli_args(argparse.ArgumentParser())
        server_args = SimpleNamespace(model_path="dummy")
        generated = []

        def capture_generation(*, sampling_params_kwargs):
            generated.append(sampling_params_kwargs["spectrum_params"])
            return [object()]

        generator = SimpleNamespace(generate=capture_generation, shutdown=lambda: None)
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(
                cli_generate.ServerArgs, "from_cli_args", return_value=server_args
            ),
            patch.object(
                cli_generate,
                "_resolve_cli_sampling_params_cls",
                return_value=SamplingParams,
            ),
            patch.object(
                cli_generate,
                "DiffGenerator",
                SimpleNamespace(from_pretrained=lambda **kwargs: generator),
            ),
        ):
            config_path = Path(tmpdir) / "config.json"
            config_path.write_text(json.dumps(config))
            for flags, expected in (
                ([], config["spectrum_params"]),
                (
                    ["--spectrum-window-size", "3", "--history-size", "64"],
                    {
                        "window_size": 3.0,
                        "warmup_steps": 7,
                        "w": 0.6,
                        "history_size": 64,
                    },
                ),
            ):
                with self.subTest(flags=flags):
                    args = parser.parse_args(flags)
                    args.config = str(config_path)
                    args.output_file_path = None
                    args.perf_dump_path = None
                    cli_generate.generate_cmd(args)
                    self.assertEqual(generated.pop(), expected)


if __name__ == "__main__":
    unittest.main()
