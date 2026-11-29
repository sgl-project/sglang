import unittest

import numpy as np
import torch
import torchaudio

from sglang.srt.entrypoints.openai.realtime.session import _resample_to_target_rate
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestRealtimeResampling(unittest.TestCase):
    def test_pcm_matches_functional_resampling(self):
        rng = np.random.default_rng(42)
        samples = rng.integers(-32768, 32768, size=4800, dtype=np.int16)
        audio = torch.from_numpy(samples.astype(np.float32) / 32768.0)
        for rate in (24000, 48000):
            with self.subTest(rate=rate):
                expected = torchaudio.functional.resample(audio, rate, 16000).numpy()
                pcm = (np.clip(expected, -1, 1) * 32767.0).astype(np.int16).tobytes()
                self.assertEqual(
                    _resample_to_target_rate(samples.tobytes(), rate, 16000), pcm
                )


if __name__ == "__main__":
    unittest.main()
