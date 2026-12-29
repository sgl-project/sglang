# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from unittest import mock

from sglang.multimodal_gen import envs

ROCM_BOOL_ENVS = (
    "SGLANG_ROCM_MHA_V4",
    "SGLANG_DIFFUSION_AITER_FP8_ATTN",
    "SGLANG_DIFFUSION_ROCM_PEER_STORE",
    "SGLANG_USE_ROCM_FLYDSL",
    "SGLANG_ROCM_TRITON_NORM_SCALE_SHIFT",
    "SGLANG_ROCM_VAE_NATIVE_CONV3D",
)


class TestRocmEnvRegistry(unittest.TestCase):
    """Every ROCm opt-in knob is registered and stays off unless set, so a CUDA or
    default ROCm run never changes behavior."""

    def test_registered_and_off_when_unset(self):
        env = {k: v for k, v in os.environ.items() if k not in ROCM_BOOL_ENVS}
        with mock.patch.dict(os.environ, env, clear=True):
            for name in ROCM_BOOL_ENVS:
                with self.subTest(name=name):
                    self.assertIs(getattr(envs, name), False)


if __name__ == "__main__":
    unittest.main()
