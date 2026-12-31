"""Check scoped GLM-5.3-Flash defaults before worker initialization."""

import unittest
from unittest.mock import patch

from sglang.srt.presets import glm53_flash as presets
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestFlashProfiles(unittest.TestCase):
    def setUp(self):
        resolved = patch.object(presets, "RESOLVED", None)
        resolved.start()
        self.addCleanup(resolved.stop)

    def test_shared_preset(self):
        cluster = "SGLANG_NVIDIA_MEGA_ARMHC_TP8_CLUSTER"
        tile = "SGLANG_OPT_KDA_COMMIT_BLOCK_V"
        for profile, expected in (("tp8-c1", ("1", "16")), ("tp16-c1", ("0", "8"))):
            env = {presets.PRESET_ENV: "gb300-tp8-c1", presets.PROFILE_ENV: profile}
            presets.apply_preset_from_env(env)
            self.assertEqual((env[cluster], env[tile]), expected)

    def test_override_and_child(self):
        key = "SGLANG_OPT_GLM53_DENSE_M6_TP4_ONE_LAUNCH"
        env = {
            presets.PROFILE_ENV: "tp4-c1",
            presets.PRESET_ENV: "gb300-tp4-c1",
            key: "0",
        }
        presets.apply_preset_from_env(env)
        self.assertEqual(env[key], "0")
        child = env.copy()
        presets.apply_preset_from_env(child)
        self.assertEqual(child, env)

    def test_disaggregated_roles(self):
        env = {presets.PROFILE_ENV: "c61"}
        self.assertIsNone(presets.apply_preset_from_env(env))
        self.assertEqual(env, {presets.PROFILE_ENV: "c61"})
        env[presets.PRESET_ENV] = "gb300-tp4-c48"
        presets.apply_preset_from_env(env)
        self.assertEqual(env["SGLANG_OPT_TP4_DRAFT_PACK_WARPS"], "4")

    def test_legacy_preset(self):
        env = {presets.PRESET_ENV: "gb300-tp8-c1"}
        presets.apply_preset_from_env(env)
        self.assertNotIn("SGLANG_NVIDIA_MEGAKERNEL_GLM5_NEXT_TP16", env)
        self.assertEqual(env["SGLANG_NVIDIA_MEGA_ARMHC_TP8_CLUSTER"], "1")


if __name__ == "__main__":
    unittest.main()
