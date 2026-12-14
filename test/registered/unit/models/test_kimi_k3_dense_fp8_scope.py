"""SGLANG_K3_TARGET_DENSE_FP8 resolves to an FP8 scope; auto is qkvg on gfx95
only, and off with the AMD monokernel or dense DWDP. The front scopes are never
automatic."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.arg_groups.arg_utils import namespace_of
from sglang.srt.environ import envs
from sglang.srt.models.kimi_k3_amd import dense_fp8
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _resolve(value: str, gfx95: bool, amd_monokernel=False, dense_dwdp=False) -> str:
    return dense_fp8.resolve_scope(
        value, gfx95=gfx95, amd_monokernel=amd_monokernel, dense_dwdp=dense_dwdp
    )


class TestResolveScope(CustomTestCase):
    def test_auto_is_qkvg_on_gfx95(self):
        self.assertEqual(_resolve("auto", gfx95=True), "qkvg")

    def test_auto_is_off_elsewhere(self):
        self.assertEqual(_resolve("auto", gfx95=False), "off")

    def test_auto_is_off_with_the_amd_monokernel(self):
        # The monokernel reads the KDA projections as bf16.
        self.assertEqual(_resolve("auto", gfx95=True, amd_monokernel=True), "off")

    def test_auto_is_off_with_dense_dwdp(self):
        # Dense DWDP streams the bf16 fused_qkvg_proj weight.
        self.assertEqual(_resolve("auto", gfx95=True, dense_dwdp=True), "off")

    def test_explicit_values_pass_through(self):
        for value in ("off", "qkvg", "front", "wide"):
            for gfx95 in (True, False):
                for amd_monokernel in (True, False):
                    for dense_dwdp in (True, False):
                        self.assertEqual(
                            _resolve(value, gfx95, amd_monokernel, dense_dwdp), value
                        )

    def test_value_is_case_insensitive(self):
        self.assertEqual(_resolve("Wide", gfx95=False), "wide")

    def test_unknown_value_raises(self):
        with self.assertRaisesRegex(ValueError, "auto\\|off\\|qkvg\\|front\\|wide"):
            _resolve("all", gfx95=True)


class TestScopeFromEnv(CustomTestCase):
    def _scope(
        self, gfx95: bool, amd_monokernel: bool = False, dense_dwdp_size=None
    ) -> tuple[str, bool, bool]:
        exec_config = SimpleNamespace(
            kernel=SimpleNamespace(enable_amd_monokernel=amd_monokernel)
        )
        parallel = SimpleNamespace(dense_dwdp_size=dense_dwdp_size)
        with (
            mock.patch.object(dense_fp8, "is_gfx95_supported", return_value=gfx95),
            mock.patch.object(dense_fp8, "get_exec", return_value=exec_config),
            mock.patch.object(dense_fp8, "get_parallel", return_value=parallel),
        ):
            return (
                dense_fp8.scope(),
                dense_fp8.front_enabled(),
                dense_fp8.qkvg_enabled(),
            )

    def test_reads_published_parallel_fields(self):
        # scope() reads get_parallel().dense_dwdp_size, which _scope mocks.
        namespaces = namespace_of(ServerArgs)
        self.assertEqual(namespaces["dense_dwdp_size"].split(".")[0], "parallel")

    def test_default_is_auto(self):
        self.assertEqual(envs.SGLANG_K3_TARGET_DENSE_FP8.default, "auto")

    def test_unset_enables_qkvg_on_gfx95_only(self):
        # The FP8 front replaces the exact fp32 router logits, so it stays opt-in.
        with mock.patch.dict(os.environ):
            os.environ.pop("SGLANG_K3_TARGET_DENSE_FP8", None)
            self.assertEqual(self._scope(gfx95=True), ("qkvg", False, True))
            self.assertEqual(self._scope(gfx95=False), ("off", False, False))

    def test_unset_is_off_with_the_amd_monokernel(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("SGLANG_K3_TARGET_DENSE_FP8", None)
            self.assertEqual(
                self._scope(gfx95=True, amd_monokernel=True), ("off", False, False)
            )

    def test_unset_is_off_with_dense_dwdp(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("SGLANG_K3_TARGET_DENSE_FP8", None)
            self.assertEqual(
                self._scope(gfx95=True, dense_dwdp_size=8), ("off", False, False)
            )

    def test_explicit_front_applies_with_the_amd_monokernel(self):
        with envs.SGLANG_K3_TARGET_DENSE_FP8.override("front"):
            self.assertEqual(
                self._scope(gfx95=True, amd_monokernel=True), ("front", True, False)
            )

    def test_explicit_off_disables_on_gfx95(self):
        with envs.SGLANG_K3_TARGET_DENSE_FP8.override("off"):
            self.assertEqual(self._scope(gfx95=True), ("off", False, False))

    def test_front_keeps_qkvg_bf16(self):
        with envs.SGLANG_K3_TARGET_DENSE_FP8.override("front"):
            self.assertEqual(self._scope(gfx95=True), ("front", True, False))

    def test_explicit_wide_enables_front_and_qkvg(self):
        with envs.SGLANG_K3_TARGET_DENSE_FP8.override("wide"):
            self.assertEqual(self._scope(gfx95=True), ("wide", True, True))


if __name__ == "__main__":
    unittest.main()
