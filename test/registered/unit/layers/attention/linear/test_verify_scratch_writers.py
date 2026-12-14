"""Boot check of the verify writers that address request-unit verify scratch.

Only a runner that verifies against request-unit verify scratch is checked;
there, a linear backend or verify kernel that does not declare support fails
boot. No kernel is swapped for another.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
    Mamba2AttnBackend,
    MambaAttnBackendBase,
)
from sglang.srt.layers.attention.linear import verify_scratch_writers as vsw
from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    GDNKernelDispatcher,
)
from sglang.srt.layers.attention.linear.inkling_sconv_backend import (
    InklingShortConvAttnBackend,
)
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.linear.kernels.gdn_aiter import AiterGDNKernel
from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
    FlashInferGDNKernel,
)
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.attention.linear.kernels.kda_flashinfer import (
    FlashInferKDAKernel,
)
from sglang.srt.layers.attention.linear.kernels.kda_helion import HelionKDAKernel
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
from sglang.srt.layers.attention.linear.lightning_backend import (
    LightningAttentionBackend,
)
from sglang.srt.layers.attention.linear.short_conv_backend import ShortConvAttnBackend
from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_DISAGG = "sglang.srt.runtime_context.get_disagg"


def _kernel(cls):
    return object.__new__(cls)


def _pool(by_request_unit=True):
    return SimpleNamespace(verify_scratch_by_request_unit=by_request_unit)


def _backend(cls, by_request_unit=True):
    backend = object.__new__(cls)
    backend.state_pool = _pool(by_request_unit)
    return backend


def _gdn(verify, by_request_unit=True):
    backend = _backend(GDNAttnBackend, by_request_unit)
    dispatcher = object.__new__(GDNKernelDispatcher)
    dispatcher.triton_kernel = _kernel(TritonGDNKernel)
    dispatcher.tree_verify_kernel = dispatcher.triton_kernel
    dispatcher.verify_kernel = verify
    dispatcher.verify_kernel_is_flashinfer = isinstance(verify, FlashInferGDNKernel)
    dispatcher.verify_kernel_is_aiter = isinstance(verify, AiterGDNKernel)
    dispatcher.verify_conv_update = "flydsl conv update"
    backend.kernel_dispatcher = dispatcher
    return backend


def _kda(verify):
    backend = _backend(KDAAttnBackend)
    backend.kernel_dispatcher = SimpleNamespace(
        verify_kernel=verify, triton_kernel=_kernel(TritonKDAKernel)
    )
    return backend


def _hybrid(linear):
    hybrid = object.__new__(HybridLinearAttnBackend)
    hybrid.linear_attn_backend = linear
    hybrid.attn_backend_list = [SimpleNamespace(), linear]
    return hybrid


def _runner(attn_backend, *, draft=False, spec=True):
    return SimpleNamespace(
        is_draft_worker=draft,
        spec_algorithm=SimpleNamespace(is_none=lambda: not spec),
        attn_backend=attn_backend,
    )


def _disagg(mode="null", role_switch=False):
    return patch(
        _DISAGG,
        return_value=SimpleNamespace(
            disaggregation_mode=mode, enable_pd_role_switch=role_switch
        ),
    )


class TestWhenItApplies(CustomTestCase):
    def test_only_a_verifying_target_on_request_unit_scratch(self):
        cases = {
            "fixed scratch": (dict(), dict(by_request_unit=False), False),
            "draft runner": (dict(draft=True), dict(), False),
            "no speculative decoding": (dict(spec=False), dict(), False),
            "prefill server": (dict(), dict(mode="prefill"), False),
            "prefill server that switches roles": (
                dict(),
                dict(mode="prefill", role_switch=True),
                True,
            ),
            "decode server": (dict(), dict(mode="decode"), True),
            "colocated": (dict(), dict(), True),
        }
        for name, (runner_kw, other, expected) in cases.items():
            with self.subTest(name):
                by_request_unit = other.pop("by_request_unit", True)
                backend = _hybrid(_gdn(_kernel(TritonGDNKernel), by_request_unit))
                with _disagg(**other):
                    self.assertEqual(
                        vsw.serves_target_verify(_runner(backend, **runner_kw)),
                        expected,
                    )

    def test_fixed_scratch_takes_every_kernel(self):
        backend = _gdn(_kernel(AiterGDNKernel), by_request_unit=False)
        with _disagg():
            vsw.check_verify_scratch_writers(_runner(_hybrid(backend)))


class TestWalk(CustomTestCase):
    def test_reaches_every_linear_backend_once(self):
        gdn = _gdn(_kernel(TritonGDNKernel))
        mamba2 = _backend(Mamba2AttnBackend)
        tbo = object.__new__(TboAttnBackend)
        tbo.primary = _hybrid(gdn)
        tbo.children = [_hybrid(gdn), _hybrid(mamba2)]
        found = list(vsw.linear_attn_backends(tbo))
        self.assertEqual([id(b) for b in found].count(id(gdn)), 1)
        self.assertEqual({type(b) for b in found}, {GDNAttnBackend, Mamba2AttnBackend})


class TestCheck(CustomTestCase):
    def _check(self, attn_backend, **runner_kw):
        with _disagg():
            vsw.check_verify_scratch_writers(_runner(attn_backend, **runner_kw))

    def test_declared_writers_pass(self):
        for cls in (
            Mamba2AttnBackend,
            ShortConvAttnBackend,
            InklingShortConvAttnBackend,
            LightningAttentionBackend,
        ):
            with self.subTest(cls.__name__):
                self._check(_hybrid(_backend(cls)))
        for verify in (_kernel(TritonGDNKernel), _kernel(FlashInferGDNKernel)):
            with self.subTest(type(verify).__name__):
                self._check(_hybrid(_gdn(verify)))
        for verify in (_kernel(TritonKDAKernel), _kernel(FlashInferKDAKernel)):
            with self.subTest(type(verify).__name__):
                self._check(_hybrid(_kda(verify)))

    def test_out_of_scope_verify_kernels_are_left_alone(self):
        """GDN AITER and KDA Helion verify are neither refused nor replaced."""
        for backend, name in (
            (_gdn(_kernel(AiterGDNKernel)), "AiterGDNKernel"),
            (_kda(_kernel(HelionKDAKernel)), "HelionKDAKernel"),
        ):
            with self.subTest(name):
                self._check(_hybrid(backend))
                self.assertEqual(
                    type(backend.kernel_dispatcher.verify_kernel).__name__, name
                )

    def test_undeclared_verify_kernels_are_refused(self):
        class OutOfTreeVerify(TritonGDNKernel):
            supports_request_scratch = False

        with self.assertRaisesRegex(ValueError, "verify kernel OutOfTreeVerify"):
            self._check(_hybrid(_gdn(_kernel(OutOfTreeVerify))))

    def test_gdn_on_xpu_is_refused(self):
        with patch.object(vsw, "is_xpu", return_value=True):
            with self.assertRaisesRegex(ValueError, "GDNAttnBackend on XPU"):
                self._check(_hybrid(_gdn(_kernel(TritonGDNKernel))))
            self._check(_hybrid(_kda(_kernel(TritonKDAKernel))))

    def test_undeclared_backends_are_refused(self):
        class OutOfTreeBackend(MambaAttnBackendBase):
            pass

        with self.assertRaisesRegex(ValueError, "OutOfTreeBackend"):
            self._check(_hybrid(_backend(OutOfTreeBackend)))


if __name__ == "__main__":
    unittest.main()
