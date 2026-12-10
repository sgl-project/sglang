"""Boot check of the verify writers that address per-request verify scratch.

Only a runner that verifies against request-unit verify scratch is checked;
there, an undeclared verify kernel falls back to its backend's Triton one, and a
writer still undeclared (or bound to XPU kernels, or per-layer-embedding side
states) fails boot.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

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


def _kda(verify, *, fused_chain=None, fused_accept=False):
    backend = _backend(KDAAttnBackend)
    backend.kernel_dispatcher = SimpleNamespace(
        verify_kernel=verify, triton_kernel=_kernel(TritonKDAKernel)
    )
    backend._fused_chain_verify_fn = fused_chain
    backend.accept_lens_pool = (
        torch.ones(4, dtype=torch.int32) if fused_accept else None
    )
    return backend


def _hybrid(linear):
    hybrid = object.__new__(HybridLinearAttnBackend)
    hybrid.linear_attn_backend = linear
    hybrid.attn_backend_list = [SimpleNamespace(), linear]
    return hybrid


def _runner(attn_backend, *, draft=False, spec=True, ple=False):
    def part_view(part):
        if not ple:
            return None
        return SimpleNamespace(
            intermediate_conv_state=torch.zeros(1),
            intermediate_context=None,
        )

    return SimpleNamespace(
        is_draft_worker=draft,
        spec_algorithm=SimpleNamespace(is_none=lambda: not spec),
        attn_backend=attn_backend,
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(part_view=part_view)
        ),
    )


def _disagg(mode="null", role_switch=False):
    return patch(
        _DISAGG,
        return_value=SimpleNamespace(
            disaggregation_mode=mode, enable_pd_role_switch=role_switch
        ),
    )


def _fused_chain(*args, **kwargs):
    pass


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

    def test_fixed_scratch_keeps_every_kernel(self):
        backend = _gdn(_kernel(AiterGDNKernel), by_request_unit=False)
        aiter = backend.kernel_dispatcher.verify_kernel
        with _disagg():
            vsw.check_verify_scratch_writers(_runner(_hybrid(backend)))
        self.assertIs(backend.kernel_dispatcher.verify_kernel, aiter)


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

    def test_declared_backends_pass(self):
        for cls in (
            Mamba2AttnBackend,
            ShortConvAttnBackend,
            LightningAttentionBackend,
        ):
            with self.subTest(cls.__name__):
                self._check(_hybrid(_backend(cls)))
        self._check(_hybrid(_gdn(_kernel(TritonGDNKernel))))
        self._check(_hybrid(_kda(_kernel(TritonKDAKernel))))

    def test_undeclared_gdn_verify_falls_back_to_triton(self):
        for verify in (_kernel(AiterGDNKernel), _kernel(FlashInferGDNKernel)):
            with self.subTest(type(verify).__name__):
                backend = _gdn(verify)
                self._check(_hybrid(backend))
                dispatcher = backend.kernel_dispatcher
                self.assertIs(dispatcher.verify_kernel, dispatcher.triton_kernel)
                self.assertIs(dispatcher.tree_verify_kernel, dispatcher.triton_kernel)
                self.assertFalse(dispatcher.verify_kernel_is_flashinfer)
                self.assertFalse(dispatcher.verify_kernel_is_aiter)
                self.assertIsNot(dispatcher.verify_conv_update, "flydsl conv update")

    def test_undeclared_kda_verify_falls_back_to_triton(self):
        for verify in (_kernel(FlashInferKDAKernel), _kernel(HelionKDAKernel)):
            with self.subTest(type(verify).__name__):
                backend = _kda(verify, fused_accept=True)
                self._check(_hybrid(backend))
                dispatcher = backend.kernel_dispatcher
                self.assertIs(dispatcher.verify_kernel, dispatcher.triton_kernel)
                self.assertIsNone(backend.accept_lens_pool)

    def test_kda_chain_kernels_turn_off(self):
        backend = _kda(_kernel(TritonKDAKernel), fused_chain=_fused_chain)
        backend._hip_chain_verify_fn = _fused_chain
        self._check(_hybrid(backend))
        self.assertIsNone(backend._fused_chain_verify_fn)
        self.assertIsNone(backend._hip_chain_verify_fn)

    def test_gdn_on_xpu_is_refused(self):
        with patch.object(vsw, "is_xpu", return_value=True):
            with self.assertRaisesRegex(ValueError, "GDNAttnBackend.*XPU"):
                self._check(_hybrid(_gdn(_kernel(TritonGDNKernel))))

    def test_undeclared_backends_are_refused(self):
        class OutOfTreeBackend(MambaAttnBackendBase):
            pass

        for cls in (InklingShortConvAttnBackend, OutOfTreeBackend):
            with self.subTest(cls.__name__):
                with self.assertRaisesRegex(ValueError, cls.__name__):
                    self._check(_hybrid(_backend(cls)))

    def test_ple_side_states_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Per-layer-embedding"):
            self._check(_hybrid(_backend(Mamba2AttnBackend)), ple=True)


if __name__ == "__main__":
    unittest.main()
