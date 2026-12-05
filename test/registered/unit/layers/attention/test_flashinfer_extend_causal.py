"""Causal flag and two-sided window plan of FlashInfer and TRT-LLM MHA extend attention per attention type."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention import flashinfer_backend, trtllm_mha_backend
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    WrapperDispatch,
)
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_EXTEND = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
_DLLM_EXTEND = SimpleNamespace(forward_mode=ForwardMode.DLLM_EXTEND)
_SPECULATIVE = (
    SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY),
    SimpleNamespace(forward_mode=ForwardMode.DRAFT_EXTEND_V2),
)


def _backend(*, allow_bidirectional: bool):
    backend = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
    backend.allow_bidirectional_attention_in_extend = allow_bidirectional
    return backend


def _gate(
    *,
    graphs_disabled: bool = True,
    breakable_prefill: bool = False,
    chunked_prefill_size: int = -1,
    cp_enabled: bool = False,
) -> bool:
    with mock.patch.multiple(
        "sglang.srt.layers.attention.flashinfer_backend",
        cuda_graph_fully_disabled=lambda: graphs_disabled,
        check_cuda_graph_backend=lambda phase, backend: (
            breakable_prefill
            and phase == Phase.PREFILL
            and backend == Backend.BREAKABLE
        ),
        get_schedule=lambda: SimpleNamespace(chunked_prefill_size=chunked_prefill_size),
        is_cp_enabled=lambda: cp_enabled,
    ):
        return FlashInferAttnBackend._bidirectional_extend_allowed()


def _layer(attn_type, *, is_cross_attention=False, sliding_window_size=-1):
    return SimpleNamespace(
        attn_type=attn_type,
        is_cross_attention=is_cross_attention,
        sliding_window_size=sliding_window_size,
    )


def _two_sided_reference(n: int, window: int) -> torch.Tensor:
    return torch.tensor(
        [[abs(q - k) <= window for k in range(n)] for q in range(n)]
    ).flatten()


class TestFlashInferExtendCausal(CustomTestCase):
    def test_bidirectional_layer_is_not_causal(self):
        """FlashInfer prefill ran DECODER_BIDIRECTIONAL layers causally, so the
        same checkpoint attended differently than on the Triton and
        FlashAttention backends."""
        backend = _backend(allow_bidirectional=True)
        layer = _layer(AttentionType.DECODER_BIDIRECTIONAL)

        self.assertFalse(
            backend._extend_is_causal(layer, _EXTEND, two_sided_window=False)
        )

    def test_bidirectional_layer_stays_causal_when_gate_is_off(self):
        backend = _backend(allow_bidirectional=False)
        layer = _layer(AttentionType.DECODER_BIDIRECTIONAL)

        self.assertTrue(
            backend._extend_is_causal(layer, _EXTEND, two_sided_window=False)
        )
        # A DLLM extend is one complete canvas, so it is bidirectional regardless.
        self.assertFalse(
            backend._extend_is_causal(layer, _DLLM_EXTEND, two_sided_window=False)
        )

    def test_window_layer_is_bidirectional_only_on_a_two_sided_plan(self):
        """A FlashInfer window is left-only, so without the two-sided plan the
        layer would miss the keys after each query inside its window."""
        backend = _backend(allow_bidirectional=True)
        layer = _layer(AttentionType.DECODER_BIDIRECTIONAL, sliding_window_size=511)

        for forward_batch in (_EXTEND, _DLLM_EXTEND):
            self.assertTrue(
                backend._extend_is_causal(layer, forward_batch, two_sided_window=False)
            )
            self.assertFalse(
                backend._extend_is_causal(layer, forward_batch, two_sided_window=True)
            )

    def test_speculative_modes_stay_causal(self):
        """Verify and draft extend run draft tokens, which attend like decode."""
        backend = _backend(allow_bidirectional=True)
        layer = _layer(AttentionType.DECODER_BIDIRECTIONAL)

        for forward_batch in _SPECULATIVE:
            with self.subTest(forward_batch.forward_mode):
                self.assertTrue(
                    backend._extend_is_causal(
                        layer, forward_batch, two_sided_window=False
                    )
                )

    def test_other_attention_types_are_unchanged(self):
        backend = _backend(allow_bidirectional=True)

        for two_sided_window in (False, True):
            self.assertTrue(
                backend._extend_is_causal(
                    _layer(AttentionType.DECODER, sliding_window_size=511),
                    _EXTEND,
                    two_sided_window,
                )
            )
            self.assertFalse(
                backend._extend_is_causal(
                    _layer(AttentionType.ENCODER_ONLY), _EXTEND, two_sided_window
                )
            )
            self.assertFalse(
                backend._extend_is_causal(
                    _layer(AttentionType.DECODER, is_cross_attention=True),
                    _EXTEND,
                    two_sided_window,
                )
            )

    def test_gate_needs_the_whole_prompt_in_one_forward(self):
        self.assertTrue(_gate())
        self.assertTrue(_gate(graphs_disabled=False, breakable_prefill=True))
        self.assertFalse(_gate(graphs_disabled=False))
        self.assertFalse(_gate(chunked_prefill_size=4096))
        # A context-parallel shard reads keys only up to its own end.
        self.assertFalse(_gate(cp_enabled=True))


class TestTwoSidedWindowPlan(CustomTestCase):
    def test_mask_keeps_the_window_on_both_sides(self):
        """EmbeddingGemma's local layers see `window` keys before and after each
        query, as on FlashAttention's (window, window) window."""
        mask = flashinfer_backend._two_sided_window_mask([3, 6], 2, "cpu")

        self.assertTrue(torch.equal(mask[:9], torch.ones(9, dtype=torch.bool)))
        self.assertTrue(torch.equal(mask[9:], _two_sided_reference(6, 2)))
        # Token 0 of the second request sees tokens 0..2 and not 3..5.
        self.assertEqual(mask[9:15].tolist(), [True] * 3 + [False] * 3)

    def test_no_mask_when_every_request_fits_in_the_window(self):
        self.assertIsNone(flashinfer_backend._two_sided_window_mask([3, 2], 2, "cpu"))
        self.assertIsNone(flashinfer_backend._two_sided_window_mask([], 2, "cpu"))

    def _planner(self, *, allow_bidirectional=True, window=2):
        backend = _backend(allow_bidirectional=allow_bidirectional)
        backend.bidirectional_window_size = window
        backend.bidirectional_window_wrapper = None
        backend.dispatch_reason = WrapperDispatch.SLIDING_WINDOW
        backend.workspace_buffer = "workspace"
        backend.prefill_wrappers_ragged = [
            SimpleNamespace(name="window"),
            SimpleNamespace(name="full"),
        ]
        planned = []
        backend.indices_updater_prefill = SimpleNamespace(
            plan_ragged_with_mask=lambda w, lens, mask: planned.append((w, lens, mask))
        )
        return backend, planned

    @staticmethod
    def _batch(extend_lens, mode=ForwardMode.EXTEND):
        return SimpleNamespace(
            forward_mode=mode,
            extend_seq_lens_cpu=extend_lens,
            seq_lens=torch.tensor(extend_lens),
        )

    def test_long_requests_plan_the_masked_wrapper(self):
        backend, planned = self._planner()

        with mock.patch.object(
            flashinfer_backend,
            "BatchPrefillWithRaggedKVCacheWrapper",
            lambda *args, **kwargs: SimpleNamespace(args=args, kwargs=kwargs),
            create=True,
        ):
            wrapper = backend._plan_bidirectional_window(self._batch([3, 6]), True)
            again = backend._plan_bidirectional_window(self._batch([7]), True)

        # Created once on first use, as an fa2 wrapper on the shared workspace.
        self.assertIs(wrapper, backend.bidirectional_window_wrapper)
        self.assertIs(again, wrapper)
        self.assertEqual(wrapper.args, ("workspace", "NHD"))
        self.assertEqual(wrapper.kwargs, {"backend": "fa2"})
        # Planned with a mask on every use.
        [(planned_wrapper, lens, mask), (_, again_lens, _)] = planned
        self.assertIs(planned_wrapper, wrapper)
        self.assertEqual(lens, [3, 6])
        self.assertEqual(again_lens, [7])
        self.assertTrue(
            torch.equal(
                mask, flashinfer_backend._two_sided_window_mask([3, 6], 2, "cpu")
            )
        )

    def test_short_requests_reuse_the_full_attention_plan(self):
        """Inside the window both sides are every key, so the full layers'
        ragged plan serves and no mask is built."""
        backend, planned = self._planner()

        wrapper = backend._plan_bidirectional_window(self._batch([3, 2]), True)

        self.assertIs(wrapper, backend.prefill_wrappers_ragged[1])
        self.assertEqual(planned, [])

    def test_layers_stay_causal_without_a_plan(self):
        cases = {
            "paged extend": (self._planner(), self._batch([3, 6]), False),
            "gate off": (
                self._planner(allow_bidirectional=False),
                self._batch([3, 6]),
                True,
            ),
            "no such layers": (
                self._planner(window=None),
                self._batch([3, 6]),
                True,
            ),
        }
        for name, ((backend, planned), batch, use_ragged) in cases.items():
            with self.subTest(name):
                self.assertIsNone(backend._plan_bidirectional_window(batch, use_ragged))
                self.assertEqual(planned, [])
                self.assertIsNone(backend.bidirectional_window_wrapper)

        # A DLLM extend plans even with the generic gate off.
        backend, planned = self._planner(allow_bidirectional=False)
        batch = self._batch([3, 6], ForwardMode.DLLM_EXTEND)
        with mock.patch.object(
            flashinfer_backend,
            "BatchPrefillWithRaggedKVCacheWrapper",
            lambda *args, **kwargs: SimpleNamespace(),
            create=True,
        ):
            wrapper = backend._plan_bidirectional_window(batch, True)
        self.assertIs(wrapper, backend.bidirectional_window_wrapper)
        self.assertEqual(len(planned), 1)

    def test_window_comes_from_the_bidirectional_window_layers(self):
        def runner(*modules):
            return SimpleNamespace(model=SimpleNamespace(modules=lambda: modules))

        bidir = AttentionType.DECODER_BIDIRECTIONAL
        self.assertEqual(
            flashinfer_backend._bidirectional_window_size(
                runner(
                    _layer(bidir, sliding_window_size=511),
                    _layer(bidir),
                    _layer(AttentionType.DECODER, sliding_window_size=1023),
                    SimpleNamespace(),
                )
            ),
            511,
        )
        self.assertIsNone(
            flashinfer_backend._bidirectional_window_size(
                runner(
                    _layer(bidir),
                    _layer(AttentionType.DECODER, sliding_window_size=511),
                )
            )
        )
        self.assertIsNone(
            flashinfer_backend._bidirectional_window_size(SimpleNamespace())
        )
        with self.assertRaises(ValueError):
            flashinfer_backend._bidirectional_window_size(
                runner(
                    _layer(bidir, sliding_window_size=511),
                    _layer(bidir, sliding_window_size=255),
                )
            )


class TestTRTLLMBidirectionalWindow(CustomTestCase):
    @staticmethod
    def _backend(*, fits: bool):
        backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
        backend.allow_bidirectional_attention_in_extend = True
        backend.forward_metadata = trtllm_mha_backend.TRTLLMMHAMetadata(
            bidirectional_window_fits=fits
        )
        return backend

    def test_window_layer_is_bidirectional_when_every_request_fits(self):
        """TRT-LLM prefill ran EmbeddingGemma's local layers causally, so on a
        two-token prompt token 0 never saw token 1, inside the window."""
        layer = _layer(AttentionType.DECODER_BIDIRECTIONAL, sliding_window_size=511)

        # Every key is inside the window, so the kernel needs none.
        self.assertEqual(
            self._backend(fits=True)._extend_mask(layer, _EXTEND), (False, -1)
        )
        # The kernels have no right window; a longer request stays causal.
        self.assertEqual(
            self._backend(fits=False)._extend_mask(layer, _EXTEND), (True, 511)
        )

    def test_other_window_layers_keep_their_mask(self):
        backend = self._backend(fits=True)

        self.assertEqual(
            backend._extend_mask(
                _layer(AttentionType.DECODER, sliding_window_size=511), _EXTEND
            ),
            (True, 511),
        )
        self.assertEqual(
            backend._extend_mask(
                _layer(AttentionType.ENCODER_ONLY, sliding_window_size=127), _EXTEND
            ),
            (False, 127),
        )

    def test_a_request_fits_when_it_spans_window_plus_one_tokens(self):
        fits = trtllm_mha_backend._fits_window

        self.assertTrue(fits(prefix_lens=None, extend_lens=[3, 1], window=2))
        self.assertFalse(fits(prefix_lens=None, extend_lens=[1, 4], window=2))
        # A cached prefix lies left of every query, so it counts.
        self.assertTrue(fits(prefix_lens=[0, 1], extend_lens=[1, 2], window=2))
        self.assertFalse(fits(prefix_lens=[0, 2], extend_lens=[1, 2], window=2))


if __name__ == "__main__":
    unittest.main()
