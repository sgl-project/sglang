"""Speculative decode-graph variants (``DecodeGraphVariants``) - CPU only.

An algorithm whose verify width changes per step hands the decode runner a
``DecodeGraphVariants`` provider. The runner then captures one graph per
(batch size, variant), each at ``bs * variant.num_tokens_per_req`` tokens, and
replays only the graph captured for the step's variant. Without a provider
(every builtin) nothing changes.

The runner is built with ``__new__`` and only the attributes each method
reads, so no model, GPU or server is needed.
"""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import decode_cuda_graph_runner as mod
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.decode_graph_variants import (
    DecodeGraphRunnerInfo,
    DecodeGraphVariant,
    DecodeGraphVariants,
)
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import CustomSpecAlgo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

W4 = DecodeGraphVariant("w4", 4)
W2 = DecodeGraphVariant("w2", 2)
DECODE = DecodeGraphVariant("decode", 1, ForwardMode.DECODE)


class _Widths(DecodeGraphVariants):
    """Captures widths 4 and 2 for every bs; a step replays the width its
    spec input carries. Records every call in order."""

    def __init__(self, variant_backends=None, variants=(W4, W2)):
        self.calls = []
        self.variant_backends = variant_backends or {}
        self.variants = list(variants)
        self.num_replay_variant_calls = 0

    def capture_variants(self, bs):
        return self.variants

    def replay_variant(self, forward_batch):
        self.num_replay_variant_calls += 1
        if forward_batch.spec_info is None:
            return DECODE if DECODE in self.variants else None
        width = forward_batch.spec_info.num_tokens_per_req
        return {4: W4, 2: W2}.get(width)

    def begin_capture(self, variant, forward_batch, attn_backend):
        self.calls.append(("begin_capture", variant.label, forward_batch.forward_mode))
        if forward_batch.spec_info is not None:
            forward_batch.spec_info.num_tokens_per_req = variant.num_tokens_per_req
        return self.variant_backends.get(variant.label, attn_backend)

    def begin_replay(self, variant, forward_batch, attn_backend):
        self.calls.append(("begin_replay", variant.label))
        return self.variant_backends.get(variant.label, attn_backend)

    def end_metadata(self, variant, forward_batch):
        self.calls.append(("end_metadata", variant.label))


def _bare_runner(graph_variants=None):
    runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
    runner.graph_variants = graph_variants
    runner._captured_graph_variants = set()
    runner.captured_req_width = 4
    runner.capture_bs = [1, 2, 4]
    runner.compile_bs = []
    runner.max_bs = 4
    runner.pp_size = 1
    runner.ragged_verify_mode = False
    runner.record_nolora_graph = False
    runner.attention_graph_variants = None
    runner.disable_padding = False
    runner.require_mlp_tp_gather = False
    runner.require_attn_tp_gather = False
    runner.require_mlp_sync = False
    runner.is_encoder_decoder = False
    runner.enable_two_batch_overlap = False
    runner._metadata_glue = None
    runner.capture_forward_mode = ForwardMode.TARGET_VERIFY
    runner.seq_len_fill_value = 1
    runner.dllm_uses_input_embeds = False
    runner.dllm_input_preparation = None
    runner.uocr_graph_io = None
    runner.model_runner = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.NONE,
        is_draft_worker=False,
        device="cpu",
        gpu_id=0,
        model=None,
        lora_manager=None,
        canary_manager=None,
        capture_head_hooks=[],
        capture_tail_hooks=[],
        hisparse_coordinator=None,
    )
    runner.attn_backend = mock.MagicMock(name="runner_backend")
    runner.backend = mock.MagicMock(name="graph_backend")
    runner.deepep_adapter = mock.MagicMock()
    runner.tbo_plugin = mock.MagicMock()
    return runner


def _verify_batch(bs, width):
    return SimpleNamespace(
        batch_size=bs,
        input_ids=torch.zeros(bs * width, dtype=torch.int64),
        positions=torch.zeros(bs * width, dtype=torch.int64),
        spec_info=SimpleNamespace(num_tokens_per_req=width),
        replace_embeds=None,
        forward_mode=ForwardMode.TARGET_VERIFY,
        lora_ids=None,
        input_embeds=None,
        beam=None,
        needs_forward_metadata_init=lambda: True,
    )


INFO = DecodeGraphRunnerInfo(
    is_draft_worker=False,
    capture_forward_mode=ForwardMode.TARGET_VERIFY,
    max_tokens_per_req=4,
    device=torch.device("cpu"),
)


class TestDefaultIsNoVariants(CustomTestCase):
    def test_builtin_and_plugin_defaults_return_none(self):
        self.assertIsNone(SpeculativeAlgorithm.EAGLE.create_decode_graph_variants(INFO))
        plugin = CustomSpecAlgo(name="PLUGIN", factory=lambda server_args: None)
        self.assertIsNone(plugin.create_decode_graph_variants(INFO))

    def test_init_asks_the_algorithm_and_disables_metadata_glue(self):
        provider = _Widths()
        asked = []
        runner = _bare_runner()
        runner.model_runner.spec_algorithm = SimpleNamespace(
            create_decode_graph_variants=lambda info: asked.append(info) or provider
        )
        runner._metadata_glue = object()
        runner._init_graph_variants()
        self.assertIs(runner.graph_variants, provider)
        self.assertIsNone(runner._metadata_glue)
        # The provider learns the runner's role, mode, width and device only.
        self.assertEqual(asked, [INFO])

        plain = _bare_runner()
        glue = object()
        plain._metadata_glue = glue
        plain._init_graph_variants()
        self.assertIsNone(plain.graph_variants)
        self.assertIs(plain._metadata_glue, glue)

    def test_capture_without_provider_is_one_default_graph_per_bs(self):
        runner = _bare_runner()
        self.assertEqual(runner._capture_graph_variants(2), [None])

    def test_variants_need_a_runner_that_can_capture_them(self):
        """Compact ragged verify, pipeline parallelism and attention backends
        that keep per-batch-size capture state refuse variants at startup."""
        for label, change in (
            ("ragged", lambda r: setattr(r, "ragged_verify_mode", True)),
            ("pp", lambda r: setattr(r, "pp_size", 2)),
            (
                "backend",
                lambda r: setattr(
                    r.attn_backend, "supports_decode_graph_variants", False
                ),
            ),
        ):
            with self.subTest(label):
                runner = _bare_runner()
                runner.model_runner.spec_algorithm = SimpleNamespace(
                    create_decode_graph_variants=lambda info: _Widths()
                )
                change(runner)
                with self.assertRaises(ValueError):
                    runner._init_graph_variants()

    def test_backends_declare_whether_they_can_capture_variants(self):
        self.assertFalse(AttentionBackend.supports_decode_graph_variants)
        self.assertTrue(TritonAttnBackend.supports_decode_graph_variants)
        self.assertTrue(GDNAttnBackend.supports_decode_graph_variants)
        # A hybrid target needs both of its backends.
        hybrid = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
        for full, linear in ((True, True), (True, False), (False, True)):
            hybrid.full_attn_backend = SimpleNamespace(
                supports_decode_graph_variants=full
            )
            hybrid.linear_attn_backend = SimpleNamespace(
                supports_decode_graph_variants=linear
            )
            self.assertEqual(hybrid.supports_decode_graph_variants, full and linear)


class TestCaptureLoop(CustomTestCase):
    def _capture(self, runner):
        recorded = []

        @contextlib.contextmanager
        def prepare_capture_forward(model, enable_compile, num_tokens, tp_group):
            yield ("forward", num_tokens)

        runner.backend = SimpleNamespace(
            prepare_capture_forward=prepare_capture_forward
        )
        runner.capture_one_shape = lambda bs, forward, *args, **kwargs: recorded.append(
            (bs, forward[1], kwargs.get("spec_variant", "absent"))
        )
        with (
            mock.patch.object(mod, "get_available_gpu_memory", return_value=1.0),
            mock.patch.object(
                mod,
                "get_parallel",
                return_value=SimpleNamespace(tp_rank=1, tp_group=None),
            ),
        ):
            runner._capture_one_stream()
        return recorded

    def test_one_graph_per_bs_and_variant_at_the_variant_width(self):
        recorded = self._capture(_bare_runner(_Widths()))
        self.assertEqual(
            recorded,
            [
                (4, 16, W4),
                (4, 8, W2),
                (2, 8, W4),
                (2, 4, W2),
                (1, 4, W4),
                (1, 2, W2),
            ],
        )

    def test_without_provider_the_loop_is_unchanged(self):
        """One graph per batch size at the static width, and capture_one_shape
        is called as before (subclasses override it without the argument)."""
        recorded = self._capture(_bare_runner())
        self.assertEqual(
            recorded, [(4, 16, "absent"), (2, 8, "absent"), (1, 4, "absent")]
        )

    def test_a_variant_wider_than_the_buffers_is_rejected(self):
        runner = _bare_runner(_Widths())
        runner.captured_req_width = 3
        with self.assertRaises(ValueError):
            runner._capture_graph_variants(1)

    def test_a_decode_variant_carries_one_token_per_request(self):
        wide_decode = DecodeGraphVariant("decode", 2, ForwardMode.DECODE)
        runner = _bare_runner(_Widths(variants=[wide_decode]))
        with self.assertRaises(ValueError):
            runner._capture_graph_variants(1)
        runner = _bare_runner(_Widths(variants=[W4, DECODE]))
        self.assertEqual(runner._capture_graph_variants(1), [W4, DECODE])


@contextlib.contextmanager
def _capture_patches():
    with (
        mock.patch.object(
            mod,
            "get_exec",
            return_value=SimpleNamespace(graph=SimpleNamespace(debug_cuda_graph=False)),
        ),
        mock.patch.object(mod, "maybe_flashinfer_autotune_speculative_draft"),
        mock.patch.object(
            mod,
            "capture_with_flashinfer_replay",
            side_effect=lambda runner, capture, run_once, hook: capture(),
        ),
        mock.patch.object(
            mod, "forward_context", side_effect=lambda *a, **k: contextlib.nullcontext()
        ),
    ):
        yield


class TestCaptureOneShape(CustomTestCase):
    def test_variant_capture_uses_its_width_backend_and_key(self):
        variant_backend = mock.MagicMock(name="w2_backend")
        provider = _Widths({"w2": variant_backend})
        runner = _bare_runner(provider)
        fb = SimpleNamespace(
            spec_info=SimpleNamespace(num_tokens_per_req=4),
            lora_ids=None,
            forward_mode=ForwardMode.TARGET_VERIFY,
        )
        variant_backend.init_forward_metadata_out_graph.side_effect = lambda *a, **k: (
            provider.calls.append(("metadata", "w2"))
        )
        runner.capture_prepare = mock.MagicMock(
            return_value=(fb, runner.attn_backend, None)
        )
        with _capture_patches():
            runner.capture_one_shape(2, forward=None, spec_variant=W2)

        runner.capture_prepare.assert_called_once_with(2, num_tokens=4)
        self.assertEqual(fb.spec_info.num_tokens_per_req, 2)
        variant_backend.init_forward_metadata_out_graph.assert_called_once_with(
            fb, in_capture=True
        )
        runner.attn_backend.init_forward_metadata_out_graph.assert_not_called()
        self.assertEqual(
            provider.calls,
            [
                ("begin_capture", "w2", ForwardMode.TARGET_VERIFY),
                ("metadata", "w2"),
                ("end_metadata", "w2"),
            ],
        )
        shape_key = runner.backend.capture_one.call_args.args[0]
        self.assertEqual(shape_key, ShapeKey(size=2, spec_variant="w2"))
        self.assertEqual(runner._captured_graph_variants, {(2, "w2")})

    def test_without_a_variant_the_capture_is_unchanged(self):
        runner = _bare_runner()
        fb = SimpleNamespace(spec_info=None, lora_ids=None)
        runner.capture_prepare = mock.MagicMock(
            return_value=(fb, runner.attn_backend, None)
        )
        with _capture_patches():
            runner.capture_one_shape(2, forward=None)
        runner.capture_prepare.assert_called_once_with(2, num_tokens=8)
        self.assertEqual(runner.backend.capture_one.call_args.args[0], ShapeKey(size=2))
        self.assertEqual(runner._captured_graph_variants, set())

    def test_decode_variant_captures_in_decode_mode(self):
        provider = _Widths(variants=[W4, DECODE])
        runner = _bare_runner(provider)
        fb = SimpleNamespace(
            spec_info=None, lora_ids=None, forward_mode=ForwardMode.DECODE
        )
        runner.capture_prepare = mock.Mock(return_value=(fb, runner.attn_backend, None))
        with _capture_patches():
            runner.capture_one_shape(2, forward=None, spec_variant=DECODE)
        runner.capture_prepare.assert_called_once_with(
            2, num_tokens=2, forward_mode=ForwardMode.DECODE
        )
        self.assertEqual(
            provider.calls[0], ("begin_capture", "decode", ForwardMode.DECODE)
        )
        runner.attn_backend.init_forward_metadata_out_graph.assert_called_once_with(
            fb, in_capture=True
        )
        self.assertEqual(
            runner.backend.capture_one.call_args.args[0],
            ShapeKey(size=2, spec_variant="decode"),
        )


def _replay_ready(runner):
    """The attributes load_batch reads on its full (not pre-planned) path."""
    runner.buffers = SimpleNamespace(custom_mask=None, num_token_non_padded=None)
    runner.buffer_registry = mock.MagicMock()
    runner._validate_capture_hidden_mode = lambda fb: None
    runner._global_num_tokens_for_graph = lambda num_tokens: None
    return runner


class TestReplay(CustomTestCase):
    def test_can_run_only_captured_variants(self):
        runner = _bare_runner(_Widths())
        runner._captured_graph_variants = {(2, "w2"), (2, "w4")}
        self.assertTrue(runner.can_run_graph(_verify_batch(2, 2)))
        self.assertIs(runner._replay_spec_variant, W2)
        self.assertTrue(runner.can_run_graph(_verify_batch(2, 4)))
        self.assertIs(runner._replay_spec_variant, W4)
        # bs 1 pads to bucket 1, which has no captured variant.
        self.assertFalse(runner.can_run_graph(_verify_batch(1, 2)))
        # The provider has no variant for width 3: eager.
        self.assertFalse(runner.can_run_graph(_verify_batch(2, 3)))
        self.assertIsNone(runner._replay_spec_variant)
        # Token count must match the variant width.
        mismatched = _verify_batch(2, 2)
        mismatched.input_ids = torch.zeros(5, dtype=torch.int64)
        self.assertFalse(runner.can_run_graph(mismatched))

    def test_without_provider_a_narrow_width_runs_eager(self):
        runner = _bare_runner()
        self.assertFalse(runner.can_run_graph(_verify_batch(2, 2)))
        self.assertTrue(runner.can_run_graph(_verify_batch(2, 4)))
        self.assertIsNone(runner._replay_spec_variant)

    def test_load_batch_fills_and_plans_at_the_variant_width(self):
        variant_backend = mock.MagicMock(name="w2_backend")
        provider = _Widths({"w2": variant_backend})
        variant_backend.init_forward_metadata_out_graph.side_effect = lambda *a, **k: (
            provider.calls.append(("metadata", "w2"))
        )
        runner = _replay_ready(_bare_runner(provider))
        runner._captured_graph_variants = {(1, "w2")}
        fb = _verify_batch(1, 2)
        views = []

        def fake_view(**kwargs):
            views.append(kwargs)
            return SimpleNamespace(**kwargs)

        with mock.patch.object(mod, "build_replay_fb_view", side_effect=fake_view):
            self.assertTrue(runner.can_run_graph(fb))
            runner.load_batch(fb)

        # load_batch replays the variant can_run_graph resolved.
        self.assertEqual(provider.num_replay_variant_calls, 1)

        fill = runner.buffer_registry.fill_from.call_args.kwargs
        self.assertEqual((fill["raw_num_tokens"], fill["padded_num_tokens"]), (2, 2))
        self.assertEqual(views[0]["num_tokens"], 2)
        self.assertEqual(views[0]["capture_forward_mode"], ForwardMode.TARGET_VERIFY)
        variant_backend.init_forward_metadata_out_graph.assert_called_once()
        runner.attn_backend.init_forward_metadata_out_graph.assert_not_called()
        self.assertEqual(
            provider.calls,
            [("begin_replay", "w2"), ("metadata", "w2"), ("end_metadata", "w2")],
        )
        self.assertEqual(runner._replay_graph_key, ShapeKey(size=1, spec_variant="w2"))
        self.assertEqual(runner.raw_num_token, 2)

    def test_decode_variant_replays_in_decode_mode_only(self):
        provider = _Widths(variants=[W4, DECODE])
        runner = _replay_ready(_bare_runner(provider))
        runner._captured_graph_variants = {(1, "decode"), (1, "w4")}
        fb = _verify_batch(1, 1)
        fb.forward_mode = ForwardMode.DECODE
        fb.spec_info = None
        views = []
        with mock.patch.object(
            mod,
            "build_replay_fb_view",
            side_effect=lambda **kw: views.append(kw) or SimpleNamespace(**kw),
        ):
            self.assertTrue(runner.can_run_graph(fb))
            runner.load_batch(fb)
        self.assertEqual(views[0]["capture_forward_mode"], ForwardMode.DECODE)
        self.assertEqual(
            runner._replay_graph_key, ShapeKey(size=1, spec_variant="decode")
        )
        # The same batch as a target verify is not the decode variant's.
        fb.forward_mode = ForwardMode.TARGET_VERIFY
        self.assertFalse(runner.can_run_graph(fb))


if __name__ == "__main__":
    unittest.main()
