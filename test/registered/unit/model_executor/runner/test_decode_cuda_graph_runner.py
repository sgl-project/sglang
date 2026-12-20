"""Unit tests for ``DecodeCudaGraphRunner`` capture-phase profiling — CPU-only.

Two capture-trace modes plus their precedence:

  * **Original single-trace** (``SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE``):
    ``create_cuda_capture_profile`` builds an *unscheduled* profiler
    (``record_shapes`` only, no schedule / no ``on_trace_ready``); the combined
    trace is exported in ``finish_cuda_capture_profile`` via
    ``export_cuda_graph_capture_trace``.
  * **Per-batch-size traces** (``SGLANG_GRAPH_BATCH_CAPTURE``): a *scheduled*
    profiler (``wait=2, warmup=0, active=1, repeat=0``) with the trace-export
    knobs (record_shapes / with_stack / with_flops / profile_memory) and an
    ``on_trace_ready`` hook that writes one trace per captured shape to
    ``<SGLANG_TORCH_PROFILER_DIR>/graph_capture_profile/`` named
    ``{runner_name}_{tag}_rank{rank}.json.gz``, where ``tag`` comes from
    ``_set_profile_trace_tag`` (bs plus whichever variants are active).
  * **Precedence**: when both env vars are set, the original single-trace path
    wins (no per-bs schedule / dir / bookkeeping).

The profiler / CUDA-memory APIs are mocked; the directory + naming + schedule
logic is pure-Python and runs on CPU. The method is invoked unbound against a
lightweight stand-in (with the real precedence helper bound) so no model or
server is constructed.
"""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.model_executor.runner import decode_cuda_graph_runner as mod
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner_backend import capture_profile as profile_mod
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_CAPTURE_TRACE = "SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE"
_BATCH_CAPTURE = "SGLANG_GRAPH_BATCH_CAPTURE"


def _make_fake_self(capture_bs):
    """Stand-in ``self`` with the real precedence helper bound so the env-var
    gating in ``create_cuda_capture_profile`` applies."""
    fake_self = SimpleNamespace(capture_bs=list(capture_bs))
    fake_self._graph_batch_capture_active = (
        DecodeCudaGraphRunner._graph_batch_capture_active.__get__(fake_self)
    )
    # _profiler is the gate _set_profile_trace_tag checks.
    fake_self._profiler = mock.Mock()
    fake_self._set_profile_trace_tag = (
        DecodeCudaGraphRunner._set_profile_trace_tag.__get__(fake_self)
    )
    fake_self._profile_runner_name = DecodeCudaGraphRunner._profile_runner_name.__get__(
        fake_self
    )
    fake_self._capture_profile_options = (
        DecodeCudaGraphRunner._capture_profile_options.__get__(fake_self)
    )
    return fake_self


def _make_runner(cls, *, is_draft_worker):
    """Uninitialized runner of ``cls`` with only the model_runner flag the
    trace-naming helper reads."""
    runner = cls.__new__(cls)
    runner.model_runner = SimpleNamespace(is_draft_worker=is_draft_worker)
    return runner


class TestOnTraceReadyNaming(CustomTestCase):
    @staticmethod
    def _build_on_trace_ready(*, capture_bs, rank, tmp, runner_name=None):
        fake_self = _make_fake_self(capture_bs)
        if runner_name is not None:
            fake_self._profile_runner_name = lambda: runner_name
        with (
            mock.patch.dict(
                os.environ,
                {"SGLANG_TORCH_PROFILER_DIR": tmp, _BATCH_CAPTURE: "1"},
                clear=False,
            ),
            mock.patch.object(
                profile_mod, "get_parallel", return_value=SimpleNamespace(tp_rank=rank)
            ),
            mock.patch.object(profile_mod, "profile") as mock_profile,
            mock.patch("torch.profiler.schedule"),
            mock.patch("torch.cuda.memory._record_memory_history"),
        ):
            os.environ.pop(_CAPTURE_TRACE, None)
            profile_mod.create_cuda_capture_profile(
                fake_self._capture_profile_options()
            )
        on_trace_ready = mock_profile.call_args.kwargs["on_trace_ready"]
        return fake_self, on_trace_ready

    @staticmethod
    def _flush(on_trace_ready, exported):
        prof = mock.Mock()
        prof.export_chrome_trace.side_effect = exported.append
        on_trace_ready(prof)

    def test_dual_attention_variants_name_both_traces(self):
        """DSA models capture dense + sparse per bs, so two flushes per bs."""
        with tempfile.TemporaryDirectory() as tmp:
            fake_self, on_trace_ready = self._build_on_trace_ready(
                capture_bs=[1, 2], rank=0, tmp=tmp
            )
            trace_dir = os.path.join(tmp, "graph_capture_profile")
            runner = type(fake_self).__name__

            exported = []
            for bs in (2, 1):
                for attention_variant in ("dense", "sparse"):
                    fake_self._set_profile_trace_tag(bs, None, attention_variant)
                    self._flush(on_trace_ready, exported)

            self.assertEqual(
                exported,
                [
                    os.path.join(trace_dir, f"{runner}_bs_2_dense_rank0.json.gz"),
                    os.path.join(trace_dir, f"{runner}_bs_2_sparse_rank0.json.gz"),
                    os.path.join(trace_dir, f"{runner}_bs_1_dense_rank0.json.gz"),
                    os.path.join(trace_dir, f"{runner}_bs_1_sparse_rank0.json.gz"),
                ],
            )
            self.assertEqual(len(set(exported)), len(exported))


class TestProfileRunnerName(CustomTestCase):
    """DSPARK / DFLASH drafts capture with the base class at the target's
    shapes, so their traces must not share the target's runner name."""

    def test_target_and_draft_traces_do_not_collide(self):
        with tempfile.TemporaryDirectory() as tmp:
            exported = []
            for is_draft_worker in (False, True):
                name = _make_runner(
                    DecodeCudaGraphRunner, is_draft_worker=is_draft_worker
                )._profile_runner_name()
                fake_self, on_trace_ready = (
                    TestOnTraceReadyNaming._build_on_trace_ready(
                        capture_bs=[1, 2], rank=0, tmp=tmp, runner_name=name
                    )
                )
                for bs in (2, 1):
                    fake_self._set_profile_trace_tag(bs, None, None)
                    TestOnTraceReadyNaming._flush(on_trace_ready, exported)
            self.assertEqual(len(exported), 4)
            self.assertEqual(len(set(exported)), len(exported))


class TestAttentionVariantSizes(CustomTestCase):
    """Variants captured only at some batch sizes, such as a megakernel's where its
    step runs, are captured and replayed by label there and once elsewhere."""

    def test_each_label_is_captured_and_replayed_only_at_its_batch_sizes(self):
        import contextlib

        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_capture_attention_variant,
        )

        variants = SimpleNamespace(
            capture_labels=("short", "long"),
            select=lambda fb: (
                "long" if fb.attention_kv_len_lower_bound >= 8 else "short"
            ),
        )
        both = [("short", "short"), ("long", "long")]
        for sizes, captures, replays in (
            # the megakernel runs bs 1 only: one graph at bs 4 and 2, both labels at 1
            (
                frozenset({1}),
                {4: [(None, None)], 2: [(None, None)], 1: both},
                {1: "long", 2: None},
            ),
            # unrestricted (the DSA and candidate variants): every label everywhere
            (None, {4: both, 2: both, 1: both}, {1: "long", 2: "long"}),
        ):
            with self.subTest(sizes=sizes):
                runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
                runner.capture_bs, runner.compile_bs = [1, 2, 4], []
                runner.captured_req_width, runner.record_nolora_graph = 7, False
                runner.model_runner = SimpleNamespace(
                    model=None, device="cpu", gpu_id=0
                )
                runner.attention_graph_variants = variants
                runner.attention_variant_sizes = sizes
                captured = {}

                def capture_one_shape(bs, forward, lora, label):
                    # the label a capture runs under, and what the model reads
                    seen = (label, get_capture_attention_variant())
                    captured.setdefault(bs, []).append(seen)

                runner.capture_one_shape = capture_one_shape
                runner.backend = SimpleNamespace(
                    prepare_capture_forward=lambda *a, **k: contextlib.nullcontext()
                )
                with (
                    mock.patch.object(
                        mod,
                        "get_parallel",
                        return_value=SimpleNamespace(tp_rank=1, tp_group=None),
                    ),
                    mock.patch.object(mod, "get_available_gpu_memory", return_value=0),
                ):
                    runner._capture_one_stream()
                self.assertEqual(captured, captures)
                self.assertIsNone(get_capture_attention_variant())
                long_batch = SimpleNamespace(attention_kv_len_lower_bound=8)
                for bs, label in replays.items():
                    replayed = runner._resolve_attention_variant(long_batch, bs)
                    self.assertEqual(replayed, label, bs)


class TestRaggedVerifyLayoutPerTier(CustomTestCase):
    """Every graph variant of a token tier must replay the staged live layout."""

    def test_replay_stages_layout_of_every_variant(self):
        import torch

        from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

        runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
        runner.ragged_verify_mode = True
        runner.max_bs = 8
        runner.captured_req_width = 6
        runner.capture_num_tokens = [6, 12, 24, 48]
        runner.device = "cpu"
        runner._captured_ragged_layouts = {}
        with mock.patch.dict(
            os.environ, {"SGLANG_TEST_RAGGED_VERIFY_FORCE_UNIFORM_CAPTURE": "0"}
        ):
            captured = {
                variant: runner._capture_ragged_verify_layout(24)
                for variant in ("candidate_unfiltered", "candidate_filtered")
            }

        live = RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=torch.tensor([6, 1, 6, 3, 6], dtype=torch.int32),
            graph_num_tokens=24,
        )
        expected = live.padded_to_bucket(padded_bs=8, cap=6)
        runner._stage_ragged_verify_layout(live, 24)
        for variant, layout in captured.items():
            with self.subTest(variant=variant):
                torch.testing.assert_close(
                    layout.qo_indptr_device, expected.qo_indptr_device
                )
                torch.testing.assert_close(layout.verify_lens, expected.verify_lens)


class TestPrePlannedReplayRestage(CustomTestCase):
    """A pre-planned replay may skip copying input_ids and positions again only when
    the full load copied the same tensors, unwritten since, on the same stream."""

    def _runner(self, stream):
        import torch

        runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
        runner.dllm_uses_input_embeds = False
        runner.dllm_input_preparation = None
        runner.ragged_verify_mode = False
        runner.deepep_adapter = SimpleNamespace(replay=lambda: None)
        runner.bs, runner.captured_req_width, runner.raw_num_token = 2, 2, 4
        runner.raw_bs, runner.require_mlp_tp_gather = 2, False
        runner.buffers = SimpleNamespace(
            input_ids=torch.zeros(4, dtype=torch.int64),
            positions=torch.zeros(4, dtype=torch.int64),
            pp_proxy_tensors=None,
        )
        runner.model_runner = SimpleNamespace(
            spec_algorithm=SimpleNamespace(
                is_dflash_family=lambda: False, uses_block_verify=lambda: False
            ),
            is_draft_worker=False,
        )
        runner.device_module = SimpleNamespace(current_stream=lambda: stream[0])
        runner._capture_graph_size = lambda **_: 2
        runner._set_dp_real_num_tokens = lambda _: None
        runner._resolve_lora_variant = lambda _: None
        runner._resolve_attention_variant = lambda *_: None
        runner._make_graph_key = lambda *key: key
        # SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS on
        runner._restage_skip, runner._staged_inputs = True, None
        return runner

    def test_replay_copies_unless_the_full_load_staged_the_same_inputs(self):
        import torch

        changes = {
            "nothing": lambda fb, stream: None,
            "input_ids written": lambda fb, stream: fb.input_ids.add_(1),
            "input_ids replaced": lambda fb, stream: setattr(
                fb, "input_ids", fb.input_ids + 1
            ),
            "positions written": lambda fb, stream: fb.positions.add_(1),
            "positions replaced": lambda fb, stream: setattr(
                fb, "positions", fb.positions + 1
            ),
            "another stream": lambda fb, stream: stream.__setitem__(0, "plan"),
        }
        for name, change in changes.items():
            with self.subTest(change=name):
                stream = ["forward"]
                runner = self._runner(stream)
                fb = SimpleNamespace(
                    needs_forward_metadata_init=lambda: False,
                    input_ids=torch.tensor([5, 6, 7, 8]),
                    positions=torch.tensor([20, 21, 22, 23]),
                    input_embeds=None,
                )
                # what the full load_batch leaves behind
                runner._staged_inputs = runner._staged_signature(fb)
                change(fb, stream)
                for load in range(2):
                    runner.buffers.input_ids.fill_(-1)
                    runner.buffers.positions.fill_(-1)
                    runner.load_batch(fb)
                    skipped = name == "nothing" and load == 0
                    for buf, src in (
                        (runner.buffers.input_ids, fb.input_ids),
                        (runner.buffers.positions, fb.positions),
                    ):
                        want = [-1] * 4 if skipped else src.tolist()
                        self.assertEqual(buf.tolist(), want, (name, load))

    def test_inference_tensors_are_always_copied(self):
        """SGLANG_ENABLE_TORCH_INFERENCE_MODE: inference tensors keep no version, so
        a write since the full load cannot be ruled out."""
        import torch

        runner = self._runner(["forward"])
        with torch.inference_mode():
            fb = SimpleNamespace(
                needs_forward_metadata_init=lambda: False,
                input_ids=torch.tensor([5, 6, 7, 8]),
                positions=torch.tensor([20, 21, 22, 23]),
                input_embeds=None,
            )
            runner._staged_inputs = runner._staged_signature(fb)
            runner.buffers.input_ids.fill_(-1)
            runner.buffers.positions.fill_(-1)
            runner.load_batch(fb)
        self.assertEqual(runner.buffers.input_ids.tolist(), [5, 6, 7, 8])
        self.assertEqual(runner.buffers.positions.tolist(), [20, 21, 22, 23])


class TestSkipPrefilledInputs(CustomTestCase):
    """SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS: a pre-planned verify replay skips
    re-copying input_ids / positions only when they are the very tensors the plan-time
    load copied; any other source, even with equal values, is copied."""

    def _runner(self):
        r = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
        r.buffers = SimpleNamespace(
            input_ids=torch.full((8,), -1, dtype=torch.int64),
            positions=torch.full((8,), -1, dtype=torch.int64),
        )
        r.raw_num_token = 3
        r._prefilled_inputs = None
        r.num_prefilled_input_skips = 0
        return r

    def _batch(self):
        return SimpleNamespace(
            input_ids=torch.arange(10, 13), positions=torch.arange(3) + 100
        )

    def _copied(self, r):
        return r.buffers.input_ids[:3].tolist(), r.buffers.positions[:3].tolist()

    def test_copies_without_a_plan_time_fill(self):
        r = self._runner()
        r._copy_replay_inputs(self._batch())
        self.assertEqual(self._copied(r), ([10, 11, 12], [100, 101, 102]))

    def test_skips_only_the_plan_time_tensors_and_only_once(self):
        r, fb = self._runner(), self._batch()
        r._prefilled_inputs = (fb.input_ids, fb.positions)
        r._copy_replay_inputs(fb)
        # Untouched: the plan-time load owns these rows.
        self.assertEqual(self._copied(r), ([-1] * 3, [-1] * 3))
        # The record is consumed: the next replay copies again.
        r._copy_replay_inputs(fb)
        self.assertEqual(self._copied(r), ([10, 11, 12], [100, 101, 102]))

    def test_equal_values_from_other_tensors_are_copied(self):
        r, other = self._runner(), self._batch()
        r._prefilled_inputs = (other.input_ids, other.positions)
        r._copy_replay_inputs(self._batch())
        self.assertEqual(self._copied(r), ([10, 11, 12], [100, 101, 102]))


class TestSubclassSeams(CustomTestCase):
    """The capture and replay steps a subclass overrides keep the stock work in the
    base runner."""

    def _runner(self, **attrs):
        r = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
        r.__dict__.update(attrs)
        return r

    def test_the_base_runner_keeps_no_private_or_staged_slots(self):
        r = self._runner()
        self.assertEqual(r._private_input_slots(), frozenset())
        staged = r._take_staged_inputs(
            SimpleNamespace(), raw_bs=2, bs=4, is_ragged=False, glue_key=("k",)
        )
        self.assertEqual(staged, frozenset())

    def test_capture_metadata_and_tail_hooks(self):
        calls = []
        backend = SimpleNamespace(
            init_forward_metadata_out_graph=lambda fb, in_capture: calls.append(
                ("metadata", fb, in_capture)
            )
        )
        r = self._runner(
            model_runner=SimpleNamespace(
                capture_tail_hooks=[lambda *args: calls.append(("tail", *args))]
            )
        )
        r._init_capture_attn_metadata(backend, "fb")
        r._run_capture_tail_hooks("out", "fb", 6)
        self.assertEqual(calls, [("metadata", "fb", True), ("tail", r, "out", "fb", 6)])


class TestInstalledRunnerClass(CustomTestCase):
    def test_an_installed_runner_class_wins(self):
        from sglang.srt.model_executor.model_runner import ModelRunner

        class Installed(DecodeCudaGraphRunner):
            pass

        runner = SimpleNamespace(
            decode_graph_runner_cls=None,
            spec_algorithm=SimpleNamespace(is_uno=lambda: False),
        )
        with mock.patch(
            "sglang.srt.beam_search.beam_decode_cuda_graph_runner."
            "BeamDecodeCudaGraphRunner.enabled",
            return_value=False,
        ):
            self.assertIs(
                ModelRunner._decode_cuda_graph_runner_cls(runner),
                DecodeCudaGraphRunner,
            )
        runner.decode_graph_runner_cls = Installed
        self.assertIs(ModelRunner._decode_cuda_graph_runner_cls(runner), Installed)


class TestMetadataGluePrecapture(CustomTestCase):
    def test_warmup_runs_without_the_moved_early_variant_helper(self):
        runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
        mode = mod.ForwardMode.TARGET_VERIFY
        glue = mock.Mock(spec=mod.MetadataGlueGraph, disabled=False, NUM_WARMUP=2)
        glue.is_captured.return_value = False
        fields = dict(
            _metadata_glue=glue,
            enable_two_batch_overlap=False,
            model_runner=SimpleNamespace(lora_manager=None),
            ragged_verify_mode=False,
            buffers=object(),
            seq_len_fill_value=1,
            capture_forward_mode=mode,
            is_encoder_decoder=False,
            _verify_checkpoint_ids=None,
            _global_num_tokens_for_graph=mock.Mock(return_value=None),
            _glue_draft_inputs=mock.Mock(),
            device_module=mock.Mock(),
        )
        for name, value in fields.items():
            setattr(runner, name, value)
        backend = object()
        fb_view = SimpleNamespace(mamba_track_indices=None)
        with mock.patch.object(mod, "build_replay_fb_view", return_value=fb_view):
            runner._precapture_metadata_glue(
                attn_backend=backend,
                forward_batch=SimpleNamespace(forward_mode=mode),
                bs=2,
                num_tokens=4,
                attention_variant=None,
            )
        key = (2, str(mode), str(mode))
        self.assertEqual(
            glue.run.call_args_list, [mock.call(backend, fb_view, key)] * 3
        )
        runner._glue_draft_inputs.assert_called_once_with(fb_view, 4)
        self.assertEqual(runner.device_module.synchronize.call_count, 2)


class TestCapturePadsRows(CustomTestCase):
    """A graph captured without the padded-row count routes every row, so the
    predicate must hold for each bucket the replay rounding can pad."""

    @staticmethod
    def _runner(capture_bs, **layout):
        runner = SimpleNamespace(
            capture_bs=capture_bs,
            ragged_verify_mode=False,
            require_mlp_sync=False,
            enable_two_batch_overlap=False,
        )
        for name, value in layout.items():
            setattr(runner, name, value)
        runner._capture_pads_rows = DecodeCudaGraphRunner._capture_pads_rows.__get__(
            runner
        )
        return runner

    @classmethod
    def _pads(cls, capture_bs, bs, *, gfx942=True, moe_shard=False, **layout):
        # Deliberate single-accessor stub: the MoE layout accessor is pinned so
        # that only the predicate is under test.
        with (
            override_platform(is_gfx942=gfx942),
            mock.patch.object(
                mod, "is_moe_input_scattered_across_dp_ranks", return_value=moe_shard
            ),
        ):
            return cls._runner(capture_bs, **layout)._capture_pads_rows(bs)

    @classmethod
    def _captured_count(cls, capture_bs, bs, *, expert_parallel=True, gfx942=True):
        """What the graph of bucket ``bs`` is captured with: "count" or None."""
        count_buffer = torch.zeros(1, dtype=torch.int32)
        # Deliberate single-accessor stubs, as in _pads; enable_num_token_non_padded
        # stands for "expert parallelism (or another consumer of the count) is on".
        with (
            override_platform(is_gfx942=gfx942),
            mock.patch.object(
                mod, "is_moe_input_scattered_across_dp_ranks", return_value=False
            ),
            mock.patch.object(
                mod, "enable_num_token_non_padded", return_value=expert_parallel
            ),
        ):
            captured = DecodeCudaGraphRunner._capture_num_token_non_padded(
                cls._runner(capture_bs), bs=bs, count_buffer=count_buffer
            )
        return "count" if captured is count_buffer else captured

    def test_agrees_with_replay_bucket_rounding(self):
        for capture_bs in ([1, 2, 3, 4, 6, 8, 12], [2, 4], [1], [3]):
            for bs in capture_bs:
                padded_replay = any(
                    DecodeCudaGraphRunner._pad_to_bucket(raw_bs, capture_bs) == bs
                    for raw_bs in range(1, bs)
                )
                self.assertEqual(
                    self._pads(capture_bs, bs), padded_replay, f"{capture_bs=} {bs=}"
                )

    def test_layouts_sized_per_step_keep_the_count(self):
        for layout in (
            "ragged_verify_mode",
            "require_mlp_sync",
            "enable_two_batch_overlap",
        ):
            self.assertTrue(self._pads([1, 2], 2, **{layout: True}), layout)
        self.assertTrue(self._pads([1, 2], 2, moe_shard=True))

    def test_other_targets_keep_the_count_for_every_bucket(self):
        for capture_bs in ([1, 2, 3, 4, 6, 8, 12], [2, 4], [1]):
            for bs in capture_bs:
                self.assertTrue(
                    self._pads(capture_bs, bs, gfx942=False), f"{capture_bs=} {bs=}"
                )

    def test_capture_hands_the_count_only_to_buckets_a_replay_can_pad(self):
        capture_bs = [1, 2, 4]  # 4 is padded by a replay of 3 rows; 1 and 2 never are
        self.assertEqual(self._captured_count(capture_bs, 4), "count")
        for bs in (1, 2):
            self.assertIsNone(self._captured_count(capture_bs, bs), f"{bs=}")
        for bs in capture_bs:
            # No consumer of the count: no graph gets it, padded bucket or not.
            for gfx942 in (True, False):
                self.assertIsNone(
                    self._captured_count(
                        capture_bs, bs, expert_parallel=False, gfx942=gfx942
                    ),
                    f"{bs=} {gfx942=}",
                )
            # Off gfx942 every bucket keeps it, as before this predicate existed.
            self.assertEqual(
                self._captured_count(capture_bs, bs, gfx942=False), "count", f"{bs=}"
            )

    @classmethod
    def _prepared_count(cls, capture_bs, bs):
        """What ``capture_prepare`` puts on the batch of bucket ``bs``."""
        count_buffer = torch.zeros(1, dtype=torch.int32)
        # Deliberate stand-in: the fields capture_prepare only forwards are mocks;
        # the ones the count depends on, and the method deciding it, are real.
        runner = mock.MagicMock(
            **vars(cls._runner(capture_bs)),
            require_mlp_tp_gather=False,
            captured_req_width=6,
            pp_size=1,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )
        runner.buffers.num_token_non_padded = count_buffer
        runner.buffers.ngram_embedding_info = None
        runner.model_runner.attn_tp_sequence_sharded.return_value = False
        runner.model_runner.lora_manager = None
        runner.model_runner.hisparse_coordinator = None
        runner._global_num_tokens_for_graph.return_value = None
        runner.get_spec_info.return_value = None
        runner._capture_num_token_non_padded = (
            DecodeCudaGraphRunner._capture_num_token_non_padded.__get__(runner)
        )
        with (
            override_platform(is_gfx942=True),
            mock.patch.object(
                mod, "is_moe_input_scattered_across_dp_ranks", return_value=False
            ),
            mock.patch.object(mod, "enable_num_token_non_padded", return_value=True),
        ):
            forward_batch, _, _ = DecodeCudaGraphRunner.capture_prepare(runner, bs)
        captured = forward_batch.num_token_non_padded
        return "count" if captured is count_buffer else captured

    def test_capture_prepare_decides_per_bucket(self):
        capture_bs = [1, 2, 4]  # as above: only 4 can be padded by a replay
        self.assertEqual(self._prepared_count(capture_bs, 4), "count")
        self.assertIsNone(self._prepared_count(capture_bs, 2))


if __name__ == "__main__":
    unittest.main()
