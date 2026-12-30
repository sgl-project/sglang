"""CPU checks of the megakernel install, dispatch and capture check."""

import functools
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from msgspec.structs import replace

from sglang.kernels.plugin_kernels.megakernel import spec as registry
from sglang.srt.kernel_plugins import model_forward
from sglang.srt.kernel_plugins.nvidia import (
    binding,
    dspark_runtime_binding,
    kimi_k31_dflash_binding,
)
from sglang.srt.kernel_plugins.nvidia.binding import MegakernelBinding
from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    capture_prefill_graph,
)
from sglang.srt.runtime_context import SpawnRanks, get_parallel, publish, reset_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fakes  # noqa: E402
from _fakes import (  # noqa: E402
    ANY_TP,
    ARCH,
    DRAFT,
    ISA,
    SPEC,
    FakeDFlashRuntime,
    FakeDSparkRuntime,
    Lm,
    batch,
    server_args,
    use_cuda_binding,
)

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")


class OtherBinding:
    def __init__(self, *, model, role="target"):
        self.model = model


def install(
    *,
    archs=(ARCH,),
    gathered=None,
    tokens=2,
    hooks=None,
    is_draft=False,
):
    """install_megakernel on an Lm as rank 0 of the published server; gathered maps
    a gathered value to what the other ranks report, default the same as this rank."""
    lm, hooks = Lm(), [] if hooks is None else hooks
    gpu = SimpleNamespace(multi_processor_count=160)
    with (
        patch.object(binding, "get_device_target", return_value=ISA),
        patch.object(binding, "deadline_s", return_value=30.0),
        patch.object(
            binding,
            "_gather_tp",
            side_effect=gathered or (lambda x, group=None: [x]),
        ),
        patch.object(binding, "_tokens_per_request", return_value=tokens),
        patch.object(binding, "_decode_graphs_enabled", return_value=True),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(torch.cuda, "get_device_properties", return_value=gpu),
        patch.object(torch.cuda, "mem_get_info", return_value=(0, 0)),
    ):
        binding.install_megakernel(
            model=lm,
            hf_config=SimpleNamespace(architectures=list(archs)),
            capture_tail_hooks=hooks,
            is_draft=is_draft,
        )
    return lm


class TestMegakernelRuntime(CustomTestCase):
    def setUp(self):
        use_cuda_binding(self)
        registry_patch = patch.dict(registry._REGISTRY, clear=True)
        registry_patch.start()
        self.addCleanup(registry_patch.stop)
        registry.register(architecture=ARCH, path="_fakes:SPEC")
        publish(server_args(enable_megakernel=True), role="test")
        self.addCleanup(reset_context)
        # forward_view and finish_step read the attention backend, which tests lack
        view_patch = patch.object(
            MegakernelBinding, "forward_view", return_value="view"
        )
        view_patch.start()
        self.addCleanup(view_patch.stop)
        finish_patch = patch.object(MegakernelBinding, "finish_step")
        finish_patch.start()
        self.addCleanup(finish_patch.stop)

    def _install_spec(self, spec, **kw):
        with patch.object(
            binding, "find_spec_with_path", return_value=(spec, "_fakes:SPEC", "")
        ):
            return install(**kw)

    def test_covered_steps_run_the_megakernel_and_others_the_forward(self):
        lm = install(tokens=1)
        built = binding.built_megakernel(lm)
        with patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ):
            self.assertEqual(lm(batch(4).input_ids, None, batch(4)), "megakernel")
            self.assertEqual(lm(batch(6).input_ids, None, batch(6)), "standard")
        # only a covered step runs the megakernel, with the running forward's view
        self.assertEqual((built.steps, built.views), ([4], ["view"]))

    def test_a_target_without_a_usable_spec_is_refused_and_a_draft_keeps_its_forward(
        self,
    ):
        # the flag must not silently run the model's own forward
        with self.assertRaisesRegex(ValueError, "in the model workers"):
            install(archs=["TargetWithoutSpec"])
        tp8 = replace(SPEC, requires=replace(SPEC.requires, tp_sizes=frozenset({8})))
        with self.assertRaisesRegex(ValueError, "tp_size 4"):
            self._install_spec(tp8)
        # an empty field accepts any value
        self.assertIsNotNone(binding.built_megakernel(self._install_spec(ANY_TP)))
        with self.assertLogs(binding.logger, "INFO") as logs:
            lm = install(archs=["DraftWithoutSpec"], is_draft=True)
        self.assertNotIn("forward", lm.__dict__)
        self.assertIn("keeps its own forward", "".join(logs.output))
        registry.register(architecture="Draft", path="_fakes:DRAFT")
        # a draft spec offers only its draft sampler
        lm = install(archs=["Draft"], is_draft=True)
        self.assertNotIn("forward", lm.__dict__)
        self.assertIs(binding.megakernel_draft_sampler(lm), print)

    def test_a_draft_spec_this_server_does_not_meet_declines_on_every_rank(self):
        """A draft spec is checked only at install, after the target's megakernel is
        built; an unmet requirement or too few SMs for its grids must leave the draft
        on its own forward, not refuse the server."""
        registry.register(architecture="Draft", path="_fakes:DRAFT")
        unmet = {
            "tp_size 4 is not one of [8]": {"tp_sizes": frozenset({8})},
            "config.num_hidden_layers None is not 3": {
                "hf_config": {"num_hidden_layers": 3}
            },
            # the fake GPU has 160 SMs
            "160 SMs, the persistent grids need 161": {"resident_blocks": 161},
        }
        for reason, requires in unmet.items():
            spec = replace(DRAFT, requires=replace(DRAFT.requires, **requires))
            with (
                get_parallel().override(tp_rank=0),
                self.assertLogs(binding.logger, "INFO") as logs,
            ):
                lm = self._install_spec(spec, archs=["Draft"], is_draft=True)
            self.assertIsNone(binding.built_megakernel(lm))
            self.assertNotIn("forward", lm.__dict__)
            self.assertRegex(
                "".join(logs.output),
                rf"fake does not serve this setup \([^;]*{re.escape(reason)}\); the draft keeps "
                "its own forward",
            )

        def unmet_on_rank_1(value, group=None):
            return (
                [value, ["rank-1 reason"]] if isinstance(value, list) else [value] * 2
            )

        # a reason on any rank declines every rank; only TP rank 0 logs it
        with (
            get_parallel().override(tp_rank=1),
            self.assertNoLogs(binding.logger, "INFO"),
        ):
            lm = self._install_spec(
                DRAFT, archs=["Draft"], is_draft=True, gathered=unmet_on_rank_1
            )
        self.assertIsNone(binding.built_megakernel(lm))
        # the target still refuses on too few SMs
        small_gpu = replace(SPEC, requires=replace(SPEC.requires, resident_blocks=161))
        with self.assertRaisesRegex(ValueError, "persistent grids need 161"):
            self._install_spec(small_gpu)

    def test_worker_residency_checks_the_assigned_gpu(self):
        publish(
            server_args(enable_megakernel=True),
            role="test",
            ranks=SpawnRanks(world_rank=0, gpu_id=3),
        )
        spec = replace(SPEC, requires=replace(SPEC.requires, resident_blocks=161))
        gpu = SimpleNamespace(multi_processor_count=160)
        with patch.object(
            torch.cuda, "get_device_properties", return_value=gpu
        ) as props:
            self.assertIn("160 SMs", binding._residency_reasons(spec)[0])
        props.assert_called_once_with(3)

    def test_each_architecture_gets_its_registered_binding(self):
        with patch.dict(binding._BINDINGS, {ARCH: OtherBinding}):
            lm = install(tokens=1)
        self.assertIsInstance(lm.context.binding, OtherBinding)
        self.assertIs(lm.context.binding.model, lm)

    def test_offered_entries_reach_sglang_only_when_every_rank_offers_them(self):
        registry.register(architecture="EagleDraft", path="_fakes:EAGLE_DRAFT")
        lm = install(archs=["EagleDraft"], is_draft=True)
        self.assertIs(binding.megakernel_entry(lm, "draft_loop"), print)
        self.assertIsNone(binding.megakernel_entry(lm, "draft_extend"))
        self.assertIsNone(binding.megakernel_entry(Lm(), "draft_loop"))

        def fewer_entries_on_rank_1(value, group=None):
            entries = value == ("draft_loop", "begin_draft_round")
            return [value, value[:1]] if entries else [value]

        with self.assertRaisesRegex(RuntimeError, "entries fake offers differ"):
            install(
                archs=["EagleDraft"], is_draft=True, gathered=fewer_entries_on_rank_1
            )

    def test_graph_variants_reach_a_runner_only_when_every_rank_offers_the_same(self):
        """A runner captures one graph per label of the variants offered it, so ranks
        offering other runners or labels would wait in different collectives."""
        labels = SimpleNamespace(capture_labels=("short", "long"))

        def offering(graph_variants):
            return replace(
                DRAFT,
                build=lambda model, hf, ctx: SimpleNamespace(
                    widths=(),
                    draft_sampler=None,
                    draft_loop=None,
                    draft_extend=None,
                    begin_draft_round=None,
                    graph_variants=graph_variants,
                ),
            )

        lm = self._install_spec(offering({"draft_loop": labels}))
        served = binding.megakernel_graph_variants(lm, "draft_loop", batch_sizes={1})
        self.assertIs(served, labels)
        # one graph per batch size: another runner, no batch size the megakernel
        # serves, a built object offering none, no megakernel
        for model, runner, sizes in (
            (lm, "draft_extend", {1}),
            (lm, "draft_loop", frozenset()),
            (self._install_spec(offering(None)), "draft_loop", {1}),
            (Lm(), "target_verify", {1}),
        ):
            with self.subTest(runner=runner, sizes=sizes):
                self.assertIsNone(
                    binding.megakernel_graph_variants(model, runner, batch_sizes=sizes)
                )

        def fewer_labels_on_rank_1(value, group=None):
            offered = value == [("draft_loop", ("short", "long"))]
            return [value, [("draft_loop", ("short",))]] if offered else [value]

        with self.assertRaisesRegex(RuntimeError, "graph variants fake offers differ"):
            self._install_spec(
                offering({"draft_loop": labels}), gathered=fewer_labels_on_rank_1
            )
        with self.assertRaisesRegex(ValueError, "graph_variants names 'verify'"):
            self._install_spec(offering({"verify": labels}))

    def test_the_verify_graphs_capture_the_variants_where_the_megakernel_runs(self):
        """A target's verify step runs the megakernel only at the rows it built, so
        the batch sizes that capture its variants are those rows over the width."""
        labels = SimpleNamespace(capture_labels=("short", "long"))
        lm = Lm()
        lm.__dict__["_megakernel"] = binding._InstalledMegakernel(
            built=SimpleNamespace(
                widths=(7, 14), graph_variants={"target_verify": labels}
            ),
            binding=None,
            prepare=None,
        )
        self.assertEqual(
            binding.megakernel_verify_variants(
                lm, capture_bs=[1, 2, 4, 8], tokens_per_request=7
            ),
            (labels, frozenset({1, 2})),
        )

    def test_ranks_that_disagree_are_refused_on_every_rank(self):
        """A rank that differs would wait in a different collective."""

        def no_spec_on_rank_1(value, group=None):
            return [value, (value[0], "rank-1 reason", None)]

        def fewer_widths_on_rank_1(value, group=None):
            widths = isinstance(value, tuple) and all(isinstance(w, int) for w in value)
            return [value, value[:1]] if widths else [value]

        with self.assertRaisesRegex(ValueError, "rank 1: rank-1 reason"):
            install(gathered=no_spec_on_rank_1)
        with self.assertRaisesRegex(RuntimeError, "widths fake built differ"):
            install(gathered=fewer_widths_on_rank_1)

    def test_capture_check_refuses_when_no_graph_runs_the_megakernel(self):
        def capture(sizes, capture_bs):
            hooks = []
            lm = install(tokens=1, hooks=hooks)
            runner = SimpleNamespace(capture_bs=capture_bs)
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ):
                for bs in sizes:
                    lm(batch(bs).input_ids, None, batch(bs))
                    hooks[0](runner, None, batch(bs), bs)

        capture([2, 8], capture_bs=[2, 8, 16])  # not all captured yet: no verdict
        capture([2, 8], capture_bs=[2, 8])
        with self.assertRaisesRegex(ValueError, "none of the 2 captured decode graphs"):
            capture([8, 16], capture_bs=[8, 16])


class _DFlashWorker:
    """The DFLASH worker's guarded fields; like DFlashWorkerV2, an unknown name falls
    back to its target worker."""

    block_size = 8
    _selector_sampling_enabled = True
    corrector = None

    def __getattr__(self, name):
        return f"target worker's {name}"


class TestDFlashBinding(CustomTestCase):
    """bind_dflash_runtime: the runtime a target build names, checked by the guard."""

    def setUp(self):
        use_cuda_binding(self)
        publish(server_args(enable_megakernel=True), role="test")
        self.addCleanup(reset_context)
        rank = get_parallel().override(tp_rank=0)
        rank.__enter__()
        self.addCleanup(rank.__exit__, None, None, None)

    def _bind(self, built, *, runtime=FakeDFlashRuntime, ranks=1, **attrs):
        worker = _DFlashWorker()
        worker.__dict__.update(attrs)
        gathered = lambda value, group=None: [value] * ranks  # noqa: E731
        with (
            patch.object(
                kimi_k31_dflash_binding, "built_megakernel", return_value=built
            ),
            patch.object(binding, "_gather_tp", side_effect=gathered),
            patch.object(_fakes, "FakeDFlashRuntime", runtime),
        ):
            return kimi_k31_dflash_binding.bind_dflash_runtime(worker, Lm())

    def test_only_a_build_naming_a_runtime_binds_one(self):
        names = SimpleNamespace(dflash_runtime="_fakes:FakeDFlashRuntime")
        with self.assertLogs(kimi_k31_dflash_binding.logger, "WARNING") as logs:
            self.assertIsNone(self._bind(SimpleNamespace()))
        self.assertIn("offers no DFlash runtime", "".join(logs.output))
        with (
            get_parallel().override(tp_rank=1),
            self.assertNoLogs(kimi_k31_dflash_binding.logger, "WARNING"),
        ):
            self.assertIsNone(self._bind(SimpleNamespace()))
        with self.assertNoLogs(kimi_k31_dflash_binding.logger, "WARNING"):
            self.assertIsNone(self._bind(None))
            self.assertIsNone(self._bind(SimpleNamespace(dflash_runtime="")))
        runtime = self._bind(names, _mask_token_id=3)
        self.assertIsInstance(runtime, FakeDFlashRuntime)
        self.assertIs(runtime.built, names)
        self.assertEqual(runtime.binding.pull("mask_token_id"), 3)
        with self.assertRaisesRegex(KeyError, "without declaring it"):
            runtime.binding.pull("draft_model")
        # an unset binding must fail, not fall back to the target worker
        runtime = self._bind(names)
        with self.assertRaises(AttributeError):
            runtime.binding.pull("mask_token_id")
        publish(server_args(enable_megakernel=False), role="test")
        self.assertIsNone(self._bind(names))

    def test_a_setup_the_runtime_does_not_serve_runs_stock(self):
        """A guard value mismatch declines the runtime on every rank: SGLang's round
        runs, and TP rank 0 names each key once."""
        names = SimpleNamespace(dflash_runtime="_fakes:FakeDFlashRuntime")
        wrong_tp = type(
            "Runtime",
            (FakeDFlashRuntime,),
            {"guards": {"tp_size": 16, "block_size": 8}},
        )
        with self.assertLogs(kimi_k31_dflash_binding.logger, "WARNING") as logs:
            self.assertIsNone(self._bind(names, runtime=wrong_tp, block_size=5))
        (warning,) = logs.output
        self.assertRegex(warning, r"does not serve this DFLASH setup \(block_size is 5")
        self.assertRegex(warning, r"tp_size is 4, expected 16\)")
        self.assertIn("DFlash phases run stock", warning)
        with (
            get_parallel().override(tp_rank=1),
            self.assertNoLogs(kimi_k31_dflash_binding.logger, "WARNING"),
        ):
            self.assertIsNone(self._bind(names, _selector_sampling_enabled=False))

    def test_a_corrector_draft_binds_only_a_runtime_that_binds_its_state(self):
        """A runtime that does not bind the corrector's state never fills its window,
        so it runs stock for a corrector draft; one that binds it serves corrector and
        plain drafts alike, with no guard of its own."""
        names = SimpleNamespace(dflash_runtime="_fakes:FakeDFlashRuntime")
        with self.assertLogs(kimi_k31_dflash_binding.logger, "WARNING") as logs:
            self.assertIsNone(self._bind(names, corrector=object()))
        self.assertIn("corrector is True, expected False", "".join(logs.output))
        serves = type(
            "Runtime",
            (FakeDFlashRuntime,),
            {"bindings": kimi_k31_dflash_binding.CORRECTOR_BINDINGS},
        )
        self.assertIsInstance(self._bind(names, runtime=serves), serves)
        corrector = kimi_k31_dflash_binding.TransformerCorrector(
            4,
            {"d_model": 4, "heads": 2, "layers": 1, "context_window": 2},
            1e-5,
        )
        runtime = self._bind(
            names, runtime=serves, corrector=corrector, corrector_context=None
        )
        self.assertIsInstance(runtime, serves)
        self.assertIs(runtime.binding.pull("corrector"), corrector)
        self.assertIsNone(runtime.binding.pull("corrector_context"))

    def test_names_sglang_lacks_and_disagreeing_ranks_raise(self):
        names = SimpleNamespace(dflash_runtime="_fakes:FakeDFlashRuntime")

        def runtime(**attrs):
            return type("Runtime", (FakeDFlashRuntime,), attrs)

        with self.assertRaisesRegex(
            RuntimeError, r"binding has no name \['draft_kv'\]"
        ):
            self._bind(names, runtime=runtime(bindings=frozenset({"draft_kv"})))
        unknown_key = runtime(guards={"draft_kv": 1})
        with self.assertRaisesRegex(RuntimeError, r"guard has no key \['draft_kv'\]"):
            self._bind(names, runtime=unknown_key)

        def guard_differs_on_rank_1(value, group=None):
            return [value, "other"] if isinstance(value, list) else [value, value]

        with (
            patch.object(
                kimi_k31_dflash_binding, "built_megakernel", return_value=names
            ),
            patch.object(binding, "_gather_tp", side_effect=guard_differs_on_rank_1),
            self.assertRaisesRegex(RuntimeError, "guard values differ"),
        ):
            kimi_k31_dflash_binding.bind_dflash_runtime(_DFlashWorker(), Lm())


class TestDFlashRound(CustomTestCase):
    """DFlashBinding's round methods: a runtime reads a round's sampling, verify
    adjustment and accept through them."""

    def _info(self, top_ks=(1, 1), **facts):
        from sglang.srt.sampling.sampling_batch_info import SamplingFacts

        return SimpleNamespace(
            facts=SamplingFacts(**facts),
            sampling_mask_batch_indices=None,
            temperatures=torch.tensor([[0.5], [1.0], [2.0]]),
            top_ks=torch.tensor([[k] for k in top_ks] + [[1]]),
        )

    def _batch(self, info, **flags):
        fields = dict(sampling_info=info, has_grammar=False, return_logprob=False)
        fields.update(flags)
        return SimpleNamespace(**fields)

    def _binding(self, worker=None):
        return kimi_k31_dflash_binding.DFlashBinding(
            worker or SimpleNamespace(), frozenset()
        )

    def test_round_sampling_reads_the_batch_facts(self):
        sampling = kimi_k31_dflash_binding.DFlashBinding.round_sampling
        none = sampling(self._batch(None, has_grammar=True))
        self.assertEqual(
            (none.sampled, none.grammar, none.edits_logits, none.truncates),
            (False, True, False, False),
        )
        greedy = sampling(self._batch(self._info(all_greedy=True)))
        self.assertFalse(greedy.sampled or greedy.edits_logits or greedy.truncates)
        sampled = sampling(
            self._batch(self._info(need_min_p=True), return_logprob=True)
        )
        self.assertTrue(sampled.sampled and sampled.truncates and sampled.logprobs)
        biased = sampling(self._batch(self._info(logit_bias=True)))
        self.assertTrue(biased.edits_logits)
        masked = self._info()
        masked.sampling_mask_batch_indices = torch.tensor([0])
        self.assertTrue(sampling(self._batch(masked)).edits_logits)

    def test_bind_verify_binds_the_block_and_adjusts_without_a_host_tree(self):
        calls = []

        class Step:
            def adjust(self, logits_output, *, host_tree, barrier):
                calls.append(("adjust", logits_output, host_tree, barrier))
                return "logits", "info"

        def bind_verify(batch, rows):
            calls.append(("bind", batch, rows))
            return Step()

        pipeline = SimpleNamespace(bind_verify=bind_verify)
        worker = SimpleNamespace(
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(sampling_pipeline=pipeline)
            )
        )
        bound = self._binding(worker)
        tokens = torch.arange(6).view(2, 3)
        positions = tokens + 10
        self.assertIsNone(bound.bind_verify(self._batch(None), tokens, positions))
        batch = self._batch(self._info())
        verify = bound.bind_verify(batch, tokens, positions)
        (_, bound_batch, rows) = calls[0]
        self.assertIs(bound_batch, batch)
        self.assertTrue(rows.is_block)
        self.assertIs(rows.draft_tokens, tokens)
        self.assertIs(rows.positions, positions)
        self.assertEqual(verify.adjust("out"), ("logits", "info"))
        self.assertEqual(calls[1], ("adjust", "out", None, None))

    def test_commit_block_commits_as_the_workers_accept(self):
        candidates = torch.tensor([[5, 6, 7], [5, 6, 7]])
        bound = self._binding(SimpleNamespace(_simulated_acc_len_rng="rng"))
        args = dict(
            candidates=candidates,
            num_correct_drafts=torch.tensor([2, 0]),
            bonus_tokens=torch.tensor([9, 4]),
            prefix_lens=torch.tensor([10, 20]),
            target_predict=None,
            next_token_logits=None,
        )
        got = bound.commit_block(**args)
        self.assertEqual(got.commit_lens.tolist(), [3, 1])
        # a block's first token is the previous bonus; its drafts follow
        self.assertEqual(got.tokens[0].tolist(), [6, 7, 9])
        self.assertEqual(got.tokens[1, 0].item(), 4)
        self.assertEqual(got.new_seq_lens.tolist(), [13, 21])

        simulated = []

        def simulate(**kwargs):
            simulated.append(kwargs)
            return torch.tensor([11, 22])

        with (
            patch.object(kimi_k31_dflash_binding, "SIMULATE_ACC_LEN", 2.0),
            patch.object(
                kimi_k31_dflash_binding,
                "apply_dflash_simulated_acceptance",
                side_effect=simulate,
            ),
        ):
            got = bound.commit_block(**args)
        self.assertEqual(simulated[0]["generator"], "rng")
        self.assertEqual(got.new_seq_lens.tolist(), [11, 22])


class _DSparkWorker:
    """The DSPARK worker's bound fields; like DSparkWorkerV2, an unknown name falls
    back to its target worker."""

    gamma = 4

    def __getattr__(self, name):
        return f"target worker's {name}"


class TestModelForwardInstall(CustomTestCase):
    """--model-forward-backend must not leave part of the model on SGLang's forward."""

    def _install(
        self,
        *,
        prefill_backend=None,
        gathered=lambda x: [x],
        hooks=None,
        draft_config=None,
        **spec,
    ):
        """Install the target, or a DSpark draft when given its config."""
        graphs = _fakes.default_cuda_graph_config()
        if prefill_backend is not None:
            graphs.prefill.backend = prefill_backend
        args = server_args(
            model_forward_backend="mono",
            cuda_graph_config=graphs,
            speculative_algorithm=None if draft_config is None else "DSPARK",
            speculative_num_draft_tokens=4,
        )
        publish(args, role="test")
        self.addCleanup(reset_context)
        spec = replace(SPEC, **spec)
        gpu = SimpleNamespace(multi_processor_count=160)
        model = Lm()
        with (
            patch.object(
                model_forward, "load_selected_oot_megakernel", return_value=spec
            ),
            patch.object(model_forward, "_gather_tp", side_effect=gathered),
            patch.object(
                binding, "_gather_tp", side_effect=lambda x, group=None: gathered(x)
            ),
            patch.object(torch.cuda, "get_device_properties", return_value=gpu),
        ):
            binding.install_megakernel(
                model=model,
                hf_config=SimpleNamespace(architectures=[ARCH], **(draft_config or {})),
                capture_tail_hooks=[] if hooks is None else hooks,
                is_draft=draft_config is not None,
                server_args=args,
            )
        return model

    def test_decode_runs_the_provider_at_the_widths_it_built(self):
        model = self._install()
        self.assertEqual(model.context.widths, tuple(range(1, SPEC.max_rows + 1)))
        with patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ):
            for rows, ran in ((4, "megakernel"), (5, "standard")):
                step = batch(rows)
                self.assertEqual(model.forward(step.input_ids, None, step), ran)

    def test_a_dspark_draft_builds_the_rows_it_runs(self):
        for anchor, rows in ((True, 3), (False, 4)):
            model = self._install(draft_config={"sample_from_anchor": anchor})
            self.assertEqual(model.context.tokens_per_request, rows)
            self.assertEqual(model.context.widths[0], rows)

    def test_only_a_draft_may_offer_a_sampler_alone(self):
        def build(*_):
            built = _fakes.FakeBuilt([])
            built.draft_sampler = print
            return built

        hooks = []
        draft = self._install(build=build, draft_config={}, hooks=hooks)
        self.assertIs(binding.megakernel_draft_sampler(draft), print)
        step = batch(3)
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            self.assertEqual(draft.forward(step.input_ids, None, step), "standard")
        with self.assertLogs(binding.logger, "INFO") as logs:
            hooks[0](SimpleNamespace(capture_bs=[3]), None, step, 3)
        self.assertIn("batch sizes [] (0 of 1)", "".join(logs.output))
        with self.assertRaisesRegex(ValueError, "built no width"):
            self._install(build=build)

    def test_a_build_that_differs_across_ranks_is_refused(self):
        def build(*_):
            built = _fakes.FakeBuilt([4])
            built.draft_sampler = print
            return built

        def no_sampler_on_rank_1(value):
            return [value, ()] if value == ("draft_sampler",) else [value]

        # the message names the flag the user passed, not --enable-megakernel
        with self.assertRaisesRegex(
            RuntimeError, "--model-forward-backend: the ranks' entries fake offers"
        ):
            self._install(build=build, gathered=no_sampler_on_rank_1)

    def test_a_prepare_hook_is_refused(self):
        with self.assertRaisesRegex(ValueError, "prepare hook"):
            self._install(prepare=print)

    def test_prefill_graphs_cannot_capture_sglangs_layers(self):
        with self.assertRaisesRegex(ValueError, "require a prefill body"):
            self._install(prefill_backend="breakable")

    def test_a_draft_prefill_graph_is_refused(self):
        self._install()
        draft = SimpleNamespace(is_draft_worker=True, device="cuda")
        capture = functools.partial(
            capture_prefill_graph, model_runner=draft, eager_runner=None
        )
        with patch.object(
            cuda_graph_setup, "check_cuda_graph_backend", return_value=False
        ):
            self.assertIsNone(capture())  # DSpark: its worker never forces one
            with self.assertRaisesRegex(ValueError, "draft prefill graph"):
                capture(force_for_draft_worker=True)

    def test_captured_decode_graphs_must_run_the_provider(self):
        def capture(rows):
            hooks = []
            model, step = self._install(hooks=hooks), batch(rows)
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ):
                model.forward(step.input_ids, None, step)
            hooks[0](SimpleNamespace(capture_bs=[rows]), None, step, rows)

        with self.assertLogs(binding.logger, "INFO") as logs:
            capture(4)
        self.assertIn(
            "--model-forward-backend: fake runs the decode graphs of batch sizes [4]",
            "".join(logs.output),
        )
        with self.assertRaisesRegex(
            ValueError, "--model-forward-backend: none of the 1 captured decode graphs"
        ):
            capture(5)

    def test_a_failure_on_one_rank_refuses_every_rank(self):
        with self.assertRaisesRegex(ValueError, "rank 1"):
            self._install(gathered=lambda error: [error, "ValueError: rank 1"])


class TestDSparkBinding(CustomTestCase):
    """bind_dspark_runtime: the runtime a target build names."""

    def setUp(self):
        use_cuda_binding(self)
        publish(server_args(enable_megakernel=True), role="test")
        self.addCleanup(reset_context)
        rank = get_parallel().override(tp_rank=0)
        rank.__enter__()
        self.addCleanup(rank.__exit__, None, None, None)

    def _bind(self, built, *, runtime=FakeDSparkRuntime, ranks=1, **attrs):
        worker = _DSparkWorker()
        worker.__dict__.update(attrs)
        gathered = lambda value, group=None: [value] * ranks  # noqa: E731
        with (
            patch.object(
                dspark_runtime_binding, "built_megakernel", return_value=built
            ),
            patch.object(binding, "_gather_tp", side_effect=gathered),
            patch.object(_fakes, "FakeDSparkRuntime", runtime),
        ):
            return dspark_runtime_binding.bind_dspark_runtime(worker, Lm())

    def test_only_a_build_naming_a_runtime_binds_one(self):
        names = SimpleNamespace(dspark_runtime="_fakes:FakeDSparkRuntime")
        with self.assertLogs(dspark_runtime_binding.logger, "INFO") as logs:
            self.assertIsNone(self._bind(SimpleNamespace()))
        self.assertIn("offers no DSpark runtime", "".join(logs.output))
        with (
            get_parallel().override(tp_rank=1),
            self.assertNoLogs(dspark_runtime_binding.logger, "WARNING"),
        ):
            self.assertIsNone(self._bind(SimpleNamespace()))
        with self.assertNoLogs(dspark_runtime_binding.logger, "WARNING"):
            self.assertIsNone(self._bind(None))
            self.assertIsNone(self._bind(SimpleNamespace(dspark_runtime="")))
        runtime = self._bind(names, _draft_sampler=None)
        self.assertIsInstance(runtime, FakeDSparkRuntime)
        self.assertIs(runtime.built, names)
        self.assertEqual(runtime.binding.pull("gamma"), 4)
        self.assertIsNone(runtime.binding.pull("draft_sampler"))
        with self.assertRaisesRegex(KeyError, "without declaring it"):
            runtime.binding.pull("draft_model")
        # an unset binding must fail, not fall back to the target worker
        runtime = self._bind(names)
        with self.assertRaises(AttributeError):
            runtime.binding.pull("draft_sampler")
        with self.assertRaisesRegex(TypeError, "'gamma' is str"):
            self._bind(names, gamma="4").binding.pull("gamma")
        # attention DP ranks hold different batches: no whole round to hand over
        parallel = SimpleNamespace(attn_dp_enabled=True, tp_rank=0)
        with patch.object(dspark_runtime_binding, "get_parallel", lambda: parallel):
            self.assertIsNone(self._bind(names))
        publish(server_args(enable_megakernel=False), role="test")
        self.assertIsNone(self._bind(names))

    def test_names_sglang_lacks_and_disagreeing_ranks_raise(self):
        names = SimpleNamespace(dspark_runtime="_fakes:FakeDSparkRuntime")
        lacks = type(
            "Runtime", (FakeDSparkRuntime,), {"bindings": frozenset({"draft_kv"})}
        )
        with self.assertRaisesRegex(
            RuntimeError, r"binding has no name \['draft_kv'\]"
        ):
            self._bind(names, runtime=lacks)

        def runners_differ_on_rank_1(value, group=None):
            return [value, "other"] if value == (True, True) else [value, value]

        with (
            patch.object(
                dspark_runtime_binding, "built_megakernel", return_value=names
            ),
            patch.object(binding, "_gather_tp", side_effect=runners_differ_on_rank_1),
            self.assertRaisesRegex(RuntimeError, "graph runners differ"),
        ):
            dspark_runtime_binding.bind_dspark_runtime(_DSparkWorker(), Lm())


class TestDSparkWorkerRuntime(CustomTestCase):
    """What DSparkWorkerV2 hands a bound runtime: its graph runners, the decode
    round and the cache reset."""

    def _worker(self, runtime=None):
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        worker = object.__new__(DSparkWorkerV2)
        worker._hosts_draft = True
        worker._runtime = runtime
        worker._verify_epilogue = SimpleNamespace(capture_hook=print)
        worker.model_runner = SimpleNamespace(
            model=Lm(), decode_graph_runner_cls=None, capture_tail_hooks=[]
        )
        worker.draft_model_runner = SimpleNamespace(decode_graph_runner_cls=None)
        return worker

    def _bound(self, runtime):
        from sglang.srt.speculative.dspark_components import dspark_worker_v2

        worker = self._worker()
        with patch.object(
            dspark_worker_v2, "bind_dspark_runtime", return_value=runtime
        ) as bind:
            worker._bind_runtime()
        bind.assert_called_once_with(worker, worker.model_runner.model)
        return worker

    def test_the_runtimes_graph_runners_replace_sglangs(self):
        class Target:
            pass

        class Draft:
            pass

        runtime = SimpleNamespace(target_graph_runner=Target, draft_graph_runner=Draft)
        worker = self._bound(runtime)
        self.assertIs(worker._runtime, runtime)
        self.assertIs(worker.model_runner.decode_graph_runner_cls, Target)
        self.assertIs(worker.draft_model_runner.decode_graph_runner_cls, Draft)
        # the runtime's target runner records its own epilogue
        self.assertEqual(worker.model_runner.capture_tail_hooks, [])

        # a runtime that hands over no runner, or no runtime: SGLang's graphs
        for runtime in (
            SimpleNamespace(target_graph_runner=None, draft_graph_runner=None),
            None,
        ):
            worker = self._bound(runtime)
            self.assertIsNone(worker.model_runner.decode_graph_runner_cls)
            self.assertIsNone(worker.draft_model_runner.decode_graph_runner_cls)
            self.assertEqual(worker.model_runner.capture_tail_hooks, [print])

    def test_the_decode_branch_asks_the_runtime_first(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        rounds = []

        def decode_round(batch, *, on_publish):
            rounds.append((batch, on_publish))
            return batch.served

        worker = self._worker(SimpleNamespace(decode_round=decode_round))
        worker._forward_decode = lambda batch, on_publish: ("stock", on_publish)
        worker._forward_prefill = lambda batch, on_publish, proxy: "prefill"
        worker._verify_planner = SimpleNamespace(note_non_decode_step=lambda: None)
        worker._observers = SimpleNamespace(note_prefill_step=lambda: None)

        def batch(mode, served=None):
            return SimpleNamespace(
                forward_mode=mode, is_extend_in_batch=False, served=served
            )

        served = batch(ForwardMode.DECODE, served="round")
        self.assertEqual(worker.forward_batch_generation(served, print), "round")
        declined = batch(ForwardMode.DECODE)
        self.assertEqual(
            worker.forward_batch_generation(declined, print), ("stock", print)
        )
        self.assertEqual(rounds, [(served, print), (declined, print)])
        self.assertEqual(
            worker.forward_batch_generation(batch(ForwardMode.EXTEND)), "prefill"
        )
        self.assertEqual(len(rounds), 2)

    def test_clearing_the_cache_resets_the_runtime(self):
        resets = []
        worker = self._worker(SimpleNamespace(reset_cache=lambda: resets.append(1)))
        worker.clear_cache_pool()
        self.assertEqual(resets, [1])
        self._worker().clear_cache_pool()


if __name__ == "__main__":
    unittest.main()
