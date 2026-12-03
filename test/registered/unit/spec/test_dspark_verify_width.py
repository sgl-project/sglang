import contextlib
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative.dspark_components import dspark_verify_width as vw
from sglang.srt.speculative.dspark_components import dspark_worker_v2 as worker_mod
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_planner import VerifyWindow
from sglang.srt.speculative.dspark_components.dspark_sps import (
    SpsCostTable,
    VerifyWidthSpsTables,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    TargetVerifyExecutor,
    TargetVerifyResult,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

FULL, NARROW, BS, VOCAB = 6, 4, 3, 32
SWA_OFFSET = 1000


class _Source:
    """A RunnerIds stand-in: the full pool indexes virtual ids, the SWA pool shifts them."""

    def space(self, kind):
        if kind == IdSpaceKind.FULL:
            return IdSpace(key="full")
        if kind == IdSpaceKind.SLIDING_WINDOW:
            return IdSpace(key="swa", write=lambda ids: ids + SWA_OFFSET)
        return None


def _window(bs=BS, width=FULL):
    loc = torch.arange(bs * width, dtype=torch.int64) * 7 + 3
    plan = IterationIds(
        source=_Source(),
        req_pool_indices=torch.arange(bs),
        seq_lens=torch.full((bs,), 10),
        seq_lens_cpu=None,
        write_virtual=loc,
        read_extent=width,
    )
    positions = 10 + torch.arange(width).repeat(bs, 1)
    return VerifyWindow(
        positions_2d=positions,
        verify_cache_loc=loc,
        verify_cache_loc_2d=loc.view(bs, width),
        iteration_ids=plan,
    )


class TestHelpers(unittest.TestCase):
    def test_parse_verify_widths(self):
        self.assertEqual(vw.parse_verify_widths(("4", " 3", "4"), full_width=6), [3, 4])
        self.assertEqual(vw.parse_verify_widths((), full_width=6), [])
        for bad in (("6",), ("1",), ("7",)):
            with self.assertRaises(ValueError):
                vw.parse_verify_widths(bad, full_width=6)

    def test_narrow_capture_bs(self):
        bs = [1, 2, 4, 8, 64, 72, 256, 2]
        self.assertEqual(vw.narrow_capture_bs(bs, max_bs=64), [1, 2, 4, 8, 64])
        self.assertEqual(vw.narrow_capture_bs(bs, max_bs=0), [])

    def test_unsupported_reasons(self):
        ok = dict(
            mode_value="static",
            attn_dp_enabled=False,
            pp_size=1,
            target_is_mambaish=False,
            simulate_acc_len=-1.0,
            defers_draft_kv=False,
            debug_observers=False,
            megakernel_runtime=False,
        )
        self.assertIsNone(vw.verify_width_unsupported_reason(**ok))
        for key, value in (
            ("mode_value", "compact"),
            ("attn_dp_enabled", True),
            ("pp_size", 2),
            ("target_is_mambaish", True),
            ("simulate_acc_len", 1.0),
            ("defers_draft_kv", True),
            ("debug_observers", True),
            ("megakernel_runtime", True),
        ):
            with self.subTest(key=key):
                self.assertIsNotNone(
                    vw.verify_width_unsupported_reason(**{**ok, key: value})
                )
        self.assertIsNone(
            vw.verify_width_unsupported_reason(
                **{**ok, "simulate_acc_len": 1.0, "forced_width": 4}
            )
        )
        self.assertIsNotNone(
            vw.verify_width_unsupported_reason(
                **{**ok, "simulate_acc_len": 1.5, "forced_width": 4}
            )
        )


class TestNarrowWindow(unittest.TestCase):
    def test_columns_and_plan(self):
        for bs in (1, BS):
            with self.subTest(bs=bs):
                window = _window(bs=bs)
                narrow = vw.narrow_verify_window(window, NARROW)
                torch.testing.assert_close(
                    narrow.positions_2d, window.positions_2d[:, :NARROW]
                )
                torch.testing.assert_close(
                    narrow.verify_cache_loc_2d, window.verify_cache_loc_2d[:, :NARROW]
                )
                self.assertEqual(narrow.verify_cache_loc.shape, (bs * NARROW,))
                self.assertIs(narrow.iteration_ids, window.iteration_ids)
                self.assertEqual(narrow.iteration_cols, slice(0, NARROW))
                plan = narrow.iteration_ids
                torch.testing.assert_close(
                    plan.virtual_write_ids(cols=narrow.iteration_cols),
                    narrow.verify_cache_loc,
                )
                torch.testing.assert_close(
                    plan.write_ids(
                        _Source(),
                        kind=IdSpaceKind.SLIDING_WINDOW,
                        cols=narrow.iteration_cols,
                    ),
                    narrow.verify_cache_loc + SWA_OFFSET,
                )

    def test_full_window_has_no_columns(self):
        self.assertIsNone(_window().iteration_cols)

    def test_narrow_draft_block_keeps_other_fields(self):
        block = DraftBlockResult(
            draft_tokens=torch.arange(BS * (FULL - 1)).view(BS, FULL - 1),
            corrected_logits=torch.randn(BS, FULL - 1, VOCAB),
            greedy_mask=torch.ones(BS, dtype=torch.bool),
            temperatures=torch.zeros(BS),
            greedy_draft=True,
            noise=object(),
        )
        narrow = vw.narrow_draft_block(block, NARROW - 1)
        torch.testing.assert_close(narrow.draft_tokens, block.draft_tokens[:, :3])
        torch.testing.assert_close(
            narrow.corrected_logits, block.corrected_logits[:, :3]
        )
        for name in ("greedy_mask", "temperatures", "greedy_draft", "noise"):
            self.assertIs(getattr(narrow, name), getattr(block, name))


class TestController(unittest.TestCase):
    def _controller(self, **kw):
        args = dict(widths=[NARROW], full_width=FULL, forced_width=NARROW, max_bs=64)
        return vw.VerifyWidthController(**{**args, **kw})

    def test_needs_a_forced_captured_width(self):
        with self.assertRaises(ValueError):
            self._controller(forced_width=None)
        with self.assertRaises(ValueError):
            self._controller(forced_width=5)

    def test_select(self):
        c = self._controller()
        runtime = vw.VerifyWidthRuntime(
            width=NARROW,
            attn_backend="b4",
            graph_runner="g4",
            epilogue="e4",
            capture_bs=(1, 2, 4, 32),
        )
        self.assertEqual(c.select(bs=2, eligible=True), (FULL, None))
        c.runtimes[NARROW] = runtime
        self.assertEqual(c.select(bs=2, eligible=True), (NARROW, runtime))
        self.assertEqual(c.select(bs=2, eligible=False), (FULL, None))
        self.assertEqual(c.select(bs=33, eligible=True), (FULL, None))
        self.assertEqual(c.num_narrow_steps, 1)
        c.max_bs = 16
        self.assertEqual(c.select(bs=17, eligible=True), (FULL, None))
        self.assertEqual(
            self._controller(forced_width=FULL).select(bs=2, eligible=True),
            (FULL, None),
        )

    def test_runtime_swap_restores(self):
        runner = SimpleNamespace(attn_backend="b6", decode_cuda_graph_runner="g6")
        runtime = vw.VerifyWidthRuntime(
            width=NARROW, attn_backend="b4", graph_runner="g4", epilogue=None
        )
        with vw.use_verify_width_runtime(runner, None):
            self.assertEqual(runner.attn_backend, "b6")
        with self.assertRaises(RuntimeError):
            with vw.use_verify_width_runtime(runner, runtime):
                self.assertEqual(
                    (runner.attn_backend, runner.decode_cuda_graph_runner),
                    ("b4", "g4"),
                )
                raise RuntimeError("forward failed")
        self.assertEqual(
            (runner.attn_backend, runner.decode_cuda_graph_runner), ("b6", "g6")
        )

    def test_build_runtimes(self):
        seen = []
        full_epilogue = SimpleNamespace(capture_hook=lambda *a: None)
        narrow_epilogue = SimpleNamespace(capture_hook=lambda *a: None)
        other_hook = object()

        class _Spec:
            value = FULL

            @contextlib.contextmanager
            def override(self, speculative_num_draft_tokens):
                saved, self.value = self.value, speculative_num_draft_tokens
                try:
                    yield
                finally:
                    self.value = saved

        spec = _Spec()
        graph = SimpleNamespace(
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(bs=[1, 2, 8, 64, 72, 256])
            ),
            bs_in_scope=None,
        )

        @contextlib.contextmanager
        def graph_override(cuda_graph_config):
            graph.bs_in_scope = cuda_graph_config
            try:
                yield
            finally:
                graph.bs_in_scope = None

        graph.override = graph_override

        def new_backend(init_new_workspace):
            runner.init_new_workspace = "clobbered"
            seen.append(("backend", spec.value, init_new_workspace))
            return "b4"

        def runner_cls():
            def make(model_runner, *, attn_backend, speculative_num_draft_tokens):
                seen.append(
                    (
                        "graphs",
                        spec.value,
                        graph.bs_in_scope,
                        list(model_runner.capture_tail_hooks),
                        attn_backend,
                        speculative_num_draft_tokens,
                    )
                )
                return SimpleNamespace(capture_bs=[64, 1, 8, 2])

            return make

        runner = SimpleNamespace(
            device="cpu",
            gpu_id=0,
            init_new_workspace=False,
            capture_tail_hooks=[other_hook, full_epilogue.capture_hook],
            _get_attention_backend=new_backend,
            _decode_cuda_graph_runner_cls=runner_cls,
        )
        made = []

        def make_epilogue(width, max_bs):
            made.append((width, max_bs))
            return narrow_epilogue

        with (
            mock.patch.object(vw, "get_spec", return_value=spec),
            mock.patch.object(
                vw, "get_exec", return_value=SimpleNamespace(graph=graph)
            ),
            mock.patch.object(vw, "get_available_gpu_memory", return_value=10.0),
            mock.patch.object(
                vw, "with_phase", side_effect=lambda cfg, phase, **kw: kw["bs"]
            ),
        ):
            c = vw.VerifyWidthController(
                widths=[NARROW], full_width=FULL, forced_width=NARROW, max_bs=64
            )
            c.build_runtimes(
                model_runner=runner,
                capture_graphs=True,
                full_epilogue=full_epilogue,
                make_epilogue=make_epilogue,
            )
        self.assertEqual(made, [(NARROW, 64)])
        self.assertEqual(seen[0], ("backend", NARROW, True))
        self.assertEqual(
            seen[1],
            (
                "graphs",
                NARROW,
                [1, 2, 8, 64],
                [other_hook, narrow_epilogue.capture_hook],
                "b4",
                NARROW,
            ),
        )
        self.assertEqual(
            runner.capture_tail_hooks, [other_hook, full_epilogue.capture_hook]
        )
        self.assertFalse(runner.init_new_workspace)
        self.assertEqual(spec.value, FULL)
        runtime = c.runtimes[NARROW]
        self.assertEqual(runtime.capture_bs, (1, 2, 8, 64))
        self.assertIs(runtime.epilogue, narrow_epilogue)


def _executor(**kw):
    ex = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
    ex.gamma, ex.verify_num_draft_tokens = FULL - 1, FULL
    ex.verify_epilogue = kw.get("epilogue")
    ex.kv_injector = kw.get("kv_injector")
    ex.target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            attn_backend=SimpleNamespace(needs_cpu_seq_lens=False)
        )
    )
    ex.target_logits_processor = None
    ex._block_verification = False
    ex._rejection_noise = None
    ex._simulated_num_correct_drafts = None
    ex._simulated_bonus_seed = None
    ex._tp_sync = SpecTpSync(SimpleNamespace(world_size=1, rank_in_group=0))
    return ex


def _accept_case():
    """Request 0 accepts every draft, 1 none, 2 the first two."""
    g = torch.Generator().manual_seed(0)
    candidates = torch.randint(0, VOCAB, (BS, FULL), generator=g)
    predict = torch.randint(0, VOCAB, (BS, FULL), generator=g)
    correct = [FULL - 1, 0, 2]
    for i, n in enumerate(correct):
        predict[i, :n] = candidates[i, 1 : n + 1]
        if n < FULL - 1:
            predict[i, n] = (candidates[i, n + 1] + 1) % VOCAB
    return candidates, predict, correct


class TestExecutor(unittest.TestCase):
    def test_accept_at_the_narrow_width(self):
        candidates, predict, correct = _accept_case()
        logits_full = (
            torch.nn.functional.one_hot(predict, VOCAB).float().view(-1, VOCAB)
        )
        block = DraftBlockResult(
            draft_tokens=candidates[:, 1:].contiguous(),
            corrected_logits=None,
            greedy_mask=torch.ones(BS, dtype=torch.bool),
            temperatures=torch.zeros(BS),
            greedy_draft=True,
        )
        prefix = torch.tensor([10, 20, 30])
        ex = _executor()
        common = dict(
            folded_accept=False,
            bs=BS,
            verify_ids_2d=candidates,
            draft_block=block,
            sampling_info=SamplingBatchInfo.greedy(BS, vocab_size=VOCAB, device="cpu"),
            draft_input=None,
            layout=None,
            prefix_lens=prefix,
            draft_tokens=block.draft_tokens,
        )
        narrow = ex.accept_and_finalize(
            target_logits=logits_full.view(BS, FULL, VOCAB)[:, :NARROW].reshape(
                -1, VOCAB
            ),
            verify_width=NARROW,
            **common,
        )
        want = [min(n, NARROW - 1) for n in correct]
        self.assertEqual(narrow.num_correct_drafts.tolist(), want)
        self.assertEqual(narrow.accept_lens.tolist(), [n + 1 for n in want])
        self.assertEqual(
            narrow.new_seq_lens.tolist(),
            [p + n + 1 for p, n in zip(prefix.tolist(), want)],
        )
        self.assertEqual(tuple(narrow.tokens.shape), (BS, NARROW))
        for i, n in enumerate(want):
            self.assertEqual(narrow.bonus_tokens[i].item(), predict[i, n].item())
            self.assertEqual(
                narrow.tokens[i, :n].tolist(), candidates[i, 1 : n + 1].tolist()
            )
            self.assertEqual(narrow.tokens[i, n].item(), predict[i, n].item())
        full = ex.accept_and_finalize(target_logits=logits_full, **common)
        same = ex.accept_and_finalize(
            target_logits=logits_full, verify_width=FULL, **common
        )
        self.assertEqual(full.num_correct_drafts.tolist(), correct)
        for name in (
            "num_correct_drafts",
            "bonus_tokens",
            "accept_lens",
            "new_seq_lens",
            "tokens",
        ):
            torch.testing.assert_close(getattr(full, name), getattr(same, name))

    def test_folded_accept_reads_the_step_epilogue(self):
        full_epi = SimpleNamespace(read_accept=lambda bs: ("full", bs))
        narrow_epi = SimpleNamespace(read_accept=lambda bs: ("narrow", bs))
        ex = _executor(epilogue=full_epi)
        kw = dict(
            folded_accept=True,
            bs=2,
            verify_ids_2d=None,
            target_logits=None,
            draft_block=None,
            sampling_info=None,
            draft_input=None,
            layout=None,
            prefix_lens=None,
            draft_tokens=None,
        )
        self.assertEqual(ex.accept_and_finalize(**kw), ("full", 2))
        self.assertEqual(
            ex.accept_and_finalize(epilogue=narrow_epi, verify_width=NARROW, **kw),
            ("narrow", 2),
        )

    def _run_non_compact(self, window, verify_width):
        ex = _executor()
        recorded = {}

        def forward(*, batch, verify_input, seq_lens_cpu_backup, seq_lens_sum_backup):
            recorded.update(
                verify_input=verify_input, out_cache_loc=batch.out_cache_loc
            )
            return TargetVerifyResult(
                logits_output=SimpleNamespace(next_token_logits=torch.zeros(1)),
                can_run_cuda_graph=True,
            )

        ex._forward_prepared_verify = forward
        batch = SimpleNamespace(
            seq_lens_cpu=None,
            seq_lens_sum=0,
            out_cache_loc=None,
            hisparse_coordinator=None,
        )
        ids = torch.arange(BS * FULL).view(BS, FULL)
        ex.run_non_compact(
            batch=batch,
            draft_input=None,
            verify_ids_2d=ids,
            verify_window=window,
            verify_width=verify_width,
        )
        return ids, recorded

    def test_run_non_compact_full_width(self):
        window = _window()
        ids, rec = self._run_non_compact(window, FULL)
        vi = rec["verify_input"]
        self.assertEqual(vi.draft_token_num, FULL)
        torch.testing.assert_close(vi.draft_token, ids.reshape(-1))
        torch.testing.assert_close(vi.positions, window.positions_2d.reshape(-1))
        self.assertIs(vi.iteration_ids, window.iteration_ids)
        self.assertIsNone(vi.iteration_cols)
        self.assertIs(rec["out_cache_loc"], window.verify_cache_loc)

    def test_run_non_compact_narrow(self):
        window = vw.narrow_verify_window(_window(), NARROW)
        ids, rec = self._run_non_compact(window, NARROW)
        vi = rec["verify_input"]
        self.assertEqual(vi.draft_token_num, NARROW)
        self.assertEqual(vi.num_tokens_per_req, NARROW)
        torch.testing.assert_close(vi.draft_token, ids[:, :NARROW].reshape(-1))
        torch.testing.assert_close(vi.positions, window.positions_2d.reshape(-1))
        self.assertEqual(vi.iteration_cols, slice(0, NARROW))
        self.assertIs(rec["out_cache_loc"], window.verify_cache_loc)
        with self.assertRaises(ValueError):
            self._run_non_compact(_window(), NARROW)

    def _commit(self, window):
        calls = {}

        class _Injector:
            swa_ring_size = 8

            def ids_for(self, plan, *, cols=None):
                calls["cols"] = cols
                return plan.write_ids(_Source(), cols=cols)

            def inject_target_hidden(self, **kw):
                calls["inject"] = kw

        ex = _executor(kv_injector=_Injector())
        width = window.verify_cache_loc_2d.shape[1]
        hidden = torch.randn(BS * width, 8)
        ex.commit_hidden(
            batch=SimpleNamespace(req_pool_indices=torch.tensor([5, 6, 7])),
            layout=None,
            hidden_strided=None,
            verify_window=window,
            logits_output=SimpleNamespace(hidden_states=hidden),
            commit_lens=torch.ones(BS, dtype=torch.int32),
            bs=BS,
            run_compact=False,
        )
        return hidden, calls

    def test_commit_hidden_widths(self):
        for window, width, cols in (
            (_window(), FULL, None),
            (vw.narrow_verify_window(_window(), NARROW), NARROW, slice(0, NARROW)),
        ):
            with self.subTest(width=width):
                hidden, calls = self._commit(window)
                kw = calls["inject"]
                self.assertEqual(calls["cols"], cols)
                self.assertEqual(kw["iteration_cols"], cols)
                torch.testing.assert_close(kw["target_hidden"], hidden)
                torch.testing.assert_close(kw["cache_loc"], window.verify_cache_loc)
                self.assertEqual(tuple(kw["cache_loc_2d"].shape), (BS, width))
                torch.testing.assert_close(
                    kw["positions"], window.positions_2d.reshape(-1)
                )
                self.assertEqual(
                    kw["state_slot"].tolist(),
                    [r for r in (5, 6, 7) for _ in range(width)],
                )


class TestWorkerHelpers(unittest.TestCase):
    W = worker_mod.DSparkWorkerV2

    def _self(self, controller=None, **kw):
        return SimpleNamespace(
            verify_num_draft_tokens=FULL, _verify_width=controller, **kw
        )

    def test_select_off(self):
        batch = SimpleNamespace(sampling_info=None, return_logprob=False)
        self.assertEqual(
            self.W._select_verify_width(self._self(), batch, 4), (FULL, None)
        )

    def test_select_eligibility(self):
        calls = []
        ctrl = SimpleNamespace(
            select=lambda *, bs, eligible: calls.append(eligible) or (FULL, None)
        )

        def info(*, mask=None, **facts):
            return SimpleNamespace(
                facts=SamplingFacts(**{"all_greedy": True, **facts}),
                sampling_mask_batch_indices=mask,
            )

        cases = [
            (dict(sampling_info=None), True),
            (dict(sampling_info=info()), True),
            (dict(sampling_info=info(), return_logprob=True), False),
            (dict(sampling_info=info(all_greedy=False)), False),
            (dict(sampling_info=info(mask=torch.zeros(1))), False),
            (dict(sampling_info=info(grammar=True)), False),
            (dict(sampling_info=info(watermark=True)), False),
            (dict(sampling_info=info(penalties=True)), False),
            (dict(sampling_info=info(logit_bias=True)), False),
        ]
        for fields, want in cases:
            batch = SimpleNamespace(**{"return_logprob": False, **fields})
            self.W._select_verify_width(self._self(ctrl), batch, 4)
            self.assertEqual(calls[-1], want, fields)

    def _build(
        self,
        env,
        mode="static",
        deferred=None,
        table_path=None,
        simulate_acc_len=-1.0,
        tp_size=1,
        runtime=None,
    ):
        me = self._self(
            _verify_planner=SimpleNamespace(mode_value=mode),
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(model_config=None)
            ),
            _simulate_acc_len=simulate_acc_len,
            _deferred_draft_kv=deferred,
            _runtime=runtime,
            device="cpu",
        )
        names = ("SGLANG_DSPARK_VERIFY_WIDTHS", "SGLANG_DSPARK_FORCE_VERIFY_WIDTH")
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(
                worker_mod,
                "get_parallel",
                return_value=SimpleNamespace(
                    attn_dp_enabled=False,
                    pp_size=1,
                    tp_group=SimpleNamespace(world_size=tp_size, cpu_group="cpu"),
                ),
            ),
            mock.patch.object(
                worker_mod,
                "get_spec",
                return_value=SimpleNamespace(
                    speculative_dspark_sps_table_path=table_path
                ),
            ),
            mock.patch.object(worker_mod, "mambaish_config", return_value=None),
        ):
            for name in names:
                if name not in env:
                    os.environ.pop(name, None)
            return self.W._maybe_build_verify_width_controller(me)

    def test_build_controller(self):
        self.assertIsNone(self._build({}))
        ctrl = self._build(
            {
                "SGLANG_DSPARK_VERIFY_WIDTHS": "4",
                "SGLANG_DSPARK_FORCE_VERIFY_WIDTH": "4",
            }
        )
        self.assertEqual((ctrl.widths, ctrl.forced_width, ctrl.max_bs), ([4], 4, 64))
        self.assertIsNone(ctrl._gather_digests)
        # The policy needs a table when no width is forced.
        with self.assertRaises(ValueError):
            self._build({"SGLANG_DSPARK_VERIFY_WIDTHS": "4"})
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "w46.json")
            table = SpsCostTable(
                sample_batch_tokens=[4, 6, 256, 384],
                sample_steps_per_sec=[100.0, 95.0, 30.0, 25.0],
                max_batch_tokens=384,
            )
            with open(path, "w") as f:
                f.write(VerifyWidthSpsTables(per_width={4: table, 6: table}).to_json())
            ctrl = self._build(
                {"SGLANG_DSPARK_VERIFY_WIDTHS": "4"}, table_path=path, tp_size=4
            )
            self.assertIsNone(ctrl.forced_width)
            self.assertIsInstance(ctrl.policy.sps_table, VerifyWidthSpsTables)
            self.assertEqual(ctrl.table_source, path)
            self.assertEqual(ctrl._gather_digests.func, vw.gather_tp_digests)
        # Simulated acceptance 1.0 profiles a forced width; nothing else simulates.
        forced = {
            "SGLANG_DSPARK_VERIFY_WIDTHS": "4",
            "SGLANG_DSPARK_FORCE_VERIFY_WIDTH": "4",
        }
        self.assertEqual(self._build(forced, simulate_acc_len=1.0).forced_width, 4)
        with self.assertRaises(ValueError):
            self._build(forced, simulate_acc_len=2.0)
        with self.assertRaises(ValueError):
            self._build(
                {
                    "SGLANG_DSPARK_VERIFY_WIDTHS": "4",
                    "SGLANG_DSPARK_FORCE_VERIFY_WIDTH": "4",
                },
                mode="compact",
            )
        with self.assertRaises(ValueError):
            self._build(
                {
                    "SGLANG_DSPARK_VERIFY_WIDTHS": "4",
                    "SGLANG_DSPARK_FORCE_VERIFY_WIDTH": "4",
                },
                deferred=object(),
            )
        with self.assertRaises(ValueError):
            self._build(
                {
                    "SGLANG_DSPARK_VERIFY_WIDTHS": "4",
                    "SGLANG_DSPARK_FORCE_VERIFY_WIDTH": "4",
                },
                runtime=object(),
            )

    def test_width_epilogue(self):
        made = []

        class _Epilogue:
            def __init__(self, **kw):
                made.append(kw)
                self.future_relay = None

        relay = object()
        me = self._self(
            _verify_epilogue=SimpleNamespace(future_relay=relay),
            _verify_epilogue_kwargs={"post_fold": True, "device": "cpu"},
        )
        with mock.patch.object(worker_mod, "DsparkVerifyEpilogue", _Epilogue):
            epi = self.W._make_width_epilogue(me, NARROW, 64)
            self.assertEqual(
                made[-1],
                {
                    "max_bs": 64,
                    "verify_num_draft_tokens": NARROW,
                    "post_fold": True,
                    "device": "cpu",
                },
            )
            self.assertIs(epi.future_relay, relay)
            me._verify_epilogue.future_relay = None
            with self.assertRaises(RuntimeError):
                self.W._make_width_epilogue(me, NARROW, 64)

    def test_block_accept_lens_reads_the_step_epilogue(self):
        accept = SimpleNamespace(
            num_correct_drafts=torch.tensor([0, 1]), cap_trim_lens=torch.tensor([0, 1])
        )
        epi = SimpleNamespace(read_block_accept_lens=lambda bs: torch.tensor([9, 9]))
        me = self._self()
        self.assertEqual(
            self.W._block_accept_lens(
                me, accept=accept, folded_accept=True, bs=2, epilogue=epi
            ).tolist(),
            [9, 9],
        )
        self.assertEqual(
            self.W._block_accept_lens(
                me, accept=accept, folded_accept=False, bs=2, epilogue=epi
            ).tolist(),
            [1, 3],
        )


if __name__ == "__main__":
    unittest.main()
