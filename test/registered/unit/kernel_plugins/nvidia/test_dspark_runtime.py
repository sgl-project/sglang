"""CPU contracts for the DSpark round, capture owners, and stock fallback."""

import gc
import itertools
import sys
import unittest
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.kernel_plugins.nvidia import binding
from sglang.srt.kernel_plugins.nvidia import dspark_runtime_binding as mod
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel, publish, reset_context
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fakes  # noqa: E402
from _fakes import FakeDSparkRuntime, Lm, server_args  # noqa: E402

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


def _batch(*, serve=True, **kwargs):
    batch = SimpleNamespace(
        serve=serve,
        forward_mode=ForwardMode.DECODE if serve else ForwardMode.IDLE,
        sampling_info=SimpleNamespace(
            facts=SamplingFacts.from_top_ks(1, 1, need_top_p=False, need_min_p=False),
            sampling_mask_batch_indices=None,
        ),
        seq_lens=torch.tensor([7, 11]),
        can_run_decode_cuda_graph=True,
        has_grammar=False,
        return_logprob=False,
    )
    batch.__dict__.update(kwargs)
    batch.batch_size = lambda: len(batch.seq_lens)
    return batch


class _Worker:
    gamma = 4
    device = "cpu"


class TestDSparkRuntime(CustomTestCase):
    def setUp(self):
        publish(server_args(enable_nvidia_megakernel=True), role="test")
        self.addCleanup(reset_context)
        rank = get_parallel().override(tp_rank=0)
        rank.__enter__()
        self.addCleanup(rank.__exit__, None, None, None)
        gather = patch.object(binding, "_gather_tp", side_effect=lambda x, **kw: [x])
        gather.start()
        self.addCleanup(gather.stop)

    def _bind(self, *, built=None, runtime=FakeDSparkRuntime, worker=None):
        built = built or SimpleNamespace(dspark_runtime="_fakes:FakeDSparkRuntime")
        with (
            patch.object(mod, "built_megakernel", return_value=built),
            patch.object(_fakes, "FakeDSparkRuntime", runtime),
        ):
            return mod.bind_dspark_runtime(worker or _Worker(), Lm())

    def _worker(self, dispatch):
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        worker = object.__new__(DSparkWorkerV2)
        worker._hosts_draft = True
        worker._dspark_runtime = dispatch
        worker._draft_is_moe = False
        worker._observers = Mock()
        worker._verify_planner = Mock()
        worker._target_worker = SimpleNamespace(sampling_barrier=Mock(return_value={}))
        worker.device = "cpu"
        worker.verify_num_draft_tokens = 5
        return worker

    def test_binding_names_match_declarations_and_reject_undeclared_reads(self):
        dispatch = self._bind()
        self.assertLessEqual(FakeDSparkRuntime.bindings, mod.BINDINGS.keys())
        self.assertIs(dispatch.binding.pull("graph_owners"), dispatch.graph_owners)
        self.assertEqual(dispatch.binding.pull("gamma"), _Worker.gamma)
        with self.assertRaisesRegex(RuntimeError, "has no name"):
            mod.DSparkBinding(_Worker(), frozenset({"unknown"}))
        bound = mod.DSparkBinding(_Worker(), frozenset({"gamma", "device"}))
        with self.assertRaisesRegex(KeyError, "without declaring it"):
            bound.pull("graph_owners")
        worker = _Worker()
        worker.gamma = "4"
        with self.assertRaisesRegex(TypeError, "gamma"):
            mod.DSparkBinding(worker, frozenset({"gamma"})).pull("gamma")
        with self.assertRaises(AttributeError):
            mod.DSparkBinding(_Worker(), frozenset({"draft_model"})).pull("draft_model")
        for attrs in ({"bindings": {"unknown"}}, {"guards": {"unknown": True}}):
            runtime = type("UnknownDeclaration", (FakeDSparkRuntime,), attrs)
            with (
                self.subTest(attrs=attrs),
                self.assertRaisesRegex(RuntimeError, "has no"),
            ):
                self._bind(runtime=runtime)

    def test_no_offer_preserves_stock_output_and_has_no_round_fence(self):
        for built in (None, SimpleNamespace(), SimpleNamespace(dspark_runtime="")):
            with (
                self.subTest(built=built),
                patch.object(mod, "built_megakernel", return_value=built),
            ):
                dispatch = mod.bind_dspark_runtime(_Worker(), Lm())
            self.assertIsNone(dispatch)
            worker = self._worker(dispatch)
            self.assertIsNone(worker.before_kv_release)
            self.assertIsNone(worker.future_relay)
            batch = _batch(serve=False, is_extend_in_batch=False, spec_info=None)
            expected = worker._decode_idle_result(on_publish=None)
            published = []
            with patch.object(
                mod, "megakernel_agree", side_effect=AssertionError("round collective")
            ):
                result = worker.forward_batch_generation(batch, published.append)
            for name in ("next_token_ids", "accept_lens", "new_seq_lens"):
                self.assertTrue(
                    torch.equal(getattr(result, name), getattr(expected, name))
                )
            self.assertEqual(
                result.speculative_num_draft_tokens,
                expected.speculative_num_draft_tokens,
            )
            self.assertIs(published[0], result.new_seq_lens)

    def test_simulation_state_is_shared_with_stock_fallback(self):
        scalar = torch.zeros(1, dtype=torch.int64)
        rng = torch.Generator().manual_seed(1234)
        worker = SimpleNamespace(
            _simulated_num_correct_drafts=scalar,
            _verify_executor=SimpleNamespace(_simulated_acc_len_rng=rng),
        )
        names = frozenset({"simulated_correct_len", "simulated_acc_len_rng"})
        bound = mod.DSparkBinding(worker, names)
        self.assertIs(bound.pull("simulated_correct_len"), scalar)
        self.assertIs(bound.pull("simulated_acc_len_rng"), rng)

    def test_retiring_a_runner_releases_only_its_graphs(self):
        class Adapter(mod.GraphMetadataPhaseAdapter):
            def __init__(self, value):
                self.buffer = torch.full((2,), value)

            def release(self, key):
                self.buffer = None

        registry = mod.GraphOwnerRegistry()
        retired = []
        for size in (2, 4):
            key = mod.GraphKey(1, "target", size)
            adapter = Adapter(size)
            retired.append(weakref.ref(adapter.buffer))
            registry.register(key, mod.GraphOwner("plugin", None, adapter))
            registry.select(key)
            registry.captured(key, adapter.buffer)
            registry.replay(key, adapter.buffer, owner="plugin")
        live_key = mod.GraphKey(2, "draft", 2)
        live = Adapter(17)
        registry.register(live_key, mod.GraphOwner("plugin", None, live))
        registry.select(live_key)
        registry.captured(live_key, live.buffer)

        registry.release_runner(1)
        gc.collect()
        self.assertTrue(all(ref() is None for ref in retired))
        self.assertEqual(live.buffer.tolist(), [17, 17])
        registry.reset()
        self.assertTrue(registry.can_replay(live_key, owner="plugin"))
        for size in (2, 4):
            key = mod.GraphKey(1, "target", size)
            self.assertFalse(registry.can_replay(key, owner="plugin"))
            # Reusing a retired key must not inherit its selection or identity.
            registry.register(key, mod.GraphOwner("plugin", None, Adapter(31)))
            registry.select(key)
            registry.captured(key, torch.full((2,), 31))

    def test_declined_round_flushes_only_live_pending_kv_before_eager_forward(self):
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
        from sglang.srt.speculative.dspark_components import dspark_worker_v2
        from sglang.srt.speculative.dspark_components.dspark_draft import (
            DraftBlockProposer,
        )

        kept, removed, retracted = [FakeReq(retraction_count=0) for _ in range(3)]
        pending = [(req, req.retraction_count) for req in (kept, removed, retracted)]
        kv = torch.zeros(3, dtype=torch.int64)
        retracted.retraction_count += 1

        def before_forward(*, graph_bs, reqs):
            # Pending writes belong to the previous plugin round; eager stock
            # must flush them before reading KV, excluding released/reused rows.
            if graph_bs is None:
                for row, (req, generation) in enumerate(pending):
                    if req in reqs and req.retraction_count == generation:
                        kv[row] = 17 + row
                pending.clear()

        runtime = type(
            "PendingDraftRuntime",
            (FakeDSparkRuntime,),
            {"before_draft_forward": staticmethod(before_forward)},
        )
        dispatch = self._bind(runtime=runtime)
        draft_input = DFlashDraftInputV2.create_idle_input(device="cpu")
        draft_input.bonus_tokens = torch.tensor([1, 2])
        batch = _batch(
            return_logprob=True,
            spec_info=draft_input,
            reqs=[retracted, kept],
            req_pool_indices=torch.tensor([2, 0]),
            seq_lens_cpu=None,
            is_extend_in_batch=False,
            dp_spec_prefill_coordination_applied=False,
        )
        worker = self._worker(dispatch)
        worker._prepare_inputs_once = False
        worker._simulated_num_correct_drafts = None
        worker._block_pos_offsets = torch.arange(5)
        worker.model_runner = SimpleNamespace()
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model=object(), sampling_pipeline=Mock()),
            sampling_barrier=None,
        )
        worker._draft_context = nullcontext
        worker._observers.segment.side_effect = lambda *a: nullcontext()

        class DraftReached(Exception):
            pass

        def forward(forward_batch):
            self.assertEqual(kv.tolist(), [17, 0, 0])
            self.assertEqual(pending, [])
            raise DraftReached

        proposer = object.__new__(DraftBlockProposer)
        proposer.gamma, proposer.query_token_num = 4, 5
        proposer.sample_from_anchor = False
        proposer.draft_model = SimpleNamespace(embed_tokens=torch.nn.Embedding(16, 3))
        proposer.draft_model_runner = SimpleNamespace(
            device="cpu",
            attn_backend=SimpleNamespace(needs_cpu_seq_lens=False),
            decode_cuda_graph_runner=None,
            runner_ids=object(),
            forward=forward,
        )
        proposer._draft_sampler = None
        proposer._draft_block_ids_buf = proposer._num_token_non_padded = None
        proposer._mask_token_id, proposer._draft_block_spec_info = 0, None
        proposer._dp_moe_sync = False
        worker._proposer = proposer
        window = SimpleNamespace(
            positions_2d=torch.arange(10).view(2, 5),
            verify_cache_loc_2d=torch.arange(10).view(2, 5),
            iteration_ids=SimpleNamespace(bind=lambda *a, **kw: None),
        )
        with (
            patch.object(torch.Tensor, "record_stream"),
            patch.object(torch, "get_device_module"),
            patch.object(dspark_worker_v2, "alloc_verify_window", return_value=window),
            self.assertRaises(DraftReached),
        ):
            worker._forward_decode(batch, on_publish=None)

    def test_offer_and_build_admission_disagreement_fail_at_setup_on_every_rank(self):
        for rank in (0, 1):
            with (
                self.subTest(rank=rank),
                get_parallel().override(tp_rank=rank),
                patch.object(binding, "_gather_tp", return_value=["one", "two"]),
                self.assertRaisesRegex(RuntimeError, "differ"),
            ):
                self._bind()
        for rank in (0, 1):
            with (
                self.subTest(rank=rank),
                get_parallel().override(tp_rank=rank),
                patch.object(
                    binding,
                    "_gather_tp",
                    side_effect=lambda x, **kw: (
                        [x, mod.DSparkAdmission()]
                        if isinstance(x, mod.DSparkAdmission)
                        else [x, x]
                    ),
                ),
                self.assertRaisesRegex(RuntimeError, "admission.*differ"),
            ):
                self._bind()

    def test_rounds_never_collect_or_read_device_values(self):
        result = GenerationBatchResult()

        class LocalRound(FakeDSparkRuntime):
            def decode_round(self, batch, **kwargs):
                self.binding.start_round()
                return result

        dispatch = self._bind(runtime=LocalRound)
        with (
            patch.object(
                mod, "megakernel_agree", side_effect=AssertionError("collective")
            ),
            patch.object(
                binding, "_gather_tp", side_effect=AssertionError("collective")
            ),
            patch.object(torch.Tensor, "item", side_effect=AssertionError("readback")),
            patch.object(torch.Tensor, "cpu", side_effect=AssertionError("readback")),
        ):
            for rank in (0, 1, 2, 3):
                with get_parallel().override(tp_rank=rank):
                    self.assertIs(dispatch.decode_round(_batch()), result)
                    self.assertIsNone(dispatch.decode_round(_batch(serve=False)))

    def test_capture_replay_join_then_pure_decline(self):
        key = mod.GraphKey(1, "target_verify", 2, "static")
        dispatch = self._bind(
            built=SimpleNamespace(
                dspark_runtime="_fakes:FakeDSparkRuntime", graph_keys=(key,)
            )
        )
        runtime = dispatch.runtime
        hidden = torch.zeros(2, 4)

        def capture_stock(*, capture_decode_cuda_graph):
            self.assertTrue(capture_decode_cuda_graph)
            owner = runtime.graphs.select(key)
            self.assertEqual(owner.name, "plugin")
            self.assertIs(owner.metadata, runtime.metadata)
            owner.tail()
            runtime.graphs.captured(key, hidden)
            runtime.events.append("capture")

        dispatch.capture_draft_graphs(capture_stock, capture_decode_cuda_graph=True)
        result = GenerationBatchResult(next_token_ids=torch.tensor([3, 5]))
        batch = _batch(
            graph_key=key,
            hidden=hidden,
            result=result,
            is_extend_in_batch=False,
            spec_info=None,
        )
        worker = self._worker(dispatch)
        with patch.object(
            runtime, "decode_round", wraps=runtime.decode_round
        ) as decode:
            self.assertIs(worker.forward_batch_generation(batch), result)
        self.assertIs(
            decode.call_args.kwargs["grammar_barrier"],
            worker.target_worker.sampling_barrier,
        )
        self.assertTrue(runtime.pending)
        stock_result = GenerationBatchResult()
        worker._decode_idle_result = Mock(
            side_effect=lambda **kwargs: runtime.events.append("stock") or stock_result
        )
        batch.serve = False
        batch.forward_mode = ForwardMode.IDLE
        self.assertIs(worker.forward_batch_generation(batch), stock_result)
        dispatch.finish_previous_round()
        self.assertFalse(runtime.pending)
        self.assertEqual(runtime.events.count("join"), 1)
        self.assertEqual(runtime.events[-2:], ["join", "stock"])

    def test_same_scheduler_facts_agree_despite_rank_local_state_and_tensors(self):
        policies = [
            mod.DSparkAdmission(batch_sizes=frozenset({2, 4})),
            mod.DSparkAdmission(
                batch_sizes=frozenset({2, 4}),
                sampled_batch_sizes=frozenset({2}),
                features=mod.ADMISSION_FEATURES,
                require_cuda_graph=True,
            ),
        ]
        observed = set()
        for (
            policy,
            bs,
            mode,
            graph,
            greedy,
            mixed,
            adjusted,
            logprobs,
        ) in itertools.product(
            policies,
            (1, 2, 4),
            (ForwardMode.DECODE, ForwardMode.IDLE, ForwardMode.EXTEND),
            (False, True),
            (False, True),
            (False, True),
            (False, True),
            (False, True),
        ):
            decisions = []
            for rank in range(4):
                batch = _batch(
                    seq_lens=torch.full((bs,), rank * 17),
                    forward_mode=mode,
                    can_run_decode_cuda_graph=graph,
                    return_logprob=logprobs,
                    rank=rank,
                    pending=bool(rank % 2),
                )
                batch.sampling_info.facts = SamplingFacts(
                    all_greedy=greedy,
                    any_greedy=greedy or mixed,
                    penalties=adjusted,
                )
                with get_parallel().override(tp_rank=rank):
                    decisions.append(policy.admits(batch))
            self.assertEqual(decisions, [decisions[0]] * 4)
            observed.add(decisions[0])
        self.assertEqual(observed, {False, True})

    def test_dispatch_copies_mutable_build_sets_before_agreement(self):
        # Later build mutation must not change an already agreed capability.
        sizes = {2}
        offered = mod.DSparkAdmission(batch_sizes=sizes)
        dispatch = mod.DSparkDispatch(
            SimpleNamespace(admission=offered),
            mod.DSparkBinding(_Worker(), frozenset()),
        )
        sizes.add(4)
        self.assertTrue(dispatch.admission.admits(_batch()))
        self.assertFalse(dispatch.admission.admits(_batch(seq_lens=torch.zeros(4))))
        self.assertEqual(dispatch.admission.batch_sizes, frozenset({2}))
        self.assertIsInstance(dispatch.admission.batch_sizes, frozenset)
        with self.assertRaises(AttributeError):
            dispatch.admission.require_cuda_graph = True


if __name__ == "__main__":
    unittest.main()
