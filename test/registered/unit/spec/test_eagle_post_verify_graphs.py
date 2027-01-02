"""SGLang's post-verify graphs (SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH).

On CPU: the switch alone turns them on for every verify of a setup they can run,
only batches a graph can reproduce take them, a KV pool with c128 draft states never
reaches them, and with them on the graphs and the eager verify draw the forced
acceptance lengths from one rank-identical stream; without them the eager verify
draws from the global CPU RNG as before. On a GPU, at batch sizes up to 64:
every round's outputs, eager warm-ups and graph replays alike, must equal bitwise
what SGLang's eager sampling gives on the same inputs, greedy and with forced
acceptance, and stay unchanged through the next round; rounds that run eagerly in
between draw from the same forced-length generator onto the device, so they take
the fused chain a replay takes and accept the forced lengths. With the NVIDIA
megakernel's fused chain acceptance, eagle_sample's tail (greedy check, injected
acceptance, accept lengths) must leave every output bitwise as the unfused tail does,
greedy, compact top-k and dense sampled, at batch sizes up to 64, and the graphs must
still match eager sampling. A round's outputs must survive the next round's replay,
and the async host copy must read the round it was handed."""

import gc
import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import torch

from sglang.kernels.ops.speculative.eagle import prepare_verify_commit_outputs
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import (
    eagle_post_verify_graphs,
    eagle_utils,
    eagle_worker_common,
    spec_utils,
)
from sglang.srt.speculative.eagle_post_verify_graphs import (
    _MAX_POST_VERIFY_STATES,
    _MAX_UNPRESIZED_POST_VERIFY_STATES,
    EaglePostVerifyGraphs,
)
from sglang.srt.speculative.eagle_utils import eagle_sample
from sglang.srt.speculative.spec_utils import simulated_acc_len_generator
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="extra-a", runner_config="1-gpu-small")

TOKENS = 7
VOCAB = 257
BATCH_SIZES = (1, 3, 16, 64)
# FlashInfer's top-k reads each logits row in 16-byte vectors
SAMPLED_VOCAB = 512
TOP_K = 20
# eager warm-ups, the capture of each slot, then replays of both slots
ROUNDS = 2 * eagle_post_verify_graphs._NUM_WARMUP + 4


def _target_worker():
    return SimpleNamespace(
        model_runner=SimpleNamespace(watermark=None),
        random_seed=11,
        device="cpu",
        sampling_barrier=None,
    )


def _worker(*, switch, cuda=True, topk=1, dp_attention=False):
    """init_eagle_verify_runtime state with
    SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH set to switch, on a CUDA host with a
    chain draft and no DP attention unless the arguments say otherwise."""
    target_worker = _target_worker()
    parallel = SimpleNamespace(attn_dp_enabled=dp_attention, pp_size=1)
    with (
        envs.SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH.override(switch),
        patch.object(eagle_worker_common, "_is_cuda", cuda),
        patch.object(eagle_worker_common, "get_parallel", return_value=parallel),
    ):
        hooks, post_verify_graphs, simulated_acc_len_rng = (
            eagle_worker_common.init_eagle_verify_runtime(
                target_worker,
                topk=topk,
                enable_post_verify_graphs=True,
            )
        )
    return SimpleNamespace(
        _speculative_runtime_hooks=hooks,
        _post_verify_graphs=post_verify_graphs,
        _simulated_acc_len_rng=simulated_acc_len_rng,
        target_worker=target_worker,
        # the rest of what run_eagle_worker_verify hands run_eagle_verify
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        plan_stream=None,
        plan_stream_ctx=None,
        topk=topk,
        speculative_num_draft_tokens=7,
        device="cpu",
    )


def _verify_kwargs(worker):
    """What run_eagle_worker_verify hands run_eagle_verify."""
    with patch.object(eagle_worker_common, "run_eagle_verify") as run_eagle_verify:
        eagle_worker_common.run_eagle_worker_verify(
            worker,
            batch=None,
            post_verify_graphs=worker._post_verify_graphs,
            simulated_acc_len_rng=worker._simulated_acc_len_rng,
        )
    return run_eagle_verify.call_args.kwargs


def _eager_length(generator):
    """The forced acceptance length SGLang's eager verify draws for one round."""
    correct = torch.zeros(1, dtype=torch.int32)
    spec_utils.generate_simulated_accept_index(
        accept_index=torch.zeros((1, 7), dtype=torch.int32),
        predict=torch.zeros(7, dtype=torch.int32),
        num_correct_drafts=correct,
        candidates=None,
        target_predict=None,
        bs=1,
        spec_steps=6,
        simulate_acc_len=4.8,
        simulate_acc_method="match-expected",
        simulate_acc_token_mode="fixed",
        generator=generator,
    )
    return int(correct) + 1


@contextmanager
def _graph_capture(stream):
    # one rank: nothing collective to set up for the capture
    yield SimpleNamespace(stream=stream)


def _round(bs, generator, vocab=VOCAB):
    """A chain verify round whose drafts follow the target's argmax for a random
    prefix of each request."""
    logits = torch.randn(bs * TOKENS, vocab, device="cuda", generator=generator)
    target = logits.argmax(-1).view(bs, TOKENS)
    drafts = torch.randint(0, vocab, (bs, TOKENS), device="cuda", generator=generator)
    keep = torch.randint(0, TOKENS, (bs, 1), device="cuda", generator=generator)
    cols = torch.arange(TOKENS - 1, device="cuda")
    drafts[:, 1:] = torch.where(cols < keep, target[:, :-1], drafts[:, 1:])
    next_token = torch.arange(1, TOKENS + 1, device="cuda")
    next_token[-1] = -1
    verify_input = SimpleNamespace(
        topk=1,
        tree_topk=1,
        draft_probs=None,
        draft_token=drafts.flatten(),
        draft_token_num=TOKENS,
        max_tree_depth=TOKENS,
        retrieve_index=torch.arange(bs * TOKENS, device="cuda").view(bs, TOKENS),
        retrieve_next_token=next_token.expand(bs, TOKENS).contiguous(),
        retrieve_next_sibling=torch.full((bs, TOKENS), -1, device="cuda"),
    )
    batch = SimpleNamespace(
        device="cuda",
        forward_mode=ForwardMode.TARGET_VERIFY,
        seq_lens=torch.randint(16, 512, (bs,), device="cuda", generator=generator),
        req_pool_indices=torch.randperm(bs, device="cuda", generator=generator),
        sampling_info=SimpleNamespace(
            facts=SamplingFacts(all_greedy=True),
            penalties=None,
            logit_bias=None,
            sampling_seeds=None,
            watermark=None,
            temperatures=None,
            top_ks=None,
            top_ps=None,
        ),
        hisparse_coordinator=None,
        mamba_track_indices=None,
        tree_cache=SimpleNamespace(page_size=64),
        return_logprob=False,
    )
    return batch, verify_input, logits


def _eager(batch, verify_input, logits, sim_rng, graphs=None):
    """SGLang's eager verify of one round; with graphs, as run_eagle_verify gives a
    round they do not replay its forced length."""
    sim_len = (
        None
        if graphs is None
        else graphs.eager_simulated_accept_length(
            max_tree_depth=verify_input.max_tree_depth, device=logits.device
        )
    )
    logits = logits.clone()
    predict, accept_lens, accept_index = eagle_sample(
        verify_input,
        batch,
        SimpleNamespace(next_token_logits=logits, next_token_logits_layout=None),
        logits,
        batch.sampling_info,
        watermark=False,
        simulated_acc_len=sim_len,
        simulated_acc_len_rng=sim_rng,
    )
    new_seq_lens, bonus_tokens, _, _ = prepare_verify_commit_outputs(
        predict, accept_index, accept_lens, batch.seq_lens, num_draft_tokens=TOKENS
    )
    return predict, accept_lens, accept_index, new_seq_lens, bonus_tokens


class TestPostVerifyGraphs(CustomTestCase):
    def setUp(self):
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def test_the_pool_is_presized_for_the_largest_batch_when_memory_allows(self):
        """Two fp32 sampling buffers of the largest batch plus the margin, and only with
        that much plus the spare free: otherwise 0 and the pool grows per key as on main.
        A reserved segment that holds them already takes no free reading."""
        graphs = _worker(switch=True)._post_verify_graphs._graphs
        self.assertIsNotNone(graphs.presize)
        shape = dict(
            max_requests=128, tokens_per_request=4, vocab=248320, num_buffers=2
        )
        nbytes = eagle_post_verify_graphs.pool_presize_bytes(
            **shape, reserved=0, free_bytes=lambda: 1 << 40
        )
        self.assertEqual(
            nbytes, 2 * 128 * 4 * 248320 * 4 + eagle_post_verify_graphs._PRESIZE_MARGIN
        )
        enough = nbytes + eagle_post_verify_graphs._PRESIZE_SPARE
        for reserved, free_bytes, want in (
            (0, enough, nbytes),
            (nbytes - 1, enough, nbytes),
            (0, enough - 1, 0),
            (nbytes, None, 0),
        ):
            self.assertEqual(
                eagle_post_verify_graphs.pool_presize_bytes(
                    **shape, reserved=reserved, free_bytes=lambda: free_bytes
                ),
                want,
            )

    def test_allocator_settings_that_do_not_split_the_presize_skip_it(self):
        """Expandable segments already keep the pool small, and under max_split_size_mb
        the presized block would never be split: both keep main's pool. Unset presizes."""
        graphs = _worker(switch=True)._post_verify_graphs
        graphs._target_worker.model_runner.decode_cuda_graph_capture_bs = [1, 8]
        slot = SimpleNamespace(
            facts=SamplingFacts(all_greedy=False),
            num_requests=2,
            tokens_per_request=TOKENS,
            sampled_vocab=VOCAB,
            max_top_k=None,
            logits_layout=None,
        )
        unset = {"PYTORCH_CUDA_ALLOC_CONF": "", "PYTORCH_ALLOC_CONF": ""}
        for conf in (
            {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            {"PYTORCH_ALLOC_CONF": "Expandable_Segments: true"},
            {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512"},
        ):
            with (
                patch.dict(os.environ, {**unset, **conf}),
                patch.object(torch.cuda, "mem_get_info") as mem_get_info,
            ):
                self.assertEqual(graphs._pool_presize_bytes(slot, 0), 0)
            mem_get_info.assert_not_called()
        with (
            patch.dict(os.environ, unset),
            patch.object(torch.cuda, "empty_cache", side_effect=StopIteration),
        ):
            with self.assertRaises(StopIteration):  # went on to size the presize
                graphs._pool_presize_bytes(slot, 0)

    def test_a_sharded_key_presizes_for_the_vocabulary_its_body_samples(self):
        """A sharded body that gathers samples over the full vocabulary and keeps the
        gathered fp32 logits in the pool: three full-vocabulary buffers, not shard ones.
        A dense body reads its logits outside the pool (two); a shard-local one reports 0.
        Compact top-k takes four on SM10x (the clusters top-k), none elsewhere."""
        from sglang.srt.layers.logits_layout import LogitsLayout
        from sglang.srt.speculative.sharded_verify import VocabShard

        vocab = 4 * VOCAB  # four ranks of VOCAB columns each
        shard = VocabShard(start=0, valid=VOCAB, vocab_size=vocab)
        sharded = LogitsLayout(kind="vocab", vocab=shard)
        staged = (
            "draft_tokens",
            "retrieve_index",
            "retrieve_next_token",
            "retrieve_next_sibling",
            "seq_lens",
            "req_pool_indices",
            "temperatures",
        )
        slot = SimpleNamespace(
            staged={name: torch.zeros(1) for name in staged},
            unused_sampling_tensor=torch.empty(0),
            facts=SamplingFacts(all_greedy=False),
            num_requests=2,
            tokens_per_request=TOKENS,
            max_tree_depth=TOKENS,
            device="cpu",
            return_logprob=False,
            max_top_k=None,
        )

        def sample(gather):
            def fake(verify_view, batch, logits_output, *args, **kwargs):
                if gather:
                    logits_output.gather_vocab_shard()
                return None, None, None

            return fake

        with (
            patch(
                "sglang.srt.layers.logits_layout.gather_full_logits",
                lambda logits, shard, group, softcap=None: torch.zeros(
                    logits.shape[0], vocab
                ),
            ),
            patch(
                "sglang.srt.layers.logits_layout.get_parallel",
                return_value=SimpleNamespace(tp_group=None),
            ),
        ):
            for logits_layout, width, gather, want in (
                (None, vocab, False, vocab),
                (sharded, VOCAB, False, 0),
                (sharded, VOCAB, True, vocab),
            ):
                slot.logits_layout = logits_layout
                slot.logits = torch.zeros(2 * TOKENS, width)
                with patch.object(
                    eagle_post_verify_graphs, "eagle_sample", sample(gather)
                ):
                    sampled_vocab = eagle_post_verify_graphs._sample(slot, None)[3]
                self.assertEqual(sampled_vocab, want)

        graphs = _worker(switch=True)._post_verify_graphs
        graphs._target_worker.model_runner.decode_cuda_graph_capture_bs = [1, 8]
        buffer = 8 * TOKENS * vocab * 4  # one fp32 buffer of the largest batch
        with (
            patch.dict(
                os.environ, {"PYTORCH_CUDA_ALLOC_CONF": "", "PYTORCH_ALLOC_CONF": ""}
            ),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch.cuda, "mem_get_info", return_value=(1 << 40, 1 << 40)),
        ):
            for logits_layout, max_top_k, major, num_buffers in (
                (sharded, None, 9, 3),
                (None, None, 9, 2),
                (None, TOP_K, 10, 4),
                (sharded, TOP_K, 10, 5),
                (sharded, TOP_K, 9, 1),
                (None, TOP_K, 9, 0),
            ):
                slot.logits_layout, slot.sampled_vocab = logits_layout, sampled_vocab
                slot.max_top_k = max_top_k
                want = num_buffers * buffer + eagle_post_verify_graphs._PRESIZE_MARGIN
                with patch.object(
                    torch.cuda, "get_device_capability", return_value=(major, 0)
                ):
                    self.assertEqual(
                        graphs._pool_presize_bytes(slot, 0), want if num_buffers else 0
                    )

    def test_pool_presize_is_a_high_water_mark_inside_each_capture(self):
        """Each capture asks for its key's largest-batch scratch against the largest
        segment reserved, before its body, and reserves only past it; once the bound is
        main's, the pool grows per key anyway and no capture asks."""
        events = []
        graphs = eagle_post_verify_graphs._PostVerifyGraphs(
            body=lambda slot: (
                events.append(("body", slot.num_requests)) or (torch.zeros(1),)
            ),
            commit=lambda slot, outputs: None,
            sim_rng=torch.Generator(),
        )
        need = {2: 0, 3: 8192, 5: 4096, 4: 16384, 9: 16384, 6: 1 << 20}
        graphs.presize = lambda slot, reserved: (
            events.append(("size", slot.num_requests, reserved))
            or (need[slot.num_requests] if need[slot.num_requests] > reserved else 0)
        )
        native_empty = torch.empty

        def empty(*args, **kwargs):
            if kwargs.get("dtype") is torch.uint8:
                events.append(("presize", args[0]))
            return native_empty(*args, **kwargs)

        @contextmanager
        def graph(*args, **kwargs):
            events.append(("capture",))
            yield

        cuda = torch.cuda
        with (
            patch.object(cuda, "graph_pool_handle", return_value="pool"),
            patch.object(cuda, "Stream", MagicMock),
            patch.object(cuda, "Event", MagicMock),
            patch.object(cuda, "CUDAGraph", MagicMock),
            patch.object(cuda, "current_stream", MagicMock()),
            patch.object(cuda, "graph", graph),
            patch.object(torch, "empty", empty),
            patch(
                "sglang.srt.distributed.parallel_state.graph_capture", _graph_capture
            ),
        ):
            for bs in (2, 3, 5, 4, 9, 6):
                if bs == 6:
                    graphs._max_states = _MAX_UNPRESIZED_POST_VERIFY_STATES
                graphs._capture(
                    SimpleNamespace(
                        num_requests=bs, device="cpu", outputs=(torch.zeros(1),)
                    )
                )
        self.assertEqual(
            events,
            [
                ("size", 2, 0),
                ("capture",),
                ("body", 2),
                ("capture",),
                ("size", 3, 0),
                ("capture",),
                ("presize", 8192),
                ("body", 3),
                ("capture",),
                ("size", 5, 8192),
                ("capture",),
                ("body", 5),
                ("capture",),
                ("size", 4, 8192),
                ("capture",),
                ("presize", 16384),
                ("body", 4),
                ("capture",),
                ("size", 9, 16384),
                ("capture",),
                ("body", 9),
                ("capture",),
                ("capture",),
                ("body", 6),
                ("capture",),
            ],
        )

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_automatic_gc_stays_off_through_both_captures(self):
        """Automatic GC is off while the main and the commit graph capture, since a
        collection can destroy an older graph mid-capture, and is back as it was after."""
        seen = []
        graphs = eagle_post_verify_graphs._PostVerifyGraphs(
            body=lambda slot: seen.append(gc.isenabled()) or (slot.outputs[0] + 1,),
            commit=lambda slot, outputs: seen.append(gc.isenabled()),
            sim_rng=torch.Generator(),
        )
        self.addCleanup(gc.enable if gc.isenabled() else gc.disable)
        with (
            torch.cuda.stream(torch.cuda.Stream()),
            patch(
                "sglang.srt.distributed.parallel_state.graph_capture", _graph_capture
            ),
        ):
            for enabled in (True, False):
                (gc.enable if enabled else gc.disable)()
                seen.clear()
                slot = SimpleNamespace(
                    num_requests=1,
                    facts=SamplingFacts(all_greedy=True),
                    max_top_k=None,
                    sampled_vocab=0,
                    device="cuda",
                    outputs=(torch.zeros(1, device="cuda"),),
                )
                graphs._capture(slot)
                self.assertEqual(seen, [False, False])
                self.assertEqual(gc.isenabled(), enabled)

    def test_forced_lengths_are_one_stream_with_the_graphs_and_unchanged_without(self):
        """With the post-verify graphs on, they and the eager verify draw each round's
        forced length from the worker's one generator, seeded from the server seed:
        every rank forces the same lengths, whichever path each round took and
        whatever else used its global RNG. Without them the eager verify draws from
        the global CPU RNG exactly as before."""

        def lengths(paths, global_seed):
            worker = _worker(switch=True)
            rng = worker._simulated_acc_len_rng
            self.assertIs(_verify_kwargs(worker)["simulated_acc_len_rng"], rng)
            graphs = worker._post_verify_graphs._graphs
            # the draw a graph round makes, without its pinned ring on a CPU host
            graphs._sim_host = [torch.zeros(1, dtype=torch.int64) for _ in range(4)]
            graphs._sim_done = [None] * 4
            torch.manual_seed(global_seed)  # this rank's global RNG
            drawn = []
            for path in paths:
                torch.rand(3)  # other uses of the global RNG
                if path == "graph":
                    drawn.append(int(graphs._draw_sim_len(7)[0][0]))
                else:
                    drawn.append(_eager_length(rng))
            return drawn

        with (
            patch.object(spec_utils, "SIMULATE_ACC_LEN", 4.8),
            patch.object(spec_utils, "SIMULATE_ACC_METHOD", "match-expected"),
        ):
            all_graph = lengths(["graph"] * 48, global_seed=1)
            all_eager = lengths(["eager"] * 48, global_seed=2)
            mixed = lengths(["graph", "eager", "eager"] * 16, global_seed=3)
        self.assertEqual(set(all_graph), {4, 5})
        self.assertEqual(all_eager, all_graph)
        self.assertEqual(mixed, all_graph)
        server_seeded = simulated_acc_len_generator(11)
        self.assertEqual(all_graph, [_eager_length(server_seeded) for _ in range(48)])

        self.assertIsNone(
            _verify_kwargs(_worker(switch=False))["simulated_acc_len_rng"]
        )
        torch.manual_seed(3)
        drawn = [_eager_length(None) for _ in range(32)]
        state = torch.get_rng_state()
        torch.manual_seed(3)
        weight = 4.8 - 4
        probs = torch.tensor([1.0 - weight, weight])
        before = [4 + int(torch.multinomial(probs, num_samples=1)) for _ in range(32)]
        self.assertEqual(drawn, before)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_a_packed_verify_result_is_one_buffer_holding_the_stock_values(self):
        """With SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST a sampled verify result goes to
        the TP group in one broadcast: predict, accept_index and num_correct_drafts
        must be views of one buffer, in order, starting from the values the
        unpacked tensors start from."""
        kw = dict(rows=14, bs=2, depth=7, device="cpu")
        stock = eagle_utils._verify_outputs(packed=False, **kw)
        *views, buffer = eagle_utils._verify_outputs(packed=True, **kw)
        self.assertIsNone(stock[3])
        for got, want in zip(views[:2], stock[:2]):
            self.assertTrue(torch.equal(got, want))
        offset = 0
        for view in views:
            self.assertEqual(view.data_ptr(), buffer.data_ptr() + 4 * offset)
            offset += view.numel()
        self.assertEqual(offset, buffer.numel())

    def test_one_launch_load_stages_what_the_per_dtype_copies_stage(self):
        """With SGLANG_OPT_SPEC_POST_VERIFY_ONE_LAUNCH_LOAD a round's inputs and its forced length go to
        one copy plan; without it, or when the plan refuses the layout, the
        per-dtype copies stage the same values."""
        inputs = {
            "draft_tokens": torch.arange(14),
            "seq_lens": torch.tensor([17, 40]),
            "temperatures": torch.rand(2, 1),
        }
        sim_len = torch.tensor([3])
        for plan_mode in ("off", "accepts", "refuses"):
            calls = []

            def plan(dsts, srcs, accepts=plan_mode == "accepts"):
                calls.append(len(dsts))
                for dst, src in zip(dsts, srcs) if accepts else ():
                    dst.copy_(src)
                return accepts

            staged = {name: torch.zeros_like(src) for name, src in inputs.items()}
            staged["sim_accept_len"] = torch.zeros(1, dtype=torch.int64)
            slot = SimpleNamespace(
                staged=staged, load_plan=None if plan_mode == "off" else plan
            )
            eagle_post_verify_graphs._PostVerifyGraphs._load(slot, inputs, sim_len)
            with self.subTest(plan=plan_mode):
                self.assertEqual(calls, [] if plan_mode == "off" else [4])
                for name, src in inputs.items():
                    self.assertTrue(torch.equal(staged[name], src), name)
                self.assertEqual(int(staged["sim_accept_len"]), 3)


class TestCompactVerifyDefault(CustomTestCase):
    def test_aiter_rejection_sampling_takes_the_top_k_support_unless_switched_off(
        self,
    ):
        """Rejection sampling verifies on the top-k support by default on the AITER
        path, and keeps the dense branch off it or with the switch set off."""
        reqs = [
            SimpleNamespace(sampling_params=SimpleNamespace(top_k=k)) for k in (20, 64)
        ]
        batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY, reqs=reqs)
        spec = SimpleNamespace(speculative_use_rejection_sampling=True)
        limit = SimpleNamespace(_SPARSE_TOP_K_LIMIT=128)
        with (
            patch.dict("sys.modules", {"sglang.srt.speculative.uno_utils": limit}),
            patch.object(eagle_utils, "get_spec", return_value=spec),
            patch.object(eagle_utils, "_COMPACT_VERIFY_SAMPLING", False),
            patch.object(eagle_utils, "_COMPACT_VERIFY_SAMPLING_SET", False),
        ):
            with patch.object(eagle_utils, "_use_aiter", False):
                self.assertIsNone(eagle_utils.compact_verify_max_top_k(batch))
            with patch.object(eagle_utils, "_use_aiter", True):
                self.assertEqual(eagle_utils.compact_verify_max_top_k(batch), 64)
                with patch.object(eagle_utils, "_COMPACT_VERIFY_SAMPLING_SET", True):
                    self.assertIsNone(eagle_utils.compact_verify_max_top_k(batch))


class TestCheckpointHookGraphWiring(CustomTestCase):
    def test_worker_binds_before_graph_setup_and_passes_the_same_hooks_to_eager(self):
        hooks = SimpleNamespace(checkpoint_commit=lambda view: True)
        with patch.object(
            eagle_worker_v2, "bind_eagle_runtime_hooks", return_value=hooks
        ) as bind:
            worker = _worker(switch=True)
        bind.assert_called_once_with(worker.target_worker, supports_sharded_verify=True)
        self.assertIs(worker._post_verify_graphs._speculative_runtime_hooks, hooks)
        self.assertIs(_verify_kwargs(worker)["speculative_runtime_hooks"], hooks)

    def test_half_constructed_workers_and_graphs_keep_the_stock_checkpoint(self):
        from sglang.srt.speculative.ngram_worker import NGRAMWorker

        # The class default is what a worker that skipped __init__ reads.
        for cls in (eagle_worker_v2.EAGLEWorkerV2, NGRAMWorker):
            with self.subTest(cls=cls.__name__):
                self.assertIs(
                    cls._speculative_runtime_hooks,
                    eagle_worker_v2.STOCK_SPECULATIVE_RUNTIME_HOOKS,
                )
                self.assertIsNone(cls._speculative_runtime_hooks.checkpoint_commit)

    def test_graph_commit_hands_the_staged_slots_to_the_bound_callback(self):
        from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as op

        spec_state = SimpleNamespace(
            temporal=torch.zeros((1, 4, 1, 16, 16), dtype=torch.bfloat16),
            replayssm_d=torch.zeros((1, 4, 1, 16, 16), dtype=torch.bfloat16),
            replayssm_k=torch.zeros((1, 4, 1, 16, 16), dtype=torch.bfloat16),
            replayssm_g=torch.zeros((1, 4, 1, 16)),
            replayssm_rawv=None,
            replayssm_rawk=None,
        )
        pool = SimpleNamespace(
            verify_scratch_by_request_unit=False,
            replayssm_spec_fold=False,
            replayssm_is_mamba2=False,
            replayssm_is_kda=False,
            replayssm_cache_base=torch.zeros(4, dtype=torch.int32),
            replayssm_spec_write_pos=torch.zeros(4, dtype=torch.int32),
            replayssm_is_flush=torch.zeros(4, dtype=torch.int8),
            get_speculative_mamba2_params_all_layers=lambda: spec_state,
        )
        target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model_config=None,
                model=torch.nn.Module(),
                attn_backend=SimpleNamespace(
                    replayssm_dispatcher=op.GDNReplaySSMDispatcher
                ),
                token_to_kv_pool=SimpleNamespace(
                    layer_router=SimpleNamespace(part_view=lambda part: pool)
                ),
            )
        )
        views = []

        def owned_commit(view):
            views.append(view)
            raise RuntimeError("owned commit failed")

        graphs = EaglePostVerifyGraphs(
            target_worker=target_worker,
            simulated_acc_len_rng=simulated_acc_len_generator(0),
            speculative_runtime_hooks=SimpleNamespace(checkpoint_commit=owned_commit),
        )
        slot = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            staged={
                "seq_lens": torch.tensor([5, 9]),
                "req_pool_indices": torch.tensor([0, 1]),
                "state_slots": torch.tensor([3, 1], dtype=torch.int32),
                "request_units": torch.tensor([2, 0], dtype=torch.int32),
            },
            tree_cache=None,
            tokens_per_request=TOKENS,
        )
        accept_lens = torch.tensor([2, 1], dtype=torch.int32)
        steps = (torch.tensor([1, 0]), None)
        outputs = (None, accept_lens, torch.tensor([[0, 1], [7, -1]]))
        outputs += (None, None, None, steps)
        with (
            patch.object(spec_utils, "mambaish_config", return_value=True),
            # the cursor advance is a Triton launch; the callback runs right after it
            patch.object(op, "commit_gdn_replayssm_spec"),
            self.assertRaisesRegex(RuntimeError, "owned commit failed"),
        ):
            graphs._commit(slot, outputs)
        (view,) = views
        self.assertIs(view.checkpoint, spec_state.temporal)
        self.assertEqual(view.state_indices.tolist(), [3, 1])
        self.assertEqual(view.history_indices.tolist(), [2, 0])
        self.assertIs(view.accepted_lengths, accept_lens)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestPostVerifyGraphsMatchEager(CustomTestCase):
    def setUp(self):
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def _check(self, *, sim_acc_len, fused=False):
        # the worker's forced lengths, drawn by its graphs and its eager rounds alike;
        # the all-eager reference draws the same stream from its own generator
        worker_rng = simulated_acc_len_generator(0)
        reference_rng = simulated_acc_len_generator(0)
        graphs = EaglePostVerifyGraphs(
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    watermark=None,
                    model_config=None,
                    decode_cuda_graph_capture_bs=list(BATCH_SIZES),
                )
            ),
            simulated_acc_len_rng=worker_rng,
        )
        generator = torch.Generator(device="cuda").manual_seed(0)
        stream = torch.cuda.Stream()
        forced = []
        with (
            torch.cuda.stream(stream),
            patch.object(spec_utils, "SIMULATE_ACC_LEN", sim_acc_len),
            patch.object(spec_utils, "SIMULATE_ACC_METHOD", "match-expected"),
            patch.object(spec_utils, "SIMULATE_ACC_TOKEN_MODE", "real-draft-token"),
            patch.object(spec_utils, "commit_mamba_states_after_verify"),
            # a model without recurrent state stages no state slots
            patch.object(
                eagle_post_verify_graphs, "mambaish_config", return_value=None
            ),
            patch(
                "sglang.srt.distributed.parallel_state.graph_capture", _graph_capture
            ),
            patch.object(eagle_utils, "_fused_accept_enabled", return_value=fused),
            patch.object(
                eagle_utils,
                "verify_tree_greedy_func",
                wraps=eagle_utils.verify_tree_greedy_func,
            ) as tree_kernel,
        ):
            for bs in BATCH_SIZES:
                # the verify graph's logits buffer: one per batch size, refilled
                logits_buf = torch.empty(bs * TOKENS, VOCAB, device="cuda")
                previous = None
                # every third round runs eagerly, as when its verify ran without a graph
                for i in range(ROUNDS * 3 // 2):
                    batch, verify_input, logits = _round(bs, generator)
                    logits_buf.copy_(logits)
                    with patch.object(
                        eagle_utils, "_fused_accept_enabled", return_value=False
                    ):
                        want = _eager(batch, verify_input, logits, reference_rng)
                    graphed = i % 3 != 2
                    tree_kernel.reset_mock()
                    got = graphs.run(
                        batch=batch,
                        verify_input=verify_input,
                        logits_output=SimpleNamespace(
                            next_token_logits=logits_buf,
                            next_token_logits_layout=None,
                        ),
                        can_run_cuda_graph=graphed,
                    )
                    graphs.join()
                    if graphed:
                        self.assertIsNotNone(got)
                    else:
                        self.assertIsNone(got)
                        got = _eager(batch, verify_input, logits, worker_rng, graphs)
                    rows = want[2].clamp(min=0).long()
                    with self.subTest(bs=bs, round=i):
                        if not graphed:
                            # the chain a replay takes, forced or not, not the tree
                            self.assertEqual(tree_kernel.called, not fused)
                        if sim_acc_len > 0:
                            # every request accepts the round's one forced length
                            self.assertTrue(torch.all(got[1] == got[1][0]))
                            forced.append(int(got[1][0]))
                        self.assertTrue(torch.equal(got[0][rows], want[0][rows]))
                        for name, g, w in zip(
                            ("accept_lens", "accept_index", "new_seq_lens", "bonus"),
                            got[1:5],
                            want[1:5],
                        ):
                            self.assertTrue(torch.equal(g, w), name)
                        # the host may still read a round's outputs in the next round
                        if previous is not None:
                            for kept, snapshot in zip(*previous):
                                self.assertTrue(torch.equal(kept, snapshot))
                    previous = (got[:5], [t.clone() for t in got[:5]])
        if sim_acc_len > 0:
            # match-expected: only the target's floor and ceiling, near it on average
            self.assertEqual(set(forced), {4, 5})
            self.assertAlmostEqual(sum(forced) / len(forced), sim_acc_len, delta=0.25)

    def test_greedy(self):
        self._check(sim_acc_len=-1.0)

    def test_forced_acceptance(self):
        self._check(sim_acc_len=4.8)

    def test_forced_acceptance_with_one_launch_load(self):
        # SGLANG_OPT_SPEC_POST_VERIFY_ONE_LAUNCH_LOAD: inputs and the pinned forced length in one launch
        with patch.object(eagle_post_verify_graphs, "_ONE_LAUNCH_LOAD", True):
            self._check(sim_acc_len=4.8)

    def test_fused_accept_greedy(self):
        self._check(sim_acc_len=-1.0, fused=True)


def _sampled(batch, *, generator):
    """The round's batch with T0.6 / top-k / top-p sampling on every request."""
    bs = len(batch.seq_lens)
    info = SimpleNamespace(**vars(batch.sampling_info))
    info.facts = msgspec.structs.replace(
        info.facts, all_greedy=False, need_top_k=True, need_top_p=True
    )
    info.temperatures = torch.full((bs, 1), 0.6, device="cuda")
    info.top_ks = torch.randint(2, TOP_K + 1, (bs,), device="cuda", generator=generator)
    info.top_ps = torch.full((bs,), 0.95, device="cuda")
    return SimpleNamespace(**{**vars(batch), "sampling_info": info})


# A vocabulary whose sampling scratch is large blocks, outside the small-block pool.
POOL_VOCAB = 32768
POOL_BATCH_SIZES = (1, 2, 4, 8, 16)
# The largest batch's fp32 [requests * tokens, vocab] buffer exceeds the presize margin.
TOP_K_TOP_P_POOL_VOCAB = 163840


def _temperature_sampled(batch):
    """The round's batch with temperature-1 sampling and no truncation on every request."""
    bs = len(batch.seq_lens)
    info = SimpleNamespace(**vars(batch.sampling_info))
    info.facts = SamplingFacts()
    info.temperatures = torch.ones((bs, 1), device="cuda")
    info.top_ks = torch.full((bs,), 1 << 30, dtype=torch.int32, device="cuda")
    info.top_ps = torch.ones((bs,), device="cuda")
    return SimpleNamespace(**{**vars(batch), "sampling_info": info})


def _pool_bytes(pool):
    return sum(
        seg["total_size"]
        for seg in torch.cuda.memory_snapshot()
        if tuple(seg.get("segment_pool_id", (0, 0))) == tuple(pool)
    )


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
@unittest.skipIf(
    eagle_post_verify_graphs.allocator_keeps_presize_unsplit(),
    "the allocator config keeps main's pool",
)
class TestPresizedPoolHoldsLaterKeys(CustomTestCase):
    """Presized at the first sampled capture, the graph pool takes later sampled keys of
    larger batches in that one segment, top-k with top-p too, and keeps the raised key
    bound; without the presize it grows with each and the bound falls back to main's."""

    def setUp(self):
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def _pool_bytes_per_key(self, *, presize, top_k_top_p=False):
        graphs = EaglePostVerifyGraphs(
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    watermark=None,
                    model_config=None,
                    decode_cuda_graph_capture_bs=list(POOL_BATCH_SIZES),
                )
            ),
            simulated_acc_len_rng=simulated_acc_len_generator(0),
        )
        if not presize:
            graphs._graphs.presize = None
        generator = torch.Generator(device="cuda").manual_seed(0)
        parallel = SimpleNamespace(
            tp_size=1,
            tp_group=SimpleNamespace(world_size=1),
            attn_tp_group=SimpleNamespace(world_size=1),
        )
        sizes = []
        with (
            torch.cuda.stream(torch.cuda.Stream()),
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            patch.object(spec_utils, "SIMULATE_ACC_LEN", -1.0),
            patch.object(spec_utils, "commit_mamba_states_after_verify"),
            patch.object(
                eagle_post_verify_graphs, "mambaish_config", return_value=None
            ),
            patch(
                "sglang.srt.distributed.parallel_state.graph_capture", _graph_capture
            ),
        ):
            vocab = TOP_K_TOP_P_POOL_VOCAB if top_k_top_p else POOL_VOCAB
            for bs in POOL_BATCH_SIZES:
                logits_buf = torch.empty(bs * TOKENS, vocab, device="cuda")
                for _ in range(ROUNDS):
                    batch, verify_input, logits = _round(bs, generator, vocab)
                    logits_buf.copy_(logits)
                    sampled = (
                        _sampled(batch, generator=generator)
                        if top_k_top_p
                        else _temperature_sampled(batch)
                    )
                    got = graphs.run(
                        batch=sampled,
                        verify_input=verify_input,
                        logits_output=SimpleNamespace(
                            next_token_logits=logits_buf,
                            next_token_logits_layout=None,
                        ),
                        can_run_cuda_graph=True,
                    )
                    graphs.join()
                    self.assertIsNotNone(got)
                sizes.append(_pool_bytes(graphs._graphs._pool))
        return sizes, graphs._graphs._max_states

    def test_later_keys_split_the_presized_segment(self):
        # each larger key's two sampling buffers are 3.5-28 MiB here
        presized, bound = self._pool_bytes_per_key(presize=True)
        self.assertLess(presized[-1] - presized[0], 8 << 20, presized)
        self.assertEqual(bound, _MAX_POST_VERIFY_STATES)
        grown, bound = self._pool_bytes_per_key(presize=False)
        self.assertGreater(grown[-1] - grown[0], 32 << 20, grown)
        self.assertEqual(bound, _MAX_UNPRESIZED_POST_VERIFY_STATES)

    def test_later_top_k_top_p_keys_split_the_presized_segment(self):
        """Top-p, then top-k renorm keep two vocab-wide buffers live, as presized; a
        third (the softmax kept through the top-k renorm) grew the pool per key."""
        presized, bound = self._pool_bytes_per_key(presize=True, top_k_top_p=True)
        self.assertLess(presized[-1] - presized[0], 8 << 20, presized)
        self.assertEqual(bound, _MAX_POST_VERIFY_STATES)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestSideStreamCommitWritesTheForwardSlots(CustomTestCase):
    """The side-stream mamba commit writes the verify forward's slots even when the
    request table is rewritten before it runs, eagerly and on graph replay."""

    ROWS, SLOTS, STEPS, WIDTH = 2, 12, 2, 4

    def setUp(self):
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def _backend(self, mapping, caches, by_request_unit):
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
            MambaAttnBackendBase,
        )
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace

        linear = MambaAttnBackendBase.__new__(MambaAttnBackendBase)
        linear.req_to_token_pool = SimpleNamespace(
            get_mamba_indices=lambda rows: mapping[rows]
        )
        linear._state_ids = IdSpace(key=("mamba", None))
        linear._request_ids = IdSpace(key=("request", None))
        linear.state_pool = SimpleNamespace(
            replayssm_is_kda=False,
            replayssm_is_mamba2=False,
            verify_scratch_by_request_unit=by_request_unit,
            get_speculative_mamba2_params_all_layers=lambda: caches,
        )
        linear.accept_count = None
        linear.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(part_view=lambda part: None)
        )
        hybrid = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
        hybrid.linear_attn_backend = linear
        return hybrid, linear

    def test_held_back_commit_after_row_reuse(self):
        self._check_held_back_commit(by_request_unit=False)

    def test_held_back_commit_reads_the_staged_request_units(self):
        """With verify scratch indexed by request unit, the commit reads each
        request's scratch at the unit its verify resolved (neither its row nor its
        batch position), after the next forward refilled the units and with the
        sink row poisoned, in the SSM and conv-window scatters alike."""
        self._check_held_back_commit(by_request_unit=True)

    def _check_held_back_commit(self, *, by_request_unit):
        from sglang.srt.speculative.eagle_post_verify_graphs import _PostVerifyGraphs

        rows, slots, steps, width = self.ROWS, self.SLOTS, self.STEPS, self.WIDTH
        device = "cuda"
        if by_request_unit:
            conv = [torch.zeros((1, slots, width, 3), device=device)]
            window = [torch.zeros((1, slots, steps, width, 3), device=device)]
        else:
            conv = [torch.empty(0, device=device)]
            window = [torch.empty(0, device=device)]
        caches = SimpleNamespace(
            temporal=torch.zeros((1, slots, width), device=device),
            intermediate_ssm=torch.zeros((1, slots, steps, width), device=device),
            intermediate_ssm_u=None,
            conv=conv,
            intermediate_conv_window=window,
        )
        mapping = torch.zeros(slots, dtype=torch.int32, device=device)
        hybrid, linear = self._backend(mapping, caches, by_request_unit)
        # The verify forward's metadata: per-forward buffers it refills.
        forward_slots = torch.zeros(rows, dtype=torch.int32, device=device)
        forward_units = torch.full((rows,), -1, dtype=torch.int32, device=device)
        linear.forward_metadata = SimpleNamespace(
            mamba_cache_indices=forward_slots,
            mamba_track_indices=None,
            request_units=forward_units if by_request_unit else None,
        )
        graphs = EaglePostVerifyGraphs(
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    model_config=None,
                    model=None,
                    attn_backend=hybrid,
                    runner_ids=SimpleNamespace(request_ids=lambda: linear._request_ids),
                    token_to_kv_pool=SimpleNamespace(
                        layer_router=SimpleNamespace(
                            part_view=lambda part: SimpleNamespace(
                                replayssm_spec_fold=False,
                                replayssm_is_mamba2=False,
                                verify_scratch_by_request_unit=by_request_unit,
                                replayssm_cache_base=None,
                            )
                        )
                    ),
                )
            ),
            simulated_acc_len_rng=simulated_acc_len_generator(0),
        )

        def body(slot):
            # Hold the side-stream commit back well past the table rewrite.
            torch.cuda._sleep(50_000_000)
            last = torch.full((rows,), steps - 1, dtype=torch.int64, device=device)
            accept_lens = last + 1
            accept_index = torch.zeros((rows, steps), dtype=torch.int64, device=device)
            return (None, accept_lens, accept_index, None, None, None, (last, None))

        post = _PostVerifyGraphs(body=body, commit=graphs._commit, sim_rng=None)
        schedule = torch.cuda.Stream()
        request_rows = torch.tensor([3, 7], device=device)
        stream = torch.cuda.Stream()
        with (
            torch.cuda.stream(stream),
            patch.object(eagle_post_verify_graphs, "mambaish_config", return_value=1),
            patch.object(spec_utils, "mambaish_config", return_value=1),
            # The request rows index fixed verify scratch, as pipeline stages do;
            # request-unit scratch reads the units instead.
            patch(
                "sglang.srt.layers.attention.linear.utils.pp_spec_stable_rows_enabled",
                return_value=True,
            ),
            patch(
                "sglang.srt.distributed.parallel_state.graph_capture", _graph_capture
            ),
        ):
            for i in range(ROUNDS):
                with self.subTest(round=i):
                    owner = torch.tensor([1 + i % 5, 6 + i % 5], device=device)
                    successor = owner + 1
                    # Neither a row (3, 7) nor a batch position (0, 1).
                    units = torch.tensor(
                        [10 - i % 2, 5 + i % 2], dtype=torch.int32, device=device
                    )
                    # The verify forward: its rows name `owner`, its metadata
                    # resolves them, and its scratch holds this round's states.
                    mapping[request_rows] = owner.int()
                    forward_slots.copy_(owner)
                    forward_units.copy_(units)
                    caches.temporal.zero_()
                    caches.intermediate_ssm.normal_()
                    windows = zip(caches.conv, caches.intermediate_conv_window)
                    windows = list(windows) if by_request_unit else []
                    for c, w in windows:
                        c.zero_()
                        w.normal_()
                        w[:, 0] = float("nan")
                    caches.intermediate_ssm[:, 0] = float("nan")
                    read_done = torch.cuda.Event()
                    read_done.record()
                    batch = SimpleNamespace(
                        forward_mode=ForwardMode.TARGET_VERIFY,
                        req_pool_indices=request_rows,
                        seq_lens=torch.tensor([9, 9], device=device),
                        mamba_track_indices=None,
                        sampling_info=SimpleNamespace(
                            facts=SamplingFacts(all_greedy=True)
                        ),
                        tree_cache=SimpleNamespace(page_size=4),
                    )
                    verify_input = SimpleNamespace(
                        draft_token=torch.zeros(4, dtype=torch.int64, device=device),
                        retrieve_index=torch.zeros((2, 2), device=device),
                        retrieve_next_token=torch.zeros((2, 2), device=device),
                        retrieve_next_sibling=torch.zeros((2, 2), device=device),
                    )
                    post.run(
                        key="round",
                        inputs=eagle_post_verify_graphs._post_verify_inputs(
                            batch, verify_input, graphs._verify_state_slots(batch)
                        ),
                        make_slot=lambda staged: SimpleNamespace(
                            num_requests=rows,
                            staged=staged,
                            forward_mode=batch.forward_mode,
                            tree_cache=batch.tree_cache,
                            tokens_per_request=steps,
                        ),
                        sim_max_len=steps,
                    )
                    # The next forward's preparation refills the metadata.
                    forward_slots.copy_(successor)
                    forward_units.fill_(2)
                    # The scheduler, released at the forward's read end: the
                    # requests finish and their rows go to new requests.
                    schedule.wait_event(read_done)
                    with torch.cuda.stream(schedule):
                        mapping[request_rows] = successor.int()
                    post.join()
                    torch.cuda.synchronize()
                    source = units.long() if by_request_unit else request_rows
                    expected = torch.zeros_like(caches.temporal)
                    expected[:, owner] = caches.intermediate_ssm[:, source, steps - 1]
                    torch.testing.assert_close(
                        caches.temporal, expected, rtol=0, atol=0
                    )
                    for c, w in windows:
                        expected = torch.zeros_like(c)
                        expected[:, owner] = w[:, source, steps - 1]
                        torch.testing.assert_close(c, expected, rtol=0, atol=0)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestRetainedOutputsSurviveTheNextReplay(CustomTestCase):
    """Round N's outputs sit outside the graph pool and survive round N+1's replay,
    of the other slot of the same key or of another key."""

    def setUp(self):
        from sglang.srt.speculative.eagle_post_verify_graphs import _PostVerifyGraphs

        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

        def body(slot):
            bs = slot.num_requests
            out = torch.empty(bs, dtype=torch.int32, device="cuda")
            # freed back to the graph pool when the capture ends
            scratch = torch.zeros(bs * 8192, dtype=torch.int32, device="cuda")
            torch.add(scratch[:bs], 7, out=out)
            return (out,)

        self.post = _PostVerifyGraphs(
            body=body,
            # the side-stream commit; allocates nothing
            commit=lambda slot, outputs: torch.cuda._sleep(1),
            sim_rng=None,
        )

    def _round(self, bs):
        return self.post.run(
            key=bs,
            inputs={"seq_lens": torch.zeros(bs, dtype=torch.int32, device="cuda")},
            make_slot=lambda staged: SimpleNamespace(num_requests=bs),
            sim_max_len=1,
        )[0]

    def _capture(self, bs):
        # eager warm-ups, then the capture of slot 0 and of slot 1
        for _ in range(2 * eagle_post_verify_graphs._NUM_WARMUP + 2):
            self._round(bs)

    def _assert_outside_the_graph_pool(self, tensor):
        # independent of where the allocator places a capture's tensors
        pool = self.post._pool
        segments = torch.cuda.memory_snapshot()
        self.assertTrue(any(s["segment_pool_id"] == pool for s in segments))
        ptr = tensor.data_ptr()
        (segment,) = [
            s for s in segments if s["address"] <= ptr < s["address"] + s["total_size"]
        ]
        self.assertNotEqual(
            segment["segment_pool_id"],
            pool,
            "a held output sits in the post-verify graph pool",
        )

    def _check(self, held_bs, next_bs):
        held = self._round(held_bs)  # round N
        self._assert_outside_the_graph_pool(held)
        torch.cuda.synchronize()
        self.assertEqual(held.tolist(), [7] * held_bs)
        self._round(next_bs)  # round N+1
        self.post.join()
        torch.cuda.synchronize()
        self.assertEqual(held.tolist(), [7] * held_bs)

    def _graphs(self):
        return (
            torch.cuda.stream(torch.cuda.Stream()),
            patch(
                "sglang.srt.distributed.parallel_state.graph_capture", _graph_capture
            ),
        )

    def test_other_slot_replay_keeps_the_held_outputs(self):
        stream, capture = self._graphs()
        with stream, capture:
            self._capture(8)
            self._round(8)  # slot 0, so round N replays slot 1
            self._check(8, 8)

    def test_another_keys_replay_keeps_the_held_outputs(self):
        stream, capture = self._graphs()
        with stream, capture:
            self._capture(8)
            self._capture(7)
            self._check(7, 8)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestAsyncHostCopyReadsItsOwnRound(CustomTestCase):
    """With the async D2H copy (Confidential Computing), every host copy of a sampled
    round reads the round it was handed, in the overlap loop's order."""

    BS = 8
    # no forwards between replays, so the race is far likelier than in serving;
    # enough rounds that main misread a copy on every run tried
    ROUNDS = 500

    def setUp(self):
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def test_async_host_copy_reads_the_round_it_was_handed(self):
        from sglang.srt.managers.async_d2h_copy_worker import AsyncD2HCopyWorker
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.utils import GenerationBatchResult, PinnedSmallD2HRing
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        bs = self.BS
        graphs = EaglePostVerifyGraphs(
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    watermark_state=None,
                    model_config=None,
                    decode_cuda_graph_capture_bs=[bs],
                )
            ),
            simulated_acc_len_rng=simulated_acc_len_generator(0),
        )
        generator = torch.Generator(device="cuda").manual_seed(0)
        forward_stream, copy_stream = torch.cuda.Stream(), torch.cuda.Stream()
        worker = AsyncD2HCopyWorker(torch.cuda)
        self.addCleanup(worker.shutdown)
        # what the scheduler's _copy_result_to_cpu reads, with CC on
        scheduler = SimpleNamespace(
            forward_stream=forward_stream,
            copy_stream=copy_stream,
            copy_stream_ctx=torch.cuda.stream(copy_stream),
            enable_async_d2h_copy=True,
            async_d2h_worker=worker,
            _fwd_to_copy_event=torch.cuda.Event(),
            _d2h_pinned_ring=PinnedSmallD2HRing(),
        )
        eagle_batch = SimpleNamespace(
            return_logprob=False,
            return_hidden_states=False,
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
        )
        parallel = SimpleNamespace(
            tp_size=1,
            tp_group=SimpleNamespace(world_size=1),
            attn_tp_group=SimpleNamespace(world_size=1),
        )

        def verify_round():
            outputs = graphs.run(
                batch=batch,
                verify_input=verify_input,
                logits_output=logits_output,
                can_run_cuda_graph=True,
            )
            graphs.join()
            return outputs

        misread = []

        def process(i, result, want):
            result.copy_done.synchronize()
            got = result.next_token_ids.tolist(), result.accept_lens.tolist()
            want = want[0].tolist(), want[1].tolist()
            if got != want:
                misread.append(
                    f"round {i}: accept_lens {got[1]}, want {want[1]}"
                    + ("" if got[0] == want[0] else "; predict differs")
                )

        with (
            torch.cuda.stream(forward_stream),
            patch.object(spec_utils, "commit_mamba_states_after_verify"),
            patch.object(
                eagle_post_verify_graphs, "mambaish_config", return_value=None
            ),
            patch(
                "sglang.srt.distributed.parallel_state.graph_capture", _graph_capture
            ),
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            # CC stages the host side pageable
            patch("sglang.srt.utils.device.is_confidential_compute", return_value=True),
        ):
            # one verify's logits and drafts, which every round samples anew
            batch, verify_input, logits = _round(bs, generator, vocab=SAMPLED_VOCAB)
            batch = _sampled(batch, generator=generator)
            logits_output = SimpleNamespace(
                next_token_logits=logits, next_token_logits_layout=None
            )
            # eager warm-ups, then the capture of each slot
            for _ in range(2 * eagle_post_verify_graphs._NUM_WARMUP + 2):
                verify_round()
            last = None
            for i in range(self.ROUNDS):
                # run_batch(N+1): its replay, then the hand-off of its result
                predict, accept_lens = verify_round()[:2]
                want = predict.clone(), accept_lens.clone()
                result = GenerationBatchResult(
                    next_token_ids=predict,
                    accept_lens=accept_lens,
                    copy_done=torch.cuda.Event(),
                )
                Scheduler._copy_result_to_cpu(scheduler, result, eagle_batch)
                # process_batch_result(N)
                if last is not None:
                    process(*last)
                last = i, result, want
            process(*last)
        self.assertFalse(
            misread, f"{len(misread)} of {self.ROUNDS} copies misread: {misread[:3]}"
        )


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestFusedAcceptMatchesUnfused(CustomTestCase):
    def test_fused_tail_matches_stock(self):
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)
        generator = torch.Generator(device="cuda").manual_seed(1)
        parallel = SimpleNamespace(
            tp_group=SimpleNamespace(world_size=1),
            attn_tp_group=SimpleNamespace(world_size=1),
        )
        with patch("sglang.srt.runtime_context.get_parallel", return_value=parallel):
            for sampled in (False, True):
                batch, verify_input, logits = _round(3, generator, vocab=SAMPLED_VOCAB)
                if sampled:
                    batch = _sampled(batch, generator=generator)
                outputs = []
                for fused in (False, True):
                    torch.manual_seed(7)
                    torch.cuda.manual_seed_all(7)
                    with patch.object(
                        eagle_utils, "_fused_accept_enabled", return_value=fused
                    ):
                        outputs.append(
                            _eager(
                                batch,
                                verify_input,
                                logits,
                                simulated_acc_len_generator(7),
                            )
                        )
                for stock, optimized in zip(*outputs):
                    self.assertTrue(torch.equal(stock, optimized))


if __name__ == "__main__":
    unittest.main()
