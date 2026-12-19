import unittest
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from sglang.srt.distributed.device_communicators.vocab_gather import NcclVocabGather
from sglang.srt.speculative.dspark_components import batch_sharded_verify as sharded
from sglang.srt.speculative.dspark_components.batch_sharded_verify import (
    _accept_coins,
    _gather_decisions,
    exchange_draft_logits,
    supports_batch_sharded_verify,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDSparkBatchShardedVerify(unittest.TestCase):
    def test_dispatch_boundaries(self):
        def eligible(
            bs,
            gamma,
            *,
            world=4,
            width=50016,
            dtype=torch.bfloat16,
            filtered=None,
            **changes,
        ):
            facts = dict(
                need_top_p=True,
                need_top_k=False,
                need_min_p=False,
                any_greedy=False,
                seeded=False,
                edits_logits=False,
            )
            facts.update(changes)
            info = SimpleNamespace(
                facts=SimpleNamespace(**facts),
                request_filtered_rows=filtered,
                vocab_size=200064,
            )
            gather = NcclVocabGather(SimpleNamespace(world_size=world))
            block = SimpleNamespace(
                greedy_draft=False,
                vocab_shard=SimpleNamespace(gather=gather),
                corrected_logits=torch.empty(
                    bs, gamma, width, dtype=dtype, device="meta"
                ),
            )
            return supports_batch_sharded_verify(
                bs=bs, gamma=gamma, draft_block=block, sampling_info=info
            )

        for gamma, minimum in ((3, 32), (7, 16)):
            with self.subTest(gamma=gamma):
                self.assertFalse(eligible(minimum - 1, gamma))
                self.assertTrue(eligible(minimum, gamma))
                self.assertTrue(eligible(minimum + 1, gamma))
        self.assertFalse(eligible(96, 5))
        for changes in (
            dict(world=8),
            dict(width=50015),
            dict(dtype=torch.float16),
            dict(filtered=object()),
            dict(need_top_p=False),
            dict(need_top_k=True),
            dict(need_min_p=True),
            dict(any_greedy=True),
            dict(seeded=True),
            dict(edits_logits=True),
        ):
            with self.subTest(changes=changes):
                self.assertFalse(eligible(96, 3, **changes))

    def test_transpose_and_restore(self):
        world, width = 4, 13
        for bs in (16, 17, 18, 19, 43, 96, 127, 192):
            for gamma in (3, 7):
                with self.subTest(bs=bs, gamma=gamma):
                    rows = (bs + world - 1) // world
                    logits = torch.arange(bs * gamma * world * width).reshape(
                        bs, gamma, world * width
                    )
                    # Sending a column view exercises non-contiguous input.
                    columns = logits.split(width, dim=-1)
                    padded = torch.cat((logits, logits[: rows * world - bs]))
                    lengths = torch.arange(bs, dtype=torch.int32) % (gamma + 1)
                    tokens = torch.arange(bs, dtype=torch.int64) + 170000
                    answers = torch.stack((lengths, tokens), dim=1)
                    for rank in range(world):
                        owned = slice(rank * rows, (rank + 1) * rows)

                        def exchange(out, data):
                            self.assertTrue(data.is_contiguous())
                            self.assertTrue(
                                torch.equal(data, padded.chunk(world, dim=-1)[rank])
                            )
                            received = torch.cat(padded[owned].chunk(world, dim=-1))
                            out.copy_(received)

                        def gather(data, dim):
                            self.assertEqual(dim, 0)
                            self.assertEqual(data.shape, (rows, 2))
                            self.assertTrue(
                                torch.equal(data[: len(answers[owned])], answers[owned])
                            )
                            return torch.nn.functional.pad(
                                answers, (0, 0, 0, rows * world - bs)
                            )

                        group = SimpleNamespace(
                            world_size=world,
                            rank_in_group=rank,
                            all_to_all_single=exchange,
                            all_gather=gather,
                        )
                        result = exchange_draft_logits(group, columns[rank], rows)
                        self.assertTrue(
                            torch.equal(result, logits[owned].flatten(0, 1))
                        )
                        decisions = _gather_decisions(
                            group, bs, rows, lengths[owned], tokens[owned]
                        )
                        for actual, expected in zip(
                            decisions, (lengths, tokens, torch.zeros_like(lengths))
                        ):
                            self.assertTrue(actual.is_contiguous())
                            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_local_graph_buckets_and_guards(self):
        from sglang.srt.speculative.dspark_components.batch_sharded_verify_graph import (
            LocalVerifyGraphs,
        )

        graph = LocalVerifyGraphs("meta", lambda p: p)
        bounds = graph.bucket_bounds()
        self.assertEqual(bounds, {11: 34, 10: 37, 9: 42, 8: 48, 7: 56, 6: 64})
        self.assertEqual(graph.ids.shape, ((graph.max_bs + 3) // 4, 4))

        def inputs(bs, gamma=3, dtype=torch.float32):
            with torch.device("meta"):
                return dict(
                    candidates=torch.empty((bs, gamma + 1), dtype=torch.int64),
                    target_logits=torch.empty(
                        (bs * (gamma + 1), graph.vocab), dtype=dtype
                    ),
                    draft_block=SimpleNamespace(
                        temperatures=torch.empty(bs),
                        corrected_logits=torch.empty(
                            bs, gamma, 50016, dtype=torch.bfloat16
                        ),
                    ),
                    sampling_info=SimpleNamespace(
                        temperatures=torch.empty(bs, 1), top_ps=torch.empty(bs)
                    ),
                    gamma=gamma,
                )

        self.assertFalse(graph.can_run(**inputs(32)))
        graph.graphs = {k: Mock() for k in bounds}
        with patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ):
            for bs in range(graph.min_bs, graph.max_bs + 1):
                with self.subTest(bs=bs):
                    self.assertTrue(graph.can_run(**inputs(bs)))
                    key = graph.split_key(bs)
                    self.assertEqual(key, (1024 + 3 * bs - 1) // (3 * bs))
                    self.assertGreaterEqual(bounds[key], bs)
            self.assertFalse(graph.can_run(**inputs(31)))
            self.assertFalse(graph.can_run(**inputs(graph.max_bs + 1)))
            self.assertFalse(graph.can_run(**inputs(40, gamma=7)))
            self.assertFalse(graph.can_run(**inputs(48, dtype=torch.bfloat16)))
            args = inputs(33)
            args["draft_block"].temperatures = torch.empty(33, device="cpu")
            self.assertFalse(graph.can_run(**args))
            args = inputs(33)
            args["sampling_info"].top_ps = None
            self.assertFalse(graph.can_run(**args))
            args = inputs(33)
            args["sampling_info"].temperatures = torch.empty(33, device="meta")
            self.assertFalse(graph.can_run(**args))
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            self.assertFalse(graph.can_run(**inputs(40)))

    def test_local_graph_capture_only_at_eligible_startup(self):
        from sglang.srt.speculative.dspark_components import (
            batch_sharded_verify_graph,
            dspark_verify,
        )
        from sglang.srt.utils import invariants

        executor = dspark_verify.TargetVerifyExecutor.__new__(
            dspark_verify.TargetVerifyExecutor
        )
        executor._block_verification = True
        executor._local_graph = None
        executor.gamma = 3
        executor.verify_num_draft_tokens = 4
        shard = SimpleNamespace(
            width=50016,
            gather=NcclVocabGather(SimpleNamespace(world_size=4)),
        )
        with (
            patch.object(dspark_verify, "_BATCH_SHARDED_VERIFY", True),
            patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ) as capturing,
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx950:sramecc+:xnack-"),
            ) as props,
            patch.object(
                invariants,
                "resolve_level",
                return_value=invariants.InvariantCheckLevel.OFF,
            ),
            dspark_verify.envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.override(False),
            patch.object(batch_sharded_verify_graph, "LocalVerifyGraphs") as graphs,
        ):
            executor.init_local_verify_graph("cuda", shard)
            props.assert_not_called()
            capturing.return_value = False
            shard.width = 100032
            executor.init_local_verify_graph("cuda", shard)
            graphs.assert_not_called()
            shard.width = 50016
            executor.init_local_verify_graph("cuda", shard)
            executor.init_local_verify_graph("cuda", shard)
            graphs.assert_called_once_with("cuda", dspark_verify._check_draft_probs)
            graphs.return_value.capture.assert_called_once_with()
            self.assertIs(executor._local_graph, graphs.return_value)

    def test_local_graph_replay_stages_all_live_inputs(self):
        from sglang.srt.speculative.dspark_components.batch_sharded_verify_graph import (
            LocalVerifyGraphs,
        )

        class TinyGraph(LocalVerifyGraphs):
            vocab = 8

        graph = TinyGraph("cpu", lambda p: p)
        for key in graph.bucket_bounds():
            graph.graphs[key] = Mock()
        for bs in (64, 48, 33, 49, 32, 33, 63):
            slots = (bs + 3) // 4
            n = bs - 3 * slots
            fields = dict(
                candidates=torch.randint(0, 8, (n, 4)),
                target_logits=torch.randn(n * 4, 8),
                draft_logits=torch.randn(n * 3, 8, dtype=torch.bfloat16),
                draft_temperatures=torch.rand(n),
                temperatures=torch.rand(n, 1),
                top_ps=torch.rand(n),
                accept=torch.rand(n, 3),
                final=torch.rand(n),
            )
            with self.subTest(bs=bs):
                replay = graph.graphs[graph.split_key(bs)].replay
                before = replay.call_count
                lens, bonus = graph.replay(bs=bs, **fields)
                self.assertEqual(replay.call_count, before + 1)
                self.assertEqual((lens.shape[0], bonus.shape[0]), (n, n))
                for buffer, incoming in zip(
                    (
                        graph.ids,
                        graph.target,
                        graph.draft,
                        graph.draft_temps,
                        graph.temps,
                        graph.top_ps,
                        graph.accept,
                        graph.final,
                    ),
                    fields.values(),
                ):
                    self.assertTrue(
                        torch.equal(
                            buffer[: len(incoming)].reshape_as(incoming), incoming
                        )
                    )

    def test_overlap_boundaries(self):
        for bs in (32, 49, 96, 126, 193):
            self.assertFalse(sharded._overlap_shape(bs, 3))
        for bs in (127, 128, 192):
            self.assertTrue(sharded._overlap_shape(bs, 3))
            self.assertFalse(sharded._overlap_shape(bs, 7))

    def test_overlap_ownership_and_capture_fallback(self):
        from sglang.kernels.ops.speculative.dspark import dspark_accept
        from sglang.srt.speculative import dflash_utils

        @dataclass
        class Info:
            temperatures: torch.Tensor
            top_ps: torch.Tensor

        # Last rank owns 31 requests for BS 127 with 32 padded slots.
        bs, gamma = 127, 3
        group = SimpleNamespace(world_size=4, rank_in_group=3)
        temps = torch.arange(1, bs + 1, dtype=torch.float32)
        info = Info(temperatures=temps[:, None], top_ps=temps / bs)
        draft = SimpleNamespace(
            vocab_shard=SimpleNamespace(gather=SimpleNamespace(group=group)),
            corrected_logits=Mock(),
            temperatures=temps,
        )
        target = torch.arange(bs * 4 * 8).view(bs * 4, 8)
        for enabled, capturing in [(False, False), (True, True), (True, False)]:
            calls = []
            main, side, probs = Mock(), Mock(), Mock()
            main.wait_stream.side_effect = lambda stream: calls.append("join")
            side.wait_stream.side_effect = lambda stream: calls.append("fork")

            def prepare(**kwargs):
                calls.append("target")
                self.assertEqual(kwargs["bs"], 31)
                self.assertTrue(torch.equal(kwargs["next_token_logits"], target[-124:]))
                self.assertTrue(
                    torch.equal(kwargs["sampling_info"].top_ps, info.top_ps[-31:])
                )
                return probs

            def run_draft(**kwargs):
                calls.append("draft")
                self.assertEqual(kwargs["reduction_rows"], bs * gamma)
                return torch.ones(31, gamma, 8)

            def reject(**kwargs):
                calls.append("reject")
                self.assertIs(
                    kwargs["prepared_target_probs"],
                    probs if enabled and not capturing else None,
                )
                return None, None, None

            with (
                self.subTest(enabled=enabled, capturing=capturing),
                patch.object(sharded, "_OVERLAP_VERIFY", enabled),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=capturing
                ),
                patch.object(torch.cuda, "current_stream", return_value=main),
                patch.object(torch.cuda, "stream", return_value=nullcontext()),
                patch.object(sharded, "_target_stream", return_value=side),
                patch.object(
                    sharded,
                    "exchange_draft_logits",
                    side_effect=lambda *a: calls.append("exchange") or target,
                ),
                patch.object(sharded, "_accept_coins", return_value=(temps, temps)),
                patch.object(sharded, "_gather_decisions"),
                patch.object(
                    dflash_utils,
                    "build_speculative_verify_target_probs",
                    side_effect=prepare,
                ),
                patch.object(
                    dspark_accept, "softmax_temp_triton", side_effect=run_draft
                ),
                patch.object(
                    dspark_accept, "accept_sampling_triton", side_effect=reject
                ),
            ):
                sharded.accept_batch_sharded(
                    candidates=target.view(bs, -1),
                    target_logits=target,
                    draft_block=draft,
                    sampling_info=info,
                    draft_input=SimpleNamespace(
                        max_top_k=None, uniform_top_k_value=None
                    ),
                    gamma=gamma,
                    check_probs=lambda x: x,
                )
                if enabled and not capturing:
                    self.assertEqual(
                        calls, ["fork", "exchange", "target", "draft", "join", "reject"]
                    )
                    main.wait_stream.assert_called_once_with(side)
                    side.wait_stream.assert_called_once_with(main)
                    probs.record_stream.assert_called_once_with(main)
                else:
                    self.assertEqual(calls, ["exchange", "draft", "reject"])

    def test_rank_zero_coins_and_rng_advance(self):
        bs, gamma = 17, 7
        coins = torch.linspace(0.01, 0.99, bs * (gamma + 1))
        group = Mock()
        group.broadcast.side_effect = lambda data, src: data.copy_(coins)
        with torch.random.fork_rng(devices=[]):
            state = torch.get_rng_state()
            torch.rand((bs, gamma), dtype=torch.float32)
            torch.rand((bs,), dtype=torch.float32)
            expected = torch.get_rng_state()
            torch.set_rng_state(state)
            accept, final = _accept_coins(group, bs, gamma, torch.device("cpu"))
            self.assertTrue(torch.equal(torch.get_rng_state(), expected))
        self.assertEqual(group.broadcast.call_args.kwargs, {"src": 0})
        self.assertTrue(torch.equal(accept, coins[:-bs].reshape(bs, gamma)))
        self.assertTrue(torch.equal(final, coins[-bs:]))


if __name__ == "__main__":
    unittest.main()
