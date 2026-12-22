"""CPU checks for auxiliary capture on a mixed DFlash step."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.model_executor import forward_batch_info as fbi  # noqa: E402
from sglang.srt.speculative import dflash_worker_v2 as worker  # noqa: E402
from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _ring(rows, dcp, rank, slots):
    return DFlashDraftKVRing(
        rows_per_req=rows,
        dcp_size=dcp,
        dcp_rank=rank,
        req_to_token_rows=slots,
        window_left=rows * dcp - 1,
        device="cpu",
        pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
    )


class TestMixedRing(unittest.TestCase):
    def test_mixed_worker_preserves_decode_tails(self):
        from unittest.mock import Mock

        from sglang.srt.speculative.domino_corrector import CorrectorContext

        # Deliberately stale request lengths. A running request may still
        # have an in-flight result when the scheduler constructs the mix.
        lens = [4096, 31, 1, 1]
        prefix = [17408, 16384, 35701, 40401]
        tokens = sum(lens)
        reqs = [
            SimpleNamespace(
                kv=SimpleNamespace(req_pool_idx=i),
                origin_input_ids=range(50000),
                extend_end=p + n,
            )
            for i, (p, n) in enumerate(zip(prefix, lens), 1)
        ]
        batch = SimpleNamespace(
            reqs=reqs,
            forward_mode=worker.ForwardMode.MIXED,
            return_logprob=False,
            extend_lens=lens,
            prefix_lens=prefix,
            req_pool_indices=torch.arange(1, 5),
            seq_lens=torch.tensor(prefix) + torch.tensor(lens),
            out_cache_loc=torch.arange(tokens),
        )
        w = Mock()
        w._hosts_draft = True
        w.device = "cpu"
        w.lilicorr = None
        w.pp_group.world_size = 1
        w.model_runner.model_config.hf_config.architectures = [
            "KimiK31ForConditionalGeneration"
        ]
        w.model_runner.req_to_token_pool.req_generation = torch.ones(
            5, dtype=torch.long
        )
        w.draft_kv_ring = _ring(130, 8, 0, 5)
        w.corrector_context = object.__new__(CorrectorContext)
        w.corrector_context.ring = _ring(256, 1, 0, 5)
        w._mla_context_kv.return_value = None
        w._split_target_hidden.side_effect = lambda hidden: (hidden, None)

        def target(b, **kwargs):
            self.assertEqual(
                kwargs["capture_hidden_mode"], worker.CaptureHiddenMode.FULL
            )
            hidden = torch.arange(tokens).view(-1, 1)
            if b.aux_keep_indices is not None:
                hidden = hidden.index_select(0, b.aux_keep_indices)
            return SimpleNamespace(
                logits_output=SimpleNamespace(hidden_states=hidden, mm_input_embeds=None),
                next_token_ids=torch.zeros(4, dtype=torch.long),
                iteration_ids=None,
            )

        w.target_worker.forward_batch_generation.side_effect = target
        for enabled, logprobs, graph, dp in (
            (True, False, "disabled", False),
            (False, False, "disabled", False),
            (True, True, "disabled", False),
            (True, False, "breakable", False),
            (True, False, "disabled", True),
        ):
            batch.return_logprob = logprobs
            with (
                self.subTest(gfx95=enabled, logprobs=logprobs, graph=graph, dp=dp),
                patch.object(worker, "is_gfx95_supported", return_value=enabled),
                patch.object(worker, "get_parallel") as parallel,
                patch.object(worker, "get_exec") as execution,
                patch.object(
                    fbi,
                    "get_server_return_hidden_states_mode",
                    return_value=worker.CaptureHiddenMode.NULL,
                ),
                patch.object(
                    worker,
                    "compute_position",
                    side_effect=lambda _, p, n, total: fbi.compute_position_torch(p, n),
                ),
            ):
                parallel.return_value.attn_dp_enabled = dp
                execution.return_value.graph.cuda_graph_config.prefill.backend = graph
                w._append_target_hidden_to_draft_kv_by_loc.reset_mock()
                worker.DFlashWorkerV2.forward_batch_generation(w, batch)
                append = w._append_target_hidden_to_draft_kv_by_loc
                append.assert_called_once()
                sent = append.call_args.kwargs
                compact = enabled and not logprobs and graph == "disabled" and not dp
                idx = torch.arange(4096 - 1040 if compact else 0, tokens)
                self.assertTrue(torch.equal(sent["target_hidden"].flatten(), idx))
                positions, _ = fbi.compute_position_torch(
                    torch.tensor(prefix), torch.tensor(lens)
                )
                self.assertTrue(torch.equal(sent["positions"], positions[idx]))
                for key, ring in (
                    ("cache_loc", w.draft_kv_ring),
                    ("corrector_locs", w.corrector_context.ring),
                ):
                    locs = ring.extend_locs(
                        req_pool_indices=batch.req_pool_indices,
                        positions=positions,
                        extend_lens=torch.tensor(lens),
                        seq_ends=batch.seq_lens,
                    )
                    self.assertTrue(torch.equal(sent[key], locs[idx]))
                self.assertIsNone(batch.aux_keep_indices)
                self.assertIsNone(batch.aux_keep_cpu)

    def test_no_compaction(self):
        for lens in ([], [1, 1], [1040, 1040, 1], [13, 19, 1, 1]):
            self.assertIsNone(worker._mixed_ring_indices(lens, 1040))

    def test_exact_live_rows(self):
        for lens in ([16360] + [1] * 24, [9, 1200, 1500, 1, 1], [1041, 1]):
            for rank in range(8):
                with self.subTest(rank=rank, lens=lens):
                    self._check_live_rows(lens, rank, 256)
        self._check_live_rows([4096, 15, 1], 3, 2048)

    def _check_live_rows(self, lens, rank, window):
        slots = len(lens) + 1
        rings = [_ring(130, 8, rank, slots), _ring(window, 1, 0, slots)]
        extend = torch.tensor(lens)
        prefix = torch.arange(1, slots) * 13793
        positions, _ = fbi.compute_position_torch(prefix, extend)
        idx = worker._mixed_ring_indices(lens, max(r.span for r in rings))
        live = torch.zeros_like(positions, dtype=torch.bool)
        for ring in rings:
            locs = ring.extend_locs(
                req_pool_indices=torch.arange(1, slots),
                positions=positions,
                extend_lens=extend,
                seq_ends=prefix + extend,
            )
            live |= locs != 0
            compact = locs[idx]
            self.assertTrue(torch.equal(compact[compact != 0], locs[locs != 0]))
        self.assertTrue(torch.equal(idx, torch.where(live)[0]))
        self.assertEqual(idx[-1].item(), sum(lens) - 1)


if __name__ == "__main__":
    unittest.main()
