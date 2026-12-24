"""A prefill graph that captures the Engram DP exchange lookup must not replay
on a step where a DP rank is idle. CPU only."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.layers.engram as engram_module
from sglang.srt.arg_groups.engram_config import EngramLookup
from sglang.srt.layers.engram import EngramEmbedding
from sglang.srt.runtime_context import get_flags
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

DIM = 4


def _make_embedding(lookup, tp_size=4, cols_per_rank=3):
    emb = EngramEmbedding.__new__(EngramEmbedding)
    # nn.Module.__setattr__ needs the module dicts; skip __init__ and set them.
    torch.nn.Module.__init__(emb)
    emb.lookup = lookup
    emb.dim = DIM
    emb.tp_size = tp_size
    emb._cols_per_rank = cols_per_rank
    return emb


class TestEngramDPExchangeInPrefillGraph(CustomTestCase):
    def _lookup(self, lookup, sizes, capturing, tp_size=4):
        emb = _make_embedding(lookup, tp_size=tp_size)
        indices = torch.zeros((sizes[0], 2), dtype=torch.int64)
        rows = torch.zeros((indices.numel(), DIM))
        parallel = SimpleNamespace(tp_group=mock.Mock())
        with (
            mock.patch.object(emb, "_dp_sizes", return_value=sizes),
            mock.patch.object(emb, "_dp_all_to_all_lookup", return_value=rows),
            mock.patch.object(emb, "_dp_reduce_scatter_lookup", return_value=rows),
            mock.patch.object(engram_module, "get_parallel", return_value=parallel),
            get_flags().dp.override(
                capturing_prefill_graph=capturing,
                prefill_graph_has_dp_gather=False,
            ),
        ):
            emb._dp_sharded_lookup(indices, forward_batch=SimpleNamespace())
            noted = get_flags().dp.prefill_graph_has_dp_gather
        if lookup == EngramLookup.ALL_TO_ALL and tp_size >= 4:
            parallel.tp_group.all_gatherv.assert_not_called()
        else:
            parallel.tp_group.all_gatherv.assert_called_once()
        return noted

    def test_captured_exchange_marks_the_graph(self):
        """Without the mark, the prefill runner let one rank replay the graph's
        fixed-size exchange while an idle rank ran it eagerly with [0, n] sizes,
        and both ranks hung."""
        for lookup in (EngramLookup.ALL_TO_ALL, EngramLookup.REDUCE_SCATTER):
            with self.subTest(lookup=lookup):
                self.assertTrue(self._lookup(lookup, [8, 8], capturing=True))

    def test_eager_exchange_leaves_the_flag_alone(self):
        for lookup in (EngramLookup.ALL_TO_ALL, EngramLookup.REDUCE_SCATTER):
            with self.subTest(lookup=lookup):
                self.assertFalse(self._lookup(lookup, [0, 8], capturing=False))

    def test_all_to_all_tp2_keeps_all_gather_and_tp4_exchanges_owned_columns(self):
        """TP2 keeps all_gatherv where packing cancels savings; TP>=4 invokes
        _dp_all_to_all_lookup to exchange only each rank's k owned hash columns
        and reconstructs identical embeddings across equal, variable, and idle
        rank layouts."""
        self.assertTrue(
            self._lookup(EngramLookup.ALL_TO_ALL, [8, 8], capturing=True, tp_size=2)
        )

        def cpu_rows_to_token_major(recv: torch.Tensor, tp_size_: int) -> torch.Tensor:
            n_ = recv.shape[0] // tp_size_
            if n_ == 0:
                return recv.new_empty((0, recv.shape[1] * tp_size_))
            return recv.view(tp_size_, n_, -1).transpose(0, 1).contiguous().view(n_, -1)

        def fake_owned_rows(own: torch.Tensor) -> torch.Tensor:
            base = own.unsqueeze(-1).to(torch.float32)
            return base + torch.arange(DIM, dtype=torch.float32) * 0.01

        tp_size, n_cols, k = 4, 12, 3
        with mock.patch.object(
            engram_module,
            "engram_rows_to_token_major",
            side_effect=cpu_rows_to_token_major,
        ):
            for sizes in ([4, 4, 4, 4], [5, 2, 1, 3], [4, 0, 0, 0], [0, 4, 0, 2]):
                with self.subTest(sizes=sizes):
                    per_rank_indices = [
                        torch.arange(s * n_cols, dtype=torch.int32).view(s, 3, 4)
                        + r * 100
                        for r, s in enumerate(sizes)
                    ]
                    full_ids = torch.cat(
                        [x.flatten(1) for x in per_rank_indices], dim=0
                    )
                    emb = _make_embedding(
                        EngramLookup.ALL_TO_ALL, tp_size=tp_size, cols_per_rank=k
                    )
                    own_by_rank: list[torch.Tensor | None] = [None] * tp_size

                    def run_all_ranks(ids_gathered: bool):
                        stage_ids_sends = {}
                        stage_val_sends = {}
                        results = {}

                        if not ids_gathered:
                            for r in range(tp_size):
                                call_idx = {"n": 0}

                                def cap_id_eq(out_t, in_t, _r=r, _c=call_idx):
                                    _c["n"] += 1
                                    if _c["n"] == 1:
                                        stage_ids_sends[_r] = in_t.clone().view(
                                            tp_size, sizes[_r], k
                                        )
                                    out_t.zero_()

                                def cap_id_var(
                                    out_t,
                                    in_t,
                                    output_split_sizes=None,
                                    input_split_sizes=None,
                                    group=None,
                                    _r=r,
                                    _c=call_idx,
                                ):
                                    _c["n"] += 1
                                    if _c["n"] == 1:
                                        stage_ids_sends[_r] = in_t.clone().view(
                                            tp_size, sizes[_r], k
                                        )
                                    out_t.zero_()

                                group = SimpleNamespace(
                                    device_group="dg", all_to_all_single=cap_id_eq
                                )
                                parallel = SimpleNamespace(
                                    tp_group=group, tp_rank=r, attn_dp_rank=r
                                )
                                with (
                                    mock.patch.object(
                                        engram_module,
                                        "get_parallel",
                                        return_value=parallel,
                                    ),
                                    mock.patch.object(
                                        emb, "_owned_rows", side_effect=fake_owned_rows
                                    ),
                                    mock.patch.object(
                                        torch.distributed,
                                        "all_to_all_single",
                                        side_effect=cap_id_var,
                                    ),
                                ):
                                    emb._dp_all_to_all_lookup(
                                        per_rank_indices[r], sizes, ids_gathered=False
                                    )

                            for dst in range(tp_size):
                                own_by_rank[dst] = torch.cat(
                                    [
                                        stage_ids_sends[src][dst]
                                        for src in range(tp_size)
                                    ],
                                    dim=0,
                                )
                                ref_own = full_ids[
                                    :, dst * k : (dst + 1) * k
                                ].contiguous()
                                self.assertTrue(torch.equal(own_by_rank[dst], ref_own))

                        for r in range(tp_size):
                            call_idx = {"n": 0}

                            def sim_eq(out_t, in_t, _r=r, _c=call_idx):
                                _c["n"] += 1
                                if not ids_gathered and _c["n"] == 1:
                                    out_t.copy_(own_by_rank[_r].view(-1))
                                else:
                                    stage_val_sends[_r] = in_t.clone().view(
                                        sum(sizes), k * DIM
                                    )
                                    out_t.zero_()

                            def sim_var(
                                out_t,
                                in_t,
                                output_split_sizes=None,
                                input_split_sizes=None,
                                group=None,
                                _r=r,
                                _c=call_idx,
                            ):
                                _c["n"] += 1
                                if not ids_gathered and _c["n"] == 1:
                                    self.assertEqual(output_split_sizes, sizes)
                                    self.assertEqual(
                                        input_split_sizes, [sizes[_r]] * tp_size
                                    )
                                    out_t.copy_(own_by_rank[_r])
                                else:
                                    stage_val_sends[_r] = in_t.clone()
                                    out_t.zero_()

                            group = SimpleNamespace(
                                device_group="dg", all_to_all_single=sim_eq
                            )
                            parallel = SimpleNamespace(
                                tp_group=group, tp_rank=r, attn_dp_rank=r
                            )
                            with (
                                mock.patch.object(
                                    engram_module, "get_parallel", return_value=parallel
                                ),
                                mock.patch.object(
                                    emb, "_owned_rows", side_effect=fake_owned_rows
                                ),
                                mock.patch.object(
                                    torch.distributed,
                                    "all_to_all_single",
                                    side_effect=sim_var,
                                ),
                            ):
                                arg = full_ids if ids_gathered else per_rank_indices[r]
                                emb._dp_all_to_all_lookup(
                                    arg, sizes, ids_gathered=ids_gathered
                                )

                        offsets = [0]
                        for s in sizes:
                            offsets.append(offsets[-1] + s)
                        for dst in range(tp_size):
                            routed_val = torch.cat(
                                [
                                    stage_val_sends[src][
                                        offsets[dst] : offsets[dst + 1]
                                    ]
                                    for src in range(tp_size)
                                ],
                                dim=0,
                            )
                            call_idx = {"n": 0}

                            def replay_eq(
                                out_t, in_t, _dst=dst, _c=call_idx, _rv=routed_val
                            ):
                                _c["n"] += 1
                                if not ids_gathered and _c["n"] == 1:
                                    out_t.copy_(own_by_rank[_dst].view(-1))
                                else:
                                    out_t.copy_(_rv.reshape(-1))

                            def replay_var(
                                out_t,
                                in_t,
                                output_split_sizes=None,
                                input_split_sizes=None,
                                group=None,
                                _dst=dst,
                                _c=call_idx,
                                _rv=routed_val,
                            ):
                                _c["n"] += 1
                                if not ids_gathered and _c["n"] == 1:
                                    out_t.copy_(own_by_rank[_dst])
                                else:
                                    out_t.copy_(_rv)

                            group = SimpleNamespace(
                                device_group="dg", all_to_all_single=replay_eq
                            )
                            parallel = SimpleNamespace(
                                tp_group=group, tp_rank=dst, attn_dp_rank=dst
                            )
                            with (
                                mock.patch.object(
                                    engram_module, "get_parallel", return_value=parallel
                                ),
                                mock.patch.object(
                                    emb, "_owned_rows", side_effect=fake_owned_rows
                                ),
                                mock.patch.object(
                                    torch.distributed,
                                    "all_to_all_single",
                                    side_effect=replay_var,
                                ),
                            ):
                                arg = (
                                    full_ids if ids_gathered else per_rank_indices[dst]
                                )
                                out = emb._dp_all_to_all_lookup(
                                    arg, sizes, ids_gathered=ids_gathered
                                )
                                results[dst] = out.view(
                                    *per_rank_indices[dst].shape, DIM
                                )
                        return results

                    a2a_out = run_all_ranks(ids_gathered=False)
                    ref_out = run_all_ranks(ids_gathered=True)
                    for r in range(tp_size):
                        self.assertTrue(torch.equal(a2a_out[r], ref_out[r]))


if __name__ == "__main__":
    unittest.main()
