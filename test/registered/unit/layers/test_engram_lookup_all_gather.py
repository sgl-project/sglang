"""Engram lookup `all_gather`: the --engram-config value, which `auto` never picks,
its start-up checks, which batches take it, and the hash property its shard
indexing relies on. CPU only."""

import itertools
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.arg_groups.deepseek_v4_hook import _resolve_engram_config
from sglang.srt.arg_groups.engram_config import EngramConfig
from sglang.srt.layers.engram import (
    EngramEmbedding,
    EngramHasher,
    EngramLayout,
    resolve_engram_config,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

COLUMNS = 24  # V4.1: (4 - 1) n-gram sizes x 8 heads


def _resolve(raw=None, *, hip=True, cuda=False, tp=4, dp=1, cp=1, columns=COLUMNS):
    config = None if raw is None else EngramConfig.from_dict(raw)
    parallel = SimpleNamespace(tp_size=tp, attn_dp_size=dp, attn_cp_size=cp)
    with (
        patch(
            "sglang.srt.layers.engram.get_exec",
            return_value=SimpleNamespace(offload=SimpleNamespace(engram_config=config)),
        ),
        patch("sglang.srt.layers.engram.get_parallel", return_value=parallel),
        patch("sglang.srt.layers.engram.get_context", return_value=MagicMock()),
        patch("sglang.srt.layers.engram.is_gfx95_supported", return_value=hip),
        patch("sglang.srt.layers.engram.is_cuda", return_value=cuda),
    ):
        return resolve_engram_config(columns).lookup


def _startup(*, hip=True, gfx950=True, tp=4, dp=1):
    """The DeepSeek-V4.1 start-up check of --engram-config '{"lookup": "all_gather"}'."""
    cfg = SimpleNamespace(
        engram_config={"lookup": "all_gather"}, tp_size=tp, attn_dp_size=dp
    )
    model = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="deepseek_v41"),
        hf_text_config=SimpleNamespace(engram_n_heads=8, engram_max_ngram_size=4),
    )
    hook = "sglang.srt.arg_groups.deepseek_v4_hook"
    with (
        patch(f"{hook}.resolving_view", return_value=cfg),
        patch(f"{hook}.model_config_of", return_value=model),
        patch(
            f"{hook}.get_platform",
            return_value=SimpleNamespace(is_hip=hip, is_cuda=not hip),
        ),
        patch(f"{hook}.is_gfx95_supported", return_value=gfx950),
        patch(f"{hook}.declare_resolution"),
    ):
        _resolve_engram_config(None)


@contextmanager
def _all_gather_rank0():
    """Rank 0 of TP4 without DP attention, with --engram-config lookup all_gather."""
    with (
        patch(
            "sglang.srt.layers.engram.resolve_engram_config",
            return_value=EngramConfig(lookup="all_gather"),
        ),
        patch(
            "sglang.srt.layers.engram.get_parallel",
            return_value=SimpleNamespace(tp_size=4, tp_rank=0, attn_dp_size=1),
        ),
    ):
        yield


class TestEngramAllGatherConfig(CustomTestCase):
    def test_all_gather_is_a_lookup_value(self):
        config = EngramConfig.from_dict({"lookup": "all_gather"})
        self.assertEqual(config.lookup, "all_gather")

    def test_all_gather_needs_unreplicated_gpu_tables(self):
        for raw in (
            {"placement": "cpu"},
            {"placement": "cpu", "replication": "per_node"},
            {"replication": "group_shards", "group_size": 8, "group_store": "/s"},
        ):
            with self.subTest(**raw), self.assertRaises(ValueError):
                EngramConfig.from_dict({"lookup": "all_gather", **raw})


class TestEngramAllGatherStartup(CustomTestCase):
    def test_rejects_setups_that_would_not_take_it(self):
        """An explicit all_gather the layers would not run must stop the server at
        start-up instead of silently keeping the all-reduce."""
        _startup()
        for case in ({"hip": False}, {"gfx950": False}, {"tp": 1}, {"dp": 4}):
            with self.subTest(**case), self.assertRaisesRegex(ValueError, "all_gather"):
                _startup(**case)

    def test_mxfp4_tables_fail_at_construction(self):
        bounds = tuple(range(0, 10 * COLUMNS + 1, 10))
        with (
            _all_gather_rank0(),
            self.assertRaisesRegex(ValueError, "all_gather.*MXFP4"),
        ):
            EngramEmbedding(
                num_embeddings=bounds[-1],
                dim=256,
                layer_id=1,
                column_bounds=bounds,
                weight_dtype=torch.uint8,
            )


class TestEngramAllGatherRouting(CustomTestCase):
    def test_prefill_takes_it_in_and_out_of_graphs(self):
        """A 16K-chunk DeepSeek-V4.1 server runs every prefill batch inside the
        breakable prefill graph, so a capture or graph guard leaves the all-gather
        unused. Decode and target verify keep the all-reduce."""
        bounds = tuple(range(0, 10 * COLUMNS + 1, 10))
        ids = torch.tensor(bounds[:-1]).repeat(3, 1)
        prefill = (ForwardMode.EXTEND, ForwardMode.MIXED)
        modes = (*prefill, ForwardMode.DECODE, ForwardMode.TARGET_VERIFY)
        states = itertools.product(modes, (False, True), (False, True))
        with _all_gather_rank0():
            embed = EngramEmbedding(
                num_embeddings=bounds[-1], dim=256, layer_id=1, column_bounds=bounds
            )
            for mode, capturing, breakable in states:
                with (
                    self.subTest(mode=mode, capturing=capturing, breakable=breakable),
                    patch(
                        "torch.cuda.is_current_stream_capturing",
                        return_value=capturing,
                    ),
                    patch(
                        "sglang.srt.layers.engram.is_in_breakable_cuda_graph",
                        return_value=breakable,
                    ),
                    patch.object(
                        embed, "_all_gather_lookup", return_value="all_gather"
                    ),
                    patch.object(embed, "_lookup", return_value="all_reduce"),
                ):
                    self.assertEqual(
                        embed(ids, SimpleNamespace(forward_mode=mode)),
                        "all_gather" if mode in prefill else "all_reduce",
                    )


class TestEngramHashColumns(CustomTestCase):
    def test_hash_ids_stay_in_their_column_rows(self):
        """The all_gather lookup indexes its shard with each column's ids minus the
        shard start, so every id of hash column c must lie in column c's rows, for
        padding and look-back past the sequence start too."""
        config = SimpleNamespace(
            engram_layer_ids=[1, 14],
            engram_max_ngram_size=4,
            engram_n_heads=8,
            engram_vocab_size=16_000_000,
            engram_num_embeddings=[384006168, 384016682],
            engram_head_dim=256,
        )
        layout = EngramLayout.from_config(config)
        vocab = 99092
        g = torch.Generator().manual_seed(0)
        token_map = torch.randint(0, vocab, (1000,), generator=g)
        token_map[0] = vocab - 1
        with patch(
            "sglang.srt.layers.engram.build_compressed_token_map",
            return_value=(token_map.tolist(), vocab),
        ):
            hasher = EngramHasher(
                layout, tokenizer=None, pad_id=2, compressed_vocab_size=vocab
            )
        # The hash kernel's % keeps the dividend's sign: the products must fit int64.
        self.assertLessEqual(
            int(hasher.token_map.max()) * int(hasher.multipliers.max()), 2**63 - 1
        )
        tokens = torch.randint(0, 1000, (512, 4), generator=g)
        tokens[:8] = 0
        blocked = torch.randint(0, 6, (512, 1), generator=g) < torch.arange(4)
        blocked[-8:] = True
        ids, _ = hasher.hash_windows(tokens=tokens, blocked=blocked)
        for layer in range(len(layout.layer_ids)):
            bounds = torch.tensor(layout.column_bounds(layer))
            column_ids = ids[:, layer]
            self.assertTrue(
                ((column_ids >= bounds[:-1]) & (column_ids < bounds[1:])).all()
            )


class TestEngramAutoLookup(CustomTestCase):
    def test_auto_keeps_the_all_reduce_on_gfx950(self):
        for tp, dp in ((1, 1), (2, 1), (4, 1), (8, 1), (4, 4), (8, 8)):
            with self.subTest(tp=tp, dp=dp):
                self.assertEqual(_resolve(tp=tp, dp=dp), "all_reduce")

    def test_explicit_lookups_are_kept(self):
        for lookup in ("all_gather", "all_reduce"):
            with self.subTest(lookup=lookup):
                self.assertEqual(_resolve({"lookup": lookup}), lookup)


if __name__ == "__main__":
    unittest.main()
