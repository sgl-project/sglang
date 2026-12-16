"""DSV4 RoPE: the verify window past --context-length indexes real table rows.

A request admitted at the context limit verifies ``gamma + 1`` slots ahead of its
last token, so the RoPE table is asked for the row at ``max_position_embeddings``
itself. A table built with exactly that many rows has no such row and the ATen
gather raises ``vectorized_gather_kernel`` index out of bounds, which is a sticky
device-side assert and kills the engine. These tests pin both halves of the fix:
the extra rows keep the edge window inside the table, and ``rope_rows`` clamps a
window that ever grows past it.
"""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsv4.rope import (
    POSITION_HEADROOM,
    precompute_freqs_cis,
    rope_rows,
)
from sglang.kernels.ops.attention.dsv4_rope_headroom import require_headroom
from sglang.srt.arg_groups import speculative_hook
from sglang.srt.layers.attention import deepseek_v4_backend
from sglang.srt.layers.attention.dsv4 import dsv41_sparse
from sglang.srt.layers.attention.dsv4.v41_indexer import scoring
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

REPO_ROOT = Path(__file__).resolve().parents[4]

# V4.1 paths that used to gather the RoPE table with a raw position index. A new
# `freqs_cis[...]` in any of them is the context-edge crash coming back.
ROPE_GATHER_SITES = (
    "python/sglang/srt/hardware_backend/npu/dsv4/dsv4_rope.py",
    "python/sglang/srt/layers/attention/deepseek_v4_backend.py",
    "python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py",
    "python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py",
    "python/sglang/srt/models/deepseek_v4_dspark.py",
)


class TestRopeContextEdge(CustomTestCase):
    def test_rope_rows_clamps_a_window_past_the_table(self):
        table = torch.arange(2 * 6, dtype=torch.float32).reshape(6, 2)
        positions = torch.tensor([0, 4, 5, 6, 9], dtype=torch.int32)

        rows = rope_rows(table, positions)

        self.assertTrue(torch.equal(rows[0], table[0]))
        self.assertTrue(torch.equal(rows[1], table[4]))
        for index in (2, 3, 4):
            self.assertTrue(torch.equal(rows[index], table[5]))

    def test_in_range_rows_match_index_select(self):
        table = torch.randn(32, 4)
        positions = torch.arange(32, dtype=torch.int64)

        self.assertTrue(
            torch.equal(rope_rows(table, positions), table.index_select(0, positions))
        )

    def test_headroom_serves_the_largest_dspark_window(self):
        for gamma in (3, 5, 7):
            self.assertGreaterEqual(POSITION_HEADROOM, gamma + 1)

        boundary = 64
        table = precompute_freqs_cis(
            dim=64,
            seqlen=boundary + POSITION_HEADROOM,
            original_seq_len=0,
            base=10000.0,
            factor=1.0,
            beta_fast=32,
            beta_slow=1,
        )
        self.assertEqual(table.shape[0], boundary + POSITION_HEADROOM)
        window = torch.arange(boundary - 3, boundary + 3, dtype=torch.int32)
        rows = rope_rows(table, window)
        self.assertTrue(torch.equal(rows[-3], table[boundary]))
        self.assertFalse(torch.equal(rows[-3], table[boundary - 1]))

    def test_exact_table_still_clamps_instead_of_asserting(self):
        table = torch.arange(2 * 8, dtype=torch.float32).reshape(8, 2)
        positions = torch.tensor([7, 8, 11], dtype=torch.int32)

        rows = rope_rows(table, positions)

        for index in range(3):
            self.assertTrue(torch.equal(rows[index], table[7]))

    def test_headroom_guard_rejects_a_window_wider_than_the_table_headroom(self):
        require_headroom(POSITION_HEADROOM)

        with self.assertRaises(ValueError) as caught:
            require_headroom(POSITION_HEADROOM + 1)

        message = str(caught.exception)
        self.assertIn("RoPE headroom", message)
        self.assertIn("--speculative-dspark-block-size", message)

    def test_dspark_arg_hook_enforces_headroom_on_oversized_block_size(self):
        from sglang.srt.configs.ernie55 import ERNIE5_5_MOE_ARCH

        def make_cfg():
            return SimpleNamespace(
                device="cuda",
                speculative_dspark_lm_head_dtype=None,
                attn_dp_size=1,
                pp_size=1,
                speculative_draft_model_path="/tmp/fake-dspark",
                speculative_num_steps=1,
                speculative_eagle_topk=1,
                speculative_dspark_block_size=POSITION_HEADROOM,
                speculative_num_draft_tokens=None,
                max_running_requests=None,
                speculative_dspark_align_verify_tokens_to_graph_tier=False,
                speculative_dspark_sps_table_path=None,
                speculative_dflash_draft_kv_ring=True,
            )

        for arch in ("DeepseekV4ForCausalLM", ERNIE5_5_MOE_ARCH):
            with self.subTest(arch=arch):
                server_args = SimpleNamespace(
                    _model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(architectures=[arch])
                    )
                )
                with (
                    mock.patch.object(
                        speculative_hook, "resolving_view", return_value=make_cfg()
                    ),
                    mock.patch.object(speculative_hook, "declare_resolution"),
                    mock.patch(
                        "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
                        return_value=None,
                    ),
                    self.assertRaisesRegex(ValueError, "RoPE headroom"),
                ):
                    speculative_hook._handle_dspark(server_args)

        # Non-MqaAttentionBase DSpark models (e.g. GlmMoeDsaForCausalLM with block_size=8)
        # do not use the MqaAttentionBase RoPE table and must not be rejected.
        non_dsv4_args = SimpleNamespace(
            device="cpu",
            _model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"])
            ),
        )
        non_dsv4_cfg = make_cfg()
        non_dsv4_cfg.speculative_num_draft_tokens = POSITION_HEADROOM + 1
        with (
            mock.patch.object(
                speculative_hook, "resolving_view", return_value=non_dsv4_cfg
            ),
            mock.patch.object(speculative_hook, "declare_resolution") as mock_declare,
            mock.patch(
                "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
                return_value=None,
            ),
        ):
            speculative_hook._handle_dspark(non_dsv4_args)
        mock_declare.assert_any_call(
            non_dsv4_args,
            "_handle_dspark",
            speculative_num_draft_tokens=POSITION_HEADROOM + 1,
        )

    def test_cpu_rope_fq4_and_low_ratio_projections_clamp_past_table_end(self):
        freqs = precompute_freqs_cis(
            dim=8,
            seqlen=16,
            original_seq_len=0,
            base=10000.0,
            factor=1.0,
            beta_fast=32,
            beta_slow=1,
        )
        x = torch.randn(3, 32, dtype=torch.float32)
        pos = torch.tensor([14, 15, 18], dtype=torch.int64)
        out = dsv41_sparse._rope_fq4(x, freqs, 8, positions=pos)
        self.assertEqual(out.shape, (3, 32))

        bufs = {"q": torch.zeros((4, 2, 8)), "w": torch.zeros((4, 2))}
        fake_indexer = SimpleNamespace(
            queries=lambda ql, fc: fc.unsqueeze(1).expand(-1, 2, -1),
            head_weights=lambda h: torch.ones((h.shape[0], 2)),
        )
        fake_layer = SimpleNamespace(
            compressor=None,
            indexer=fake_indexer,
            freqs_cis=torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8),
        )
        ctx = SimpleNamespace(
            forward_batch=SimpleNamespace(global_num_token_non_padded_cpu=3)
        )
        with mock.patch.object(
            deepseek_v4_backend,
            "get_tc_piecewise_forward_context",
            return_value=ctx,
        ):
            deepseek_v4_backend._low_ratio_source_projections(
                fake_layer,
                torch.ones((4, 8)),
                torch.ones((4, 8)),
                torch.tensor([14, 15, 20, 0]),
                bufs,
                run_compressor=False,
                run_indexer=True,
            )
        torch.testing.assert_close(bufs["q"][2, 0], fake_layer.freqs_cis[15])

    def test_scoring_decode_scores_clamps_past_table_end(self):
        freqs = torch.arange(16 * 8, dtype=torch.float32).reshape(16, 8)
        seen_freqs = {}

        class FakeIndexer:
            index_topk = 4

            def queries(self, ql, fc):
                seen_freqs["fc"] = fc
                return torch.ones((ql.shape[0], 2, 8))

            def head_weights(self, x):
                return torch.ones((x.shape[0], 2))

            def scores(self, q, k, w):
                return torch.ones((q.shape[0], k.shape[0]))

        inputs = SimpleNamespace(
            compress_ratio=4,
            indexer=FakeIndexer(),
            req_rows=torch.tensor([0]),
            positions=torch.tensor([19]),
            paged_metadata=SimpleNamespace(max_compressed_seq_len=4),
            q_lora=torch.ones((1, 8)),
            x=torch.ones((1, 8)),
            freqs_cis=freqs,
            layer_id=0,
            reset_outputs=lambda: None,
        )
        pool = SimpleNamespace(
            get_index_k_with_scale_buffer=lambda _lid: torch.ones((8, 8)),
            get_low_ratio_index_k_dequant=lambda _lid, slots: torch.ones(
                (slots.numel(), 8)
            ),
        )
        req_to_token = torch.arange(32).reshape(1, 32)
        with (
            mock.patch.object(
                scoring,
                "get_platform",
                return_value=SimpleNamespace(is_sm90=False, is_sm120=False),
            ),
            mock.patch.object(
                scoring,
                "fp4_index_logits_decode",
                return_value=torch.ones((1, 4)),
            ),
        ):
            res = scoring.decode_scores(
                inputs=inputs,
                token_to_kv_pool=pool,
                req_to_token=req_to_token,
            )
        self.assertIsNotNone(res)
        torch.testing.assert_close(seen_freqs["fc"][0], freqs[15])

        prefill_in = SimpleNamespace(
            req_rows=torch.tensor([0, 0]),
            positions=torch.tensor([18, 19]),
            rows_per_request=[2],
            rows_grouped=True,
            req_pool_indices=torch.tensor([0]),
            seq_lens_cpu=[8],
            k_slots=torch.tensor([0, 1]),
            q_lora=torch.ones((2, 8)),
            x=torch.ones((2, 8)),
            freqs_cis=freqs,
            layer_id=0,
            compress_ratio=4,
            indexer=FakeIndexer(),
            reset_outputs=lambda: None,
        )
        reqs = list(scoring.prefill_requests(inputs=prefill_in, token_to_kv_pool=pool))
        self.assertEqual(len(reqs), 1)
        torch.testing.assert_close(seen_freqs["fc"][0], freqs[15])

    def test_low_ratio_write_group_and_dspark_npu_compute_q_clamp_past_table_end(self):
        from sglang.srt.hardware_backend.npu.dsv4 import dsv4_rope
        from sglang.srt.models import deepseek_v4_dspark

        freqs = torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4)
        written = {}
        pool = SimpleNamespace(
            get_extra_key_layout=lambda _lid: SimpleNamespace(is_fp4=True),
            set_extra_key_buffer_fused=lambda **kw: written.update(kw),
        )
        backend = deepseek_v4_backend.DeepseekV4AttnBackend.__new__(
            deepseek_v4_backend.DeepseekV4AttnBackend
        )
        backend.token_to_kv_pool = pool
        layer = SimpleNamespace(
            layer_id=0,
            freqs_cis=freqs,
            compressor=SimpleNamespace(finish=lambda p: p),
            indexer=None,
        )
        backend._low_ratio_write_group(
            layer,
            torch.ones((2, 4)),
            torch.tensor([0, 1]),
            torch.tensor([7, 12]),
        )
        torch.testing.assert_close(written["freqs_cis"][1], freqs[7])

        attn = deepseek_v4_dspark.DSparkAttention.__new__(
            deepseek_v4_dspark.DSparkAttention
        )
        torch.nn.Module.__init__(attn)
        attn.wq_a = lambda x: (x, None)
        attn._normalize_q_lora = lambda q: (q, q)
        attn.wq_b = lambda q: (torch.ones((q.shape[0], 2 * 8)), None)
        attn.n_local_heads = 2
        attn.head_dim = 8
        attn.rope_head_dim = 4
        attn.q_head_norm = False
        attn.eps = 1e-6
        attn.freqs_cis = precompute_freqs_cis(
            dim=4,
            seqlen=8,
            original_seq_len=0,
            base=10000.0,
            factor=1.0,
            beta_fast=32,
            beta_slow=1,
        )
        with (
            mock.patch.object(
                deepseek_v4_dspark,
                "_model_ops",
                SimpleNamespace(rope=dsv4_rope),
            ),
            mock.patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch22",
                return_value=False,
            ),
        ):
            out_q = attn._compute_q(torch.ones((2, 8)), torch.tensor([7, 11]))
        self.assertEqual(out_q.shape, (2, 2, 8))
        torch.testing.assert_close(out_q[1], out_q[0])

        cos, sin = dsv4_rope.Dsv4NpuRoPE.for_freqs(attn.freqs_cis).get_cos_sin(
            torch.tensor([7, 11]), torch.float32
        )
        torch.testing.assert_close(cos[1], cos[0])
        torch.testing.assert_close(sin[1], sin[0])

    def test_no_raw_rope_gather_on_the_dsv41_paths(self):
        offenders = [
            relative
            for relative in ROPE_GATHER_SITES
            if "freqs_cis[" in (REPO_ROOT / relative).read_text(encoding="utf-8")
        ]

        self.assertEqual(
            offenders,
            [],
            "raw RoPE table gather reintroduced in "
            f"{offenders}; index it through rope_rows() so a verify slot past "
            "the context edge cannot trip vectorized_gather_kernel",
        )


if __name__ == "__main__":
    unittest.main()
