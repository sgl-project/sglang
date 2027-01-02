"""FA4 (FlashAttentionBackend) draft metadata glue graph for DSpark runners
(e.g. Inkling2 + DSpark with --attention-backend fa4)."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.flashattention_backend import (  # noqa: E402
    FlashAttentionBackend,
)
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (  # noqa: E402
    HybridLinearAttnBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (  # noqa: E402
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.metadata_glue_graph import (  # noqa: E402
    MetadataGlueGraph,
)
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _StubFlashAttentionBackend(FlashAttentionBackend):
    def __init__(self, fields):
        for name, value in fields.items():
            setattr(self, name, value)


class _StubDecodeCudaGraphRunner(DecodeCudaGraphRunner):
    def __init__(self):
        pass


class _StubHybridLinearAttnBackend(HybridLinearAttnBackend):
    def __init__(self, full_backend, linear_backend):
        self.full_attn_backend = full_backend
        self.linear_attn_backend = linear_backend
        self.attn_backend_list = [full_backend, linear_backend]


def _make_fa_backend(**overrides) -> FlashAttentionBackend:
    full_to_swa = torch.tensor([0, 10, 20, 30, 40, -1], dtype=torch.int64)
    pool = SimpleNamespace(
        full_to_swa_index_mapping=full_to_swa,
        swa_req_ring_size=None,
        request_window=None,
        translate_loc_from_full_to_swa=lambda kv_indices: full_to_swa[kv_indices],
    )
    fields = dict(
        is_draft_runner=True,
        is_dspark_draft=True,
        _metadata_glued=False,
        needs_cpu_seq_lens=False,
        topk=1,
        is_encoder_decoder=False,
        runner_ids=SimpleNamespace(is_translating=False, write_ids=mock.Mock()),
        use_sliding_window_kv_pool=True,
        token_to_kv_pool=pool,
        attn_cp_size=1,
        is_prefill_aware_swa=False,
        speculative_num_steps=1,
        speculative_step_id=0,
        cuda_graph_swa_out_cache_loc=torch.zeros(12, dtype=torch.int64),
    )
    fields.update(overrides)
    return _StubFlashAttentionBackend(fields)


class TestFlashAttentionDraftMetadataGlueGating(CustomTestCase):
    def test_draft_accepts_static_dspark_fa4_with_swa(self):
        dspark_draft = _make_fa_backend()
        self.assertEqual(dspark_draft.glue_draft_metadata(), "")
        self.assertTrue(dspark_draft._metadata_glued)

    def test_draft_rejects_unsafe_configs(self):
        cases = [
            (dict(is_dspark_draft=False), "DSpark"),
            (dict(needs_cpu_seq_lens=True), "host"),
            (dict(topk=2), "topk"),
            (dict(is_encoder_decoder=True), "encoder"),
            (
                dict(runner_ids=SimpleNamespace(is_translating=True)),
                "translating",
            ),
            (
                dict(
                    use_sliding_window_kv_pool=True,
                    token_to_kv_pool=SimpleNamespace(
                        full_to_swa_index_mapping=None,
                        swa_req_ring_size=None,
                        request_window=None,
                    ),
                ),
                "sliding window",
            ),
            (
                dict(
                    use_sliding_window_kv_pool=True,
                    token_to_kv_pool=SimpleNamespace(
                        full_to_swa_index_mapping=torch.zeros(4, dtype=torch.int64),
                        swa_req_ring_size=64,
                        request_window=None,
                    ),
                ),
                "sliding window",
            ),
            (
                dict(
                    use_sliding_window_kv_pool=True,
                    token_to_kv_pool=SimpleNamespace(
                        full_to_swa_index_mapping=torch.zeros(4, dtype=torch.int64),
                        swa_req_ring_size=None,
                        request_window=512,
                    ),
                ),
                "sliding window",
            ),
            (dict(attn_cp_size=2), "context parallelism"),
            (dict(is_prefill_aware_swa=True), "prefill-aware"),
        ]
        for overrides, expected_substr in cases:
            backend = _make_fa_backend(**overrides)
            why = backend.glue_draft_metadata()
            self.assertIn(expected_substr, why)
            self.assertFalse(backend._metadata_glued)


class TestFlashAttentionGluedSwaRefillParity(CustomTestCase):
    def test_glued_refill_reads_static_slot_and_matches_eager(self):
        eager = _make_fa_backend(_metadata_glued=False)
        glued = _make_fa_backend(_metadata_glued=True)

        static_out_cache_loc = torch.zeros(8, dtype=torch.int64)
        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=2,
            spec_info=None,
            out_cache_loc=static_out_cache_loc,
        )

        # Simulate two steps writing new locations into the same static slot
        # (padded tail stays zero -> sink 0).
        for step_locs in ([1, 2, 3, 4, 0, 0, 0, 0], [4, 3, 1, 2, 2, 1, 0, 0]):
            static_out_cache_loc.copy_(torch.tensor(step_locs, dtype=torch.int64))
            expected_swa = eager.token_to_kv_pool.translate_loc_from_full_to_swa(
                static_out_cache_loc
            )
            eager.runner_ids.write_ids.return_value = expected_swa

            eager._refill_swa_write_locations(fb, in_capture=False)
            glued._refill_swa_write_locations(fb, in_capture=False)

            glued.runner_ids.write_ids.assert_not_called()
            torch.testing.assert_close(
                glued.cuda_graph_swa_out_cache_loc,
                eager.cuda_graph_swa_out_cache_loc,
            )
            self.assertEqual(
                glued.cuda_graph_swa_out_cache_loc[:8].tolist(),
                expected_swa.tolist(),
            )
            self.assertEqual(
                glued.cuda_graph_swa_out_cache_loc[8:].tolist(),
                [0, 0, 0, 0],
            )

    def test_eager_and_non_verify_keep_iteration_plan_write_ids_when_glued(self):
        glued = _make_fa_backend(_metadata_glued=True)
        plan_locs = torch.tensor([90, 91, 92, 93], dtype=torch.int64)
        glued.runner_ids.write_ids.return_value = plan_locs

        # Eager metadata calls _get_swa_write_locations directly (use_static_slot=False).
        eager_fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            spec_info=None,
            out_cache_loc=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
        )
        got = glued._get_swa_write_locations(eager_fb)
        self.assertIs(got, plan_locs)
        glued.runner_ids.write_ids.assert_called_once()

        # Non-verify graph refill (DECODE) also stays on the iteration plan's write IDs.
        glued.runner_ids.write_ids.reset_mock()
        decode_fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=4,
            spec_info=None,
            out_cache_loc=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
        )
        glued._refill_swa_write_locations(decode_fb, in_capture=False)
        glued.runner_ids.write_ids.assert_called_once()
        self.assertEqual(
            glued.cuda_graph_swa_out_cache_loc[:4].tolist(),
            plan_locs.tolist(),
        )


class TestGluedDraftReplaySkipsView(CustomTestCase):
    def test_captured_glue_replay_skips_view(self):
        runner = _StubDecodeCudaGraphRunner()
        runner.capture_forward_mode = ForwardMode.TARGET_VERIFY
        runner.attention_graph_variants = None
        runner.capture_bs = [1, 2, 4]
        runner.captured_req_width = 4
        runner.enable_two_batch_overlap = False
        runner._draft_metadata_glue = True
        runner._padded_glue = True
        runner._skip_glued_replay_view = True
        runner._verify_checkpoint_ids = None
        runner.model_runner = SimpleNamespace(lora_manager=None)
        glue = MetadataGlueGraph("cpu")
        captured_meta = object()
        backend = SimpleNamespace(forward_metadata=None)
        replayed = []
        key = runner._glue_key(2, str(ForwardMode.TARGET_VERIFY), None)
        glue._states[key] = {
            "warmups": glue.NUM_WARMUP,
            "graph": SimpleNamespace(replay=lambda: replayed.append(key)),
            "meta": [(backend, captured_meta)],
        }
        runner._metadata_glue = glue

        view_calls = []
        runner._init_replay_attn_metadata_from_view = lambda *args, **kwargs: (
            view_calls.append(args)
        )
        fb = SimpleNamespace(mamba_track_indices=None)
        runner._init_replay_attn_metadata(
            fb,
            raw_bs=2,
            bs=2,
            num_tokens=8,
            glue_key=key,
            attention_variant=None,
        )
        self.assertEqual(glue.replays, 1)
        self.assertEqual(replayed, [key])
        self.assertIs(backend.forward_metadata, captured_meta)
        self.assertEqual(view_calls, [])


class TestHybridDraftMetadataGlueForwarding(CustomTestCase):
    @staticmethod
    def _make_hybrid(full_backend, linear_backend):
        return _StubHybridLinearAttnBackend(full_backend, linear_backend)

    def test_hybrid_accepts_when_both_children_accept(self):
        fa = _make_fa_backend()
        linear = SimpleNamespace(glue_draft_metadata=lambda: "")
        hybrid = self._make_hybrid(fa, linear)
        self.assertEqual(hybrid.glue_draft_metadata(), "")
        self.assertTrue(fa._metadata_glued)

    def test_hybrid_rejects_linear_without_mutating_fa(self):
        fa = _make_fa_backend()
        linear = SimpleNamespace(
            glue_draft_metadata=lambda: "linear backend has no host-free draft prep"
        )
        hybrid = self._make_hybrid(fa, linear)
        self.assertIn("linear", hybrid.glue_draft_metadata())
        self.assertFalse(fa._metadata_glued)


if __name__ == "__main__":
    unittest.main()
