"""FA4 (FlashAttentionBackend) metadata glue graph and early verify metadata for
DSpark target verify and draft runners (e.g. Inkling2 + DSpark with --attention-backend fa4)."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.flashattention_backend import (  # noqa: E402
    FlashAttentionBackend,
)
from sglang.srt.layers.attention.graph_variants import (  # noqa: E402
    DSV41_CANDIDATE_FILTERED,
    DSV41_CANDIDATE_UNFILTERED,
    DsaGraphVariants,
    Dsv41CandidateGraphVariants,
)
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (  # noqa: E402
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.inkling_sconv_backend import (  # noqa: E402
    InklingShortConvAttnBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (  # noqa: E402
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.early_verify_metadata import (  # noqa: E402
    STAGED_SLOTS,
)
from sglang.srt.model_executor.runner.metadata_glue_graph import (  # noqa: E402
    MetadataGlueGraph,
)
from sglang.srt.speculative.ragged_verify import RaggedVerifyMode  # noqa: E402
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_fa_backend(**overrides) -> FlashAttentionBackend:
    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    full_to_swa = torch.tensor([0, 10, 20, 30, 40, -1], dtype=torch.int64)
    pool = SimpleNamespace(
        full_to_swa_index_mapping=full_to_swa,
        swa_req_ring_size=None,
        request_window=None,
        translate_loc_from_full_to_swa=lambda kv_indices: full_to_swa[kv_indices],
    )
    fields = dict(
        is_draft_runner=False,
        is_dspark_draft=False,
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
    for name, value in fields.items():
        setattr(backend, name, value)
    return backend


class TestFlashAttentionMetadataGlueGating(CustomTestCase):
    def test_target_verify_accepts_static_fa4_with_swa(self):
        backend = _make_fa_backend()
        with mock.patch(
            "sglang.srt.layers.attention.flashattention_backend.read_ragged_verify_mode",
            return_value=RaggedVerifyMode.STATIC,
        ):
            self.assertEqual(backend.glue_target_verify_metadata(), "")
        self.assertTrue(backend._metadata_glued)
        # Inherited no-op hook does not raise when early verify metadata is enabled.
        backend.enable_early_verify_metadata()

    def test_target_verify_rejects_unsafe_configs(self):
        cases = [
            (dict(is_draft_runner=True), RaggedVerifyMode.STATIC, "draft"),
            ({}, RaggedVerifyMode.COMPACT, "ragged"),
            (dict(needs_cpu_seq_lens=True), RaggedVerifyMode.STATIC, "host"),
            (dict(topk=2), RaggedVerifyMode.STATIC, "topk"),
            (dict(is_encoder_decoder=True), RaggedVerifyMode.STATIC, "encoder"),
            (
                dict(runner_ids=SimpleNamespace(is_translating=True)),
                RaggedVerifyMode.STATIC,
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
                RaggedVerifyMode.STATIC,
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
                RaggedVerifyMode.STATIC,
                "sliding window",
            ),
            (dict(attn_cp_size=2), RaggedVerifyMode.STATIC, "context parallelism"),
            (dict(is_prefill_aware_swa=True), RaggedVerifyMode.STATIC, "prefill-aware"),
        ]
        for overrides, ragged_mode, expected_substr in cases:
            backend = _make_fa_backend(**overrides)
            with mock.patch(
                "sglang.srt.layers.attention.flashattention_backend.read_ragged_verify_mode",
                return_value=ragged_mode,
            ):
                why = backend.glue_target_verify_metadata()
            self.assertIn(expected_substr, why)
            self.assertFalse(backend._metadata_glued)

    def test_draft_accepts_dspark_draft_only(self):
        non_dspark = _make_fa_backend(is_draft_runner=True, is_dspark_draft=False)
        self.assertIn("DSpark", non_dspark.glue_draft_metadata())
        self.assertFalse(non_dspark._metadata_glued)

        dspark_draft = _make_fa_backend(is_draft_runner=True, is_dspark_draft=True)
        self.assertEqual(dspark_draft.glue_draft_metadata(), "")
        self.assertTrue(dspark_draft._metadata_glued)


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


class TestEarlyVerifyMetadataVariantGating(CustomTestCase):
    def _make_runner(self, attention_graph_variants=None):
        runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
        runner.capture_forward_mode = ForwardMode.TARGET_VERIFY
        runner.attention_graph_variants = attention_graph_variants
        runner.capture_bs = [1, 2, 4]
        runner.captured_req_width = 4
        runner.buffer_registry = object()
        runner._early_verify_metadata = mock.Mock()
        runner._metadata_glue = mock.Mock(spec=MetadataGlueGraph)
        runner._metadata_glue.disabled = False
        runner._metadata_glue.is_captured.return_value = True
        runner._skip_glued_replay_view = True
        runner._padded_glue = True
        runner.enable_two_batch_overlap = False
        runner._verify_checkpoint_ids = None
        runner.model_runner = SimpleNamespace(lora_manager=None)
        return runner

    def test_variant_free_runner_supports_early_verify_and_stages(self):
        runner = self._make_runner(attention_graph_variants=None)
        self.assertTrue(runner._supports_early_verify_variants())
        self.assertTrue(runner._is_early_verify_variant(None))
        self.assertFalse(runner._is_early_verify_variant("unexpected"))

        key = runner._glue_key(2, str(ForwardMode.TARGET_VERIFY), None)
        self.assertEqual(
            key,
            (
                2,
                str(ForwardMode.TARGET_VERIFY),
                str(ForwardMode.TARGET_VERIFY),
                "early",
            ),
        )

        staged = runner.stage_verify_metadata_early(
            seq_lens=torch.tensor([10, 12], dtype=torch.int32),
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
            out_cache_loc=torch.arange(8, dtype=torch.int64),
            positions=torch.arange(8, dtype=torch.int64),
            max_seq_len=12,
            after=object(),
        )
        self.assertTrue(staged)
        runner._early_verify_metadata.stage.assert_called_once()
        self.assertEqual(
            runner._early_verify_metadata.stage.call_args.kwargs["key"], key
        )

    def test_dsv41_candidate_variants_preserved_and_other_variants_rejected(self):
        dsv4_variants = Dsv41CandidateGraphVariants(
            graph_limits=((DSV41_CANDIDATE_UNFILTERED, 4096),),
            capture_labels=(DSV41_CANDIDATE_UNFILTERED, DSV41_CANDIDATE_FILTERED),
            verify_extra_tokens=4,
        )
        dsv4_runner = self._make_runner(attention_graph_variants=dsv4_variants)
        self.assertTrue(dsv4_runner._supports_early_verify_variants())
        self.assertTrue(
            dsv4_runner._is_early_verify_variant(DSV41_CANDIDATE_UNFILTERED)
        )
        self.assertFalse(dsv4_runner._is_early_verify_variant(None))

        dsa_runner = self._make_runner(
            attention_graph_variants=DsaGraphVariants(index_topk=2048)
        )
        self.assertFalse(dsa_runner._supports_early_verify_variants())
        self.assertFalse(dsa_runner._is_early_verify_variant(None))

    def test_glued_replay_skips_view_and_early_stage_reinstalls(self):
        runner = self._make_runner(attention_graph_variants=None)
        key = runner._glue_key(2, str(ForwardMode.TARGET_VERIFY), None)
        fb = SimpleNamespace(mamba_track_indices=None)

        with mock.patch.object(
            runner, "_init_replay_attn_metadata_from_view"
        ) as from_view:
            # 1) Early-staged replay: reinstalls metadata only, skips view & replay.
            runner._init_replay_attn_metadata(
                fb,
                raw_bs=2,
                bs=2,
                num_tokens=8,
                glue_key=key,
                early_staged=True,
                attention_variant=None,
            )
            runner._metadata_glue.reinstall.assert_called_once_with(key)
            runner._metadata_glue.replay.assert_not_called()
            from_view.assert_not_called()

            # 2) Captured glue replay without early staging: replays directly, skips view.
            runner._init_replay_attn_metadata(
                fb,
                raw_bs=2,
                bs=2,
                num_tokens=8,
                glue_key=key,
                early_staged=False,
                attention_variant=None,
            )
            runner._metadata_glue.replay.assert_called_once_with(key)
            from_view.assert_not_called()

    def test_take_staged_inputs_returns_staged_slots(self):
        runner = self._make_runner(attention_graph_variants=None)
        runner._early_verify_metadata.take.return_value = True
        key = runner._glue_key(2, str(ForwardMode.TARGET_VERIFY), None)
        fb = SimpleNamespace()
        self.assertEqual(
            runner._take_staged_inputs(
                fb, raw_bs=2, bs=2, is_ragged=False, glue_key=key
            ),
            STAGED_SLOTS,
        )


class TestHybridInklingMetadataGlueForwarding(CustomTestCase):
    @staticmethod
    def _make_sconv_backend(*, recordable=True, read_v2p=None):
        sconv = InklingShortConvAttnBackend.__new__(InklingShortConvAttnBackend)
        sconv._slot_gather_recordable = recordable
        sconv._state_ids = SimpleNamespace(read_v2p=read_v2p)
        return sconv

    @staticmethod
    def _make_hybrid(full_backend, linear_backend):
        hybrid = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
        hybrid.full_attn_backend = full_backend
        hybrid.linear_attn_backend = linear_backend
        hybrid.attn_backend_list = [full_backend, linear_backend]
        return hybrid

    def test_hybrid_accepts_fa4_with_recordable_inkling_sconv(self):
        fa = _make_fa_backend()
        sconv = self._make_sconv_backend(recordable=True, read_v2p=None)
        hybrid = self._make_hybrid(fa, sconv)
        with mock.patch(
            "sglang.srt.layers.attention.flashattention_backend.read_ragged_verify_mode",
            return_value=RaggedVerifyMode.STATIC,
        ):
            self.assertEqual(hybrid.glue_target_verify_metadata(), "")
        self.assertTrue(fa._metadata_glued)
        hybrid.enable_early_verify_metadata()

    def test_hybrid_rejects_unrecordable_or_translating_sconv_without_mutating_fa(self):
        for kwargs, substr in (
            ({"recordable": False, "read_v2p": None}, "recordable"),
            (
                {"recordable": True, "read_v2p": torch.zeros(4, dtype=torch.int64)},
                "translating",
            ),
        ):
            fa = _make_fa_backend()
            sconv = self._make_sconv_backend(**kwargs)
            hybrid = self._make_hybrid(fa, sconv)
            with mock.patch(
                "sglang.srt.layers.attention.flashattention_backend.read_ragged_verify_mode",
                return_value=RaggedVerifyMode.STATIC,
            ):
                why = hybrid.glue_target_verify_metadata()
            self.assertIn(substr, why)
            self.assertFalse(fa._metadata_glued)


if __name__ == "__main__":
    unittest.main()
