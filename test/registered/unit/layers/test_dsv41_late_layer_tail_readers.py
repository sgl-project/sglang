"""Decoder SWA bounded replay: the rows the late layers run (whole extends for
requests that read prompt rows) and how DP ranks learn each other's. CPU only."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
    late_layer_tail_layout,
)
from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import Mxfp8Activation
from sglang.srt.arg_groups import deepseek_v4_hook
from sglang.srt.layers.attention import deepseek_v4_backend
from sglang.srt.layers.attention.deepseek_v4_backend import (
    SWA_WINDOW,
    DeepseekV4AttnBackend,
    late_layer_whole_extend,
)
from sglang.srt.layers.moe import MoeA2ABackend
from sglang.srt.managers.schedule_batch import carry_late_window_floors
from sglang.srt.model_executor import forward_batch_info
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    compute_local_num_token_non_padded,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.models.deepseek_common import decoder_swa_bounded_replay
from sglang.srt.models.deepseek_common.decoder_swa_bounded_replay import (
    late_layer_dp_counts,
    rebind_eager_tail_moe_counts,
)
from sglang.srt.models.deepseek_v4 import DeepseekV4Model
from sglang.srt.runtime_context import (
    get_context,
    get_flags,
    get_parallel,
    override_platform,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

CPU = torch.device("cpu")


def _batch(extend_lens, starts=None, capture=CaptureHiddenMode.NULL):
    return SimpleNamespace(
        extend_seq_lens_cpu=extend_lens,
        extend_logprob_start_lens_cpu=starts,
        return_logprob=starts is not None,
        capture_hidden_mode=capture,
    )


class TestWholeExtendRequests(CustomTestCase):
    def test_any_prompt_logprob_reads_the_whole_extend(self):
        # Inside the last window too, and in a prompt shorter than a window:
        # those rows would otherwise get the window floor.
        batch = _batch([300, 300, 300, 50], starts=[0, 300, 300 - SWA_WINDOW, 0])
        whole = late_layer_whole_extend(batch, dspark=False)
        self.assertEqual(whole, [True, False, True, True])


class TestWholeExtendLayout(CustomTestCase):
    def test_other_requests_match_the_window_layout(self):
        extend_lens, seq_lens = [200, 300, 50], [300, 600, 50]
        token_indices, tail_lens, floor = late_layer_tail_layout(
            extend_lens_cpu=extend_lens,
            seq_lens_cpu=seq_lens,
            tail_len=SWA_WINDOW,
            device=CPU,
            whole_extend=[False, True, False],
        )
        base_indices, base_lens, base_floor = late_layer_tail_layout(
            extend_lens_cpu=extend_lens,
            seq_lens_cpu=seq_lens,
            tail_len=SWA_WINDOW,
            device=CPU,
        )
        self.assertEqual(tail_lens, [128, 300, 50])
        self.assertEqual(base_lens, [128, 128, 50])
        # The first and last requests keep the window layout row for row.
        torch.testing.assert_close(token_indices[:128], base_indices[:128])
        torch.testing.assert_close(floor[:128], base_floor[:128])
        torch.testing.assert_close(token_indices[428:], base_indices[256:])
        torch.testing.assert_close(floor[428:], base_floor[256:])
        # The whole request: every row of its extend, each with its plain window
        # (a floor a window below the extend start).
        torch.testing.assert_close(token_indices[128:428], torch.arange(200, 500))
        expected = torch.full((300,), 600 - 300 - SWA_WINDOW, dtype=torch.int32)
        torch.testing.assert_close(floor[128:428], expected)

    def test_short_whole_extend_keeps_its_plain_window(self):
        # A chunk shorter than a window is floored one window back otherwise.
        _, tail_lens, floor = late_layer_tail_layout(
            extend_lens_cpu=[40],
            seq_lens_cpu=[300],
            tail_len=SWA_WINDOW,
            device=CPU,
            whole_extend=[True],
        )
        self.assertEqual(tail_lens, [40])
        expected = torch.full((40,), 300 - 40 - SWA_WINDOW, dtype=torch.int32)
        torch.testing.assert_close(floor, expected)

    def test_window_floor_keeps_reads_after_the_cache_hit(self):
        # Rows of a request that resumed at 700 never read below it; a request
        # with no carried floor keeps its plain window.
        _, _, floor = late_layer_tail_layout(
            extend_lens_cpu=[300, 40, 300],
            seq_lens_cpu=[1000, 740, 1000],
            tail_len=SWA_WINDOW,
            device=CPU,
            whole_extend=[True, False, True],
            window_floors=[700, 700, 0],
        )
        torch.testing.assert_close(
            floor[:340], torch.full((340,), 700, dtype=torch.int32)
        )
        torch.testing.assert_close(
            floor[340:],
            torch.full((300,), 1000 - 300 - SWA_WINDOW, dtype=torch.int32),
        )

    def test_window_floor_carries_to_the_next_chunk(self):
        # Chunks of 64 and then 40 tokens after a hit at 1024: the second chunk's
        # window would reach back to 1000 or 960, below the hit.
        for whole in (True, False):
            _, _, floor = late_layer_tail_layout(
                extend_lens_cpu=[300, 40],
                seq_lens_cpu=[1000, 1024 + 64 + 40],
                tail_len=SWA_WINDOW,
                device=CPU,
                whole_extend=[False, whole],
                window_floors=[0, 1024],
            )
            torch.testing.assert_close(
                floor[:SWA_WINDOW],
                torch.full((SWA_WINDOW,), 1000 - SWA_WINDOW, dtype=torch.int32),
            )
            torch.testing.assert_close(
                floor[SWA_WINDOW:], torch.full((40,), 1024, dtype=torch.int32)
            )

    def test_window_floor_restarts_with_the_swa_window(self):
        # A new slot or a retraction moves the floor to the new prefix; a later
        # chunk keeps the first chunk's.
        def req(req_pool_idx, is_retracted, prefix_len, late_window_floor):
            return SimpleNamespace(
                kv=SimpleNamespace(req_pool_idx=req_pool_idx),
                is_retracted=is_retracted,
                prefix_len=prefix_len,
                late_window_floor=late_window_floor,
            )

        reqs = [
            req(None, False, 1024, 0),
            req(3, False, 1088, 1024),
            req(5, True, 512, 2048),
        ]
        self.assertEqual(carry_late_window_floors(reqs), [1024, 1024, 512])


class TestPrefillGraphTailCapacity(CustomTestCase):
    """The backend's graph check and the DP vote's view of it agree: no DP rank
    replays the prefill graph while another runs the step eagerly."""

    def _backend(self, capacity):
        backend = object.__new__(DeepseekV4AttnBackend)
        backend.enable_decoder_swa_bounded_replay = True
        backend._prefill_graph_tail_capacity = lambda: capacity
        backend.model_runner = SimpleNamespace(spec_algorithm=SpeculativeAlgorithm.NONE)
        return backend

    def _both(
        self, extend_lens, capacity, starts=None, full=False, prefix=None, resets=None
    ):
        """prefix: cached prefix per request. A hit whose SWA window this step
        resets (resets, default all) reaches the forward batch with its last
        window of the prefix folded in front of its extend, as the worker's
        fold_encoder_swa_replay builds it after the vote."""
        hidden = CaptureHiddenMode.FULL if full else CaptureHiddenMode.NULL
        prefix = prefix or [0] * len(extend_lens)
        resets = resets if resets is not None else [True] * len(extend_lens)
        replay = [min(p, SWA_WINDOW) if r else 0 for p, r in zip(prefix, resets)]
        forward_batch = _batch(
            [n + r for n, r in zip(extend_lens, replay)],
            None if starts is None else [s + r for s, r in zip(starts, replay)],
            capture=hidden,
        )
        forward_batch.seq_lens_cpu = torch.tensor([400] * len(extend_lens))
        schedule_batch = SimpleNamespace(
            extend_lens=extend_lens,
            extend_logprob_start_lens=starts,
            return_logprob=starts is not None,
            reqs=[SimpleNamespace(return_hidden_states_mode=hidden)] * len(extend_lens),
            forward_mode=ForwardMode.EXTEND,
            prefix_lens=prefix,
            encoder_swa_reset=resets,
        )
        backend = self._backend(capacity)
        with (
            patch.object(
                deepseek_v4_backend, "_prefill_graph_max_seq_len", return_value=16384
            ),
            patch.object(
                deepseek_v4_backend,
                "get_server_return_hidden_states_mode",
                return_value=CaptureHiddenMode.NULL,
            ),
        ):
            can_run = backend.can_run_prefill_cuda_graph(forward_batch)
            vote = backend.vote_prefill_cuda_graph(schedule_batch)
        self.assertEqual(can_run, vote)
        return vote

    def test_whole_extend_counts_against_the_tail_block(self):
        self.assertTrue(self._both([300, 300], capacity=256))
        # A prompt-logprob request's tail no longer fits: run the step eagerly.
        self.assertFalse(self._both([300, 300], 256, starts=[0, 300]))
        self.assertTrue(self._both([300, 300], 428, starts=[0, 300]))
        self.assertFalse(self._both([300], 256, full=True))

    def test_folded_replay_rows_count_against_the_tail_block(self):
        # Prompt-logprob hits on a 1024-token prefix: their 250-row extends fit
        # a 512-row block, but the folded extends (each hit's 128 replay rows in
        # front) do not. Every rank must see that at vote time.
        hits = dict(starts=[0, 0], prefix=[1024, 1024])
        self.assertFalse(self._both([250, 250], 512, **hits))
        self.assertTrue(self._both([250, 250], 756, **hits))
        # Requests that keep their window fold nothing.
        self.assertTrue(self._both([250, 250], 512, resets=[False, False], **hits))
        # Without prompt readers a tail stays one window, folded or not.
        self.assertTrue(self._both([2, 2], 256, prefix=[1024, 1024]))

    def test_graph_vote_keeps_replay_with_its_request(self):
        # Only the first request needs its whole extend for prompt logprobs.
        # Replay on the second request still leaves just one SWA window there.
        batch = dict(starts=[0, 250], prefix=[1024, 1024])
        self.assertTrue(self._both([250, 250], 384, resets=[False, True], **batch))
        self.assertFalse(self._both([250, 250], 384, resets=[True, False], **batch))


class TestEagerTailMoeBounds(CustomTestCase):
    def setUp(self):
        self.enterContext(get_context().override_server_args())
        self.enterContext(
            patch.object(get_flags().moe, "a2a_backend", MoeA2ABackend.MEGAMOE)
        )

    def test_tp_to_ep_mask_follows_the_compacted_tail(self):
        # The full extend's padded width gives the last TP rank only 30 real
        # rows. After replay compacts it to 128 rows, every rank owns 32.
        for full_rows, tail_lens, shard_counts in (
            (129, [128], [32, 32, 32, 32]),
            (130, [128, 1], [33, 32, 32, 32]),
        ):
            for rank, expected in enumerate(shard_counts):
                with (
                    self.subTest(full_rows=full_rows, rank=rank),
                    get_parallel().override(
                        tp_size=4,
                        tp_rank=rank,
                        attn_tp_size=4,
                        attn_tp_rank=rank,
                        moe_ep_size=4,
                        moe_ep_rank=rank,
                    ),
                ):
                    global_count = torch.tensor(full_rows, dtype=torch.int32)
                    local_count = compute_local_num_token_non_padded(
                        global_count, 132, sharded=True
                    )
                    batch = SimpleNamespace(
                        global_num_token_non_padded_cpu=full_rows,
                        global_num_token_non_padded=global_count,
                        num_token_non_padded=local_count,
                    )
                    rebind_eager_tail_moe_counts(batch, tail_lens)
                    self.assertEqual(batch.num_token_non_padded.item(), expected)
                    self.assertEqual(
                        batch.global_num_token_non_padded.item(), sum(tail_lens)
                    )
                    self.assertEqual(
                        batch.global_num_token_non_padded_cpu, sum(tail_lens)
                    )


class TestTailReadersCheck(CustomTestCase):
    def _check(self, batch, tail_lens, dspark=False):
        model = SimpleNamespace(dspark_layers_to_capture=[1] if dspark else None)
        tail = SimpleNamespace(extend_seq_lens_cpu=tail_lens)
        DeepseekV4Model._check_late_layer_tail_readers(model, batch, tail)

    def test_tail_missing_rows_raises(self):
        with self.assertRaises(ValueError):
            self._check(_batch([300], starts=[0]), [128])
        with self.assertRaises(ValueError):
            self._check(_batch([300], capture=CaptureHiddenMode.FULL), [128])


class TestLateLayerRowsUnderDpAttention(CustomTestCase):
    """A rank replaying the prefill graph never runs the model's late-layer code,
    so its eager peers learn its late-layer rows before the forward."""

    def setUp(self):
        override = get_context().override_server_args(
            tp_size=2,
            attn_dp_size=2,
            cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig(bs=[])),
        )
        override.install()
        self.addCleanup(override.restore)

    def _dp_rank(self, rank):
        return get_parallel().override(
            attn_tp_size=1,
            attn_dp_size=2,
            attn_dp_rank=rank,
            tp_group=SimpleNamespace(cpu_group=None),
        )

    def test_rows_are_exchanged_before_the_forward(self):
        # Rank 0 prefills 300 rows; rank 1 is idle.
        n = 300
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(n),
            req_pool_indices=torch.tensor([1]),
            seq_lens=torch.tensor([n]),
            out_cache_loc=torch.arange(n),
            seq_lens_sum=n,
            positions=torch.arange(n),
            seq_lens_cpu=torch.tensor([n]),
            extend_num_tokens=n,
            extend_seq_lens=torch.tensor([n]),
            extend_seq_lens_cpu=[n],
            extend_prefix_lens_cpu=[0],
            is_extend_in_batch=True,
        )
        fb.init_mlp_sync_metadata(
            SimpleNamespace(
                global_num_tokens=[n, 0],
                global_num_tokens_for_logprob=[1, 0],
                dp_spec_prefill_coordination_applied=False,
                draft_global_num_tokens=None,
                can_run_decode_cuda_graph=False,
                can_run_dp_draft_cuda_graph=False,
            ),
            CPU,
        )
        backend = object.__new__(DeepseekV4AttnBackend)
        backend.enable_decoder_swa_bounded_replay = True
        backend.model_runner = SimpleNamespace(spec_algorithm=SpeculativeAlgorithm.NONE)
        backend.get_cpu_graph_seq_len_fill_value = lambda: 1
        runner = MagicMock(attn_backend=backend, is_draft_worker=False)
        runner.attn_tp_sequence_sharded.return_value = False

        def idle_peer(out, local, group):
            # The idle peer has no tail rows and permits replay.
            out.copy_(torch.cat([local, local.new_tensor([0, 1])]))

        with (
            self._dp_rank(0),
            # CPU runners have no driver to pin the synced token counts with.
            patch.object(forward_batch_info, "_is_cpu", True),
            patch.object(
                forward_batch_info, "all_gather_single", side_effect=idle_peer
            ),
        ):
            fb.prepare_mlp_sync_batch(runner)
        self.assertEqual(fb.global_late_layer_num_tokens_cpu, [SWA_WINDOW, 0])

        for rank, local_rows in ((0, SWA_WINDOW), (1, 0)):
            with (
                self.subTest(rank=rank),
                self._dp_rank(rank),
                patch.object(
                    decoder_swa_bounded_replay,
                    "all_gather_single",
                    side_effect=AssertionError("a collective inside the forward"),
                ),
            ):
                counts = late_layer_dp_counts(fb, local_rows, in_graph=False)
            self.assertEqual(counts, [SWA_WINDOW, 0])


class TestDecoderReplayDpAdmission(CustomTestCase):
    """Decoder SWA bounded replay under attention DP needs every rank's late-layer
    row count wired into the MoE path, which TP MoE and MegaMoE have."""

    def _validate(self, *, platform, a2a, replay=True, gfx1250=False):
        view = SimpleNamespace(
            dsv4_attn_backend="dsv4",
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(backend=Backend.DISABLED)
            ),
            enable_encoder_swa_bounded_replay=False,
            enable_lora=False,
            lora_paths=None,
            speculative_algorithm="DSPARK",
            enable_hisparse=False,
            enable_two_batch_overlap=False,
            pp_size=1,
            disaggregation_mode="null",
            tp_size=4,
            attn_dp_size=4,
            attn_cp_size=1,
            dcp_size=1,
            enable_prefill_cp=False,
            enable_return_hidden_states=False,
            ep_join_mode=None,
            moe_a2a_backend=a2a,
            enable_decoder_swa_bounded_replay=replay,
        )
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41")
        )
        with (
            override_platform(
                is_cuda=platform == "cuda",
                is_hip=platform == "rocm",
                is_npu=False,
                is_musa=False,
            ),
            patch.object(deepseek_v4_hook, "resolving_view", return_value=view),
            patch.object(
                deepseek_v4_hook, "model_config_of", return_value=model_config
            ),
            patch.object(deepseek_v4_hook, "declare_resolution") as declare,
            patch.object(
                deepseek_v4_hook, "is_gfx1250_supported", return_value=gfx1250
            ),
            patch(
                "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
                return_value=False,
            ),
        ):
            deepseek_v4_hook.validate_deepseek_v41_features(object())
        if declare.call_args is None:
            return None
        return declare.call_args.kwargs["enable_decoder_swa_bounded_replay"]

    def test_supported_moe_paths_admit_dp(self):
        for platform in ("rocm", "cuda"):
            for a2a in ("none", "megamoe"):
                with self.subTest(platform=platform, a2a=a2a):
                    self._validate(platform=platform, a2a=a2a)
                    self.assertTrue(
                        self._validate(platform=platform, a2a=a2a, replay=None)
                    )

    def test_other_rocm_moe_paths_refuse_dp(self):
        with self.assertRaisesRegex(ValueError, "DP attention other than"):
            self._validate(platform="rocm", a2a="mori")
        self.assertFalse(self._validate(platform="rocm", a2a="mori", replay=None))

    def test_gfx1250_megamoe_refuses_dp(self):
        # MegaMoEGfx1250 does not gather every DP count the way MegaMoEv2 does.
        with self.assertRaisesRegex(ValueError, "DP attention other than"):
            self._validate(platform="rocm", a2a="megamoe", gfx1250=True)
        self.assertFalse(
            self._validate(platform="rocm", a2a="megamoe", replay=None, gfx1250=True)
        )
        self.assertTrue(
            self._validate(platform="rocm", a2a="none", replay=None, gfx1250=True)
        )
        # The arch of the launching host says nothing about a CUDA platform.
        self.assertTrue(
            self._validate(platform="cuda", a2a="megamoe", replay=None, gfx1250=True)
        )


class TestDSV4LateLayerTailLowRatioRows(CustomTestCase):
    """An eager low-ratio break inside the prefill graph's late-layer tail must read
    the hoisted rows of the tail, not rows rebuilt from the whole extend."""

    def _run(self, hoisted_req, hoisted_pos, positions, q_lora=None):
        backend = object.__new__(deepseek_v4_backend.DeepseekV4AttnBackend)
        backend.tail_source_kv_layer_id = None
        backend.forward_metadata = SimpleNamespace(
            low_ratio_req_indices=hoisted_req, low_ratio_pos_i64=hoisted_pos
        )
        backend._low_ratio_compress = MagicMock()
        backend._low_ratio_index_topk = MagicMock()
        # Two requests extend 4 and 6 tokens; the tail keeps their last 2 and 3.
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            encoder_swa_replay=False,
            req_pool_indices=torch.tensor([7, 9]),
            extend_seq_lens=torch.tensor([4, 6]),
        )
        layer = SimpleNamespace(layer_id=21, compressor=object(), indexer=object())
        with (
            patch.object(deepseek_v4_backend, "dsa_use_prefill_cp", return_value=False),
            patch.object(
                deepseek_v4_backend.DeepseekV4AttnBackend,
                "_low_ratio_in_prefill_graph",
                return_value=False,
            ),
        ):
            backend.forward_low_ratio_sources(
                layer=layer,
                x=torch.zeros(positions.shape[0], 4),
                q_lora=torch.zeros(positions.shape[0], 4) if q_lora is None else q_lora,
                positions=positions,
                forward_batch=forward_batch,
            )
        compress_args = backend._low_ratio_compress.call_args.args
        index_args = backend._low_ratio_index_topk.call_args.args
        self.index_q_lora = index_args[2]
        return compress_args[2], compress_args[3], index_args[3], index_args[4]

    def test_dp_padding_cuts_a_quantized_q_lora_by_rows(self):
        """HIP's quantized q_lora raises a TypeError on a plain slice; DP padding past the
        hoisted rows must cut it field by field."""
        q_lora = Mxfp8Activation(
            q=torch.arange(320).view(5, 64), scale=torch.arange(10).view(5, 2)
        )
        positions = torch.tensor([2, 3, 3, 0, 0])
        self._run(torch.tensor([7, 7, 9]), torch.tensor([2, 3, 3]), positions, q_lora)
        self.assertTrue(torch.equal(self.index_q_lora.q, q_lora.q[:3]))
        self.assertTrue(torch.equal(self.index_q_lora.scale, q_lora.scale[:3]))


if __name__ == "__main__":
    unittest.main()
