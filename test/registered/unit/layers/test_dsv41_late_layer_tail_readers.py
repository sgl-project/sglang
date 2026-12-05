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
from sglang.srt.environ import envs
from sglang.srt.layers.attention import deepseek_v4_backend
from sglang.srt.layers.attention.deepseek_v4_backend import (
    SWA_WINDOW,
    DeepseekV4AttnBackend,
    DSV4Metadata,
    late_layer_whole_extend,
)
from sglang.srt.model_executor import forward_batch_info
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner.row_bucket_graph_runner import (
    RowBucketGraphRunner,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    use_breakable_capture_recorder,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
    set_tc_piecewise_forward_context,
)
from sglang.srt.models import deepseek_v4, deepseek_v4_replay_tail
from sglang.srt.models.deepseek_common import decoder_swa_bounded_replay
from sglang.srt.models.deepseek_common.decoder_swa_bounded_replay import (
    late_layer_dp_counts,
)
from sglang.srt.models.deepseek_v4 import DeepseekV4Model
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

CPU = torch.device("cpu")


def _batch(extend_lens, starts=None, capture=CaptureHiddenMode.NULL):
    return SimpleNamespace(
        extend_seq_lens_cpu=extend_lens,
        extend_logprob_start_lens_cpu=starts,
        return_logprob=starts is not None,
        capture_hidden_mode=capture,
    )


class TestWholeExtendRequests(CustomTestCase):
    def test_no_prompt_reader_keeps_the_window_tail(self):
        # No logprobs and output-only logprobs (start == extend) read no
        # prompt row.
        for batch in (
            _batch([300, 50]),
            _batch([300, 50], starts=[300, 50]),
            _batch([300], capture=CaptureHiddenMode.LAST),
        ):
            self.assertIsNone(late_layer_whole_extend(batch, dspark=False))

    def test_dspark_capture_reads_the_tail_only(self):
        # DSpark's target prefill, and its graph capture batches, capture FULL
        # hidden states, but its draft reads tail rows only.
        batch = _batch([300], capture=CaptureHiddenMode.FULL)
        self.assertIsNone(late_layer_whole_extend(batch, dspark=True))

    def test_any_prompt_logprob_reads_the_whole_extend(self):
        # Inside the last window too, and in a prompt shorter than a window:
        # those rows would otherwise get the window floor.
        batch = _batch([300, 300, 300, 50], starts=[0, 300, 300 - SWA_WINDOW, 0])
        whole = late_layer_whole_extend(batch, dspark=False)
        self.assertEqual(whole, [True, False, True, True])

    def test_full_hidden_capture_reads_every_row(self):
        batch = _batch([300, 50], capture=CaptureHiddenMode.FULL)
        self.assertEqual(late_layer_whole_extend(batch, dspark=False), [True, True])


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


class TestPrefillGraphTailCapacity(CustomTestCase):
    """The backend's graph check and the DP vote's view of it agree: no DP rank
    replays the prefill graph while another runs the step eagerly."""

    def _backend(self, capacity):
        backend = object.__new__(DeepseekV4AttnBackend)
        backend.enable_decoder_swa_bounded_replay = True
        backend._prefill_graph_tail_capacity = lambda: capacity
        backend.model_runner = SimpleNamespace(spec_algorithm=SpeculativeAlgorithm.NONE)
        return backend

    def _both(self, extend_lens, capacity, starts=None, full=False):
        hidden = CaptureHiddenMode.FULL if full else CaptureHiddenMode.NULL
        forward_batch = _batch(extend_lens, starts, capture=hidden)
        forward_batch.seq_lens_cpu = torch.tensor([400] * len(extend_lens))
        schedule_batch = SimpleNamespace(
            extend_lens=extend_lens,
            extend_logprob_start_lens=starts,
            return_logprob=starts is not None,
            reqs=[SimpleNamespace(return_hidden_states_mode=hidden)] * len(extend_lens),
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


class TestTailReadersCheck(CustomTestCase):
    def _check(self, batch, tail_lens, dspark=False):
        model = SimpleNamespace(dspark_layers_to_capture=[1] if dspark else None)
        tail = SimpleNamespace(extend_seq_lens_cpu=tail_lens)
        DeepseekV4Model._check_late_layer_tail_readers(model, batch, tail)

    def test_tail_covering_the_readers_passes(self):
        self._check(_batch([300, 50], starts=[300, 50]), [128, 50])
        self._check(_batch([300, 50], starts=[200, 0]), [128, 50])
        self._check(_batch([300, 50], starts=[0, 0]), [300, 50])
        self._check(_batch([300], capture=CaptureHiddenMode.FULL), [300])
        self._check(_batch([300], capture=CaptureHiddenMode.FULL), [128], dspark=True)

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


def _prefill_graph_replay(*, ratios, seq_len):
    """The backend's default replayed-context limit and the widths a replay gives
    the full-row and tail metadata, for one request of ``seq_len`` tokens."""
    seen = {}

    def build_full(forward_batch, *, max_seq_len_override, use_prefill_cuda_graph):
        seen["full"] = max_seq_len_override

    def build_tail(forward_batch, max_seq_len):
        seen["tail"] = max_seq_len

    backend = object.__new__(DeepseekV4AttnBackend)
    backend.max_kv_len = 4096
    backend.low_ratios = tuple(ratio for ratio in ratios if ratio in (1, 2))
    backend.has_c4 = 4 in ratios
    backend.has_c128 = 128 in ratios
    backend._build_forward_metadata = build_full
    backend._prefill_graph_translates_swa_loc = lambda metadata: False
    backend._prefill_graph_tail_metadata = build_tail
    backend._activate_request_window = lambda: None
    capture = object.__new__(DSV4Metadata)
    capture.prefill_graph_tail = True
    with patch.object(DSV4Metadata, "refresh_for_breakable_cuda_graph_replay_"):
        seen["limit"] = backend.prefill_cuda_graph_default_max_seq_len
        DeepseekV4AttnBackend.prepare_forward_metadata_for_breakable_cuda_graph_replay(
            backend,
            capture,
            SimpleNamespace(
                seq_lens_cpu=torch.tensor([seq_len]), max_seq_len_override=1 << 20
            ),
        )
    return seen


class TestPrefillGraphReplayContext(CustomTestCase):
    """DeepSeek-V4.1's prefill graph replays any context, its metadata spanning the
    live context; with c4/c128 compress metadata the width stays fixed."""

    def test_limit_and_metadata_width(self):
        seq_len = 155648 + 1024
        for ratios, width in (((1, 2), seq_len), ((4, 128), 1 << 20)):
            with self.subTest(ratios=ratios):
                self.assertEqual(
                    _prefill_graph_replay(ratios=ratios, seq_len=seq_len),
                    {"limit": None, "full": width, "tail": width},
                )


class TestNPUDecoderTailGraph(CustomTestCase):
    def test_disabling_inner_graph_keeps_the_outer_tail_break(self):
        model = SimpleNamespace(
            config=SimpleNamespace(model_type="deepseek_v41"),
            tail_writes_source_kv=True,
            late_layer_start=20,
            end_layer=40,
        )
        with (
            patch.object(deepseek_v4_replay_tail, "is_npu", return_value=True),
            patch.object(
                deepseek_v4_replay_tail, "check_cuda_graph_backend", return_value=True
            ),
            envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(False),
        ):
            for limit, expected in ((2048, SWA_WINDOW), (0, 0)):
                with (
                    self.subTest(limit=limit),
                    envs.SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS.override(limit),
                ):
                    tail = deepseek_v4_replay_tail.DecoderReplayTail.maybe_create(model)
                    self.assertIsNotNone(tail)
                    self.assertEqual(tail.runner.max_rows, expected)

    def test_short_peer_keeps_every_rank_on_the_eager_tail(self):
        for counts, expected in (([128, 128], 1), ([128, 64], 2)):
            for rank, num_rows in enumerate(counts):
                with self.subTest(counts=counts, rank=rank):
                    self.assertEqual(
                        self._tail_result(rank, num_rows, counts), expected
                    )

    def test_request_window_tail_uses_live_break_even_with_exact_rows(self):
        self.assertEqual(
            self._tail_result(0, 128, [128, 128], request_window=object()), 2
        )

    def _tail_result(self, rank, num_rows, counts, *, request_window=None):
        forward_batch = SimpleNamespace(
            input_ids=torch.zeros(num_rows, dtype=torch.int64),
            global_late_layer_num_tokens_cpu=counts,
        )
        tail = SimpleNamespace(positions=forward_batch.input_ids, rows=lambda t: t)
        backend = SimpleNamespace(
            forward_metadata=SimpleNamespace(late_layer_tail=tail),
            request_window=request_window,
            prefill_graph_replay_batch=forward_batch,
            can_capture_prefill_tail_attention=lambda **kwargs: False,
            exit_late_layer_tail=lambda *args: None,
        )
        runner = RowBucketGraphRunner(row_step=128, max_rows=128, label="test")
        runner._warm = True
        dp = SimpleNamespace(
            capturing_prefill_graph=False, every_rank_reaches_rank_barrier=True
        )
        published = []
        tail_layers = SimpleNamespace(
            runner=runner,
            _can_capture_moe_bound=lambda batch: True,
            run=lambda **kwargs: (1, None, []),
            _run_layers_eagerly=lambda **kwargs: (2, None, []),
            _write_bridge=lambda *args, outputs: published.extend(outputs),
        )
        with (
            patch.object(deepseek_v4_replay_tail, "is_npu", return_value=True),
            patch.object(
                deepseek_v4_replay_tail,
                "get_flags",
                return_value=SimpleNamespace(dp=dp),
            ),
            patch.object(
                deepseek_v4_replay_tail,
                "get_parallel",
                return_value=SimpleNamespace(attn_dp_rank=rank, tp_rank=rank),
            ),
            patch.object(
                deepseek_v4_replay_tail, "get_attn_backend", return_value=backend
            ),
            patch.object(
                deepseek_v4_replay_tail,
                "_enter_eager_tail_in_prefill_graph",
                return_value=((), forward_batch),
            ),
            patch.object(
                deepseek_v4_replay_tail,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_none=lambda: False),
            ),
            set_tc_piecewise_forward_context(forward_batch, [], None, [], []),
            envs.SGLANG_LOG_FORWARD_ITERS.override(False),
        ):
            deepseek_v4_replay_tail._tail_layers_in_prefill_graph(
                tail_layers=tail_layers,
                rebuild=list,
                capture_dspark=False,
                block_rows=SWA_WINDOW,
                source_kv_layer_id=20,
                dp=True,
                bridge_key=(False, False),
                bridge=None,
                leaves=[],
                positions=tail.positions,
                input_ids=forward_batch.input_ids,
                input_ids_global=forward_batch.input_ids,
            )
        return published[0]

    def test_kv_break_writes_each_replays_slots(self):
        cache = torch.zeros(6, dtype=torch.int64)
        kv = torch.tensor([1, 2])
        calls = []

        def store_cache(*, layer_id, swa_k, forward_batch):
            cache.index_copy_(0, forward_batch.out_cache_loc, swa_k)

        recorder = SimpleNamespace(
            end_current_segment=lambda: None,
            begin_next_segment=lambda: None,
            retain_for_replay=lambda value: value,
            register_eager_call=calls.append,
        )
        with use_breakable_capture_recorder(recorder):
            deepseek_v4_replay_tail.bcg_tail_npu_kv_store(20, kv)
        self.assertEqual(cache.tolist(), [0, 0, 0, 0, 0, 0])
        with patch.object(
            deepseek_v4_replay_tail,
            "get_attn_backend",
            return_value=SimpleNamespace(store_cache=store_cache),
        ):
            for slots, values in (((0, 2), (1, 2)), ((3, 5), (7, 9))):
                kv.copy_(torch.tensor(values))
                batch = SimpleNamespace(
                    global_num_token_non_padded_cpu=2, out_cache_loc=torch.tensor(slots)
                )
                with set_tc_piecewise_forward_context(batch, [], None, [], []):
                    calls[0]()
        self.assertEqual(cache.tolist(), [1, 0, 2, 7, 0, 9])

    def test_tail_attention_uses_one_break_and_reads_current_kv(self):
        """Omit the empty device segments between the live tail operations."""
        cache = torch.zeros(6, dtype=torch.int64)
        kv = torch.empty(2, dtype=torch.int64)
        query = torch.zeros_like(kv)
        output = torch.empty_like(kv)
        calls = []
        breaks = []
        layer = SimpleNamespace(
            attn_mqa=SimpleNamespace(layer_id=0),
            layer_id=0,
            compress_ratio=1,
            compressor=None,
            indexer=object(),
        )

        def store_cache(*, layer_id, swa_k, forward_batch):
            cache.index_copy_(0, forward_batch.out_cache_loc, swa_k)

        def index_kv(*, layer, x, q_lora, positions, forward_batch):
            slots = forward_batch.out_cache_loc
            forward_batch.indexed_from = cache[slots].clone()

        def attention(*, forward_batch, **kwargs):
            # The Indexer break must have observed the KV this call's break wrote.
            self.assertEqual(
                forward_batch.indexed_from.tolist(),
                cache[forward_batch.out_cache_loc].tolist(),
            )
            return forward_batch.indexed_from

        last_batch = None

        def add_output(q, k, out, layer_id, ratio, sink, *, save_kv_cache):
            out.copy_(attention(forward_batch=last_batch))

        backend = SimpleNamespace(
            store_cache=store_cache,
            forward_low_ratio_sources=index_kv,
            forward=attention,
        )
        recorder = SimpleNamespace(
            end_current_segment=lambda: breaks.append("end"),
            begin_next_segment=lambda: breaks.append("begin"),
            retain_for_replay=lambda value: value,
            register_eager_call=calls.append,
        )
        with use_breakable_capture_recorder(recorder):
            deepseek_v4.bcg_dsv41_npu_tail_attention(
                layer,
                query,
                kv,
                query,
                query,
                query,
                output,
                query,
                add_output,
            )
        self.assertEqual(breaks, ["end", "begin"])
        self.assertEqual(len(calls), 1)
        with (
            patch.object(deepseek_v4, "get_attn_backend", return_value=backend),
            patch.object(deepseek_v4_replay_tail, "get_attn_backend", return_value=backend),
            patch.object(
                deepseek_v4,
                "deepseek_v4_attention_with_output",
                add_output,
            ),
        ):
            for slots, values in (((0, 2), (1, 2)), ((5, 3), (9, 7))):
                kv.copy_(torch.tensor(values))
                batch = SimpleNamespace(
                    global_num_token_non_padded_cpu=2,
                    out_cache_loc=torch.tensor(slots),
                )
                last_batch = batch
                with set_tc_piecewise_forward_context(
                    batch, [layer.attn_mqa], None, [], []
                ):
                    calls[0]()
                self.assertEqual(sorted(output.tolist()), sorted(values))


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

    def test_tail_break_uses_live_prefix_of_hoisted_rows(self):
        # Bucket of 8 rows, the 5 live tail rows first.
        hoisted_req = torch.tensor([7, 7, 9, 9, 9, 0, 0, 0])
        hoisted_pos = torch.tensor([2, 3, 3, 4, 5, 0, 0, 0])
        positions = hoisted_pos[:5].clone()
        req, pos, index_req, index_pos = self._run(hoisted_req, hoisted_pos, positions)
        self.assertEqual(req.tolist(), [7, 7, 9, 9, 9])
        self.assertEqual(pos.tolist(), [2, 3, 3, 4, 5])
        self.assertEqual(index_req.tolist(), [7, 7, 9, 9, 9])
        self.assertEqual(index_pos.tolist(), [2, 3, 3, 4, 5])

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
