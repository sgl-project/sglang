import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.pd_disaggregation_hook import validate_decode_local_prefill
from sglang.srt.disaggregation.decode import _num_local_prefill_reqs_joining
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler_components.load_inquirer import (
    SchedulerLoadInquirer,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel, publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _req(rid: str, local: bool, num_tokens: int = 4) -> Req:
    return Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", range(num_tokens)),
        sampling_params=SamplingParams(max_new_tokens=8),
        disagg_local_prefill=local,
    )


class TestDecodeLocalPrefillValidation(CustomTestCase):
    """The flag is refused where the decode server cannot run a prefill chunk."""

    def _args(self, **kwargs) -> ServerArgs:
        fields = dict(
            model_path="dummy",
            disaggregation_mode="decode",
            disaggregation_decode_enable_local_prefill=True,
            chunked_prefill_size=1024,
        )
        fields.update(kwargs)
        return ServerArgs(**fields)

    def test_accepts_supported_decode_config(self):
        validate_decode_local_prefill(self._args())

    def test_rejects_unsupported_configs(self):
        for kwargs, reason in (
            ({"disaggregation_mode": "prefill"}, "requires --disaggregation-mode"),
            ({"pp_size": 2}, "pipeline parallelism"),
            ({"moe_a2a_backend": "deepep"}, "--moe-a2a-backend deepep"),
            ({"chunked_prefill_size": -1}, "disabled chunked prefill"),
            ({"speculative_algorithm": "EAGLE"}, "speculative decoding"),
        ):
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    validate_decode_local_prefill(self._args(**kwargs))


class TestLocalPrefillJoinCounting(CustomTestCase):
    """Local requests joining the running batch hold slots the prebuilt
    admission must count, or transfers push the batch past
    --max-running-requests."""

    def test_counts_last_extend_batch_and_chunked_request_once(self):
        chunked = _req("chunked", True)
        last_batch = SimpleNamespace(
            reqs=[_req("prefilled", True), chunked], forward_mode=ForwardMode.EXTEND
        )
        self.assertEqual(
            _num_local_prefill_reqs_joining(last_batch=last_batch, chunked_req=chunked),
            2,
        )
        self.assertEqual(
            _num_local_prefill_reqs_joining(last_batch=None, chunked_req=chunked), 1
        )

    def test_counts_mixed_decode_rows_once(self):
        """A mixed chunk step empties the running batch and carries its decode
        rows in the MIXED last batch, so every request of that batch joins at
        the merge."""
        decoding = [_req(f"d{i}", False) for i in range(2)]
        last_batch = SimpleNamespace(
            reqs=[_req("prefilled", True), *decoding], forward_mode=ForwardMode.MIXED
        )
        self.assertEqual(
            _num_local_prefill_reqs_joining(last_batch=last_batch, chunked_req=None), 3
        )


class TestPrebuiltPrioritySortSkipsMatching(CustomTestCase):
    """Transferred requests' prefix metadata belongs to prealloc; the priority
    sort of the prebuilt queue must never prefix-match them, even though a
    local-prefill decode server matches its own waiting prompts."""

    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(
                model_path="dummy",
                disaggregation_mode="decode",
                disaggregation_decode_enable_local_prefill=True,
                chunked_prefill_size=1024,
            ),
            role="test",
        )

    def test_match_prefix_false_sorts_without_touching_prefixes(self):
        from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
        from sglang.srt.mem_cache.radix_cache import RadixCache

        cache = RadixCache.create_simulated()
        cache.match_prefix = MagicMock(wraps=cache.match_prefix)
        planner = SchedulePlanner(
            policy="lpm",
            tree_cache=cache,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=True,
            schedule_low_priority_values_first=False,
        )
        reqs = [_req(f"t{i}", False) for i in range(3)]
        for i, req in enumerate(reqs):
            req.priority = i

        order = planner.calc_priority(list(reqs), match_prefix=False)

        self.assertEqual(sorted(r.rid for r in order), sorted(r.rid for r in reqs))
        cache.match_prefix.assert_not_called()

        # The same planner matches its own waiting prompts when allowed to.
        planner.calc_priority(list(reqs))
        cache.match_prefix.assert_called()


class TestDecodeLocalPrefillMemory(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", disaggregation_mode="decode"), role="test"
        )

    def test_retraction_skips_host_backup_for_local_request(self):
        """A local request is prefilled again on this server; a host backup of
        its KV would be taken and never restored."""
        retirer = RequestRetirer(
            tree_cache=MagicMock(),
            beam_coordinator=MagicMock(),
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=MagicMock(),
            send_abort_output=MagicMock(),
            stream_output=MagicMock(),
        )
        for local, backed_up in ((True, False), (False, True)):
            with self.subTest(local=local):
                req = _req("req", local)
                with (
                    patch(
                        "sglang.srt.managers.scheduler_components.request_retirer.backup_kv_cache",
                        return_value=True,
                    ) as backup,
                    patch(
                        "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache"
                    ),
                ):
                    self.assertTrue(
                        retirer.retract(req, evict_for_req_count=0, offload_kv=True)
                    )
                self.assertEqual(backup.called, backed_up)

    def test_activation_reserve_covers_local_chunks(self):
        """The pre-capture activation reserve must cover a local prefill chunk,
        not just the decode batch (mirrors pre_capture_activation_reserve_mb_of)."""
        from sglang.srt.runtime_context import pre_capture_activation_reserve_mb

        reserves = {}
        for local_prefill in (False, True):
            reset_context()
            publish(
                ServerArgs(
                    model_path="dummy",
                    disaggregation_mode="decode",
                    disaggregation_decode_enable_local_prefill=local_prefill,
                    chunked_prefill_size=8192,
                    max_running_requests=16,
                ),
                role="test",
            )
            reserves[local_prefill] = pre_capture_activation_reserve_mb(gpu_mem=None)
        reset_context()
        # 8192-token chunks need (8192 - 2048) * 1.5 MB more than decode alone.
        self.assertEqual(reserves[True] - reserves[False], (8192 - 2048) * 1.5)

    def test_mega_packed_query_rows_cover_local_chunks(self):
        """DeepSeek-V4 Mega packs queries into a preallocated buffer; a local
        prefill chunk has chunk-size rows, far more than the decode batch."""
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            max_packed_query_rows,
        )
        from sglang.srt.model_executor.cuda_graph_config import (
            default_cuda_graph_config,
        )

        rows = {}
        for local_prefill in (False, True):
            reset_context()
            args = ServerArgs(
                model_path="dummy",
                disaggregation_mode="decode",
                disaggregation_decode_enable_local_prefill=local_prefill,
                chunked_prefill_size=8192,
                max_running_requests=16,
            )
            # The arg pipeline parses this before any backend reads it.
            args.cuda_graph_config = default_cuda_graph_config()
            publish(args, role="test")
            rows[local_prefill] = max_packed_query_rows(
                max_running_requests=16, rows_per_request=1
            )
        reset_context()
        self.assertLess(rows[False], 8192)
        self.assertGreaterEqual(rows[True], 8192)

    def test_cutlass_moe_tunes_for_local_prefill_chunks(self):
        """The cutlass MoE autotune range must cover a local prefill chunk, not
        just the decode call sizes."""
        from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
            _cutlass_moe_tune_max_num_tokens,
        )

        tuned = {}
        for local_prefill in (False, True):
            reset_context()
            publish(
                ServerArgs(
                    model_path="dummy",
                    disaggregation_mode="decode",
                    disaggregation_decode_enable_local_prefill=local_prefill,
                    chunked_prefill_size=4096,
                    max_running_requests=16,
                ),
                role="test",
            )
            tuned[local_prefill] = _cutlass_moe_tune_max_num_tokens(8)
        reset_context()
        self.assertEqual(tuned[False], 8)
        self.assertGreaterEqual(tuned[True], 4096)

    def test_prealloc_budget_charges_remaining_local_chunks(self):
        """Transferred requests admitted while a local prefill is mid-chunk must
        leave room for the chunks it has not computed yet."""
        from sglang.srt.mem_cache.decode_prealloc import DecodeLoad, DecodePreallocator

        load = DecodeLoad(
            active=1,
            prebuilt=0,
            running=[],
            retracted=[],
            credit=None,
            restore_tokens=0,
            single=0,
            backlog=(0, {}),
            local_chunk_tokens=400,
        )
        preallocator = DecodePreallocator(
            MagicMock(), MagicMock(), 0, bind_window_tails=False
        )
        pending, _ = preallocator._pending_reservations({}, load, clip=1)
        self.assertEqual(pending, 400)

    def test_load_counts_local_requests_as_pending_prefill(self):
        """Transferred requests already hold their KV; only the local request
        still needs tokens, and only its uncached part is prefill work."""
        local = SimpleNamespace(seqlen=300, num_matched_prefix_tokens=200)
        transferred = SimpleNamespace(seqlen=50)
        prealloc = SimpleNamespace(
            queue=SimpleNamespace(items=lambda: []),
            host_pool_blocked=False,
            transfer_queue=SimpleNamespace(num_host_staged_landed=0),
        )
        stats = MagicMock(
            gen_throughput=0.0,
            cache_hit_rate=0.0,
            utilization=0.0,
            num_grammar_queue_reqs=0,
            num_paused_reqs=0,
            num_retracted_reqs=0,
        )
        lists = {
            ListKind.PD_PREALLOC: [],
            ListKind.PD_RECEIVING: [],
            ListKind.PD_RETRACTED: [],
            ListKind.PD_PREBUILT: [transferred],
        }
        inquirer = SchedulerLoadInquirer(
            max_total_num_tokens=2000,
            get_max_running_requests=lambda: 8,
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    get_kv_token_stats=lambda: (1000, 0.5)
                )
            ),
            tp_worker=None,
            token_to_kv_pool_allocator=None,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            get_running_batch=lambda: SimpleNamespace(reqs=[]),
            get_waiting_queue=lambda: [local],
            waiting_queue_prefix_matched=lambda: True,
            get_recent_cache_hit_rate=lambda: 0.0,
            get_stats=lambda: stats,
            get_chunked_req=lambda: None,
            get_request_lists=lambda: lists,
            get_disagg_decode_prealloc_queue=lambda: prealloc,
            get_disagg_prefill_bootstrap_queue=lambda: None,
            get_spec_total_num_accept_tokens=lambda: 0,
            get_spec_total_num_forward_ct=lambda: 0,
            get_total_prefill_uncached_tokens=lambda: 0,
            get_total_prefill_busy_us=lambda: 0,
            get_decode_moment_totals=lambda: (0,),
            get_decode_local_prefill=lambda: True,
        )

        with get_parallel().override(dp_rank=0):
            snapshot = inquirer.get_loads()

        self.assertEqual(snapshot.num_waiting_reqs, 2)
        self.assertEqual(snapshot.num_total_tokens, 1300)
        self.assertEqual(snapshot.num_waiting_uncached_tokens, 100)


if __name__ == "__main__":
    unittest.main()
