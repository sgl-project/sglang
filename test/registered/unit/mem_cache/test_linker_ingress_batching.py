"""Unit tests for multimodal linker ingress batching, fill-id invalidation, and PP0 request prefetch."""

from __future__ import annotations

import copy
import time
import unittest
from array import array
from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenizedGenerateReqInput,
    ContinueGenerationReqInput,
    PauseGenerationReqInput,
    ShutdownReq,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_frame import RequestHeader
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.mem_cache.base_prefix_cache import MatchResult
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    DevicePoolEntry,
    DevicePoolGroup,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def _incoming(rid: str, tokens: int = 7, **kwargs) -> TokenizedGenerateReqInput:
    kwargs.setdefault("bootstrap_port", 1)
    kwargs.setdefault("bootstrap_room", 1)
    mm_inputs = kwargs.pop("mm_inputs", None)
    input_embeds = kwargs.pop("input_embeds", None)
    return TokenizedGenerateReqInput(
        rid=rid,
        input_text="prompt",
        input_ids=array("q", range(tokens)),
        mm_inputs=mm_inputs,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=1),
        input_embeds=input_embeds,
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        **kwargs,
    )


class _ScriptedRingReceiver(SchedulerRequestReceiver):
    """Real ``SchedulerRequestReceiver`` backed by scripted ``(reqs, clock_ns)`` frames."""

    def __init__(self, frames: list[tuple[list, int]]):
        self._frames = deque(frames)
        self.relayed_frames: list[tuple[list[str], int]] = []
        super().__init__(
            recv_from_tokenizer=SimpleNamespace(),
            recv_skipper=None,
            input_blocker=None,
            max_recv_per_poll=-1,
            get_last_batch=lambda: None,
            rust_server_mode=True,
        )
        self.use_multimodal_ipc = False
        self.batch_wire = None

    def _pull_raw_reqs(self):
        if not self._frames:
            return [], RequestHeader(clock_ns=999_000_000)
        reqs, clock_ns = self._frames.popleft()
        return list(reqs), RequestHeader(clock_ns=clock_ns)

    def send_pp_reqs(self, reqs):
        assert self.last_header is not None
        labels = []
        for req in reqs:
            if isinstance(req, TokenizedGenerateReqInput):
                labels.append(req.rid)
            else:
                labels.append(type(req).__name__)
        self.relayed_frames.append((labels, self.last_header.clock_ns))
        return []


class _HarnessMooncakeDirectLinker(MooncakeDirectLinker):
    def __init__(
        self,
        *,
        pools: dict,
        pool_group: DevicePoolGroup | None = None,
        storage=None,
        pp_rank: int = 0,
        pp_stage_suffixes: list[dict] | None = None,
    ):
        self.pool_group = pool_group
        self.pools = pools
        self.storage = storage
        self.stats = {"lookup": 0}
        self.load_mode = "layer_wise"
        self.prefetch_async_lookup = False
        self.uniform_attn_keys = True
        self.pp_rank = pp_rank
        self.pp_stage_suffixes = pp_stage_suffixes


class _FakeReqList(list):
    def _enter(self, reqs):
        self.extend(reqs)

    def _leave(self, reqs):
        drop = {id(r) for r in reqs}
        self[:] = [r for r in self if id(r) not in drop]

    def abort(self, recv_req: AbortReq):
        self[:] = [r for r in self if not recv_req.matches(r.rid)]


class _HarnessScheduler(Scheduler):
    @property
    def disaggregation_mode(self):
        return self._disaggregation_mode

    @disaggregation_mode.setter
    def disaggregation_mode(self, value):
        self._disaggregation_mode = value

    @property
    def chunked_req(self):
        return self._chunked_req

    @chunked_req.setter
    def chunked_req(self, value):
        self._chunked_req = value

    def __init__(self, *, tree_cache, enqueue_fn, grammar_fn, dispatch_fn):
        self._linker_ingress_pending = None
        self._pp_prefetched_frames = deque()
        self._chunked_req = None
        self.chunked_reqs = _FakeReqList()
        self.prefill_launched_reqs = _FakeReqList()
        self.running_reqs = _FakeReqList()
        self.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
        self.last_batch = None
        self.inflight_steps = deque()
        self.enable_continuous_input_polling = False
        self.pause_state = PauseState()
        self.gracefully_exit = False
        self.kv_release_gate = None
        self.mm_feature_receive_budget = None
        self.tree_cache = tree_cache
        self._disaggregation_mode = DisaggregationMode.PREFILL
        self.transfer_backend = TransferBackend.FAKE
        self.enable_unified_cache_external_linker = True
        self.enable_hierarchical_cache = False
        self.enable_hicache_storage = False
        self.enable_lmcache = False
        self.enable_session_radix_cache = False
        self.metrics_reporter = SimpleNamespace(
            enable_metrics=False,
            record_scheduler_active=lambda _ns: None,
            record_scheduler_idle=lambda: None,
        )
        self.metrics_collector = None
        self.model_config = SimpleNamespace(
            vocab_size=1000,
            token_id_vocab_size=1000,
            hf_eos_token_id=999,
            think_end_ids=[],
            num_key_value_heads=1,
            num_hidden_layers=4,
            context_len=2048,
            hf_config=SimpleNamespace(architectures=[]),
            hf_text_config=SimpleNamespace(),
        )
        self.server_args = SimpleNamespace(sampling_mask_max_tokens=1024)
        self.dp_tp_cpu_group = None
        self.dp_tp_group = SimpleNamespace(
            world_size=1, first_rank=0, is_first_rank=True
        )
        self.tp_group = SimpleNamespace(world_size=1, cpu_group=None)
        self.attn_tp_group = SimpleNamespace(world_size=1, cpu_group=None)
        self.pp_group = SimpleNamespace(
            is_first_rank=True, is_last_rank=False, world_size=2, cpu_group=None
        )
        self.world_group = SimpleNamespace(cpu_group=None)
        self.attn_cp_group = SimpleNamespace(world_size=1, cpu_group=None)
        self.token_to_kv_pool_allocator = SimpleNamespace(window_pool_names=lambda: ())
        self.sliding_window_size = None
        self.truncation_align_size = None
        self.chunked_prefill_size = None
        self._embedding_preserve_last_token_id = None
        self.mm_prefix_page_size = 0
        self.processed_tokens_counter = 0
        self.tokenizer = None
        self.dllm_config = None
        self.uocr_runtime = None
        self.hisparse_coordinator = None
        self.deferred_responses = None
        self.decode_offload_manager = None
        self.disagg_decode_prealloc_queue = None
        self.disagg_decode_transfer_queue = None
        self.spec_algorithm = SpeculativeAlgorithm.NONE
        self.enable_overlap = True
        self._maybe_namespace_elastic_radix_cache = lambda req: None
        self._record_kv_event_lora_name = lambda req, lora_name: None
        self.validate_dllm_request = lambda req: None
        self._validate_bidir_prompt_cut = lambda req: None
        self._maybe_compute_mrope_positions = lambda req: None
        self.init_req_max_new_tokens = lambda req: None
        self.max_req_input_len = 128
        self.max_queued_requests = None
        self.kv_checksum_computer = None
        self.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(sampling_observer=None)
        )
        self.pad_input_ids_func = None
        self._mm_processor = None
        self.mm_receiver = None
        self.session_controller = MagicMock()
        self.session_controller.__contains__.return_value = False
        self.flush_wrapper = MagicMock()
        self.flush_wrapper.prepare_pp_probe.return_value = False
        self.checkpoint_manager = MagicMock()
        self.checkpoint_manager.pp_step.return_value = None
        self.invariant_checker = MagicMock()
        self.request_retirer = MagicMock()
        self.beam_coordinator = MagicMock()
        self.external_corpus_manager = None
        self.scheduler_stage_metrics = None
        self.rust_server = None
        self.waiting_queue = _FakeReqList()
        self.grammar_manager = SimpleNamespace(
            process_req_with_grammar=grammar_fn,
            grammar_queue=_FakeReqList(),
            _resolved_futures={},
            pp_sync_send_window=None,
        )
        self._set_or_validate_priority = lambda req: True
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_manager=Mock(),
            queue=_FakeReqList(),
            room_waiters=_FakeReqList(),
            add=enqueue_fn,
            pp_poll_send_window=None,
            readiness_pacer=None,
            move_bootstrapped=lambda _waiting: None,
        )
        self.disagg_prefill_transfer_queue = _FakeReqList()
        self.release_prefill_sender = Mock()
        self._request_dispatcher = dispatch_fn
        self.output_streamer = Mock()
        self.return_health_check_ipcs = []
        self.device = "cpu"
        self.device_module = SimpleNamespace(
            synchronize=lambda: None,
            Event=lambda: SimpleNamespace(
                record=lambda *a, **k: None,
                synchronize=lambda: None,
                query=lambda: True,
            ),
            stream=lambda _s: nullcontext(),
        )
        self.pp_comm_stream = None
        self.pp_comm_stream_ctx = nullcontext()
        self.schedule_stream = None
        self.forward_stream = SimpleNamespace(
            wait_stream=lambda _s: None,
            wait_event=lambda _e: None,
        )
        self.copy_stream = None
        self.disagg_metadata_buffers = None
        self._pp_stage_capacity_initialized = True
        self._pp_checked_allocator = None
        self._pp_capacity_digest = None
        self._pp_reqs_awaiting_verdict = ()
        self._pp_copy_engine_proxy_staged = None
        self._pp_pd_local_result_on = False
        self.enable_staging = False
        self.forward_ct = 0
        self.init_pp_loop_state()


class _PPLoopHarnessScheduler(_HarnessScheduler):
    """Drives the real PP event loops on CPU to verify prefetch + header pairing."""

    def __init__(self, *, tree_cache, frames: list[tuple[list, int]]):
        self.admitted_with_clock: list[tuple[str, int]] = []
        self.scheduled_with_clock: list[tuple[str, int]] = []
        self._ready_to_launch: deque[str] = deque()
        super().__init__(
            tree_cache=tree_cache,
            enqueue_fn=self._on_enqueue,
            grammar_fn=lambda _req: False,
            dispatch_fn=self._on_dispatch,
        )
        self.enable_unified_cache_external_linker = False
        self.request_receiver = _ScriptedRingReceiver(frames)
        self.dp_attn_adapter = SimpleNamespace(
            shutdown_vote_pending=lambda: False,
            maybe_prepare_mlp_sync_batch=lambda batch: batch,
        )
        self.disagg_decode_prealloc_queue = SimpleNamespace(
            queue=_FakeReqList(),
            add=lambda req, is_retracted=False: self._on_enqueue(req),
            request_lists=lambda: {},
        )
        self.disagg_decode_transfer_queue = SimpleNamespace(
            queue=_FakeReqList(),
            request_lists=lambda: {},
        )

    def _add_request_to_queue(self, req: Req, is_retracted: bool = False):
        self._on_enqueue(req)

    def _on_enqueue(self, req, _heads=None):
        assert self.request_receiver.last_header is not None
        self.admitted_with_clock.append(
            (req.rid, self.request_receiver.last_header.clock_ns)
        )
        self._ready_to_launch.append(req.rid)

    def _on_dispatch(self, req):
        if isinstance(req, TokenizedGenerateReqInput):
            return self.handle_generate_request(req)
        if isinstance(req, ShutdownReq):
            return self.handle_shutdown(req)
        if isinstance(req, PauseGenerationReqInput):
            return self.pause_generation(req)
        if isinstance(req, ContinueGenerationReqInput):
            self.pause_state.resume()
            return None
        if isinstance(req, AbortReq):
            return self.abort_request(req)
        return None

    def increment_scheduler_iterations(self):
        self.forward_ct += 1

    def _make_fake_batch(self) -> ScheduleBatch | None:
        if not self._ready_to_launch:
            return None
        rid = self._ready_to_launch.popleft()
        assert self.request_receiver.last_header is not None
        self.scheduled_with_clock.append(
            (rid, self.request_receiver.last_header.clock_ns)
        )
        fake_req = Req(
            rid,
            "prompt",
            array("q", [1, 2, 3]),
            SamplingParams(max_new_tokens=1),
            vocab_size=1000,
        )
        return ScheduleBatch(
            reqs=[fake_req],
            batch_is_full=False,
            forward_mode=SimpleNamespace(is_prebuilt=lambda: False),
        )

    def get_next_batch_to_run(self, running_batch, last_batch):
        return SimpleNamespace(
            running_batch=running_batch,
            batch_to_run=self._make_fake_batch(),
        )

    def get_new_batch_prefill(self, running_batch):
        return SimpleNamespace(
            running_batch=running_batch,
            batch_to_run=self._make_fake_batch(),
        )

    def get_next_disagg_decode_batch_to_run(self, running_batch):
        return SimpleNamespace(
            running_batch=running_batch,
            batch_to_run=self._make_fake_batch(),
        )

    def _pp_recv_proxy_tensors(self):
        return None

    def _pp_should_exchange_outputs_before_forward(self, _cur_batch):
        return False

    def _pp_launch_batch(self, mb_id, cur_batch, *args):
        return SimpleNamespace(logits_output=None), SimpleNamespace(
            synchronize=lambda: None
        )

    def _pp_commit_send_output_work_and_preprocess_output_tensors(
        self, next_first_rank_mb_id, next_mb_id
    ):
        d2h = (
            SimpleNamespace(synchronize=lambda: None)
            if self.mbs[next_mb_id] is not None
            else None
        )
        return None, SimpleNamespace(), d2h

    def _pp_process_batch_result(self, process_target, next_batch_result):
        for idx, mb in enumerate(self.mbs):
            if mb is process_target:
                self.mbs[idx] = None

    def _pp_send_proxy_to_next_stage(self, _result):
        return None

    def _apply_war_barrier(self):
        return None

    def process_pending_chunked_abort(self):
        return None

    def process_bootstrapped_queue(self):
        return None

    def process_prefill_chunk(self, **kwargs):
        return None

    def _process_hicache_events(self):
        return None

    def signal_prefill_start_decode_readiness(self, _batch):
        return None

    def process_disagg_prefill_transfer_queue(self):
        return None

    def _flush_staging_scatters(self):
        return None

    def _pp_pd_get_retract_ids(self, _mb_id):
        return None

    def _pp_pd_get_prealloc_ids(self):
        return None

    def _pp_pd_get_decode_transferred_ids(self):
        return None

    def _pp_send_pyobj_to_next_stage(self, data, async_send=False, tag=0):
        return []

    def _pp_recv_pyobj_from_prev_stage(self, tag=0):
        return []

    def on_idle(self):
        return None


class TestLinkerIngressBatching(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        override = get_context().override_server_args(
            disaggregation_mode="prefill", skip_tokenizer_init=True
        )
        override.install()
        self.addCleanup(override.restore)
        enter_scope(
            self,
            get_parallel().override(
                tp_rank=0, attn_tp_rank=0, attn_cp_rank=0, pp_rank=0, pp_size=2
            ),
        )

        self.events = []
        self.reductions = []
        self.queued = []
        self.local_hits = {}

        entries = [
            DevicePoolEntry(
                name=name,
                indices_from_pool=PoolName.KV,
                device_pool=None,
                components=[[torch.zeros(64, 2)]],
                layer_mapping={0: 0},
                page_size=2,
                rows_are_pages=True,
            )
            for name in (PoolName.KV, PoolName.INDEXER)
        ]
        group = DevicePoolGroup(entries, 1, 2)
        storage = SimpleNamespace(
            _get_hybrid_page_component_keys=lambda page_keys, transfer, suffix: (
                [f"{k}:{transfer.name}:{suffix}" for k in page_keys],
                1,
            ),
            _tag_keys=lambda keys: list(keys),
            _batch_exist=Mock(side_effect=self._exists),
        )
        backend = _HarnessMooncakeDirectLinker(
            pool_group=group,
            pools=group.entry_map,
            storage=storage,
            pp_rank=0,
            pp_stage_suffixes=[
                {name: f"msa2_l{stage}-{stage + 1}_page2" for name in group.entry_map}
                for stage in (0, 1)
            ],
        )

        component = SimpleNamespace(
            component_type=ComponentType.FULL,
            build_external_linker_transfer=lambda phase, node, keys: PoolTransfer(
                PoolName.KV, keys=list(keys)
            ),
        )
        cache = SimpleNamespace(
            window_slots=lambda: (),
            tree_components=(ComponentType.FULL,),
            components={ComponentType.FULL: component},
            _components_tuple=(component,),
            tree_core=SimpleNamespace(
                is_eagle=False, enable_external_cache_linker=False
            ),
            page_size=2,
            pp_size=2,
            pp_rank=0,
            disable=False,
            write_through_threshold=256,
            metrics_collector=None,
            cache_controller=None,
            attn_cp_group=None,
            attn_tp_group=None,
            token_to_kv_pool_allocator=SimpleNamespace(window_pool_names=lambda: ()),
            supports_media_prefix=False,
            enable_evicted_prefix_tracking=False,
            ghost_index=None,
            window_reprefill_tail_tokens=lambda req=None: 0,
            swa_reprefill_tail_tokens=lambda: 0,
            supports_mamba=lambda: False,
            uses_bigram_key=lambda: False,
            record_session_demand=lambda req: None,
            _all_reduce_attn_groups=self._reduce,
        )
        wrapper = UnifiedCacheLinkerWrapper(cache, backend)
        cache.linker = wrapper
        wrapper._tail_hashes = lambda key, result, start: [
            f"p{i}" for i in range(start // 2, len(key) // 2)
        ]
        cache.match_prefix = self._match_prefix
        self.cache, self.wrapper, self.backend = cache, wrapper, backend

        self.scheduler = _HarnessScheduler(
            tree_cache=cache,
            enqueue_fn=self._enqueue,
            grammar_fn=self._grammar,
            dispatch_fn=self._dispatch,
        )

    def _exists(self, keys):
        self.events.append(("rpc", len(keys)))
        return [1] * len(keys)

    def _reduce(self, mask, op):
        self.reductions.append(mask.clone())

    def _match_prefix(self, params):
        self.events.append(("match", params.req.rid))
        length = self.local_hits.get(params.req.rid, 0)
        result = MatchResult(length, 0, 0, 0)
        return self.wrapper.match(params.key, params.req, result)

    def _grammar(self, req):
        self.events.append(("grammar", req.rid))
        if req.sampling_params.regex:
            self.scheduler.grammar_manager.grammar_queue.append(req)
            return True
        return False

    def _enqueue(self, req, heads):
        self.events.append(("enqueue", req.rid))
        self.queued.append(req)
        self.scheduler.disagg_prefill_bootstrap_queue.queue.append(req)

    def _dispatch(self, req):
        if isinstance(req, TokenizedGenerateReqInput):
            return self.scheduler.handle_generate_request(req)
        if isinstance(req, BatchTokenizedGenerateReqInput):
            return self.scheduler.handle_batch_generate_request(req)
        if isinstance(req, TokenizedEmbeddingReqInput):
            return self.scheduler.handle_embedding_request(req)
        if isinstance(req, AbortReq):
            return self.scheduler.abort_request(req)
        if isinstance(req, PauseGenerationReqInput):
            return self.scheduler.pause_generation(req)
        if isinstance(req, ContinueGenerationReqInput):
            self.scheduler.pause_state.resume()
            return None
        if type(req).__name__ == "EPDPullStatusReq":
            self.events.append(("epd_pull_status", tuple(req.ready_rids)))
            return self.scheduler.handle_epd_pull_status(req)
        self.events.append(("control", type(req).__name__))
        return None

    def test_can_batch_linker_ingress_allows_multimodal_and_blocks_embed_barriers(
        self,
    ):
        self.scheduler.pad_input_ids_func = lambda ids, mm: array(
            "q",
            list(ids[:2]) + [1000099] * 7 + list(ids[3:])
            if mm.mm_items[0].feature is not None
            else list(ids),
        )
        mm_prepadded = MultimodalInputs(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    pad_value=1000042,
                    offsets=[(2, 5)],
                )
            ],
            padded_input_ids=[0, 1] + [1000042] * 4 + [6, 7, 8],
        )
        mm_local = MultimodalInputs(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    pad_value=1000099,
                    feature=torch.ones((7, 4)),
                )
            ]
        )

        self.scheduler._linker_ingress_pending = []
        can_batch = self.scheduler._can_batch_linker_ingress_request
        self.assertTrue(can_batch(_incoming("txt-check", tokens=7)))
        self.assertTrue(
            can_batch(_incoming("mm-pad-check", tokens=9, mm_inputs=mm_prepadded))
        )
        self.assertTrue(
            can_batch(_incoming("mm-loc-check", tokens=5, mm_inputs=mm_local))
        )
        self.assertFalse(can_batch(_incoming("emb-check", input_embeds=[[0.1, 0.2]])))
        override_req = _incoming("pos-check")
        override_req.positional_embed_overrides = SimpleNamespace(
            reconstruct=lambda gpu_id: None
        )
        self.assertFalse(can_batch(override_req))
        self.scheduler._linker_ingress_pending = None

        inputs = [
            _incoming("txt", tokens=7),
            _incoming("mm-prepadded", tokens=9, mm_inputs=mm_prepadded),
            _incoming("mm-local", tokens=5, mm_inputs=mm_local),
        ]
        self.scheduler.process_input_requests(inputs)
        self.backend.storage._batch_exist.assert_called_once()
        self.assertEqual([r.external_cache_hit_length for r in inputs], [6, 8, 10])
        self.assertEqual([r.external_cache_store_start for r in inputs], [0, 0, 0])
        self.assertEqual([r.host_hit_length for r in self.queued], [6, 8, 10])
        self.assertEqual([len(m) for m in self.reductions], [15])
        self.assertEqual(len(self.queued[2].origin_input_ids), 11)

        # An input_embeds barrier flushes prior pending requests before scalar enqueue.
        self.events.clear()
        self.queued.clear()
        self.backend.storage._batch_exist.reset_mock()
        emb_barrier = _incoming("emb-barrier", input_embeds=[[0.1, 0.2], [0.3, 0.4]])
        self.scheduler.process_input_requests(
            [
                _incoming("pre-emb", tokens=7),
                emb_barrier,
                _incoming("post-emb", tokens=5),
            ]
        )
        self.assertEqual(
            [r.rid for r in self.queued], ["pre-emb", "emb-barrier", "post-emb"]
        )
        self.assertEqual(self.backend.storage._batch_exist.call_count, 2)

        # PP1 replays PP0's published boundaries without probing external storage.
        self.backend.storage._batch_exist.reset_mock()
        cache_pp1 = copy.copy(self.cache)
        backend_pp1 = _HarnessMooncakeDirectLinker(pools=self.backend.pools, pp_rank=1)
        cache_pp1.pp_rank = 1
        wrapper_pp1 = UnifiedCacheLinkerWrapper(cache_pp1, backend_pp1)
        wrapper_pp1._tail_hashes = self.wrapper._tail_hashes
        cache_pp1.linker = wrapper_pp1
        zero_match = MatchResult(0, 0, 0, 0)
        cache_pp1.match_prefix = lambda p: wrapper_pp1.match(p.key, p.req, zero_match)

        queued_pp1 = []
        sched_pp1 = _HarnessScheduler(
            tree_cache=cache_pp1,
            enqueue_fn=lambda req, _heads: queued_pp1.append(req),
            grammar_fn=self._grammar,
            dispatch_fn=self._dispatch,
        )
        sched_pp1.pad_input_ids_func = self.scheduler.pad_input_ids_func
        with get_parallel().override(
            tp_rank=0, attn_tp_rank=0, attn_cp_rank=0, pp_rank=1, pp_size=2
        ):
            for inp in inputs:
                sched_pp1.handle_generate_request(copy.copy(inp))

        self.backend.storage._batch_exist.assert_not_called()
        self.assertEqual([r.host_hit_length for r in queued_pp1], [6, 8, 10])

    def test_flush_linker_ingress_batch_exception_cleans_up_only_unadmitted_tail(self):
        # 1) Post-expansion length rejection flushes prior pending requests in arrival
        #    order and releases the rejected request's multimodal features on abort.
        self.scheduler.max_req_input_len = 16
        self.scheduler.pad_input_ids_func = lambda ids, _mm: array(
            "q", list(ids[:1]) + [1000088] * 18 + list(ids[2:])
        )
        bad_mm_inputs = MultimodalInputs(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    pad_value=1000088,
                    feature=torch.ones((18, 4)),
                )
            ]
        )
        bad_mm = _incoming("bad-mm", tokens=5, mm_inputs=bad_mm_inputs)
        self.scheduler.process_input_requests(
            [_incoming("before", tokens=7), bad_mm, _incoming("after", tokens=5)]
        )
        self.assertEqual([r.rid for r in self.queued], ["before", "bad-mm", "after"])
        self.assertIsInstance(self.queued[1].to_finish, FINISH_ABORT)
        self.assertIsNone(bad_mm_inputs.mm_items[0].feature)
        self.assertLess(
            self.events.index(("enqueue", "before")),
            self.events.index(("enqueue", "bad-mm")),
        )
        self.assertEqual(self.backend.storage._batch_exist.call_count, 2)

        # 2) Mid-flush enqueue exception leaves already-enqueued pending[:enqueued]
        #    (mm-0) untouched and releases ONLY unadmitted pending[enqueued:] (mm-1, mm-2).
        self.queued.clear()
        self.scheduler.disagg_prefill_bootstrap_queue.queue.clear()
        self.scheduler.max_req_input_len = 1024
        self.scheduler.pad_input_ids_func = lambda ids, _mm: array("q", ids)

        mm_list = [
            MultimodalInputs(
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        pad_value=1000070 + i,
                        offsets=[(1, 2)],
                        feature=torch.ones((2, 4)),
                    )
                ],
                padded_input_ids=[0, 1000070 + i, 1000070 + i, 3, 4],
            )
            for i in range(3)
        ]

        orig_finish = self.scheduler._finish_generate_request
        admitted_reqs: list[Req] = []
        orig_create = self.scheduler._create_generation_req

        def capture_req(*args, **kwargs):
            req = orig_create(*args, **kwargs)
            admitted_reqs.append(req)
            return req

        def fail_on_second(req):
            if req.rid == "mm-1":
                raise RuntimeError("enqueue-boom")
            return orig_finish(req)

        with (
            patch.object(
                self.scheduler, "_create_generation_req", side_effect=capture_req
            ),
            patch.object(
                self.scheduler, "_finish_generate_request", side_effect=fail_on_second
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "enqueue-boom"):
                self.scheduler.process_input_requests(
                    [
                        _incoming(f"mm-{i}", tokens=5, mm_inputs=mm_list[i])
                        for i in range(3)
                    ]
                )

        self.assertEqual([r.rid for r in self.queued], ["mm-0"])
        self.assertIsNotNone(self.queued[0].multimodal_inputs)
        self.assertIsNotNone(mm_list[0].mm_items[0].feature)
        self.assertIn("mm-0", self.wrapper.hit_markers)

        self.assertEqual([r.rid for r in admitted_reqs], ["mm-0", "mm-1", "mm-2"])
        for tail_idx, tail_rid in ((1, "mm-1"), (2, "mm-2")):
            self.assertIsNone(mm_list[tail_idx].mm_items[0].feature)
            self.assertIsNone(admitted_reqs[tail_idx].multimodal_inputs)
            self.assertNotIn(tail_rid, self.wrapper.hit_markers)

    def test_mm_token_expansion_invalidates_stale_full_untruncated_fill_ids(self):
        # 1) _try_apply_padded_mm_input_ids invalidates pre-populated fill_ids even
        #    when token count stays identical (content-hashed pad token replacement).
        recv_req = _incoming("padded-same-len", tokens=5)
        req = Req(
            "padded-same-len",
            "prompt",
            array("q", recv_req.input_ids),
            SamplingParams(max_new_tokens=1),
            vocab_size=1000,
        )
        req.refresh_fill_ids()
        self.assertEqual(list(req.full_untruncated_fill_ids), [0, 1, 2, 3, 4])

        mm_padded = MultimodalInputs(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    pad_value=1000555,
                    offsets=[(1, 2)],
                )
            ],
            padded_input_ids=[0, 1000555, 1000555, 3, 4],
        )
        applied = Scheduler._try_apply_padded_mm_input_ids(recv_req, req, mm_padded)
        self.assertTrue(applied)
        self.assertEqual(list(req.full_untruncated_fill_ids), [])
        req.refresh_fill_ids()
        self.assertEqual(
            list(req.full_untruncated_fill_ids), [0, 1000555, 1000555, 3, 4]
        )

        # 2) _handle_generate_request with pad_input_ids_func invalidates fill_ids
        #    that were populated before multimodal token expansion.
        self.scheduler.pad_input_ids_func = lambda ids, _mm: array(
            "q", [ids[0], 1000777, 1000777, 1000777, *ids[2:]]
        )
        orig_create = self.scheduler._create_generation_req

        def create_with_cached_fill_ids(*args, **kwargs):
            created = orig_create(*args, **kwargs)
            created.refresh_fill_ids()
            return created

        mm_expand = MultimodalInputs(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    pad_value=1000777,
                    feature=torch.ones((3, 4)),
                )
            ]
        )
        self.queued.clear()
        with patch.object(
            self.scheduler,
            "_create_generation_req",
            side_effect=create_with_cached_fill_ids,
        ):
            self.scheduler.process_input_requests(
                [_incoming("gen-expand", tokens=4, mm_inputs=mm_expand)]
            )
        gen_req = self.queued[-1]
        gen_req.refresh_fill_ids()
        self.assertEqual(
            list(gen_req.full_untruncated_fill_ids),
            [0, 1000777, 1000777, 1000777, 2, 3],
        )

        # 3) _handle_embedding_request with pad_input_ids_func also invalidates
        #    stale fill_ids after multimodal token expansion.
        emb_queued: list[Req] = []
        self.scheduler._add_request_to_queue = lambda r: emb_queued.append(r)
        emb_mm = MultimodalInputs(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    pad_value=1000777,
                    feature=torch.ones((3, 4)),
                )
            ]
        )
        emb_in = TokenizedEmbeddingReqInput(
            rid="emb-expand",
            input_text="emb",
            input_ids=array("q", [0, 1, 2, 3]),
            mm_inputs=emb_mm,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
        )
        orig_req_init = Req.__init__

        def init_with_prefilled_ids(req_self, *a, **kw):
            orig_req_init(req_self, *a, **kw)
            req_self.refresh_fill_ids()

        with patch.object(Req, "__init__", init_with_prefilled_ids):
            self.scheduler.handle_embedding_request(emb_in)
        self.assertEqual(len(emb_queued), 1)
        emb_queued[0].refresh_fill_ids()
        self.assertEqual(
            list(emb_queued[0].full_untruncated_fill_ids),
            [0, 1000777, 1000777, 1000777, 2, 3],
        )

    def test_pp0_prefetch_preserves_atomic_request_header_pairing_across_all_three_pp_loops(
        self,
    ):
        for loop_name in (
            "event_loop_pp",
            "event_loop_pp_disagg_prefill",
            "event_loop_pp_disagg_decode",
        ):
            with self.subTest(loop_name=loop_name):
                frames = [
                    ([_incoming("r0", tokens=4)], 110_000_000),
                    ([_incoming("r1", tokens=4)], 220_000_000),
                    ([_incoming("r2", tokens=4)], 330_000_000),
                    ([ShutdownReq()], 440_000_000),
                ]
                harness = _PPLoopHarnessScheduler(
                    tree_cache=self.cache,
                    frames=frames,
                )
                if loop_name == "event_loop_pp_disagg_prefill":
                    harness.disaggregation_mode = DisaggregationMode.PREFILL
                    with patch(
                        "torch.distributed.all_gather_object",
                        side_effect=lambda out, val, group=None: out.__setitem__(
                            slice(None), [val] * len(out)
                        ),
                    ):
                        harness.event_loop_pp_disagg_prefill()
                elif loop_name == "event_loop_pp_disagg_decode":
                    harness.disaggregation_mode = DisaggregationMode.DECODE
                    harness.event_loop_pp_disagg_decode()
                else:
                    harness.disaggregation_mode = DisaggregationMode.NULL
                    harness.event_loop_pp()

                # Exactly-once admission in FIFO order, each paired with its own header.
                self.assertEqual(
                    harness.admitted_with_clock,
                    [
                        ("r0", 110_000_000),
                        ("r1", 220_000_000),
                        ("r2", 330_000_000),
                    ],
                )
                # Batch scheduling in iteration k sees header_k, never header_{k+1}.
                self.assertEqual(
                    harness.scheduled_with_clock,
                    [
                        ("r0", 110_000_000),
                        ("r1", 220_000_000),
                        ("r2", 330_000_000),
                    ],
                )
                # send_pp_reqs relays each batch paired with its own RequestHeader,
                # even when _prefetch_pp0_requests() ran before send_pp_reqs().
                nonempty_relays = [
                    (labels, clk)
                    for labels, clk in harness.request_receiver.relayed_frames
                    if labels
                ]
                self.assertEqual(
                    nonempty_relays,
                    [
                        (["r0"], 110_000_000),
                        (["r1"], 220_000_000),
                        (["r2"], 330_000_000),
                        (["ShutdownReq"], 440_000_000),
                    ],
                )
                self.assertFalse(harness._has_pp_prefetched_requests())

    def test_pp0_prefetch_empty_vs_nonempty_idle_pause_drain_abort_and_timeout_lifecycle(
        self,
    ):
        mm_req1 = MultimodalInputs(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    pad_value=1000301,
                    feature=torch.ones((2, 4)),
                )
            ],
            padded_input_ids=[0, 1000301, 1000301, 3],
        )
        mm_req10 = MultimodalInputs(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    pad_value=1000310,
                    feature=torch.ones((2, 4)),
                )
            ],
            padded_input_ids=[0, 1000310, 1000310, 3],
        )
        receiver = _ScriptedRingReceiver(
            [
                ([], 101_000_000),
                ([_incoming("poll-a", tokens=4)], 202_000_000),
                ([_incoming("poll-b", tokens=4)], 303_000_000),
                (
                    [
                        _incoming("pre-pause", tokens=4),
                        PauseGenerationReqInput(mode="in_place"),
                        _incoming("post-pause", tokens=4),
                    ],
                    404_000_000,
                ),
                (
                    [
                        _incoming("req-1", tokens=4, mm_inputs=mm_req1),
                        _incoming("req-10", tokens=4, mm_inputs=mm_req10),
                    ],
                    505_000_000,
                ),
                ([], 606_000_000),
                ([], 707_000_000),
            ]
        )
        self.scheduler.enable_unified_cache_external_linker = False
        self.scheduler.request_receiver = receiver
        receiver.last_header = RequestHeader(clock_ns=55_000_000)

        # 1) Empty prefetch poll preserves in-flight last_header, buffers nothing,
        #    and leaves is_fully_idle() True.
        self.assertTrue(self.scheduler.is_fully_idle())
        self.scheduler._prefetch_pp0_requests()
        self.assertEqual(receiver.last_header.clock_ns, 55_000_000)
        self.assertFalse(self.scheduler._has_pp_prefetched_requests())
        self.assertTrue(self.scheduler.is_fully_idle())

        # 2) Consecutive nonempty prefetches preserve in-flight last_header, mark
        #    is_fully_idle() and _pp_should_exit() False, and drain FIFO with
        #    atomic header installation.
        self.scheduler._prefetch_pp0_requests()
        self.scheduler._prefetch_pp0_requests()
        self.assertEqual(receiver.last_header.clock_ns, 55_000_000)
        self.assertFalse(self.scheduler.is_fully_idle())
        self.assertFalse(self.scheduler.is_fully_idle(for_health_check=True))
        self.assertFalse(self.scheduler.is_fully_idle(ignore_waiting=True))
        self.scheduler.gracefully_exit = True
        self.assertFalse(self.scheduler._pp_should_exit())
        self.scheduler.gracefully_exit = False

        ingested_a = self.scheduler.ingest_requests()
        self.assertEqual([r.rid for r in ingested_a], ["poll-a"])
        self.assertEqual(receiver.last_header.clock_ns, 202_000_000)
        self.assertTrue(self.scheduler._has_pp_prefetched_requests())

        ingested_b = self.scheduler.ingest_requests()
        self.assertEqual([r.rid for r in ingested_b], ["poll-b"])
        self.assertEqual(receiver.last_header.clock_ns, 303_000_000)
        self.assertFalse(self.scheduler._has_pp_prefetched_requests())
        self.scheduler.disagg_prefill_bootstrap_queue.queue.clear()
        self.assertTrue(self.scheduler.is_fully_idle())
        self.scheduler.gracefully_exit = True
        self.assertTrue(self.scheduler._pp_should_exit())
        self.scheduler.gracefully_exit = False

        # 3) Pause lifecycle: stop_at_pause holds suffix behind PauseGenerationReqInput
        #    and suppresses further prefetches while inputs are held or engine is paused.
        self.queued.clear()
        self.scheduler._prefetch_pp0_requests()
        self.assertTrue(self.scheduler._has_pp_prefetched_requests())
        relayed_with_pause = self.scheduler.ingest_requests(stop_at_pause=True)
        self.assertEqual(len(relayed_with_pause), 3)
        self.assertEqual(receiver.last_header.clock_ns, 404_000_000)
        self.assertEqual([r.rid for r in self.queued], ["pre-pause"])
        self.assertTrue(self.scheduler.pause_state.holds_inputs())

        # While pause_state holds inputs, _prefetch_pp0_requests() is a no-op.
        frames_remaining_before = len(receiver._frames)
        self.scheduler._prefetch_pp0_requests()
        self.assertEqual(len(receiver._frames), frames_remaining_before)

        # Drain the held pause at scheduling boundary; while paused, prefetch also skips.
        self.scheduler.process_input_requests(
            self.scheduler.pause_state.take_inputs([], stop_at_pause=False)
        )
        self.assertTrue(self.scheduler.pause_state.paused)
        self.assertEqual([r.rid for r in self.queued], ["pre-pause", "post-pause"])
        self.scheduler._prefetch_pp0_requests()
        self.assertEqual(len(receiver._frames), frames_remaining_before)
        self.scheduler.pause_state.resume()
        self.scheduler.disagg_prefill_bootstrap_queue.queue.clear()

        # 4) Abort lifecycle on buffered prefetched requests: exact_match aborts and
        #    releases MM features only for req-1, keeping prefix-sibling req-10 intact.
        self.queued.clear()
        self.scheduler.request_retirer.reset_mock()
        self.scheduler._prefetch_pp0_requests()
        self.assertFalse(self.scheduler.is_fully_idle())

        self.scheduler.abort_request(AbortReq(rid="req-1", exact_match=True))
        self.assertIsNone(mm_req1.mm_items[0].feature)
        self.assertIsNotNone(mm_req10.mm_items[0].feature)
        self.scheduler.request_retirer.abort.assert_called_once()
        self.assertEqual(
            self.scheduler.request_retirer.abort.call_args.args[0].rid, "req-1"
        )
        self.assertFalse(self.scheduler.is_fully_idle())

        # Aborting the remaining prefetched request drains the queue to idle immediately.
        self.scheduler.abort_request(AbortReq(rid="req-10", exact_match=True))
        self.assertIsNone(mm_req10.mm_items[0].feature)
        self.assertFalse(self.scheduler._has_pp_prefetched_requests())
        self.assertTrue(self.scheduler.is_fully_idle())

        # 5) Waiting-timeout abort deduplication across consecutive prefetches.
        timed_out_req = Req(
            "timed-out-rid",
            "prompt",
            array("q", [1, 2, 3]),
            SamplingParams(max_new_tokens=1),
            vocab_size=1000,
        )
        timed_out_req.time_stats.wait_queue_entry_time = time.perf_counter() - 10.0
        self.scheduler.waiting_queue.append(timed_out_req)
        with envs.SGLANG_REQ_WAITING_TIMEOUT.override(1.0):
            self.scheduler._prefetch_pp0_requests()
            self.scheduler._prefetch_pp0_requests()
        self.assertEqual(len(self.scheduler._pp_prefetched_frames), 1)
        abort_items = self.scheduler._pp_prefetched_frames[0].reqs
        self.assertEqual(len(abort_items), 1)
        self.assertIsInstance(abort_items[0], AbortReq)
        self.assertEqual(abort_items[0].rid, "timed-out-rid")

    def test_epd_pull_status_req_flushes_pending_linker_ingress_before_ready_update(
        self,
    ):
        from sglang.srt.managers.io_struct import EPDPullStatusReq

        epd_in = _incoming("epd-pending", tokens=7)
        epd_in.epd_pull_pending = True
        after_in = _incoming("after-epd-status", tokens=7)

        # Move queued requests into waiting_queue as well so handle_epd_pull_status
        # sees the request flushed by the barrier before updating epd_mm_ready.
        orig_enqueue = self._enqueue

        def _enqueue_and_wait(req, heads):
            orig_enqueue(req, heads)
            self.scheduler.waiting_queue.append(req)

        self.scheduler.disagg_prefill_bootstrap_queue.add = _enqueue_and_wait

        self.scheduler.process_input_requests(
            [
                epd_in,
                EPDPullStatusReq(ready_rids=["epd-pending"], abort_items=[]),
                after_in,
            ]
        )

        # EPDPullStatusReq acts as an ingress barrier: 2 separate batched probes ran,
        # and epd-pending was already enqueued before handle_epd_pull_status flipped
        # its epd_mm_ready flag to True.
        self.assertEqual(self.backend.storage._batch_exist.call_count, 2)
        enqueue_idx = self.events.index(("enqueue", "epd-pending"))
        status_idx = self.events.index(("epd_pull_status", ("epd-pending",)))
        after_idx = self.events.index(("enqueue", "after-epd-status"))
        self.assertLess(enqueue_idx, status_idx)
        self.assertLess(status_idx, after_idx)
        epd_req = next(r for r in self.queued if r.rid == "epd-pending")
        self.assertTrue(epd_req.epd_mm_ready)


if __name__ == "__main__":
    unittest.main()
