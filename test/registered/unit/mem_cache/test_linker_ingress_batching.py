"""Unit tests for multimodal linker ingress batching, flush cleanup, and EPD pull status."""

from __future__ import annotations

import copy
import unittest
from array import array
from http import HTTPStatus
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
from sglang.srt.managers.io_struct import (
    EPDPullStatusReq,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.mm_schedule import (
    EPD_SEG_CACHE_REF_KEY,
    EPD_SEG_OWNER_KEY,
    EPD_SEG_RELEASED_KEY,
)
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.managers.scheduler import Scheduler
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
        self._chunked_req = None
        self.chunked_reqs = []
        self.kv_release_gate = None
        self.tree_cache = tree_cache
        self._disaggregation_mode = DisaggregationMode.PREFILL
        self.transfer_backend = TransferBackend.FAKE
        self.enable_unified_cache_external_linker = True
        self.enable_hicache_storage = False
        self.enable_lmcache = False
        self.enable_session_radix_cache = False
        self.metrics_reporter = SimpleNamespace(enable_metrics=False)
        self.metrics_collector = None
        self.model_config = SimpleNamespace(
            vocab_size=1000,
            token_id_vocab_size=1000,
            hf_eos_token_id=999,
            think_end_ids=[],
            num_key_value_heads=1,
            context_len=2048,
            hf_config=SimpleNamespace(architectures=[]),
            hf_text_config=SimpleNamespace(),
        )
        self.server_args = SimpleNamespace(sampling_mask_max_tokens=1024)
        self.dp_tp_cpu_group = None
        self.dp_tp_group = SimpleNamespace(
            world_size=1, first_rank=0, is_first_rank=True
        )
        self.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=False)
        self.attn_cp_group = None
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
        self.spec_algorithm = SpeculativeAlgorithm.NONE
        self.enable_overlap = True
        self._maybe_namespace_elastic_radix_cache = lambda req: None
        self._record_kv_event_lora_name = lambda req, lora_name: None
        self.validate_dllm_request = lambda req: None
        self._validate_bidir_prompt_cut = lambda req: None
        self._maybe_compute_mrope_positions = lambda req: None
        self.init_req_max_new_tokens = lambda req: None
        self.max_req_input_len = 128
        self.pad_input_ids_func = None
        self._mm_processor = None
        self.session_controller = MagicMock()
        self.session_controller.__contains__.return_value = False
        self.flush_wrapper = MagicMock()
        self.checkpoint_manager = MagicMock()
        self.invariant_checker = MagicMock()
        self.request_retirer = MagicMock()
        self.beam_coordinator = MagicMock()
        self.external_corpus_manager = None
        self.scheduler_stage_metrics = None
        self.rust_server = None
        self.waiting_queue = []
        self.grammar_manager = SimpleNamespace(
            process_req_with_grammar=grammar_fn,
            grammar_queue=[],
            _resolved_futures={},
        )
        self._set_or_validate_priority = lambda req: True
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_manager=Mock(),
            queue=[],
            room_waiters=[],
            add=enqueue_fn,
        )
        self.release_prefill_sender = Mock()
        self._request_dispatcher = dispatch_fn
        self.output_streamer = Mock()
        self.return_health_check_ipcs = []
        self.is_fully_idle = lambda **kwargs: False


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
        if isinstance(req, EPDPullStatusReq):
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
        mm_epd = MultimodalInputs(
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

        # Direct predicate check: multimodal is allowed, raw embeds / overrides are barriers.
        self.scheduler._linker_ingress_pending = []
        can_batch = self.scheduler._can_batch_linker_ingress_request
        self.assertTrue(can_batch(_incoming("txt-check", tokens=7)))
        self.assertTrue(
            can_batch(
                _incoming(
                    "mm-epd-check", tokens=9, mm_inputs=mm_epd, epd_pull_pending=True
                )
            )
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

        # End-to-end ingress batching coalesces text + EPD MM + local ViT MM into 1 lookup wave.
        inputs = [
            _incoming("txt", tokens=7),
            _incoming("mm-epd", tokens=9, mm_inputs=mm_epd, epd_pull_pending=True),
            _incoming("mm-local", tokens=5, mm_inputs=mm_local),
        ]
        self.scheduler.process_input_requests(inputs)
        self.backend.storage._batch_exist.assert_called_once()
        self.assertEqual([r.external_cache_hit_length for r in inputs], [6, 8, 10])
        self.assertEqual([r.external_cache_store_start for r in inputs], [0, 0, 0])
        self.assertEqual([r.host_hit_length for r in self.queued], [6, 8, 10])
        self.assertEqual([len(m) for m in self.reductions], [15])
        self.assertFalse(self.queued[1].epd_mm_ready)
        self.assertTrue(self.queued[2].epd_mm_ready)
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

        # PP1 replays PP0's published boundaries without probing Mooncake.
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
        sched_pp1.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_manager=Mock(),
            queue=queued_pp1,
            room_waiters=[],
            add=lambda req, _heads: queued_pp1.append(req),
        )
        with get_parallel().override(
            tp_rank=0, attn_tp_rank=0, attn_cp_rank=0, pp_rank=1, pp_size=2
        ):
            for inp in inputs:
                sched_pp1.handle_generate_request(copy.copy(inp))

        self.backend.storage._batch_exist.assert_not_called()
        self.assertEqual([r.host_hit_length for r in queued_pp1], [6, 8, 10])
        self.assertFalse(queued_pp1[1].epd_mm_ready)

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

        slot_holders = [SimpleNamespace(fin=Mock()) for _ in range(3)]
        mm_list = [
            MultimodalInputs(
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        pad_value=1000070 + i,
                        offsets=[(1, 2)],
                        feature=torch.ones((2, 4)),
                        model_specific_data={
                            EPD_SEG_OWNER_KEY: 0,
                            EPD_SEG_CACHE_REF_KEY: "cache-ref",
                        },
                    )
                ],
                padded_input_ids=[0, 1000070 + i, 1000070 + i, 3, 4],
            )
            for i in range(3)
        ]
        for i, mm_in in enumerate(mm_list):
            mm_in.mm_items[0]._epd_slot_holder = slot_holders[i]

        orig_finish = self.scheduler._finish_generate_request

        def fail_on_second(req):
            if req.rid == "mm-1":
                raise RuntimeError("enqueue-boom")
            return orig_finish(req)

        with patch.object(
            self.scheduler, "_finish_generate_request", side_effect=fail_on_second
        ):
            with self.assertRaisesRegex(RuntimeError, "enqueue-boom"):
                self.scheduler.process_input_requests(
                    [
                        _incoming(f"mm-{i}", tokens=5, mm_inputs=mm_list[i])
                        for i in range(3)
                    ]
                )

        # mm-0 was already admitted (enqueued == 1): its MM inputs, EPD pin, and hit_marker remain intact.
        self.assertEqual([r.rid for r in self.queued], ["mm-0"])
        self.assertIsNotNone(self.queued[0].multimodal_inputs)
        self.assertIsNotNone(mm_list[0].mm_items[0].feature)
        self.assertIs(
            getattr(mm_list[0].mm_items[0], "_epd_slot_holder", None), slot_holders[0]
        )
        slot_holders[0].fin.assert_not_called()
        self.assertIn(EPD_SEG_CACHE_REF_KEY, mm_list[0].mm_items[0].model_specific_data)
        self.assertIn("mm-0", self.wrapper.hit_markers)

        # Unadmitted tail (mm-1, mm-2) released MM features + EPD slots and popped hit_markers.
        for tail_idx, tail_rid in ((1, "mm-1"), (2, "mm-2")):
            self.assertIsNone(mm_list[tail_idx].mm_items[0].feature)
            self.assertIsNone(
                getattr(mm_list[tail_idx].mm_items[0], "_epd_slot_holder", None)
            )
            slot_holders[tail_idx].fin.assert_called_once()
            self.assertNotIn(
                EPD_SEG_CACHE_REF_KEY,
                mm_list[tail_idx].mm_items[0].model_specific_data,
            )
            self.assertTrue(
                mm_list[tail_idx]
                .mm_items[0]
                .model_specific_data.get(EPD_SEG_RELEASED_KEY)
            )
            self.assertNotIn(tail_rid, self.wrapper.hit_markers)

    def test_same_poll_epd_pull_status_flushes_linker_ingress_pending_before_waiting_queue(
        self,
    ):
        def _epd_mm(seed_pad: int) -> MultimodalInputs:
            return MultimodalInputs(
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        pad_value=seed_pad,
                        offsets=[(1, 2)],
                    )
                ],
                padded_input_ids=[0, seed_pad, seed_pad, 3, 4],
            )

        # Same-poll process_input_requests([TokenizedGenerateReqInput, EPDPullStatusReq])
        # treats EPDPullStatusReq as an ordering barrier, flushing _linker_ingress_pending
        # into waiting_queue before handle_epd_pull_status marks ready / aborts.
        self.scheduler.disaggregation_mode = DisaggregationMode.DECODE
        self.scheduler.disagg_decode_prealloc_queue = SimpleNamespace(
            add=lambda req, is_retracted=False: self.scheduler.waiting_queue.append(req)
        )
        self.scheduler.waiting_queue = []
        self.scheduler.request_retirer.reset_mock()
        self.scheduler.process_input_requests(
            [
                _incoming(
                    "same-poll-ready",
                    tokens=5,
                    mm_inputs=_epd_mm(1000203),
                    epd_pull_pending=True,
                ),
                _incoming(
                    "same-poll-abort",
                    tokens=5,
                    mm_inputs=_epd_mm(1000204),
                    epd_pull_pending=True,
                ),
                EPDPullStatusReq(
                    ready_rids=["same-poll-ready"],
                    abort_items=[("same-poll-abort", "Decode L2 miss", 503)],
                ),
            ]
        )
        self.backend.storage._batch_exist.assert_called_once()
        self.assertEqual(
            [r.rid for r in self.scheduler.waiting_queue], ["same-poll-ready"]
        )
        self.assertTrue(self.scheduler.waiting_queue[0].epd_mm_ready)
        self.scheduler.request_retirer.abort.assert_called_once()
        abort_call = self.scheduler.request_retirer.abort.call_args
        self.assertEqual(abort_call.args[0].rid, "same-poll-abort")
        self.assertTrue(abort_call.kwargs["checkpoint"])
        self.assertEqual(
            abort_call.kwargs["reason"].status_code, HTTPStatus.SERVICE_UNAVAILABLE
        )


if __name__ == "__main__":
    unittest.main()
