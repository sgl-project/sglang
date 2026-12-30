"""Unit tests for stateless Mooncake EPD pull-cache disaggregation, ticket validation, and session KV-eviction guards."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import hashlib
import os
import threading
import unittest
import weakref
from array import array
from http import HTTPStatus
from types import SimpleNamespace

import fastapi
import msgspec
import torch
import torch.distributed as dist

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    find_available_port,
    fork_ranks,
    maybe_stub_sgl_kernel,
    published_topology,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.pd_disaggregation_hook import (
    handle_encoder_disaggregation,
    handle_mm_global_cache,
)
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.disaggregation import role_switch
from sglang.srt.disaggregation.encoder import grpc_server
from sglang.srt.disaggregation.encoder import pull_cache as pc
from sglang.srt.disaggregation.encoder import receiver as er
from sglang.srt.disaggregation.encoder import server as es
from sglang.srt.disaggregation.encoder.effective_mode import (
    EPD_MODE_DECODE_MM_METADATA,
    EPD_MODE_MOONCAKE_PULL,
    EPD_MODE_MOONCAKE_PUSH,
    EPD_MODE_ZMQ_TO_SCHEDULER,
    EPD_MODE_ZMQ_TO_TOKENIZER,
    EPD_PULL_PROTOCOL_VERSION,
    EPD_SEG_CACHE_KEY,
    EPD_SEG_CACHE_REF_KEY,
    EPD_SEG_DTYPE_KEY,
    EPD_SEG_HIDDEN_KEY,
    EPD_SEG_OWNER_KEY,
    EPD_SEG_RELEASED_KEY,
    EPD_SEG_WEIGHT_VERSION_KEY,
    resolve_consumer_epd_effective_mode,
)
from sglang.srt.disaggregation.encoder.gpu_staging_ring import EncoderGpuStagingRing
from sglang.srt.disaggregation.encoder.preprocessor import (
    EncoderPreprocessor,
    EncoderPreprocessResult,
)
from sglang.srt.disaggregation.encoder.pull_cache import (
    EPDPullTicketError,
    MixedWeightVersionTicketError,
    StaleWeightVersionTicketError,
    _CachePinHolder,
    _EPDPullCacheManager,
    _PagedCacheEmbeddingRef,
    _PullWaitingRequest,
    preencode_pull_cache_mooncake,
    validate_epd_pull_ticket,
)
from sglang.srt.disaggregation.encoder.pull_pipeline import MooncakePullCachePipeline
from sglang.srt.disaggregation.encoder.receiver import (
    mark_epd_slots_read,
    release_session_epd_mm,
)
from sglang.srt.disaggregation.encoder.server import BadRequestError
from sglang.srt.disaggregation.encoder.wire import (
    EmbeddingMetadata,
    decode_embedding_metadata,
    encode_embedding_metadata,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import _drop_frozen_reads, envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    EPDPullStatusReq,
    GenerateReqInput,
    OpenSessionReqInput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    SessionParams,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.mm_schedule import _get_segmented_precomputed_embedding
from sglang.srt.managers.mm_utils import strip_epd_stage0_metadata_for_next_pp_stage
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    FINISH_LENGTH,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.prefill_admission import AddReqResult
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.mem_cache.base_prefix_cache import MatchResult
from sglang.srt.mem_cache.embedding_cache_controller import EmbeddingCacheController
from sglang.srt.mem_cache.prefill_match import PrefillScan, PrefixMatchMode
from sglang.srt.multimodal.encoder_preprocessing import EncoderMediaProcessorConfig
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.minimax_m3_vl import MiniMaxM3VLProcessor
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.session.session_controller import SessionController
from sglang.srt.utils.media_wire import encode_media

M3_ARCH = "MiniMaxM3SparseForConditionalGeneration"
IMG_TOK, IMS_TOK, IME_TOK = 100, 101, 102


class _MiniMaxStubProcessor(MiniMaxM3VLProcessor):
    spatial_merge_size = 2

    def __init__(self):
        self.IM_TOKEN_ID = IMG_TOK
        self.VIDEO_TOKEN_ID = 103
        self.IM_START_TOKEN_ID = IMS_TOK
        self.IM_END_TOKEN_ID = IME_TOK
        self._epd_frame_token_id = None


class _HarnessMMEncoder(es.MMEncoder):
    def __init__(self, **kwargs):
        self.abandoned_req_ids = set()
        self.__dict__.update(kwargs)


class _HarnessMMReceiverHTTP(er.MMReceiverHTTP):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _HarnessScheduler(Scheduler):
    def __init__(self, **kwargs):
        self._disaggregation_mode = DisaggregationMode.NULL
        self.__dict__.update(kwargs)

    @property
    def disaggregation_mode(self):
        return self._disaggregation_mode

    @disaggregation_mode.setter
    def disaggregation_mode(self, value):
        self._disaggregation_mode = value


@contextlib.contextmanager
def _temp_env(**updates):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        _drop_frozen_reads()
        yield
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
        _drop_frozen_reads()


def _run_disagg_hooks(
    *,
    architectures=(M3_ARCH,),
    encoder_only: bool = False,
    language_only: bool = False,
    encoder_transfer_backend: str = "auto",
    tp_size: int = 1,
    dp_size: int = 1,
    attn_dp_size: int = 1,
    disaggregation_mode: str = "null",
    enable_mm_global_cache: bool = False,
    mm_global_cache_mooncake_master: str | None = None,
    mm_global_cache_dram_size: str | None = None,
    mm_global_cache_backend_extra_config: str | None = None,
):
    hf_cfg = SimpleNamespace(architectures=list(architectures))
    model_cfg = SimpleNamespace(hf_config=hf_cfg)
    with (
        unittest.mock.patch(
            "sglang.srt.arg_groups.pd_disaggregation_hook.model_config_of",
            return_value=model_cfg,
        ),
        unittest.mock.patch(
            "sglang.srt.arg_groups.validation_hook.validate_ib_devices",
            return_value=None,
        ),
    ):
        args = ServerArgs(
            model_path="/tmp/fake-model",
            skip_server_warmup=True,
            encoder_only=encoder_only,
            language_only=language_only,
            encoder_transfer_backend=encoder_transfer_backend,
            encoder_urls=["http://127.0.0.1:30100"] if language_only else [],
            tp_size=tp_size,
            dp_size=dp_size,
            attn_dp_size=attn_dp_size,
            disaggregation_mode=disaggregation_mode,
            enable_mm_global_cache=enable_mm_global_cache,
            mm_global_cache_mooncake_master=mm_global_cache_mooncake_master,
            mm_global_cache_dram_size=mm_global_cache_dram_size,
            mm_global_cache_backend_extra_config=mm_global_cache_backend_extra_config,
        )
        handle_mm_global_cache(args)
        handle_encoder_disaggregation(args)
        return resolving_view(args)


def _tp2_legacy_push_worker(rank: int, port: int):
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=2,
        rank=rank,
    )
    try:
        tp_group = dist.new_group(ranks=[0, 1], backend="gloo")
        cached_item0 = torch.full((4, 8), 7.0, dtype=torch.float32)
        cache_events: list[tuple] = []

        if rank == 0:

            class _Rank0GlobalCache:
                async def batch_is_exist(self, keys):
                    cache_events.append(("lookup", tuple(keys)))
                    return [k == "hash_item0" for k in keys]

                def prefetch(self, req_id, hashes, tokens, modality):
                    cache_events.append(("prefetch", tuple(hashes)))

                def check_prefetch_progress(self, req_id):
                    return True

                def has_local_embedding(self, key):
                    return key == "hash_item0"

                def get_embedding_dim(self, modality):
                    return 8

                def load_to_device_async(self, key, dst, offset):
                    dst[offset : offset + 4].copy_(cached_item0)
                    return key

                def wait_load_to_device(self, handles):
                    cache_events.append(("loaded", tuple(handles)))

                def store_to_pool_async(self, hashes, slices, modality):
                    cache_events.append(("stored", tuple(hashes), len(slices)))
                    return list(hashes)

                def wait_store_to_pool(self, handles):
                    return None

                def insert_batch(self, hashes, modality):
                    cache_events.append(("inserted", tuple(hashes)))

            mm_cache = _Rank0GlobalCache()
        else:
            mm_cache = None

        missing_encoded: list[list[int]] = []

        def _encode_missing_impl(
            mm_feature, preprocess_result, indices, modality, get_feature_fn
        ):
            missing_encoded.append(list(indices))
            return [
                torch.full(
                    (preprocess_result.token_counts[idx], 8),
                    3.0,
                    dtype=torch.float32,
                )
                for idx in indices
            ]

        prep_res = EncoderPreprocessResult(
            mm_inputs={},
            grid_thw=torch.tensor([[1, 2, 2], [1, 2, 2]], dtype=torch.long),
            token_counts=[4, 4],
        )

        async def _prepare_ctx(
            requests, modality, *, use_global_cache, is_health_check=False
        ):
            return es.EncodeContext(
                req_id=requests[0]["req_id"],
                modality=modality,
                preprocess_result=prep_res,
                get_feature_fn=lambda _items: torch.zeros((4, 8)),
                mm_feature=torch.zeros((8, 8)),
                num_items=2,
                items_per_req=[2],
                aux_data={},
                str_mm_hashes=["hash_item0", "hash_item1"] if rank == 0 else None,
                use_global_cache=use_global_cache,
                is_health_check=is_health_check,
            )

        staged_batches: list = []
        bg_tasks: list = []

        enc = _HarnessMMEncoder(
            rank=rank,
            tp_size=2,
            device=torch.device("cpu"),
            transfer_backend="mooncake",
            use_mooncake=True,
            pull_pipeline=None,
            profiler=None,
            req_states={},
            embedding_to_send={},
            _embedding_dtype=torch.float32,
            _global_cache_enabled=True,
            mm_global_cache=mm_cache,
            global_cache_tp_group=tp_group,
            _prepare_encode_context_on_all_ranks=_prepare_ctx,
            _encode_missing=_encode_missing_impl,
            _stage_embedding_batch=lambda batch: staged_batches.extend(batch),
            _create_background_task=lambda coro: bg_tasks.append(
                asyncio.create_task(coro)
            ),
        )

        async def _run():
            res = await enc.batch_encode(
                [
                    {
                        "req_id": "legacy-push-tp2",
                        "num_parts": 1,
                        "part_idx": 0,
                        "mm_items": ["img-a", "img-b"],
                    }
                ],
                Modality.IMAGE,
            )
            if bg_tasks:
                await asyncio.gather(*bg_tasks)
            return res

        out = asyncio.run(_run())

        # Both TP ranks received the broadcast hit mask [True, False] and encoded ONLY
        # missing index [1], preventing TP collective divergence/deadlock while rank 1
        # never touched mm_global_cache!
        assert missing_encoded == [[1]], f"rank={rank} missing={missing_encoded}"
        if rank == 0:
            assert out == [(8 * 8 * 4, 8, 8, None, None)]
            assert len(staged_batches) == 1
            assembled = staged_batches[0].embedding
            assert torch.equal(assembled[:4], cached_item0)
            assert torch.equal(
                assembled[4:], torch.full((4, 8), 3.0, dtype=torch.float32)
            )
            assert ("stored", ("hash_item1",), 1) in cache_events
        else:
            assert enc.mm_global_cache is None
            assert out == [(0, 0, 0, None, None)]
    finally:
        dist.destroy_process_group()


def _segmented_h2d_worker(rank: int, port: int):
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=2,
        rank=rank,
    )
    try:
        pg = dist.new_group(ranks=[0, 1], backend="gloo")

        class _GroupWrap:
            world_size = 2
            rank_in_group = rank
            device_group = pg
            cpu_group = pg

            @staticmethod
            def broadcast(tensor: torch.Tensor, src: int = 0):
                dist.broadcast(tensor, src=src, group=pg)
                return tensor

            @staticmethod
            def all_gather(tensor: torch.Tensor, dim: int = 0):
                chunks = [torch.empty_like(tensor) for _ in range(2)]
                dist.all_gather(chunks, tensor, group=pg)
                return torch.cat(chunks, dim=dim)

        grp = _GroupWrap()
        emb0 = torch.arange(16, dtype=torch.float32).reshape(4, 4) + 10.0
        emb1 = torch.arange(24, dtype=torch.float32).reshape(6, 4) + 100.0

        class _DirectRef:
            def __init__(self, tensor: torch.Tensor):
                self._t = tensor

            def copy_rows_to_gpu(
                self,
                row_lo: int,
                row_hi: int,
                dst_gpu: torch.Tensor,
                dst_offset: int,
            ) -> None:
                n = row_hi - row_lo
                dst_gpu[dst_offset : dst_offset + n].copy_(self._t[row_lo:row_hi])

        # 1) Single-owner item (1 image owned by rank 1)
        sole_msd = {
            EPD_SEG_OWNER_KEY: 1,
            EPD_SEG_HIDDEN_KEY: 4,
            EPD_SEG_DTYPE_KEY: torch.float32,
        }
        if rank == 1:
            sole_msd[EPD_SEG_CACHE_REF_KEY] = _DirectRef(emb0)
        sole_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(0, 3)],
            model_specific_data=sole_msd,
        )
        sole_out = _get_segmented_precomputed_embedding(
            [sole_item],
            [0, 1],
            [0],
            [6],
            tp_group_override=grp,
            device_override=torch.device("cpu"),
        )
        assert sole_out is not None
        assert torch.equal(sole_out, emb0)

        # 2) Multi-owner all-gather (image 0 owned by rank 1, image 1 owned by rank 0)
        msd_a = {
            EPD_SEG_OWNER_KEY: 1,
            EPD_SEG_HIDDEN_KEY: 4,
            EPD_SEG_DTYPE_KEY: torch.float32,
        }
        msd_b = {
            EPD_SEG_OWNER_KEY: 0,
            EPD_SEG_HIDDEN_KEY: 4,
            EPD_SEG_DTYPE_KEY: torch.float32,
        }
        if rank == 1:
            msd_a[EPD_SEG_CACHE_REF_KEY] = _DirectRef(emb0)
        if rank == 0:
            msd_b[EPD_SEG_CACHE_REF_KEY] = _DirectRef(emb1)
        it_a = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(0, 3)],
            model_specific_data=msd_a,
        )
        it_b = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(5, 10)],
            model_specific_data=msd_b,
        )
        multi_out = _get_segmented_precomputed_embedding(
            [it_a, it_b],
            [0, 2],
            [0],
            [12],
            tp_group_override=grp,
            device_override=torch.device("cpu"),
        )
        assert multi_out is not None
        assert torch.equal(multi_out, torch.cat([emb0, emb1], dim=0))
    finally:
        dist.destroy_process_group()


class TestItem1OptInAndExplicitStoreConfig(CustomTestCase):
    def test_default_opt_in_false_preserves_legacy_mooncake_push(self):
        self.assertFalse(envs.SGLANG_EPD_PULL_CACHE.get())
        with _temp_env(
            SGLANG_EPD_PULL_CACHE=None,
            SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER=None,
            MOONCAKE_MASTER=None,
        ):
            cfg = _run_disagg_hooks(
                encoder_only=True,
                encoder_transfer_backend="mooncake",
                enable_mm_global_cache=False,
            )
            self.assertEqual(cfg.encoder_transfer_backend, "mooncake")
            self.assertFalse(cfg.enable_mm_global_cache)

    def test_active_pull_cache_encoder_requires_explicit_mm_global_cache_and_master(
        self,
    ):
        with _temp_env(
            SGLANG_EPD_PULL_CACHE="1",
            SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER=None,
            MOONCAKE_MASTER="127.0.0.1:50099",
        ):
            # 1) Missing --enable-mm-global-cache is rejected on active pull-cache encoder.
            with self.assertRaisesRegex(ValueError, "--enable-mm-global-cache"):
                _run_disagg_hooks(
                    encoder_only=True,
                    encoder_transfer_backend="mooncake",
                    enable_mm_global_cache=False,
                )

            # 2) --enable-mm-global-cache without explicit MM master NEVER falls back to
            #    legacy MOONCAKE_MASTER, even when contributing HBM without a DRAM donor.
            with self.assertRaisesRegex(ValueError, "mm-global-cache-mooncake-master"):
                _run_disagg_hooks(
                    encoder_only=True,
                    encoder_transfer_backend="mooncake",
                    enable_mm_global_cache=True,
                    mm_global_cache_mooncake_master=None,
                    mm_global_cache_dram_size=None,
                )

            # 3) Explicit --mm-global-cache-mooncake-master without DRAM donor succeeds.
            cfg_cli = _run_disagg_hooks(
                encoder_only=True,
                encoder_transfer_backend="mooncake",
                enable_mm_global_cache=True,
                mm_global_cache_mooncake_master="127.0.0.1:50051",
                mm_global_cache_dram_size=None,
            )
            self.assertEqual(cfg_cli.encoder_transfer_backend, "mooncake")

        # 4) Explicit SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER env var without DRAM donor succeeds.
        with _temp_env(
            SGLANG_EPD_PULL_CACHE="1",
            SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER="127.0.0.1:50052",
            MOONCAKE_MASTER=None,
        ):
            cfg_env = _run_disagg_hooks(
                encoder_only=True,
                encoder_transfer_backend="mooncake",
                enable_mm_global_cache=True,
                mm_global_cache_mooncake_master=None,
                mm_global_cache_dram_size=None,
            )
            self.assertEqual(cfg_env.encoder_transfer_backend, "mooncake")


class TestItem2TpLegacyPushCollectiveAndConsolidatedHook(CustomTestCase):
    def test_auto_backend_resolved_before_single_pull_gated_tp_check(self):
        # 1) Legacy push (SGLANG_EPD_PULL_CACHE=0) allows TP > 1 for both explicit
        #    "mooncake" and "auto" (with or without --enable-mm-global-cache).
        with _temp_env(SGLANG_EPD_PULL_CACHE="0"):
            cfg_push = _run_disagg_hooks(
                encoder_only=True,
                encoder_transfer_backend="mooncake",
                tp_size=2,
                enable_mm_global_cache=True,
                mm_global_cache_mooncake_master="127.0.0.1:50051",
                mm_global_cache_dram_size="16mb",
            )
            self.assertEqual(cfg_push.encoder_transfer_backend, "mooncake")
            self.assertEqual(cfg_push.tp_size, 2)

            cfg_auto_push = _run_disagg_hooks(
                encoder_only=True,
                encoder_transfer_backend="auto",
                tp_size=2,
            )
            self.assertEqual(cfg_auto_push.tp_size, 2)

        # 2) Active pull-cache mode resolves "auto" -> "zmq_to_scheduler" BEFORE
        #    pull-cache TP validation (so "auto" TP=2 is allowed!), and rejects
        #    TP != 1 ONLY when effective backend is "mooncake" with pull-cache enabled.
        with _temp_env(SGLANG_EPD_PULL_CACHE="1"):
            cfg_auto = _run_disagg_hooks(
                encoder_only=True,
                encoder_transfer_backend="auto",
                tp_size=2,
            )
            self.assertEqual(cfg_auto.encoder_transfer_backend, "zmq_to_scheduler")

            with self.assertRaisesRegex(ValueError, "--tp-size 1"):
                _run_disagg_hooks(
                    encoder_only=True,
                    encoder_transfer_backend="mooncake",
                    tp_size=2,
                    enable_mm_global_cache=True,
                    mm_global_cache_mooncake_master="127.0.0.1:50051",
                )

            cfg_zmq = _run_disagg_hooks(
                encoder_only=True,
                encoder_transfer_backend="zmq_to_scheduler",
                tp_size=2,
            )
            self.assertEqual(cfg_zmq.encoder_transfer_backend, "zmq_to_scheduler")

    def test_tp2_legacy_push_global_cache_broadcast_without_deadlock(self):
        port = find_available_port(29600)
        fork_ranks(_tp2_legacy_push_worker, args=(port,), nprocs=2)


class TestItem3ContentIdentityNamespaceRotationAndTicketValidation(CustomTestCase):
    def _make_pull_encoder_and_pipeline(
        self,
        *,
        identity_fn,
        preprocess_fn,
        forward_fn=None,
    ):
        blobs: dict[str, int] = {}
        store_cfg = {
            "master_server_address": "127.0.0.1:50051",
            "protocol": "tcp",
            "metadata_server": "P2PHANDSHAKE",
            "tenant_id": "tenant-a",
        }
        l2_store = SimpleNamespace(
            batch_is_exist=lambda keys: [k in blobs for k in keys],
            batch_exists=lambda keys: [k in blobs for k in keys],
            batch_put=lambda keys, ptrs, sizes, skip_exist_check=True: [
                blobs.__setitem__(k, s) or True for k, s in zip(keys, sizes)
            ],
            batch_put_from=lambda keys, ptrs, sizes: [
                blobs.__setitem__(k, s) or True for k, s in zip(keys, sizes)
            ],
            batch_put_from_multi_buffers=lambda keys, ptrs, sizes, skip_exist_check=False: [
                blobs.__setitem__(k, sum(s)) or True for k, s in zip(keys, sizes)
            ],
            export_store_config=lambda: dict(store_cfg),
            export_client_config=lambda: dict(store_cfg),
            register_buffer=lambda _buf: True,
            unregister_buffer=lambda _buf: True,
            unmount_gpu_segment=lambda release_tensor=True: True,
            close=lambda: True,
        )
        ring = EncoderGpuStagingRing(
            l2_store, torch.bfloat16, device="cpu", ring_size_mb=1
        )
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        self.addCleanup(executor.shutdown, wait=True)

        if forward_fn is None:

            def _default_forward(items):
                return torch.ones((4 * len(items), 16), dtype=torch.bfloat16)

            forward_fn = _default_forward

        encoder = _HarnessMMEncoder(
            rank=0,
            tp_size=1,
            transfer_backend="mooncake",
            use_mooncake=True,
            _use_pull_cache=True,
            device=torch.device("cpu"),
            profiler=None,
            delivery=None,
            req_states={},
            embedding_to_send={},
            encode_dispatch_lock=asyncio.Lock(),
            _mm_cache_model_id="/model",
            _mm_cache_namespace="/model@v1",
            _weight_version="v1",
            mm_global_cache=None,
            _embedding_dtype=torch.bfloat16,
            _element_size=2,
            _embedding_dims={Modality.IMAGE: 16},
            preprocessor=SimpleNamespace(
                io_executor=executor,
                preproc_executor=executor,
                supports_modality=lambda m: m == Modality.IMAGE,
            ),
            model=SimpleNamespace(get_image_feature=forward_fn),
        )
        pipeline = MooncakePullCachePipeline(
            encoder,
            identity_processor=SimpleNamespace(
                epd_image_identity=identity_fn,
                epd_preprocess_image=preprocess_fn,
                spatial_merge_size=2,
            ),
            embedding_store=l2_store,
            staging_ring=ring,
        )
        encoder.pull_pipeline = pipeline
        encoder.update_weight_version("v1")
        self.addCleanup(encoder.close)
        return encoder, pipeline, blobs, store_cfg

    def test_mutable_url_snapshot_retained_on_l2_miss_and_reload_hash_mismatch_rejected(
        self,
    ):
        # 1) Normal L2 miss retains the initial immutable snapshot without re-fetching URL.
        url_fetches: list[bytes] = []
        payloads = [b"initial-image-bytes-v1", b"mutated-image-bytes-v2"]

        def _fetch_identity(raw_url, content_hash=None):
            data = payloads[min(len(url_fetches), len(payloads) - 1)]
            url_fetches.append(data)
            h = int.from_bytes(hashlib.sha256(data).digest()[:8], "big")
            return (data, {"size": (64, 64)}, [1, 4, 4], h)

        seen_snapshots: list[bytes] = []

        def _preprocess(snapshot, _plan):
            seen_snapshots.append(snapshot)
            return (
                torch.ones((4, 16), dtype=torch.bfloat16),
                torch.tensor([[1, 4, 4]]),
            )

        encoder, pipeline, blobs, _ = self._make_pull_encoder_and_pipeline(
            identity_fn=_fetch_identity,
            preprocess_fn=_preprocess,
        )

        req_payload = {
            "req_id": "mut-retained",
            "modality": "image",
            "mm_items": ["http://example.invalid/live.jpg"],
            "cache_only": True,
        }

        async def _run_retained():
            return await encoder.encode_cache_only_request(
                req_payload,
                Modality.IMAGE,
            )

        ticket = asyncio.run(_run_retained())
        self.assertEqual(len(url_fetches), 1)
        self.assertEqual(seen_snapshots, [b"initial-image-bytes-v1"])
        expected_h1 = int.from_bytes(
            hashlib.sha256(b"initial-image-bytes-v1").digest()[:8], "big"
        )
        ns_v1 = encoder._compute_mm_cache_namespace("v1")
        self.assertEqual(ticket["item_hashes_hex"], [f"{expected_h1:x}"])
        self.assertEqual(ticket["protocol_version"], EPD_PULL_PROTOCOL_VERSION)
        self.assertEqual(ticket["cache_namespace"], ns_v1)
        self.assertIn(f"{ns_v1}:{expected_h1}", blobs)

        # 2) Fallback reload on a mutable URL whose bytes mutated with identical
        #    [1, 4, 4] dimensions raises controlled BadRequestError instead of poisoning L2.
        url_fetches.clear()
        url_fetches.append(b"initial-image-bytes-v1")  # next fetch returns v2!
        with self.assertRaisesRegex(
            BadRequestError, "Image content changed during cache-miss reload"
        ):
            pipeline._decode_and_verify_sync(
                "http://example.invalid/live.jpg",
                expected_grid=(1, 4, 4),
                expected_item_hash=expected_h1,
            )

    def test_update_weight_version_drains_inflight_generation_before_namespace_rotation(
        self,
    ):
        vit_entered = threading.Event()
        release_vit = threading.Event()

        def _ident(item, content_hash=None):
            h = int.from_bytes(hashlib.sha256(str(item).encode()).digest()[:8], "big")
            return (str(item), {}, [1, 4, 4], h)

        def _preproc(_snap, _plan):
            return (
                torch.ones((4, 16), dtype=torch.bfloat16),
                torch.tensor([[1, 4, 4]]),
            )

        hold_first = [True]

        def _slow_vit(items):
            if hold_first[0]:
                hold_first[0] = False
                vit_entered.set()
                release_vit.wait(timeout=5.0)
            return torch.ones((4 * len(items), 16), dtype=torch.bfloat16)

        encoder, _, blobs, _ = self._make_pull_encoder_and_pipeline(
            identity_fn=_ident,
            preprocess_fn=_preproc,
            forward_fn=_slow_vit,
        )

        async def _run_race():
            req1 = {
                "req_id": "inflight-v1",
                "modality": "image",
                "mm_items": ["img-under-v1"],
                "cache_only": True,
            }
            req1_task = asyncio.create_task(
                encoder.encode_cache_only_request(req1, Modality.IMAGE)
            )
            await asyncio.to_thread(vit_entered.wait, 2.0)

            rotate_done = False

            async def _rotate():
                nonlocal rotate_done
                await encoder.update_weight_version_async("v2")
                rotate_done = True

            rotate_task = asyncio.create_task(_rotate())
            await asyncio.sleep(0.03)
            # Rotation must wait while generation v1 still holds an active lease.
            self.assertFalse(rotate_done)

            release_vit.set()
            extra1 = await req1_task
            await rotate_task
            self.assertTrue(rotate_done)

            req2 = {
                "req_id": "after-v2",
                "modality": "image",
                "mm_items": ["img-under-v1"],
                "cache_only": True,
            }
            extra2 = await encoder.encode_cache_only_request(req2, Modality.IMAGE)
            return extra1, extra2

        extra1, extra2 = asyncio.run(_run_race())
        ns_v1 = encoder._compute_mm_cache_namespace("v1")
        ns_v2 = encoder._compute_mm_cache_namespace("v2")
        self.assertEqual(extra1["weight_version"], "v1")
        self.assertEqual(extra1["cache_namespace"], ns_v1)
        self.assertEqual(extra2["weight_version"], "v2")
        self.assertEqual(extra2["cache_namespace"], ns_v2)
        h_int = int(extra1["item_hashes_hex"][0], 16)
        self.assertIn(f"{ns_v1}:{h_int}", blobs)
        self.assertIn(f"{ns_v2}:{h_int}", blobs)

    def test_full_ticket_validation_stale_mixed_malformed_and_store_identity_mismatch(
        self,
    ):
        base_mc = {
            "master_server_address": "127.0.0.1:50051",
            "protocol": "tcp",
            "metadata_server": "P2PHANDSHAKE",
            "tenant_id": "tenant-1",
        }
        valid_ticket = {
            "protocol_version": EPD_PULL_PROTOCOL_VERSION,
            "weight_version": "v1",
            "cache_namespace": "model@v1",
            "embedding_dim": 16,
            "embedding_dtype": "bfloat16",
            "embedding_len": 4,
            "embedding_size": 128,
            "grid_dim": [[1, 4, 4]],
            "item_hashes_hex": ["0123456789abcdef"],
            "mooncake_store_config": dict(base_mc),
        }

        parsed = validate_epd_pull_ticket(
            valid_ticket,
            expected_item_count=1,
            spatial_merge_size=2,
            expected_dtype=torch.bfloat16,
            expected_embedding_dim=16,
            expected_weight_version="v1",
        )
        self.assertEqual(parsed.embedding_len, 4)
        self.assertEqual(parsed.embedding_size, 128)
        self.assertEqual(parsed.cache_keys, [f"model@v1:{0x0123456789ABCDEF}"])

        # Stale weight_version raises StaleWeightVersionTicketError (HTTP 503).
        with self.assertRaises(StaleWeightVersionTicketError) as stale_cm:
            validate_epd_pull_ticket(
                valid_ticket,
                expected_item_count=1,
                spatial_merge_size=2,
                expected_dtype=torch.bfloat16,
                expected_embedding_dim=16,
                expected_weight_version="v2",
            )
        self.assertEqual(stale_cm.exception.http_status, HTTPStatus.SERVICE_UNAVAILABLE)

        # Malformed protocol_version, dtype, dim, grid/token/byte count, item count, bad hex, bad store.
        malformed_cases = [
            {"protocol_version": 999},
            {"embedding_dtype": "float16"},
            {"embedding_dtype": "int8"},
            {"embedding_dim": 32},
            {"embedding_len": 5},
            {"embedding_size": 64},
            {"grid_dim": [[1, 3, 4]]},
            {"grid_dim": [[0, 4, 4]]},
            {"grid_dim": [[1, 4]]},
            {"item_hashes_hex": ["0123456789abcdef", "fedcba9876543210"]},
            {"item_hashes_hex": ["not-valid-hex!!"]},
            {"item_hashes_hex": [""]},
            {"item_hashes_hex": [12345]},
            {"cache_namespace": ""},
            {"mooncake_store_config": {"protocol": "tcp"}},
        ]
        for patch_fields in malformed_cases:
            bad = dict(valid_ticket)
            bad.update(patch_fields)
            with self.subTest(patch_fields=patch_fields):
                with self.assertRaises(EPDPullTicketError):
                    validate_epd_pull_ticket(
                        bad,
                        expected_item_count=1,
                        spatial_merge_size=2,
                        expected_dtype=torch.bfloat16,
                        expected_embedding_dim=16,
                        expected_weight_version="v1",
                    )

        # Multi-chunk mixed weight_version across prefix blocks -> MixedWeightVersionTicketError (503).
        proc = _MiniMaxStubProcessor()
        responses = [
            dict(
                valid_ticket,
                weight_version="v1",
                cache_namespace="model@v1",
                item_hashes_hex=["1111111111111111"],
            ),
            dict(
                valid_ticket,
                weight_version="v2",
                cache_namespace="model@v2",
                item_hashes_hex=["2222222222222222"],
            ),
        ]

        class _FakeResp:
            def __init__(self, payload):
                self.status = 200
                self._payload = payload

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def json(self):
                return self._payload

        idx_box = [0]

        class _FakeSession:
            closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def post(self, *args, **kwargs):
                payload = responses[idx_box[0]]
                idx_box[0] += 1
                return _FakeResp(payload)

        recv_stub = _HarnessMMReceiverHTTP(
            encode_urls=["http://enc0:30100", "http://enc1:30100"],
            host="127.0.0.1",
            _epd_encoder_router=None,
            _preencode_http_session=None,
            _preencode_http_loop=None,
            dtype=torch.bfloat16,
            expected_embedding_dim=16,
            expected_weight_version=None,
            hf_config=None,
            scheduler=None,
            tp_size=1,
        )
        gen_req = GenerateReqInput(
            rid="mixed-wv",
            input_ids=[1, IMG_TOK, 2, IMG_TOK, 3],
            image_data=["img-1", "img-2"],
        )
        with (
            _temp_env(SGLANG_EPD_PREENCODE_CHUNK_IMAGES="1"),
            envs.SGLANG_EPD_PREENCODE_CHUNK_IMAGES.override(1),
            unittest.mock.patch.object(
                pc.aiohttp, "ClientSession", return_value=_FakeSession()
            ),
        ):
            with self.assertRaises(fastapi.HTTPException) as mix_cm:
                asyncio.run(
                    preencode_pull_cache_mooncake(
                        recv_stub,
                        gen_req,
                        proc,
                        [1, IMG_TOK, 2, IMG_TOK, 3],
                        lambda d: d["url"],
                    )
                )
            self.assertEqual(
                mix_cm.exception.status_code, HTTPStatus.SERVICE_UNAVAILABLE
            )
            self.assertIsInstance(
                mix_cm.exception.__cause__, MixedWeightVersionTicketError
            )

        # PP0 _PullWaitingRequest also rejects stale and mixed weight_version tickets with 503.
        mm_out = proc.build_epd_image_output(
            [1, IMG_TOK, 2, IMG_TOK, 3],
            grids=torch.tensor([[1, 4, 4], [1, 4, 4]], dtype=torch.long),
            item_hashes=[0x1111, 0x2222],
            owners=[0, 0],
            hidden_size=16,
            dtype=torch.bfloat16,
            cache_keys=["ns:1", "ns:2"],
            mooncake_store_config=base_mc,
            weight_version="v1",
        )
        mm_in_stale = MultimodalInputs.from_processor_output(mm_out)
        req_stale = Req(
            rid="pp0-stale",
            origin_input_text=None,
            origin_input_ids=list(mm_out.padded_input_ids),
            sampling_params=SamplingParams(max_new_tokens=1),
            vocab_size=1000,
        )
        req_stale.multimodal_inputs = mm_in_stale
        wreq_stale = _PullWaitingRequest(
            req_stale,
            seg_rank=0,
            seg_world=1,
            pull_mgr=None,
            expected_weight_version="v2",
        )
        self.assertEqual(wreq_stale.status, 2)
        self.assertEqual(wreq_stale.error_code, HTTPStatus.SERVICE_UNAVAILABLE)

        mm_in_mixed = MultimodalInputs.from_processor_output(mm_out)
        mm_in_mixed.mm_items[1].model_specific_data[EPD_SEG_WEIGHT_VERSION_KEY] = "v2"
        req_mixed = Req(
            rid="pp0-mixed",
            origin_input_text=None,
            origin_input_ids=list(mm_out.padded_input_ids),
            sampling_params=SamplingParams(max_new_tokens=1),
            vocab_size=1000,
        )
        req_mixed.multimodal_inputs = mm_in_mixed
        wreq_mixed = _PullWaitingRequest(
            req_mixed,
            seg_rank=0,
            seg_world=1,
            pull_mgr=None,
            expected_weight_version=None,
        )
        self.assertEqual(wreq_mixed.status, 2)
        self.assertEqual(wreq_mixed.error_code, HTTPStatus.SERVICE_UNAVAILABLE)

        # Store-identity mismatch in _EPDPullCacheManager.ensure_store BEFORE early return
        # when a store is ALREADY attached!
        ctrl = EmbeddingCacheController(
            0,
            1,
            None,
            max_pool_size_gb=0.002,
            hidden_dims={Modality.IMAGE: 16},
            all_rank_get=False,
            dtype=torch.bfloat16,
        )
        pull_mgr = _EPDPullCacheManager(
            hf_config=None,
            dtype=torch.bfloat16,
            tp_rank=0,
            gpu_id=0,
            host="127.0.0.1",
            cache_controller=ctrl,
        )
        self.addCleanup(pull_mgr.close)

        attached_storage = SimpleNamespace(close=lambda: True)
        ctrl.embedding_store = attached_storage
        pull_mgr._attached_store_identity = pc.normalize_mooncake_store_identity(
            base_mc
        )

        # Matching store identity succeeds cleanly without re-creating storage.
        pull_mgr.ensure_store(dict(base_mc))
        self.assertIs(ctrl.embedding_store, attached_storage)

        # Any mismatch in master_server_address, protocol, metadata_server, or tenant_id raises!
        for mismatch_field in (
            {"master_server_address": "127.0.0.1:59999"},
            {"protocol": "rdma"},
            {"metadata_server": "http://127.0.0.1:8080/metadata"},
            {"tenant_id": "other-tenant"},
        ):
            wrong_mc = dict(base_mc)
            wrong_mc.update(mismatch_field)
            with self.subTest(mismatch_field=mismatch_field):
                with self.assertRaisesRegex(
                    RuntimeError, "Mooncake store identity .* does not match"
                ):
                    pull_mgr.ensure_store(wrong_mc)


class TestItem4EffectiveModeGrpcWireAndPreprocessorDefaults(CustomTestCase):
    def test_unified_effective_mode_role_switch_pending_drain_and_dp_attention(self):
        proc = _MiniMaxStubProcessor()
        # 1) SGLANG_EPD_PULL_CACHE=0 -> legacy mooncake push
        with envs.SGLANG_EPD_PULL_CACHE.override(False):
            self.assertEqual(
                resolve_consumer_epd_effective_mode(
                    language_only=True,
                    encoder_transfer_backend="mooncake",
                    processor_or_cls=proc,
                    skip_decode_mm_receiver=False,
                ),
                EPD_MODE_MOONCAKE_PUSH,
            )
        # 2) SGLANG_EPD_PULL_CACHE=1 + mooncake + M3 -> stateless pull-cache
        with envs.SGLANG_EPD_PULL_CACHE.override(True):
            self.assertEqual(
                resolve_consumer_epd_effective_mode(
                    language_only=True,
                    encoder_transfer_backend="mooncake",
                    processor_or_cls=proc,
                    skip_decode_mm_receiver=False,
                ),
                EPD_MODE_MOONCAKE_PULL,
            )
            # 3) ZMQ modes preserved even when SGLANG_EPD_PULL_CACHE=1
            self.assertEqual(
                resolve_consumer_epd_effective_mode(
                    language_only=True,
                    encoder_transfer_backend="zmq_to_scheduler",
                    processor_or_cls=proc,
                    skip_decode_mm_receiver=False,
                ),
                EPD_MODE_ZMQ_TO_SCHEDULER,
            )
            self.assertEqual(
                resolve_consumer_epd_effective_mode(
                    language_only=True,
                    encoder_transfer_backend="zmq_to_tokenizer",
                    processor_or_cls=proc,
                    skip_decode_mm_receiver=False,
                ),
                EPD_MODE_ZMQ_TO_TOKENIZER,
            )
            # 4) Static pure-PD decode metadata-only skips receiver even if language_only=False
            self.assertEqual(
                resolve_consumer_epd_effective_mode(
                    language_only=False,
                    encoder_transfer_backend="mooncake",
                    processor_or_cls=proc,
                    skip_decode_mm_receiver=True,
                ),
                EPD_MODE_DECODE_MM_METADATA,
            )

        # 5) MMReceiverHTTP.process_waiting_requests drains pending legacy waiting_list
        #    requests even when _use_pull_cache is True, and teardown_disaggregation
        #    closes mm_receiver and clears request_receiver.mm_request_processor.mm_receiver.
        legacy_drained: list[str] = []
        recv_http = _HarnessMMReceiverHTTP(
            encoder_transfer_backend="mooncake",
            _use_pull_cache=True,
            waiting_list={"legacy-1": object()},
            _pull_cache_manager=None,
            _pull_states={},
            scheduler=None,
            embeddings_engine=None,
            dtype=torch.bfloat16,
            device_type="cpu",
            gpu_id=0,
            embedding_pool=None,
            _process_waiting_requests=lambda ctrl_reqs, *a, **k: (
                legacy_drained.append("drained"),
                recv_http.waiting_list.clear(),
                ["legacy-done"],
            )[-1],
            close=lambda: legacy_drained.append("closed"),
        )
        out = recv_http.process_waiting_requests(["in-req"])
        self.assertEqual(out, ["legacy-done", "in-req"])
        self.assertIn("drained", legacy_drained)
        self.assertEqual(recv_http.waiting_list, {})

        mm_proc = SimpleNamespace(mm_receiver=recv_http)
        sched = SimpleNamespace(
            disaggregation_mode=DisaggregationMode.NULL,
            disable_radix_cache=True,
            request_lists=lambda: {},
            mm_receiver=recv_http,
            request_receiver=SimpleNamespace(mm_request_processor=mm_proc),
        )
        role_switch.teardown_disaggregation(sched)
        self.assertIn("closed", legacy_drained)
        self.assertIsNone(sched.mm_receiver)
        self.assertIsNone(mm_proc.mm_receiver)

    def test_grpc_encoder_rejects_mooncake_pre_publish_for_pull_on_and_off(self):
        args = ServerArgs(
            model_path="/tmp/fake-model",
            encoder_only=True,
            encoder_transfer_backend="mooncake",
            skip_server_warmup=True,
        )
        self.assertEqual(resolving_view(args).encoder_transfer_backend, "mooncake")
        for pull_val in ("0", "1"):
            with _temp_env(SGLANG_EPD_PULL_CACHE=pull_val):
                with self.assertRaisesRegex(
                    ValueError,
                    "gRPC encoder server does not support encoder_transfer_backend='mooncake'",
                ):
                    asyncio.run(grpc_server.serve_grpc_encoder(args))

    def test_legacy_wire_embedding_metadata_roundtrip_without_item_hashes(self):
        fields = {
            "req_id": "legacy-push-1",
            "num_parts": 1,
            "part_idx": 0,
            "modality": Modality.IMAGE,
            "grid_dim": torch.tensor([[1, 2, 2]], dtype=torch.long),
            "dtype": torch.bfloat16,
            "shape": [2, 16],
            "error_msg": None,
            "error_code": None,
        }
        frame = encode_embedding_metadata(fields)
        decoded = decode_embedding_metadata(frame)
        self.assertIsInstance(decoded, EmbeddingMetadata)
        self.assertEqual(decoded.req_id, "legacy-push-1")
        self.assertEqual(decoded.grid_dim.tolist(), [[1, 2, 2]])
        self.assertFalse(hasattr(decoded, "item_hashes"))

        # EmbeddingMetadata preserves forbid_unknown_fields=True and rejects item_hashes
        # on the wire if an unknown field is injected.
        bad_payload = encode_media(dict(fields, item_hashes=[1234]))
        with self.assertRaises(msgspec.ValidationError):
            decode_embedding_metadata(bad_payload)

    def test_preprocessor_worker_defaults_scoped_to_active_pull_cache_encoder(self):
        enter_scope(self, published_topology())

        class _NoHubPreprocessor(EncoderPreprocessor):
            def _load_mm_processor(self):
                self.processor = None
                self.image_processor = object()
                self.video_processor = None
                self.audio_processor = None
                self._model_preprocessor = None

        model_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="minimax_m3"),
        )
        media_cfg = EncoderMediaProcessorConfig()

        def _make_workers(server_args):
            prep = _NoHubPreprocessor(
                server_args,
                model_cfg,
                media_cfg,
            )
            try:
                return (
                    prep.preproc_executor._max_workers,
                    prep.io_executor._max_workers,
                )
            finally:
                prep.preproc_executor.shutdown(wait=True)
                prep.io_executor.shutdown(wait=True)

        with _temp_env(
            SGLANG_ENCODER_PREPROC_WORKERS=None,
            SGLANG_ENCODER_MM_LOAD_WORKERS=None,
        ):
            with (
                get_context().override_server_args(
                    encoder_only=True,
                    encoder_transfer_backend="mooncake",
                ),
                envs.SGLANG_EPD_PULL_CACHE.override(False),
            ):
                self.assertEqual(
                    _make_workers(
                        SimpleNamespace(
                            encoder_only=True, encoder_transfer_backend="mooncake"
                        )
                    ),
                    (8, 4),
                )

            with (
                get_context().override_server_args(
                    encoder_only=True,
                    encoder_transfer_backend="zmq_to_scheduler",
                ),
                envs.SGLANG_EPD_PULL_CACHE.override(True),
            ):
                self.assertEqual(
                    _make_workers(
                        SimpleNamespace(
                            encoder_only=True,
                            encoder_transfer_backend="zmq_to_scheduler",
                        )
                    ),
                    (8, 4),
                )

            with (
                get_context().override_server_args(
                    encoder_only=True,
                    encoder_transfer_backend="mooncake",
                ),
                envs.SGLANG_EPD_PULL_CACHE.override(True),
            ):
                self.assertEqual(
                    _make_workers(
                        SimpleNamespace(
                            encoder_only=True, encoder_transfer_backend="mooncake"
                        )
                    ),
                    (12, 16),
                )

        with (
            _temp_env(
                SGLANG_ENCODER_PREPROC_WORKERS="5",
                SGLANG_ENCODER_MM_LOAD_WORKERS="6",
            ),
            get_context().override_server_args(
                encoder_only=True,
                encoder_transfer_backend="mooncake",
            ),
            envs.SGLANG_EPD_PULL_CACHE.override(True),
        ):
            self.assertEqual(
                _make_workers(
                    SimpleNamespace(
                        encoder_only=True, encoder_transfer_backend="mooncake"
                    )
                ),
                (5, 6),
            )


class TestItem5TeardownFailurePropagationAndAbortMatches(CustomTestCase):
    def test_pipeline_and_encoder_close_propagate_failures_and_retain_owners(self):
        state = {"unmount_ok": False, "ring_ok": False, "store_ok": False}
        store = SimpleNamespace(
            unmount_gpu_segment=lambda release_tensor=True: state["unmount_ok"],
            close=lambda: state["store_ok"],
        )
        ring = SimpleNamespace(close=lambda: state["ring_ok"])
        encoder = _HarnessMMEncoder(
            mm_global_cache=None,
            delivery=None,
            pull_pipeline=None,
        )
        pipeline = MooncakePullCachePipeline(
            encoder,
            identity_processor=object(),
            embedding_store=store,
            staging_ring=ring,
        )
        encoder.pull_pipeline = pipeline

        # 1) Unmount + ring + store close fail -> close() returns False and retains owners!
        self.assertFalse(encoder.close())
        self.assertIs(encoder.pull_pipeline, pipeline)
        self.assertIs(pipeline.embedding_store, store)
        self.assertIs(pipeline.staging_ring, ring)

        # 2) Unmount & ring succeed, store close still fails -> retains embedding_store!
        state["unmount_ok"] = True
        state["ring_ok"] = True
        self.assertFalse(encoder.close())
        self.assertIs(encoder.pull_pipeline, pipeline)
        self.assertIsNone(pipeline.staging_ring)
        self.assertIs(pipeline.embedding_store, store)

        # 3) Store close succeeds on retry -> returns True and drops pull_pipeline & store!
        state["store_ok"] = True
        self.assertTrue(encoder.close())
        self.assertIsNone(pipeline.embedding_store)
        self.assertIsNone(encoder.pull_pipeline)

    def test_abort_req_matches_exact_vs_prefix_in_pull_cache_and_receiver(self):
        proc = _MiniMaxStubProcessor()
        mc_cfg = {
            "master_server_address": "127.0.0.1:50051",
            "protocol": "tcp",
            "metadata_server": "P2PHANDSHAKE",
            "tenant_id": "t1",
        }
        ctrl = EmbeddingCacheController(
            0,
            1,
            None,
            max_pool_size_gb=0.004,
            hidden_dims={Modality.IMAGE: 16},
            all_rank_get=False,
            dtype=torch.bfloat16,
        )
        pull_mgr = _EPDPullCacheManager(
            hf_config=None,
            dtype=torch.bfloat16,
            tp_rank=0,
            gpu_id=0,
            host="127.0.0.1",
            cache_controller=ctrl,
        )
        self.addCleanup(pull_mgr.close)

        def _make_unready_req(rid: str, key_suffix: str) -> Req:
            out = proc.build_epd_image_output(
                [1, IMG_TOK, 2],
                grids=torch.tensor([[1, 4, 4]], dtype=torch.long),
                item_hashes=[int(key_suffix, 16)],
                owners=[0],
                hidden_size=16,
                dtype=torch.bfloat16,
                cache_keys=[f"ns:{key_suffix}"],
                mooncake_store_config=mc_cfg,
                weight_version="v1",
            )
            req = Req(
                rid=rid,
                origin_input_text=None,
                origin_input_ids=list(out.padded_input_ids),
                sampling_params=SamplingParams(max_new_tokens=1),
                vocab_size=1000,
            )
            req.multimodal_inputs = MultimodalInputs.from_processor_output(out)
            req.epd_mm_ready = False
            return req

        r1 = _make_unready_req("req-1", "0000000000000001")
        r10 = _make_unready_req("req-10", "0000000000000010")
        waiting_q = [r1, r10]

        # Pre-populate pull_states for both req-1 and req-10 with waiting reservations.
        w1 = _PullWaitingRequest(r1, seg_rank=0, seg_world=1, pull_mgr=pull_mgr)
        w10 = _PullWaitingRequest(r10, seg_rank=0, seg_world=1, pull_mgr=pull_mgr)
        ctrl.reserve_waiting_keys(
            w1.my_unique_cache_keys, w1.my_unique_token_counts, Modality.IMAGE
        )
        w1.waiting_reserved = True
        ctrl.reserve_waiting_keys(
            w10.my_unique_cache_keys, w10.my_unique_token_counts, Modality.IMAGE
        )
        w10.waiting_reserved = True

        recv = _HarnessMMReceiverHTTP(
            _use_pull_cache=True,
            _pull_cache_manager=pull_mgr,
            _pull_states={"req-1": w1, "req-10": w10},
            waiting_list={},
            scheduler=SimpleNamespace(
                waiting_queue=waiting_q,
                disaggregation_mode=DisaggregationMode.NULL,
            ),
            tp_rank=0,
            tp_group=None,
            expected_weight_version="v1",
        )

        # 1) exact_match=True for "req-1" aborts ONLY "req-1", leaving "req-10" intact!
        exact_abort = AbortReq(rid="req-1", exact_match=True)
        recv.abort_waiting_requests(exact_abort)
        self.assertNotIn("req-1", recv._pull_states)
        self.assertFalse(w1.waiting_reserved)
        self.assertIn("req-10", recv._pull_states)
        self.assertTrue(w10.waiting_reserved)

        # 2) Prefix match (exact_match=False) for "req-" aborts "req-10" too!
        prefix_abort = AbortReq(rid="req-", exact_match=False)
        recv.abort_waiting_requests(prefix_abort)
        self.assertEqual(recv._pull_states, {})
        self.assertFalse(w10.waiting_reserved)


class _ScriptedPrefixCache:
    """Minimal prefix cache returning caller-controlled prefix_len per request."""

    def __init__(self):
        self.prefix_lens: dict[str, int] = {}
        self.finished_handles: list[tuple] = []
        self.reset_count = 0

    def reset(self):
        self.prefix_lens.clear()
        self.reset_count += 1

    def window_reprefill_tail_tokens(self, req=None) -> int:
        return 0

    def supports_mamba(self) -> bool:
        return False

    def match_prefix(self, params):
        hit = self.prefix_lens.get(params.req.rid, 0)
        return MatchResult(
            device_prefix_len=hit,
            last_device_node=None,
            last_host_node=None,
            best_match_node=None,
            host_hit_length=0,
        )

    def finish(self, handle, outcome):
        self.finished_handles.append((handle, outcome))

    def release_aborted_request(self, rid):
        return None


class _FakePrefillAdder:
    def __init__(self):
        self.chunked_req_waits = False
        self.can_run_list: list[Req] = []
        self.counted_reqs: list[Req] = []
        self.rem_chunk_tokens = 4096

    @staticmethod
    def budget_state():
        return AddReqResult.CONTINUE

    def add_one_req(self, req, *, match, has_chunked_req, truncation_align_size):
        match.keep()
        self.can_run_list.append(req)
        self.counted_reqs.append(req)
        return SimpleNamespace(admitted=True, scan_verdict=AddReqResult.CONTINUE)


class TestItem6MultiTurnSessionKvEviction503Guard(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        enter_scope(
            self, get_parallel().override(tp_group=SimpleNamespace(cpu_group=None))
        )

    def _build_scan_harness(
        self, *, disagg_mode: DisaggregationMode = DisaggregationMode.NULL
    ):
        cache = _ScriptedPrefixCache()
        aborts_sent: list[tuple] = []
        sender_releases: list[tuple[str, bool]] = []

        retirer = RequestRetirer(
            tree_cache=cache,
            beam_coordinator=SimpleNamespace(retire_group=lambda _req: None),
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=SimpleNamespace(release=lambda _req: None),
            send_abort_output=lambda abort_req, req: aborts_sent.append(
                (abort_req, req)
            ),
            stream_output=lambda reqs, _lp: None,
        )
        waiting_queue = IndexedReqList(
            ListKind.WAITING,
            abort=lambda *a, **k: None,
            track_predicate=lambda _req: False,
        )
        sched = _HarnessScheduler(
            _disaggregation_mode=disagg_mode,
            waiting_queue=waiting_queue,
            request_retirer=retirer,
            tree_cache=cache,
            schedule_planner=SimpleNamespace(bounded_lpm_active=False),
            page_size=1,
            enable_priority_preemption=False,
            enable_hicache_storage=False,
            enable_lmcache=False,
            enable_unified_cache_external_linker=False,
            uocr_runtime=None,
            chunked_reqs=[],
            truncation_align_size=1,
            prefill_admission_no_token=False,
            _has_prefill_slot=lambda **kwargs: True,
            release_prefill_sender=lambda req, abort_sender=False: (
                sender_releases.append((req.rid, abort_sender))
            ),
        )
        session_ctrl = SessionController(tree_cache=cache)
        scan = PrefillScan(
            cache=cache,
            mode=PrefixMatchMode.PREFILL,
            track_state=False,
            budget=SimpleNamespace(
                pricing_match=lambda _scope: contextlib.nullcontext()
            ),
        )
        return sched, cache, session_ctrl, scan, aborts_sent, sender_releases

    def _open_and_finish_turn1(
        self,
        session_ctrl: SessionController,
        *,
        session_id: str = "sess-1",
        strip_for_pp1: bool = False,
    ) -> Req:
        proc = _MiniMaxStubProcessor()
        session_ctrl.open(
            OpenSessionReqInput(capacity_of_str_len=1024, session_id=session_id)
        )
        session = session_ctrl.sessions[session_id]

        # Prompt: [10, 11, IMG_TOK, 12] expands to [10, 11, IMS, IMG*4, IME, 12] ->
        # image tokens at indices [3..6], so exclusive released_mm_before_pos == 7!
        mm_out = proc.build_epd_image_output(
            [10, 11, IMG_TOK, 12],
            grids=torch.tensor([[1, 4, 4]], dtype=torch.long),
            item_hashes=[0xABCD],
            owners=[0],
            hidden_size=16,
            dtype=torch.bfloat16,
            cache_keys=["ns:abcd"],
            mooncake_store_config={
                "master_server_address": "127.0.0.1:50051",
                "protocol": "tcp",
                "metadata_server": "P2PHANDSHAKE",
                "tenant_id": "t1",
            },
            weight_version="v1",
        )
        mm_in = MultimodalInputs.from_processor_output(mm_out)
        t1_input = TokenizedGenerateReqInput(
            rid=f"{session_id}-t1",
            input_text="turn1",
            input_ids=array("q", mm_out.padded_input_ids),
            input_embeds=None,
            mm_inputs=mm_in,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=2),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            session_params=SessionParams(id=session_id),
        )
        if strip_for_pp1:
            # Simulate PP1+ relay where stage-0 EPD keys were stripped!
            [t1_input] = strip_epd_stage0_metadata_for_next_pp_stage([t1_input])
            mm_in = t1_input.mm_inputs
            self.assertNotIn(EPD_SEG_CACHE_KEY, mm_in.mm_items[0].model_specific_data)
            self.assertIn(EPD_SEG_OWNER_KEY, mm_in.mm_items[0].model_specific_data)

        r1 = session.create_req(t1_input, tokenizer=None, vocab_size=200000)
        r1.multimodal_inputs = mm_in
        r1.output_ids = array("q", [21, 22])
        r1.finished_reason = FINISH_LENGTH(length=2)

        # Turn 1 completes and releases EPD pull-cache slots across all TP/PP ranks.
        release_session_epd_mm(r1)
        return r1

    def test_pp0_and_pp1_record_identical_released_boundary_and_defensive_forward_guard(
        self,
    ):
        _, _, ctrl_pp0, _, _, _ = self._build_scan_harness()
        _, _, ctrl_pp1, _, _, _ = self._build_scan_harness()

        r1_pp0 = self._open_and_finish_turn1(
            ctrl_pp0, session_id="s-pp0", strip_for_pp1=False
        )
        r1_pp1 = self._open_and_finish_turn1(
            ctrl_pp1, session_id="s-pp1", strip_for_pp1=True
        )

        # Even on PP1+ (after strip_epd_stage0_metadata_for_next_pp_stage),
        # EPD_SEG_OWNER_KEY is preserved and released_mm_before_pos matches PP0!
        self.assertTrue(r1_pp0.multimodal_inputs.mm_items[0].session_mm_released)
        self.assertTrue(r1_pp1.multimodal_inputs.mm_items[0].session_mm_released)
        self.assertEqual(r1_pp0.multimodal_inputs.released_mm_before_pos, 7)
        self.assertEqual(r1_pp1.multimodal_inputs.released_mm_before_pos, 7)
        self.assertEqual(r1_pp0.released_mm_before_pos, 7)
        self.assertEqual(r1_pp1.released_mm_before_pos, 7)
        self.assertEqual(ctrl_pp0.sessions["s-pp0"]._released_mm_before_pos, 7)
        self.assertEqual(ctrl_pp1.sessions["s-pp1"]._released_mm_before_pos, 7)

        # Defensive forward-time invariant: _get_segmented_precomputed_embedding
        # raises RuntimeError if a released EPD item ever reaches model forward.
        with self.assertRaisesRegex(RuntimeError, "already released"):
            _get_segmented_precomputed_embedding(
                r1_pp0.multimodal_inputs.mm_items,
                [0, 1],
                [0],
                [9],
                tp_group_override=SimpleNamespace(
                    rank_in_group=0,
                    world_size=1,
                    device_group=None,
                    cpu_group=None,
                ),
                device_override=torch.device("cpu"),
            )

    def test_partial_full_flush_release_resume_text_only_covered_and_mixed_batch(self):
        sched, cache, session_ctrl, scan, aborts_sent, sender_releases = (
            self._build_scan_harness(disagg_mode=DisaggregationMode.PREFILL)
        )
        r1 = self._open_and_finish_turn1(session_ctrl, session_id="sess-evict")
        session = session_ctrl.sessions["sess-evict"]

        def _make_turn2_text(rid: str, *, clear_mm_inputs_on_req: bool = False) -> Req:
            t2_in = TokenizedGenerateReqInput(
                rid=rid,
                input_text="turn2 text only",
                input_ids=array("q", [30, 31, 32]),
                input_embeds=None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=SamplingParams(max_new_tokens=2),
                return_logprob=False,
                logprob_start_len=-1,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
                session_params=SessionParams(id="sess-evict", rid=r1.rid),
            )
            r2 = session.create_req(t2_in, tokenizer=None, vocab_size=200000)
            if clear_mm_inputs_on_req:
                # Even if multimodal_inputs is None, req.released_mm_before_pos guards it!
                r2.multimodal_inputs = None
            return r2

        # 1) Partial KV eviction (prefix_len=4 < released_mm_before_pos=7) -> HTTP 503.
        r2_partial = _make_turn2_text("t2-partial")
        cache.prefix_lens["t2-partial"] = 4
        move([r2_partial], sched.waiting_queue)
        adder = _FakePrefillAdder()
        sched._scan_waiting_queue(
            adder,
            ScheduleBatch(reqs=[], batch_is_full=False),
            scan,
            waiting_held_rows=0,
            running_loras=None,
        )
        self.assertEqual(adder.can_run_list, [])
        self.assertEqual(len(aborts_sent), 1)
        abort_wire, aborted_req = aborts_sent.pop()
        self.assertIs(aborted_req, r2_partial)
        self.assertIsInstance(r2_partial.finished_reason, FINISH_ABORT)
        self.assertEqual(
            r2_partial.finished_reason.status_code, HTTPStatus.SERVICE_UNAVAILABLE
        )
        self.assertEqual(
            abort_wire.finished_reason["status_code"], HTTPStatus.SERVICE_UNAVAILABLE
        )
        self.assertIn("replay the conversation", abort_wire.finished_reason["message"])
        self.assertEqual(sender_releases, [("t2-partial", True)])
        self.assertNotIn("t2-partial", session.turns)
        self.assertIn(r1.rid, session.turns)
        sender_releases.clear()

        # 2) Full KV eviction (prefix_len=0 < 7) & pure text-only continuation (mm_inputs=None).
        r2_full_text = _make_turn2_text("t2-full-text", clear_mm_inputs_on_req=True)
        self.assertIsNone(r2_full_text.multimodal_inputs)
        self.assertEqual(r2_full_text.released_mm_before_pos, 7)
        cache.prefix_lens["t2-full-text"] = 0
        move([r2_full_text], sched.waiting_queue)
        adder = _FakePrefillAdder()
        sched._scan_waiting_queue(
            adder,
            ScheduleBatch(reqs=[], batch_is_full=False),
            scan,
            waiting_held_rows=0,
            running_loras=None,
        )
        self.assertEqual(adder.can_run_list, [])
        self.assertEqual(
            aborts_sent.pop()[0].finished_reason["status_code"],
            HTTPStatus.SERVICE_UNAVAILABLE,
        )
        sender_releases.clear()

        # 3) /flush_cache clears cached prefix -> continuation gets HTTP 503.
        cache.prefix_lens["t2-after-flush"] = 9
        cache.reset()
        r2_flush = _make_turn2_text("t2-after-flush")
        move([r2_flush], sched.waiting_queue)
        adder = _FakePrefillAdder()
        sched._scan_waiting_queue(
            adder,
            ScheduleBatch(reqs=[], batch_is_full=False),
            scan,
            waiting_held_rows=0,
            running_loras=None,
        )
        self.assertEqual(adder.can_run_list, [])
        self.assertEqual(
            aborts_sent.pop()[0].finished_reason["status_code"],
            HTTPStatus.SERVICE_UNAVAILABLE,
        )
        sender_releases.clear()

        # 4) Memory release + resume (RL weight update lifecycle) flushes cache and
        #    releases/resumes EPD pull pool -> post-resume continuation gets HTTP 503.
        ctrl = EmbeddingCacheController(
            0,
            1,
            None,
            max_pool_size_gb=0.002,
            hidden_dims={Modality.IMAGE: 16},
            all_rank_get=False,
            dtype=torch.bfloat16,
        )
        pull_mgr = _EPDPullCacheManager(
            hf_config=None,
            dtype=torch.bfloat16,
            tp_rank=0,
            gpu_id=0,
            host="127.0.0.1",
            cache_controller=ctrl,
        )
        self.addCleanup(pull_mgr.close)
        runner = SimpleNamespace(
            model=torch.nn.Linear(4, 4),
            req_to_token_pool=SimpleNamespace(req_to_token=torch.ones((2, 4))),
        )
        wu = SchedulerWeightUpdaterManager(
            tp_worker=SimpleNamespace(
                model_runner=runner,
                weight_update_runners=lambda: [("target", runner)],
            ),
            spec_worker=None,
            memory_saver_adapter=SimpleNamespace(
                enabled=False,
                pause=lambda _tag: None,
                resume=lambda _tag: None,
            ),
            flush_cache=lambda **kw: (cache.reset(), True)[-1],
            is_fully_idle=lambda **kw: pull_mgr.is_idle(),
            scheduler=SimpleNamespace(
                pause_state=SimpleNamespace(paused=False),
                disaggregation_mode=DisaggregationMode.NULL,
                request_lists=lambda: {},
                mm_receiver=SimpleNamespace(
                    pull_cache_manager=pull_mgr,
                    _pull_cache_manager=pull_mgr,
                ),
            ),
        )
        cache.prefix_lens["t2-after-rl"] = 9
        with (
            unittest.mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                side_effect=lambda v: [v],
            ),
            unittest.mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_barrier"
            ),
            unittest.mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.torch.get_device_module",
                return_value=SimpleNamespace(synchronize=lambda: None),
            ),
        ):
            rel_out = wu.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
            )
            self.assertTrue(rel_out.success)
            self.assertTrue(ctrl._memory_released)
            wu.resume_memory_occupation(
                ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
            )
            self.assertFalse(ctrl._memory_released)

        r2_rl = _make_turn2_text("t2-after-rl")
        move([r2_rl], sched.waiting_queue)
        adder = _FakePrefillAdder()
        sched._scan_waiting_queue(
            adder,
            ScheduleBatch(reqs=[], batch_is_full=False),
            scan,
            waiting_held_rows=0,
            running_loras=None,
        )
        self.assertEqual(adder.can_run_list, [])
        self.assertEqual(
            aborts_sent.pop()[0].finished_reason["status_code"],
            HTTPStatus.SERVICE_UNAVAILABLE,
        )
        sender_releases.clear()

        # 5) Fully covered prefix (prefix_len=7 >= released_mm_before_pos=7) SUCCEEDS!
        r2_covered = _make_turn2_text("t2-covered")
        cache.prefix_lens["t2-covered"] = 7
        move([r2_covered], sched.waiting_queue)
        adder = _FakePrefillAdder()
        sched._scan_waiting_queue(
            adder,
            ScheduleBatch(reqs=[], batch_is_full=False),
            scan,
            waiting_held_rows=0,
            running_loras=None,
        )
        self.assertEqual([r.rid for r in adder.can_run_list], ["t2-covered"])
        self.assertEqual(aborts_sent, [])
        sched.waiting_queue._leave([r2_covered])

        # 6) Mixed batch: [healthy-1, affected-with-new-epd-pin, healthy-2].
        #    affected request aborts with 503 + releases prefill sender & new EPD pin,
        #    while both healthy requests are admitted and proceed!
        healthy_1 = Req(
            rid="healthy-1",
            origin_input_text="h1",
            origin_input_ids=array("q", [1, 2, 3, 4]),
            sampling_params=SamplingParams(max_new_tokens=2),
            vocab_size=200000,
        )
        healthy_2 = _make_turn2_text("healthy-2-covered")
        cache.prefix_lens["healthy-2-covered"] = 9

        affected = _make_turn2_text("affected-mixed")
        cache.prefix_lens["affected-mixed"] = 3
        pin_released = []
        holder = _CachePinHolder()
        holder.fin = weakref.finalize(holder, lambda: pin_released.append(True))
        new_turn_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(10, 11)],
            model_specific_data={
                EPD_SEG_OWNER_KEY: 0,
                EPD_SEG_HIDDEN_KEY: 16,
                EPD_SEG_DTYPE_KEY: torch.bfloat16,
                EPD_SEG_CACHE_REF_KEY: _PagedCacheEmbeddingRef(ctrl, "ns:new"),
            },
        )
        new_turn_item._epd_slot_holder = holder
        affected.multimodal_inputs = MultimodalInputs(
            mm_items=list(affected.multimodal_inputs.mm_items) + [new_turn_item],
            released_mm_before_pos=7,
        )

        move([healthy_1, affected, healthy_2], sched.waiting_queue)

        adder = _FakePrefillAdder()
        sched._scan_waiting_queue(
            adder,
            ScheduleBatch(reqs=[], batch_is_full=False),
            scan,
            waiting_held_rows=0,
            running_loras=None,
        )
        self.assertEqual(
            [r.rid for r in adder.can_run_list], ["healthy-1", "healthy-2-covered"]
        )
        self.assertEqual(len(aborts_sent), 1)
        self.assertEqual(aborts_sent[0][1].rid, "affected-mixed")
        self.assertEqual(
            aborts_sent[0][0].finished_reason["status_code"],
            HTTPStatus.SERVICE_UNAVAILABLE,
        )
        self.assertEqual(sender_releases, [("affected-mixed", True)])
        self.assertEqual(pin_released, [True])
        self.assertTrue(new_turn_item.model_specific_data[EPD_SEG_RELEASED_KEY])
        self.assertNotIn(EPD_SEG_CACHE_REF_KEY, new_turn_item.model_specific_data)


class TestItem7DpCpTpTopologySegmentedH2DAndIngressBarrier(CustomTestCase):
    def test_dp_attention_rejected_and_zero_capacity_guards_enforced(self):
        # 1) Pull-cache rejects enable_dp_attention with dp_size > 1 on prefill/non-decode,
        #    while allowing TP > 1 (dp_size == 1), decode metadata-only (dp_size > 1),
        #    and legacy Mooncake push (SGLANG_EPD_PULL_CACHE=0).
        with _temp_env(SGLANG_EPD_PULL_CACHE="1"):
            with self.assertRaisesRegex(ValueError, "enable_dp_attention"):
                _run_disagg_hooks(
                    language_only=True,
                    encoder_transfer_backend="mooncake",
                    tp_size=2,
                    attn_dp_size=2,
                )

            cfg_tp = _run_disagg_hooks(
                language_only=True,
                encoder_transfer_backend="mooncake",
                tp_size=4,
                attn_dp_size=1,
            )
            self.assertEqual(cfg_tp.encoder_transfer_backend, "mooncake")

            cfg_decode_dp = _run_disagg_hooks(
                language_only=True,
                encoder_transfer_backend="mooncake",
                tp_size=2,
                attn_dp_size=2,
                disaggregation_mode="decode",
            )
            self.assertEqual(cfg_decode_dp.disaggregation_mode, "decode")

        with _temp_env(SGLANG_EPD_PULL_CACHE="0"):
            cfg_push_dp = _run_disagg_hooks(
                language_only=True,
                encoder_transfer_backend="mooncake",
                tp_size=2,
                attn_dp_size=2,
            )
            self.assertEqual(cfg_push_dp.encoder_transfer_backend, "mooncake")

        # 2) Zero-capacity guards:
        #    - Push encoder (SGLANG_EPD_PULL_CACHE=0) or TCP pull encoder or
        #      MOONCAKE_GPU_SEGMENT_SIZE=0 with explicit MM master and dram_size=0 raises ValueError.
        #    - Pull-cache RDMA encoder with HBM segment (dram_size=0) succeeds.
        #    - Consumer --language-only (enable_mm_global_cache=False) with reader
        #      --mm-global-cache-backend-extra-config succeeds.
        with _temp_env(SGLANG_EPD_PULL_CACHE="0"):
            with self.assertRaisesRegex(ValueError, "0 mounted segment capacity"):
                _run_disagg_hooks(
                    encoder_only=True,
                    encoder_transfer_backend="mooncake",
                    enable_mm_global_cache=True,
                    mm_global_cache_mooncake_master="127.0.0.1:50051",
                    mm_global_cache_dram_size=None,
                )

        with _temp_env(SGLANG_EPD_PULL_CACHE="1"):
            with self.assertRaisesRegex(ValueError, "0 mounted segment capacity"):
                _run_disagg_hooks(
                    encoder_only=True,
                    encoder_transfer_backend="mooncake",
                    enable_mm_global_cache=True,
                    mm_global_cache_mooncake_master="127.0.0.1:50051",
                    mm_global_cache_dram_size=None,
                    mm_global_cache_backend_extra_config='{"protocol":"tcp"}',
                )

            cfg_consumer = _run_disagg_hooks(
                language_only=True,
                encoder_transfer_backend="mooncake",
                enable_mm_global_cache=False,
                mm_global_cache_backend_extra_config='{"ib_device":"mlx5_0"}',
            )
            self.assertFalse(cfg_consumer.enable_mm_global_cache)

        with _temp_env(
            SGLANG_EPD_PULL_CACHE="1",
            MOONCAKE_GPU_SEGMENT_SIZE="0",
        ):
            with self.assertRaisesRegex(ValueError, "0 mounted segment capacity"):
                _run_disagg_hooks(
                    encoder_only=True,
                    encoder_transfer_backend="mooncake",
                    enable_mm_global_cache=True,
                    mm_global_cache_mooncake_master="127.0.0.1:50051",
                    mm_global_cache_dram_size=None,
                )

        # Runtime MooncakePullCachePipeline.from_encoder guard when mount_gpu_segment returns 0
        # without a DRAM donor, closing the store cleanly.
        enter_scope(self, published_topology())
        closed_stores: list[bool] = []
        fake_zero_store = SimpleNamespace(
            register_buffer=lambda _b: True,
            unregister_buffer=lambda _b: True,
            mount_gpu_segment=lambda device=None: 0,
            unmount_gpu_segment=lambda release_tensor=True: True,
            close=lambda: closed_stores.append(True),
        )
        fake_enc = _HarnessMMEncoder(
            identity_processor=None,
            model_config=None,
            gpu_id=0,
            _embedding_dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )
        zero_args = ServerArgs(
            model_path="/tmp/fake-model",
            skip_server_warmup=True,
            encoder_only=True,
            encoder_transfer_backend="mooncake",
            enable_mm_global_cache=True,
            mm_global_cache_mooncake_master="127.0.0.1:50051",
        )
        with (
            get_context().override_server_args(
                encoder_only=True,
                encoder_transfer_backend="mooncake",
                enable_mm_global_cache=True,
                mm_global_cache_backend="mooncake",
                mm_global_cache_mooncake_master="127.0.0.1:50051",
            ),
            envs.SGLANG_EPD_PULL_CACHE.override(True),
            unittest.mock.patch(
                "sglang.srt.disaggregation.encoder.pull_pipeline.EmbeddingStoreFactory.create_backend",
                return_value=fake_zero_store,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "0 B of GPU HBM"):
                MooncakePullCachePipeline.from_encoder(
                    fake_enc, zero_args, identity_processor=None
                )
        self.assertEqual(closed_stores, [True])

    def test_receiver_zmq_skip_reader_ib_device_and_256bit_artifact_keys_parity(self):
        enter_scope(self, published_topology())
        hf_cfg = SimpleNamespace(model_type="minimax_m3")

        # 1) MMReceiverHTTP skips ZMQ context creation in pull-cache mode, rejects
        #    enable_dp_attention (dp_size > 1), and creates/cleans up ZMQ contexts in legacy push.
        pull_args = ServerArgs(
            model_path="/tmp/fake-model",
            skip_server_warmup=True,
            language_only=True,
            encoder_transfer_backend="mooncake",
            encoder_urls=["http://127.0.0.1:30100"],
        )
        dp_args = ServerArgs(
            model_path="/tmp/fake-model",
            skip_server_warmup=True,
            language_only=True,
            encoder_transfer_backend="mooncake",
            encoder_urls=["http://127.0.0.1:30100"],
            tp_size=2,
            attn_dp_size=2,
        )
        with (
            get_context().override_server_args(
                device="cpu",
                language_only=True,
                encoder_transfer_backend="mooncake",
                encoder_urls=["http://127.0.0.1:30100"],
                disaggregation_mode="null",
            ),
            unittest.mock.patch.object(
                er.MMReceiverHTTP,
                "_init_mm_processor",
                lambda self, *a, **k: setattr(
                    self, "mm_processor", _MiniMaxStubProcessor()
                ),
            ),
            unittest.mock.patch.object(
                er, "get_mooncake_transfer_engine", return_value=object()
            ),
        ):
            with envs.SGLANG_EPD_PULL_CACHE.override(True):
                with self.assertRaisesRegex(ValueError, "enable_dp_attention"):
                    er.MMReceiverHTTP(dp_args, dtype=torch.bfloat16, hf_config=hf_cfg)

                recv_pull = er.MMReceiverHTTP(
                    pull_args, dtype=torch.bfloat16, hf_config=hf_cfg
                )
                self.assertTrue(recv_pull._use_pull_cache)
                self.assertIsNone(recv_pull.context)
                self.assertIsNone(recv_pull.scheduler_context)
                recv_pull.close()
                recv_pull.close()  # idempotent

            with envs.SGLANG_EPD_PULL_CACHE.override(False):
                recv_push = er.MMReceiverHTTP(
                    pull_args, dtype=torch.bfloat16, hf_config=hf_cfg
                )
                self.assertFalse(recv_push._use_pull_cache)
                self.assertIsNotNone(recv_push.context)
                self.assertIsNotNone(recv_push.scheduler_context)
                recv_push.close()
                self.assertIsNone(recv_push.context)
                self.assertIsNone(recv_push.scheduler_context)

        # 2) _EPDPullCacheManager._create_mooncake_store resolves reader IB device
        #    without reading MOONCAKE_DEVICE, clears device_name on TCP, and sets
        #    require_memcpy_disabled=False.
        reader_args = ServerArgs(
            model_path="/tmp/fake-model",
            skip_server_warmup=True,
            language_only=True,
            mm_global_cache_backend_extra_config='{"ib_device":{"0":"mlx5_2","1":"mlx5_3"}}',
        )
        ctrl = EmbeddingCacheController(
            0,
            1,
            None,
            max_pool_size_gb=0.002,
            hidden_dims={Modality.IMAGE: 16},
            all_rank_get=False,
            dtype=torch.bfloat16,
        )
        mgr = _EPDPullCacheManager(
            hf_config=None,
            dtype=torch.bfloat16,
            tp_rank=0,
            gpu_id=1,
            host="10.0.0.9",
            server_args=reader_args,
            cache_controller=ctrl,
        )
        self.addCleanup(mgr.close)
        captured_store_calls: list[tuple[dict, bool]] = []

        def _fake_store(*, storage_config, require_memcpy_disabled=True):
            captured_store_calls.append(
                (dict(storage_config), bool(require_memcpy_disabled))
            )
            return SimpleNamespace(close=lambda: None)

        with (
            _temp_env(MOONCAKE_DEVICE="legacy_wrong_nic"),
            unittest.mock.patch(
                "sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store.MooncakeEmbeddingStore",
                side_effect=_fake_store,
            ),
        ):
            mgr._create_mooncake_store(
                {
                    "master_server_address": "127.0.0.1:50051",
                    "protocol": "rdma",
                    "device_name": "encoder_nic",
                }
            )
            mgr._create_mooncake_store(
                {
                    "master_server_address": "127.0.0.1:50051",
                    "protocol": "tcp",
                    "device_name": "encoder_nic",
                }
            )

        self.assertEqual(len(captured_store_calls), 2)
        rdma_cfg, rdma_req_memcpy = captured_store_calls[0]
        tcp_cfg, tcp_req_memcpy = captured_store_calls[1]
        self.assertFalse(rdma_req_memcpy)
        self.assertEqual(rdma_cfg["device_name"], "mlx5_3")
        self.assertEqual(rdma_cfg["global_segment_size"], 0)
        self.assertFalse(tcp_req_memcpy)
        self.assertEqual(tcp_cfg["device_name"], "")

        # 3) Full 256-bit artifact_keys parity between Encoder ticket -> Prefill
        #    build_epd_image_output and Decode build_epd_image_output.
        raw_bytes = b"minimax-256bit-identity-parity-image"
        full_sha = "sha256:" + hashlib.sha256(raw_bytes).hexdigest()
        h64 = int.from_bytes(hashlib.sha256(raw_bytes).digest()[:8], "big")

        def _ident_with_key(_item, content_hash=None):
            plan = SimpleNamespace(key=full_sha, item_hash=h64, grid=(1, 4, 4))
            return (raw_bytes, plan, [1, 4, 4], h64)

        def _preproc_with_key(_snap, _plan):
            return (
                torch.ones((4, 16), dtype=torch.bfloat16),
                torch.tensor([[1, 4, 4]]),
            )

        enc, _, _, _ = self._make_pull_encoder_and_pipeline_for_parity(
            identity_fn=_ident_with_key,
            preprocess_fn=_preproc_with_key,
        )
        ticket = asyncio.run(
            enc.encode_cache_only_request(
                {
                    "req_id": "ak-parity",
                    "modality": "image",
                    "mm_items": ["http://example.invalid/parity.png"],
                    "cache_only": True,
                },
                Modality.IMAGE,
            )
        )
        self.assertEqual(ticket["artifact_keys"], [full_sha])
        parsed_ticket = validate_epd_pull_ticket(
            ticket,
            expected_item_count=1,
            spatial_merge_size=2,
            expected_dtype=torch.bfloat16,
            expected_embedding_dim=16,
            expected_weight_version="v1",
        )
        self.assertEqual(parsed_ticket.artifact_keys, [full_sha])

        proc = _MiniMaxStubProcessor()
        prompt_ids = [11, IMG_TOK, 22]
        grids_t = torch.tensor(parsed_ticket.grids, dtype=torch.long)
        prefill_out = proc.build_epd_image_output(
            prompt_ids,
            grids=grids_t,
            item_hashes=parsed_ticket.item_hashes,
            artifact_keys=parsed_ticket.artifact_keys,
            cache_keys=parsed_ticket.cache_keys,
            owners=[0],
            weight_version=parsed_ticket.weight_version,
            hidden_size=parsed_ticket.embedding_dim,
            dtype=torch.bfloat16,
        )
        decode_out = proc.build_epd_image_output(
            prompt_ids,
            grids=grids_t,
            item_hashes=parsed_ticket.item_hashes,
            artifact_keys=[full_sha],
        )
        prefill_in = MultimodalInputs.from_processor_output(prefill_out)
        decode_in = MultimodalInputs.from_processor_output(decode_out)
        self.assertEqual(
            list(prefill_out.padded_input_ids),
            list(decode_out.padded_input_ids),
        )
        self.assertEqual(
            prefill_in.mm_items[0].pad_value,
            decode_in.mm_items[0].pad_value,
        )
        self.assertEqual(
            prefill_in.mm_items[0].pad_values,
            decode_in.mm_items[0].pad_values,
        )
        self.assertIsNotNone(prefill_in.mm_items[0].identity)
        self.assertEqual(
            prefill_in.mm_items[0].identity,
            decode_in.mm_items[0].identity,
        )

    def _make_pull_encoder_and_pipeline_for_parity(self, *, identity_fn, preprocess_fn):
        return TestItem3ContentIdentityNamespaceRotationAndTicketValidation._make_pull_encoder_and_pipeline(
            self,
            identity_fn=identity_fn,
            preprocess_fn=preprocess_fn,
        )

    def test_segmented_h2d_sole_owner_broadcast_and_multi_owner_all_gather(self):
        port = find_available_port(29650)
        fork_ranks(_segmented_h2d_worker, args=(port,), nprocs=2)
        # Verify mark_epd_slots_read records a CUDA event on GPU and is a safe no-op on CPU.
        holder = _CachePinHolder()
        holder.last_use = [None]
        it = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(0, 1)],
            model_specific_data={EPD_SEG_OWNER_KEY: 0},
        )
        it._epd_slot_holder = holder
        mark_epd_slots_read([MultimodalInputs(mm_items=[it])])
        if torch.cuda.is_available():
            self.assertIsInstance(holder.last_use[0], torch.cuda.Event)
        else:
            self.assertIsNone(holder.last_use[0])

    def test_epd_pull_status_req_acts_as_scheduler_linker_ingress_barrier(self):
        enter_scope(self, published_topology())
        events: list[str] = []
        r_ok = Req(
            rid="pull-ok",
            origin_input_text="ok",
            origin_input_ids=[1, 2, 3],
            sampling_params=SamplingParams(max_new_tokens=1),
            vocab_size=1000,
        )
        r_ok.epd_mm_ready = False
        r_fail = Req(
            rid="pull-l2-miss",
            origin_input_text="fail",
            origin_input_ids=[1, 2, 3],
            sampling_params=SamplingParams(max_new_tokens=1),
            vocab_size=1000,
        )
        r_fail.epd_mm_ready = False

        waiting_queue = IndexedReqList(
            ListKind.WAITING,
            abort=lambda *a, **k: None,
            track_predicate=lambda _req: False,
        )
        aborts_sent: list[tuple] = []
        retirer = RequestRetirer(
            tree_cache=_ScriptedPrefixCache(),
            beam_coordinator=SimpleNamespace(retire_group=lambda _req: None),
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=SimpleNamespace(release=lambda _req: None),
            send_abort_output=lambda abort_req, req: aborts_sent.append(
                (abort_req, req)
            ),
            stream_output=lambda reqs, _lp: None,
        )

        sched = _HarnessScheduler(
            _disaggregation_mode=DisaggregationMode.PREFILL,
            mm_feature_receive_budget=None,
            rust_server=None,
            waiting_queue=waiting_queue,
            disagg_prefill_bootstrap_queue=SimpleNamespace(
                queue=[],
                room_waiters=[],
            ),
            request_retirer=retirer,
            release_prefill_sender=lambda req, abort_sender=False: events.append(
                f"release_sender:{req.rid}:{abort_sender}"
            ),
            _linker_ingress_pending=[("pending",)],
        )

        def _flush():
            events.append("flush_linker_ingress")
            sched._linker_ingress_pending = []
            move([r_ok, r_fail], waiting_queue)

        sched._flush_linker_ingress_batch = _flush
        sched._request_dispatcher = lambda req: (
            events.append("dispatch_epd_status"),
            sched.handle_epd_pull_status(req),
        )[-1]

        status_req = EPDPullStatusReq(
            ready_rids=["pull-ok"],
            abort_items=[
                (
                    "pull-l2-miss",
                    "EPD cache pull Mooncake L2 miss",
                    int(HTTPStatus.SERVICE_UNAVAILABLE),
                )
            ],
        )
        sched._process_input_request(status_req)

        # Linker ingress batch MUST flush BEFORE handle_epd_pull_status runs!
        self.assertEqual(events[:2], ["flush_linker_ingress", "dispatch_epd_status"])
        self.assertIn("release_sender:pull-l2-miss:True", events)
        self.assertTrue(r_ok.epd_mm_ready)
        self.assertIn(r_ok, waiting_queue)
        self.assertNotIn(r_fail, waiting_queue)
        self.assertEqual(len(aborts_sent), 1)
        self.assertEqual(
            aborts_sent[0][0].finished_reason["status_code"],
            HTTPStatus.SERVICE_UNAVAILABLE,
        )


if __name__ == "__main__":
    unittest.main()
