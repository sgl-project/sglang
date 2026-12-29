from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import hashlib
import itertools
import logging
import os
import threading
import time
from collections import OrderedDict
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

import msgspec
import torch

import sglang.srt.disaggregation.encoder.server as server_module
from sglang.srt.constants import is_health_check_request
from sglang.srt.disaggregation.encoder.effective_mode import (
    EPD_PULL_PROTOCOL_VERSION,
    build_epd_mm_processor,
    canonical_embedding_dtype,
    read_explicit_mm_global_cache_master,
    validate_active_pull_cache_encoder_mm_store,
)
from sglang.srt.disaggregation.encoder.gpu_staging_ring import EncoderGpuStagingRing
from sglang.srt.disaggregation.encoder.preprocessor import (
    EncoderPreprocessor,
    _convert,
)
from sglang.srt.disaggregation.encoder.server import (
    BadRequestError,
    InternalError,
    MMError,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.mem_cache.embedding_store import EmbeddingStoreFactory
from sglang.srt.mem_cache.storage.mooncake_store.mm_cache_config import (
    is_mm_dram_donor_enabled,
    resolve_mm_global_cache_store_kwargs,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_model, get_server_args, get_serving

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.disaggregation.encoder.server import MMEncoder
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

_UNSET = object()


class _IdentifiedImage(msgspec.Struct, frozen=True):
    grid: Tuple[int, ...]
    item_hash: int
    artifact_key: Optional[str] = None
    snapshot: Any = None
    plan: Any = None


class _VitMissItem(msgspec.Struct):
    key: str
    pixel_values: torch.Tensor
    grid: torch.Tensor
    token_count: int
    future: asyncio.Future
    decode_sem: asyncio.Semaphore
    gen_lease: Any = None


def build_identity_processor(
    server_args: Optional[ServerArgs],
    hf_or_model_config: Any,
    *,
    model_config: Optional[ModelConfig] = None,
):
    """Build the SGLang multimodal processor when it supports epd_image_identity."""
    from sglang.srt.configs.model_config import ModelConfig as _ModelConfig
    from sglang.srt.managers.multimodal_processor import (
        get_mm_processor_cls,
        import_processors,
    )
    from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor

    if isinstance(hf_or_model_config, _ModelConfig):
        resolved_model_config = hf_or_model_config
        hf_config = resolved_model_config.hf_config
    else:
        resolved_model_config = model_config
        if resolved_model_config is None and hasattr(hf_or_model_config, "hf_config"):
            resolved_model_config = hf_or_model_config
            hf_config = resolved_model_config.hf_config
        else:
            hf_config = hf_or_model_config

    if hf_config is None:
        return None

    import_processors("sglang.srt.multimodal.processors")
    cls = get_mm_processor_cls(hf_config, resolved_model_config)
    if (
        cls is None
        or cls.epd_image_identity is BaseMultimodalProcessor.epd_image_identity
    ):
        return None

    eff_sa = server_args
    if eff_sa is None:
        try:
            eff_sa = get_server_args()
        except Exception:
            eff_sa = None

    return build_epd_mm_processor(
        eff_sa,
        hf_config,
        tokenizer_path=get_serving().tokenizer_path or get_model().model_path,
        skip_mm_pool=True,
        model_config=resolved_model_config,
    )


def resolve_encoder_global_cache_store_kwargs(
    backend_name: str,
    server_args: Optional[ServerArgs],
    *,
    gpu_id: int = 0,
    zero_global_segment: bool = False,
    require_explicit_master: bool = False,
) -> Dict[str, Any]:
    """Resolve EmbeddingStore kwargs for an encoder global cache backend."""
    if backend_name != "mooncake":
        return {}

    eff_sa = server_args
    if eff_sa is None:
        try:
            eff_sa = get_server_args()
        except Exception:
            eff_sa = None

    mm_cfg = server_module.get_mm()
    if require_explicit_master:
        validate_active_pull_cache_encoder_mm_store(
            eff_sa or mm_cfg,
            enable_mm_global_cache=mm_cfg.enable_mm_global_cache,
            mm_global_cache_backend=backend_name,
        )

    if eff_sa is not None or bool(read_explicit_mm_global_cache_master(mm_cfg)):
        return resolve_mm_global_cache_store_kwargs(
            eff_sa if eff_sa is not None else mm_cfg,
            gpu_id=gpu_id,
            zero_global_segment=zero_global_segment,
        )

    backend_kwargs: Dict[str, Any] = {}
    if not (envs.MOONCAKE_DEVICE.is_set() and envs.MOONCAKE_DEVICE.get()):
        ib_cfg = server_module.get_disagg().disaggregation_ib_device
        if ib_cfg:
            from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
                get_ib_devices_for_gpu,
            )

            try:
                resolved_ib = get_ib_devices_for_gpu(str(ib_cfg).strip(), gpu_id)
            except ValueError:
                resolved_ib = ""
            if resolved_ib:
                backend_kwargs["device_name"] = resolved_ib
    return backend_kwargs


class MooncakePullCachePipeline:
    """Pipelined TP=1 Mooncake pull-cache execution engine owned by ``MMEncoder``.

    Encapsulates header-first image identification, data-URI header caching,
    immutable media snapshot retention across store misses, generation-drained
    weight-version namespace capture, single-flight store miss deduplication,
    dynamic ViT micro-batching on a dedicated GPU worker thread, pre-registered
    staging buffer + HBM segment ownership, and clean anti-UAF RDMA teardown.
    """

    def __init__(
        self,
        encoder: MMEncoder,
        *,
        identity_processor: Any = None,
        embedding_store: Any = None,
        staging_ring: Optional[EncoderGpuStagingRing] = None,
    ) -> None:
        self.encoder = encoder
        self.identity_processor = identity_processor
        self.embedding_store = embedding_store
        self.staging_ring = staging_ring

        self._store_lookup_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=int(
                os.environ.get("SGLANG_ENCODER_STORE_LOOKUP_WORKERS", "16")
            ),
            thread_name_prefix="enc-store-exist",
        )
        self._store_put_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=int(os.environ.get("SGLANG_ENCODER_STORE_PUT_WORKERS", "8")),
            thread_name_prefix="enc-store-put",
        )
        self._vit_gpu_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="enc-vit-gpu",
        )
        self._data_uri_id_cache: OrderedDict[
            bytes, Tuple[Tuple[int, ...], int, Optional[str]]
        ] = OrderedDict()
        self._data_uri_id_lock = threading.Lock()
        self._data_uri_id_cache_cap = int(
            os.environ.get("SGLANG_ENCODER_DATA_URI_ID_CACHE_SIZE", "32768")
        )
        self._max_vit_batch_images = max(
            1, int(os.environ.get("SGLANG_ENCODER_VIT_MAX_BATCH_IMAGES", "16"))
        )
        self._max_vit_batch_tokens = max(
            4096, int(os.environ.get("SGLANG_ENCODER_VIT_MAX_BATCH_TOKENS", "36864"))
        )
        self._max_cache_only_inflight = max(
            4, int(envs.SGLANG_ENCODER_CACHE_ONLY_MAX_INFLIGHT.get())
        )
        self._max_decoded_misses = max(
            self._max_vit_batch_images,
            int(os.environ.get("SGLANG_ENCODER_VIT_MAX_DECODED_MISSES", "32")),
        )
        self._inflight_miss_futs: Dict[str, asyncio.Future] = {}
        self._vit_miss_queue: Optional[asyncio.Queue[_VitMissItem]] = None
        self._vit_miss_queue_loop: Optional[asyncio.AbstractEventLoop] = None
        self._cache_only_http_sem: Optional[asyncio.Semaphore] = None
        self._miss_decode_sem: Optional[asyncio.Semaphore] = None
        self._vit_worker_task: Optional[asyncio.Task] = None
        self._peeked_vit_item: Optional[_VitMissItem] = None
        self._store_put_tasks: Set[asyncio.Task] = set()
        self._active_cache_only_reqs = 0
        self._active_vit_forwards = 0
        self._current_vit_forward_started_at: Optional[float] = None
        self._closed = False

    @classmethod
    def from_encoder(
        cls,
        encoder: MMEncoder,
        server_args: Optional[ServerArgs] = None,
        *,
        identity_processor: Any = _UNSET,
    ) -> MooncakePullCachePipeline:
        mm_cfg = server_module.get_mm()
        eff_cfg = server_args if server_args is not None else mm_cfg
        validate_active_pull_cache_encoder_mm_store(
            eff_cfg,
            enable_mm_global_cache=mm_cfg.enable_mm_global_cache,
            mm_global_cache_backend=mm_cfg.mm_global_cache_backend,
        )

        if identity_processor is _UNSET:
            if encoder.identity_processor is not None:
                resolved_processor = encoder.identity_processor
            elif encoder.model_config is not None:
                resolved_processor = build_identity_processor(
                    server_args, encoder.model_config
                )
            else:
                resolved_processor = None
        else:
            resolved_processor = identity_processor

        if resolved_processor is not None:
            logger.info(
                "Identity-first image encode enabled (%s)",
                type(resolved_processor).__name__,
            )

        backend_name = mm_cfg.mm_global_cache_backend
        backend_kwargs = resolve_encoder_global_cache_store_kwargs(
            backend_name,
            server_args,
            gpu_id=encoder.gpu_id,
            zero_global_segment=True,
            require_explicit_master=True,
        )
        embedding_store = EmbeddingStoreFactory.create_backend(
            backend_name, **backend_kwargs
        )
        staging_ring: Optional[EncoderGpuStagingRing] = None
        try:
            # Allocate the fixed pre-registered staging buffer first so
            # mount_gpu_segment() sizes its free-HBM Mooncake segment from
            # remaining available VRAM.
            staging_ring = EncoderGpuStagingRing(
                embedding_store=embedding_store,
                dtype=encoder.embedding_dtype,
                device=encoder.device,
            )
            mounted_hbm = 0
            if hasattr(embedding_store, "mount_gpu_segment"):
                mounted_hbm = int(
                    embedding_store.mount_gpu_segment(device=encoder.device) or 0
                )
            if (
                backend_name == "mooncake"
                and mounted_hbm <= 0
                and not is_mm_dram_donor_enabled(eff_cfg)
            ):
                raise RuntimeError(
                    "Mooncake pull-cache encoder mounted 0 B of GPU HBM (e.g. "
                    "insufficient free VRAM headroom or non-RDMA protocol) and "
                    "--mm-global-cache-dram-size is unset or 0; refusing to start "
                    "with 0 cache capacity. Configure --mm-global-cache-dram-size "
                    "or free GPU VRAM."
                )
        except BaseException:
            ring_closed = True
            if staging_ring is not None:
                try:
                    ring_closed = staging_ring.close() is not False
                except Exception:
                    ring_closed = False
            if ring_closed and hasattr(embedding_store, "close"):
                try:
                    embedding_store.close()
                except Exception:
                    logger.warning(
                        "Failed to close encoder embedding_store after init error",
                        exc_info=True,
                    )
            raise

        return cls(
            encoder,
            identity_processor=resolved_processor,
            embedding_store=embedding_store,
            staging_ring=staging_ring,
        )

    async def run_on_vit_thread(self, fn, *args):
        """Execute a synchronous callable on the dedicated ViT GPU worker thread."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._vit_gpu_executor, fn, *args)

    def _grid_token_count(self, grid) -> int:
        merge = int(self.identity_processor.spatial_merge_size)
        return (int(grid[0]) * int(grid[1]) * int(grid[2])) // (merge * merge)

    def _forward_preprocessed(self, outputs, token_counts):
        """Run one batched ViT forward over preprocessed (pixel_values, grid) pairs."""
        if not outputs:
            return []
        item = MultimodalDataItem.from_dict(
            {
                "modality": Modality.IMAGE,
                "feature": _convert(torch.cat([f for f, _ in outputs], dim=0)),
            }
        )
        item.set(
            "image_grid_thw", torch.cat([g.reshape(-1, 3) for _, g in outputs], dim=0)
        )
        target = (
            self.encoder.model.thinker
            if hasattr(self.encoder.model, "thinker")
            else self.encoder.model
        )
        forward_start = time.perf_counter()
        with self.encoder.model_forward_lock, torch.inference_mode():
            embedding = target.get_image_feature([item])
            embedding = embedding.reshape(-1, embedding.shape[-1])
        self.encoder.record_model_forward(
            time.perf_counter() - forward_start, modality="image"
        )
        return self.encoder.slice_embedding(embedding, token_counts)

    def can_health_probe(self, modality: Modality) -> bool:
        return modality == Modality.IMAGE and self.identity_processor is not None

    def is_vit_stalled(self, max_stall_s: float) -> bool:
        started_at = self._current_vit_forward_started_at
        return started_at is not None and (time.monotonic() - started_at) > max_stall_s

    def is_busy(self) -> bool:
        if self._active_cache_only_reqs > 0 or self._active_vit_forwards > 0:
            return True
        if self._inflight_miss_futs or self._store_put_tasks:
            return True
        if self._peeked_vit_item is not None:
            return True
        if self._vit_miss_queue is not None and not self._vit_miss_queue.empty():
            return True
        return False

    def export_store_config(self) -> Optional[dict]:
        store = self.embedding_store
        if store is not None and hasattr(store, "export_client_config"):
            return store.export_client_config()
        return None

    def close(self) -> bool:
        """Stop background work/executors and tear down RDMA buffers in strict anti-UAF order.

        Returns True iff every RDMA unmount, staging drain/unregister, and store
        close completed safely. Retains live buffer/store references whenever an
        earlier step fails so backing memory cannot be freed under active RDMA.
        """
        if self._closed:
            return True
        if self._vit_worker_task is not None and not self._vit_worker_task.done():
            self._vit_worker_task.cancel()
        self._vit_gpu_executor.shutdown(wait=True, cancel_futures=True)
        self._store_put_executor.shutdown(wait=True, cancel_futures=False)
        self._store_lookup_executor.shutdown(wait=False, cancel_futures=True)
        for task in list(self._store_put_tasks):
            if not task.done():
                task.cancel()

        # Strict anti-UAF RDMA teardown order:
        # 1) Unmount GPU HBM segment while backing tensor stays alive
        # 2) Drain staging buffer PUTs & unregister staging MR
        # 3) Close embedding_store (which then frees the HBM backing tensor)
        store = self.embedding_store
        ring = self.staging_ring
        unmount_ok = True
        if store is not None and hasattr(store, "unmount_gpu_segment"):
            try:
                res = store.unmount_gpu_segment(release_tensor=False)
                unmount_ok = res is not False
            except Exception:
                unmount_ok = False
                logger.warning(
                    "Failed to unmount encoder GPU HBM segment during close()",
                    exc_info=True,
                )

        ring_ok = True
        if ring is not None:
            try:
                res = ring.close()
                ring_ok = res is not False
            except Exception:
                ring_ok = False
                logger.warning(
                    "Failed to close encoder staging_ring during close()",
                    exc_info=True,
                )
            if ring_ok:
                self.staging_ring = None

        if not (unmount_ok and ring_ok):
            return False

        store_ok = True
        if store is not None and hasattr(store, "close"):
            try:
                res = store.close()
                store_ok = res is not False
            except Exception:
                store_ok = False
                logger.warning(
                    "Failed to close encoder embedding_store during close()",
                    exc_info=True,
                )
        if store_ok:
            self.embedding_store = None
            self._closed = True
        return store_ok

    def _identify_image(self, item: Any):
        content_hash = item.get("content_hash") if isinstance(item, dict) else None
        try:
            return self.identity_processor.epd_image_identity(item, content_hash)
        except ValueError as e:
            raise BadRequestError(str(e)) from e

    def _identify_one_fast_sync(self, item: Any) -> Optional[_IdentifiedImage]:
        digest: Optional[bytes] = None
        is_data_uri = isinstance(item, str) and item.startswith("data:")
        if is_data_uri and self._data_uri_id_cache_cap > 0:
            digest = hashlib.blake2b(
                item.encode("ascii", errors="ignore"), digest_size=20
            ).digest()
            with self._data_uri_id_lock:
                hit = self._data_uri_id_cache.get(digest)
                if hit is not None:
                    self._data_uri_id_cache.move_to_end(digest)
                    return _IdentifiedImage(
                        grid=hit[0], item_hash=hit[1], artifact_key=hit[2]
                    )

        ident = self._identify_image(item)
        if ident is None:
            return None
        snap, cfg, grid, item_hash = ident
        grid_tuple = tuple(int(x) for x in grid)
        hash_int = int(item_hash)
        raw_ak = getattr(cfg, "key", None)
        artifact_key = str(raw_ak) if isinstance(raw_ak, str) and raw_ak else None
        if digest is not None:
            with self._data_uri_id_lock:
                self._data_uri_id_cache[digest] = (grid_tuple, hash_int, artifact_key)
                self._data_uri_id_cache.move_to_end(digest)
                while len(self._data_uri_id_cache) > self._data_uri_id_cache_cap:
                    self._data_uri_id_cache.popitem(last=False)
            # Inline data URIs are immutable strings; retain no extra copy in L1,
            # while still passing the already-parsed snapshot/plan for this call.
        return _IdentifiedImage(
            grid=grid_tuple,
            item_hash=hash_int,
            artifact_key=artifact_key,
            snapshot=snap,
            plan=cfg,
        )

    def _identify_chunk_fast_sync(
        self, items: List[Any]
    ) -> List[Optional[_IdentifiedImage]]:
        return [self._identify_one_fast_sync(it) for it in items]

    def _decode_and_verify_sync(
        self,
        raw_leaf: Any,
        expected_grid: Optional[Tuple[int, ...]] = None,
        *,
        expected_item_hash: Optional[int] = None,
        retained_snapshot: Any = None,
        retained_plan: Any = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...]]:
        if retained_snapshot is not None and retained_plan is not None:
            snap = retained_snapshot
            cfg = retained_plan
            plan_hash = (
                cfg.item_hash
                if hasattr(cfg, "item_hash") and cfg.item_hash is not None
                else None
            )
            if (
                expected_item_hash is not None
                and plan_hash is not None
                and int(plan_hash) != int(expected_item_hash)
            ):
                raise BadRequestError(
                    "Image content identity mismatch on retained snapshot "
                    f"(expected {int(expected_item_hash):x}, got {int(plan_hash):x})"
                )
            target_grid = (
                tuple(int(x) for x in cfg.grid)
                if expected_grid is None and hasattr(cfg, "grid")
                else (None if expected_grid is None else tuple(expected_grid))
            )
        else:
            ident = self._identify_image(raw_leaf)
            if ident is None:
                raise BadRequestError(
                    "cache_only EPD encode failed to reload image media on store miss"
                )
            snap, cfg, grid_re, item_hash_re = ident
            header_grid = tuple(int(x) for x in grid_re)
            target_grid = header_grid if expected_grid is None else tuple(expected_grid)
            if header_grid != target_grid:
                raise BadRequestError(
                    f"Reloaded image grid {list(header_grid)} differs from "
                    f"initial header grid {list(target_grid)}"
                )
            if expected_item_hash is not None and int(item_hash_re) != int(
                expected_item_hash
            ):
                raise BadRequestError(
                    "Image content changed during cache-miss reload "
                    f"(expected hash {int(expected_item_hash):x}, "
                    f"got {int(item_hash_re):x})"
                )

        pixel_values, grid = self.identity_processor.epd_preprocess_image(snap, cfg)
        actual_grid = tuple(int(x) for x in grid.reshape(-1).tolist())
        if target_grid is not None and actual_grid != target_grid:
            raise InternalError(
                f"Image grid {list(actual_grid)} differs from the header prediction "
                f"{list(target_grid)}"
            )
        return pixel_values, grid, actual_grid

    def _ensure_vit_batch_worker(self, loop: asyncio.AbstractEventLoop) -> None:
        if (
            self._vit_miss_queue is None
            or self._vit_miss_queue_loop is not loop
            or self._vit_worker_task is None
            or self._vit_worker_task.done()
        ):
            self._vit_miss_queue = asyncio.Queue()
            self._vit_miss_queue_loop = loop
            self._cache_only_http_sem = asyncio.Semaphore(self._max_cache_only_inflight)
            self._miss_decode_sem = asyncio.Semaphore(self._max_decoded_misses)
            self._peeked_vit_item = None
            self._vit_worker_task = loop.create_task(self._vit_batch_worker_loop())

    async def _produce_missing_store_key(
        self,
        key: str,
        raw_leaf: Any,
        ident: _IdentifiedImage,
        token_count: int,
        fut: asyncio.Future,
        gen_lease: Any,
    ) -> None:
        loop = asyncio.get_running_loop()
        self._ensure_vit_batch_worker(loop)
        assert self._miss_decode_sem is not None
        sem = self._miss_decode_sem
        acquired = False
        enqueued = False
        try:
            await sem.acquire()
            acquired = True
            decode_fn = functools.partial(
                self._decode_and_verify_sync,
                raw_leaf,
                ident.grid,
                expected_item_hash=ident.item_hash,
                retained_snapshot=ident.snapshot,
                retained_plan=ident.plan,
            )
            del raw_leaf, ident
            pixel_values, grid, _ = await loop.run_in_executor(
                self.encoder.preprocessor.preproc_executor,
                decode_fn,
            )
            assert self._vit_miss_queue is not None
            self._vit_miss_queue.put_nowait(
                _VitMissItem(
                    key=key,
                    pixel_values=pixel_values,
                    grid=grid,
                    token_count=token_count,
                    future=fut,
                    decode_sem=sem,
                    gen_lease=gen_lease,
                )
            )
            enqueued = True
        except BaseException as exc:
            if acquired and not enqueued:
                sem.release()
            self.encoder._release_encode_generation(gen_lease)
            self._inflight_miss_futs.pop(key, None)
            err = (
                exc
                if isinstance(exc, MMError)
                else MMError(
                    f"Preprocess failed for {key}: {exc}",
                    code=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
            )
            if not fut.done():
                fut.set_exception(err)

    def _run_vit_and_stage_sync(self, batch: List[_VitMissItem]):
        dev = self.encoder.device
        if isinstance(dev, torch.device) and dev.type == "cuda":
            torch.cuda.set_device(dev)
        keys = [item.key for item in batch]
        outputs = [(item.pixel_values, item.grid) for item in batch]
        token_counts = [item.token_count for item in batch]

        vit_slices = self._forward_preprocessed(outputs, token_counts)
        ring = self.staging_ring
        if ring is None:
            raise MMError(
                "Encoder staging_ring closed during ViT stage",
                code=HTTPStatus.SERVICE_UNAVAILABLE,
            )
        staged = ring.stage_and_prepare_put(keys, vit_slices)
        del vit_slices, outputs
        return staged

    async def _complete_store_put_batch(
        self,
        staged,
        batch_key_futs: List[Tuple[str, asyncio.Future, Any]],
    ) -> None:
        loop = asyncio.get_running_loop()
        ring = self.staging_ring
        try:
            if ring is None:
                stage_ok = False
            else:
                stage_ok = await asyncio.wait_for(
                    loop.run_in_executor(
                        self._store_put_executor,
                        lambda: ring.finish_staged_put(staged, skip_exist_check=True),
                    ),
                    timeout=self.encoder.req_timeout_s,
                )
            if not stage_ok:
                raise MMError(
                    "Failed to populate missing image embeddings into Mooncake store",
                    code=HTTPStatus.SERVICE_UNAVAILABLE,
                )
        except BaseException as exc:
            err = (
                exc
                if isinstance(exc, MMError)
                else MMError(
                    f"Mooncake store put failed: {exc}",
                    code=HTTPStatus.SERVICE_UNAVAILABLE,
                )
            )
            for key, fut, _lease in batch_key_futs:
                self._inflight_miss_futs.pop(key, None)
                if not fut.done():
                    fut.set_exception(err)
            return
        finally:
            for _key, _fut, lease in batch_key_futs:
                self.encoder._release_encode_generation(lease)

        for key, fut, _lease in batch_key_futs:
            self._inflight_miss_futs.pop(key, None)
            if not fut.done():
                fut.set_result(True)

    async def _vit_batch_worker_loop(self) -> None:
        loop = asyncio.get_running_loop()
        assert self._vit_miss_queue is not None
        q = self._vit_miss_queue
        while not self._closed:
            try:
                if self._peeked_vit_item is not None:
                    first = self._peeked_vit_item
                    self._peeked_vit_item = None
                else:
                    first = await q.get()
                batch: List[_VitMissItem] = [first]
                cur_tokens = int(first.token_count)
                await asyncio.sleep(0)
                while len(batch) < self._max_vit_batch_images and not q.empty():
                    nxt = q.get_nowait()
                    nxt_tokens = int(nxt.token_count)
                    if batch and (cur_tokens + nxt_tokens > self._max_vit_batch_tokens):
                        self._peeked_vit_item = nxt
                        break
                    batch.append(nxt)
                    cur_tokens += nxt_tokens

                batch_key_futs = [
                    (item.key, item.future, item.gen_lease) for item in batch
                ]
                batch_sems = [item.decode_sem for item in batch]
                self._active_vit_forwards += 1
                self._current_vit_forward_started_at = time.monotonic()
                try:
                    staged = await loop.run_in_executor(
                        self._vit_gpu_executor, self._run_vit_and_stage_sync, batch
                    )
                except BaseException as exc:
                    err = (
                        exc
                        if isinstance(exc, MMError)
                        else MMError(
                            f"ViT forward/stage failed: {exc}",
                            code=HTTPStatus.INTERNAL_SERVER_ERROR,
                        )
                    )
                    for key, fut, lease in batch_key_futs:
                        self._inflight_miss_futs.pop(key, None)
                        self.encoder._release_encode_generation(lease)
                        if not fut.done():
                            fut.set_exception(err)
                    continue
                finally:
                    self._current_vit_forward_started_at = None
                    self._active_vit_forwards = max(0, self._active_vit_forwards - 1)
                    batch.clear()
                    for s in batch_sems:
                        s.release()

                put_task = loop.create_task(
                    self._complete_store_put_batch(staged, batch_key_futs)
                )
                self._store_put_tasks.add(put_task)
                put_task.add_done_callback(self._store_put_tasks.discard)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error(
                    "Unexpected error in _vit_batch_worker_loop: %s", exc, exc_info=True
                )

    async def health_probe(
        self, mm_items: List[Any], modality: Modality
    ) -> Tuple[int, int, int, Optional[str], Optional[int]]:
        """Uncached ViT health probe serialized onto the dedicated GPU thread."""
        loop = asyncio.get_running_loop()
        try:
            if modality != Modality.IMAGE or self.identity_processor is None:
                raise BadRequestError(
                    f"Pull-cache health probe requires image identity processor, got {modality}"
                )
            leaves = EncoderPreprocessor._flatten_nested_items(mm_items or [])
            if not leaves:
                raise BadRequestError("missing or empty mm_items")

            def _decode_all():
                outputs = []
                token_counts = []
                for leaf in leaves:
                    pv, grid, actual = self._decode_and_verify_sync(leaf)
                    outputs.append((pv, grid))
                    token_counts.append(self._grid_token_count(actual))
                return outputs, token_counts

            outputs, token_counts = await loop.run_in_executor(
                self.encoder.preprocessor.preproc_executor, _decode_all
            )

            def _forward_sync() -> torch.Tensor:
                dev = self.encoder.device
                if isinstance(dev, torch.device) and dev.type == "cuda":
                    torch.cuda.set_device(dev)
                slices = self._forward_preprocessed(outputs, token_counts)
                return torch.cat(slices, dim=0).cpu()

            emb = await loop.run_in_executor(self._vit_gpu_executor, _forward_sync)
            return (int(emb.nbytes), int(emb.shape[0]), int(emb.shape[1]), None, None)
        except Exception as e:
            code = (
                int(e.code)
                if isinstance(e, MMError)
                else int(HTTPStatus.INTERNAL_SERVER_ERROR)
            )
            logger.error("Pull-cache health probe failed: %s", e, exc_info=True)
            return (0, 0, 0, str(e), code)

    async def encode_cache_only(
        self, request: dict, modality: Optional[Modality] = None
    ) -> dict:
        """Lock-free pipelined cache_only encode for TP=1 Mooncake pull-cache."""
        loop = asyncio.get_running_loop()
        self._ensure_vit_batch_worker(loop)
        assert self._cache_only_http_sem is not None
        http_sem = self._cache_only_http_sem
        req_id = request.get("req_id", "?")
        resolved_modality = (
            modality
            if modality is not None
            else Modality.from_str(request.get("modality", "image"))
        )
        self._active_cache_only_reqs += 1
        http_sem_held = False
        gen_lease = None
        try:
            gen_lease = await self.encoder._acquire_encode_generation_async()
            captured_wv = gen_lease.weight_version
            captured_ns = gen_lease.cache_namespace
            await http_sem.acquire()
            http_sem_held = True
            if resolved_modality != Modality.IMAGE or self.identity_processor is None:
                raise BadRequestError(
                    f"cache_only encode requires an image processor with epd_image_identity, got {resolved_modality}"
                )
            store = self.embedding_store
            if self.staging_ring is None or store is None:
                raise BadRequestError(
                    "cache_only EPD encode requires --enable-mm-global-cache with a backing embedding store"
                )
            leaves = EncoderPreprocessor._flatten_nested_items(
                request.get("mm_items") or []
            )
            request["mm_items"] = None
            if not leaves:
                raise BadRequestError("missing or empty mm_items")

            if len(leaves) <= 4:
                identities = await loop.run_in_executor(
                    self.encoder.preprocessor.io_executor,
                    self._identify_chunk_fast_sync,
                    leaves,
                )
            else:
                chunks = [leaves[i : i + 4] for i in range(0, len(leaves), 4)]
                chunk_outs = await asyncio.gather(
                    *(
                        loop.run_in_executor(
                            self.encoder.preprocessor.io_executor,
                            self._identify_chunk_fast_sync,
                            ch,
                        )
                        for ch in chunks
                    )
                )
                identities = list(itertools.chain.from_iterable(chunk_outs))

            if any(ident is None for ident in identities):
                raise BadRequestError(
                    "cache_only EPD encode could not identify all images from headers"
                )

            typed_idents: List[_IdentifiedImage] = [
                ident for ident in identities if ident is not None
            ]
            del identities

            grid_list = [list(ident.grid) for ident in typed_idents]
            token_counts = [self._grid_token_count(g) for g in grid_list]
            item_hashes = [int(ident.item_hash) for ident in typed_idents]
            artifact_keys = [ident.artifact_key for ident in typed_idents]
            keys = [f"{captured_ns}:{h}" for h in item_hashes]

            first_index: Dict[str, int] = {}
            for i, key in enumerate(keys):
                if key not in first_index:
                    first_index[key] = i
            unique_keys = list(first_index.keys())

            try:
                store_mask = await loop.run_in_executor(
                    self._store_lookup_executor,
                    store.batch_is_exist,
                    unique_keys,
                )
            except Exception as e:
                logger.warning(
                    "[%s] Mooncake batch_is_exist failed (%r); treating all as misses",
                    req_id,
                    e,
                )
                store_mask = [False] * len(unique_keys)

            store_misses = [k for k, ok in zip(unique_keys, store_mask) if not ok]
            unhit_keys = set(store_misses)
            for k, idx_k in first_index.items():
                if k not in unhit_keys:
                    hit_ident = typed_idents[idx_k]
                    if hit_ident.snapshot is not None or hit_ident.plan is not None:
                        typed_idents[idx_k] = _IdentifiedImage(
                            grid=hit_ident.grid,
                            item_hash=hit_ident.item_hash,
                            artifact_key=hit_ident.artifact_key,
                        )
            unhit_count = sum(1 for k in keys if k in unhit_keys)
            if not is_health_check_request(req_id):
                self.encoder.record_cache_files(
                    max(len(keys) - unhit_count, 0),
                    len(keys),
                    modality="image",
                )

            http_sem.release()
            http_sem_held = False

            wait_futs: List[asyncio.Future] = []
            for k in store_misses:
                existing_fut = self._inflight_miss_futs.get(k)
                if existing_fut is not None and not existing_fut.done():
                    wait_futs.append(asyncio.shield(existing_fut))
                    continue
                fut = loop.create_future()
                fut.add_done_callback(
                    lambda f: f.exception() if not f.cancelled() else None
                )
                self._inflight_miss_futs[k] = fut
                idx = first_index[k]
                raw_leaf = leaves[idx]
                miss_ident = typed_idents[idx]
                self.encoder._retain_encode_generation(gen_lease)
                try:
                    loop.create_task(
                        self._produce_missing_store_key(
                            k,
                            raw_leaf,
                            miss_ident,
                            token_counts[idx],
                            fut,
                            gen_lease,
                        )
                    )
                except BaseException:
                    self.encoder._release_encode_generation(gen_lease)
                    raise
                wait_futs.append(asyncio.shield(fut))
            del leaves, typed_idents

            if wait_futs:
                await asyncio.gather(*wait_futs)

            await self.encoder.step_profiler(1)

            num_tokens = sum(token_counts)
            embedding_dim = self.encoder.embedding_dim(Modality.IMAGE)
            raw_dtype = self.encoder.embedding_dtype or torch.bfloat16
            dtype_name = canonical_embedding_dtype(raw_dtype)
            elem_size = self.encoder.element_size or int(
                torch.empty((), dtype=raw_dtype).element_size()
            )
            nbytes = num_tokens * embedding_dim * elem_size
            ticket: Dict[str, Any] = {
                "req_id": req_id,
                "num_parts": request.get("num_parts", 1),
                "part_idx": request.get("part_idx", 0),
                "cache_only": True,
                "protocol_version": EPD_PULL_PROTOCOL_VERSION,
                "weight_version": captured_wv,
                "cache_namespace": captured_ns,
                "embedding_dim": embedding_dim,
                "embedding_dtype": dtype_name,
                "embedding_size": nbytes,
                "embedding_len": num_tokens,
                "grid_dim": grid_list,
                "item_hashes_hex": [f"{int(h):x}" for h in item_hashes],
                "mooncake_store_config": self.export_store_config(),
            }
            if any(ak is not None for ak in artifact_keys):
                ticket["artifact_keys"] = artifact_keys
            return ticket
        except MMError:
            raise
        except Exception as e:
            logger.error(
                "[%s] Pipelined cache_only encode failed: %s", req_id, e, exc_info=True
            )
            raise MMError(str(e), code=HTTPStatus.INTERNAL_SERVER_ERROR) from e
        finally:
            if http_sem_held:
                http_sem.release()
            if gen_lease is not None:
                self.encoder._release_encode_generation(gen_lease)
            self._active_cache_only_reqs = max(0, self._active_cache_only_reqs - 1)
