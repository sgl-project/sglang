"""Unit tests for stateless Mooncake EPD pull-cache disaggregation on MiniMax-M3.1."""

import asyncio
import concurrent.futures
import ctypes
import os
import pickle
import threading
import time
import unittest
from array import array
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import fastapi
import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE, MEMORY_TYPE_MM_CACHE
from sglang.srt.disaggregation.encoder import http_server as ehs
from sglang.srt.disaggregation.encoder import pull_cache as pc
from sglang.srt.disaggregation.encoder import receiver as er
from sglang.srt.disaggregation.encoder import server as es
from sglang.srt.disaggregation.encoder.gpu_embedding_cache import (
    EncoderGpuEmbeddingCache,
    _GpuCacheEntry,
    resolve_encoder_gpu_pool_size_bytes,
)
from sglang.srt.disaggregation.encoder.pull_cache import _EPDPullCacheManager
from sglang.srt.disaggregation.encoder.receiver import (
    mark_epd_slots_read,
    release_epd_slots,
)
from sglang.srt.disaggregation.encoder.runtime import (
    DPDispatcher,
    EncoderRuntime,
    execute_encode_pipeline,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers import tokenizer_manager as tm
from sglang.srt.managers.io_struct import (
    AbortReq,
    EPDPullStatusReq,
    GenerateReqInput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.mm_schedule import (
    EPD_SEG_RELEASED_KEY,
    _get_segmented_precomputed_embedding,
)
from sglang.srt.managers.mm_utils import strip_epd_stage0_metadata_for_next_pp_stage
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalInputs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.mem_cache.embedding_cache_controller import EmbeddingCacheController
from sglang.srt.mem_cache.embedding_store import EmbeddingStore
from sglang.srt.mem_cache.multimodal_cache import MultiModalStaticCache
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.minimax_m3_vl import MiniMaxM3VLProcessor
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.session.session_controller import SessionController
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
IMG, IMS, IME = 100, 101, 102


class _TestProcessor(MiniMaxM3VLProcessor):
    spatial_merge_size = 2

    def __init__(self):
        self.IM_TOKEN_ID, self.VIDEO_TOKEN_ID = IMG, 103
        self.IM_START_TOKEN_ID, self.IM_END_TOKEN_ID = IMS, IME


def _make_processor():
    return _TestProcessor()


class _TestMMEncoder(es.MMEncoder):
    def __init__(self, **attrs):
        self.__dict__.update(attrs)


class _TestTokenizerManager(tm.TokenizerManager):
    def __init__(self, **attrs):
        self.__dict__.update(attrs)


class _TestMMReceiverHTTP(er.MMReceiverHTTP):
    def __init__(self, **attrs):
        self.__dict__.update(attrs)


class _InMemoryL2Store(EmbeddingStore):
    def __init__(self):
        self.blobs: dict[str, bytes] = {}

    def register_buffer(self, tensor: torch.Tensor) -> None:
        pass

    def unregister_buffer(self, tensor: torch.Tensor) -> None:
        pass

    def exists(self, mm_hash: str) -> bool:
        return mm_hash in self.blobs

    def batch_is_exist(self, mm_hashes):
        return [h in self.blobs for h in mm_hashes]

    def batch_put_from_multi_buffers(self, hashes, ptrs, sizes):
        for h, p_list, s_list in zip(hashes, ptrs, sizes):
            self.blobs[h] = b"".join(
                ctypes.string_at(p, s) for p, s in zip(p_list, s_list)
            )
        return [True] * len(hashes)

    def batch_get_into_multi_buffers(self, hashes, ptrs, sizes):
        out = []
        for h, p_list, s_list in zip(hashes, ptrs, sizes):
            blob = self.blobs.get(h)
            if blob is None or len(blob) != sum(s_list):
                out.append(False)
                continue
            off = 0
            for ptr, sz in zip(p_list, s_list):
                ctypes.memmove(ptr, blob[off : off + sz], sz)
                off += sz
            out.append(True)
        return out

    def batch_get(self, hashes, ptrs, sizes):
        return self.batch_get_into_multi_buffers(
            hashes, [[p] for p in ptrs], [[s] for s in sizes]
        )

    def batch_put(self, hashes, ptrs, sizes):
        return self.batch_put_from_multi_buffers(
            hashes, [[p] for p in ptrs], [[s] for s in sizes]
        )


def _put_l2(l2: _InMemoryL2Store, key: str, tensor: torch.Tensor):
    t = tensor.detach().cpu().contiguous()
    l2.blobs[key] = ctypes.string_at(t.data_ptr(), t.numel() * t.element_size())


class _MockHTTPResp:
    def __init__(self, status: int, payload: dict):
        self.status, self._payload = status, payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def json(self):
        return self._payload

    async def text(self):
        return str(self._payload)


class TestEncoderCacheOnly(unittest.TestCase):
    def test_batch_encode_cache_only_delta_l2_weight_version_and_push_fallback(self):
        l2, dim = _InMemoryL2Store(), 32
        cache = EncoderGpuEmbeddingCache(
            embedding_store=l2,
            embedding_dim=dim,
            dtype=torch.bfloat16,
            device="cpu",
            max_pool_size_gb=0.004,
        )
        io_ex = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        pre_ex = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        enc = None
        try:
            enc = _TestMMEncoder()
            enc.rank, enc.profiler, enc._mm_cache_model_id = 0, None, "/m@None"
            enc.transfer_backend = "mooncake"
            enc.update_weight_version("v1")
            enc.mm_global_cache, enc._embedding_dims, enc._element_size = (
                cache,
                {Modality.IMAGE: dim},
                2,
            )
            enc.preprocessor = SimpleNamespace(
                io_executor=io_ex, preproc_executor=pre_ex
            )
            enc.model = SimpleNamespace(get_image_feature=lambda items: None)
            enc.req_states, enc._admitted = {}, {"req1", "req2"}
            enc._inflight_sem = asyncio.Semaphore(2)
            enc.identity_processor = SimpleNamespace(
                epd_image_identity=lambda s, content_hash=None: (
                    f"s_{int(s)}",
                    {},
                    [1, 4, 2],
                    int(s),
                ),
                epd_preprocess_image=lambda s, c: (
                    torch.zeros((8, 16), dtype=torch.bfloat16),
                    torch.tensor([[1, 4, 2]], dtype=torch.long),
                ),
                spatial_merge_size=2,
            )
            vit_batches = []
            enc._forward_preprocessed = lambda ctx, outs, cnts: (
                vit_batches.append(len(outs))
                or [torch.full((int(c), dim), 3.0, dtype=torch.bfloat16) for c in cnts]
            )
            k1, k2, k3 = (enc._mm_cache_key(h) for h in (111, 222, 333))
            _put_l2(l2, k1, torch.full((2, dim), 1.0, dtype=torch.bfloat16))
            cache.store_and_put_batch(
                [k2], [torch.ones((2, dim), dtype=torch.bfloat16)]
            )
            l2.blobs.pop(k2, None)

            reqs = [
                {"req_id": "req1", "mm_items": [111, 222, 333], "cache_only": True},
                {"req_id": "req2", "mm_items": [333], "cache_only": True},
            ]
            out = asyncio.run(enc._batch_encode_cache_only(reqs, Modality.IMAGE))
            self.assertEqual(
                (len(out), vit_batches, reqs[0]["item_hashes_hex"]),
                (2, [1], ["6f", "de", "14d"]),
            )
            self.assertTrue(k2 in l2.blobs and k3 in l2.blobs)
            self.assertEqual(
                (len(enc.req_states), len(enc._admitted), enc._inflight_sem._value),
                (0, 0, 4),
            )

            # Weight version update changes namespace without flushing existing L1/L2 entries
            old_ns = enc._mm_cache_namespace
            new_ns = enc.update_weight_version("v2")
            self.assertNotEqual(old_ns, new_ns)
            self.assertNotEqual(enc._mm_cache_key(111), k1)
            self.assertIn(k1, l2.blobs)
        finally:
            if enc is not None:
                enc.close()
            io_ex.shutdown(wait=True)
            pre_ex.shutdown(wait=True)
            cache.close()

        # Verify execute_encode_pipeline routes cache_only=True directly to
        # encode_cache_only_pipelined (bypassing sched) while preserving sched push fallback
        async def _check_pipeline_cache_only_and_fallback():
            enc2 = _TestMMEncoder()
            enc2.transfer_backend = "mooncake"
            enc2.req_states = {}
            enc2._embedding_dims = {Modality.IMAGE: 32}
            enc2._mm_cache_model_id = "/m@None"
            enc2.update_weight_version("v1")
            enc2.mm_global_cache = SimpleNamespace(
                embedding_store=SimpleNamespace(
                    export_client_config=lambda: {
                        "master_server_address": "127.0.0.1:50051"
                    }
                )
            )
            enc2.enable_admission(1)

            def _pipelined_cache_only(req, modality):
                req["item_hashes_hex"] = ["abc"]
                req["cache_namespace"] = enc2._mm_cache_namespace
                req["mooncake_store_config"] = enc2.export_mooncake_store_config()
                enc2._release_admission(req["req_id"])
                return (64, [1, 4, 4], 32, None, None)

            enc2.encode_cache_only_pipelined = AsyncMock(
                side_effect=_pipelined_cache_only
            )
            sched_co = SimpleNamespace(submit=AsyncMock())
            await enc2.admit_request("co_req", timeout=1.0)
            resp_co = await execute_encode_pipeline(
                enc2,
                sched_co,
                {
                    "req_id": "co_req",
                    "modality": "image",
                    "mm_items": ["x"],
                    "cache_only": True,
                },
            )
            sched_co.submit.assert_not_called()
            self.assertEqual(resp_co["item_hashes_hex"], ["abc"])
            self.assertEqual(resp_co["embedding_dim"], 32)
            self.assertEqual(
                resp_co["mooncake_store_config"]["master_server_address"],
                "127.0.0.1:50051",
            )

            # Fallback non-cache_only push request still executes cleanly and releases admission
            sched_push = SimpleNamespace(
                submit=AsyncMock(return_value=(4 * 32 * 2, [1, 4, 4], 32, None, None))
            )
            await enc2.admit_request("push_req", timeout=1.0)
            resp_push = await execute_encode_pipeline(
                enc2,
                sched_push,
                {
                    "req_id": "push_req",
                    "modality": "image",
                    "mm_items": ["x"],
                    "num_parts": 1,
                    "part_idx": 0,
                },
            )
            self.assertEqual(resp_push["embedding_size"], 4 * 32 * 2)
            # Push fallback holds admission slot until /send -> release_request frees it
            with self.assertRaises(es.MMError) as busy_cm:
                await enc2.admit_request("next_req", timeout=0.05)
            self.assertEqual(int(busy_cm.exception.code), 503)
            await enc2.release_request("push_req")
            await enc2.admit_request("next_req", timeout=0.2)

        asyncio.run(_check_pipeline_cache_only_and_fallback())

    def test_encoder_gpu_cache_eviction_fragmented_runs_overflow_and_mem_fraction(self):
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store import (
            MooncakeEmbeddingStore,
        )

        # 1. Single pre-registration + overflow temp register/unregister + post-PUT lease grant & duplicate reconcile
        reg_ev, unreg_ev, exist_probes = [], [], []
        stored_keys = {"emb_k_dup"}

        def _fake_put_multi(ks, ps, sz):
            out = []
            for k in ks:
                if k == "emb_k_dup":
                    out.append(-17)
                elif k == "emb_k_err":
                    out.append(-5)
                else:
                    stored_keys.add(k)
                    out.append(0)
            return out

        fake_dist_store = SimpleNamespace(
            setup=lambda *a: 0,
            register_buffer=lambda p, s: reg_ev.append(p) or 0,
            unregister_buffer=lambda p: unreg_ev.append(p) or 0,
            batch_is_exist=lambda ks: (
                exist_probes.append(list(ks))
                or [1 if k in stored_keys else 0 for k in ks]
            ),
            batch_put_from_multi_buffers=_fake_put_multi,
            close=lambda: 0,
        )
        with patch.object(
            MooncakeEmbeddingStore,
            "_import_mooncake_store",
            return_value=lambda: fake_dist_store,
        ):
            mc_l2 = MooncakeEmbeddingStore(
                {
                    "master_server_address": "127.0.0.1:50051",
                    "local_hostname": "127.0.0.1",
                }
            )
        cache = EncoderGpuEmbeddingCache(
            embedding_store=mc_l2,
            embedding_dim=32,
            dtype=torch.bfloat16,
            device="cpu",
            max_pool_size_gb=0.001,
        )
        try:
            pool_ptr = cache.pool_tensor.data_ptr()
            self.assertEqual(reg_ev, [pool_ptr])
            full_toks = cache.num_pages * cache.page_size
            self.assertTrue(
                cache.store_and_put_batch(
                    ["k_all"],
                    [torch.ones((full_toks, 32), dtype=torch.bfloat16)],
                )
            )
            with cache.lock:
                cache._pin_locked(cache.entries["k_all"])
            reg_ev.clear()
            unreg_ev.clear()
            exist_probes.clear()
            t4 = torch.full((4, 32), 2.0, dtype=torch.bfloat16)
            self.assertTrue(
                cache.store_and_put_batch(["k_over", "k_dup"], [t4, t4.clone()])
            )
            self.assertEqual(
                (exist_probes, len(reg_ev), reg_ev, mc_l2._registered_buffer_ptrs),
                ([["emb_k_over", "emb_k_dup"]], 2, unreg_ev, {pool_ptr}),
            )
            self.assertFalse(cache.store_and_put_batch(["k_err"], [t4]))
            with cache.lock:
                cache._unpin_locked(cache.entries["k_all"])
        finally:
            cache.close()
        self.assertEqual(mc_l2._registered_buffer_ptrs, set())

        # 2. Non-contiguous multi-PageRun stitching + LRU eviction + zero-recompute repush
        l2 = _InMemoryL2Store()
        dim = 32
        c2 = EncoderGpuEmbeddingCache(
            embedding_store=l2,
            embedding_dim=dim,
            dtype=torch.bfloat16,
            device="cpu",
            max_pool_size_gb=0.001,
        )
        try:
            ps = c2.page_size
            c2.num_pages = 4
            c2.allocator.free_ranges = [(0, 4)]
            a = torch.full((ps, dim), 1.0, dtype=torch.bfloat16)
            b = torch.full((ps, dim), 2.0, dtype=torch.bfloat16)
            c = torch.full((ps, dim), 3.0, dtype=torch.bfloat16)
            d = torch.full((ps, dim), 4.0, dtype=torch.bfloat16)
            self.assertTrue(c2.store_and_put_batch(["a", "b", "c", "d"], [a, b, c, d]))
            with c2.lock:
                c2._pin_locked(c2.entries["b"])
                c2._pin_locked(c2.entries["d"])
                c2._touch_locked(c2.entries["a"])
            frag = (
                torch.arange(2 * ps * dim, dtype=torch.float32)
                .reshape(2 * ps, dim)
                .to(torch.bfloat16)
            )
            self.assertTrue(c2.store_and_put_batch(["frag"], [frag]))
            self.assertEqual(len(c2.entries["frag"].page_runs), 2)
            self.assertNotIn("a", c2.entries)
            self.assertNotIn("c", c2.entries)
            expected_blob = l2.blobs.pop("frag")
            misses, ok = c2.repush_hits_to_l2(["frag", "missing_x"])
            self.assertTrue(ok)
            self.assertEqual(misses, ["missing_x"])
            self.assertEqual(l2.blobs["frag"], expected_blob)
            self.assertEqual(c2.stats["hits"], 1)
            self.assertEqual(c2.stats["misses"], 1)
            # Default record_misses=False is side-effect free
            self.assertFalse(c2.has_any_local_key(["missing_1", "missing_2"]))
            self.assertEqual(c2.stats["misses"], 1)
            # record_misses=True counts all probed keys when every key misses L1
            self.assertFalse(
                c2.has_any_local_key(
                    (k for k in ("missing_1", "missing_2")), record_misses=True
                )
            )
            self.assertEqual(c2.stats["misses"], 3)
            # Partial L1 hit leaves miss accounting to repush_hits_to_l2 (no double count)
            self.assertTrue(
                c2.has_any_local_key(
                    ["missing_before", "frag", "missing_after"], record_misses=True
                )
            )
            self.assertEqual(c2.stats["misses"], 3)
            l2.blobs.pop("frag")
            misses2, ok2 = c2.repush_hits_to_l2(
                ["missing_before", "frag", "missing_after"]
            )
            self.assertTrue(ok2)
            self.assertEqual(misses2, ["missing_before", "missing_after"])
            self.assertEqual(c2.stats["hits"], 2)
            self.assertEqual(c2.stats["misses"], 5)
        finally:
            c2.close()

        # 3. Automatic 85% free GPU memory sizing and >90% safety clamp
        fake_free = 200 * (1024**3)
        fake_tot = 288 * (1024**3)
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(
                torch.cuda, "mem_get_info", return_value=(fake_free, fake_tot)
            ),
        ):
            os.environ.pop("SGLANG_MM_GLOBAL_CACHE_POOL_SIZE_GB", None)
            auto_sz = resolve_encoder_gpu_pool_size_bytes(torch.device("cuda", 0))
            self.assertEqual(auto_sz, int(fake_free * 0.85))
            with patch.dict(os.environ, {"SGLANG_MM_GLOBAL_CACHE_POOL_SIZE_GB": "250"}):
                clamped_sz = resolve_encoder_gpu_pool_size_bytes(
                    torch.device("cuda", 0)
                )
                self.assertEqual(clamped_sz, int(fake_free * 0.85))
            with patch.dict(os.environ, {"SGLANG_MM_GLOBAL_CACHE_POOL_SIZE_GB": "64"}):
                explicit_sz = resolve_encoder_gpu_pool_size_bytes(
                    torch.device("cuda", 0)
                )
                self.assertEqual(explicit_sz, 64 * (1024**3))


class TestTokenizerPreencodeAndOwnerAffinity(unittest.TestCase):
    def test_preencode_retry_fanout_owner_affinity_and_image_release(self):
        proc = _make_processor()
        with (
            patch.object(
                er,
                "get_disagg",
                return_value=SimpleNamespace(
                    encoder_transfer_backend="mooncake",
                    disaggregation_mode="null",
                    disaggregation_ib_device=None,
                    encoder_urls=["http://enc0:30000"],
                ),
            ),
            patch.object(
                er,
                "get_parallel",
                return_value=SimpleNamespace(
                    pp_rank=0,
                    tp_rank=0,
                    tp_size=1,
                    tp_group=None,
                    attn_dp_size=1,
                    attn_cp_size=1,
                    attn_tp_rank=0,
                    attn_tp_group=None,
                    nnodes=1,
                ),
            ),
            patch.object(
                er,
                "get_serving",
                return_value=SimpleNamespace(host="127.0.0.1"),
            ),
            patch.object(
                er,
                "get_device",
                return_value=SimpleNamespace(device="cpu", gpu_id=0),
            ),
            patch.object(
                er.MMReceiverHTTP,
                "_init_mm_processor",
                lambda self_r, *a, **kw: setattr(self_r, "mm_processor", proc),
            ),
        ):
            rec = er.MMReceiverHTTP(
                ServerArgs(model_path="dummy", encoder_transfer_backend="mooncake"),
                dtype=torch.bfloat16,
                hf_config=SimpleNamespace(model_type="minimax_m3_vl"),
                encode_urls=["http://enc0:30000"],
            )
            self.assertTrue(rec.use_pull_cache)

        calls = []

        class _Sess:
            closed = False

            def __init__(self, fail=False):
                self.fail = fail

            async def post(self, url, json=None):
                calls.append((url, json))
                if self.fail or len(calls) == 1:
                    return _MockHTTPResp(503, {"message": "busy"})
                n = len(json["mm_items"])
                return _MockHTTPResp(
                    200,
                    {
                        "grid_dim": [[1, 4, 4]] * n,
                        "item_hashes_hex": [
                            f"{len(calls):02x}{i:02x}" for i in range(n)
                        ],
                        "embedding_dim": 32,
                        "cache_namespace": "ns",
                    },
                )

        async def _run(fail=False):
            rec._preencode_http_session = _Sess(fail)
            rec._preencode_http_loop = asyncio.get_running_loop()
            o = GenerateReqInput(text="hi", image_data=["img://a"])
            o.rid = "rid_pre"
            with patch("asyncio.sleep", return_value=None):
                return await rec.preencode_pull_cache_mooncake(o, proc, [7, IMG, 8])

        mm_out = asyncio.run(_run(fail=False))
        self.assertEqual(
            (len(calls), calls[0][1]["cache_only"], mm_out.padded_input_ids),
            (2, True, None),
        )
        self.assertIsNone(mm_out.mm_items[0].precomputed_embeddings)
        with self.assertRaises(fastapi.HTTPException) as ctx:
            asyncio.run(_run(fail=True))
        self.assertEqual(ctx.exception.status_code, HTTPStatus.SERVICE_UNAVAILABLE)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_EPD_CPU_CACHE_POOL_SIZE_GB", None)
            self.assertEqual(envs.SGLANG_EPD_CPU_CACHE_POOL_SIZE_GB.get(), 8.0)

        # Fanout across len(encode_urls) > seg_world and deterministic multi-turn owner affinity
        rec.tp_size = 2
        rec.seg_world = 2
        rec.encode_urls = [f"http://enc{i}:30000" for i in range(4)]
        calls.clear()

        async def _run_fanout():
            rec._preencode_http_session = _Sess(False)
            rec._preencode_http_loop = asyncio.get_running_loop()
            calls.append(("prime", {}))
            o4 = GenerateReqInput(
                text="hi", image_data=[f"img://{i}" for i in range(4)]
            )
            o4.rid = "rid_fan4"
            return await rec.preencode_pull_cache_mooncake(
                o4, proc, [7, IMG, IMG, IMG, IMG, 8]
            )

        mm4 = asyncio.run(_run_fanout())
        self.assertEqual(len({u for u, _ in calls[1:]}), 4)
        self.assertEqual(
            sorted(it.model_specific_data["epd_seg_owner"] for it in mm4.mm_items),
            [0, 0, 1, 1],
        )

        t1 = pc._assign_epd_segment_owners(["ns:img0"], 4)
        t2 = pc._assign_epd_segment_owners(["ns:img0", "ns:img1"], 4)
        t4 = pc._assign_epd_segment_owners(
            ["ns:img0", "ns:img1", "ns:img2", "ns:img3"], 4
        )
        self.assertEqual((t2[:1], t4[:2], sorted(t4)), (t1, t2, [0, 1, 2, 3]))
        dup = pc._assign_epd_segment_owners(["ns:a", "ns:a", "ns:b"], 4)
        self.assertEqual(dup[0], dup[1])
        self.assertNotEqual(dup[0], dup[2])

        # TokenizerManager immediately drops obj.image_data on both single and batch async dispatch
        mgr = _TestTokenizerManager()
        fake_recv = _TestMMReceiverHTTP(_use_pull_cache=True)
        ts = SimpleNamespace(
            set_api_server_dispatch_time=lambda *_a: None,
            set_api_server_dispatch_finish_time=lambda *_a: None,
        )
        obj1 = GenerateReqInput(text="hi", image_data=["img://1"])
        obj1.rid = "r1"
        obj2 = GenerateReqInput(text="hi", image_data=["img://2"])
        obj2.rid = "r2"
        mgr.__dict__.update(
            rid_to_state={
                r.rid: tm.ReqState(
                    out_list=[],
                    finished=False,
                    event=asyncio.Event(),
                    obj=r,
                    time_stats=ts,
                )
                for r in (obj1, obj2)
            },
            mm_receiver=fake_recv,
            disaggregation_mode=DisaggregationMode.PREFILL,
            encoder_dispatch_ready={},
            cuda_vmm_feature_transport=SimpleNamespace(
                prepare_for_dispatch_async=AsyncMock(return_value=[]),
                cancel_for_dispatch=lambda items: None,
            ),
            positional_embeds_transport=SimpleNamespace(
                prepare_for_dispatch=lambda objs: [],
                cancel_for_dispatch=lambda items: None,
            ),
            batch_tokenized_generate_req_type=lambda batch: SimpleNamespace(
                batch=batch
            ),
            canary_info_hook=None,
            _release_unsent=lambda _state: None,
            _dispatch_to_scheduler=lambda _x: None,
        )
        mk_tok = lambda rid: SimpleNamespace(
            rid=rid, mm_inputs=None, time_stats=ts, wrap_pickle_fields=lambda: None
        )

        async def _dispatch_both():
            with (
                patch.object(tm, "wrap_shm_features", side_effect=lambda x, **_kw: x),
                patch.object(
                    tm,
                    "BatchTokenizedEmbeddingReqInput",
                    side_effect=lambda batch: SimpleNamespace(batch=batch),
                ),
            ):
                await mgr._send_one_request(mk_tok("r1"))
                await mgr._send_batch_request([mk_tok("r2")])

        asyncio.run(_dispatch_both())
        self.assertEqual((obj1.image_data, obj2.image_data), (None, None))

    def test_session_multiturn_prefix_reconstructs_padded_ids(self):
        proc, grid = _make_processor(), torch.tensor([[1, 2, 2]], dtype=torch.long)
        ref = proc.build_epd_image_output(
            [10, IMG, 20],
            grid,
            [54],
            owners=[0],
            hidden_size=32,
            dtype=torch.bfloat16,
            cache_keys=["ns:54"],
            as_array=True,
        )
        mm_out = proc.build_epd_image_output(
            [10, IMG, 20],
            grid,
            [54],
            owners=[0],
            hidden_size=32,
            dtype=torch.bfloat16,
            cache_keys=["ns:54"],
            as_array=True,
            build_padded_ids=False,
        )
        self.assertIsNone(mm_out.padded_input_ids)
        self.assertIsInstance(mm_out.mm_items[0].image_grid_thw, tuple)
        self.assertIsInstance(
            proc.build_epd_image_output([10, IMG, 20], grid, [54])
            .mm_items[0]
            .image_grid_thw,
            torch.Tensor,
        )
        mm_in = MultimodalInputs.from_processor_output(mm_out)
        pfx = array("q", [301, 302, 303])
        shared = pfx + array("q", mm_out.input_ids)
        snap = array("q", shared)
        req = Req(
            rid="req_sess",
            origin_input_text=None,
            origin_input_ids=shared,
            origin_input_ids_unpadded=shared,
            sampling_params=SamplingParams(max_new_tokens=4),
            vocab_size=1 << 20,
        )
        req.full_untruncated_fill_ids = snap
        recv = SimpleNamespace(input_ids=mm_out.input_ids)
        self.assertTrue(Scheduler._try_apply_padded_mm_input_ids(recv, req, mm_in))
        SessionController.adjust_mm_offsets(len(pfx), mm_in, req.origin_input_ids)
        self.assertEqual(
            mm_in.mm_items[0].offsets,
            [(s + len(pfx), e + len(pfx)) for s, e in ref.mm_items[0].offsets],
        )
        req.refresh_fill_ids()
        expected = pfx + array("q", ref.padded_input_ids)
        self.assertEqual(
            (
                req.origin_input_ids,
                req.full_untruncated_fill_ids,
                req.origin_input_ids_unpadded,
            ),
            (expected, expected, snap),
        )


class _MockScheduler(Scheduler):
    disaggregation_mode = DisaggregationMode.NULL

    def __init__(self, mode=DisaggregationMode.NULL):
        self.waiting_queue = []
        self.disaggregation_mode = mode


class TestPullCacheQueueAndBudget(unittest.TestCase):
    @staticmethod
    def _make_mock_sched(mode=DisaggregationMode.NULL):
        streamed = []
        sched = _MockScheduler(mode=mode)
        sched.tree_cache = SimpleNamespace(abort_session_resources=lambda r: None)
        sched._release_aborted_request = lambda req: release_epd_slots(
            getattr(req, "multimodal_inputs", None)
        )
        sched.beam_coordinator = SimpleNamespace(retire_group=lambda r: None)
        sched.clear_pending_chunk_send = lambda r: None
        sched._wait_sends_drained = lambda sender: None
        sched.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
            free=lambda idx: None
        )
        sched.mm_receiver = None
        sched.dllm_config = None
        sched.server_args = SimpleNamespace()

        def _capture_abort(abort_req, req=None):
            streamed.append(
                SimpleNamespace(
                    rid=abort_req.rid,
                    finished_reason=SimpleNamespace(
                        **(abort_req.finished_reason or {})
                    ),
                )
            )

        def _retire_abort(req, *, reason=None, finished_reason=None, checkpoint=False):
            if req in sched.waiting_queue:
                sched.waiting_queue.remove(req)
            req.release_mm_inputs_on_abort()
            _capture_abort(AbortReq(rid=req.rid, finished_reason=finished_reason), req)

        sched.request_retirer = SimpleNamespace(abort=_retire_abort)
        sched.ipc_channels = SimpleNamespace(
            send_to_tokenizer=SimpleNamespace(send_output=_capture_abort)
        )
        sched.streamed_aborts = streamed
        return sched

    def _make_rank_receiver(self, rank, world, l2, mode=DisaggregationMode.NULL):
        cache = EmbeddingCacheController(
            rank,
            1,
            l2,
            max_pool_size_gb=0.004,
            hidden_dims={Modality.IMAGE: 32},
            dtype=torch.bfloat16,
            enable_eviction=True,
        )
        sched = self._make_mock_sched(mode=mode)
        rec = _TestMMReceiverHTTP()
        rec._use_pull_cache = True
        rec.tp_rank = rec.seg_rank = rank
        rec.tp_size = rec.seg_world = world
        rec.tp_group = rec.seg_group = None
        rec.dtype, rec.mm_processor = torch.bfloat16, _make_processor()
        rec.encoder_transfer_backend = "mooncake"
        rec.waiting_list, rec.waiting_by_rid, rec._pull_states = [], {}, {}
        rec.scheduler = sched
        rec._pull_cache_manager = _EPDPullCacheManager(
            hf_config=SimpleNamespace(hidden_size=32),
            dtype=torch.bfloat16,
            tp_rank=rank,
            gpu_id=0,
            host="127.0.0.1",
            cache_controller=cache,
        )
        return rec, cache, sched

    def _make_pull_req(self, rid, hashes, owners, prompt=None):
        proc = _make_processor()
        mm_out = proc.build_epd_image_output(
            prompt or ([7] + [IMG] * len(hashes) + [8]),
            torch.tensor([[1, 4, 4] for _ in hashes], dtype=torch.long),
            hashes,
            owners=owners,
            hidden_size=32,
            dtype=torch.bfloat16,
            cache_keys=[f"ns0:{h}" for h in hashes],
            mooncake_store_config={"master_server_address": "127.0.0.1:50051"},
            as_array=True,
        )
        inp_ids, mm_out.input_ids = mm_out.input_ids, None
        return TokenizedGenerateReqInput(
            rid=rid,
            input_text="",
            input_ids=inp_ids,
            input_embeds=None,
            mm_inputs=mm_out,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=4),
            return_logprob=False,
            logprob_start_len=0,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            need_wait_for_mm_inputs=True,
        )

    @staticmethod
    def _make_text_req(rid):
        return TokenizedGenerateReqInput(
            rid=rid,
            input_text="",
            input_ids=array("q", [7, 8, 9]),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=4),
            return_logprob=False,
            logprob_start_len=0,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            need_wait_for_mm_inputs=False,
        )

    @staticmethod
    def _apply_recv_to_sched(sched, out_reqs, kv_sender_factory=None):
        for item in out_reqs:
            if isinstance(item, TokenizedGenerateReqInput):
                req = Req(
                    rid=item.rid,
                    origin_input_text="",
                    origin_input_ids=array("q", item.input_ids),
                    sampling_params=SamplingParams(max_new_tokens=4),
                    return_logprob=False,
                    eos_token_ids=[2],
                    vocab_size=32000,
                )
                if item.mm_inputs is not None:
                    mm_in = (
                        item.mm_inputs
                        if isinstance(item.mm_inputs, MultimodalInputs)
                        else MultimodalInputs.from_processor_output(item.mm_inputs)
                    )
                    Scheduler._try_apply_padded_mm_input_ids(item, req, mm_in)
                    req.extend_image_inputs(mm_in)
                    if item.epd_pull_pending:
                        req.epd_mm_ready = False
                if kv_sender_factory is not None:
                    req.disagg_kv_sender = kv_sender_factory(req.rid)
                sched.waiting_queue.append(req)
            elif isinstance(item, EPDPullStatusReq):
                with patch(
                    "sglang.srt.managers.scheduler.get_serving",
                    return_value=SimpleNamespace(weight_version=None),
                ):
                    Scheduler.handle_epd_pull_status(sched, item)
            elif isinstance(item, AbortReq):
                sched.waiting_queue = [
                    r
                    for r in sched.waiting_queue
                    if not (item.abort_all or r.rid.startswith(item.rid))
                ]

    def _step_one_rank(
        self, rec, sched, incoming, pp1_sched=None, kv_sender_factory=None
    ):
        out_reqs, ab = rec.process_waiting_requests(incoming)
        self.assertEqual(ab, [])
        self._apply_recv_to_sched(sched, out_reqs, kv_sender_factory=kv_sender_factory)
        if pp1_sched is not None:
            forwarded = pickle.loads(
                pickle.dumps(strip_epd_stage0_metadata_for_next_pp_stage(out_reqs))
            )
            self._apply_recv_to_sched(
                pp1_sched, forwarded, kv_sender_factory=kv_sender_factory
            )
        return out_reqs

    def _step_two_ranks(self, r0, s0, r1, s1, in0, in1, kv_sender_factory=None):
        shared, outs, shared_obj, bar = (
            [None, None],
            [None, None],
            [None, None],
            threading.Barrier(2),
        )

        def _ag_obj(obj):
            idx = 0 if threading.current_thread().name == "r0" else 1
            shared_obj[idx] = obj
            bar.wait()
            res = [shared_obj[0], shared_obj[1]]
            bar.wait()
            return res

        fake_grp = SimpleNamespace(
            cpu_group="fake", ranks=[0, 1], all_gather_object=_ag_obj
        )
        r0.tp_group = r0.seg_group = fake_grp
        r1.tp_group = r1.seg_group = fake_grp

        def _ag_tensor(t_list, buf, group=None):
            shared[0 if threading.current_thread().name == "r0" else 1] = buf.clone()
            bar.wait()
            t_list[0].copy_(shared[0])
            t_list[1].copy_(shared[1])
            bar.wait()

        with patch("torch.distributed.all_gather", side_effect=_ag_tensor):
            ts = [
                threading.Thread(
                    target=lambda i=i, r=r, x=x: outs.__setitem__(
                        i, r.process_waiting_requests(x)[0]
                    ),
                    name=f"r{i}",
                )
                for i, (r, x) in enumerate(((r0, in0), (r1, in1)))
            ]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
        self._apply_recv_to_sched(s0, outs[0], kv_sender_factory=kv_sender_factory)
        self._apply_recv_to_sched(s1, outs[1], kv_sender_factory=kv_sender_factory)
        return outs[0], outs[1]

    def _poll_until(self, step_fn, pred, steps=40, sleep_s=0.004):
        for _ in range(steps):
            step_fn()
            if pred():
                return
            time.sleep(sleep_s)

    def test_queue_admission_text_bypass_and_503_retryability(self):
        l2 = _InMemoryL2Store()
        (r0, c0, s0), (r1, c1, s1) = (
            self._make_rank_receiver(0, 2, l2),
            self._make_rank_receiver(1, 2, l2),
        )
        try:
            for h in (10, 20, 21):
                _put_l2(l2, f"ns0:{h}", torch.ones((4, 32), dtype=torch.bfloat16))
            with (
                patch.object(pc, "EPD_CACHE_WAIT_TIMEOUT_S", 0.04),
                patch.object(pc, "EPD_PREFETCH_RETRY_INTERVAL_S", 0.001),
            ):
                mk_batch = lambda: [
                    self._make_pull_req("reqA", [10, 11], [0, 1]),
                    self._make_pull_req("reqB", [20, 21], [0, 1]),
                    self._make_text_req("reqTxt"),
                ]
                self._step_two_ranks(r0, s0, r1, s1, mk_batch(), mk_batch())
                self.assertEqual(
                    [(q.rid, q.epd_mm_ready) for q in s0.waiting_queue],
                    [("reqA", False), ("reqB", False), ("reqTxt", True)],
                )
                self._poll_until(
                    lambda: self._step_two_ranks(r0, s0, r1, s1, [], []),
                    lambda: (
                        {q.rid: q.epd_mm_ready for q in s0.waiting_queue}.get("reqB")
                        is True
                    ),
                )
                self.assertEqual(
                    (c0.entries["ns0:10"].ref_count, c0.entries["ns0:20"].ref_count),
                    (0, 1),
                )
                for s in (s0, s1):
                    qb = [q for q in s.waiting_queue if q.rid == "reqB"][0]
                    s.waiting_queue.remove(qb)
                    release_epd_slots(qb.multimodal_inputs)
                self.assertEqual(c0.entries["ns0:20"].ref_count, 0)

                # NULL mode L2 miss aborts directly with 503
                self._poll_until(
                    lambda: self._step_two_ranks(r0, s0, r1, s1, [], []),
                    lambda: bool(s0.streamed_aborts),
                )
                self.assertEqual(
                    (
                        s0.streamed_aborts[0].rid,
                        s0.streamed_aborts[0].finished_reason.status_code,
                    ),
                    ("reqA", HTTPStatus.SERVICE_UNAVAILABLE),
                )

                # PREFILL (1P1D) mode L2 miss aborts disagg_kv_sender cleanly with 503
                s0.disaggregation_mode = s1.disaggregation_mode = (
                    DisaggregationMode.PREFILL
                )
                s0.streamed_aborts.clear()
                sender_aborts = []
                mk_sender = lambda rid: SimpleNamespace(
                    abort=lambda: sender_aborts.append(rid), clear=lambda: None
                )
                self._step_two_ranks(
                    r0,
                    s0,
                    r1,
                    s1,
                    [self._make_pull_req("reqPD", [10, 11], [0, 1])],
                    [self._make_pull_req("reqPD", [10, 11], [0, 1])],
                    kv_sender_factory=mk_sender,
                )
                self._poll_until(
                    lambda: self._step_two_ranks(r0, s0, r1, s1, [], []),
                    lambda: bool(s0.streamed_aborts),
                )
                self.assertEqual(
                    s0.streamed_aborts[0].finished_reason.status_code,
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
                self.assertEqual(sender_aborts, ["reqPD", "reqPD"])
        finally:
            c0.close()
            c1.close()

        # Pre-first-chunk streaming abort(503) raises HTTPException(503) across HTTP entrypoints
        from sglang.srt.entrypoints import http_server
        from sglang.srt.entrypoints.openai import serving_chat, serving_completions
        from sglang.srt.entrypoints.openai.protocol import (
            ChatCompletionRequest,
            CompletionRequest,
        )
        from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
        from sglang.srt.entrypoints.openai.serving_completions import (
            OpenAIServingCompletion,
        )

        abort_chunk = {
            "text": "",
            "meta_info": {
                "id": "cmpl-503",
                "prompt_tokens": 8,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "finish_reason": {
                    "type": "abort",
                    "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                    "message": "EPD cache pull L2 miss",
                },
            },
            "index": 0,
        }

        async def _check_streaming_503():
            async def _gen_503(*_a, **_kw):
                yield abort_chunk

            fake_serving_cfg = SimpleNamespace(
                stream_response_default_include_usage=False,
                enable_cache_report=False,
                incremental_streaming_output=False,
                return_input_ids=False,
                return_output_ids=False,
                allow_auto_truncate=False,
                default_chat_template_kwargs=None,
                trust_request_chat_template=False,
            )

            class _TestServingChat(OpenAIServingChat):
                def __init__(self, tokenizer_manager):
                    super(OpenAIServingChat, self).__init__(tokenizer_manager)
                    self.reasoning_parser = None
                    self.tool_call_parser = None
                    self.chat_encoding_spec = None
                    self._encoding_adapter = None
                    self._doc_splitter = None

            class _TestServingCompletion(OpenAIServingCompletion):
                def __init__(self, tokenizer_manager):
                    super(OpenAIServingCompletion, self).__init__(tokenizer_manager)

            fake_tm = SimpleNamespace(
                generate_request=_gen_503,
                abort_request=Mock(),
                create_abort_task=lambda _o: None,
                server_args=fake_serving_cfg,
                request_logger=SimpleNamespace(log_requests=False),
                served_model_name="m",
            )
            with (
                patch.object(
                    serving_chat, "get_serving", return_value=fake_serving_cfg
                ),
                patch.object(
                    serving_completions, "get_serving", return_value=fake_serving_cfg
                ),
            ):
                chat_srv = _TestServingChat(fake_tm)
                with self.assertRaises(fastapi.HTTPException) as c_exc:
                    await chat_srv._handle_streaming_request(
                        GenerateReqInput(text="hi", stream=True),
                        ChatCompletionRequest(
                            model="m",
                            messages=[{"role": "user", "content": "hi"}],
                            stream=True,
                        ),
                        Mock(),
                    )
                self.assertEqual(c_exc.exception.status_code, 503)

                comp_srv = _TestServingCompletion(fake_tm)
                with self.assertRaises(fastapi.HTTPException) as p_exc:
                    await comp_srv._handle_streaming_request(
                        GenerateReqInput(text="hi", stream=True),
                        CompletionRequest(model="m", prompt="hi", stream=True),
                        Mock(),
                    )
                self.assertEqual(p_exc.exception.status_code, 503)

                chat_srv._validate_request = lambda _r: None
                chat_srv._apply_preferred_sampling_params = lambda r: r
                chat_srv._convert_to_internal_request = lambda r, _raw: (
                    GenerateReqInput(text="hi", stream=True),
                    r,
                )
                chat_resp = await chat_srv.handle_request(
                    ChatCompletionRequest(
                        model="m",
                        messages=[{"role": "user", "content": "hi"}],
                        stream=True,
                    ),
                    Mock(),
                )
                self.assertEqual(chat_resp.status_code, 503)

            fake_gs = SimpleNamespace(
                tokenizer_manager=SimpleNamespace(
                    generate_request=_gen_503,
                    abort_request=Mock(),
                    create_abort_task=lambda _o: None,
                )
            )
            fake_req = SimpleNamespace(
                headers={},
                is_disconnected=AsyncMock(return_value=False),
                json=AsyncMock(return_value={"text": "hi", "stream": True}),
            )
            with patch.object(http_server, "_global_state", fake_gs):
                with self.assertRaises(fastapi.HTTPException) as g_exc:
                    await http_server.generate_request(
                        GenerateReqInput(text="hi", stream=True), fake_req
                    )
                self.assertEqual(g_exc.exception.status_code, 503)

            # Mid-stream abort(503) after tokens already streamed stays an SSE error chunk on HTTP 200
            async def _gen_midstream_503(*_a, **_kw):
                yield {
                    "text": "ok",
                    "meta_info": {
                        "id": "cmpl-mid",
                        "prompt_tokens": 8,
                        "completion_tokens": 1,
                        "cached_tokens": 0,
                        "finish_reason": None,
                    },
                    "index": 0,
                }
                yield {
                    **abort_chunk,
                    "meta_info": {**abort_chunk["meta_info"], "completion_tokens": 1},
                }

            fake_gs.tokenizer_manager.generate_request = _gen_midstream_503
            with patch.object(http_server, "_global_state", fake_gs):
                mid_resp = await http_server.generate_request(
                    GenerateReqInput(text="hi", stream=True), fake_req
                )
                self.assertEqual(mid_resp.status_code, 200)
                chunks = [chunk async for chunk in mid_resp.body_iterator]
                self.assertTrue(any(b"EPD cache pull L2 miss" in c for c in chunks))

        asyncio.run(_check_streaming_503())

    def test_window_limit_page_budget_pp_sync_and_oversize_400(self):
        l2 = _InMemoryL2Store()
        r0, c0, s0 = self._make_rank_receiver(0, 1, l2)
        pp1_s = self._make_mock_sched()
        (tr0, tc0, ts0), (tr1, tc1, ts1) = (
            self._make_rank_receiver(0, 2, l2),
            self._make_rank_receiver(1, 2, l2),
        )
        try:
            # 1) Unready MM scan cap holds mm_tail inactive without timeout; draining head activates mm_tail & syncs PP1 in order
            _put_l2(l2, "ns0:800", torch.ones((4, 32), dtype=torch.bfloat16))
            _put_l2(l2, "ns0:801", torch.ones((4, 32), dtype=torch.bfloat16))
            with (
                patch.object(pc, "EPD_MAX_PREFETCH_SCAN_REQS", 1),
                patch.object(pc, "EPD_CACHE_WAIT_TIMEOUT_S", 0.04),
                patch.object(pc, "EPD_PREFETCH_RETRY_INTERVAL_S", 0.001),
            ):
                self._step_one_rank(
                    r0,
                    s0,
                    [
                        self._make_text_req("t0"),
                        self._make_pull_req("mm_head", [800], [0]),
                        self._make_pull_req("mm_tail", [801], [0]),
                    ],
                    pp1_sched=pp1_s,
                )
                self.assertNotIn("ns0:801", c0.entries)
                time.sleep(0.06)
                self._poll_until(
                    lambda: self._step_one_rank(r0, s0, [], pp1_sched=pp1_s),
                    lambda: s0.waiting_queue[-1].epd_mm_ready,
                )
                self.assertEqual(s0.streamed_aborts, [])
                self.assertTrue(pp1_s.waiting_queue[1].epd_mm_ready)
                self.assertTrue(pp1_s.waiting_queue[2].epd_mm_ready)
                self.assertEqual(
                    [q.rid for q in s0.waiting_queue],
                    ["t0", "mm_head", "mm_tail"],
                )
                for q in list(s0.waiting_queue):
                    q.release_multimodal_inputs()
                s0.waiting_queue.clear()
                pp1_s.waiting_queue.clear()

            # 2) Oversized request fails fast with 400 + page budget throttles window
            c0._pull_cache_manager_ref = r0._pull_cache_manager
            r0._pull_cache_manager.drain_deferred_unpins()
            n_img = max(1, int(c0.vision_pool.num_pages * 0.35))
            reqs = []
            for idx in range(3):
                hs = [10000 + idx * 100 + j for j in range(n_img)]
                for h in hs:
                    _put_l2(l2, f"ns0:{h}", torch.ones((4, 32), dtype=torch.bfloat16))
                reqs.append(self._make_pull_req(f"reqW_{idx}", hs, [0] * n_img))
            too_many = c0.vision_pool.num_pages + 2
            big = self._make_pull_req(
                "big", list(range(5000, 5000 + too_many)), [0] * too_many
            )
            self._step_one_rank(r0, s0, [big] + reqs)
            self._step_one_rank(r0, s0, [])
            self.assertEqual(
                s0.streamed_aborts[0].finished_reason.status_code,
                HTTPStatus.BAD_REQUEST,
            )
            self._poll_until(
                lambda: self._step_one_rank(r0, s0, []),
                lambda: sum(q.epd_mm_ready for q in s0.waiting_queue) >= 2,
            )
            self.assertEqual(
                [q.rid for q in s0.waiting_queue if q.epd_mm_ready],
                ["reqW_0", "reqW_1"],
            )
            self.assertFalse(s0.waiting_queue[2].epd_mm_ready)
            for q in list(s0.waiting_queue):
                q.release_multimodal_inputs()

            # 3) Asymmetric TP page budget + LPM front insertion + non-owner rank readiness
            tc0.vision_pool.num_pages = tc1.vision_pool.num_pages = 4
            tr0._pull_cache_manager.max_pinned_ratio = (
                tr1._pull_cache_manager.max_pinned_ratio
            ) = 0.75
            for h in range(900, 908):
                _put_l2(l2, f"ns0:{h}", torch.ones((4, 32), dtype=torch.bfloat16))
            with patch.object(pc, "EPD_PREFETCH_RETRY_INTERVAL_S", 0.005):
                mk_tp = lambda: [
                    self._make_pull_req("reqA", [900, 901, 902], [0, 0, 0]),
                    self._make_pull_req("reqB", [903, 904, 905], [0, 0, 1]),
                    self._make_pull_req("reqC_r1_only", [906], [1]),
                ]
                self._step_two_ranks(tr0, ts0, tr1, ts1, mk_tp(), mk_tp())
                self._poll_until(
                    lambda: self._step_two_ranks(tr0, ts0, tr1, ts1, [], []),
                    lambda: (
                        [q for q in ts0.waiting_queue if q.rid == "reqA"][
                            0
                        ].epd_mm_ready
                        and [q for q in ts0.waiting_queue if q.rid == "reqC_r1_only"][
                            0
                        ].epd_mm_ready
                    ),
                )
                self.assertFalse(
                    [q for q in ts0.waiting_queue if q.rid == "reqB"][0].epd_mm_ready
                )
                self.assertTrue(
                    [q for q in ts1.waiting_queue if q.rid == "reqC_r1_only"][
                        0
                    ].epd_mm_ready
                )
                self._step_two_ranks(
                    tr0,
                    ts0,
                    tr1,
                    ts1,
                    [self._make_pull_req("reqLPM", [907], [0])],
                    [self._make_pull_req("reqLPM", [907], [0])],
                )
                ts0.waiting_queue = [ts0.waiting_queue[-1]] + ts0.waiting_queue[:-1]
                ts1.waiting_queue = [ts1.waiting_queue[-1]] + ts1.waiting_queue[:-1]
                for s in (ts0, ts1):
                    qa = [q for q in s.waiting_queue if q.rid == "reqA"][0]
                    s.waiting_queue.remove(qa)
                    release_epd_slots(qa.multimodal_inputs)
                self._poll_until(
                    lambda: self._step_two_ranks(tr0, ts0, tr1, ts1, [], []),
                    lambda: (
                        [q for q in ts0.waiting_queue if q.rid == "reqB"][
                            0
                        ].epd_mm_ready
                        and [q for q in ts0.waiting_queue if q.rid == "reqLPM"][
                            0
                        ].epd_mm_ready
                    ),
                )
                for q in list(ts0.waiting_queue) + list(ts1.waiting_queue):
                    q.release_multimodal_inputs()

            # 4) 3-bit SHM status pack/unpack round-trip across >1 word
            sample = [0, 1, 2, 3, 4] * 7 + [1, 0, 4]
            self.assertEqual(
                pc._unpack_pull_statuses(pc._pack_pull_statuses(sample), len(sample)),
                sample,
            )
        finally:
            c0.close()
            tc0.close()
            tc1.close()


class TestSegmentedH2DAndAttentionDPTopology(unittest.TestCase):
    def test_segmented_h2d_prefix_skip_pp_strip_and_deferred_unpin(self):
        dev = (
            torch.device("cuda", 0)
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        l2 = _InMemoryL2Store()
        helper = TestPullCacheQueueAndBudget()
        r0, c0, s0 = helper._make_rank_receiver(0, 1, l2)
        try:
            t0 = (
                torch.arange(0, 128, dtype=torch.float32).to(torch.bfloat16).view(4, 32)
            )
            t1 = (
                torch.arange(1000, 1128, dtype=torch.float32)
                .to(torch.bfloat16)
                .view(4, 32)
            )
            _put_l2(l2, "ns0:501", t0)
            _put_l2(l2, "ns0:502", t1)
            out_reqs = helper._step_one_rank(
                r0,
                s0,
                [
                    helper._make_pull_req(
                        "reqH2D", [501, 502], [0, 0], prompt=[7, IMG, 9, IMG, 8]
                    )
                ],
            )
            unpickled = pickle.loads(
                pickle.dumps(strip_epd_stage0_metadata_for_next_pp_stage(out_reqs))
            )
            self.assertTrue(unpickled[0].epd_pull_pending)
            helper._poll_until(
                lambda: helper._step_one_rank(r0, s0, []),
                lambda: s0.waiting_queue[0].epd_mm_ready,
            )
            adm_req = s0.waiting_queue[0]
            mark_epd_slots_read([adm_req.multimodal_inputs])
            adm_req.multimodal_inputs.mm_items[0].model_specific_data[
                EPD_SEG_RELEASED_KEY
            ] = True
            emb = _get_segmented_precomputed_embedding(
                adm_req.multimodal_inputs.mm_items,
                [0, 2],
                prefix_length=[11],
                extend_length=[3],
                tp_group_override=SimpleNamespace(rank_in_group=0, world_size=1),
                device_override=dev,
            )
            self.assertTrue(torch.equal(emb.cpu(), t1[2:4]))
            with self.assertRaisesRegex(RuntimeError, "already released"):
                _get_segmented_precomputed_embedding(
                    adm_req.multimodal_inputs.mm_items,
                    [0, 2],
                    prefix_length=[0],
                    extend_length=[14],
                    tp_group_override=SimpleNamespace(rank_in_group=0, world_size=1),
                    device_override=dev,
                )
            adm_req.release_multimodal_inputs()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            r0._pull_cache_manager.drain_deferred_unpins()
            self.assertEqual(
                (c0.entries["ns0:501"].ref_count, c0.entries["ns0:502"].ref_count),
                (0, 0),
            )
        finally:
            c0.close()

    def test_pp_disagg_prefill_overlap_prefetch_and_skipper_bypass(self):
        from sglang.srt.managers import scheduler_pp_mixin
        from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin

        class _StopLoop(Exception):
            pass

        class _DummyEvent:
            def synchronize(self):
                pass

        def _run_pp0(
            batches, incoming_batches, *, recv_skipper=None, attn_dp_enabled=False
        ):
            events = []
            recv_iter = iter(incoming_batches)

            stage = SchedulerPPMixin()
            stage.pp_loop_size = 1
            stage.pp_group = SimpleNamespace(
                is_first_rank=True, is_last_rank=False, cpu_group=None
            )
            stage._pp_pd_early_send_enabled = lambda: False
            stage.request_receiver = SimpleNamespace(
                recv_skipper=recv_skipper,
                scripted_scheduler_hook=None,
            )
            stage.enable_staging = False
            stage.enable_unified_cache_external_linker = False
            stage.send_req_work = []
            stage._pp_verdict_send_work = []
            stage.last_rank_comm_queue = None
            stage.disagg_prefill_transfer_queue = []
            stage.launch_event = _DummyEvent()
            stage.pause_state = SimpleNamespace(may_launch=lambda: True)
            stage.invariant_checker = SimpleNamespace(run=lambda *a: None)
            stage.dp_attn_adapter = SimpleNamespace(
                maybe_prepare_mlp_sync_batch=lambda b: b
            )

            def _init_state():
                stage.mbs = [None]
                stage.running_mbs = [SimpleNamespace(batch_is_full=False)]
                stage.last_mbs = [None]
                stage.mb_metadata = [None]
                stage.pp_outputs = None

            prefetched_q = []

            def _prefetch():
                batch_reqs = next(recv_iter)
                events.append(("prefetch", [r.rid for r in batch_reqs]))
                prefetched_q.append(batch_reqs)

            def _ingest(**_kw):
                if prefetched_q:
                    batch_reqs = prefetched_q.pop(0)
                else:
                    batch_reqs = next(recv_iter)
                    events.append(("recv_sync", [r.rid for r in batch_reqs]))
                events.append(("ingest", [r.rid for r in batch_reqs]))
                return batch_reqs

            plan_iter = iter(batches)
            stage.init_pp_loop_state = _init_state
            stage.increment_scheduler_iterations = lambda: None
            stage._pp_mark_capacity_digest = lambda: None
            stage._pp_check_capacity_digest = lambda: None
            stage._pp_send_capacity_digest = lambda: None
            stage._pp_answer_verdict_requests = lambda: None
            stage._pp_finish_flush = lambda: None
            stage._pp_finish_checkpoint = lambda: None
            stage._pp_apply_war_barrier = lambda: None
            stage.process_pending_chunked_abort = lambda: None
            stage._prefetch_pp0_requests = _prefetch
            stage._pp_ingest_requests = _ingest
            stage.ingest_requests = _ingest
            stage._pp_commit_comm_work = lambda w: None
            stage.process_bootstrapped_queue = lambda: None
            stage._pp_pd_get_prefill_transferred_ids = lambda: []
            stage.process_prefill_chunk = lambda **kw: None
            stage._process_hicache_events = lambda: None
            stage.get_new_batch_prefill = lambda rb: SimpleNamespace(
                running_batch=rb, batch_to_run=next(plan_iter, None)
            )
            stage._pp_recv_proxy_tensors = lambda: None
            stage._pp_commit_proxy_send_work = lambda: None
            stage._pp_launch_batch = lambda mb_id, batch, *a: (
                events.append(("launch", batch.name))
                or (SimpleNamespace(), _DummyEvent())
            )
            stage._pp_commit_send_output_work_and_preprocess_output_tensors = (
                lambda *a: (None, None, _DummyEvent())
            )
            stage._pp_pd_send_consensus_release_ids = lambda *a: ([], None)
            stage._pp_recv_pyobj_from_prev_stage = lambda: None
            stage._pp_process_batch_result = lambda batch, res: None
            stage.process_disagg_prefill_transfer_queue = lambda: None
            stage._pp_send_pyobj_to_next_stage = lambda payload, async_send=True: (
                events.append(
                    (
                        "send_pp1",
                        [r.rid for r in payload if hasattr(r, "rid")],
                    )
                )
                or []
            )
            stage._pp_send_proxy_to_next_stage = lambda res: events.append(
                ("send_proxy",)
            )
            stage.on_idle = lambda: (_ for _ in ()).throw(_StopLoop())

            with (
                patch.object(
                    scheduler_pp_mixin,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        pp_size=2,
                        pp_async_batch_depth=0,
                        attn_dp_enabled=attn_dp_enabled,
                    ),
                ),
                patch.object(
                    scheduler_pp_mixin.torch.distributed,
                    "all_gather_object",
                    side_effect=lambda out, val, group=None: out.__setitem__(
                        slice(None), [val] * len(out)
                    ),
                ),
            ):
                with self.assertRaises(_StopLoop):
                    stage.event_loop_pp_disagg_prefill()
            return events

        b0 = SimpleNamespace(name="B0")
        r0 = SimpleNamespace(rid="r0")
        r1 = SimpleNamespace(rid="r1")
        ev = _run_pp0(
            batches=[b0, None],
            incoming_batches=[[r0], [r1], []],
        )
        self.assertLess(ev.index(("launch", "B0")), ev.index(("prefetch", ["r1"])))
        self.assertLess(ev.index(("prefetch", ["r1"])), ev.index(("send_proxy",)))
        self.assertLess(ev.index(("send_proxy",)), ev.index(("ingest", ["r1"])))

        # With recv_skipper or attn_dp_enabled, mid-forward _prefetch_pp0_requests is bypassed
        ev_skip = _run_pp0(
            batches=[b0, None],
            incoming_batches=[[r0], [r1], []],
            recv_skipper=object(),
        )
        self.assertNotIn(("prefetch", ["r1"]), ev_skip)

        ev_dp = _run_pp0(
            batches=[b0, None],
            incoming_batches=[[r0], [r1], []],
            attn_dp_enabled=True,
        )
        self.assertNotIn(("prefetch", ["r1"]), ev_dp)

    def test_receiver_mode_guards_attention_dp_topology_and_fallback(self):
        args = ServerArgs(
            model_path="dummy",
            decode_mm_metadata_only=True,
            disaggregation_mode="prefill",
            language_only=True,
            encoder_transfer_backend="mooncake",
            encoder_urls=["http://127.0.0.1:30000"],
        )
        self.assertTrue(args.decode_mm_metadata_only)
        # auto resolves to zmq_to_scheduler by default
        from sglang.srt.server_args import resolve_encoder_transfer_backend

        auto_args = ServerArgs(
            model_path="dummy",
            language_only=True,
            encoder_urls=["http://127.0.0.1:30000"],
        )
        self.assertEqual(auto_args.encoder_transfer_backend, "auto")
        self.assertEqual(
            resolve_encoder_transfer_backend(
                auto_args.encoder_transfer_backend, "prefill", 4
            ),
            "zmq_to_scheduler",
        )

        def _mk_receiver(mode, tp_size, attn_dp_size=1, attn_cp_size=1, pull_env="1"):
            fake_grp = SimpleNamespace(
                ranks=list(range(max(tp_size // attn_dp_size, 1)))
            )
            with (
                patch.dict(os.environ, {"SGLANG_EPD_PULL_CACHE": pull_env}),
                patch.object(
                    er,
                    "get_disagg",
                    return_value=SimpleNamespace(
                        disaggregation_mode=mode,
                        disaggregation_ib_device=None,
                        encoder_transfer_backend="mooncake",
                        encoder_urls=["http://127.0.0.1:30000"],
                    ),
                ),
                patch.object(
                    er,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        pp_rank=0,
                        tp_rank=0,
                        tp_size=tp_size,
                        tp_group=fake_grp,
                        attn_dp_size=attn_dp_size,
                        attn_cp_size=attn_cp_size,
                        attn_tp_rank=0,
                        attn_tp_group=fake_grp,
                        nnodes=1,
                    ),
                ),
                patch.object(
                    er, "get_serving", return_value=SimpleNamespace(host="127.0.0.1")
                ),
                patch.object(
                    er,
                    "get_device",
                    return_value=SimpleNamespace(device="cpu", gpu_id=0),
                ),
                patch.object(
                    er,
                    "get_mooncake_transfer_engine",
                    return_value=SimpleNamespace(register=lambda *a: None),
                ),
                patch.object(er, "EmbeddingPool", side_effect=lambda *a, **kw: "pool"),
            ):
                return er.MMReceiverHTTP(
                    server_args=args,
                    hf_config=None,
                    encode_urls=["http://127.0.0.1:30000"],
                    scheduler=SimpleNamespace(waiting_queue=[], model_config=None),
                )

        # 1) Decode mode disables pull_cache, allocates no EmbeddingPool, and passes requests through
        dec_rec = _mk_receiver("decode", tp_size=8, attn_dp_size=8)
        self.assertFalse(dec_rec.use_pull_cache)
        self.assertIsNone(dec_rec.embedding_pool)
        with patch.object(
            er,
            "get_disagg",
            return_value=SimpleNamespace(disaggregation_mode="decode"),
        ):
            self.assertEqual(dec_rec.process_waiting_requests(["dummy"])[0], ["dummy"])

        # 2) Multi-P standard TP (attn_dp_size=1, tp_size=4) -> seg_world=4
        tp4_rec = _mk_receiver("prefill", tp_size=4, attn_dp_size=1)
        self.assertTrue(tp4_rec.use_pull_cache)
        self.assertEqual(tp4_rec.seg_world, 4)

        # 3) Single-instance Attention-DP: TP8/DP8 -> seg_world=1; TP8/DP4 -> seg_world=2
        dp8_rec = _mk_receiver("prefill", tp_size=8, attn_dp_size=8)
        self.assertTrue(dp8_rec.use_pull_cache)
        self.assertEqual(dp8_rec.seg_world, 1)

        dp4_rec = _mk_receiver("prefill", tp_size=8, attn_dp_size=4)
        self.assertTrue(dp4_rec.use_pull_cache)
        self.assertEqual(dp4_rec.seg_world, 2)

        # 4) attn_dp_size > 1 AND attn_cp_size > 1 raises ValueError
        with self.assertRaisesRegex(ValueError, "attn_dp_size"):
            _mk_receiver("prefill", tp_size=8, attn_dp_size=2, attn_cp_size=2)

        # 5) SGLANG_EPD_PULL_CACHE=0 falls back to legacy Mooncake RDMA push path
        fallback_rec = _mk_receiver("prefill", tp_size=2, attn_dp_size=1, pull_env="0")
        self.assertFalse(fallback_rec.use_pull_cache)


class TestEpdRlCacheLifecycle(unittest.TestCase):
    @staticmethod
    async def _async_record(target, val):
        target.append(val)

    def test_encoder_gpu_cache_mm_encoder_and_dp_dispatcher_close_idempotent(self):
        routes = {getattr(r, "path", None) for r in ehs.app.routes}
        self.assertNotIn("/flush_cache", routes)
        self.assertIn("/update_weight_version", routes)
        self.assertIn("/scheduler_receive_meta_data", routes)

        registered, unregistered, closed = [], [], []

        class _StubEmbeddingStore:
            def register_buffer(self, t):
                registered.append(t.numel())

            def unregister_buffer(self, t):
                unregistered.append(t.numel())

            def close(self):
                closed.append(True)

        stub_store = _StubEmbeddingStore()
        cache = EncoderGpuEmbeddingCache(
            embedding_store=stub_store,
            embedding_dim=16,
            dtype=torch.float32,
            device="cpu",
            max_pool_size_gb=0.001,
        )
        self.assertEqual(len(registered), 1)
        runs = cache.allocator.allocate(32, cache.page_size)
        cache.entries["k1"] = _GpuCacheEntry(
            key="k1", num_tokens=32, page_runs=runs, ready=True, ref_count=0
        )

        enc = _TestMMEncoder()
        enc.background_tasks = set()
        enc.mm_global_cache = cache
        enc.mm_cache = MultiModalStaticCache(1024 * 1024)
        executor_shutdowns = []
        enc.executor = SimpleNamespace(
            shutdown=lambda wait=False, cancel_futures=False: executor_shutdowns.append(
                (wait, cancel_futures)
            )
        )
        sock_closed = []
        enc.schedule_socket = SimpleNamespace(
            close=lambda linger=0: sock_closed.append(linger)
        )

        async def _test_lifespan_and_runtime():
            stopped_sched, terminated_tp = [], []
            rt = EncoderRuntime(
                encoder=enc,
                scheduler=SimpleNamespace(
                    start=lambda: None,
                    stop=lambda: self._async_record(stopped_sched, True),
                ),
                send_sockets=[
                    SimpleNamespace(close=lambda linger=0: sock_closed.append(linger))
                ],
                zmq_context=None,
                tp_processes=[
                    SimpleNamespace(
                        is_alive=lambda: not bool(terminated_tp),
                        terminate=lambda: terminated_tp.append("term"),
                        join=lambda timeout=None: None,
                    )
                ],
            )
            old_rt, old_dp = ehs.local_runtime, ehs.dp_dispatcher
            try:
                ehs.local_runtime = rt
                ehs.dp_dispatcher = None
                async with ehs._lifespan(ehs.app):
                    rt.start = lambda: None
            finally:
                ehs.local_runtime, ehs.dp_dispatcher = old_rt, old_dp

            self.assertEqual(stopped_sched, [True])
            self.assertEqual(terminated_tp, ["term"])
            self.assertEqual(len(unregistered), 1)
            self.assertEqual(len(closed), 1)
            self.assertEqual(cache.pool_tensor.numel(), 0)
            self.assertEqual(len(cache.entries), 0)
            self.assertEqual(executor_shutdowns, [(False, True)])
            # Idempotent second close
            enc.close()
            cache.close()
            self.assertEqual(len(unregistered), 1)
            self.assertEqual(len(closed), 1)

            # Verify DPDispatcher.stop() runs via _lifespan finally
            dp_terminated = []
            fake_proc = SimpleNamespace(
                is_alive=lambda: not bool(dp_terminated),
                terminate=lambda: dp_terminated.append("dp_term"),
                join=lambda timeout=None: None,
                kill=lambda: dp_terminated.append("dp_kill"),
            )
            dp_sock_closed = []
            disp = DPDispatcher(
                dp_size=1,
                dispatch_sockets=[
                    SimpleNamespace(
                        close=lambda linger=0: dp_sock_closed.append(linger)
                    )
                ],
                release_sockets=[
                    SimpleNamespace(
                        close=lambda linger=0: dp_sock_closed.append(linger)
                    )
                ],
                result_socket=SimpleNamespace(
                    close=lambda linger=0: dp_sock_closed.append(linger)
                ),
                worker_processes=[fake_proc],
            )
            disp.start = lambda: disp.background_tasks.add(
                asyncio.create_task(asyncio.sleep(10))
            )
            try:
                ehs.dp_dispatcher = disp
                ehs.local_runtime = None
                async with ehs._lifespan(ehs.app):
                    pass
            finally:
                ehs.local_runtime, ehs.dp_dispatcher = old_rt, old_dp
            self.assertEqual(dp_terminated, ["dp_term"])
            self.assertEqual(len(dp_sock_closed), 3)

        asyncio.run(_test_lifespan_and_runtime())

    def test_pp0_pull_cache_and_weight_updater_release_resume_and_close(self):
        unregistered, closed = [], []

        class _FakeReaderStore:
            def register_buffer(self, t):
                pass

            def unregister_buffer(self, t):
                unregistered.append(t.numel())

            def close(self):
                closed.append(True)

            def batch_get_into_multi_buffers(self, h, p, s):
                return [True] * len(h)

        ctrl = EmbeddingCacheController(
            tp_rank=0,
            tp_size=1,
            embedding_store=None,
            max_pool_size_gb=0.002,
            hidden_dims={Modality.IMAGE: 16},
            all_rank_get=False,
            dtype=torch.float32,
        )
        ctrl.attach_embedding_store(_FakeReaderStore())
        mgr = _EPDPullCacheManager(
            hf_config=None,
            dtype=torch.float32,
            tp_rank=0,
            gpu_id=0,
            host="127.0.0.1",
            cache_controller=ctrl,
        )

        from sglang.srt.managers.scheduler_components import weight_updater as wu_mod

        # Wire SchedulerWeightUpdaterManager to verify MEMORY_TYPE_MM_CACHE and GPU_MEMORY_TYPE_KV_CACHE
        with patch.object(
            wu_mod,
            "get_parallel",
            return_value=SimpleNamespace(tp_group=SimpleNamespace(cpu_group=None)),
        ):
            w_mgr = SchedulerWeightUpdaterManager(
                tp_worker=None,
                draft_worker=None,
                memory_saver_adapter=SimpleNamespace(
                    pause=Mock(), resume=Mock(), enabled=False
                ),
                flush_cache=Mock(),
                is_fully_idle=lambda ignore_waiting=False: True,
                scheduler=SimpleNamespace(
                    _engine_paused=False,
                    pause_state=SimpleNamespace(paused=False),
                    disaggregation_mode=DisaggregationMode.PREFILL,
                    disagg_prefill_bootstrap_queue=SimpleNamespace(
                        release_memory_occupation=Mock(),
                        resume_memory_occupation=Mock(),
                    ),
                    mm_receiver=SimpleNamespace(_pull_cache_manager=mgr),
                ),
            )

        with (
            patch.object(
                wu_mod, "control_request_all_gather_object", side_effect=lambda x: [x]
            ),
            patch.object(wu_mod, "control_request_barrier", side_effect=lambda: None),
        ):
            ctrl.reserve_waiting_keys(["img-1"], [32], Modality.IMAGE)
            # While WAITING is active, release_memory_occupation refuses cleanly
            with self.assertRaisesRegex(RuntimeError, "active"):
                w_mgr.release_memory_occupation(
                    ReleaseMemoryOccupationReqInput(tags=[MEMORY_TYPE_MM_CACHE])
                )

            ctrl.release_waiting_keys(["img-1"])
            w_mgr.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(tags=[MEMORY_TYPE_MM_CACHE])
            )
            self.assertTrue(ctrl._memory_released)
            self.assertIsNone(ctrl.embedding_store)
            self.assertEqual(ctrl.vision_pool.tensor.numel(), 0)
            self.assertGreaterEqual(len(unregistered), 1)
            self.assertEqual(len(closed), 1)

            # Resume via weight_updater recreates host pools; ensure_store re-attaches fresh reader store
            w_mgr.resume_memory_occupation(
                ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
            )
            self.assertFalse(ctrl._memory_released)
            self.assertNotIn(MEMORY_TYPE_MM_CACHE, w_mgr.offload_tags)
            self.assertGreater(ctrl.vision_pool.tensor.numel(), 0)

        fresh_stores = []
        mgr._create_reader_store = lambda cfg: (
            s := _FakeReaderStore(),
            fresh_stores.append(s),
            s,
        )[-1]
        mgr.ensure_store({"master_server_address": "127.0.0.1:50051"})
        self.assertEqual(len(fresh_stores), 1)

        # Even if WAITING keys remain on process teardown, mgr.close() forces full RDMA deregistration
        ctrl.reserve_waiting_keys(["img-interrupted"], [32], Modality.IMAGE)
        mgr.close()
        self.assertTrue(ctrl._memory_released)
        self.assertIsNone(ctrl.embedding_store)
        self.assertEqual(ctrl.vision_pool.tensor.numel(), 0)
        self.assertEqual(len(closed), 2)

    def test_pipelined_cache_only_touch_keys_and_post_put_lease_retry(self):
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store import (
            MooncakeEmbeddingStore,
        )

        # 1. Post-PUT lease grant retries once if a 0ms-lease key is evicted before BatchExistKey
        put_calls, exist_calls = [], []
        evicted_once = {"done": False}
        live = set()

        def _put_from(ks, ps, sz):
            put_calls.append(list(ks))
            for k in ks:
                live.add(k)
            if not evicted_once["done"] and "emb_new" in live:
                evicted_once["done"] = True
                live.remove("emb_new")
            return [0 for _ in ks]

        def _is_exist(ks):
            exist_calls.append(list(ks))
            return [1 if k in live else 0 for k in ks]

        fake_mc_store = SimpleNamespace(
            setup=lambda *a: 0,
            batch_put_from=_put_from,
            batch_put_from_multi_buffers=_put_from,
            batch_is_exist=_is_exist,
        )
        with patch.object(
            MooncakeEmbeddingStore,
            "_import_mooncake_store",
            return_value=lambda: fake_mc_store,
        ):
            mc = MooncakeEmbeddingStore(
                {
                    "master_server_address": "127.0.0.1:50051",
                    "local_hostname": "127.0.0.1",
                }
            )
        ok_map = mc.batch_put_from_multi_buffers(
            ["new"], [[123]], [[64]], skip_exist_check=True
        )
        self.assertEqual(ok_map, [True])
        self.assertEqual(put_calls, [["emb_new"], ["emb_new"]])
        self.assertEqual(exist_calls, [["emb_new"], ["emb_new"]])

        # 2. L2 hit refreshes local GPU HBM L1 EvictableLRU via touch_keys, and
        #    encode_cache_only_pipelined lets hits bypass a blocked ViT miss
        l2, dim = _InMemoryL2Store(), 32
        cache = EncoderGpuEmbeddingCache(
            embedding_store=l2,
            embedding_dim=dim,
            dtype=torch.bfloat16,
            device="cpu",
            max_pool_size_gb=0.001,
        )
        io_ex = concurrent.futures.ThreadPoolExecutor(max_workers=4)
        pre_ex = concurrent.futures.ThreadPoolExecutor(max_workers=4)
        enc = _TestMMEncoder()
        try:
            ps = cache.page_size
            cache.num_pages = 2
            cache.allocator.free_ranges = [(0, 2)]
            enc.rank, enc.profiler, enc._mm_cache_model_id = 0, None, "/m@None"
            enc.transfer_backend = "mooncake"
            enc.update_weight_version("v1")
            enc.mm_global_cache, enc._embedding_dims, enc._element_size = (
                cache,
                {Modality.IMAGE: dim},
                2,
            )
            enc.preprocessor = SimpleNamespace(
                io_executor=io_ex, preproc_executor=pre_ex
            )
            id_calls = []

            def _ident(item, content_hash=None):
                id_calls.append(item)
                s = str(item)
                if "hit_old" in s:
                    h = 101
                elif "hit_2" in s:
                    h = 102
                elif "miss_after" in s:
                    h = 1000
                else:
                    h = 999
                return (f"snap_{h}", {}, [1, 4, 2], h)

            enc.identity_processor = SimpleNamespace(
                epd_image_identity=_ident,
                epd_preprocess_image=lambda s, c: (
                    torch.zeros((8, 16), dtype=torch.bfloat16),
                    torch.tensor([[1, 4, 2]], dtype=torch.long),
                ),
                spatial_merge_size=2,
            )
            vit_gate = threading.Event()
            vit_entered = threading.Event()
            vit_runs = []

            def _slow_vit(ctx, outs, cnts):
                vit_runs.append(len(outs))
                vit_entered.set()
                vit_gate.wait(timeout=3.0)
                return [
                    torch.full((int(c), dim), 5.0, dtype=torch.bfloat16) for c in cnts
                ]

            enc._forward_preprocessed = _slow_vit

            k_old = enc._mm_cache_key(101)
            k_two = enc._mm_cache_key(102)
            cache.store_and_put_batch(
                [k_old, k_two],
                [
                    torch.full((ps, dim), 1.0, dtype=torch.bfloat16),
                    torch.full((ps, dim), 2.0, dtype=torch.bfloat16),
                ],
            )
            # Before hit request: k_old is oldest in L1 EvictableLRU
            self.assertEqual(list(cache.evictable.keys()), [k_old, k_two])

            async def _run_concurrent():
                miss_req1 = {
                    "req_id": "miss_1",
                    "modality": "image",
                    "mm_items": ["data:image/png;base64,miss_new"],
                    "cache_only": True,
                }
                miss_req2 = {
                    "req_id": "miss_2",
                    "modality": "image",
                    "mm_items": ["data:image/png;base64,miss_new"],
                    "cache_only": True,
                }
                t1 = asyncio.create_task(execute_encode_pipeline(enc, None, miss_req1))
                t2 = asyncio.create_task(execute_encode_pipeline(enc, None, miss_req2))
                await asyncio.to_thread(vit_entered.wait, 2.0)

                # While ViT is blocked on miss_new, L2-hit request finishes immediately
                # and refreshes k_old to most-recent in L1 EvictableLRU, using data: cache
                t0 = time.perf_counter()
                for idx in range(2):
                    hit_req = {
                        "req_id": f"hit_{idx}",
                        "modality": "image",
                        "mm_items": ["data:image/png;base64,hit_old"],
                        "cache_only": True,
                    }
                    res = await execute_encode_pipeline(enc, None, hit_req)
                    self.assertEqual(res["item_hashes_hex"], ["65"])
                hit_ms = (time.perf_counter() - t0) * 1000.0
                self.assertLess(hit_ms, 200.0)
                self.assertEqual(list(cache.evictable.keys()), [k_two, k_old])

                vit_gate.set()
                r1, r2 = await asyncio.gather(t1, t2)
                self.assertEqual(r1["item_hashes_hex"], ["3e7"])
                self.assertEqual(r2["item_hashes_hex"], ["3e7"])

            asyncio.run(_run_concurrent())
            # Single-flight deduplicated miss_1 & miss_2 into 1 ViT image, and data: URI
            # identity cache parsed hit_old only once across the 2 hit requests
            self.assertEqual(vit_runs, [1])
            self.assertEqual(id_calls.count("data:image/png;base64,hit_old"), 1)
            # Both cold-miss requests took the has_any_local_key fast path (record_misses=True)
            # without double-counting at the secondary single-flight race check
            self.assertEqual(cache.stats["hits"], 0)
            self.assertEqual(cache.stats["misses"], 2)

            # Evict k_old from L2 only and send [new_miss, l1_hit]: has_any_local_key must not
            # double-count new_miss before falling through to repush_hits_to_l2
            l2.blobs.pop(k_old)
            mixed_res = asyncio.run(
                execute_encode_pipeline(
                    enc,
                    None,
                    {
                        "req_id": "mixed_l1_hit_and_miss",
                        "modality": "image",
                        "mm_items": [
                            "data:image/png;base64,miss_after",
                            "data:image/png;base64,hit_old",
                        ],
                        "cache_only": True,
                    },
                )
            )
            self.assertEqual(mixed_res["item_hashes_hex"], ["3e8", "65"])
            self.assertEqual(cache.stats["hits"], 1)
            self.assertEqual(cache.stats["misses"], 3)
        finally:
            vit_gate.set()
            enc.close()
            io_ex.shutdown(wait=True)
            pre_ex.shutdown(wait=True)
            cache.close()


if __name__ == "__main__":
    unittest.main()
