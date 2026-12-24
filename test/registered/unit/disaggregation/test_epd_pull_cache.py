"""Unit tests for Mooncake EPD pull-cache disaggregation and single-tier HBM cache."""

import asyncio
import concurrent.futures
import contextlib
import ctypes
import inspect
import os
import pickle
import sys
import threading
import time
import types
import unittest
from array import array
from http import HTTPStatus
from types import SimpleNamespace as SN
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import fastapi
import torch

from sglang.srt import server_args as sa
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.disaggregation.encoder import pull_cache as pc
from sglang.srt.disaggregation.encoder import receiver as er
from sglang.srt.disaggregation.encoder import server as es
from sglang.srt.disaggregation.encoder.gpu_staging_ring import EncoderGpuStagingRing
from sglang.srt.disaggregation.encoder.pull_cache import _EPDPullCacheManager
from sglang.srt.disaggregation.encoder.receiver import (
    mark_epd_slots_read,
    release_epd_slots,
)
from sglang.srt.disaggregation.encoder.runtime import execute_encode_pipeline
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers import tokenizer_manager as tm
from sglang.srt.managers.io_struct import (
    AbortReq,
    EPDPullStatusReq,
    GenerateReqInput,
    ProfileReq,
    ReleaseMemoryOccupationReqInput,
    RequestBatchWire,
    ResumeMemoryOccupationReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.mm_schedule import (
    EPD_SEG_RELEASED_KEY,
    _get_segmented_precomputed_embedding,
)
from sglang.srt.managers.mm_utils import (
    strip_epd_stage0_metadata_for_next_pp_stage,
    strip_mm_features_for_pp_relay,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalInputs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.mem_cache.embedding_cache_controller import EmbeddingCacheController
from sglang.srt.mem_cache.embedding_store import EmbeddingStore
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store import (
    MooncakeEmbeddingStore,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeBaseStore,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.minimax_m3_vl import MiniMaxM3VLProcessor
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.session.session_controller import SessionController
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
M3 = "MiniMaxM3SparseForConditionalGeneration"
IMG, IMS, IME = 100, 101, 102
MIB, GIB = 1024**2, 1024**3


class _Proc(MiniMaxM3VLProcessor):
    spatial_merge_size = 2

    def __init__(self):
        self.IM_TOKEN_ID, self.VIDEO_TOKEN_ID = IMG, 103
        self.IM_START_TOKEN_ID, self.IM_END_TOKEN_ID = IMS, IME
        self._epd_frame_token_id = None


def _proc():
    return _Proc()


class _HarnessMMEncoder(es.MMEncoder):
    def __init__(self, **kwargs):
        self.abandoned_req_ids = set()
        self.__dict__.update(kwargs)


class _HarnessMooncakeEmbeddingStore(MooncakeEmbeddingStore):
    def __init__(self, **kwargs):
        MooncakeBaseStore.__init__(self)
        self._hbm_segment_tensor = None
        self._hbm_mounted_chunks = []
        self._hbm_mounted_bytes = 0
        self._segment_name = ""
        self._replicate_config = None
        self.__dict__.update(kwargs)


class _HarnessTokenizerManager(tm.TokenizerManager):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _HarnessMMReceiverHTTP(er.MMReceiverHTTP):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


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

    def __init__(self, mode=DisaggregationMode.NULL, **kwargs):
        self.waiting_queue = []
        self.chunked_reqs = []
        self._disaggregation_mode = mode
        self._chunked_req = None
        for k, v in kwargs.items():
            setattr(self, k, v)


class _MemL2(EmbeddingStore):
    def __init__(self):
        self.blobs: dict[str, bytes] = {}

    def register_buffer(self, _t):
        pass

    def unregister_buffer(self, _t):
        pass

    def exists(self, h):
        return h in self.blobs

    def batch_is_exist(self, hs):
        return [h in self.blobs for h in hs]

    def batch_put_from_multi_buffers(self, hs, ps, szs, *, skip_exist_check=False):
        for h, pl, sl in zip(hs, ps, szs):
            self.blobs[h] = b"".join(ctypes.string_at(p, s) for p, s in zip(pl, sl))
        return [True] * len(hs)

    def batch_get_into_multi_buffers(self, hs, ps, szs):
        out = []
        for h, pl, sl in zip(hs, ps, szs):
            blob = self.blobs.get(h)
            if blob is None or len(blob) != sum(sl):
                out.append(False)
                continue
            off = 0
            for ptr, sz in zip(pl, sl):
                ctypes.memmove(ptr, blob[off : off + sz], sz)
                off += sz
            out.append(True)
        return out

    def batch_get(self, hs, ps, szs):
        return self.batch_get_into_multi_buffers(
            hs, [[p] for p in ps], [[s] for s in szs]
        )

    def batch_put(self, hs, ps, szs, *, skip_exist_check=False):
        return self.batch_put_from_multi_buffers(
            hs,
            [[p] for p in ps],
            [[s] for s in szs],
            skip_exist_check=skip_exist_check,
        )


def _put_l2(l2: _MemL2, key: str, tensor: torch.Tensor):
    t = tensor.detach().cpu().contiguous()
    l2.blobs[key] = ctypes.string_at(t.data_ptr(), t.numel() * t.element_size())


def _env(**kw):
    return patch.dict(os.environ, kw, clear=False)


def _make_enc(l2, *, dim=32, ident_fn=None, fwd_fn=None, ring_mb=1):
    cache = EncoderGpuStagingRing(
        l2, torch.bfloat16, device="cpu", ring_size_mb=ring_mb
    )
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    enc = _HarnessMMEncoder()
    pre = lambda s, c: (
        torch.zeros((8, 16), dtype=torch.bfloat16),
        torch.tensor([[1, 4, 2]]),
    )
    enc.rank, enc.profiler, enc._mm_cache_model_id = 0, None, "/m@None"
    enc.transfer_backend = "mooncake"
    enc.embedding_store, enc.staging_ring, enc.mm_global_cache = l2, cache, None
    enc._embedding_dims, enc._element_size, enc.req_states = (
        {Modality.IMAGE: dim},
        2,
        {},
    )
    enc.preprocessor = SN(io_executor=ex, preproc_executor=ex)
    enc.model = SN(get_image_feature=lambda _x: None)
    enc.identity_processor = SN(
        epd_image_identity=ident_fn
        or (lambda s, content_hash=None: (f"s_{int(s)}", {}, [1, 4, 2], int(s))),
        epd_preprocess_image=pre,
        spatial_merge_size=2,
    )
    enc.update_weight_version("v1")
    if fwd_fn is not None:
        enc._forward_preprocessed = fwd_fn
    return enc, cache, ex


class TestEncoderSingleTierCache(unittest.TestCase):
    def test_cache_only_delta_store_rejection_and_versioned_cache_keys(self):
        l2, dim, vit_n = _MemL2(), 32, []
        fwd = lambda _c, outs, cnts: (
            vit_n.append(len(outs))
            or [torch.full((int(c), dim), 3.0, dtype=torch.bfloat16) for c in cnts]
        )
        enc, cache, ex = _make_enc(l2, dim=dim, ring_mb=2, fwd_fn=fwd)
        try:
            k0 = enc._mm_cache_key(123)
            self.assertTrue(k0 == enc._mm_cache_key(123) and k0.endswith(":123"))
            enc.update_weight_version("step-2")
            self.assertNotEqual(enc._mm_cache_key(123), k0)
            other = _HarnessMMEncoder(_mm_cache_model_id="/other@None")
            other.update_weight_version("v1")
            self.assertNotEqual(other._mm_cache_key(123), k0)

            enc.update_weight_version("v1")
            k1, k2, k3 = (enc._mm_cache_key(h) for h in (111, 222, 333))
            _put_l2(l2, k1, torch.full((2, dim), 1.0, dtype=torch.bfloat16))
            _put_l2(l2, k2, torch.ones((2, dim), dtype=torch.bfloat16))
            reqs = [
                {"req_id": "r1", "mm_items": [111, 222, 333], "cache_only": True},
                {"req_id": "r2", "mm_items": [333], "cache_only": True},
            ]

            async def _run_batch():
                return await asyncio.gather(
                    *(enc.encode_cache_only_pipelined(r, Modality.IMAGE) for r in reqs)
                )

            out = asyncio.run(_run_batch())
            self.assertEqual(len(out), 2)
            self.assertEqual(
                (vit_n, reqs[0]["item_hashes_hex"]), ([1], ["6f", "de", "14d"])
            )
            self.assertTrue(all(k in l2.blobs for k in (k1, k2, k3)))
            self.assertEqual(len(enc.req_states), 0)
        finally:
            enc.close()
            ex.shutdown(wait=True)
            cache.close()

        fake_grpc_mods = {}
        if sys.modules.get("grpc_health") is None:
            gh = types.ModuleType("grpc_health")
            gh_v1 = types.ModuleType("grpc_health.v1")
            gh_v1.health_pb2 = SN(
                HealthCheckResponse=SN(SERVING=1, NOT_SERVING=2),
            )
            gh_v1.health_pb2_grpc = SN(
                HealthServicer=object,
                add_HealthServicer_to_server=lambda *_a: None,
            )
            gh.v1 = gh_v1
            fake_grpc_mods.update({"grpc_health": gh, "grpc_health.v1": gh_v1})
        if sys.modules.get("grpc_reflection") is None:
            gr = types.ModuleType("grpc_reflection")
            gr_v1 = types.ModuleType("grpc_reflection.v1alpha")
            gr_v1.reflection = SN(
                SERVICE_NAME="reflection",
                enable_server_reflection=lambda *_a: None,
            )
            gr.v1alpha = gr_v1
            fake_grpc_mods.update(
                {"grpc_reflection": gr, "grpc_reflection.v1alpha": gr_v1}
            )
        with patch.dict(sys.modules, fake_grpc_mods):
            sys.modules.pop("sglang.srt.disaggregation.encoder.grpc_server", None)
            from sglang.srt.disaggregation.encoder import grpc_server as egs

            with self.assertRaisesRegex(ValueError, "HTTP encoder server"):
                asyncio.run(
                    egs.serve_grpc_encoder(
                        ServerArgs(
                            model_path="dummy", encoder_transfer_backend="mooncake"
                        )
                    )
                )
            sys.modules.pop("sglang.srt.disaggregation.encoder.grpc_server", None)

        async def _reject():
            e2 = _HarnessMMEncoder(transfer_backend="mooncake", req_states={})
            e2.enable_admission(1)
            await e2.admit_request("push", timeout=1.0)
            await e2.admit_request("push", timeout=0.05)  # re-entry is free
            with self.assertRaises(es.MMError) as full_cm:
                await e2.admit_request("other", timeout=0.05)
            self.assertEqual(int(full_cm.exception.code), 503)
            with self.assertRaises(es.MMError) as cm:
                await execute_encode_pipeline(
                    e2, None, {"req_id": "push", "modality": "image", "mm_items": ["x"]}
                )
            self.assertEqual(int(cm.exception.code), 400)
            await e2.admit_request("next", timeout=0.2)

        asyncio.run(_reject())

    def test_vram_mount_guards_headroom_fallback_donor_and_local_preference(self):
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store import (
            MooncakeEmbeddingStore as McEmb,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store import (
            resolve_gpu_segment_bytes as res_gpu,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_vram_segment import (
            FALLBACK_VRAM_MOUNT_CHUNK_BYTES as FB_SZ,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_vram_segment import (
            MOONCAKE_SEGMENT_ALIGN_BYTES as ALIGN,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_vram_segment import (
            MountedVramSegment,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_vram_segment import (
            mount_cuda_segment_chunks as mount_chunks,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_vram_segment import (
            unmount_cuda_segment_chunks as unmount_chunks,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.segment_donor import (
            MooncakeDramSegmentDonor as Donor,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.segment_donor import (
            resolve_donor_dram_bytes as res_dram,
        )

        # 1) SIGSEGV triple guard: __init__ temporarily forces MC_STORE_MEMCPY=0 during
        #    setup() and restores it; secondary guards reject unsafe MC_STORE_MEMCPY
        #    (including "1", "auto", " 0 ") or SSD offload; TCP skips GPU mount & falls
        #    back to a CPU staging ring.
        seen_mc = []

        class _InitRaw:
            def setup(self, *a, **k):
                seen_mc.append(os.environ.get("MC_STORE_MEMCPY"))
                return 0

            get_hostname = lambda self: "10.0.0.5"
            close = lambda self: None

        cfg = dict(
            master_server_address="10.0.0.1:50051",
            metadata_server="P2PHANDSHAKE",
            protocol="rdma",
            local_hostname="10.0.0.5",
            global_segment_size=0,
        )
        with (
            _env(MC_STORE_MEMCPY="1"),
            patch.object(McEmb, "_import_mooncake_store", return_value=_InitRaw),
            self.assertLogs(level="WARNING"),
        ):
            s = McEmb(storage_config=cfg)
            self.assertEqual((seen_mc, os.environ.get("MC_STORE_MEMCPY")), (["0"], "1"))
            s.close()

        st = _HarnessMooncakeEmbeddingStore(
            store=SN(),
            config=SN(protocol="tcp", enable_ssd_offload=False),
        )
        self.assertEqual(st.mount_gpu_segment("cuda:0", "85%"), 0)
        with self.assertRaises(ValueError):
            mount_chunks(SN(), 0x10000000, 64 * MIB, protocol="tcp")

        tcp_store = SN(
            config=SN(protocol="tcp"),
            register_buffer=lambda _t: None,
            unregister_buffer=lambda _t: None,
        )
        tcp_ring = EncoderGpuStagingRing(
            tcp_store, torch.bfloat16, device="cuda:0", ring_size_bytes=2048
        )
        try:
            self.assertEqual(tcp_ring.device, torch.device("cpu"))
            self.assertFalse(tcp_ring.ring_tensor.is_cuda)
        finally:
            tcp_ring.close()

        st.config = SN(protocol="rdma", enable_ssd_offload=False)
        for bad_mc in ("1", "auto", " 0 "):
            with _env(MC_STORE_MEMCPY=bad_mc):
                with self.assertRaisesRegex(ValueError, "MC_STORE_MEMCPY"):
                    st.mount_gpu_segment("cuda:0", "85%")
                with self.assertRaisesRegex(ValueError, "MC_STORE_MEMCPY"):
                    mount_chunks(SN(), 0x10000000, 64 * MIB, protocol="rdma")

        with _env(MC_STORE_MEMCPY="0", MOONCAKE_ENABLE_SSD_OFFLOAD="0"):
            st.config = SN(protocol="rdma", enable_ssd_offload=True)
            with self.assertRaisesRegex(ValueError, "SSD offload"):
                st.mount_gpu_segment("cuda:0", "85%")
            self.assertEqual(st.mount_gpu_segment("cuda:0", "0"), 0)
            st.config = SN(protocol="rdma", enable_ssd_offload=False)
            with _env(MOONCAKE_ENABLE_SSD_OFFLOAD="true"):
                with self.assertRaisesRegex(ValueError, "SSD offload"):
                    st.mount_gpu_segment("cuda:0", "85%")

        # 2) MOONCAKE_GPU_MIN_HEADROOM_GB floor + 92% cap + 16 MiB align.
        dev = torch.device("cpu")
        with _env(MOONCAKE_GPU_MIN_HEADROOM_GB="16"):
            cases = [
                (72 * GIB, "85%", None, 56 * GIB),
                (12 * GIB, "85%", None, 0),
                (72 * GIB, "0", None, 0),
                (
                    200 * GIB + 7 * MIB,
                    "260gb",
                    None,
                    (int((200 * GIB + 7 * MIB) * 0.92) // ALIGN) * ALIGN,
                ),
                (4 * GIB, "85%", 0, (int(4 * GIB * 0.85) // ALIGN) * ALIGN),
            ]
            for free_b, spec, hr, exp in cases:
                got = res_gpu(
                    dev,
                    spec,
                    min_headroom_bytes=hr,
                    mem_info_fn=lambda _d, f=free_b: (f, f + 8 * GIB),
                )
                self.assertEqual(got, exp)

        # 3) Native pybind11 mount_segment: single mount default, 16 GiB fallback,
        #    batch unmount_segment(segment_ids), rollback on failure & Mooncake < 0.3.15 guard.
        calls, unm = [], []

        def _mk_raw(fail=lambda _i, _s: False):
            def _mount(p, sz, _pr, _l):
                if fail(len(calls), sz):
                    return {"ret": -12, "segment_ids": []}
                idx = len(calls)
                calls.append((p, sz))
                return {"ret": 0, "segment_ids": [f"seg-{idx}-{p:#x}"]}

            return SN(
                mount_segment=_mount,
                unmount_segment=lambda sids: unm.append(list(sids)) or 0,
            )

        with _env(MC_STORE_MEMCPY="0"):
            single = mount_chunks(_mk_raw(), 0x100000000, 64 * GIB, protocol="rdma")
            self.assertEqual(
                single,
                [
                    MountedVramSegment(
                        ptr=0x100000000,
                        size=64 * GIB,
                        segment_ids=("seg-0-0x100000000",),
                    )
                ],
            )
            calls.clear()
            raw_fb = _mk_raw(lambda _i, s: s > FB_SZ)
            with self.assertLogs(level="WARNING"):
                fb = mount_chunks(raw_fb, 0x200000000, 40 * GIB, protocol="rdma")
            self.assertEqual(
                fb,
                [
                    MountedVramSegment(
                        ptr=0x200000000,
                        size=16 * GIB,
                        segment_ids=("seg-0-0x200000000",),
                    ),
                    MountedVramSegment(
                        ptr=0x200000000 + 16 * GIB,
                        size=16 * GIB,
                        segment_ids=(f"seg-1-{0x200000000 + 16 * GIB:#x}",),
                    ),
                    MountedVramSegment(
                        ptr=0x200000000 + 32 * GIB,
                        size=8 * GIB,
                        segment_ids=(f"seg-2-{0x200000000 + 32 * GIB:#x}",),
                    ),
                ],
            )
            self.assertEqual(unmount_chunks(raw_fb, fb), 0)
            self.assertEqual(
                unm,
                [
                    [
                        f"seg-2-{0x200000000 + 32 * GIB:#x}",
                        f"seg-1-{0x200000000 + 16 * GIB:#x}",
                        "seg-0-0x200000000",
                    ]
                ],
            )
            calls.clear()
            unm.clear()
            with self.assertRaises(RuntimeError):
                mount_chunks(
                    _mk_raw(lambda i, _s: i == 2),
                    0x30000000,
                    80 * MIB,
                    protocol="rdma",
                    chunk_bytes=32 * MIB,
                )
            self.assertEqual(unm, [["seg-1-0x32000000", "seg-0-0x30000000"]])

            # Mooncake < 0.3.15 raises TypeError on (int, int, str, str) overload.
            legacy_store = SN(
                mount_segment=lambda *_a: (_ for _ in ()).throw(
                    TypeError("incompatible function arguments")
                )
            )
            with self.assertRaisesRegex(RuntimeError, "Mooncake >= 0.3.15"):
                mount_chunks(legacy_store, 0x40000000, 64 * MIB, protocol="rdma")

        # 4) DRAM donor sizing, segment_name & lifecycle.
        self.assertEqual(
            (
                res_dram("50%", effective_mem_bytes=2000 * GIB),
                res_dram("0", effective_mem_bytes=2000 * GIB),
            ),
            (1000 * GIB, 0),
        )
        with self.assertRaises(ValueError):
            res_dram("95%", effective_mem_bytes=2000 * GIB)
        dev_ev = []
        raw_d = type(
            "D",
            (),
            {
                "setup": lambda s, *a, **k: dev_ev.append("s") or 0,
                "get_hostname": lambda s: "10.0.0.9:15000",
                "close": lambda s: dev_ev.append("c"),
            },
        )
        donor = Donor(
            master_server_address="10.0.0.1:50051",
            segment_size="25%",
            protocol="rdma",
            local_hostname="10.0.0.9",
            effective_mem_bytes=400 * GIB,
            store_cls=raw_d,
        )
        self.assertTrue(donor.is_alive() and donor.segment_bytes == 100 * GIB)
        self.assertEqual(donor.segment_name, "10.0.0.9:15000")
        donor.close()
        self.assertEqual(
            (donor.is_alive(), donor.segment_name, dev_ev),
            (False, "10.0.0.9:15000", ["s", "c"]),
        )
        raw_d_fallback = type(
            "DF", (), {"setup": lambda s, *a, **k: 0, "close": lambda s: None}
        )
        donor_fb = Donor(
            master_server_address="10.0.0.1:50051",
            segment_size="25%",
            protocol="rdma",
            local_hostname="10.0.0.10",
            effective_mem_bytes=400 * GIB,
            store_cls=raw_d_fallback,
        )
        self.assertEqual(donor_fb.segment_name, "10.0.0.10")
        donor_fb.close()

        # 5) Local-segment preference before/after GPU HBM mount & unmount,
        #    and absence of MOONCAKE_PREFERRED_SEGMENTS / /mooncake_* HTTP routes.
        from sglang.srt.disaggregation.encoder import http_server as ehs
        from sglang.srt.environ import envs

        route_paths = {getattr(r, "path", None) for r in ehs.app.routes}
        self.assertNotIn("/mooncake_info", route_paths)
        self.assertNotIn("/mooncake_preferred_segments", route_paths)
        self.assertFalse(hasattr(envs, "MOONCAKE_PREFERRED_SEGMENTS"))
        self.assertFalse(hasattr(McEmb, "set_preferred_segments"))

        mc_m, mc_s = types.ModuleType("mooncake"), types.ModuleType("mooncake.store")
        mc_m.store = mc_s
        rs = _HarnessMooncakeEmbeddingStore(
            store=SN(
                get_hostname=lambda: "10.0.0.5:12000",
                unmount_segment=lambda _sids: 0,
            ),
            config=SN(
                local_hostname="10.0.0.5", protocol="rdma", global_segment_size=0
            ),
        )
        self.assertEqual(
            (
                rs.segment_name,
                rs.mounted_gpu_segment_bytes,
                rs.mounted_dram_segment_bytes,
            ),
            ("10.0.0.5:12000", 0, 0),
        )
        with patch.dict(sys.modules, {"mooncake": mc_m, "mooncake.store": mc_s}):

            class _BothReplicateConfig:
                def __init__(self):
                    self.replica_num = 1
                    self.preferred_segments = []
                    self.preferred_segment = "stale"

            mc_s.ReplicateConfig = _BothReplicateConfig

            # (a) 0 local mounted bytes -> no ReplicateConfig (delegates to global master allocator).
            rs._refresh_replicate_config()
            self.assertIsNone(rs._replicate_config)

            seen_rcfgs = []
            rs.store.batch_is_exist = lambda ks: [1] * len(ks)
            rs.store.batch_put_from = lambda ks, ps, szs, rcfg=None: (
                seen_rcfgs.append(rcfg) or [0] * len(ks)
            )
            rs.batch_put(["k_unmounted"], [0x1000], [64], skip_exist_check=True)
            self.assertEqual(seen_rcfgs, [None])

            # (b) After mount_gpu_segment (> 0 B): prefers only local self segment;
            #     unmount_gpu_segment clears preference back to None.
            with (
                _env(MC_STORE_MEMCPY="0", MOONCAKE_ENABLE_SSD_OFFLOAD="0"),
                patch(
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store._normalize_cuda_device",
                    return_value=torch.device("cpu"),
                ),
                patch(
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store.resolve_gpu_segment_bytes",
                    return_value=16 * MIB,
                ),
                patch.object(
                    torch.cuda,
                    "current_stream",
                    return_value=SN(synchronize=lambda: None),
                ),
                patch(
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store.mount_cuda_segment_chunks",
                    return_value=[
                        MountedVramSegment(
                            ptr=0x50000000, size=16 * MIB, segment_ids=("seg-0",)
                        )
                    ],
                ),
            ):
                mounted = rs.mount_gpu_segment("cuda:0", "16mb")
            self.assertEqual(mounted, 16 * MIB)
            self.assertEqual(
                rs._replicate_config.preferred_segments, ["10.0.0.5:12000"]
            )
            self.assertEqual(rs._replicate_config.preferred_segment, "")

            rs.batch_put(["k_mounted"], [0x1000], [64], skip_exist_check=True)
            self.assertEqual(seen_rcfgs[-1].preferred_segments, ["10.0.0.5:12000"])
            self.assertEqual(seen_rcfgs[-1].preferred_segment, "")

            rs.unmount_gpu_segment()
            self.assertEqual(rs.mounted_gpu_segment_bytes, 0)
            self.assertIsNone(rs._replicate_config)

            # (c) Legacy Mooncake ReplicateConfig (singular preferred_segment only).
            mc_s.ReplicateConfig = type(
                "L",
                (),
                {"__init__": lambda self: setattr(self, "preferred_segment", "")},
            )
            rs._hbm_mounted_bytes = 64 * GIB
            rs._refresh_replicate_config()
            self.assertEqual(rs._replicate_config.preferred_segment, "10.0.0.5:12000")

    def test_global_dram_segment_percentage_and_export_client_config_dual_master_isolation(
        self,
    ):
        from sglang.srt.mem_cache.storage.mooncake_store import (
            mooncake_embedding_store as mc_emb_mod,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store import (
            MooncakeEmbeddingStore as McEmb,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store import (
            resolve_global_dram_segment_bytes,
        )

        # 1) Direct resolve_global_dram_segment_bytes: "85%", "0%", fixed bytes, and >90% rejection.
        exp_85 = (int((400 * GIB // 8) * 0.85) // (16 * MIB)) * (16 * MIB)
        self.assertEqual(
            resolve_global_dram_segment_bytes(
                "85%", effective_mem_bytes=400 * GIB, container_gpus=8
            ),
            exp_85,
        )
        for zero_spec in ("0%", "0", 0, "0gb", "off", "false", "none", ""):
            self.assertEqual(
                resolve_global_dram_segment_bytes(
                    zero_spec, effective_mem_bytes=400 * GIB, container_gpus=8
                ),
                0,
            )
        self.assertEqual(
            resolve_global_dram_segment_bytes(
                "4gb", effective_mem_bytes=400 * GIB, container_gpus=8
            ),
            4 * GIB,
        )
        with self.assertRaises(ValueError):
            resolve_global_dram_segment_bytes(
                "95%", effective_mem_bytes=400 * GIB, container_gpus=8
            )

        # 2) Native "85%" and "0%" MOONCAKE_GLOBAL_SEGMENT_SIZE via env and dict config,
        #    plus export_client_config() Dual-Master boolean isolation.
        setup_segments: list[int] = []

        class _FakeRawStore:
            def setup(self, *args, **_kwargs):
                setup_segments.append(args[2])
                return 0

            def get_hostname(self):
                return "10.0.0.5"

            def close(self):
                return 0

        with (
            patch.object(McEmb, "_import_mooncake_store", return_value=_FakeRawStore),
            patch.object(
                mc_emb_mod,
                "detect_effective_container_memory_bytes",
                return_value=(400 * GIB, "cgroup-v2"),
            ),
            patch.object(mc_emb_mod, "count_container_gpus", return_value=8),
        ):
            # Env-driven "85%" with Dual-Master / SSD offload flags enabled in env
            with _env(
                MOONCAKE_MASTER="10.0.0.1:50051",
                MOONCAKE_METADATA_SERVER="P2PHANDSHAKE",
                MOONCAKE_PROTOCOL="rdma",
                MOONCAKE_LOCAL_HOSTNAME="10.0.0.5",
                MOONCAKE_GLOBAL_SEGMENT_SIZE="85%",
                MOONCAKE_ENABLE_SSD_OFFLOAD="1",
                MOONCAKE_STANDALONE_STORAGE="1",
                MOONCAKE_CHECK_SERVER="1",
            ):
                s_env85 = McEmb(storage_config=None)
                self.assertEqual(s_env85.config.global_segment_size, exp_85)
                exported_env = s_env85.export_client_config()
                self.assertEqual(
                    (
                        exported_env["master_server_address"],
                        exported_env["enable_ssd_offload"],
                        exported_env["standalone_storage"],
                        exported_env["check_server"],
                    ),
                    ("10.0.0.1:50051", False, False, False),
                )
                self.assertNotIn("global_segment_size", exported_env)
                s_env85.close()

            # Env-driven "0%" resolves cleanly to 0 without calling base ValueError parser
            with _env(
                MOONCAKE_MASTER="10.0.0.1:50051",
                MOONCAKE_METADATA_SERVER="P2PHANDSHAKE",
                MOONCAKE_PROTOCOL="rdma",
                MOONCAKE_LOCAL_HOSTNAME="10.0.0.5",
                MOONCAKE_GLOBAL_SEGMENT_SIZE="0%",
            ):
                s_env0 = McEmb(storage_config=None)
                self.assertEqual(s_env0.config.global_segment_size, 0)
                s_env0.close()

            # Dict storage_config "85%" & "0%" with truthy Dual-Master flags isolated on export
            s_dict85 = McEmb(
                storage_config={
                    "master_server_address": "10.0.0.2:50051",
                    "metadata_server": "P2PHANDSHAKE",
                    "protocol": "rdma",
                    "local_hostname": "10.0.0.5",
                    "global_segment_size": "85%",
                    "enable_ssd_offload": True,
                    "standalone_storage": True,
                    "check_server": True,
                }
            )
            self.assertEqual(s_dict85.config.global_segment_size, exp_85)
            exported_dict = s_dict85.export_client_config()
            self.assertEqual(
                (
                    exported_dict["master_server_address"],
                    exported_dict["enable_ssd_offload"],
                    exported_dict["standalone_storage"],
                    exported_dict["check_server"],
                ),
                ("10.0.0.2:50051", False, False, False),
            )
            s_dict85.close()

            s_dict0 = McEmb(
                storage_config={
                    "master_server_address": "10.0.0.2:50051",
                    "metadata_server": "P2PHANDSHAKE",
                    "protocol": "rdma",
                    "local_hostname": "10.0.0.5",
                    "global_segment_size": "0%",
                }
            )
            self.assertEqual(s_dict0.config.global_segment_size, 0)
            s_dict0.close()

        self.assertEqual(setup_segments, [exp_85, 0, exp_85, 0])

    def test_staging_ring_wrap_backpressure_cross_stream_and_teardown_order(self):
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_vram_segment import (
            MountedVramSegment,
        )

        ev, regs, blobs = [], [], {}
        gate, first, n_put, lock = (
            threading.Event(),
            threading.Event(),
            [0],
            threading.Lock(),
        )
        mc = _HarnessMooncakeEmbeddingStore(
            _hbm_segment_tensor=torch.ones((1024,), dtype=torch.uint8),
            _hbm_mounted_chunks=[
                MountedVramSegment(
                    ptr=0x50000000, size=16 * MIB, segment_ids=("seg-0",)
                ),
                MountedVramSegment(
                    ptr=0x51000000, size=16 * MIB, segment_ids=("seg-1",)
                ),
            ],
            _hbm_mounted_bytes=32 * MIB,
            _replicate_config=SN(replica_num=1, preferred_segment="10.0.0.2"),
        )
        rh: list[EncoderGpuStagingRing] = []

        def _put(ks, ps, szs, _rcfg=None):
            with lock:
                n_put[0] += 1
                idx = n_put[0]
            if idx == 1:
                first.set()
                gate.wait(timeout=3.0)
            for k, p, s in zip(ks, ps, szs):
                blobs[k] = ctypes.string_at(p, s)
            return [0] * len(ks)

        mc.store = SN(
            unmount_segment=lambda sids: ev.append(f"unm:{','.join(sids)}") or 0,
            register_buffer=lambda p, s: regs.append((p, s)) or 0,
            unregister_buffer=lambda _p: (
                self.assertIsNotNone(rh[0].ring_tensor) or ev.append("unreg") or 0
            ),
            batch_put_from=_put,
            batch_is_exist=lambda ks: [1 if k in blobs else 0 for k in ks],
            close=lambda: (
                self.assertIsNotNone(mc._hbm_segment_tensor) or ev.append("close") or 0
            ),
        )
        ring = EncoderGpuStagingRing(
            mc, torch.bfloat16, device="cpu", ring_size_bytes=4096
        )
        rh.append(ring)
        t_a = (
            torch.arange(48 * 16, dtype=torch.float32)
            .reshape(48, 16)
            .to(torch.bfloat16)
        )
        t_b, t_c = (t_a + 3.0).to(torch.bfloat16), (t_a + 7.0).to(torch.bfloat16)
        s1, s2 = (
            ring.stage_and_prepare_put(["ka"], [t_a]),
            ring.stage_and_prepare_put(["kb"], [t_b]),
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(ring.finish_staged_put, s1)
            self.assertTrue(first.wait(timeout=2.0))
            self.assertTrue(ex.submit(ring.finish_staged_put, s2).result(timeout=2.0))
            box, done = [], threading.Event()
            th = threading.Thread(
                target=lambda: (
                    box.append(ring.stage_and_prepare_put(["kc"], [t_c])),
                    done.set(),
                )
            )
            th.start()
            for _ in range(30):
                if ring.stats["backpressure_waits"] >= 1:
                    break
                time.sleep(0.01)
            self.assertTrue(ring.stats["backpressure_waits"] >= 1 and not done.is_set())
            gate.set()
            self.assertTrue(f1.result(timeout=2.0))
            th.join(timeout=2.0)
            self.assertTrue(ring.finish_staged_put(box[0]))
        self.assertTrue(len(regs) == 1 and ring.stats["wrap_arounds"] >= 1)
        for k, exp in (("ka", t_a), ("kb", t_b), ("kc", t_c)):
            self.assertEqual(
                blobs[f"emb_{k}"],
                ctypes.string_at(exp.contiguous().data_ptr(), exp.numel() * 2),
            )
        enc_td = _HarnessMMEncoder(
            embedding_store=mc,
            staging_ring=ring,
            mm_global_cache=None,
        )
        enc_td.close()
        enc_td.close()
        self.assertEqual(ev, ["unm:seg-1,seg-0", "unreg", "close"])
        self.assertIsNone(ring.ring_tensor)
        self.assertIsNone(mc._hbm_segment_tensor)

        # Explicit CUDA device/stream context + cross-stream wait_stream & record_stream.
        sev, rdev, sdev = [], torch.device("cuda", 0), torch.device("cuda", 1)
        mk_s = lambda nm: SN(
            name=nm, wait_stream=lambda o: sev.append(("wait", nm, o.name))
        )
        rs_s, ss_s, ps_s = mk_s("ring"), mk_s("src"), mk_s("prod")
        src = SN(
            is_cuda=True,
            device=sdev,
            ndim=2,
            dtype=torch.bfloat16,
            shape=(4, 8),
            detach=lambda: src,
            numel=lambda: 32,
            element_size=lambda: 2,
            record_stream=lambda s: sev.append(("rec", s.name)),
        )
        dst = SN(
            view=lambda _d: SN(
                reshape=lambda _sh: SN(
                    copy_=lambda _s, non_blocking=False: sev.append(
                        ("copy", non_blocking)
                    )
                )
            )
        )
        r2 = EncoderGpuStagingRing(
            None, torch.bfloat16, device="cpu", ring_size_bytes=2048
        )
        r2.ring_tensor = type(
            "B",
            (),
            {"is_cuda": True, "device": rdev, "__getitem__": lambda _s, _i: dst},
        )()

        @contextlib.contextmanager
        def _c(tag, val):
            sev.append((tag, val))
            yield

        with (
            patch.object(torch.cuda, "device", side_effect=lambda d: _c("dev", d)),
            patch.object(torch.cuda, "stream", side_effect=lambda s: _c("str", s.name)),
            patch.object(
                torch.cuda,
                "current_stream",
                side_effect=lambda d: rs_s if d == rdev else ss_s,
            ),
            patch.object(
                torch.cuda,
                "Event",
                lambda: SN(record=lambda s: sev.append(("ev", s.name))),
            ),
        ):
            st_c = r2.stage_and_prepare_put(["ks"], [src], producer_stream=ps_s)
        for item in (
            ("dev", rdev),
            ("str", "ring"),
            ("wait", "ring", "prod"),
            ("wait", "ring", "src"),
            ("rec", "ring"),
            ("copy", True),
            ("ev", "ring"),
        ):
            self.assertIn(item, sev)
        r2._release_lease(st_c.lease)
        r2._active_puts, r2.ring_tensor = 0, None
        r2.close()

    def test_off_loop_encoder_profiler_serializes_with_model_forward_lock(self):
        enc = _HarnessMMEncoder(
            rank=0,
            _model_forward_lock=threading.Lock(),
            _profiler_executor=None,
        )
        events: list[tuple[str, str]] = []
        active = True
        tc = self

        class _FakeProfiler:
            output_dir = "/tmp"
            profile_id = "p1"

            @property
            def is_active(self):
                return active

            def start(self, _req):
                tc.assertTrue(enc._model_forward_lock.locked())
                events.append(("start", threading.current_thread().name))
                return True, None

            def step(self):
                tc.assertTrue(enc._model_forward_lock.locked())
                events.append(("step", threading.current_thread().name))

            def stop(self):
                nonlocal active
                tc.assertTrue(enc._model_forward_lock.locked())
                active = False
                events.append(("stop", threading.current_thread().name))
                return True, None

        enc.profiler = _FakeProfiler()

        async def _run():
            loop_tid = threading.current_thread().name
            ok, err = await enc.start_profiler_async(ProfileReq(num_steps=2))
            self.assertTrue(ok and err is None)
            await enc._maybe_step_profiler(2)
            ok2, err2 = await enc.stop_profiler_async()
            self.assertTrue(ok2 and err2 is None)
            for _op, tname in events:
                self.assertNotEqual(tname, loop_tid)
                self.assertTrue(tname.startswith("enc-profiler"))

        try:
            asyncio.run(_run())
            self.assertEqual([e[0] for e in events], ["start", "step", "step", "stop"])
        finally:
            if enc._profiler_executor is not None:
                enc._profiler_executor.shutdown(wait=True)


class TestTokenizerPreencodeAndRouting(unittest.TestCase):
    def test_backend_resolution_keepalive_and_idempotent_image_expansion(self):
        self.assertEqual(
            sa.resolve_encoder_transfer_backend("mooncake", M3, 8), "mooncake"
        )
        self.assertEqual(
            sa.resolve_encoder_transfer_backend(
                "auto", "Qwen2VLForConditionalGeneration", 1
            ),
            "zmq_to_scheduler",
        )
        self.assertEqual(
            sa.resolve_encoder_transfer_backend(
                "auto", "KimiK3ForConditionalGeneration", 2
            ),
            "zmq_to_tokenizer",
        )

        proc, g1 = _proc(), torch.tensor([[1, 2, 2]])
        o1 = proc.build_epd_image_output([7, IMS, IMG, IME, 8], g1, [5])
        self.assertEqual(
            (o1.input_ids, o1.mm_items[0].offsets), ([7, IMS, IMG, IME, 8], [(2, 2)])
        )
        self.assertEqual(
            proc.build_epd_image_output(array("q", [7, IMG, 8]), g1, [5]).input_ids,
            [7, IMS, IMG, IME, 8],
        )
        om = proc.build_epd_image_output(
            [IMG, 9, IMG], torch.tensor([[1, 4, 4], [1, 2, 4]]), [1, 2]
        )
        self.assertEqual(
            om.input_ids, [IMS] + [IMG] * 4 + [IME, 9, IMS] + [IMG] * 2 + [IME]
        )

        # Client HTTP keepalive expires before uvicorn's server keepalive timeout.
        import uvicorn

        server_keepalive = (
            inspect.signature(uvicorn.Config).parameters["timeout_keep_alive"].default
        )
        self.assertLess(pc.ENCODER_HTTP_KEEPALIVE_S, server_keepalive)

    def test_preencode_retry_prefix_block_affinity_spillover_and_image_drop(self):
        proc, calls = _proc(), []
        with (
            patch.object(
                er,
                "get_disagg",
                return_value=SN(
                    encoder_transfer_backend="mooncake",
                    disaggregation_mode="null",
                    disaggregation_ib_device=None,
                    encoder_urls=["http://enc0:30000"],
                ),
            ),
            patch.object(
                er,
                "get_parallel",
                return_value=SN(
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
            patch.object(er, "get_serving", return_value=SN(host="127.0.0.1")),
            patch.object(er, "get_device", return_value=SN(device="cpu", gpu_id=0)),
            patch.object(
                er.MMReceiverHTTP,
                "_init_mm_processor",
                lambda s, *a, **k: setattr(s, "mm_processor", proc),
            ),
        ):
            rec = er.MMReceiverHTTP(
                ServerArgs(model_path="dummy", encoder_transfer_backend="mooncake"),
                dtype=torch.bfloat16,
                hf_config=SN(model_type="minimax_m3_vl"),
                encode_urls=["http://enc0:30000"],
            )
            self.assertTrue(rec.use_pull_cache)

        class _Resp:
            def __init__(self, st, pl):
                self.status, self._pl = st, pl

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def json(self):
                return self._pl

            async def text(self):
                return str(self._pl)

        class _Sess:
            closed = False

            def __init__(self, fail=False):
                self.fail = fail

            async def post(self, url, json=None):
                calls.append((url, json))
                if self.fail or len(calls) == 1:
                    return _Resp(503, {"message": "busy"})
                n = len(json["mm_items"])
                return _Resp(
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

        async def _pre(fail=False):
            rec._preencode_http_session, rec._preencode_http_loop = (
                _Sess(fail),
                asyncio.get_running_loop(),
            )
            o = GenerateReqInput(text="hi", image_data=["img://a"])
            o.rid = "rid_pre"
            with patch("asyncio.sleep", return_value=None):
                return await rec.preencode_pull_cache_mooncake(o, proc, [7, IMG, 8])

        mm = asyncio.run(_pre(False))
        self.assertEqual(
            (len(calls), calls[0][1]["cache_only"], mm.padded_input_ids),
            (2, True, None),
        )
        with self.assertRaises(fastapi.HTTPException) as ctx:
            asyncio.run(_pre(True))
        self.assertEqual(ctx.exception.status_code, HTTPStatus.SERVICE_UNAVAILABLE)

        # Prefix-block slicing + affinity across different rids + stalled primary spillover.
        self.assertEqual(pc._split_preencode_blocks(15, 8, 8), [(0, 8), (8, 7)])
        rec.tp_size = rec.seg_world = 2
        rec.encode_urls = [f"http://enc{i}:30000" for i in range(4)]
        calls[:] = [("prime", {})]

        async def _affinity():
            rec._preencode_http_session, rec._preencode_http_loop = (
                _Sess(False),
                asyncio.get_running_loop(),
            )
            rec._epd_encoder_router = None
            for rid, n in (("t1", 4), ("t2", 6)):
                o = GenerateReqInput(
                    text="hi", image_data=[f"img://trajA_{i}" for i in range(n)]
                )
                o.rid = rid
                await rec.preencode_pull_cache_mooncake(o, proc, [7] + [IMG] * n + [8])
            primary = calls[1][0]
            self.assertEqual((len(calls), calls[2][0]), (3, primary))
            rt = rec._epd_encoder_router
            p_i = rt.urls.index(primary.rsplit("/encode", 1)[0])
            rt.inflight_imgs[p_i] = 4
            o3 = GenerateReqInput(
                text="hi", image_data=[f"img://trajA_{i}" for i in range(4)]
            )
            o3.rid = "t3"
            await rec.preencode_pull_cache_mooncake(o3, proc, [7] + [IMG] * 4 + [8])
            self.assertNotEqual(calls[3][0], primary)

        asyncio.run(_affinity())
        o4 = pc._assign_epd_segment_owners(["ns:0", "ns:1", "ns:2", "ns:3"], 4)
        self.assertEqual(
            (pc._assign_epd_segment_owners(["ns:0", "ns:1"], 4), sorted(o4)),
            (o4[:2], [0, 1, 2, 3]),
        )
        dup = pc._assign_epd_segment_owners(["ns:a", "ns:a", "ns:b"], 4)
        self.assertTrue(dup[0] == dup[1] and dup[0] != dup[2])

        # TokenizerManager drops obj.image_data immediately on async single and batch dispatch.
        mgr = _HarnessTokenizerManager()
        fr = _HarnessMMReceiverHTTP(_use_pull_cache=True)
        ts = SN(
            set_api_server_dispatch_time=lambda *_: None,
            set_api_server_dispatch_finish_time=lambda *_: None,
        )
        objs = [GenerateReqInput(text="hi", image_data=[f"img://{i}"]) for i in (1, 2)]
        for i, o in enumerate(objs, 1):
            o.rid = f"r{i}"
        mgr.__dict__.update(
            rid_to_state={
                o.rid: tm.ReqState([], False, asyncio.Event(), o, time_stats=ts)
                for o in objs
            },
            mm_receiver=fr,
            disaggregation_mode=DisaggregationMode.PREFILL,
            encoder_dispatch_ready={},
            cuda_vmm_feature_transport=SN(
                prepare_for_dispatch_async=AsyncMock(return_value=[]),
                cancel_for_dispatch=lambda _: None,
            ),
            positional_embeds_transport=SN(
                prepare_for_dispatch=lambda _: [],
                cancel_for_dispatch=lambda _: None,
            ),
            batch_tokenized_generate_req_type=lambda batch: SN(batch=batch),
            canary_info_hook=None,
            _release_unsent=lambda _: None,
            _dispatch_to_scheduler=lambda _: None,
        )
        mk = lambda r: SN(
            rid=r, mm_inputs=None, time_stats=ts, wrap_pickle_fields=lambda: None
        )

        async def _dispatch_both():
            with (
                patch.object(tm, "wrap_shm_features", side_effect=lambda x, **_kw: x),
                patch.object(
                    tm,
                    "BatchTokenizedEmbeddingReqInput",
                    side_effect=lambda batch: SN(batch=batch),
                ),
            ):
                await mgr._send_one_request(mk("r1"))
                await mgr._send_batch_request([mk("r2")])

        asyncio.run(_dispatch_both())
        self.assertEqual((objs[0].image_data, objs[1].image_data), (None, None))

    def test_session_multiturn_prefix_reconstructs_padded_ids(self):
        proc, grid = _proc(), torch.tensor([[1, 2, 2]], dtype=torch.long)
        kw = dict(
            owners=[0],
            hidden_size=32,
            dtype=torch.bfloat16,
            cache_keys=["ns:54"],
            as_array=True,
        )
        ref = proc.build_epd_image_output([10, IMG, 20], grid, [54], **kw)
        mm_out = proc.build_epd_image_output(
            [10, IMG, 20], grid, [54], build_padded_ids=False, **kw
        )
        self.assertIsNone(mm_out.padded_input_ids)
        mm_in = MultimodalInputs.from_processor_output(mm_out)
        pfx = array("q", [301, 302, 303])
        shared = pfx + array("q", mm_out.input_ids)
        snap = array("q", shared)
        req = Req(
            "r_s",
            None,
            shared,
            SamplingParams(max_new_tokens=4),
            origin_input_ids_unpadded=shared,
            vocab_size=1 << 20,
        )
        req.full_untruncated_fill_ids = snap
        recv = SN(input_ids=mm_out.input_ids)
        self.assertTrue(Scheduler._try_apply_padded_mm_input_ids(recv, req, mm_in))
        SessionController.adjust_mm_offsets(len(pfx), mm_in, req.origin_input_ids)
        self.assertEqual(
            mm_in.mm_items[0].offsets,
            [(s + len(pfx), e + len(pfx)) for s, e in ref.mm_items[0].offsets],
        )
        req.refresh_fill_ids()
        exp = pfx + array("q", ref.padded_input_ids)
        self.assertEqual(
            (
                req.origin_input_ids,
                req.full_untruncated_fill_ids,
                req.origin_input_ids_unpadded,
            ),
            (exp, exp, snap),
        )


class TestPullCacheAdmissionAndH2D(unittest.TestCase):
    @staticmethod
    def _sched(mode=DisaggregationMode.NULL):
        ab, s = [], _HarnessScheduler(mode=mode)
        s.tree_cache = SN(abort_session_resources=lambda _: None)
        s._release_aborted_request = lambda req: release_epd_slots(
            getattr(req, "multimodal_inputs", None)
        )
        s.beam_coordinator = SN(retire_group=lambda _: None)
        s.clear_pending_chunk_send = lambda _: None
        s._wait_sends_drained = lambda _: None
        s.req_to_metadata_buffer_idx_allocator = SN(free=lambda _: None)
        s.mm_receiver = None
        s.dllm_config = None
        s.server_args = SN()
        s.disagg_prefill_bootstrap_queue = None
        s.grammar_manager = None

        def _capture_abort(a, req=None):
            ab.append(SN(rid=a.rid, finished_reason=SN(**(a.finished_reason or {}))))

        def _retire_abort(req, *, reason=None, finished_reason=None, checkpoint=False):
            if req in s.waiting_queue:
                s.waiting_queue.remove(req)
            req.release_mm_inputs_on_abort()
            _capture_abort(AbortReq(rid=req.rid, finished_reason=finished_reason), req)

        s.request_retirer = SN(abort=_retire_abort)
        s.ipc_channels = SN(send_to_tokenizer=SN(send_output=_capture_abort))
        s.streamed_aborts = ab
        return s

    def _rec(self, rank, world, l2, mode=DisaggregationMode.NULL):
        c = EmbeddingCacheController(
            rank,
            1,
            l2,
            max_pool_size_gb=0.004,
            hidden_dims={Modality.IMAGE: 32},
            dtype=torch.bfloat16,
            enable_eviction=True,
        )
        s, r = self._sched(mode), _HarnessMMReceiverHTTP(_use_pull_cache=True)
        r.tp_rank = r.seg_rank = rank
        r.tp_size = r.seg_world = world
        r.tp_group = r.seg_group = None
        r.dtype, r.mm_processor, r.encoder_transfer_backend = (
            torch.bfloat16,
            _proc(),
            "mooncake",
        )
        r.waiting_list, r.waiting_by_rid, r._pull_states, r.scheduler = [], {}, {}, s
        r._pull_cache_manager = _EPDPullCacheManager(
            hf_config=SN(hidden_size=32),
            dtype=torch.bfloat16,
            tp_rank=rank,
            gpu_id=0,
            host="127.0.0.1",
            cache_controller=c,
        )
        return r, c, s

    @staticmethod
    def _tok(rid, hashes=None, owners=None, prompt=None):
        mm_out, ids = None, array("q", [7, 8, 9])
        if hashes is not None:
            mm_out = _proc().build_epd_image_output(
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
            ids, mm_out.input_ids = mm_out.input_ids, None
        return TokenizedGenerateReqInput(
            rid=rid,
            input_text="",
            input_ids=ids,
            input_embeds=None,
            mm_inputs=mm_out,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=4),
            return_logprob=False,
            logprob_start_len=0,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            need_wait_for_mm_inputs=hashes is not None,
        )

    @staticmethod
    def _apply(s, outs, kv_fn=None):
        for it in outs:
            if isinstance(it, TokenizedGenerateReqInput):
                req = Req(
                    it.rid,
                    "",
                    array("q", it.input_ids),
                    SamplingParams(max_new_tokens=4),
                    return_logprob=False,
                    eos_token_ids=[2],
                    vocab_size=32000,
                )
                if it.mm_inputs is not None:
                    mm = (
                        it.mm_inputs
                        if isinstance(it.mm_inputs, MultimodalInputs)
                        else MultimodalInputs.from_processor_output(it.mm_inputs)
                    )
                    Scheduler._try_apply_padded_mm_input_ids(it, req, mm)
                    req.extend_image_inputs(mm)
                    if it.epd_pull_pending:
                        req.epd_mm_ready = False
                if kv_fn is not None:
                    req.disagg_kv_sender = kv_fn(req.rid)
                s.waiting_queue.append(req)
            elif isinstance(it, EPDPullStatusReq):
                Scheduler.handle_epd_pull_status(s, it)
            elif isinstance(it, AbortReq):
                s.waiting_queue = [
                    r
                    for r in s.waiting_queue
                    if not (it.abort_all or r.rid.startswith(it.rid))
                ]

    def _step1(self, r, s, inc, pp1=None):
        outs, ab = r.process_waiting_requests(inc)
        self.assertEqual(ab, [])
        self._apply(s, outs)
        if pp1 is not None:
            forwarded = pickle.loads(
                pickle.dumps(strip_epd_stage0_metadata_for_next_pp_stage(outs))
            )
            self._apply(pp1, forwarded)
        return outs

    def _step2(self, r0, s0, r1, s1, in0, in1, kv_fn=None):
        st, so, outs, bar = (
            [None, None],
            [None, None],
            [None, None],
            threading.Barrier(2),
        )

        def _ago(obj):
            i = 0 if threading.current_thread().name == "r0" else 1
            so[i] = obj
            bar.wait()
            res = [so[0], so[1]]
            bar.wait()
            return res

        def _agt(tl, buf, group=None):
            st[0 if threading.current_thread().name == "r0" else 1] = buf.clone()
            bar.wait()
            tl[0].copy_(st[0])
            tl[1].copy_(st[1])
            bar.wait()

        fake_grp = SN(cpu_group="fake", ranks=[0, 1], all_gather_object=_ago)
        r0.tp_group = r0.seg_group = fake_grp
        r1.tp_group = r1.seg_group = fake_grp
        with patch("torch.distributed.all_gather", side_effect=_agt):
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
        self._apply(s0, outs[0], kv_fn)
        self._apply(s1, outs[1], kv_fn)

    def _poll(self, step_fn, pred):
        for _ in range(40):
            step_fn()
            if pred():
                return
            time.sleep(0.004)

    def test_epd_pull_status_request_batch_wire_and_waiting_queue_delivery(self):
        # 1) Round-trip EPDPullStatusReq through upstream io_struct.RequestBatchWire.
        wire_req = EPDPullStatusReq(
            ready_rids=["rid-ready-1", "rid-ready-2"],
            abort_items=[
                ("rid-abort-503", "EPD cache pull Mooncake L2 miss", 503),
                ("rid-abort-400", "EPD pull-cache segment oversize", 400),
            ],
        )
        encoded = RequestBatchWire.dumps([wire_req])
        decoded = RequestBatchWire.loads(encoded)
        self.assertEqual(len(decoded), 1)
        self.assertIsInstance(decoded[0], EPDPullStatusReq)
        self.assertEqual(decoded[0].ready_rids, ["rid-ready-1", "rid-ready-2"])
        self.assertEqual(
            [tuple(item) for item in decoded[0].abort_items],
            [
                ("rid-abort-503", "EPD cache pull Mooncake L2 miss", 503),
                ("rid-abort-400", "EPD pull-cache segment oversize", 400),
            ],
        )

        # 2) Scheduler.handle_epd_pull_status delivers readiness and exact-RID aborts
        #    on waiting_queue without prefix-matching sibling rids (e.g. "r1" vs "r10").
        sched = self._sched(DisaggregationMode.PREFILL)
        sender_aborts: list[str] = []
        sched.release_prefill_sender = lambda req, abort_sender=False: (
            sender_aborts.append(req.rid) if abort_sender else None
        )

        def _mk_q_req(rid: str) -> Req:
            q = Req(
                rid,
                "",
                array("q", [7, 8, 9]),
                SamplingParams(max_new_tokens=4),
                return_logprob=False,
                eos_token_ids=[2],
                vocab_size=32000,
            )
            q.epd_mm_ready = False
            return q

        r1 = _mk_q_req("r1")
        r10 = _mk_q_req("r10")
        r_bad = _mk_q_req("r_bad")
        sched.waiting_queue = [r1, r10, r_bad]

        Scheduler.handle_epd_pull_status(
            sched,
            EPDPullStatusReq(
                ready_rids=["r10"],
                abort_items=[
                    ("r1", "waiting pull miss", 503),
                    ("r_bad", "waiting pull bad req", 400),
                ],
            ),
        )
        self.assertTrue(r10.epd_mm_ready)
        self.assertIsNone(r10.finished_reason)
        self.assertEqual(sched.waiting_queue, [r10])
        self.assertEqual(
            [(a.rid, a.finished_reason.status_code) for a in sched.streamed_aborts],
            [("r1", 503), ("r_bad", 400)],
        )
        self.assertEqual(sender_aborts, ["r1", "r_bad"])

    def test_queue_admission_text_bypass_503_streaming_and_oversize_400(self):
        l2 = _MemL2()
        (r0, c0, s0), (r1, c1, s1) = self._rec(0, 2, l2), self._rec(1, 2, l2)
        try:
            for h in (10, 20, 21):
                _put_l2(l2, f"ns0:{h}", torch.ones((4, 32), dtype=torch.bfloat16))
            with (
                patch.object(pc, "EPD_CACHE_WAIT_TIMEOUT_S", 0.04),
                patch.object(pc, "EPD_PREFETCH_RETRY_INTERVAL_S", 0.001),
            ):
                mk = lambda: [
                    self._tok("rA", [10, 11], [0, 1]),
                    self._tok("rB", [20, 21], [0, 1]),
                    self._tok("rTxt"),
                ]
                self._step2(r0, s0, r1, s1, mk(), mk())
                self.assertEqual(
                    [(q.rid, q.epd_mm_ready) for q in s0.waiting_queue],
                    [("rA", False), ("rB", False), ("rTxt", True)],
                )
                self._poll(
                    lambda: self._step2(r0, s0, r1, s1, [], []),
                    lambda: (
                        {q.rid: q.epd_mm_ready for q in s0.waiting_queue}.get("rB")
                        is True
                    ),
                )
                self.assertEqual(
                    (c0.entries["ns0:10"].ref_count, c0.entries["ns0:20"].ref_count),
                    (0, 1),
                )
                for s in (s0, s1):
                    qb = next(q for q in s.waiting_queue if q.rid == "rB")
                    s.waiting_queue.remove(qb)
                    release_epd_slots(qb.multimodal_inputs)
                self.assertEqual(c0.entries["ns0:20"].ref_count, 0)

                self._poll(
                    lambda: self._step2(r0, s0, r1, s1, [], []),
                    lambda: bool(s0.streamed_aborts),
                )
                self.assertEqual(
                    (
                        s0.streamed_aborts[0].rid,
                        s0.streamed_aborts[0].finished_reason.status_code,
                    ),
                    ("rA", HTTPStatus.SERVICE_UNAVAILABLE),
                )
                s0.disaggregation_mode = s1.disaggregation_mode = (
                    DisaggregationMode.PREFILL
                )
                s0.streamed_aborts.clear()
                ab_s = []
                self._step2(
                    r0,
                    s0,
                    r1,
                    s1,
                    [self._tok("rPD", [10, 11], [0, 1])],
                    [self._tok("rPD", [10, 11], [0, 1])],
                    lambda rid: SN(abort=lambda: ab_s.append(rid), clear=lambda: None),
                )
                self._poll(
                    lambda: self._step2(r0, s0, r1, s1, [], []),
                    lambda: bool(s0.streamed_aborts),
                )
                self.assertEqual(
                    (s0.streamed_aborts[0].finished_reason.status_code, ab_s),
                    (HTTPStatus.SERVICE_UNAVAILABLE, ["rPD", "rPD"]),
                )
        finally:
            c0.close()
            c1.close()

        # Pre-first-chunk streaming abort(503) raises HTTP 503 on OpenAI & /generate;
        # mid-stream stays HTTP 200 SSE.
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

        ab_c = {
            "text": "",
            "index": 0,
            "meta_info": {
                "id": "c",
                "prompt_tokens": 8,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "finish_reason": {
                    "type": "abort",
                    "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                    "message": "EPD miss",
                },
            },
        }

        async def _g503(*_a, **_k):
            yield ab_c

        async def _gmid(*_a, **_k):
            yield {
                "text": "ok",
                "index": 0,
                "meta_info": {
                    "id": "m",
                    "prompt_tokens": 8,
                    "completion_tokens": 1,
                    "cached_tokens": 0,
                    "finish_reason": None,
                },
            }
            yield {**ab_c, "meta_info": {**ab_c["meta_info"], "completion_tokens": 1}}

        async def _chk():
            serving_cfg = SN(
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

            tm_stub = SN(
                generate_request=_g503,
                abort_request=Mock(),
                create_abort_task=lambda _: None,
                request_logger=SN(log_requests=False),
                server_args=serving_cfg,
                served_model_name="m",
            )
            with (
                patch.object(serving_chat, "get_serving", return_value=serving_cfg),
                patch.object(
                    serving_completions, "get_serving", return_value=serving_cfg
                ),
            ):
                chat_srv = _TestServingChat(tm_stub)
                chat_req = ChatCompletionRequest(
                    model="m",
                    messages=[{"role": "user", "content": "hi"}],
                    stream=True,
                )
                with self.assertRaises(fastapi.HTTPException) as c_exc:
                    await chat_srv._handle_streaming_request(
                        GenerateReqInput(text="hi", stream=True), chat_req, Mock()
                    )
                self.assertEqual(c_exc.exception.status_code, 503)

                comp_srv = _TestServingCompletion(tm_stub)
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
                self.assertEqual(
                    (await chat_srv.handle_request(chat_req, Mock())).status_code, 503
                )

            gs = SN(tokenizer_manager=tm_stub)
            raw_req = SN(
                headers={},
                is_disconnected=AsyncMock(return_value=False),
                json=AsyncMock(return_value={"text": "hi", "stream": True}),
            )
            with patch.object(http_server, "_global_state", gs):
                with self.assertRaises(fastapi.HTTPException) as exc:
                    await http_server.generate_request(
                        GenerateReqInput(text="hi", stream=True), raw_req
                    )
                self.assertEqual(exc.exception.status_code, 503)
                tm_stub.generate_request = _gmid
                resp = await http_server.generate_request(
                    GenerateReqInput(text="hi", stream=True), raw_req
                )
                self.assertEqual(resp.status_code, 200)
                self.assertTrue(
                    any(b"EPD miss" in c for c in [c async for c in resp.body_iterator])
                )

        asyncio.run(_chk())

    def test_page_budget_oversize_400_pp_sync_and_h2d_guards(self):
        l2 = _MemL2()
        r0, c0, s0 = self._rec(0, 1, l2)
        pp1 = self._sched()
        (tr0, tc0, ts0), (tr1, tc1, ts1) = self._rec(0, 2, l2), self._rec(1, 2, l2)
        try:
            t0 = (
                torch.arange(0, 128, dtype=torch.float32).to(torch.bfloat16).view(4, 32)
            )
            t1 = (
                torch.arange(1000, 1128, dtype=torch.float32)
                .to(torch.bfloat16)
                .view(4, 32)
            )
            _put_l2(l2, "ns0:800", t0)
            _put_l2(l2, "ns0:801", t1)
            with (
                patch.object(pc, "EPD_MAX_PREFETCH_SCAN_REQS", 1),
                patch.object(pc, "EPD_PREFETCH_RETRY_INTERVAL_S", 0.001),
            ):
                outs = self._step1(
                    r0,
                    s0,
                    [
                        self._tok("t0"),
                        self._tok("h", [800, 801], [0, 0], [7, IMG, 9, IMG, 8]),
                        self._tok("t", [801], [0]),
                    ],
                    pp1,
                )
                self.assertTrue(
                    pickle.loads(
                        pickle.dumps(strip_epd_stage0_metadata_for_next_pp_stage(outs))
                    )[1].epd_pull_pending
                )
                self.assertTrue(
                    pickle.loads(pickle.dumps(strip_mm_features_for_pp_relay(outs)))[
                        1
                    ].epd_pull_pending
                )
                self._poll(
                    lambda: self._step1(r0, s0, [], pp1),
                    lambda: s0.waiting_queue[-1].epd_mm_ready,
                )
                self.assertTrue(
                    pp1.waiting_queue[1].epd_mm_ready
                    and pp1.waiting_queue[2].epd_mm_ready
                )

            # Segmented H2D copy skips prefix + rejects released item + deferred unpin.
            adm, tp_ov = s0.waiting_queue[1], SN(rank_in_group=0, world_size=1)
            mark_epd_slots_read([adm.multimodal_inputs])
            adm.multimodal_inputs.mm_items[0].model_specific_data[
                EPD_SEG_RELEASED_KEY
            ] = True
            emb = _get_segmented_precomputed_embedding(
                adm.multimodal_inputs.mm_items,
                [0, 2],
                prefix_length=[11],
                extend_length=[3],
                tp_group_override=tp_ov,
                device_override=torch.device("cpu"),
            )
            self.assertTrue(torch.equal(emb, t1[2:4]))
            with self.assertRaisesRegex(RuntimeError, "already released"):
                _get_segmented_precomputed_embedding(
                    adm.multimodal_inputs.mm_items,
                    [0, 2],
                    prefix_length=[0],
                    extend_length=[14],
                    tp_group_override=tp_ov,
                    device_override=torch.device("cpu"),
                )
            for q in list(s0.waiting_queue):
                q.release_multimodal_inputs()
            s0.waiting_queue.clear()
            r0._pull_cache_manager.drain_deferred_unpins()
            self.assertEqual(
                (c0.entries["ns0:800"].ref_count, c0.entries["ns0:801"].ref_count),
                (0, 0),
            )

            # Oversized request fails fast with 400 + asymmetric TP page budget + bitpack.
            n_big = c0.vision_pool.num_pages + 2
            self._step1(
                r0, s0, [self._tok("big", list(range(5000, 5000 + n_big)), [0] * n_big)]
            )
            self._step1(r0, s0, [])
            self.assertEqual(
                s0.streamed_aborts[0].finished_reason.status_code,
                HTTPStatus.BAD_REQUEST,
            )

            tc0.vision_pool.num_pages = tc1.vision_pool.num_pages = 4
            tr0._pull_cache_manager.max_pinned_ratio = (
                tr1._pull_cache_manager.max_pinned_ratio
            ) = 0.75
            for h in range(900, 907):
                _put_l2(l2, f"ns0:{h}", torch.ones((4, 32), dtype=torch.bfloat16))
            with patch.object(pc, "EPD_PREFETCH_RETRY_INTERVAL_S", 0.005):
                mk = lambda: [
                    self._tok("rA", [900, 901, 902], [0, 0, 0]),
                    self._tok("rB", [903, 904, 905], [0, 0, 1]),
                    self._tok("rC", [906], [1]),
                ]
                self._step2(tr0, ts0, tr1, ts1, mk(), mk())
                by = lambda s, rid: next(q for q in s.waiting_queue if q.rid == rid)
                self._poll(
                    lambda: self._step2(tr0, ts0, tr1, ts1, [], []),
                    lambda: by(ts0, "rA").epd_mm_ready and by(ts0, "rC").epd_mm_ready,
                )
                self.assertFalse(by(ts0, "rB").epd_mm_ready)
                for s in (ts0, ts1):
                    qa = by(s, "rA")
                    s.waiting_queue.remove(qa)
                    release_epd_slots(qa.multimodal_inputs)
                self._poll(
                    lambda: self._step2(tr0, ts0, tr1, ts1, [], []),
                    lambda: by(ts0, "rB").epd_mm_ready,
                )
                for q in list(ts0.waiting_queue) + list(ts1.waiting_queue):
                    q.release_multimodal_inputs()
            smp = [0, 1, 2, 3, 4] * 7 + [1, 0, 4]
            self.assertEqual(
                pc._unpack_pull_statuses(pc._pack_pull_statuses(smp), len(smp)), smp
            )
        finally:
            c0.close()
            tc0.close()
            tc1.close()

    def test_pure_pd_decode_metadata_skip_and_dp_attention_prefill_rejection(self):
        args = ServerArgs(
            model_path="dummy",
            decode_mm_metadata_only=True,
            pp_size=2,
            disaggregation_mode="prefill",
            language_only=True,
            encoder_transfer_backend="mooncake",
            encoder_urls=["http://127.0.0.1:30000"],
        )
        self.assertTrue(args.decode_mm_metadata_only)

        # 1) Pure static PD decode with --decode-mm-metadata-only skips
        #    EncoderBootstrapServer and mm_receiver completely.
        def _init_tm(
            *,
            mode: str,
            decode_meta_only: bool,
            role_switch: bool = False,
            attn_dp_size: int = 1,
            use_pull_cache: bool = True,
        ):
            mgr = _HarnessTokenizerManager(
                server_args=SN(attn_dp_size=attn_dp_size),
                model_config=SN(
                    dtype=torch.bfloat16,
                    hf_config=SN(architectures=[M3], model_type="minimax_m3_vl"),
                ),
                mm_processor=SN(decode_mm_metadata_by_default=False),
            )
            fake_recv = _HarnessMMReceiverHTTP(_use_pull_cache=use_pull_cache)
            boot_mock = Mock(return_value="boot_srv")
            recv_mock = Mock(return_value=fake_recv)
            disagg_cfg = SN(
                disaggregation_mode=mode,
                enable_pd_role_switch=role_switch,
                language_only=True,
                decode_mm_metadata_only=decode_meta_only,
                encoder_urls=["http://127.0.0.1:30000"],
                encoder_bootstrap_port=30100,
            )
            with (
                patch.object(tm, "get_disagg", return_value=disagg_cfg),
                patch.object(tm, "get_serving", return_value=SN(host="127.0.0.1")),
                patch.object(
                    tm, "get_parallel", return_value=SN(attn_dp_size=attn_dp_size)
                ),
                patch.object(
                    tm,
                    "is_pure_pd_decode",
                    return_value=(mode == "decode" and not role_switch),
                ),
                patch.object(tm, "start_disagg_service", return_value=None),
                patch.object(er, "EncoderBootstrapServer", boot_mock),
                patch.object(tm, "create_mm_receiver", recv_mock),
            ):
                mgr.init_disaggregation(start_pd_bootstrap_service=True)
                dispatch_img = mgr._epd_dispatch_enabled(
                    GenerateReqInput(text="hi", image_data=["img://1"])
                )
            return mgr, boot_mock, recv_mock, dispatch_img

        dec_mgr, dec_boot, dec_recv, dec_dispatch = _init_tm(
            mode="decode", decode_meta_only=True, role_switch=False
        )
        self.assertTrue(dec_mgr._skip_decode_mm_receiver)
        self.assertEqual(dec_mgr.encoder_urls, [])
        self.assertIsNone(dec_mgr.encoder_bootstrap_server)
        self.assertIsNone(dec_mgr.mm_receiver)
        dec_boot.assert_not_called()
        dec_recv.assert_not_called()
        self.assertFalse(dec_dispatch)

        # Role-switchable decode is NOT pure static PD decode -> keeps bootstrap & receiver.
        rs_mgr, rs_boot, rs_recv, _ = _init_tm(
            mode="decode", decode_meta_only=True, role_switch=True
        )
        self.assertFalse(rs_mgr._skip_decode_mm_receiver)
        rs_boot.assert_called_once()
        rs_recv.assert_called_once()

        # Prefill with dp_attention_size=1 succeeds and enables EPD dispatch.
        pre_mgr, pre_boot, pre_recv, pre_dispatch = _init_tm(
            mode="prefill", decode_meta_only=True, attn_dp_size=1, use_pull_cache=True
        )
        self.assertFalse(pre_mgr._skip_decode_mm_receiver)
        pre_boot.assert_called_once()
        pre_recv.assert_called_once()
        self.assertTrue(pre_dispatch)

        # 2) dp_attention_size > 1 (attn_dp_size > 1) on Mooncake EPD prefill raises ValueError.
        with self.assertRaisesRegex(ValueError, "dp_attention_size=1"):
            _init_tm(
                mode="prefill",
                decode_meta_only=False,
                attn_dp_size=2,
                use_pull_cache=True,
            )

        # Decode mode with attn_dp_size > 1 is allowed (pull-cache inactive on decode).
        def _mk_receiver(mode, tp_size, attn_dp_size=1, attn_cp_size=1):
            fake_grp = SN(ranks=list(range(max(tp_size // attn_dp_size, 1))))
            with (
                _env(SGLANG_EPD_PULL_CACHE="1"),
                patch.object(
                    er,
                    "get_disagg",
                    return_value=SN(
                        disaggregation_mode=mode,
                        disaggregation_ib_device=None,
                        encoder_transfer_backend="mooncake",
                        encoder_urls=["http://127.0.0.1:30000"],
                    ),
                ),
                patch.object(
                    er,
                    "get_parallel",
                    return_value=SN(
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
                patch.object(er, "get_serving", return_value=SN(host="127.0.0.1")),
                patch.object(er, "get_device", return_value=SN(device="cpu", gpu_id=0)),
            ):
                return er.MMReceiverHTTP(
                    server_args=args,
                    hf_config=None,
                    encode_urls=["http://127.0.0.1:30000"],
                    scheduler=SN(waiting_queue=[], model_config=None),
                )

        dec_rec = _mk_receiver("decode", tp_size=8, attn_dp_size=8)
        self.assertFalse(dec_rec.use_pull_cache)
        with patch.object(
            er, "get_disagg", return_value=SN(disaggregation_mode="decode")
        ):
            self.assertEqual(dec_rec.process_waiting_requests(["x"])[0], ["x"])
        with self.assertRaisesRegex(ValueError, "attn_dp_size"):
            _mk_receiver("prefill", tp_size=8, attn_dp_size=2, attn_cp_size=2)


class TestEpdRlLifecycle(unittest.TestCase):
    def test_encoder_and_pp0_release_resume_weight_updater_and_close_idempotency(self):
        from sglang.srt.disaggregation.encoder import http_server as ehs
        from sglang.srt.disaggregation.encoder.runtime import (
            DPDispatcher,
            EncoderRuntime,
        )
        from sglang.srt.managers.scheduler_components import weight_updater as wu_mod
        from sglang.srt.mem_cache.multimodal_cache import MultiModalStaticCache

        self.assertNotIn(
            "/flush_cache", {getattr(r, "path", None) for r in ehs.app.routes}
        )
        ev, unreg, closed = [], [], []
        st = SN(
            register_buffer=lambda _t: None,
            unmount_gpu_segment=lambda release_tensor=True: ev.append("unm"),
            unregister_buffer=lambda t: (ev.append("unreg"), unreg.append(t.numel())),
            close=lambda: (ev.append("close"), closed.append(True)),
        )
        ring = EncoderGpuStagingRing(st, torch.float32, device="cpu", ring_size_mb=1)
        enc = _HarnessMMEncoder(
            background_tasks=set(),
            embedding_store=st,
            staging_ring=ring,
            mm_global_cache=None,
            mm_cache=MultiModalStaticCache(MIB),
            executor=SN(
                shutdown=lambda wait=False, cancel_futures=False: ev.append("exec")
            ),
            schedule_socket=SN(close=lambda linger=0: None),
        )

        async def _life():
            term, dp_t = [], []
            mk_p = lambda box: SN(
                is_alive=lambda: not box,
                terminate=lambda: box.append(1),
                join=lambda timeout=None: None,
                kill=lambda: None,
            )
            rt = EncoderRuntime(
                enc,
                SN(start=lambda: None, stop=lambda: asyncio.sleep(0)),
                [SN(close=lambda linger=0: None)],
                None,
                [mk_p(term)],
            )
            disp = DPDispatcher(
                1,
                [SN(close=lambda linger=0: None)],
                [SN(close=lambda linger=0: None)],
                SN(close=lambda linger=0: None),
                [mk_p(dp_t)],
            )

            def _start_disp():
                t = asyncio.create_task(asyncio.sleep(10))
                disp.background_tasks.add(t)

            disp.start = _start_disp
            old_rt, old_dp = ehs.local_runtime, ehs.dp_dispatcher
            try:
                for lr, dp in ((rt, None), (None, disp)):
                    ehs.local_runtime, ehs.dp_dispatcher = lr, dp
                    async with ehs._lifespan(ehs.app):
                        pass
            finally:
                ehs.local_runtime, ehs.dp_dispatcher = old_rt, old_dp
            self.assertEqual(
                (term, dp_t, ev[:3]), ([1], [1], ["unm", "unreg", "close"])
            )

        asyncio.run(_life())
        enc.close()
        ring.close()
        self.assertEqual((len(unreg), len(closed), ring.ring_tensor), (1, 1, None))

        # PP0 pull-cache two-phase release, virtual-address invariant ensure_store,
        # SchedulerWeightUpdaterManager KV_CACHE gating, & forced close.
        ctrl = EmbeddingCacheController(
            0,
            1,
            None,
            max_pool_size_gb=0.002,
            hidden_dims={Modality.IMAGE: 16},
            all_rank_get=False,
            dtype=torch.float32,
        )
        ptr0, n0, pe, regs = (
            ctrl.vision_pool.tensor.data_ptr(),
            ctrl.vision_pool.tensor.numel(),
            [],
            [],
        )
        v_mmap = ctrl.vision_pool.mmap_buffer
        self.assertIsNotNone(v_mmap)
        mk_r = lambda: SN(
            register_buffer=lambda t: regs.append(t.data_ptr()),
            unregister_buffer=lambda _t: (
                self.assertFalse(v_mmap._released) or pe.append("unreg")
            ),
            close=lambda: self.assertFalse(v_mmap._released) or pe.append("close"),
        )
        ctrl.attach_embedding_store(mk_r())
        mgr = _EPDPullCacheManager(
            hf_config=None,
            dtype=torch.float32,
            tp_rank=0,
            gpu_id=0,
            host="127.0.0.1",
            cache_controller=ctrl,
        )
        ctrl.reserve_waiting_keys(["i1"], [32], Modality.IMAGE)
        self.assertFalse(mgr.release_memory_occupation())
        ctrl.vision_pool.tensor[0, 0] = 7.5
        ctrl.release_waiting_keys(["i1"])
        self.assertTrue(mgr.release_memory_occupation(discard=False))
        self.assertEqual(
            (pe, ctrl._memory_released, v_mmap._discard_pending),
            (["unreg", "close"], True, True),
        )
        self.assertTrue(
            mgr.discard_released_memory() and mgr.release_memory_occupation()
        )
        self.assertEqual(
            (ctrl.vision_pool.tensor.data_ptr(), ctrl.vision_pool.tensor.numel()),
            (ptr0, n0),
        )
        mgr._create_reader_store = lambda _c: mk_r()
        mgr.ensure_store({"master_server_address": "127.0.0.1:50051"})
        self.assertEqual(
            (ctrl._memory_released, float(ctrl.vision_pool.tensor[0, 0].item()), regs),
            (False, 0.0, [ptr0, ptr0]),
        )

        # Upstream SchedulerWeightUpdaterManager drains & gates idle across ranks
        # and releases/resumes pull_mgr under GPU_MEMORY_TYPE_KV_CACHE.
        with patch.object(
            wu_mod,
            "get_parallel",
            return_value=SN(tp_group=SN(cpu_group=None)),
        ):
            w_mgr = SchedulerWeightUpdaterManager(
                tp_worker=None,
                draft_worker=None,
                memory_saver_adapter=SN(pause=Mock(), resume=Mock(), enabled=False),
                flush_cache=Mock(),
                is_fully_idle=lambda ignore_waiting=False: mgr.is_idle(),
                scheduler=SN(
                    pause_state=SN(paused=False),
                    request_lists=lambda: {},
                    disaggregation_mode=DisaggregationMode.PREFILL,
                    disagg_prefill_bootstrap_queue=SN(
                        release_memory_occupation=Mock(),
                        resume_memory_occupation=Mock(),
                    ),
                    mm_receiver=SN(_pull_cache_manager=mgr),
                ),
            )

        with (
            patch.object(
                wu_mod, "control_request_all_gather_object", side_effect=lambda x: [x]
            ),
            patch.object(wu_mod, "control_request_barrier", side_effect=lambda: None),
            patch.object(
                wu_mod.torch,
                "get_device_module",
                return_value=SN(synchronize=lambda: None),
            ),
        ):
            ctrl.reserve_waiting_keys(["i_busy"], [32], Modality.IMAGE)
            busy_out = w_mgr.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
            )
            self.assertFalse(busy_out.success)
            self.assertFalse(ctrl._memory_released)

            ctrl.release_waiting_keys(["i_busy"])
            ok_out = w_mgr.release_memory_occupation(
                ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
            )
            self.assertTrue(ok_out.success)
            self.assertTrue(ctrl._memory_released)
            self.assertIsNone(ctrl.embedding_store)
            self.assertEqual(ctrl.vision_pool.tensor.data_ptr(), ptr0)
            self.assertIn(GPU_MEMORY_TYPE_KV_CACHE, w_mgr.offload_tags)

            w_mgr.resume_memory_occupation(
                ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
            )
            self.assertFalse(ctrl._memory_released)
            self.assertEqual(ctrl.vision_pool.tensor.data_ptr(), ptr0)
            self.assertNotIn(GPU_MEMORY_TYPE_KV_CACHE, w_mgr.offload_tags)

        ctrl.reserve_waiting_keys(["i2"], [32], Modality.IMAGE)
        mgr.close()
        self.assertTrue(
            ctrl._destroyed
            and ctrl.vision_pool.tensor.numel() == 0
            and ctrl.embedding_store is None
        )

    def test_singleflight_cold_dedup_and_mooncake_put_lease_retry(self):
        mc = _HarnessMooncakeEmbeddingStore(
            _replicate_config=SN(replica_num=1, preferred_segment="host0"),
        )
        puts, exists = [], []
        mc.store = SN(
            batch_put_from=lambda ks, ps, szs, _r=None: (
                puts.append(list(ks)) or [0] * len(ks)
            ),
            batch_is_exist=lambda ks: (
                exists.append(list(ks)),
                [1, 0] if len(exists) == 1 else [1] * len(ks),
            )[1],
        )
        self.assertEqual(
            mc.batch_put(
                ["k_keep", "k_raced"], [1000, 2000], [64, 64], skip_exist_check=True
            ),
            [True, True],
        )
        self.assertEqual(puts, [["emb_k_keep", "emb_k_raced"], ["emb_k_raced"]])

        l2, dim, vruns, ids = _MemL2(), 32, [], []
        gate, ent = threading.Event(), threading.Event()
        ident = lambda item, content_hash=None: (
            ids.append(item),
            (
                f"s_{item}",
                {},
                [1, 4, 2],
                101 if "hit" in str(item) else (202 if "dup2" in str(item) else 999),
            ),
        )[1]
        fwd = lambda _c, outs, cnts: (
            vruns.append(len(outs)),
            ent.set(),
            gate.wait(timeout=3.0),
            [torch.full((int(c), dim), 5.0, dtype=torch.bfloat16) for c in cnts],
        )[-1]
        enc, cache, ex = _make_enc(l2, dim=dim, ident_fn=ident, fwd_fn=fwd)
        try:
            _put_l2(
                l2, enc._mm_cache_key(101), torch.ones((4, dim), dtype=torch.bfloat16)
            )
            recorded_metrics: list[tuple[int, int]] = []
            metrics_stub = MagicMock()
            metrics_stub.record_cache_files.side_effect = (
                lambda hits, total, modality="image": recorded_metrics.append(
                    (hits, total)
                )
            )

            async def _run():
                mk = lambda r, items: {
                    "req_id": r,
                    "modality": "image",
                    "mm_items": [f"data:image/png;base64,{t}" for t in items],
                    "cache_only": True,
                }
                t1 = asyncio.create_task(
                    execute_encode_pipeline(enc, None, mk("m1", ["miss"]))
                )
                t2 = asyncio.create_task(
                    execute_encode_pipeline(enc, None, mk("m2", ["miss"]))
                )
                await asyncio.to_thread(ent.wait, 2.0)
                t0 = time.perf_counter()
                for j in range(2):
                    self.assertEqual(
                        (
                            await execute_encode_pipeline(
                                enc, None, mk(f"h{j}", ["hit"])
                            )
                        )["item_hashes_hex"],
                        ["65"],
                    )
                self.assertLess((time.perf_counter() - t0) * 1000.0, 200.0)
                gate.set()
                r1, r2 = await asyncio.gather(t1, t2)
                self.assertEqual(
                    (r1["item_hashes_hex"], r2["item_hashes_hex"]), (["3e7"], ["3e7"])
                )
                # Duplicate cold images in one request must all count as misses, not hits.
                with patch.object(es, "encoder_metrics_collector", metrics_stub):
                    await execute_encode_pipeline(enc, None, mk("d1", ["dup2"] * 4))
                    await execute_encode_pipeline(
                        enc, None, mk("d2", ["dup2"] * 2 + ["hit"] * 2)
                    )

            asyncio.run(_run())
            self.assertEqual(
                (vruns, ids.count("data:image/png;base64,hit"), recorded_metrics),
                ([1, 1], 1, [(0, 4), (4, 4)]),
            )
        finally:
            gate.set()
            enc.close()
            ex.shutdown(wait=True)
            cache.close()


if __name__ == "__main__":
    unittest.main()
