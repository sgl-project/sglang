"""Unit tests for unified Mooncake MM storage, DRAM donor, VRAM segments, staging ring, and anti-UAF teardown."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import ctypes
import importlib
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.pd_disaggregation_hook import handle_mm_global_cache
from sglang.srt.arg_groups.resolution_hooks import _OVERRIDABLE_HOOKS
from sglang.srt.disaggregation.encoder.gpu_staging_ring import (
    _RETAINED_STAGING_RING_TENSORS,
    EncoderGpuStagingRing,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.storage.mooncake_store import mm_cache_config as mc_cfg_mod
from sglang.srt.mem_cache.storage.mooncake_store import segment_donor as sd_mod
from sglang.srt.mem_cache.storage.mooncake_store.mm_cache_config import (
    parse_mm_global_cache_extra_config,
    resolve_donor_dram_bytes,
    resolve_mm_dram_donor_config,
    resolve_mm_global_cache_reader_ib_device,
    resolve_mm_global_cache_store_kwargs,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store import (
    _RETAINED_VRAM_SEGMENT_TENSORS,
    MooncakeEmbeddingStore,
    resolve_gpu_segment_bytes,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeBaseStore,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_vram_segment import (
    FALLBACK_VRAM_MOUNT_CHUNK_BYTES,
    MOONCAKE_SEGMENT_ALIGN_BYTES,
    MountedVramSegment,
    VramSegmentMountError,
    mount_cuda_segment_chunks,
    unmount_cuda_segment_chunks,
)
from sglang.srt.mem_cache.storage.mooncake_store.segment_donor import (
    MooncakeDramSegmentDonor,
    maybe_launch_mm_dram_donor,
    maybe_launch_mm_dram_donor_async,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

MIB = 1024**2
GIB = 1024**3


def _env(**kw):
    return patch.dict(os.environ, kw, clear=False)


class _HarnessMooncakeEmbeddingStore(MooncakeEmbeddingStore):
    def __init__(self, **kwargs):
        MooncakeBaseStore.__init__(self)
        self._hbm_segment_tensor = None
        self._hbm_mounted_chunks = []
        self._hbm_mounted_bytes = 0
        self._segment_name = ""
        self._replicate_config = None
        self._io_cond = threading.Condition()
        self._active_io = 0
        self._closing = False
        self.__dict__.update(kwargs)


def _install_fast_donor_workers(tmpdir: str):
    mod_name = f"_tmp_mm_donor_{os.getpid()}_{int(time.time() * 1e6)}"
    mod_path = os.path.join(tmpdir, f"{mod_name}.py")
    with open(mod_path, "w", encoding="utf-8") as f:
        f.write(
            "import os, signal, threading\n"
            "def worker_ok(cfg, parent_pid, ready_conn):\n"
            "    inherited_cvd = os.environ.get('CUDA_VISIBLE_DEVICES')\n"
            "    if os.getppid() != parent_pid:\n"
            "        ready_conn.close()\n"
            "        return\n"
            "    stop = threading.Event()\n"
            "    signal.signal(signal.SIGTERM, lambda *_a: stop.set())\n"
            "    ready_conn.send({\n"
            "        'ok': True,\n"
            "        'segment_name': f'fake-donor:{os.getpid()}',\n"
            "        'segment_bytes': cfg.segment_bytes,\n"
            "        'pid': os.getpid(),\n"
            "        'cuda_visible_devices': inherited_cvd,\n"
            "    })\n"
            "    ready_conn.close()\n"
            "    stop.wait(timeout=30.0)\n"
            "    marker = os.environ.get('_TEST_DONOR_CLEAN_MARKER')\n"
            "    if marker:\n"
            "        with open(marker, 'w', encoding='utf-8') as mf:\n"
            "            mf.write(f'clean:{os.getpid()}')\n"
            "\n"
            "def worker_fail(_cfg, _parent_pid, ready_conn):\n"
            "    ready_conn.send({\n"
            "        'ok': False,\n"
            "        'error': 'RuntimeError: simulated donor mount failure',\n"
            "        'traceback': '',\n"
            "    })\n"
            "    ready_conn.close()\n"
            "    raise SystemExit(1)\n"
        )
    sys.path.insert(0, tmpdir)
    mod = importlib.import_module(mod_name)
    py_path = os.pathsep.join(
        [p for p in (tmpdir, os.environ.get("PYTHONPATH", "")) if p]
    )
    return mod, mod_name, py_path


class TestMooncakeVramSegmentAndSizing(unittest.TestCase):
    def test_sigsegv_triple_guard_headroom_chunk_fallback_and_local_preference(self):
        seen_mc = []

        class _InitRaw:
            def setup(self, *_a, **_k):
                seen_mc.append(os.environ.get("MC_STORE_MEMCPY"))
                return 0

            def get_hostname(self):
                return "10.0.0.5"

            def close(self):
                return 0

        cfg = dict(
            master_server_address="10.0.0.1:50051",
            metadata_server="P2PHANDSHAKE",
            protocol="rdma",
            local_hostname="10.0.0.5",
            global_segment_size=0,
        )
        with (
            _env(MC_STORE_MEMCPY=""),
            patch.object(
                MooncakeEmbeddingStore,
                "_import_mooncake_store",
                return_value=_InitRaw,
            ),
        ):
            s = MooncakeEmbeddingStore(storage_config=cfg)
            self.assertEqual((seen_mc, os.environ.get("MC_STORE_MEMCPY")), (["0"], "0"))
            self.assertTrue(s.close())

        seen_mc.clear()
        with (
            _env(MC_STORE_MEMCPY="1"),
            patch.object(
                MooncakeEmbeddingStore,
                "_import_mooncake_store",
                return_value=_InitRaw,
            ),
        ):
            with self.assertRaisesRegex(ValueError, "MC_STORE_MEMCPY"):
                MooncakeEmbeddingStore(storage_config=cfg)
            s_reader = MooncakeEmbeddingStore(
                storage_config=cfg, require_memcpy_disabled=False
            )
            self.assertEqual((seen_mc, os.environ.get("MC_STORE_MEMCPY")), (["1"], "1"))
            self.assertTrue(s_reader.close())

        st = _HarnessMooncakeEmbeddingStore(
            store=SimpleNamespace(),
            config=SimpleNamespace(
                protocol="tcp",
                enable_ssd_offload=False,
                standalone_storage=False,
            ),
        )
        self.assertEqual(st.mount_gpu_segment("cuda:0", "85%"), 0)
        with self.assertRaises(ValueError):
            mount_cuda_segment_chunks(
                SimpleNamespace(), 0x10000000, 64 * MIB, protocol="tcp"
            )

        tcp_store = SimpleNamespace(
            config=SimpleNamespace(protocol="tcp"),
            register_buffer=lambda _t: None,
            unregister_buffer=lambda _t: True,
        )
        tcp_ring = EncoderGpuStagingRing(
            tcp_store, torch.bfloat16, device="cuda:0", ring_size_bytes=2048
        )
        try:
            self.assertEqual(tcp_ring.device, torch.device("cpu"))
            self.assertFalse(tcp_ring.ring_tensor.is_cuda)
        finally:
            self.assertTrue(tcp_ring.close())

        st.config = SimpleNamespace(
            protocol="rdma", enable_ssd_offload=False, standalone_storage=False
        )
        for bad_mc in ("1", "auto", " 0 "):
            with _env(MC_STORE_MEMCPY=bad_mc):
                with self.assertRaisesRegex(ValueError, "MC_STORE_MEMCPY"):
                    st.mount_gpu_segment("cuda:0", "85%")
                with self.assertRaisesRegex(ValueError, "MC_STORE_MEMCPY"):
                    mount_cuda_segment_chunks(
                        SimpleNamespace(), 0x10000000, 64 * MIB, protocol="rdma"
                    )

        with _env(MC_STORE_MEMCPY="0", MOONCAKE_ENABLE_SSD_OFFLOAD="0"):
            st.config = SimpleNamespace(
                protocol="rdma", enable_ssd_offload=True, standalone_storage=False
            )
            with self.assertRaisesRegex(ValueError, "SSD offload"):
                st.mount_gpu_segment("cuda:0", "85%")
            self.assertEqual(st.mount_gpu_segment("cuda:0", "0"), 0)
            st.config = SimpleNamespace(
                protocol="rdma", enable_ssd_offload=False, standalone_storage=False
            )
            with _env(MOONCAKE_ENABLE_SSD_OFFLOAD="true"):
                with self.assertRaisesRegex(ValueError, "SSD offload"):
                    st.mount_gpu_segment("cuda:0", "85%")

        # MOONCAKE_GPU_MIN_HEADROOM_GB floor + 92% cap + 16 MiB align.
        dev = torch.device("cpu")
        align = MOONCAKE_SEGMENT_ALIGN_BYTES
        with _env(MOONCAKE_GPU_MIN_HEADROOM_GB="16"):
            cases = [
                (72 * GIB, "85%", None, 56 * GIB),
                (12 * GIB, "85%", None, 0),
                (72 * GIB, "0", None, 0),
                (
                    200 * GIB + 7 * MIB,
                    "260gb",
                    None,
                    (int((200 * GIB + 7 * MIB) * 0.92) // align) * align,
                ),
                (4 * GIB, "85%", 0, (int(4 * GIB * 0.85) // align) * align),
            ]
            for free_b, spec, hr, exp in cases:
                got = resolve_gpu_segment_bytes(
                    dev,
                    spec,
                    min_headroom_bytes=hr,
                    mem_info_fn=lambda _d, f=free_b: (f, f + 8 * GIB),
                )
                self.assertEqual(got, exp)

        # Native pybind11 mount_segment: single mount default, 16 GiB fallback,
        # batch unmount_segment(segment_ids), rollback on failure & Mooncake < 0.3.15 guard.
        calls, unm = [], []

        def _mk_raw(fail=lambda _i, _s: False):
            def _mount(p, sz, _pr, _l):
                if fail(len(calls), sz):
                    return {"ret": -12, "segment_ids": []}
                idx = len(calls)
                calls.append((p, sz))
                return {"ret": 0, "segment_ids": [f"seg-{idx}-{p:#x}"]}

            return SimpleNamespace(
                mount_segment=_mount,
                unmount_segment=lambda sids: unm.append(list(sids)) or 0,
            )

        with _env(MC_STORE_MEMCPY="0"):
            single = mount_cuda_segment_chunks(
                _mk_raw(), 0x100000000, 64 * GIB, protocol="rdma"
            )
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
            raw_fb = _mk_raw(lambda _i, sz: sz > FALLBACK_VRAM_MOUNT_CHUNK_BYTES)
            with self.assertLogs(level="WARNING"):
                fb = mount_cuda_segment_chunks(
                    raw_fb, 0x200000000, 40 * GIB, protocol="rdma"
                )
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
            self.assertEqual(unmount_cuda_segment_chunks(raw_fb, fb), 0)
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
                mount_cuda_segment_chunks(
                    _mk_raw(lambda i, _s: i == 2),
                    0x30000000,
                    80 * MIB,
                    protocol="rdma",
                    chunk_bytes=32 * MIB,
                )
            self.assertEqual(unm, [["seg-1-0x32000000", "seg-0-0x30000000"]])

            legacy_store = SimpleNamespace(
                mount_segment=lambda *_a: (_ for _ in ()).throw(
                    TypeError("incompatible function arguments")
                )
            )
            with self.assertRaisesRegex(RuntimeError, "Mooncake >= 0.3.15"):
                mount_cuda_segment_chunks(
                    legacy_store, 0x40000000, 64 * MIB, protocol="rdma"
                )

        # Local-segment preference before/after GPU HBM mount & unmount.
        rs = _HarnessMooncakeEmbeddingStore(
            store=SimpleNamespace(
                get_hostname=lambda: "10.0.0.5:12000",
                unmount_segment=lambda _sids: 0,
            ),
            config=SimpleNamespace(
                local_hostname="10.0.0.5",
                protocol="rdma",
                global_segment_size=0,
                enable_ssd_offload=False,
                standalone_storage=False,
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

        class _BothReplicateConfig:
            def __init__(self):
                self.replica_num = 1
                self.preferred_segments = []
                self.preferred_segment = "stale"

        with patch.object(
            MooncakeEmbeddingStore,
            "_import_replicate_config_cls",
            return_value=_BothReplicateConfig,
        ):
            rs._refresh_replicate_config()
            self.assertIsNone(rs._replicate_config)

            seen_rcfgs = []
            rs.store.batch_is_exist = lambda ks: [1] * len(ks)
            rs.store.batch_put_from = lambda ks, _ps, _szs, rcfg=None: (
                seen_rcfgs.append(rcfg) or [0] * len(ks)
            )
            rs.batch_put(["k_unmounted"], [0x1000], [64], skip_exist_check=True)
            self.assertEqual(seen_rcfgs, [None])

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
                    return_value=SimpleNamespace(synchronize=lambda: None),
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

            self.assertTrue(rs.unmount_gpu_segment())
            self.assertEqual(rs.mounted_gpu_segment_bytes, 0)
            self.assertIsNone(rs._replicate_config)

        class _LegacyReplicateConfig:
            def __init__(self):
                self.preferred_segment = ""

        with patch.object(
            MooncakeEmbeddingStore,
            "_import_replicate_config_cls",
            return_value=_LegacyReplicateConfig,
        ):
            rs._hbm_mounted_bytes = 64 * GIB
            rs._refresh_replicate_config()
            self.assertEqual(rs._replicate_config.preferred_segment, "10.0.0.5:12000")


class TestDramDonorAndSubprocessLifecycle(unittest.TestCase):
    def test_donor_sizing_topologies_ib_dedup_and_0gpu_subprocess(self):
        from sglang import launch_server as ls_mod
        from sglang.srt.disaggregation.encoder import http_server as ehs
        from sglang.srt.entrypoints import http_server as entry_hs

        self.assertEqual(
            (
                resolve_donor_dram_bytes(
                    "100gb", effective_mem_bytes=2000 * GIB, num_local_gpus=1
                ),
                resolve_donor_dram_bytes(
                    "25gb", effective_mem_bytes=2000 * GIB, num_local_gpus=8
                ),
                resolve_donor_dram_bytes(
                    "0", effective_mem_bytes=2000 * GIB, num_local_gpus=8
                ),
            ),
            (100 * GIB, 200 * GIB, 0),
        )
        for bad_pct in ("50%", "85%", "0%", "0.5", 0.5, -16):
            with self.assertRaises(ValueError):
                resolve_donor_dram_bytes(
                    bad_pct, effective_mem_bytes=2000 * GIB, num_local_gpus=1
                )
        with self.assertRaisesRegex(ValueError, "x 8 local GPU"):
            resolve_donor_dram_bytes(
                "50gb", effective_mem_bytes=400 * GIB, num_local_gpus=8
            )

        dev_ev = []
        raw_d = type(
            "DonorRaw",
            (),
            {
                "setup": lambda _s, *_a, **_k: dev_ev.append("s") or 0,
                "get_hostname": lambda _s: "10.0.0.9:15000",
                "close": lambda _s: dev_ev.append("c"),
            },
        )
        donor = MooncakeDramSegmentDonor(
            master_server_address="10.0.0.1:50051",
            segment_size="100gb",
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

        # Multi-GPU JSON disaggregation_ib_device extracts & deduplicates local GPU NICs.
        ib_json = '{"0": "mlx5_0", "1": "mlx5_1,mlx5_0", "2": "mlx5_2", "3": "mlx5_3"}'
        with _env(
            SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER="10.0.0.2:50051",
            SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE="64gb",
            SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG='{"protocol": "rdma"}',
        ):
            dec_cfg = resolve_mm_dram_donor_config(
                SimpleNamespace(
                    encoder_only=False,
                    disaggregation_ib_device=ib_json,
                    host="10.0.0.8",
                    base_gpu_id=0,
                    gpu_id_step=1,
                    tp_size=2,
                    pp_size=1,
                    dp_size=1,
                    nnodes=1,
                ),
                effective_mem_bytes=400 * GIB,
            )
            self.assertEqual(
                (dec_cfg.device_name, dec_cfg.local_hostname, dec_cfg.segment_bytes),
                ("mlx5_0,mlx5_1", "10.0.0.8", 128 * GIB),
            )
            dec1_cfg = resolve_mm_dram_donor_config(
                SimpleNamespace(
                    encoder_only=False,
                    disaggregation_ib_device=ib_json,
                    host="127.0.0.1",
                    base_gpu_id=2,
                    gpu_id_step=1,
                    tp_size=1,
                    pp_size=1,
                    dp_size=1,
                    nnodes=1,
                ),
                effective_mem_bytes=400 * GIB,
            )
            self.assertEqual(
                (
                    dec1_cfg.device_name,
                    dec1_cfg.local_hostname,
                    dec1_cfg.segment_bytes,
                ),
                ("mlx5_2", None, 64 * GIB),
            )
            with self.assertRaisesRegex(ValueError, "No IB devices configured"):
                resolve_mm_dram_donor_config(
                    SimpleNamespace(
                        encoder_only=False,
                        disaggregation_ib_device=ib_json,
                        host="127.0.0.1",
                        base_gpu_id=6,
                        gpu_id_step=1,
                        tp_size=1,
                        pp_size=1,
                        dp_size=1,
                        nnodes=1,
                    ),
                    effective_mem_bytes=400 * GIB,
                )

        # Reader IB device resolution isolated from KV HiCache MOONCAKE_DEVICE.
        with _env(
            MOONCAKE_DEVICE="mlx5_hicache_leak",
            SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG="",
        ):
            self.assertEqual(
                resolve_mm_global_cache_reader_ib_device(
                    SimpleNamespace(
                        mm_global_cache_backend_extra_config=json.dumps(
                            {
                                "protocol": "rdma",
                                "ib_device": {"0": "mlx5_r0", "1": "mlx5_r1"},
                            }
                        ),
                        disaggregation_ib_device="mlx5_disagg",
                    ),
                    gpu_id=1,
                ),
                "mlx5_r1",
            )
            self.assertEqual(
                resolve_mm_global_cache_reader_ib_device(
                    SimpleNamespace(
                        mm_global_cache_backend_extra_config='{"protocol": "tcp", "ib_device": "mlx5_r0"}',
                        disaggregation_ib_device="mlx5_disagg",
                    ),
                    gpu_id=0,
                ),
                "",
            )
            self.assertEqual(
                resolve_mm_global_cache_reader_ib_device(
                    SimpleNamespace(
                        mm_global_cache_backend_extra_config=None,
                        disaggregation_ib_device=None,
                    ),
                    gpu_id=0,
                ),
                "",
            )

        # Per-local-GPU scaling across topologies + anti-double-multiply in _run_donor_child.
        topo_cases = [
            (
                "1gpu_encoder",
                dict(
                    encoder_only=True,
                    mm_global_cache_dram_size="192gb",
                    tp_size=1,
                    dp_size=1,
                    nnodes=1,
                ),
                192 * GIB,
            ),
            (
                "8gpu_tp8",
                dict(
                    encoder_only=False,
                    mm_global_cache_dram_size="25gb",
                    tp_size=8,
                    pp_size=1,
                    dp_size=1,
                    nnodes=1,
                    enable_dp_attention=False,
                ),
                200 * GIB,
            ),
            (
                "2node_16gpu_tp8_pp2",
                dict(
                    encoder_only=False,
                    mm_global_cache_dram_size="25gb",
                    tp_size=8,
                    pp_size=2,
                    dp_size=1,
                    nnodes=2,
                    enable_dp_attention=False,
                ),
                200 * GIB,
            ),
            (
                "8gpu_dp8_attn",
                dict(
                    encoder_only=False,
                    mm_global_cache_dram_size="25gb",
                    tp_size=8,
                    pp_size=1,
                    dp_size=8,
                    nnodes=1,
                    enable_dp_attention=True,
                ),
                200 * GIB,
            ),
        ]
        for label, kw, expected_bytes in topo_cases:
            with self.subTest(dram_topo=label):
                cfg_topo = resolve_mm_dram_donor_config(
                    SimpleNamespace(
                        mm_global_cache_mooncake_master="10.0.0.2:50051",
                        mm_global_cache_backend_extra_config='{"protocol": "tcp"}',
                        disaggregation_ib_device=None,
                        host="10.0.0.8",
                        base_gpu_id=0,
                        gpu_id_step=1,
                        **kw,
                    ),
                    effective_mem_bytes=500 * GIB,
                )
                self.assertEqual(cfg_topo.segment_bytes, expected_bytes)

        cfg_8gpu = resolve_mm_dram_donor_config(
            SimpleNamespace(
                encoder_only=False,
                mm_global_cache_mooncake_master="10.0.0.2:50051",
                mm_global_cache_dram_size="25gb",
                mm_global_cache_backend_extra_config='{"protocol": "tcp"}',
                disaggregation_ib_device=None,
                host="10.0.0.8",
                base_gpu_id=0,
                gpu_id_step=1,
                tp_size=8,
                pp_size=1,
                dp_size=1,
                nnodes=1,
                enable_dp_attention=False,
            ),
            effective_mem_bytes=500 * GIB,
        )
        mounted_bytes_seen: list[int] = []
        cap_store_cls = type(
            "CapStore",
            (),
            {
                "setup": lambda _s, _h, _m, seg_b, *_a, **_k: (
                    mounted_bytes_seen.append(seg_b) or 0
                ),
                "get_hostname": lambda _s: "10.0.0.8:15000",
                "close": lambda _s: None,
            },
        )
        child_msgs: list[dict] = []
        fake_conn = SimpleNamespace(
            send=lambda m: child_msgs.append(m), close=lambda: None
        )
        with (
            patch.object(
                sd_mod, "_import_mooncake_store_cls", return_value=cap_store_cls
            ),
            patch.object(sd_mod, "_set_parent_death_signal", return_value=True),
            patch.object(
                mc_cfg_mod,
                "detect_effective_container_memory_bytes",
                return_value=(500 * GIB, 500 * GIB, None),
            ),
            patch.object(sd_mod.signal, "signal"),
            patch.object(
                sd_mod.threading,
                "Event",
                return_value=SimpleNamespace(set=lambda: None, wait=lambda: None),
            ),
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}, clear=False),
        ):
            sd_mod._run_donor_child(cfg_8gpu, os.getppid(), fake_conn)
        self.assertEqual(len(child_msgs), 1)
        self.assertTrue(child_msgs[0]["ok"])
        self.assertEqual(child_msgs[0]["segment_bytes"], 200 * GIB)
        self.assertEqual(child_msgs[0]["cuda_visible_devices"], "")
        self.assertEqual(mounted_bytes_seen, [200 * GIB])

        # Concrete server entrypoints manage donor lifecycle directly (without outer launch_server double-wrap).
        donor_events: list[str] = []

        @contextlib.contextmanager
        def _trace_donor(_sa):
            donor_events.append("enter")
            try:
                yield SimpleNamespace(close=lambda: None)
            finally:
                donor_events.append("exit")

        def _trace_start_donor(_sa):
            donor_events.append("start")
            return SimpleNamespace(close=lambda: donor_events.append("close"))

        with patch.object(
            entry_hs,
            "launch_server",
            side_effect=lambda _sa: donor_events.append("http_body"),
        ):
            ls_mod.run_server(ServerArgs(model_path="dummy"))
        self.assertEqual(donor_events, ["http_body"])

        for block_nonzero, expected_ev in (
            ("1", ["start", "engine_subprocs", "close"]),
            ("0", ["start", "engine_subprocs"]),
        ):
            donor_events.clear()
            with (
                _env(SGLANG_BLOCK_NONZERO_RANK_CHILDREN=block_nonzero),
                patch.object(
                    sd_mod, "start_mm_dram_donor_if_enabled", _trace_start_donor
                ),
                patch.object(entry_hs, "_reserve_http_socket", return_value=None),
                patch.object(
                    entry_hs, "get_parallel", return_value=SimpleNamespace(node_rank=1)
                ),
                patch.object(
                    entry_hs.Engine,
                    "_launch_subprocesses",
                    side_effect=lambda **_kw: (
                        donor_events.append("engine_subprocs")
                        or (
                            None,
                            None,
                            None,
                            SimpleNamespace(reserved_metrics_socket=None),
                            None,
                            None,
                        )
                    ),
                ),
            ):
                entry_hs.launch_server(
                    ServerArgs(model_path="dummy", nnodes=2, node_rank=1)
                )
            self.assertEqual(donor_events, expected_ev)

        donor_events.clear()
        with (
            patch.object(sd_mod, "maybe_launch_mm_dram_donor", _trace_donor),
            patch.object(ehs, "configure_logger", lambda *_a, **_k: None),
            patch.object(ehs, "publish", lambda *_a, **_k: None),
            patch.object(
                ehs,
                "get_parallel",
                return_value=SimpleNamespace(dp_size=1, num_dp_ranks=1),
            ),
            patch.object(
                ehs,
                "get_observability",
                return_value=SimpleNamespace(enable_metrics=False),
            ),
            patch.object(
                ehs,
                "get_disagg",
                return_value=SimpleNamespace(encoder_register_urls=None),
            ),
            patch.object(
                ehs,
                "get_serving",
                return_value=SimpleNamespace(host="127.0.0.1", port=30000),
            ),
            patch.object(
                ehs,
                "launch_local_runtime",
                side_effect=lambda _sa: (
                    donor_events.append("enc_runtime")
                    or SimpleNamespace(
                        encoder=None,
                        scheduler=None,
                        send_sockets=None,
                        stop=self._noop_async,
                    )
                ),
            ),
            patch.object(ehs.uvicorn, "run", lambda *_a, **_k: None),
        ):
            ehs.launch_server(ServerArgs(model_path="dummy", encoder_only=True))
        self.assertEqual(donor_events, ["enter", "enc_runtime", "exit"])

        # Managed 0-GPU subprocess: sync + async context managers, CUDA_VISIBLE_DEVICES=""
        # fork+exec isolation, SIGTERM cleanup, and fail-fast error.
        donor_args = SimpleNamespace(
            encoder_only=False,
            mm_global_cache_mooncake_master="10.0.0.1:50051",
            mm_global_cache_dram_size="16mb",
            mm_global_cache_backend_extra_config='{"protocol": "tcp", "metadata_server": "P2PHANDSHAKE"}',
            disaggregation_ib_device=None,
            host="0.0.0.0",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            worker_mod, worker_mod_name, py_path = _install_fast_donor_workers(tmpdir)
            try:
                marker = os.path.join(tmpdir, "clean_exit")
                with _env(
                    CUDA_VISIBLE_DEVICES="0,1",
                    _TEST_DONOR_CLEAN_MARKER=marker,
                    PYTHONPATH=py_path,
                ):
                    with maybe_launch_mm_dram_donor(
                        donor_args, worker_target=worker_mod.worker_ok
                    ) as outer:
                        self.assertIsNotNone(outer)
                        self.assertTrue(outer.is_alive())
                        self.assertEqual(outer.cuda_visible_devices, "")
                        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "0,1")
                    self.assertFalse(outer.is_alive())
                    self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "0,1")
                    self.assertTrue(os.path.isfile(marker))
                    with open(marker, encoding="utf-8") as f:
                        self.assertEqual(f.read(), f"clean:{outer.pid}")

                    async def _check_async_donor():
                        async with maybe_launch_mm_dram_donor_async(
                            donor_args, worker_target=worker_mod.worker_ok
                        ) as async_h:
                            self.assertIsNotNone(async_h)
                            self.assertTrue(async_h.is_alive())
                        self.assertFalse(async_h.is_alive())

                    import asyncio

                    asyncio.run(_check_async_donor())

                    with self.assertRaisesRegex(
                        RuntimeError, "simulated donor mount failure"
                    ):
                        with maybe_launch_mm_dram_donor(
                            donor_args, worker_target=worker_mod.worker_fail
                        ):
                            pass
            finally:
                sys.modules.pop(worker_mod_name, None)
                if tmpdir in sys.path:
                    sys.path.remove(tmpdir)

    @staticmethod
    async def _noop_async():
        return None


class TestLegacyConfigDeprecationAndKvIsolation(unittest.TestCase):
    def test_cli_args_hook_registration_and_removed_symbols(self):
        self.assertIn("handle_mm_global_cache", _OVERRIDABLE_HOOKS)
        self.assertFalse(hasattr(envs, "SGLANG_MM_GLOBAL_CACHE_POOL_SIZE_GB"))
        self.assertFalse(hasattr(envs, "SGLANG_EPD_PULL_CACHE"))
        for new_env in (
            "MOONCAKE_GPU_SEGMENT_SIZE",
            "MOONCAKE_GPU_MIN_HEADROOM_GB",
            "MOONCAKE_GPU_STAGING_RING_MB",
            "SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER",
            "SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE",
            "SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG",
        ):
            self.assertTrue(hasattr(envs, new_env))

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        extra_json = json.dumps(
            {
                "protocol": "tcp",
                "metadata_server": "http://10.0.0.1:8080/metadata",
                "ib_device": "mlx5_0",
                "tenant_id": "mm_tenant",
            }
        )
        parsed_ns = parser.parse_args(
            [
                "--model-path",
                "dummy",
                "--mm-global-cache-mooncake-master",
                "10.0.0.1:50051",
                "--mm-global-cache-dram-size",
                "16mb",
                "--mm-global-cache-backend-extra-config",
                extra_json,
            ]
        )
        self.assertEqual(
            (
                parsed_ns.mm_global_cache_mooncake_master,
                parsed_ns.mm_global_cache_dram_size,
                parsed_ns.mm_global_cache_backend_extra_config,
            ),
            ("10.0.0.1:50051", "16mb", extra_json),
        )

        # Early pipeline hook runs before dummy-model early return via ServerArgs(...).
        with _env(
            SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER="",
            SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE="",
            SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG="",
            SGLANG_HICACHE_MOONCAKE_CONFIG_PATH="",
            MOONCAKE_MASTER="",
            MOONCAKE_CLIENT="",
        ):
            os.environ.pop("SGLANG_HICACHE_MOONCAKE_CONFIG_PATH", None)
            os.environ.pop("MOONCAKE_MASTER", None)
            os.environ.pop("MOONCAKE_CLIENT", None)
            with self.assertRaisesRegex(ValueError, "mm-global-cache-mooncake-master"):
                sa = ServerArgs(
                    model_path="dummy",
                    enable_mm_global_cache=True,
                    mm_global_cache_backend="mooncake",
                )
                sa.resolve_once()

    def test_explicit_mm_config_isolates_from_kv_mooncake_without_deprecation_warning(
        self,
    ):
        with _env(
            MOONCAKE_MASTER="10.0.99.99:50051",
            MOONCAKE_PROTOCOL="tcp",
            MOONCAKE_TENANT_ID="kv_tenant",
            SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER="",
            SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE="",
            SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG="",
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                sa_hicache = ServerArgs(
                    model_path="dummy",
                    enable_mm_global_cache=True,
                    mm_global_cache_backend="mooncake",
                    mm_global_cache_mooncake_master="10.0.1.1:50051",
                    mm_global_cache_dram_size="16mb",
                    mm_global_cache_backend_extra_config='{"protocol": "tcp", "tenant_id": "mm_t"}',
                    enable_hierarchical_cache=True,
                    hicache_storage_backend="mooncake",
                )
                handle_mm_global_cache(sa_hicache)
                kw = resolve_mm_global_cache_store_kwargs(sa_hicache, gpu_id=0)
            dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
            self.assertEqual(dep, [])
            self.assertEqual(
                kw["storage_config"]["master_server_address"], "10.0.1.1:50051"
            )
            self.assertEqual(kw["storage_config"]["tenant_id"], "mm_t")

    def test_warned_legacy_fallback_file_precedence_and_setup_vs_setup_dummy(self):
        setup_calls = []
        dummy_calls = []

        class _RecordingStore:
            def setup(self, *args, **kwargs):
                setup_calls.append((args, kwargs))
                return 0

            def setup_dummy(self, *args, **kwargs):
                dummy_calls.append((args, kwargs))
                return 0

            def close(self):
                return 0

        legacy_sa = SimpleNamespace(
            encoder_only=True,
            language_only=False,
            enable_mm_global_cache=True,
            mm_global_cache_backend="mooncake",
            mm_global_cache_mooncake_master=None,
            mm_global_cache_dram_size=None,
            mm_global_cache_backend_extra_config=None,
            enable_hierarchical_cache=False,
            hicache_storage_backend=None,
            enable_unified_cache_external_linker=False,
            unified_cache_external_linker_backend=None,
            disaggregation_ib_device="mlx5_0",
            host="0.0.0.0",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            file_master_path = os.path.join(tmpdir, "mc_master.json")
            with open(file_master_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "master_server_address": "10.0.50.1:50051",
                        "protocol": "rdma",
                        "metadata_server": "P2PHANDSHAKE",
                        "global_segment_size": "1gb",
                    },
                    f,
                )
            file_client_path = os.path.join(tmpdir, "mc_client.json")
            with open(file_client_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "client_server_address": "127.0.0.1:50052",
                        "standalone_storage": True,
                        "local_buffer_size": 32 * MIB,
                    },
                    f,
                )

            # 1) SGLANG_HICACHE_MOONCAKE_CONFIG_PATH takes precedence over MOONCAKE_MASTER/CLIENT
            with (
                _env(
                    SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER="",
                    SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE="",
                    SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG="",
                    SGLANG_HICACHE_MOONCAKE_CONFIG_PATH=file_master_path,
                    MOONCAKE_MASTER="10.0.99.99:50051",
                    MOONCAKE_CLIENT="127.0.0.1:59999",
                ),
                patch.object(
                    MooncakeEmbeddingStore,
                    "_import_mooncake_store",
                    return_value=_RecordingStore,
                ),
                warnings.catch_warnings(record=True) as caught_file,
            ):
                warnings.simplefilter("always")
                kw_file = resolve_mm_global_cache_store_kwargs(legacy_sa, gpu_id=0)
                store_file = MooncakeEmbeddingStore(**kw_file)
                self.assertTrue(store_file.close())
            dep_file = [
                w for w in caught_file if issubclass(w.category, DeprecationWarning)
            ]
            self.assertEqual(len(dep_file), 1)
            self.assertIn(
                "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH", str(dep_file[0].message)
            )
            self.assertEqual(len(setup_calls), 1)
            self.assertEqual(len(dummy_calls), 0)
            self.assertEqual(setup_calls[0][0][6], "10.0.50.1:50051")
            self.assertEqual(setup_calls[0][0][5], "mlx5_0")

            # 2) Client/standalone config file uses setup_dummy(...)
            setup_calls.clear()
            dummy_calls.clear()
            with (
                _env(
                    SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER="",
                    SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE="",
                    SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG="",
                    SGLANG_HICACHE_MOONCAKE_CONFIG_PATH=file_client_path,
                ),
                patch.object(
                    MooncakeEmbeddingStore,
                    "_import_mooncake_store",
                    return_value=_RecordingStore,
                ),
                warnings.catch_warnings(record=True) as caught_dummy_file,
            ):
                warnings.simplefilter("always")
                os.environ.pop("MOONCAKE_MASTER", None)
                os.environ.pop("MOONCAKE_CLIENT", None)
                kw_cfile = resolve_mm_global_cache_store_kwargs(legacy_sa, gpu_id=0)
                store_cfile = MooncakeEmbeddingStore(**kw_cfile)
                self.assertTrue(store_cfile.close())
            self.assertEqual(
                len(
                    [
                        w
                        for w in caught_dummy_file
                        if issubclass(w.category, DeprecationWarning)
                    ]
                ),
                1,
            )
            self.assertEqual(len(setup_calls), 0)
            self.assertEqual(len(dummy_calls), 1)
            self.assertEqual(dummy_calls[0][0][2], "127.0.0.1:50052")

            # 3) MOONCAKE_CLIENT env uses setup_dummy(...) when config file is unset
            setup_calls.clear()
            dummy_calls.clear()
            with (
                _env(
                    SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER="",
                    SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE="",
                    SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG="",
                    MOONCAKE_CLIENT="127.0.0.1:50053",
                    MOONCAKE_STANDALONE_STORAGE="1",
                ),
                patch.object(
                    MooncakeEmbeddingStore,
                    "_import_mooncake_store",
                    return_value=_RecordingStore,
                ),
                warnings.catch_warnings(record=True) as caught_env_client,
            ):
                warnings.simplefilter("always")
                os.environ.pop("SGLANG_HICACHE_MOONCAKE_CONFIG_PATH", None)
                os.environ.pop("MOONCAKE_MASTER", None)
                kw_cenv = resolve_mm_global_cache_store_kwargs(legacy_sa, gpu_id=0)
                store_cenv = MooncakeEmbeddingStore(**kw_cenv)
                self.assertTrue(store_cenv.close())
            dep_cenv = [
                w
                for w in caught_env_client
                if issubclass(w.category, DeprecationWarning)
            ]
            self.assertEqual(len(dep_cenv), 1)
            self.assertIn("MOONCAKE_CLIENT", str(dep_cenv[0].message))
            self.assertEqual(len(setup_calls), 0)
            self.assertEqual(len(dummy_calls), 1)
            self.assertEqual(dummy_calls[0][0][2], "127.0.0.1:50053")

    def test_kv_conflict_dram_donor_strict_master_and_invalid_explicit_configs(self):
        with _env(
            SGLANG_MM_GLOBAL_CACHE_MOONCAKE_MASTER="",
            SGLANG_MM_GLOBAL_CACHE_DRAM_SIZE="",
            SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG="",
            MOONCAKE_MASTER="10.0.9.9:50051",
        ):
            os.environ.pop("SGLANG_HICACHE_MOONCAKE_CONFIG_PATH", None)

            # 1) Conflicting KV Mooncake consumer (HiCache or external linker) WITHOUT explicit MM master raises ValueError on every role.
            for kv_kwargs in (
                dict(
                    enable_hierarchical_cache=True,
                    hicache_storage_backend="mooncake",
                ),
                dict(
                    enable_unified_cache_external_linker=True,
                    unified_cache_external_linker_backend="mooncake",
                ),
            ):
                for role_kwargs in (
                    dict(encoder_only=False, language_only=False),
                    dict(encoder_only=True, language_only=False),
                    dict(encoder_only=False, language_only=True),
                ):
                    with self.subTest(kv=kv_kwargs, role=role_kwargs):
                        sa = ServerArgs(
                            model_path="dummy",
                            enable_mm_global_cache=True,
                            mm_global_cache_backend="mooncake",
                            **kv_kwargs,
                            **role_kwargs,
                        )
                        with self.assertRaisesRegex(
                            ValueError, "mm-global-cache-mooncake-master"
                        ):
                            handle_mm_global_cache(sa)

            # 2) Nonzero DRAM donor size WITHOUT explicit MM master raises ValueError on EVERY role (even with MOONCAKE_MASTER set).
            for role_kwargs in (
                dict(encoder_only=False, language_only=False),
                dict(encoder_only=True, language_only=False),
                dict(encoder_only=False, language_only=True),
            ):
                with self.subTest(donor_role=role_kwargs):
                    sa_donor = ServerArgs(
                        model_path="dummy",
                        mm_global_cache_dram_size="16mb",
                        **role_kwargs,
                    )
                    with self.assertRaisesRegex(
                        ValueError, "mm-global-cache-mooncake-master"
                    ):
                        handle_mm_global_cache(sa_donor)
                    with self.assertRaisesRegex(
                        ValueError, "mm-global-cache-mooncake-master"
                    ):
                        resolve_mm_dram_donor_config(
                            sa_donor, effective_mem_bytes=400 * GIB
                        )

            # 3) Explicit extra_config combined with legacy fallback (no explicit MM master) raises ValueError when enable_mm_global_cache=True,
            #    while consumer --language-only with enable_mm_global_cache=False accepts extra_config for reader ib_device/protocol.
            for lang_only in (False, True):
                sa_extra_conflict = ServerArgs(
                    model_path="dummy",
                    enable_mm_global_cache=True,
                    mm_global_cache_backend="mooncake",
                    mm_global_cache_backend_extra_config='{"protocol": "tcp"}',
                    language_only=lang_only,
                )
                with self.assertRaisesRegex(
                    ValueError, "mm-global-cache-mooncake-master"
                ):
                    handle_mm_global_cache(sa_extra_conflict)

            sa_consumer_reader = ServerArgs(
                model_path="dummy",
                language_only=True,
                enable_mm_global_cache=False,
                mm_global_cache_backend_extra_config='{"protocol": "rdma", "ib_device": "mlx5_0"}',
            )
            handle_mm_global_cache(sa_consumer_reader)

            # 3b) Explicit MM master with 0 mounted capacity (no HBM mount & no DRAM donor) fails fast at validation.
            with self.assertRaisesRegex(ValueError, "0 mounted segment capacity"):
                handle_mm_global_cache(
                    ServerArgs(
                        model_path="dummy",
                        encoder_only=True,
                        enable_mm_global_cache=True,
                        mm_global_cache_backend="mooncake",
                        mm_global_cache_mooncake_master="10.0.0.1:50051",
                    )
                )

            # 4) Invalid extra_config JSON / @file / unknown keys / bad protocol / bad dram_size rejected; null values ignored.
            self.assertEqual(
                parse_mm_global_cache_extra_config(
                    '{"protocol": "RDMA", "device_name": "mlx5_0", "ib_device": "mlx5_0", "tenant_id": null}'
                ),
                {"protocol": "rdma", "ib_device": "mlx5_0"},
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                cfg_file = os.path.join(tmpdir, "mm_extra.json")
                with open(cfg_file, "w", encoding="utf-8") as f:
                    json.dump({"protocol": "tcp", "tenant_id": "t1"}, f)
                self.assertEqual(
                    parse_mm_global_cache_extra_config(f"@{cfg_file}"),
                    {"protocol": "tcp", "tenant_id": "t1"},
                )
            for bad_raw in (
                '{"unknown_key": "x"}',
                '{"protocol": "udp"}',
                '{"protocol": 123}',
                '{"metadata_server": 42}',
                '{"ib_device": ["mlx5_0"]}',
                '{"ib_device": "mlx5_0", "device_name": "mlx5_1"}',
                "{not-json",
                "@",
                "@/nonexistent/mm_extra_config.json",
            ):
                with self.assertRaises(ValueError):
                    parse_mm_global_cache_extra_config(bad_raw)

            for bad_dram in ("50%", "0%", "0.25", "-4gb"):
                with self.assertRaises(ValueError):
                    handle_mm_global_cache(
                        ServerArgs(
                            model_path="dummy",
                            mm_global_cache_mooncake_master="10.0.0.1:50051",
                            mm_global_cache_dram_size=bad_dram,
                        )
                    )

            # 5) Context-free MooncakeEmbeddingStore._load_config(None) remains strict and names SGLANG_HICACHE_MOONCAKE_CONFIG_PATH.
            with self.assertRaisesRegex(
                ValueError, "SGLANG_HICACHE_MOONCAKE_CONFIG_PATH"
            ):
                _HarnessMooncakeEmbeddingStore()._load_config(None)


class TestStagingRingAndMooncakeAntiUafFaultInjection(unittest.TestCase):
    def test_staging_ring_interval_allocator_no_hol_subbatch_and_clean_teardown(self):
        ev, regs, blobs = [], [], {}
        gate, first = threading.Event(), threading.Event()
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
            _replicate_config=SimpleNamespace(
                replica_num=1, preferred_segment="10.0.0.2"
            ),
        )
        rh: list[EncoderGpuStagingRing] = []

        def _put(ks, ps, szs, _rcfg=None):
            if "emb_kb1" in ks:
                first.set()
                gate.wait(timeout=3.0)
            for k, p, s in zip(ks, ps, szs):
                blobs[k] = ctypes.string_at(p, s)
            return [0] * len(ks)

        mc.store = SimpleNamespace(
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

        # (a) 75% drain -> 80%+ alloc coalesces without wrap-around false rejection.
        t75 = torch.ones((96, 16), dtype=torch.bfloat16)  # 3072 B
        t80 = (torch.arange(104 * 16, dtype=torch.float32).reshape(104, 16) + 1.0).to(
            torch.bfloat16
        )  # 3328 B
        s75 = ring.stage_and_prepare_put(["k75"], [t75])
        self.assertTrue(ring.finish_staged_put(s75))
        self.assertEqual(ring._free_intervals, [(0, 4096)])
        s80 = ring.stage_and_prepare_put(["k80"], [t80])
        self.assertTrue(ring.finish_staged_put(s80))
        self.assertEqual(ring._free_intervals, [(0, 4096)])

        # (b) Out-of-order no-HOL release + backpressure wait when full.
        t_half = (
            torch.arange(64 * 16, dtype=torch.float32)
            .reshape(64, 16)
            .to(torch.bfloat16)
        )  # 2048 B
        t_b2 = (t_half + 3.0).to(torch.bfloat16)
        t_b3 = (t_half + 7.0).to(torch.bfloat16)
        t_b4 = (t_half + 11.0).to(torch.bfloat16)
        sb1 = ring.stage_and_prepare_put(["kb1"], [t_half])
        sb2 = ring.stage_and_prepare_put(["kb2"], [t_b2])
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(ring.finish_staged_put, sb1)
            self.assertTrue(first.wait(timeout=2.0))
            self.assertTrue(ex.submit(ring.finish_staged_put, sb2).result(timeout=2.0))
            sb3 = ring.stage_and_prepare_put(["kb3"], [t_b3])
            self.assertEqual(ring.stats["backpressure_waits"], 0)
            box, done = [], threading.Event()
            th = threading.Thread(
                target=lambda: (
                    box.append(ring.stage_and_prepare_put(["kb4"], [t_b4])),
                    done.set(),
                )
            )
            th.start()
            for _ in range(40):
                if ring.stats["backpressure_waits"] >= 1:
                    break
                time.sleep(0.01)
            self.assertTrue(ring.stats["backpressure_waits"] >= 1 and not done.is_set())
            gate.set()
            self.assertTrue(f1.result(timeout=2.0))
            th.join(timeout=2.0)
            self.assertTrue(done.is_set())
            self.assertTrue(ring.finish_staged_put(sb3))
            self.assertTrue(ring.finish_staged_put(box[0]))
        self.assertEqual(ring._free_intervals, [(0, 4096)])

        # (c) Multi-image auto-sub-batching + single-image > capacity ValueError.
        s_multi = ring.stage_and_prepare_put(
            ["km1", "km2", "km3"], [t_half, t_b2, t_b3]
        )
        self.assertTrue(ring.finish_staged_put(s_multi))
        self.assertEqual(ring._free_intervals, [(0, 4096)])
        self.assertGreaterEqual(ring.stats["sub_batches"], 2)
        for k, exp in (
            ("k80", t80),
            ("kb1", t_half),
            ("kb2", t_b2),
            ("kb3", t_b3),
            ("kb4", t_b4),
            ("km1", t_half),
            ("km2", t_b2),
            ("km3", t_b3),
        ):
            self.assertEqual(
                blobs[f"emb_{k}"],
                ctypes.string_at(exp.contiguous().data_ptr(), exp.numel() * 2),
            )
        with self.assertRaisesRegex(ValueError, "exceeds"):
            ring.stage_and_prepare_put(
                ["huge"], [torch.ones((140, 16), dtype=torch.bfloat16)]
            )

        self.assertEqual(len(regs), 1)
        self.assertTrue(ring.close())
        self.assertTrue(mc.close())
        self.assertEqual(ev, ["unreg", "unm:seg-1,seg-0", "close"])
        self.assertIsNone(ring.ring_tensor)
        self.assertIsNone(mc._hbm_segment_tensor)

    def test_staging_ring_fault_injection_blocked_put_event_sync_and_failed_unregister(
        self,
    ):
        # 1) Constructor rollback when register_buffer raises
        class _FailRegStore:
            def register_buffer(self, _t):
                raise RuntimeError("register_buffer failed")

        with self.assertRaisesRegex(RuntimeError, "register_buffer failed"):
            EncoderGpuStagingRing(_FailRegStore(), device="cpu", ring_size_bytes=1024)

        # 2) Blocked active PUT during close() retains ring_tensor & registration until unblocked
        put_started = threading.Event()
        unblock_put = threading.Event()
        unreg_calls = []

        class _BlockingPutStore:
            def register_buffer(self, _t):
                return None

            def unregister_buffer(self, t):
                unreg_calls.append(t.data_ptr())
                return True

            def batch_put(self, keys, _ptrs, _sizes, *, skip_exist_check=True):
                put_started.set()
                unblock_put.wait(timeout=5.0)
                return [True] * len(keys)

        ring = EncoderGpuStagingRing(
            _BlockingPutStore(), torch.float16, device="cpu", ring_size_bytes=1024
        )
        staged = ring.stage_and_prepare_put(
            ["k_inflight"], [torch.ones((8, 8), dtype=torch.float16)]
        )
        worker = threading.Thread(target=ring.finish_staged_put, args=(staged,))
        worker.start()
        try:
            self.assertTrue(put_started.wait(timeout=2.0))
            self.assertFalse(ring.close(timeout=0.05))
            self.assertIsNotNone(ring.ring_tensor)
            self.assertTrue(ring._registered)
            self.assertEqual(unreg_calls, [])
            self.assertIn(ring.ring_tensor, _RETAINED_STAGING_RING_TENSORS)
        finally:
            retained_t = ring.ring_tensor
            unblock_put.set()
            worker.join(timeout=2.0)

        self.assertTrue(ring.close(timeout=1.0))
        self.assertIsNone(ring.ring_tensor)
        self.assertFalse(ring._registered)
        self.assertEqual(len(unreg_calls), 1)
        while retained_t in _RETAINED_STAGING_RING_TENSORS:
            _RETAINED_STAGING_RING_TENSORS.remove(retained_t)

        # 3) Pending CUDA event sync failure retains ring_tensor without unregistering
        unreg_ev_calls = []
        ring_ev = EncoderGpuStagingRing(
            SimpleNamespace(
                register_buffer=lambda _t: None,
                unregister_buffer=lambda _t: unreg_ev_calls.append(1) or True,
            ),
            device="cpu",
            ring_size_bytes=1024,
        )

        class _BadCudaEvent:
            def synchronize(self):
                raise RuntimeError("cuda sync err")

        bad_ev = _BadCudaEvent()
        ring_ev._pending_events.add(bad_ev)
        retained_ev_t = ring_ev.ring_tensor
        try:
            self.assertFalse(ring_ev.close(timeout=0.1))
            self.assertIsNotNone(ring_ev.ring_tensor)
            self.assertTrue(ring_ev._registered)
            self.assertEqual(unreg_ev_calls, [])
        finally:
            while retained_ev_t in _RETAINED_STAGING_RING_TENSORS:
                _RETAINED_STAGING_RING_TENSORS.remove(retained_ev_t)
            ring_ev._pending_events.clear()
            self.assertTrue(ring_ev.close(timeout=0.1))

        # 4) Failed unregister_buffer (False, non-zero int, exception) retains ring_tensor & _registered
        for mode in ("false", "nonzero", "raise"):
            with self.subTest(ring_unreg_fail=mode):

                def _bad_unreg(_t, m=mode):
                    if m == "false":
                        return False
                    if m == "nonzero":
                        return -5
                    raise RuntimeError("deregister failed")

                r_fail = EncoderGpuStagingRing(
                    SimpleNamespace(
                        register_buffer=lambda _t: None,
                        unregister_buffer=_bad_unreg,
                    ),
                    device="cpu",
                    ring_size_bytes=1024,
                )
                t_ref = r_fail.ring_tensor
                try:
                    self.assertFalse(r_fail.close(timeout=0.1))
                    self.assertIsNotNone(r_fail.ring_tensor)
                    self.assertTrue(r_fail._registered)
                    self.assertIn(t_ref, _RETAINED_STAGING_RING_TENSORS)
                finally:
                    while t_ref in _RETAINED_STAGING_RING_TENSORS:
                        _RETAINED_STAGING_RING_TENSORS.remove(t_ref)

    def test_vram_segment_and_embedding_store_anti_uaf_fault_injection(self):
        # 1) Partial chunked mount failure where rollback unmount ALSO fails raises VramSegmentMountError
        #    and MooncakeEmbeddingStore.mount_gpu_segment retains _hbm_segment_tensor & chunks!
        mount_idx = 0

        def _partial_mount_fail(ptr, _sz, _proto, _loc):
            nonlocal mount_idx
            mount_idx += 1
            if mount_idx == 1:
                return {"ret": 0, "segment_ids": [f"seg-ok-{ptr:#x}"]}
            return {"ret": -12, "segment_ids": []}

        pinned_raw = SimpleNamespace(
            mount_segment=_partial_mount_fail,
            unmount_segment=lambda _sids: -16,
            close=lambda: 0,
        )
        mc_partial = _HarnessMooncakeEmbeddingStore(
            store=pinned_raw,
            config=SimpleNamespace(
                protocol="rdma",
                enable_ssd_offload=False,
                standalone_storage=False,
                global_segment_size=0,
            ),
        )
        with (
            _env(MC_STORE_MEMCPY="0", MOONCAKE_ENABLE_SSD_OFFLOAD="0"),
            patch(
                "sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store._normalize_cuda_device",
                return_value=torch.device("cpu"),
            ),
            patch(
                "sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store.resolve_gpu_segment_bytes",
                return_value=32 * MIB,
            ),
            patch.object(
                torch.cuda,
                "current_stream",
                return_value=SimpleNamespace(synchronize=lambda: None),
            ),
        ):
            with self.assertRaises(VramSegmentMountError) as cm:
                mc_partial.mount_gpu_segment("cuda:0", "32mb", chunk_bytes=16 * MIB)
        self.assertEqual(len(cm.exception.retained_chunks), 1)
        self.assertIsNotNone(mc_partial._hbm_segment_tensor)
        self.assertEqual(mc_partial.mounted_gpu_segment_bytes, 16 * MIB)
        self.assertIn(mc_partial._hbm_segment_tensor, _RETAINED_VRAM_SEGMENT_TENSORS)

        # Failed unmount_gpu_segment / close() also retains _hbm_segment_tensor & chunks
        self.assertFalse(mc_partial.unmount_gpu_segment())
        self.assertFalse(mc_partial.close())
        self.assertIsNotNone(mc_partial._hbm_segment_tensor)
        self.assertEqual(len(mc_partial._hbm_mounted_chunks), 1)
        self.assertIsNotNone(mc_partial.store)

        # Once unmount_segment succeeds, close() succeeds and releases _hbm_segment_tensor
        retained_vram = mc_partial._hbm_segment_tensor
        pinned_raw.unmount_segment = lambda _sids: 0
        self.assertTrue(mc_partial.close())
        self.assertIsNone(mc_partial._hbm_segment_tensor)
        self.assertEqual(mc_partial._hbm_mounted_chunks, [])
        self.assertIsNone(mc_partial.store)
        while retained_vram in _RETAINED_VRAM_SEGMENT_TENSORS:
            _RETAINED_VRAM_SEGMENT_TENSORS.remove(retained_vram)

        # 2) Failed unregister_buffer in MooncakeBaseStore / MooncakeEmbeddingStore retains registration tracking
        unreg_rc = -1
        mc_unreg = _HarnessMooncakeEmbeddingStore(
            store=SimpleNamespace(
                register_buffer=lambda _p, _s: 0,
                unregister_buffer=lambda _p: unreg_rc,
                close=lambda: 0,
            ),
            config=SimpleNamespace(
                protocol="rdma",
                enable_ssd_offload=False,
                standalone_storage=False,
                global_segment_size=0,
            ),
        )
        host_buf = torch.ones((16,), dtype=torch.float32)
        mc_unreg.register_buffer(host_buf)
        self.assertFalse(mc_unreg.unregister_buffer(host_buf))
        self.assertIn(host_buf.data_ptr(), mc_unreg._registered_buffer_ptrs)
        self.assertIn(host_buf.data_ptr(), mc_unreg._buffer_sizes)
        self.assertFalse(mc_unreg.close())
        self.assertIsNotNone(mc_unreg.store)

        unreg_rc = 0
        self.assertTrue(mc_unreg.close())
        self.assertEqual(mc_unreg._registered_buffer_ptrs, set())
        self.assertIsNone(mc_unreg.store)

        # 3) Blocked active batch_get / batch_put during MooncakeEmbeddingStore.close()
        #    returns False without unmounting segments, unregistering buffers, or closing store!
        io_in_flight = threading.Event()
        release_io = threading.Event()
        teardown_events = []

        def _blocking_get_into(ks, _ps, _szs):
            io_in_flight.set()
            release_io.wait(timeout=5.0)
            return [16] * len(ks)

        mc_io = _HarnessMooncakeEmbeddingStore(
            _hbm_segment_tensor=torch.ones((64,), dtype=torch.uint8),
            _hbm_mounted_chunks=[
                MountedVramSegment(
                    ptr=0x70000000, size=16 * MIB, segment_ids=("seg-io",)
                )
            ],
            _hbm_mounted_bytes=16 * MIB,
            store=SimpleNamespace(
                register_buffer=lambda _p, _s: 0,
                unregister_buffer=lambda _p: teardown_events.append("unreg") or 0,
                unmount_segment=lambda _sids: teardown_events.append("unmount") or 0,
                batch_get_into=_blocking_get_into,
                close=lambda: teardown_events.append("close") or 0,
            ),
            config=SimpleNamespace(
                protocol="rdma",
                enable_ssd_offload=False,
                standalone_storage=False,
                global_segment_size=0,
            ),
        )
        reg_t = torch.ones((8,), dtype=torch.float32)
        mc_io.register_buffer(reg_t)
        io_res = []
        io_th = threading.Thread(
            target=lambda: io_res.append(
                mc_io.batch_get(["k_io"], [reg_t.data_ptr()], [32])
            )
        )
        io_th.start()
        try:
            self.assertTrue(io_in_flight.wait(timeout=2.0))
            self.assertFalse(mc_io.close(timeout=0.05))
            self.assertEqual(teardown_events, [])
            self.assertIsNotNone(mc_io._hbm_segment_tensor)
            self.assertIsNotNone(mc_io.store)
            self.assertIn(reg_t.data_ptr(), mc_io._registered_buffer_ptrs)
        finally:
            vram_ref = mc_io._hbm_segment_tensor
            release_io.set()
            io_th.join(timeout=2.0)

        self.assertEqual(io_res, [[True]])
        self.assertTrue(mc_io.close(timeout=1.0))
        self.assertEqual(teardown_events, ["unmount", "unreg", "close"])
        self.assertIsNone(mc_io._hbm_segment_tensor)
        self.assertIsNone(mc_io.store)
        while vram_ref in _RETAINED_VRAM_SEGMENT_TENSORS:
            _RETAINED_VRAM_SEGMENT_TENSORS.remove(vram_ref)


if __name__ == "__main__":
    unittest.main()
