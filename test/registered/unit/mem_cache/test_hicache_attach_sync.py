"""HiCache storage attach must fail uniformly across ranks.

A rank-local attach failure used to make only that rank return while its
healthy peers blocked inside _create_sync_groups() ->
create_custom_parallel_group() -> all_gather_object (sglang#53849): a rank
whose file backend could not be created, or whose scheduler was not idle,
returned failure while the other ranks hung until the gloo timeout (or
longer, with a live peer that keeps serving). Attach now agrees across all
ranks before anyone enters the sync-group creation, so every rank fails fast
together and a failed attach leaves the controller reusable.
"""

import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.managers.io_struct import AttachHiCacheStorageReqInput
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

# A rank blocked in a collective must fail the test instead of blocking CI.
WATCHDOG_S = 120
JOIN_TIMEOUT_S = 90


def _controller(rank: int) -> HiCacheController:
    """A controller with real sync-group creation and real backend creation.

    Only the process-global lookups are stubbed: the native hash extension
    cannot build in a CPU-only test env, and the runtime config namespaces
    are not published outside a server. The failure under test (backend
    creation) and the collective under test (_create_sync_groups) are real.
    """
    host_pool = SimpleNamespace(
        layout="layer_first",
        storage_format_tag=None,
        size=1024,
        logical_size=1024,
    )
    device_pool = SimpleNamespace(layer_router=None, dtype=torch.float16)
    cc = HiCacheController.__new__(HiCacheController)
    cc.mem_pool_host = cc.storage_host_pool = host_pool
    cc.mem_pool_device = device_pool
    cc.page_size = 64
    cc.enable_storage = False
    cc.storage_backend = None
    cc.storage_backend_type = None
    cc.enable_storage_metrics = False
    cc.host_memory_mode = "cache"
    cc.storage_stop_event = threading.Event()
    cc.prefetch_thread = None
    cc.prefetch_io_aux_thread = None
    cc.prefetch_sync_thread = None
    cc.backup_thread = None
    cc._storage_worker_failures = {}
    cc.prefetch_hits_sync_groups = []
    cc.prefetch_completion_sync_groups = []
    # pp_size=2, tp_size=1: the sync groups come from the PP group alone,
    # exactly like the issue's 2-rank reproduction.
    cc.tp_group = None
    cc.attn_cp_group = None
    cc.attn_tp_group = None
    cc.pp_group = dist.group.WORLD
    return cc


def _attach_patches(rank: int):
    """Stub the process globals attach reads, per rank."""
    from sglang.srt.managers import cache_controller as cc_mod

    return (
        mock.patch.object(cc_mod, "ensure_native_hash", lambda: None),
        mock.patch.object(
            cc_mod,
            "get_memory",
            return_value=SimpleNamespace(hicache_storage_key_scheme="rank-suffix"),
        ),
        mock.patch.object(
            cc_mod,
            "get_parallel",
            return_value=SimpleNamespace(
                tp_rank=rank,
                tp_size=1,
                pp_rank=rank,
                pp_size=2,
                attn_cp_rank=0,
                attn_cp_size=1,
                attn_dcp_size=1,
                attn_dcp_rank=0,
                attn_tp_rank=0,
                attn_tp_size=1,
            ),
        ),
        mock.patch.object(cc_mod, "is_dp_attention_enabled", return_value=False),
    )


def _attach_failed_backend_body(rank: int, tmpdir: str, result: dict) -> None:
    """Rank 1's file backend cannot be created (its storage path is an
    existing regular file); rank 0 must fail fast with the peer failure,
    not block in _create_sync_groups(). A retry with valid paths must then
    attach on both ranks, proving the rollback left a reusable controller."""
    cc = _controller(rank)
    bad_path = os.path.join(tmpdir, "rank1_file")
    if rank == 1:
        with open(bad_path, "w") as f:
            f.write("not a directory")
    good_path = os.path.join(tmpdir, f"rank{rank}_store")
    # Rank 0 attaches from its own valid path (so its local init succeeds
    # and only the agreement can fail it); rank 1 hits the filesystem error.
    first_path = good_path if rank == 0 else bad_path
    patches = _attach_patches(rank)
    with patches[0], patches[1], patches[2], patches[3]:
        extra = {"file_storage_path": first_path, "enable_metadata_cache": True}
        try:
            cc.attach_storage_backend(
                "file",
                model_name="test-model",
                storage_backend_extra_config=extra,
            )
            result[f"backend-{rank}"] = "attached-ok"
        except Exception as e:
            result[f"backend-{rank}"] = f"raised {type(e).__name__}: {e}"
        # The failed attach must leave the controller reusable.
        result[f"rollback-{rank}"] = (
            cc.enable_storage,
            cc.storage_backend is None,
            cc.prefetch_hits_sync_groups == [],
            cc.prefetch_completion_sync_groups == [],
        )
        # Retry with a valid path on every rank: the agreement succeeds and
        # the attach completes through sync-group creation and thread start.
        extra = {"file_storage_path": good_path, "enable_metadata_cache": True}
        try:
            cc.attach_storage_backend(
                "file",
                model_name="test-model",
                storage_backend_extra_config=extra,
            )
            result[f"retry-{rank}"] = (
                cc.enable_storage is True
                and cc.storage_backend is not None
                and len(cc.prefetch_hits_sync_groups) == 1
            )
            cc.detach_storage_backend()
            result[f"detach-{rank}"] = (
                cc.enable_storage is False and cc.storage_backend is None
            )
        except Exception as e:
            result[f"retry-{rank}"] = f"raised {type(e).__name__}: {e}"
    # Stay alive until the peer also returns: a real scheduler peer keeps
    # serving after a failed attach, so a rank blocked in _create_sync_groups
    # stays blocked instead of erroring out on peer disconnect.
    dist.barrier()


def _attach_non_idle_body(rank: int, result: dict) -> None:
    """Rank 1 is not idle; rank 0 must reject the attach without calling
    into the tree cache at all."""
    from sglang.srt.managers import scheduler as sched_mod
    from sglang.srt.managers.scheduler import Scheduler

    sched = Scheduler.__new__(Scheduler)
    sched.enable_hierarchical_cache = True
    sched.is_fully_idle = lambda: rank == 0
    sched.waiting_queue = [] if rank == 0 else ["queued-req-1"]
    sched.running_batch = SimpleNamespace(reqs=[])
    sched.tree_cache = mock.Mock()
    sched.tree_cache.attach_storage_backend.return_value = (True, "attached")
    req = AttachHiCacheStorageReqInput(hicache_storage_backend="file")
    with (
        mock.patch.object(
            sched_mod,
            "get_serving",
            return_value=SimpleNamespace(served_model_name="test-model"),
        ),
        mock.patch.object(sched_mod, "get_context"),
    ):
        out = sched.attach_hicache_storage_wrapped(req)
    result[f"idle-{rank}"] = (
        out.success,
        sched.tree_cache.attach_storage_backend.called,
    )
    dist.barrier()


def _rank_main(rank: int, rendezvous: str, tmpdir: str, result: dict) -> None:
    watchdog = threading.Timer(WATCHDOG_S, lambda: os._exit(86))
    watchdog.daemon = True
    watchdog.start()
    from datetime import timedelta

    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        _attach_failed_backend_body(rank, tmpdir, result)
        dist.barrier()
        _attach_non_idle_body(rank, result)
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestHiCacheAttachSync(unittest.TestCase):
    def test_failed_attach_fails_every_rank_without_hanging(self):
        """sglang#53849: a rank-local attach failure must fail the attach on
        every rank at once. Before the fix, rank 0 blocked inside
        _create_sync_groups() until the gloo timeout while rank 1 had already
        returned, so this test timed out instead of completing."""
        ctx = mp.get_context("spawn")
        with ctx.Manager() as manager:
            result = manager.dict()
            with tempfile.TemporaryDirectory(
                prefix="hicache-attach-sync-test-"
            ) as tmpdir:
                procs = [
                    ctx.Process(
                        target=_rank_main,
                        args=(rank, f"{tmpdir}/store", tmpdir, result),
                    )
                    for rank in range(2)
                ]
                for proc in procs:
                    proc.start()
                for proc in procs:
                    proc.join(timeout=JOIN_TIMEOUT_S)
                alive = [proc for proc in procs if proc.is_alive()]
                for proc in alive:
                    proc.terminate()
                for proc in procs:
                    proc.join(timeout=5)
                self.assertEqual(
                    alive,
                    [],
                    f"a rank was still blocked in a collective after {JOIN_TIMEOUT_S}s",
                )
                self.assertTrue(
                    all(proc.exitcode == 0 for proc in procs),
                    [(proc.pid, proc.exitcode) for proc in procs],
                )
            outcomes = dict(result)
        # Rank 1 fails with its own filesystem error; rank 0 fails with the
        # agreed peer failure, not a gloo transport error from a collective
        # its peer never entered.
        self.assertTrue(
            outcomes["backend-1"].startswith("raised NotADirectoryError"),
            outcomes,
        )
        self.assertTrue(
            outcomes["backend-0"].startswith(
                "raised RuntimeError: Cannot attach HiCache storage backend: "
                "peer rank(s) failed local initialization: NotADirectoryError"
            ),
            outcomes,
        )
        # The failed attach rolled both controllers back to a reusable state,
        # and the retry attached (then detached) cleanly on both ranks.
        for rank in range(2):
            self.assertEqual(
                outcomes[f"rollback-{rank}"], (False, True, True, True), outcomes
            )
            self.assertTrue(outcomes[f"retry-{rank}"], outcomes)
            self.assertTrue(outcomes[f"detach-{rank}"], outcomes)
        # The non-idle case: both ranks reject, and neither rank entered the
        # tree cache attach (on the old code rank 0 returned success=True).
        for rank in range(2):
            success, attach_called = outcomes[f"idle-{rank}"]
            self.assertFalse(success, outcomes)
            self.assertFalse(attach_called, outcomes)


if __name__ == "__main__":
    unittest.main()
