"""Unit tests for which TLX decode paths of ROCm Muse Spark ``tlx_decode_moe.prepare`` enables, on eight gloo ranks:
the ranks agree before any of them gathers experts or builds a workspace -- no GPU, no model, no kernel."""

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

import importlib.util
import multiprocessing as mp
import socket
import time
import traceback
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.test_utils import CustomTestCase, run_in_child

WORLD = 8
ALIGNED = list(range(WORLD))
# Runtime flags (collectives, tpmoe_mxfp4, fbtriton) of the TLX builds.
UTLX_POST6 = (False, False, False)
UTLX_POST8 = (True, False, False)
FBTRITON = (True, True, True)


class _Gathered(Exception):
    pass


def _layer(gated):
    return SimpleNamespace(
        mlp=SimpleNamespace(experts=None, expert_hidden_size=4096),
        self_attn=SimpleNamespace(
            o_proj=SimpleNamespace(weight=torch.empty(8192, 1024, dtype=torch.bfloat16))
        ),
        _fused_attn_boundary=SimpleNamespace(_use_residual_gate=gated),
    )


def _worker(rank, port, ep_ranks, runtime, paths, gated, results, dp_rows):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=WORLD,
    )
    try:
        from sglang.srt.rocm_muse_spark import tlx_decode_moe as m

        group = dist.group.WORLD
        par = SimpleNamespace(
            tp_group=SimpleNamespace(device_group=group, cpu_group=group),
            moe_ep_size=WORLD,
            moe_ep_rank=ep_ranks[rank],
            attn_tp_size=1 if dp_rows else WORLD,
        )
        model = SimpleNamespace(
            config=SimpleNamespace(hidden_size=8192),
            model=SimpleNamespace(layers=[_layer(gated) for _ in range(2)]),
        )
        events = []

        def gather(*args):
            events.append("gather")
            raise _Gathered

        def workspace(name):
            return lambda *args, **kwargs: events.append(name) or name

        tp_moe, route, all_reduce = paths
        m._workspaces.clear()
        with (
            mock.patch("sglang.srt.runtime_context.get_parallel", return_value=par),
            mock.patch.multiple(
                m,
                TP_MOE=tp_moe,
                ATTN_BOUNDARY_ROUTE=route,
                ALL_REDUCE_BOUNDARY=all_reduce,
                ENABLED=True,
                _runtime_flags=mock.Mock(return_value=runtime),
                _layer_ok=mock.Mock(return_value=True),
                _gather_tp_experts=gather,
                _route_operands=mock.Mock(
                    side_effect=lambda moe: events.append("route")
                ),
            ),
            mock.patch(
                "sglang.kernels.ops.communication.tlx.all_reduce_workspace",
                workspace("all_reduce_ws"),
            ),
            mock.patch(
                "sglang.kernels.ops.communication.tlx.mm_all_reduce_norm_residual_norm_workspace",
                workspace("route_ws"),
            ),
            mock.patch("torch.cuda.memory_allocated", return_value=0),
            mock.patch("torch.cuda.synchronize"),
        ):
            try:
                m.prepare(model)
            except _Gathered:
                pass
            if dp_rows:
                from sglang.srt.model_executor.forward_mode import ForwardMode

                rows = dp_rows[rank]
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE if rows else ForwardMode.IDLE
                )
                layer = model.model.layers[0]
                layer._fused_attn_boundary.tlx_boundary_supported = lambda: True
                if m.all_reduce_boundary_applies(layer, rows, batch, sp=None):
                    raise AssertionError(
                        f"DP rank {rank} would reduce {rows} independent rows"
                    )
        results.put((rank, events))
    except Exception:
        results.put((rank, traceback.format_exc()))
    finally:
        dist.destroy_process_group()


def _open_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _prepare(ep_ranks, runtime, paths, gated=False, dp_rows=None):
    """Every rank's events of ``prepare`` (in order), which must be the same on every rank."""
    import sglang.srt.rocm_muse_spark.tlx_decode_moe  # noqa: F401

    ctx = mp.get_context("fork")
    results = ctx.Queue()
    port = _open_port()
    procs = [
        ctx.Process(
            target=run_in_child,
            args=(_worker, r, port, ep_ranks, runtime, paths, gated, results, dp_rows),
        )
        for r in range(WORLD)
    ]
    for p in procs:
        p.start()
    try:
        got = dict(results.get(timeout=120) for _ in range(WORLD))
    finally:
        deadline = time.monotonic() + 60
        for p in procs:
            p.join(timeout=max(0.0, deadline - time.monotonic()))
            if p.is_alive():
                p.kill()
    for rank, events in got.items():
        assert isinstance(events, list), f"rank {rank}:\n{events}"
    assert all(events == got[0] for events in got.values()), got
    return got[0]


class TestTlxDecodeMoePrepare(CustomTestCase):
    def test_attention_dp_keeps_decodes_local(self):
        """Each DP rank owns different requests and an idle rank skips attention entirely."""
        events = _prepare(
            ALIGNED, FBTRITON, (False, False, True), dp_rows=(1, 2, 3, 4, 5, 6, 8, 0)
        )
        self.assertEqual(events, [])

    def test_reordered_ep_ranks_skip_on_every_rank(self):
        ep_ranks = [0, 2, 1, 3, 4, 5, 6, 7]
        self.assertEqual(_prepare(ep_ranks, FBTRITON, (True, True, False)), [])
        self.assertEqual(_prepare(ALIGNED, FBTRITON, (True, True, False)), ["gather"])

    def test_utlx_post6_never_builds_a_collective(self):
        self.assertEqual(_prepare(ALIGNED, UTLX_POST6, (True, True, True)), [])

    def test_utlx_post8_selects_its_variants(self):
        # The all-reduce boundary and the route of ungated boundaries; no TP experts (no tlx.local_gather) and no
        # gated route (uTLX rejects its gate).
        self.assertEqual(
            _prepare(ALIGNED, UTLX_POST8, (True, True, True)),
            ["all_reduce_ws", "route", "route", "route_ws"],
        )
        self.assertEqual(
            _prepare(ALIGNED, UTLX_POST8, (True, True, True), gated=True),
            ["all_reduce_ws"],
        )

    def test_fbtriton_selects_every_variant(self):
        self.assertEqual(
            _prepare(ALIGNED, FBTRITON, (False, True, True), gated=True),
            ["all_reduce_ws", "route", "route", "route_ws"],
        )


class TestTlxWaitDeadline(CustomTestCase):
    def test_half_the_watchdog_timeout_within_bounds(self):
        from sglang.srt.rocm_muse_spark.tlx_decode_moe import _deadline_s

        self.assertEqual(_deadline_s(300), 60.0)
        self.assertEqual(_deadline_s(90), 45.0)
        self.assertEqual(_deadline_s(4), 5.0)
        for off in (None, 0, -1):
            self.assertEqual(_deadline_s(off), 60.0)

    def test_outside_a_server_uses_the_cap(self):
        from sglang.srt.rocm_muse_spark.tlx_decode_moe import (
            _deadline_s,
            _watchdog_timeout,
        )

        self.assertEqual(_deadline_s(_watchdog_timeout()), 60.0)


@unittest.skipUnless(importlib.util.find_spec("triton"), "needs triton")
class TestTlxRuntimeRequirement(CustomTestCase):
    def test_collectives_need_fbtriton_or_utlx_post8(self):
        from sglang.kernels.jit.utils.tlx_runtime import collectives_supported

        self.assertFalse(collectives_supported(None))
        self.assertTrue(collectives_supported(("fb", None)))
        for version in (None, "unknown", "3.9.0", "3.9.0.post6", "3.8.9.post30"):
            self.assertFalse(collectives_supported(("utlx", version)), version)
        for version in ("3.9.0.post8", "3.9.0.post8+rocm7.0", "3.9.1", "3.10.0"):
            self.assertTrue(collectives_supported(("utlx", version)), version)


if __name__ == "__main__":
    unittest.main()
