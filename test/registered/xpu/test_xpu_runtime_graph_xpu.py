# SPDX-License-Identifier: Apache-2.0
"""Intel XPU runtime coherence and graph record-and-replay.

Two things are guarded here, both of which silently cost a lot when they break.

**The runtime must not be mixed.** torch's XPU build ships a complete matched
Intel runtime as pip wheels (``intel-sycl-rt``, ``intel-cmplr-lib-ur``): the
environment's ``libsycl.so.9``, ``libur_loader.so`` and
``libur_adapter_level_zero{,_v2}.so`` all come from there. Putting an oneAPI
*installation*'s ``lib`` directory ahead of them on ``LD_LIBRARY_PATH`` -- which
is exactly what ``oneapi-vars.sh`` does -- substitutes a different build
carrying the same version numbers. The Level Zero V2 adapter then dispatches
graph-capture queries through an uninitialised function pointer, and
``torch.xpu``'s module initialisation dereferences it::

    #0  0x0000000000000000
    #1  ur_command_list_manager::isGraphCaptureActive(bool*)
    #3  ur::level_zero::urQueueIsGraphCaptureEnabledExp(...)
    #6  sycl::queue_impl::ext_oneapi_get_state_impl()
    #7  at::XPUGeneratorImpl::seed()
    #9  THXPModule_initExtension

That is a SIGSEGV during ``import``-time device setup, so it cannot be caught
in-process -- every case here therefore runs in a subprocess and asserts on the
exit status. A regression shows up as exit 139 rather than as a failed
assertion.

**Graph record-and-replay must keep working on the V2 adapter**, because it is
worth roughly 3x decode throughput on Battlemage and the cookbook's deployment
recommends it. V1 does not implement the capability at all, so a silent fall
back to V1 is a large performance regression with no error; the test below
distinguishes the two adapters explicitly rather than accepting either.

The weight-cache angle: graph capture has to work on *imported* weights too, not
just locally allocated ones, since a daemon-loaded engine replays graphs over
memory that came in over ``vmm_fd``. The last case covers that.
"""

import os
import subprocess
import sys
import textwrap
import unittest

import torch

from sglang.srt.utils import xpu_vmm_utils as vmm
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=180, suite="extra-test-1-gpu-xpu")

_TIMEOUT_S = 300
# The adapter is selected per process by this variable. Unset means the loader's
# default, which is V2; "0" forces V1.
_V2 = {"UR_LOADER_USE_LEVEL_ZERO_V2": "1"}
_V1 = {"UR_LOADER_USE_LEVEL_ZERO_V2": "0"}


def _run(body: str, extra_env: dict) -> subprocess.CompletedProcess:
    """Run `body` in a fresh interpreter, returning the completed process.

    ``-s`` drops the user site directory, so a stray ``~/.local`` install cannot
    change which Intel runtime is picked up -- that being the subject of this
    file. Deliberately *not* ``-I``: that implies ``-E``, which would discard
    ``PYTHONPATH`` and import whichever ``sglang`` happens to be installed
    rather than the tree under test.
    """
    env = dict(os.environ)
    env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-s", "-c", textwrap.dedent(body)],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
        env=env,
    )


def _assert_clean(case, proc, what: str):
    case.assertEqual(
        proc.returncode,
        0,
        f"{what} exited {proc.returncode}"
        + (" (SIGSEGV)" if proc.returncode == -11 or proc.returncode == 139 else "")
        + f"\n--- stdout ---\n{proc.stdout[-2000:]}"
        + f"\n--- stderr ---\n{proc.stderr[-3000:]}",
    )


@unittest.skipUnless(torch.xpu.is_available(), "needs Intel XPU")
class TestXpuRuntimeCoherence(CustomTestCase):
    """torch.xpu must initialise and do real work under the V2 adapter."""

    def test_device_init_and_a_tensor_op_survive_on_v2(self):
        proc = _run(
            """
            import torch
            torch.xpu.get_device_properties(0)
            torch.xpu.set_device(0)
            t = torch.ones(4, device="xpu:0")
            torch.xpu.synchronize()
            assert float(t.sum()) == 4.0
            print("ok", torch.xpu.get_device_properties(0).platform_name)
            """,
            _V2,
        )
        _assert_clean(self, proc, "V2 device init + tensor op")
        # Naming the adapter in the output keeps a silent fall back to V1 from
        # passing this as if V2 had worked.
        self.assertIn("V2", proc.stdout, f"not actually on V2: {proc.stdout!r}")

    def test_the_runtime_libraries_come_from_one_place(self):
        """libsycl and the UR loader must resolve to the same prefix as torch.

        This is the condition that, when violated, produces the crash above. It
        is checked directly so the failure names the cause instead of appearing
        as a segfault somewhere later.
        """
        proc = _run(
            """
            import os, torch
            torch.xpu.device_count()          # force the runtime to load
            loaded = {}
            with open("/proc/self/maps") as fh:
                for line in fh:
                    p = line.rstrip().split(" ")[-1]
                    base = os.path.basename(p)
                    if base.startswith(("libsycl.so", "libur_loader.so",
                                        "libur_adapter_level_zero")):
                        loaded.setdefault(base, os.path.dirname(os.path.realpath(p)))
            for name, where in sorted(loaded.items()):
                print(f"{name}\\t{where}")
            """,
            _V2,
        )
        _assert_clean(self, proc, "runtime library inventory")
        found = dict(
            line.split("\t", 1)
            for line in proc.stdout.strip().splitlines()
            if "\t" in line
        )
        self.assertTrue(found, f"no Intel runtime libraries mapped: {proc.stdout!r}")
        prefixes = set(found.values())
        self.assertEqual(
            len(prefixes),
            1,
            "libsycl / UR loader / Level Zero adapter are being loaded from more "
            "than one prefix, which is the mixed-runtime condition that segfaults "
            f"torch.xpu init: {found}",
        )


@unittest.skipUnless(torch.xpu.is_available(), "needs Intel XPU")
class TestXpuGraphCapture(CustomTestCase):
    """Record-and-replay, on local memory and on imported memory."""

    def test_capture_and_replay_match_eager_on_v2(self):
        proc = _run(
            """
            import torch
            torch.xpu.set_device(0)
            a = torch.randn(256, 256, device="xpu:0")
            b = torch.randn(256, 256, device="xpu:0")
            eager = (a @ b).clone()
            g = torch.xpu.XPUGraph()
            with torch.xpu.stream(torch.xpu.Stream()):
                g.capture_begin()
                out = a @ b
                g.capture_end()
            torch.xpu.synchronize()
            g.replay()
            torch.xpu.synchronize()
            delta = float((out - eager).abs().max())
            assert delta == 0.0, delta
            print("graph ok delta", delta)
            """,
            _V2,
        )
        _assert_clean(self, proc, "V2 graph capture/replay")
        self.assertIn("graph ok", proc.stdout)

    def test_repeated_replay_is_stable(self):
        """A graph has to survive being replayed more than once.

        Replaying into the same output buffer after changing the input is how a
        served model uses a captured graph, so a one-shot graph would look fine
        in the test above and fail in the engine.
        """
        proc = _run(
            """
            import torch
            torch.xpu.set_device(0)
            x = torch.ones(1024, device="xpu:0")
            w = torch.full((1024,), 2.0, device="xpu:0")
            g = torch.xpu.XPUGraph()
            with torch.xpu.stream(torch.xpu.Stream()):
                g.capture_begin()
                out = x * w
                g.capture_end()
            torch.xpu.synchronize()
            for i in range(1, 6):
                x.fill_(float(i))
                g.replay()
                torch.xpu.synchronize()
                got = float(out[0])
                assert got == 2.0 * i, (i, got)
            print("replayed 5x ok")
            """,
            _V2,
        )
        _assert_clean(self, proc, "repeated replay")
        self.assertIn("replayed 5x ok", proc.stdout)

    @unittest.skipIf(
        vmm.vmm_unsupported_reason() is not None,
        f"Level Zero VMM unavailable: {vmm.vmm_unsupported_reason()}",
    )
    def test_capture_over_vmm_imported_memory(self):
        """Capture a graph that reads memory mapped through Level Zero VMM.

        This is the weight-cache shape: a daemon-loaded engine replays graphs
        over weights it mapped rather than allocated. A graph records device
        addresses, so a VMM reservation whose address is stable across the
        capture is a precondition -- if the mapping were not usable from a
        captured command list this would fail here rather than in a served
        model.
        """
        proc = _run(
            """
            import torch
            from sglang.srt.utils import xpu_vmm_utils as vmm
            from sglang.srt.utils.device import tensor_from_pointer

            torch.xpu.set_device(0)
            nbytes = vmm.aligned_size(1 << 20)

            physical = vmm.PhysicalMemory.create(nbytes)
            reservation = vmm.VirtualReservation(nbytes)
            try:
                # map() applies ACCESS_READWRITE by default.
                address = reservation.map(physical)

                raw = tensor_from_pointer(address, nbytes, device_id=0)
                t = raw.view(torch.float32)
                t.fill_(3.0)
                torch.xpu.synchronize()

                w = torch.full((t.numel(),), 5.0, device="xpu:0")
                eager = (t * w).clone()

                g = torch.xpu.XPUGraph()
                with torch.xpu.stream(torch.xpu.Stream()):
                    g.capture_begin()
                    out = t * w
                    g.capture_end()
                torch.xpu.synchronize()
                g.replay()
                torch.xpu.synchronize()
                assert float((out - eager).abs().max()) == 0.0
                assert float(out[0]) == 15.0, float(out[0])

                # Change the imported memory and replay: the graph must read the
                # mapping live, not a copy taken at capture time.
                t.fill_(4.0)
                torch.xpu.synchronize()
                g.replay()
                torch.xpu.synchronize()
                assert float(out[0]) == 20.0, float(out[0])

                del t, raw, out, eager, w
            finally:
                reservation.close()
                physical.close()
            print("vmm graph ok")
            """,
            _V2,
        )
        _assert_clean(self, proc, "graph over VMM-imported memory")
        self.assertIn("vmm graph ok", proc.stdout)


@unittest.skipUnless(torch.xpu.is_available(), "needs Intel XPU")
class TestLevelZeroV1LacksGraphCapture(CustomTestCase):
    """Document the V1/V2 split, so a fall back to V1 is never silent."""

    def test_v1_refuses_graph_capture_with_a_clear_error(self):
        proc = _run(
            """
            import torch
            torch.xpu.set_device(0)
            try:
                g = torch.xpu.XPUGraph()
                with torch.xpu.stream(torch.xpu.Stream()):
                    g.capture_begin()
                    g.capture_end()
            except RuntimeError as exc:
                print("refused:", exc)
            else:
                print("unexpectedly captured on V1")
            """,
            _V1,
        )
        _assert_clean(self, proc, "V1 graph capture probe")
        # V1 is allowed to gain the capability later; what must not happen is a
        # crash or a silently wrong answer.
        self.assertTrue(
            "refused:" in proc.stdout or "unexpectedly captured" in proc.stdout,
            proc.stdout,
        )
        if "refused:" in proc.stdout:
            self.assertIn("GRAPH_RECORD_AND_REPLAY", proc.stdout)


if __name__ == "__main__":
    unittest.main()
