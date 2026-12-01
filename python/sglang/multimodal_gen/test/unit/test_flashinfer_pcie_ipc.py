# SPDX-License-Identifier: Apache-2.0
"""Contract unit tests for opt-in FlashInfer PCIe-IPC collectives."""

import sys
import unittest
import weakref
from contextlib import ExitStack, contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.distributed import group_coordinator
from sglang.multimodal_gen.runtime.distributed.device_communicators import (
    flashinfer_pcie_ipc,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.flashinfer_pcie_ipc import (
    DEFAULT_CHUNK_BYTES,
    MULTI_RANK_SWITCH_AR_MAX_BYTES,
    PROFILE_ROOTCPLX,
    SINGLE_PHB_MULTI_GPU_MAX_BYTES,
    PcieIpcCommunicator,
    maybe_create_pcie_ipc_comm,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial import (
    TpPeerPartials,
)
from sglang.multimodal_gen.runtime.distributed.group_coordinator import GroupCoordinator
from sglang.test.test_utils import CustomTestCase

_PCIE_MOD = (
    "sglang.multimodal_gen.runtime.distributed.device_communicators.flashinfer_pcie_ipc"
)
_NO_FI = {"flashinfer": None, "flashinfer.comm": None, "flashinfer.autotuner": None}


def _fake_fi(resolver=None, *, ar_cls=None, ag_cls=None, tuning=False):
    comm = ModuleType("flashinfer.comm")
    comm.PcieIpcAllReduceWorkspace = ar_cls or MagicMock()
    comm.PcieIpcAllGatherWorkspace = ag_cls or MagicMock()
    comm.pcie_ipc_default_cache_path = lambda ws: f"/tmp/pcie_ipc_ws{ws}.json"
    comm.resolve_pcie_ipc_profile = resolver or MagicMock(
        return_value=SimpleNamespace(profile=PROFILE_ROOTCPLX)
    )
    autotuner = ModuleType("flashinfer.autotuner")
    autotuner.AutoTuner = SimpleNamespace(
        get=lambda: SimpleNamespace(is_tuning_mode=tuning)
    )
    return {
        "flashinfer": ModuleType("flashinfer"),
        "flashinfer.comm": comm,
        "flashinfer.autotuner": autotuner,
    }


def _maybe_create(
    *,
    ranks=(0, 1),
    members=None,
    global_world_size=2,
    resolver=None,
    explicit_max_bytes=None,
    enabled=True,
    is_cuda=True,
    is_full_nvlink=False,
    modules=None,
):
    gathered = [("host0", r) for r in ranks] if members is None else members
    with (
        patch.multiple(
            envs,
            SGLANG_DIFFUSION_ENABLE_PCIE_IPC_COMM=enabled,
            SGLANG_DIFFUSION_PCIE_IPC_MAX_BYTES=explicit_max_bytes,
        ),
        patch(f"{_PCIE_MOD}.current_platform.is_cuda", return_value=is_cuda),
        patch(
            f"{_PCIE_MOD}.current_platform.is_full_nvlink",
            return_value=is_full_nvlink,
            create=True,
        ) as nvlink,
        patch(
            "sglang.multimodal_gen.runtime.platforms.cuda.device_id_to_physical_device_id",
            side_effect=lambda i: i,
        ),
        patch(
            f"{_PCIE_MOD}.dist.all_gather_object",
            side_effect=lambda out, _o, group=None: out.__setitem__(
                slice(None), gathered
            ),
        ),
        patch.dict(sys.modules, _fake_fi(resolver) if modules is None else modules),
    ):
        comm = maybe_create_pcie_ipc_comm(
            group=object(),
            cpu_group=object(),
            device=torch.device("cuda:0"),
            ranks=ranks,
            unique_name="tp:0",
            global_world_size=global_world_size,
        )
    return comm, nvlink


def _make_comm(
    *,
    ranks=(0, 1),
    max_bytes=None,
    ar_workspace_bytes=None,
    ag_workspace_bytes=None,
):
    return PcieIpcCommunicator(
        group=object(),
        cpu_group=object(),
        ranks=ranks,
        group_name="tp:0",
        max_bytes=max_bytes,
        ar_workspace_bytes=ar_workspace_bytes,
        ag_workspace_bytes=ag_workspace_bytes,
    )


def _ws(*, tune=None, ar_fn=None, ag_fn=None, supports=None):
    def _default_ar(t, out=None):
        if out is not None:
            out.copy_(t)
            return out
        return t

    return SimpleNamespace(
        profile=PROFILE_ROOTCPLX,
        memop_supported=False,
        ordered_4plus4=False,
        supports=supports or (lambda t: True),
        rebind_stream=lambda: None,
        all_reduce=ar_fn or _default_ar,
        all_gather=ag_fn or (lambda *a, **k: None),
        tune=tune or MagicMock(return_value={(16, 8): object()}),
    )


@contextmanager
def _cuda_ctx(*, capturing=False, grad=False, modules=None, deterministic=False):
    with ExitStack() as stack:
        stack.enter_context(torch.enable_grad() if grad else torch.no_grad())
        stack.enter_context(
            patch("torch.cuda.is_current_stream_capturing", return_value=capturing)
        )
        stack.enter_context(
            patch(
                "torch.are_deterministic_algorithms_enabled", return_value=deterministic
            )
        )
        if modules is not None:
            stack.enter_context(patch.dict(sys.modules, modules))
        yield


class _CompiledGroup(SimpleNamespace):
    """Weak-referenceable stub matching group_coordinator._groups registry."""

    def _all_reduce_out_of_place(self, tensor):
        return GroupCoordinator._all_reduce_out_of_place(self, tensor)

    def _all_gather_into_tensor(self, output_tensor, tensor):
        GroupCoordinator._all_gather_into_tensor(self, output_tensor, tensor)


def _compiled_group(name: str, *, accepts: bool) -> _CompiledGroup:
    def _all_gather(out: torch.Tensor, inp: torch.Tensor) -> bool:
        if not accepts:
            return False
        out.copy_(torch.cat([inp, inp + 1.0], dim=0))
        return True

    pcie = SimpleNamespace(
        all_reduce=torch._dynamo.disable(lambda t: t * 3 if accepts else None),
        all_gather_into_tensor=torch._dynamo.disable(_all_gather),
    )
    group = _CompiledGroup(
        world_size=2,
        unique_name=name,
        srt_custom_allreduce=None,
        pcie_ipc_comm=pcie,
        device_group=None,
        shm_handle=None,
    )
    group_coordinator._groups[name] = weakref.ref(group)
    return group


class TestPcieIpcCreation(CustomTestCase):
    def test_early_gates_and_missing_flashinfer_return_none(self):
        cases = (
            ("disabled", dict(enabled=False)),
            ("non_cuda", dict(is_cuda=False)),
            ("zero_max_bytes", dict(explicit_max_bytes=0)),
            ("sub_pack_max_bytes", dict(explicit_max_bytes=15)),
            ("missing_flashinfer", dict(modules=_NO_FI)),
            *((f"ws_{ws}", dict(ranks=tuple(range(ws)))) for ws in (1, 3, 6, 16)),
        )
        for label, kwargs in cases:
            with self.subTest(case=label):
                self.assertIsNone(_maybe_create(**kwargs)[0])

    def test_fabric_cap_and_explicit_override(self):
        # Probe runs only when >2 GPUs use the automatic cap; 2-GPU and explicit skip it.
        m4, m64 = DEFAULT_CHUNK_BYTES, MULTI_RANK_SWITCH_AR_MAX_BYTES
        k256, root = SINGLE_PHB_MULTI_GPU_MAX_BYTES, PROFILE_ROOTCPLX
        cases = (
            ("isolated_2gpu", dict(global_world_size=2), root, (None, m4, m4), False),
            (
                "single_phb_sub",
                dict(global_world_size=4),
                root,
                (k256, k256, k256),
                True,
            ),
            (
                "pcie_switch_ws2",
                dict(global_world_size=4),
                "pcieswitch-pairs",
                (None, m4, m4),
                True,
            ),
            (
                "pcie_switch_ws4",
                dict(ranks=(0, 1, 2, 3), global_world_size=4),
                "pcieswitch-pairs",
                (None, m64, m4),
                True,
            ),
            (
                "explicit_ws2",
                dict(global_world_size=4, explicit_max_bytes=16 << 20),
                root,
                (16 << 20, m4, m4),
                False,
            ),
            (
                "explicit_ws4",
                dict(
                    ranks=(0, 1, 2, 3), global_world_size=4, explicit_max_bytes=16 << 20
                ),
                root,
                (16 << 20, 16 << 20, m4),
                False,
            ),
            (
                "unaligned_explicit",
                dict(global_world_size=2, explicit_max_bytes=40),
                root,
                (32, 32, 32),
                False,
            ),
        )
        for label, kwargs, profile, want, expect_probe in cases:
            resolver = MagicMock(return_value=SimpleNamespace(profile=profile))
            with self.subTest(case=label):
                comm, _ = _maybe_create(resolver=resolver, **kwargs)
                self.assertEqual(
                    (comm.max_bytes, comm.ar_workspace_bytes, comm.ag_workspace_bytes),
                    want,
                )
                self.assertEqual(resolver.called, expect_probe)

    def test_multinode_and_nvlink_exit_before_importing_flashinfer(self):
        # flashinfer=None in sys.modules proves both screens exit pre-import.
        comm_mn, nvlink_mn = _maybe_create(
            members=[("host0", 0), ("host1", 0)], modules=_NO_FI
        )
        self.assertIsNone(comm_mn)
        nvlink_mn.assert_not_called()

        comm_nv, nvlink_nv = _maybe_create(is_full_nvlink=True, modules=_NO_FI)
        self.assertIsNone(comm_nv)
        nvlink_nv.assert_called_once_with([0, 1])


class TestPcieIpcRuntime(CustomTestCase):
    def test_eligibility_guards_size_alignment_dim_dtype_contiguity_and_grad(self):
        comm = _make_comm(max_bytes=64)
        comm._ar_workspace = _ws()
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            comm._ag_workspaces[dt] = _ws()

        ok_bf16 = torch.empty((2, 16), dtype=torch.bfloat16)  # 64 B
        ok_fp16 = torch.empty((2, 16), dtype=torch.float16)  # 64 B
        over_cap = torch.empty((4, 16), dtype=torch.bfloat16)  # 128 B
        one_pack = torch.empty((1, 8), dtype=torch.bfloat16)  # 16 B (< 2*16 AR)
        unaligned_len = torch.empty((1, 4), dtype=torch.bfloat16)  # 8 B
        unaligned_inp = torch.empty((33,), dtype=torch.bfloat16)[1:].view(2, 16)
        flat_1d = torch.empty((32,), dtype=torch.bfloat16)  # 64 B, 1D
        fp32 = torch.empty((2, 8), dtype=torch.float32)
        int32 = torch.empty((2, 8), dtype=torch.int32)
        noncontig = torch.empty((4, 8), dtype=torch.bfloat16).t()
        self.assertEqual(unaligned_inp.data_ptr() % 16, 2)

        with _cuda_ctx(modules=_fake_fi(tuning=True)):
            for t in (ok_bf16, ok_fp16):
                self.assertIs(comm.all_reduce(t), t)
            for t in (
                over_cap,
                one_pack,
                unaligned_len,
                unaligned_inp,
                flat_1d,
                fp32,
                noncontig,
            ):
                self.assertIsNone(comm.all_reduce(t))
            for t in (ok_bf16, ok_fp16, one_pack, flat_1d, fp32):
                out = torch.empty((t.shape[0] * 2, *t.shape[1:]), dtype=t.dtype)
                self.assertTrue(comm.all_gather_into_tensor(out, t))
            for t in (over_cap, unaligned_len, unaligned_inp, noncontig, int32):
                self.assertFalse(comm.all_gather_into_tensor(ok_bf16, t))

        with _cuda_ctx(grad=True):
            self.assertIsNone(comm.all_reduce(ok_bf16))
            self.assertFalse(comm.all_gather_into_tensor(over_cap, ok_bf16))

    def test_dynamic_deterministic_gate_disables_gt2_ar_only(self):
        comm4, comm2 = _make_comm(ranks=(0, 1, 2, 3)), _make_comm(ranks=(0, 1))
        comm4._ar_workspace, comm2._ar_workspace = _ws(), _ws()
        comm4._ag_workspaces[torch.bfloat16] = _ws()
        x = torch.empty((4, 16), dtype=torch.bfloat16)
        out4 = torch.empty((16, 16), dtype=torch.bfloat16)
        with _cuda_ctx(modules=_fake_fi(tuning=True), deterministic=True):
            self.assertIsNone(comm4.all_reduce(x))
            self.assertIs(comm2.all_reduce(x), x)
            self.assertTrue(comm4.all_gather_into_tensor(out4, x))
        with _cuda_ctx(modules=_fake_fi(tuning=True), deterministic=False):
            self.assertIs(comm4.all_reduce(x), x)

    def test_single_ar_workspace_shared_across_bf16_and_fp16_and_cache_isolated(self):
        seen_paths = []

        def _ar_cls(**kw):
            seen_paths.append(kw["tune_cache"])
            return _ws()

        comm01, comm23 = _make_comm(ranks=(0, 1)), _make_comm(ranks=(2, 3))
        with _cuda_ctx(modules=_fake_fi(ar_cls=_ar_cls, tuning=True)):
            bf16 = torch.empty((4, 16), dtype=torch.bfloat16)
            fp16 = torch.empty((4, 16), dtype=torch.float16)
            self.assertIs(comm01.all_reduce(bf16), bf16)
            self.assertIs(comm01.all_reduce(fp16), fp16)
            self.assertIs(comm23.all_reduce(bf16), bf16)
        self.assertEqual(len(seen_paths), 2)
        self.assertTrue(seen_paths[0].endswith("_r0-1.json"))
        self.assertTrue(seen_paths[1].endswith("_r2-3.json"))

    def test_all_reduce_capture_autotune_dedup_and_cache_invalidation(self):
        fake_ws = _ws()
        comm = _make_comm()
        comm._ar_workspace = fake_ws
        shape_a = torch.empty((8, 16), dtype=torch.bfloat16)
        shape_b = torch.empty((8, 32), dtype=torch.bfloat16)

        # Nested autotune skips ws.tune() while still resolving shape_a for capture.
        with _cuda_ctx(modules=_fake_fi(tuning=True)):
            self.assertIs(comm.all_reduce(shape_a), shape_a)
        with _cuda_ctx(capturing=True, modules=_fake_fi()):
            self.assertIs(comm.all_reduce(shape_a), shape_a)
            self.assertIsNone(comm.all_reduce(shape_b))
        fake_ws.tune.assert_not_called()

        # Tuning shape_b clears FlashInfer's resolved cache, so shape_a declines in capture.
        with _cuda_ctx(modules=_fake_fi()):
            self.assertIs(comm.all_reduce(shape_b), shape_b)
            self.assertIs(comm.all_reduce(shape_b), shape_b)
        fake_ws.tune.assert_called_once_with(
            [32], dtype=torch.bfloat16, tune_group=comm.cpu_group
        )
        with _cuda_ctx(capturing=True, modules=_fake_fi()):
            self.assertIsNone(comm.all_reduce(shape_a))
            self.assertIs(comm.all_reduce(shape_b), shape_b)

    def test_build_and_tune_failures_degrade_gracefully(self):
        x = torch.empty((4, 16), dtype=torch.bfloat16)
        out = torch.empty((8, 16), dtype=torch.bfloat16)
        ar_boom = MagicMock(side_effect=RuntimeError("ipc init failed"))
        ag_boom = MagicMock(side_effect=RuntimeError("ag init failed"))

        comm_fail = _make_comm()
        with (
            _cuda_ctx(modules=_fake_fi(ar_cls=ar_boom, ag_cls=ag_boom)),
            self.assertLogs(flashinfer_pcie_ipc.logger, level="WARNING"),
        ):
            self.assertIsNone(comm_fail.all_reduce(x))
            self.assertIsNone(comm_fail.all_reduce(x))
            self.assertFalse(comm_fail.all_gather_into_tensor(out, x))
            self.assertFalse(comm_fail.all_gather_into_tensor(out, x))
        ar_boom.assert_called_once()
        ag_boom.assert_called_once()

        comm_tune = _make_comm()
        comm_tune._ar_workspace = _ws(tune=MagicMock(side_effect=RuntimeError("boom")))
        with (
            _cuda_ctx(modules=_fake_fi()),
            self.assertLogs(flashinfer_pcie_ipc.logger, level="WARNING"),
        ):
            self.assertIs(comm_tune.all_reduce(x), x)

    def test_all_gather_capture_guard_skips_lazy_build(self):
        ag_cls = MagicMock(return_value=_ws())
        comm = _make_comm()
        inp = torch.empty((4, 16), dtype=torch.bfloat16)
        out = torch.empty((8, 16), dtype=torch.bfloat16)

        with _cuda_ctx(capturing=True, modules=_fake_fi(ag_cls=ag_cls)):
            self.assertFalse(comm.all_gather_into_tensor(out, inp))
        ag_cls.assert_not_called()
        with _cuda_ctx(modules=_fake_fi(ag_cls=ag_cls)):
            self.assertTrue(comm.all_gather_into_tensor(out, inp))
        with _cuda_ctx(capturing=True):
            self.assertTrue(comm.all_gather_into_tensor(out, inp))

    def test_chunked_all_reduce_rows_tail_capture_and_guards(self):
        seen_shapes = []

        def _fake_ar(chunk, out=None):
            self.assertTrue(chunk.is_contiguous() and chunk.data_ptr() % 16 == 0)
            self.assertIsNotNone(out)
            self.assertTrue(out.is_contiguous() and out.data_ptr() % 16 == 0)
            seen_shapes.append(tuple(chunk.shape))
            out.copy_(chunk * 2)
            return out

        comm = _make_comm(ar_workspace_bytes=128)
        comm._ar_workspace = _ws(ar_fn=_fake_ar)
        inp = torch.arange(160, dtype=torch.bfloat16).view(
            2, 5, 16
        )  # 320 B -> 4+4+2 rows
        with _cuda_ctx(modules=_fake_fi()):
            out = comm.all_reduce(inp)
        self.assertEqual(seen_shapes, [(4, 16), (4, 16), (2, 16)])
        torch.testing.assert_close(out, inp * 2)
        comm._ar_workspace.tune.assert_called_once_with(
            [16], dtype=torch.bfloat16, tune_group=comm.cpu_group
        )

        # Capture succeeds once both full & tail keys are resolved, and declines an unseen tail.
        seen_shapes.clear()
        with _cuda_ctx(capturing=True, modules=_fake_fi()):
            torch.testing.assert_close(comm.all_reduce(inp), inp * 2)
            self.assertIsNone(comm.all_reduce(torch.zeros(7, 16, dtype=torch.bfloat16)))
        self.assertEqual(seen_shapes, [(4, 16), (4, 16), (2, 16)])

        # Row width not divisible by 16B aligns chunk_rows down to whole 16B packs (row_align=2).
        seen_shapes.clear()
        comm_narrow = _make_comm(ar_workspace_bytes=56)
        comm_narrow._ar_workspace = _ws(ar_fn=_fake_ar)
        narrow = torch.arange(40, dtype=torch.bfloat16).view(
            10, 4
        )  # 8 B/row -> 6+4 rows (48+32 B)
        with _cuda_ctx(modules=_fake_fi(tuning=True)):
            torch.testing.assert_close(comm_narrow.all_reduce(narrow), narrow * 2)
        self.assertEqual(seen_shapes, [(6, 4), (4, 4)])

        # Guards: >2 ranks, hard max_bytes cap, tail < min_bytes, row > workspace.
        comm4 = _make_comm(ranks=(0, 1, 2, 3), ar_workspace_bytes=128)
        comm4._ar_workspace = _ws(ar_fn=_fake_ar)
        comm_capped = _make_comm(max_bytes=128, ar_workspace_bytes=128)
        comm_capped._ar_workspace = _ws(ar_fn=_fake_ar)
        comm_small = _make_comm(ar_workspace_bytes=64)
        comm_small._ar_workspace = _ws(ar_fn=_fake_ar)
        with _cuda_ctx(modules=_fake_fi(tuning=True)):
            self.assertIsNone(comm4.all_reduce(inp))
            self.assertIsNone(comm_capped.all_reduce(inp))
            self.assertIsNone(
                comm_small.all_reduce(torch.zeros(5, 8, dtype=torch.bfloat16))
            )
            self.assertIsNone(
                comm_small.all_reduce(torch.zeros(2, 64, dtype=torch.bfloat16))
            )

    def test_chunked_all_gather_rank_major_layout_and_cap(self):
        for ranks, ag_ws, inp, want_chunks in (
            (
                (0, 1),
                64,
                torch.arange(96, dtype=torch.bfloat16).view(2, 3, 16),
                [32, 32, 32],
            ),
            ((0, 1, 2, 3), 48, torch.arange(28, dtype=torch.float32), [12, 12, 4]),
        ):
            ws_n = len(ranks)
            seen_counts = []

            def _fake_ag(chunk_in, out=None, _ws_n=ws_n, _seen=seen_counts):
                self.assertEqual(chunk_in.dim(), 2)
                self.assertTrue(
                    chunk_in.is_contiguous() and chunk_in.data_ptr() % 16 == 0
                )
                self.assertTrue(out.is_contiguous() and out.data_ptr() % 16 == 0)
                _seen.append(chunk_in.numel())
                out.copy_(torch.cat([chunk_in + r for r in range(_ws_n)], dim=0))

            with self.subTest(world_size=ws_n, shape=tuple(inp.shape)):
                comm = _make_comm(ranks=ranks, ag_workspace_bytes=ag_ws)
                comm._ag_workspaces[inp.dtype] = _ws(ag_fn=_fake_ag)
                out = torch.empty(
                    (inp.shape[0] * ws_n, *inp.shape[1:]), dtype=inp.dtype
                )
                with _cuda_ctx():
                    self.assertTrue(comm.all_gather_into_tensor(out, inp))
                self.assertEqual(seen_counts, want_chunks)
                expected = torch.cat([inp + r for r in range(ws_n)], dim=0)
                self.assertTrue(torch.equal(out, expected))

                # Hard max_bytes cap prevents chunking above it (e.g. single-PHB 256 KiB).
                capped = _make_comm(
                    ranks=ranks, max_bytes=ag_ws, ag_workspace_bytes=ag_ws
                )
                capped._ag_workspaces[inp.dtype] = _ws(ag_fn=_fake_ag)
                with _cuda_ctx():
                    self.assertFalse(capped.all_gather_into_tensor(out, inp))


class TestGroupCoordinatorIntegration(CustomTestCase):
    def test_compiled_pcie_ipc_all_reduce_and_all_gather_stay_single_graph(self):
        group = _compiled_group("sp:pcie_compiled", accepts=True)
        ar = torch.compile(
            lambda x: GroupCoordinator.all_reduce(group, x),
            fullgraph=True,
            backend="eager",
        )
        ag = torch.compile(
            lambda x: GroupCoordinator.all_gather(group, x, dim=1),
            fullgraph=True,
            backend="eager",
        )
        self.assertEqual(ar(torch.empty(4, 8, device="meta")).shape, (4, 8))
        self.assertEqual(ag(torch.empty(2, 4, 8, device="meta")).shape, (2, 8, 8))
        schema = torch.ops.sglang.diffusion_all_gather_into_tensor.default._schema
        mutated = [
            a.name for a in schema.arguments if a.alias_info and a.alias_info.is_write
        ]
        self.assertEqual(mutated, ["output"])

    def test_pcie_ipc_out_of_place_reduce_accepts_and_falls_back(self):
        x = torch.ones(4)
        accept = _compiled_group("tp:pcie_accept", accepts=True)
        torch.testing.assert_close(accept._all_reduce_out_of_place(x), x * 3)
        torch.testing.assert_close(x, torch.ones(4))

        decline = _compiled_group("tp:pcie_decline", accepts=False)
        with patch.object(
            group_coordinator.torch.distributed,
            "all_reduce",
            side_effect=lambda t, group: t.mul_(5),
        ):
            out = decline._all_reduce_out_of_place(x)
        torch.testing.assert_close(out, torch.full((4,), 5.0))
        torch.testing.assert_close(x, torch.ones(4))

    @unittest.skipUnless(torch.cuda.is_available(), "the op is registered for CUDA")
    def test_all_gather_op_dispatches_to_pcie_ipc_and_falls_back(self):
        x = torch.arange(16, dtype=torch.bfloat16, device="cuda").reshape(2, 2, 4)
        out = torch.empty((4, 2, 4), dtype=x.dtype, device=x.device)

        accept = _compiled_group("sp:pcie_ag_accept", accepts=True)
        with patch.object(
            group_coordinator,
            "all_gather_single",
            side_effect=AssertionError("unexpected fallback"),
        ):
            torch.ops.sglang.diffusion_all_gather_into_tensor(
                out, x, accept.unique_name
            )
        torch.testing.assert_close(out, torch.cat([x, x + 1.0], dim=0))

        decline = _compiled_group("sp:pcie_ag_decline", accepts=False)
        with patch.object(
            group_coordinator,
            "all_gather_single",
            side_effect=lambda dst, src, group: dst.copy_(
                torch.cat([src, src + 2.0], dim=0)
            ),
        ):
            torch.ops.sglang.diffusion_all_gather_into_tensor(
                out, x, decline.unique_name
            )
        torch.testing.assert_close(out, torch.cat([x, x + 2.0], dim=0))

    def test_group_coordinator_destroys_pcie_ipc_before_process_groups(self):
        order = []
        comm = _make_comm()
        comm._ar_workspace = SimpleNamespace(destroy=lambda: order.append("ar_ws"))
        comm._ag_workspaces[torch.bfloat16] = SimpleNamespace(
            destroy=lambda: order.append("ag_ws")
        )
        group = GroupCoordinator.__new__(GroupCoordinator)
        group.device_group, group.cpu_group = "dev_pg", "cpu_pg"
        group.device_communicator = group.srt_custom_allreduce = (
            group.mq_broadcaster
        ) = None
        group.pcie_ipc_comm = comm

        with patch.object(
            group_coordinator.torch.distributed,
            "destroy_process_group",
            side_effect=order.append,
        ):
            group.destroy()
        self.assertEqual(order, ["ar_ws", "ag_ws", "dev_pg", "cpu_pg"])
        self.assertIsNone(group.pcie_ipc_comm)

        x = torch.empty((4, 16), dtype=torch.bfloat16)
        out = torch.empty((8, 16), dtype=torch.bfloat16)
        with _cuda_ctx(modules=_NO_FI):
            self.assertIsNone(comm.all_reduce(x))
            self.assertFalse(comm.all_gather_into_tensor(out, x))

    def test_tp_peer_partials_yields_only_when_pcie_ipc_attached(self):
        peer = TpPeerPartials()
        peer.inited, peer.group = True, "dev_pg"
        with (
            patch.object(envs, "SGLANG_DIFFUSION_TP_PEER_PARTIALS", True),
            patch(
                "sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial.current_platform.is_cuda",
                return_value=True,
            ),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            self.assertFalse(
                peer.ready(
                    SimpleNamespace(device_group="dev_pg", pcie_ipc_comm=object())
                )
            )
            self.assertTrue(
                peer.ready(SimpleNamespace(device_group="dev_pg", pcie_ipc_comm=None))
            )


if __name__ == "__main__":
    unittest.main()
