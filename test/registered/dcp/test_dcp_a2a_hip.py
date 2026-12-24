"""Derived-property and negative-branch tests for ROCm fused DCP8 all-to-all + LSE combine."""

import contextlib
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.communication import dcp_a2a_hip
from sglang.srt.layers.attention.dsa import dcp_a2a_comm_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd-mi35x")


def _fake_comm(device: torch.device) -> dcp_a2a_hip.DcpLLComm:
    return dcp_a2a_hip.DcpLLComm(
        comm=SimpleNamespace(_ptr=1),
        data_ptrs=torch.zeros(dcp_a2a_hip.WORLD_SIZE, dtype=torch.int64),
        epochs=torch.zeros(dcp_a2a_hip.NUM_BLOCKS, dtype=torch.int32, device=device),
    )


def test_dcp_a2a_hip_shape_eligibility_rejects_cpu_and_none_comm() -> None:
    """Negative-branch contract: CPU tensors and a None communicator are rejected."""
    cpu_comm = _fake_comm(torch.device("cpu"))
    assert not dcp_a2a_hip.dcp_a2a_hip_shape_eligible(
        torch.zeros(8, 96, 128, dtype=torch.bfloat16),
        torch.zeros(8, 96, dtype=torch.float32),
        cpu_comm,
    )
    assert not dcp_a2a_hip.dcp_a2a_hip_shape_eligible(
        torch.zeros(8, 96, 128, dtype=torch.bfloat16),
        torch.zeros(8, 96, dtype=torch.float32),
        None,
    )


def test_dcp_a2a_comm_hip_init_aborts_collectively_when_capturing(monkeypatch) -> None:
    """Bug regression: init_dcp_ll_comm_hip agrees collectively and skips IPC alloc when capturing."""
    alloc_called = False
    gathered: list[bool] = []

    def fail_alloc(*args, **kwargs):
        nonlocal alloc_called
        alloc_called = True
        raise AssertionError("must not allocate IPC buffers during capture")

    def fake_all_gather(out_list, obj, group=None):
        gathered.append(obj)
        for i in range(len(out_list)):
            out_list[i] = obj

    monkeypatch.setattr(dcp_a2a_comm_hip, "is_hip", lambda: True)
    monkeypatch.setattr(dcp_a2a_comm_hip, "is_gfx95_supported", lambda: True)
    monkeypatch.setattr(dcp_a2a_comm_hip, "_alloc_ipc_cached_buffers", fail_alloc)
    monkeypatch.setattr(dcp_a2a_comm_hip.dist, "all_gather_object", fake_all_gather)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_: SimpleNamespace(multi_processor_count=256),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: contextlib.nullcontext())

    fake_group = SimpleNamespace(world_size=8, cpu_group=object(), rank_in_group=0)
    assert (
        dcp_a2a_comm_hip.init_dcp_ll_comm_hip(fake_group, torch.device("cuda", 0))
        is None
    )
    assert gathered == [False, None, False]
    assert not alloc_called


def test_dcp_a2a_forward_lookup_is_non_collective_and_fallback_works(
    monkeypatch,
) -> None:
    """Negative-branch contract: uninitialized group returns None via O(1) lookup and falls back."""
    calls: list[str] = []

    def fake_std(out, lse, group, *, is_lse_base_on_e, comm_backend):
        calls.append(comm_backend)
        return out[:, : out.shape[1] // 8, :]

    monkeypatch.setattr(dcp_a2a_comm_hip, "dcp_a2a_lse_reduce", fake_std)
    out = torch.zeros(8, 96, 128, dtype=torch.bfloat16)
    lse = torch.zeros(8, 96, dtype=torch.float32)
    fake_group = SimpleNamespace(world_size=8)

    dcp_a2a_comm_hip.dcp_a2a_lse_reduce_or_fallback_hip(
        out, lse, fake_group, is_lse_base_on_e=True, comm_backend="fi_a2a"
    )
    dcp_a2a_comm_hip.dcp_a2a_lse_reduce_or_fallback_hip(
        out, lse, fake_group, is_lse_base_on_e=False, comm_backend="a2a"
    )
    assert calls == ["fi_a2a", "a2a"]


def test_dcp_a2a_destroy_hook_wraps_once_and_runs_teardown(monkeypatch) -> None:
    """Derived property: _install_destroy_hook binds cp_group.destroy once and tears down before orig."""
    events: list[str] = []
    monkeypatch.setattr(
        dcp_a2a_comm_hip,
        "destroy_all_dcp_ll_comms_hip",
        lambda grp: events.append("teardown"),
    )

    class _FakeGroup:
        def destroy(self):
            events.append("orig_destroy")
            return "ok"

    grp = _FakeGroup()
    dcp_a2a_comm_hip._install_destroy_hook(grp)
    dcp_a2a_comm_hip._install_destroy_hook(grp)
    assert grp.destroy() == "ok"
    assert events == ["teardown", "orig_destroy"]


def test_dcp_a2a_hip_slot_cap_and_a2a_enabled_gate() -> None:
    """MAX_SLOTS=4608 covers c32 (96 rows) and c48 (288..384 rows); a2a_enabled gates dispatch."""
    assert dcp_a2a_hip.MAX_SLOTS == 4608
    dev = torch.device("cuda", 0)
    comm_on = dcp_a2a_hip.DcpLLComm(
        comm=SimpleNamespace(_ptr=1),
        data_ptrs=torch.zeros(dcp_a2a_hip.WORLD_SIZE, dtype=torch.int64),
        epochs=SimpleNamespace(device=dev),
        a2a_enabled=True,
    )
    comm_off = comm_on._replace(a2a_enabled=False)

    def _fake_tensor(shape, dtype):
        return SimpleNamespace(
            dim=lambda: len(shape),
            is_cuda=True,
            device=dev,
            shape=shape,
            dtype=dtype,
        )

    for b, want in ((96, True), (288, True), (384, True), (385, False)):
        out = _fake_tensor((b, 96, 512), torch.bfloat16)
        lse = _fake_tensor((b, 96), torch.float32)
        assert dcp_a2a_hip.dcp_a2a_hip_shape_eligible(out, lse, comm_on) is want
        assert not dcp_a2a_hip.dcp_a2a_hip_shape_eligible(out, lse, comm_off)


def test_dcp_a2a_comm_hip_disables_a2a_collectively_when_one_rank_ineligible(
    monkeypatch,
) -> None:
    """CPU-runnable collective regression: eligible init + ineligible capture stream votes False."""
    dev = torch.device("cuda", 0)
    fake_alloc = SimpleNamespace(own_ptr=1, peer_ptrs=[1] * 8)
    raw_comm = dcp_a2a_hip.DcpLLComm(
        comm=SimpleNamespace(_ptr=1),
        data_ptrs=torch.zeros(8, dtype=torch.int64),
        epochs=SimpleNamespace(device=dev),
        a2a_enabled=True,
    )
    init_stream = SimpleNamespace(cuda_stream=1001)
    cap_stream = SimpleNamespace(cuda_stream=2002)

    def _run_rank(rank: int, init_ok: bool, cap_ok: bool, want_vote: bool) -> bool:
        step = 0
        submitted_votes: list[tuple[bool, bool]] = []

        def fake_all_gather(out_list, obj, group=None):
            nonlocal step
            step += 1
            if step == 4:
                submitted_votes.append(obj)
                # Combine this rank's real submitted vote with peer votes (rank 0 votes False).
                for i in range(len(out_list)):
                    out_list[i] = obj if i == rank else (True, i != 0)
            else:
                for i in range(len(out_list)):
                    out_list[i] = obj

        def _fake_alloc(*a, **kw):
            kw["state"].pending.append(fake_alloc)
            return ([1] * 8, fake_alloc)

        monkeypatch.setattr(dcp_a2a_comm_hip, "_local_preflight", lambda *_: True)
        monkeypatch.setattr(dcp_a2a_comm_hip, "_alloc_ipc_cached_buffers", _fake_alloc)
        monkeypatch.setattr(
            dcp_a2a_comm_hip, "create_dcp_ll_comm", lambda *a, **kw: raw_comm
        )
        monkeypatch.setattr(torch.cuda, "device", lambda *_: contextlib.nullcontext())
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: init_stream)
        pinned_stream = SimpleNamespace(cuda_stream=3003)
        monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **kw: pinned_stream)
        monkeypatch.setattr(
            dcp_a2a_comm_hip, "_get_capture_stream", lambda *_: cap_stream
        )
        monkeypatch.setattr(
            dcp_a2a_comm_hip,
            "_local_a2a_stream_eligible",
            lambda _dev, st=None: (
                init_ok if st is init_stream else (cap_ok if st is cap_stream else True)
            ),
        )
        monkeypatch.setattr(dcp_a2a_comm_hip.dist, "all_gather_object", fake_all_gather)
        monkeypatch.setattr(dcp_a2a_comm_hip, "_dev_index", lambda *_: 0)
        monkeypatch.setattr(dcp_a2a_comm_hip, "_install_destroy_hook", lambda *_: None)

        fake_group = SimpleNamespace(
            world_size=8, cpu_group=object(), rank_in_group=rank
        )
        comm = dcp_a2a_comm_hip.init_dcp_ll_comm_hip(fake_group, dev)
        assert comm is not None
        # Assert production actually submitted the expected vote tuple.
        assert submitted_votes == [(True, want_vote)]
        assert not comm.a2a_enabled
        assert comm.a2a_stream is None
        assert comm.a2a_validated_streams == frozenset()

        called = []
        monkeypatch.setattr(
            dcp_a2a_comm_hip,
            "dcp_a2a_lse_reduce",
            lambda o, l, g, **kw: called.append(kw["comm_backend"]) or o,
        )
        fake_out = SimpleNamespace(
            dim=lambda: 3,
            is_cuda=True,
            device=dev,
            shape=(96, 96, 512),
            dtype=torch.bfloat16,
        )
        fake_lse = SimpleNamespace(
            dim=lambda: 2,
            is_cuda=True,
            device=dev,
            shape=(96, 96),
            dtype=torch.float32,
        )
        dcp_a2a_comm_hip.dcp_a2a_lse_reduce_or_fallback_hip(
            fake_out, fake_lse, fake_group, is_lse_base_on_e=True, comm_backend="a2a"
        )
        assert called == ["a2a"]
        return comm.a2a_enabled

    # Rank 0 has an eligible init stream but an ineligible capture stream -> votes (True, False).
    assert _run_rank(0, init_ok=True, cap_ok=False, want_vote=False) is False
    # Peer rank 3 has both streams eligible -> votes (True, True), still disables a2a collectively.
    assert _run_rank(3, init_ok=True, cap_ok=True, want_vote=True) is False


def test_dcp_a2a_hip_pins_unvalidated_launch_stream(monkeypatch) -> None:
    """Launching on an unvalidated stream pins kernel execution to the validated a2a_stream."""
    events: list[str] = []

    class _FakeStream:
        def __init__(self, name: str, ptr: int):
            self.name = name
            self.cuda_stream = ptr

        def wait_stream(self, other) -> None:
            events.append(f"{self.name}.wait({other.name})")

    pinned = _FakeStream("pinned", 1001)
    unvalidated = _FakeStream("unvalidated", 9999)

    @contextlib.contextmanager
    def _fake_stream_ctx(st):
        events.append(f"enter({st.name})")
        yield
        events.append(f"exit({st.name})")

    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: unvalidated)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(
        dcp_a2a_hip,
        "_module",
        lambda: SimpleNamespace(run=lambda *a: events.append("run")),
    )

    out_in = torch.zeros((2, 16, 128), dtype=torch.bfloat16)
    lse_in = torch.zeros((2, 16), dtype=torch.float32)
    comm = dcp_a2a_hip.DcpLLComm(
        comm=SimpleNamespace(_ptr=1),
        data_ptrs=torch.zeros(8, dtype=torch.int64),
        epochs=torch.zeros(dcp_a2a_hip.NUM_BLOCKS, dtype=torch.int32),
        a2a_enabled=True,
        a2a_stream=pinned,
        a2a_validated_streams=frozenset({1001, 2002}),
    )
    dcp_a2a_hip.dcp_a2a_lse_reduce_hip(out_in, lse_in, comm)
    assert events == [
        "pinned.wait(unvalidated)",
        "enter(pinned)",
        "run",
        "exit(pinned)",
        "unvalidated.wait(pinned)",
    ]


def _masked_replay_worker(rank: int, port: int) -> None:
    import ctypes

    import torch.distributed as dist

    from sglang.srt.layers.dcp import dcp_a2a_lse_reduce

    class _Group:
        def __init__(self, r: int, dev_grp, cpu_grp):
            self.world_size = dcp_a2a_hip.WORLD_SIZE
            self.rank_in_group = r
            self.device_group = dev_grp
            self.cpu_group = cpu_grp

        def all_to_all_single(self, out, inp, *args, **kwargs):
            return dist.all_to_all_single(
                out, inp, *args, group=self.device_group, **kwargs
            )

        def destroy(self) -> None:
            pass

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=dcp_a2a_hip.WORLD_SIZE,
    )
    cpu_group = dist.new_group(backend="gloo")
    group = _Group(rank, dist.group.WORLD, cpu_group)
    hip = dcp_a2a_comm_hip._hip_runtime()
    masked_ptr = ctypes.c_void_p()
    try:
        comm = dcp_a2a_comm_hip.init_dcp_ll_comm_hip(group, device)
        assert comm is not None and comm.a2a_enabled
        if rank == 0:
            mask = (ctypes.c_uint32 * 1)(0xFF)
            assert (
                hip.hipExtStreamCreateWithCUMask(ctypes.byref(masked_ptr), 1, mask) == 0
            )
            masked_stream = torch.cuda.ExternalStream(masked_ptr.value, device=device)

        for batch_size in (96, 288):
            torch.manual_seed(500 + rank + batch_size)
            static_out = torch.randn(
                (batch_size, 96, 512), dtype=torch.bfloat16, device=device
            )
            static_lse = (
                torch.randn((batch_size, 96), dtype=torch.float32, device=device) * 2.0
            )
            cap_stream = dcp_a2a_comm_hip._get_capture_stream(device)
            with torch.cuda.stream(cap_stream):
                _ = dcp_a2a_comm_hip.dcp_a2a_lse_reduce_or_fallback_hip(
                    static_out,
                    static_lse,
                    group,
                    is_lse_base_on_e=True,
                    comm_backend="a2a",
                )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap_stream):
                got = dcp_a2a_comm_hip.dcp_a2a_lse_reduce_or_fallback_hip(
                    static_out,
                    static_lse,
                    group,
                    is_lse_base_on_e=True,
                    comm_backend="a2a",
                )
            torch.cuda.synchronize()

            torch.manual_seed(900 + rank + batch_size)
            static_out.copy_(
                torch.randn((batch_size, 96, 512), dtype=torch.bfloat16, device=device)
            )
            static_lse.copy_(
                torch.randn((batch_size, 96), dtype=torch.float32, device=device) * 2.0
            )
            ref = dcp_a2a_lse_reduce(
                static_out, static_lse, group, is_lse_base_on_e=True, comm_backend="a2a"
            )
            got.zero_()
            torch.cuda.synchronize()

            if rank == 0:
                with torch.cuda.stream(masked_stream):
                    with dcp_a2a_comm_hip.dcp_a2a_replay_stream_scope_hip():
                        graph.replay()
                masked_stream.synchronize()
            else:
                with dcp_a2a_comm_hip.dcp_a2a_replay_stream_scope_hip():
                    graph.replay()
                torch.cuda.synchronize()

            cos = torch.nn.functional.cosine_similarity(
                ref.float().flatten(), got.float().flatten(), dim=0
            ).item()
            assert cos >= 0.999999, f"rank {rank} B={batch_size} replay cos={cos}"
            dist.barrier()
    finally:
        dcp_a2a_comm_hip.destroy_all_dcp_ll_comms_hip(group)
        if masked_ptr.value:
            hip.hipStreamDestroy(masked_ptr)
        dist.destroy_process_group()


def test_dcp_a2a_hip_masked_replay_matches_rccl() -> None:
    """8-rank MI355X regression: rank 0 replays on an 8-CU masked stream and matches RCCL."""
    import multiprocessing
    import socket
    import time

    from sglang.srt.utils import is_gfx95_supported

    if not (
        is_gfx95_supported() and torch.cuda.device_count() >= dcp_a2a_hip.WORLD_SIZE
    ):
        pytest.skip("needs eight gfx950 GPUs")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]

    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=_masked_replay_worker, args=(rank, port))
        for rank in range(dcp_a2a_hip.WORLD_SIZE)
    ]
    for proc in procs:
        proc.start()
    deadline = time.monotonic() + 180
    for proc in procs:
        proc.join(max(0, deadline - time.monotonic()))
    if any(proc.is_alive() for proc in procs):
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join()
        pytest.fail("masked replay test timed out")
    for rank, proc in enumerate(procs):
        assert proc.exitcode == 0, f"rank {rank} failed with exitcode {proc.exitcode}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
