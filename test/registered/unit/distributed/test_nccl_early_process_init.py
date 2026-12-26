import types
import unittest
from unittest.mock import patch

from sglang.srt.distributed import bootstrap
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class _FakeNccl:
    calls: list = []

    def ncclGetUniqueId(self):
        return "uid"

    def ncclCommInitRank(self, world_size, unique_id, rank):
        _FakeNccl.calls.append((world_size, unique_id, rank))
        return f"comm{len(_FakeNccl.calls)}"


class TestNcclEarlyProcessInit(CustomTestCase):
    """A multi-rank CUDA rank creates one single-rank NCCL communicator before
    WORLD and keeps it; nothing else (one rank, another device, another backend,
    ROCm, the switch off) creates any."""

    def setUp(self):
        _FakeNccl.calls = []
        bootstrap._NCCL_PROCESS_STATE_COMM = None
        self.addCleanup(setattr, bootstrap, "_NCCL_PROCESS_STATE_COMM", None)

    def _run(
        self,
        *,
        tp=8,
        pp=1,
        ep=8,
        device="cuda",
        backend="nccl",
        rocm=False,
        on=True,
        times=1,
    ):
        parallel = types.SimpleNamespace(tp_size=tp, pp_size=pp, moe_ep_size=ep)
        wrapper = types.SimpleNamespace(NCCLLibrary=_FakeNccl)
        with (
            envs.SGLANG_NCCL_EARLY_PROCESS_INIT.override(on),
            patch.object(bootstrap, "get_parallel", return_value=parallel),
            patch.object(bootstrap.current_platform, "is_rocm", return_value=rocm),
            patch.dict(
                "sys.modules",
                {"sglang.srt.distributed.device_communicators.pynccl_wrapper": wrapper},
            ),
        ):
            for _ in range(times):
                bootstrap._init_nccl_process_state(device=device, backend=backend)
        return list(_FakeNccl.calls)

    def test_multi_rank_cuda_rank_creates_one_single_rank_communicator(self):
        self.assertEqual(self._run(times=2), [(1, "uid", 0)])
        self.assertEqual(bootstrap._NCCL_PROCESS_STATE_COMM, "comm1")

    def test_no_communicator_where_no_nccl_communicator_follows(self):
        for kwargs in (
            dict(tp=1, ep=1),
            dict(device="cpu"),
            dict(backend="mooncake"),
            dict(rocm=True),
            dict(on=False),
        ):
            with self.subTest(**kwargs):
                _FakeNccl.calls = []
                self.assertEqual(self._run(**kwargs), [])

    def test_pipeline_only_ranks_still_create_it(self):
        self.assertEqual(self._run(tp=1, pp=2, ep=1), [(1, "uid", 0)])


if __name__ == "__main__":
    unittest.main()
