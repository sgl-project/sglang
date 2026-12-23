import os
import unittest

import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.quick_all_reduce import (
    QuickAllReduce,
    aiter_built_flydsl,
)
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, run_distributed_test

register_amd_ci(est_time=120, suite="base-c-test-large-8-gpu-amd-mi35x")


def _check_dispatcher(
    group: dist.ProcessGroup, device: torch.device, *, expect_flydsl: bool
) -> None:
    quick_reduce = QuickAllReduce(group=group, device=device)
    try:
        # aiter reads its env at import, so import it only after SGLang built the dispatcher.
        from aiter.dist.device_communicators.quick_all_reduce import (
            QuickAllReduce as AiterQuickAllReduce,
        )

        assert isinstance(quick_reduce._flydsl_int4, AiterQuickAllReduce)
        assert not quick_reduce.disabled
        # SGLang logs the kernel from these aiter fields; a rename in aiter must fail here.
        if expect_flydsl:
            assert aiter_built_flydsl(quick_reduce._flydsl_int4)

        rank = dist.get_rank(group=group)
        world_size = dist.get_world_size(group=group)
        inp = torch.full((4 << 20,), rank + 1, dtype=torch.bfloat16, device=device)
        assert quick_reduce.should_quick_allreduce(inp)
        out = quick_reduce.quick_all_reduce(inp)
        torch.cuda.synchronize()
        expected = torch.full_like(inp, world_size * (world_size + 1) // 2)
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=0)
    finally:
        quick_reduce.close()
    assert quick_reduce._flydsl_int4 is None


def _run_dispatcher_test(rank: int) -> None:
    os.environ["SGLANG_USE_AITER_FLYDSL_QUICK_REDUCE"] = "1"
    os.environ["ROCM_QUICK_REDUCE_QUANTIZATION"] = "INT4"
    os.environ["ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB"] = "64"
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    _check_dispatcher(dist.group.WORLD, device, expect_flydsl=True)
    # A second group in the same process, as attention TP next to TP: aiter is already imported.
    pairs = [dist.new_group([0, 1]), dist.new_group([2, 3])]
    _check_dispatcher(pairs[rank // 2], device, expect_flydsl=False)


class TestQuickAllReduceAiterDispatcher(CustomTestCase):
    @unittest.skipUnless(
        is_gfx95_supported() and torch.cuda.device_count() >= 4,
        "SGLang builds aiter's QuickAllReduce dispatcher on gfx950 only",
    )
    def test_sglang_runs_the_real_aiter_dispatcher(self):
        """SGLang calls aiter's dispatcher directly, so a renamed field or method there must fail here."""
        run_distributed_test(_run_dispatcher_test, world_size=4, backend="gloo")


if __name__ == "__main__":
    unittest.main()
