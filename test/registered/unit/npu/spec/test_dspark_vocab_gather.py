"""Check the TP vocabulary gather used by DSpark on NPU."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.distributed.device_communicators import vocab_gather as vg
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=3, suite="extra-a-test-npu")


@pytest.mark.parametrize(
    "device, prefer_nvlink", [("npu", True), ("npu", False), ("cuda", False)]
)
def test_collective_gather_skips_nvlink(device, prefer_nvlink):
    group = SimpleNamespace(
        world_size=8, device=SimpleNamespace(type=device), all_gather=Mock()
    )
    with patch.object(vg, "_nvlink_lease") as lease:
        gather = vg.make_vocab_gather(group, local_width=4, prefer_nvlink=prefer_nvlink)
    lease.assert_not_called()
    local = torch.empty(2, 4)
    assert gather(local) is group.all_gather.return_value
    group.all_gather.assert_called_once_with(local, dim=-1)
    gather.gather_stacked(local)
    group.all_gather.assert_called_with(local, dim=0)


@pytest.mark.parametrize("has_lease", [True, False])
def test_cuda_gather_uses_available_nvlink_lease(has_lease):
    group = SimpleNamespace(world_size=8, device=torch.device("cuda"))
    with (
        patch.object(
            vg, "_nvlink_lease", return_value=object() if has_lease else None
        ) as lease,
        patch.object(vg, "NVLinkVocabGather") as nvlink,
    ):
        gather = vg.make_vocab_gather(group, local_width=4, symm_rows=0)
    lease.assert_called_once()
    if has_lease:
        assert gather is nvlink.return_value
    else:
        assert isinstance(gather, vg.NcclVocabGather)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
