"""Hy4-flash Engram rows read through a registered host mapping must equal the rows of
the same device table, eagerly and in a CUDA graph replayed on new hash ids."""

import sys

import pytest
import torch

from sglang.kernels.ops.embeddings.hy4_flash_engram import hy4_flash_engram_lookup
from sglang.srt.arg_groups.engram_config import EngramReplication
from sglang.srt.layers.engram import _HostTable
from sglang.srt.utils.device import tensor_from_pointer
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

HEAD_START, HEADS, HASH_COLS = 2, 8, 12
# _HostTable pins its pages for the process lifetime; a freed mapping stays registered.
_LIVE_TABLES: list[_HostTable] = []


def _host_mapped(table: torch.Tensor) -> torch.Tensor:
    nbytes = table.numel() * table.element_size()
    host = _HostTable(EngramReplication.NONE, nbytes, "test_hy4_engram", None)
    _LIVE_TABLES.append(host)
    host.bytes.view(table.dtype).view(table.shape).copy_(table)
    mapped = tensor_from_pointer(
        host.device_ptr,
        nbytes,
        shape=tuple(table.shape),
        dtype=table.dtype,
        device_id=torch.cuda.current_device(),
    )
    return mapped


@pytest.mark.parametrize("rows,dim", [(100_003, 96), (4_096, 128)])
@pytest.mark.parametrize("fp8", [False, True])
def test_host_mapped_lookup_matches_device_table(rows, dim, fp8):
    torch.manual_seed(0)
    table = torch.randn(rows, dim, dtype=torch.bfloat16)
    scale, device_scale = None, None
    if fp8:
        # FP8 tables carry one bf16 scale per row.
        table = table.to(torch.float8_e4m3fn)
        scale = torch.rand(rows, dtype=torch.bfloat16) + 0.5
        scale = _host_mapped(scale)
        device_scale = scale.clone()
    mapped = _host_mapped(table)
    device = mapped.clone()
    gamma = torch.randn(HEADS, dim, dtype=torch.bfloat16, device="cuda")

    def _lookup(hashes, table, scale):
        return hy4_flash_engram_lookup(
            hashes, HEAD_START, HEADS, 0, table, scale, gamma
        )

    for tokens in (1, 7, 4096):
        hashes = torch.randint(
            0, rows, (tokens, HASH_COLS), dtype=torch.int32, device="cuda"
        )
        hashes[0, HEAD_START] = -1  # padding id: a zero row
        actual = _lookup(hashes, mapped, scale)
        assert torch.equal(actual, _lookup(hashes, device, device_scale))
        assert not actual[0, :dim].any()
        idx = hashes[:, HEAD_START : HEAD_START + HEADS].long().clamp(0, rows - 1)
        assert torch.equal(mapped[idx].view(torch.uint8), device[idx].view(torch.uint8))

    hashes = torch.randint(0, rows, (64, HASH_COLS), dtype=torch.int32, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _lookup(hashes, mapped, scale)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _lookup(hashes, mapped, scale)
    hashes.copy_(torch.randint(0, rows, hashes.shape, dtype=torch.int32, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, _lookup(hashes, device, device_scale))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
