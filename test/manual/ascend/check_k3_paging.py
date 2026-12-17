"""Replay changing expert counts with packed NZ weights on a single A3 die."""

import ctypes

import torch
import torch_npu

from sglang.kernels.ops.moe.npu_paged_experts import npu_page_active
from sglang.srt.hardware_backend.npu.moe.paged_experts import HostPages


def raw_bytes(tensor):
    # Packed int4 uses int32 containers. ND conversion of NZ int32 is unsupported.
    out = torch.empty(tensor.nbytes, dtype=torch.uint8)
    copy = ctypes.CDLL("libascendcl.so").aclrtMemcpy
    copy.argtypes = (
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    )
    torch.npu.synchronize()
    assert copy(out.data_ptr(), out.nbytes, tensor.data_ptr(), out.nbytes, 2) == 0
    return out.view(tensor.shape[0], -1)


def test_pages(rows=128, cols=128):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(7)
    ref = torch.randint(-128, 127, (4, rows, cols), dtype=torch.int8)

    def pack(x):
        return torch_npu.npu_format_cast(x.npu(), 29).view(torch.int32).contiguous()

    packed = pack(ref)
    slots = pack(torch.zeros_like(ref))
    print("shape", packed.shape, "format", torch_npu.get_npu_format(packed), flush=True)
    host = HostPages(packed)
    counts = torch.zeros(4, dtype=torch.int64, device="npu")
    npu_page_active(host, slots, counts)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        npu_page_active(host, slots, counts)
    expected = torch.zeros_like(ref)
    for c in ([0, 2, 0, 3], [1, 0, 0, 0], [0] * 4, [1] * 4):
        counts.copy_(torch.tensor(c))
        graph.replay()
        torch.npu.synchronize()
        mask = torch.tensor(c) > 0
        expected[mask] = ref[mask]
        actual = raw_bytes(slots)
        torch.testing.assert_close(actual, raw_bytes(pack(expected)), rtol=0, atol=0)
        print("replay exact", c, flush=True)


if __name__ == "__main__":
    test_pages()
    test_pages(3584, 3072)
    test_pages(3072, 1792)
