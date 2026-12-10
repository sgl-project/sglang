"""The SM-table probe of ``locality.sm_table``: one CTA per SM (each asks for an SM's whole shared memory, so no two
share an SM); thread 0 reads its SM id and times a chain of dependent loads from each die's memory."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64


class _Probe:
    def __init__(self, hops: int, slot: int):
        self.hops = hops
        self.slot = slot

    @cute.jit
    def __call__(
        self,
        b0: cute.Pointer,
        b1: cute.Pointer,
        out: cute.Pointer,
        grid: Int32,
        smem: Int32,
        stream,
    ):
        self.kernel(b0, b1, out).launch(
            grid=[grid, 1, 1], block=[32, 1, 1], smem=smem, stream=stream
        )

    @cute.kernel
    def kernel(self, b0: cute.Pointer, b1: cute.Pointer, out: cute.Pointer):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if tidx == 0:
            sm = cute.arch.smid()
            o = out.toint() + Int64(bidx) * 24
            # a 128-byte line of its own per SM (977 is odd: distinct lines for 512 SMs)
            line = Int64((sm * 977) % (self.slot // 128)) * 128
            for k in cutlass.range_constexpr(2):
                base = b0.toint() if k == 0 else b1.toint()
                p = Int64(base) + line
                t0 = cute.arch.clock64()
                for _ in cutlass.range(self.hops, unroll=1):
                    p = cute.arch.load(
                        cute.make_ptr(
                            Int64, p, cute.AddressSpace.gmem, assumed_align=8
                        ),
                        Int64,
                        cop="cg",
                    )
                t1 = cute.arch.clock64()
                # the chain's last address keeps the loads (never 1)
                t = t1 - t0 + Int64(p == Int64(1))
                cute.arch.store(
                    cute.make_ptr(
                        Int64, o + 8 + 8 * k, cute.AddressSpace.gmem, assumed_align=8
                    ),
                    t,
                )
            cute.arch.store(
                cute.make_ptr(Int64, o, cute.AddressSpace.gmem, assumed_align=8),
                Int64(sm),
            )


_COMPILED: dict = {}


def probe_latency(b0, b1, ctas: int, hops: int, slot: int):
    """``(sm, cycles over die 0's buffer, cycles over die 1's)`` of each of ``ctas`` CTAs (``locality._chain`` buffers);
    synchronizes the device."""
    import torch
    import cuda.bindings.driver as cuda

    dev = b0.device
    out = torch.full((ctas, 3), -1, dtype=torch.int64, device=dev)
    smem = torch.cuda.get_device_properties(dev).shared_memory_per_block_optin
    stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)

    def ptr(t):
        return cute.runtime.make_ptr(
            Int64, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        )

    key = (dev.index, hops, slot)
    if key not in _COMPILED:
        op = _Probe(hops, slot)
        _COMPILED[key] = cute.compile(
            op, ptr(b0), ptr(b1), ptr(out), Int32(ctas), Int32(smem), stream
        )
    _COMPILED[key](ptr(b0), ptr(b1), ptr(out), Int32(ctas), Int32(smem), stream)
    torch.cuda.synchronize(dev)
    rows = out.tolist()
    return [(r[0], r[1] / hops, r[2] / hops) for r in rows if r[0] >= 0]
