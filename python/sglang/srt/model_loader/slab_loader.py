"""Stage FusedMoE weight loads in pinned host mirrors and copy each param to the GPU once (SGLANG_Q38_LOAD_SLAB=1).

While active, a CPU->CUDA ``copy_`` whose destination is a view of a large FusedMoE parameter is written
into a pinned host mirror of that parameter instead; a mirror whose every element was written goes to the
GPU in one copy, the rest copy their written regions at ``close()``. Mirrors are pooled by shape and freed
at ``close()``.
"""

import logging

import torch

logger = logging.getLogger(__name__)

_MIN_BYTES = 1 << 20


class SlabLoader:
    def __init__(self, model):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        self.params = {}
        for mod in model.modules():
            if not isinstance(mod, FusedMoE):
                continue
            for p in mod.parameters(recurse=False):
                d = p.data
                if d.is_cuda and d.is_contiguous() and d.numel() * d.element_size() >= _MIN_BYTES:
                    self.params[d.untyped_storage().data_ptr()] = d
        self.open = {}  # storage ptr -> [mirror, written elements, [(dst view, mirror view)]]
        self.pool = {}
        self.pinned = self.peak = 0
        self.n_slab = self.n_partial = 0
        self.orig = torch.Tensor.copy_
        slab = self

        def copy_(dst, src, non_blocking=False):
            if src.device.type == "cpu" and dst.device.type == "cuda" and src.dtype == dst.dtype and src.shape == dst.shape:
                p = slab.params.get(dst.untyped_storage().data_ptr())
                if p is not None:
                    slab._stage(p, dst, src)
                    return dst
            return slab.orig(dst, src, non_blocking)

        torch.Tensor.copy_ = copy_

    def _mirror(self, p):
        key = (tuple(p.shape), p.dtype)
        free = self.pool.get(key)
        if free:
            return free.pop()
        m = torch.empty(p.shape, dtype=p.dtype, pin_memory=True)
        self.pinned += m.numel() * m.element_size()
        self.peak = max(self.peak, self.pinned)
        return m

    def _stage(self, p, dst, src):
        ptr = dst.untyped_storage().data_ptr()
        ent = self.open.get(ptr)
        if ent is None:
            ent = self.open[ptr] = [self._mirror(p), 0, []]
        m = ent[0]
        hv = torch.as_strided(m, dst.size(), dst.stride(), dst.storage_offset() - p.storage_offset())
        self.orig(hv, src)
        ent[1] += dst.numel()
        ent[2].append((dst, hv))
        if ent[1] >= p.numel():
            self.orig(p, m)
            self.n_slab += 1
            self._retire(ptr, p)

    def _retire(self, ptr, p):
        m = self.open.pop(ptr)[0]
        self.pool.setdefault((tuple(p.shape), p.dtype), []).append(m)

    def close(self):
        torch.Tensor.copy_ = self.orig
        for ptr in list(self.open):
            p = self.params[ptr]
            for dst, hv in self.open[ptr][2]:
                self.orig(dst, hv)
            self.n_partial += 1
            self._retire(ptr, p)
        torch.cuda.synchronize()
        self.pool.clear()
        empty = getattr(torch._C, "_host_emptyCache", None)
        if empty is not None:
            empty()
        logger.info(
            "Slab loader: %d params in one copy, %d partial, peak pinned %.2f GB (freed%s)",
            self.n_slab, self.n_partial, self.peak / 1e9, "" if empty else ", host cache not emptied",
        )
