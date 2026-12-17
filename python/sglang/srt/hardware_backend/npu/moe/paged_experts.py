"""Ascend W4A8 expert backing store and cross-layer staging area."""

import ctypes
import logging
import mmap
import weakref

import torch

logger = logging.getLogger(__name__)


def configure_paged_deepep(buffer):
    """Avoid the A3 hierarchical dispatch limit of 512 experts per group."""
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

    if not is_npu_arch22():
        return
    strategy = getattr(buffer, "low_latency_strategy", None)
    if strategy is None or strategy.get_name() != "ops":
        raise ValueError("Multi-node A3 paged experts require DEEP_USE_MODE=ops")
    # The Ascend DeepEP ops strategy shares comm_alg between dispatch and
    # combine. Its empty value selects fullmesh_v1 and the matching combine.
    strategy.comm_alg = ""
    logger.info("Using DeepEP fullmesh_v1 for multi-node A3 paged experts")


class HostPages:
    """Keep the exact post-load NZ storage, including the packed int4 order."""

    dtype = torch.uint8

    def __init__(self, packed):
        self.experts = packed.shape[0]
        self.nbytes = packed.nbytes
        self.device = packed.device
        if (
            self.device.type != "npu"
            or packed.storage_offset() != 0
            or packed.untyped_storage().nbytes() != self.nbytes
            or self.experts == 0
            or self.nbytes == 0
            or self.nbytes % (self.experts * 8192)
        ):
            raise ValueError(
                "Expected a dense NPU allocation with 8 KiB-aligned expert rows"
            )
        page = max(65536, mmap.PAGESIZE)
        size = (self.nbytes + page - 1) // page * page
        backing = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        addr = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(backing)))
        ptr = ctypes.c_void_p()
        acl = ctypes.CDLL("libascendcl.so")
        vp, sz, integer = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        acl.aclrtHostRegister.argtypes = (vp, sz, integer, ctypes.POINTER(vp))
        acl.aclrtHostUnregister.argtypes = (vp,)
        acl.aclrtMemcpy.argtypes = (vp, sz, vp, sz, integer)
        status = acl.aclrtHostRegister(addr, size, 0, ctypes.byref(ptr))
        if status or not ptr.value:
            raise RuntimeError(f"aclrtHostRegister({size}) failed: {status}")

        def release(_backing):
            acl.aclrtHostUnregister(addr)

        self._release = weakref.finalize(self, release, backing)
        # The NPU runtime may have been torn down by interpreter shutdown.
        self._release.atexit = False
        self.ptr = ptr.value
        try:
            torch.npu.synchronize(self.device)
            # ACL_MEMCPY_DEVICE_TO_HOST. Tensor.cpu() would undo FRACTAL_NZ.
            status = acl.aclrtMemcpy(addr, size, packed.data_ptr(), self.nbytes, 2)
            if status:
                raise RuntimeError(
                    f"aclrtMemcpy of packed expert table failed: {status}"
                )
        except Exception:
            self._release()
            raise

    def data_ptr(self):
        return self.ptr


class PagedW4A8:
    """Each local expert has one slot shared by all sequential MoE layers.

    Only dispatch recipients are resident during an invocation. A fixed local
    expert index preserves the DeepEP group list, including empty groups.
    Scales, offsets and compensation biases remain on the NPU per layer.
    """

    def __init__(self, layer):
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend
        from sglang.srt.layers.quantization.modelslim.modelslim import (
            ModelSlimFusedMoEMethod,
            ModelSlimW4A8Int8MoE,
        )
        from sglang.srt.runtime_context import get_exec

        cfg = get_exec().moe
        if not (
            isinstance(layer.quant_method, ModelSlimFusedMoEMethod)
            and isinstance(layer.w13_scheme, ModelSlimW4A8Int8MoE)
            and isinstance(layer.w2_scheme, ModelSlimW4A8Int8MoE)
            and get_moe_a2a_backend().is_deepep()
            and layer.moe_tp_size == 1
        ):
            raise ValueError(
                "NPU paged experts require ModelSlim W4A8, DeepEP and MoE TP=1"
            )
        if (
            cfg.paged_experts_enable_disk
            or cfg.paged_experts_host_memory_gb is not None
            or cfg.paged_experts_num_resident not in (None, "auto")
            or cfg.enable_eplb
            or cfg.ep_num_redundant_experts
            or get_exec().overlap.enable_two_batch_overlap
        ):
            raise ValueError(
                "NPU paged experts require automatic slots, host memory, static EP and serial MoE layers"
            )
        # The quantization config is shared by the layers of this model only.
        config = layer.quant_method.quantization_config
        if not hasattr(config, "_npu_expert_slots"):
            config._npu_expert_slots = {}
        self.slots = config._npu_expert_slots
        self.pages = {}

    def prepare(self, layer):
        # Load one projection at a time through the native ModelSlim converter.
        for prefix in ("w13", "w2"):
            name = f"{prefix}_weight"
            raw = getattr(layer, name)
            if raw.device.type != "cpu" or prefix in self.pages:
                raise RuntimeError("Paged W4A8 requires a fresh CPU checkpoint tensor")
            setattr(
                layer, name, torch.nn.Parameter(raw.detach().npu(), requires_grad=False)
            )
            del raw
            getattr(layer, f"{prefix}_scheme").process_weights_after_loading(layer)
            packed = getattr(layer, name)
            self.pages[prefix] = HostPages(packed)
            key = (prefix, packed.device, packed.dtype, packed.shape)
            setattr(layer, name, self.slots.setdefault(key, packed))
            del packed
        if layer.moe_ep_rank == 0 and (layer.layer_id <= 2 or layer.layer_id % 10 == 0):
            logger.info(
                "Paged W4A8 layer=%d local_experts=%d mapped_mib=%.1f shared_buffers=%d",
                layer.layer_id,
                layer.num_local_experts,
                sum(p.nbytes for p in self.pages.values()) / 2**20,
                len(self.slots),
            )

    def page_in(self, quant_info, counts, group_list_type):
        from sglang.kernels.ops.moe.npu_paged_experts import npu_page_active

        if group_list_type != 1:
            raise ValueError("Expected DeepEP per-expert token counts")
        npu_page_active(self.pages["w13"], quant_info.w13_weight, counts)
        npu_page_active(self.pages["w2"], quant_info.w2_weight, counts)
