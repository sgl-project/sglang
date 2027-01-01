import functools
import logging
import sys
import threading
from enum import IntEnum
from inspect import signature
from typing import TYPE_CHECKING, Callable, Optional

import torch

from sglang.srt.arg_groups.model_override_base import (
    model_config_of,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Phase, with_phase
from sglang.srt.utils import get_npu_memory_capacity, is_npu

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)
_is_npu = is_npu()
indexer_weight_stream = None
gva_is_inited = False


def is_npu_op_supported(operator: Callable) -> bool:
    """Check whether the default implementation is registered on this NPU."""
    from sgl_kernel_npu.operators.utils.registry import (
        UnsupportedGenerationError,
        get_impl,
    )

    try:
        get_impl(operator, "auto")
    except UnsupportedGenerationError:
        return False
    return True


def _is_npu_arch(arch: int) -> bool:
    if not is_npu():
        return False

    try:
        import acl

        arch_id, ret = acl.rt.get_device_info(0, 601)
    except Exception:
        pass
    else:
        if ret == 0:
            return arch_id == arch

    # The kernel registry also recognizes SoC families when ACL lacks attribute 601.
    from sgl_kernel_npu.operators.utils.generation import get_hardware

    return get_hardware().arch_id == arch


@functools.lru_cache(maxsize=1)
def is_npu_arch22() -> bool:
    """Whether the runtime is on NPU architecture 22 (Atlas A2/A3)."""
    return _is_npu_arch(2201)


@functools.lru_cache(maxsize=1)
def is_npu_arch35() -> bool:
    """Whether the runtime is on NPU architecture 35."""
    return _is_npu_arch(3510)


@functools.lru_cache(maxsize=2)
def get_grouped_matmul_swiglu_quant(*, require_w4a8: bool) -> Optional[Callable]:
    """Find the opted-in fused GMM operator for the requested weight format."""
    if not envs.SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT.get() or not is_npu_arch22():
        return None
    try:
        import sgl_kernel_npu
    except ImportError:
        return None

    manifest = getattr(sgl_kernel_npu, "_manifest", {})
    native_ops = manifest.get("operators_by_type", {}).get("cann", ())
    if "grouped_matmul_swiglu_quant" not in native_ops and not any(
        "sgl_grouped_matmul_swiglu_quant" in item.get("ops", ())
        for item in manifest.get("third_party", ())
    ):
        return None
    from sgl_kernel_npu.operators.moe import grouped_matmul_swiglu_quant

    # The first version of this operator only supports W8A8.
    if (
        require_w4a8
        and "weight_assist_matrix"
        not in signature(grouped_matmul_swiglu_quant).parameters
    ):
        return None
    return grouped_matmul_swiglu_quant


# SoC version reported by Ascend 950 (Atlas A5) devices; later aclnn-only
# SoCs report higher values and share the same capability gates.
ASCEND_950_SOC_VERSION = 260


def is_ascend_950() -> bool:
    """Whether the runtime SoC is Ascend 950 (Atlas A5) or a later aclnn-only SoC.

    The SoC query initializes NPU state, so this must not be called before
    device selection (see the deferred setup in ``init_npu_backend``).
    """
    if not _is_npu:
        return False
    from torch_npu.npu._backends import get_soc_version

    return get_soc_version() >= ASCEND_950_SOC_VERSION


def use_npu_arch35_mxfp8_wo_a(
    quant_config, wo_a_keeps_quant_config: Optional[bool] = None
) -> bool:
    """Whether wo_a runs the native NPU arch35 MXFP8 GEMM.

    Only for serialized DeepSeek block-FP8 checkpoints — those are the ones
    ``Fp8LinearMethod.process_weights_after_loading`` can reinterpret into the
    NPU arch35 MXFP8 scale layout.
    """
    if (
        wo_a_keeps_quant_config is False
        or not _is_npu
        or not is_npu_arch35()
        or quant_config is None
        or not getattr(quant_config, "is_checkpoint_fp8_serialized", False)
    ):
        return False
    weight_block_size = getattr(quant_config, "weight_block_size", None)
    return tuple(weight_block_size or ()) == (128, 128)


class NPUACLFormat(IntEnum):
    ACL_FORMAT_UNDEFINED = -1
    ACL_FORMAT_ND = 2
    ACL_FORMAT_FRACTAL_NZ = 29


def _call_once(fn: Callable):

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if getattr(fn, "_has_been_called", False):
            logger.debug("Function {} has already been called.", fn.__name__)
            return

        fn._has_been_called = True
        return fn(*args, **kwargs)

    return wrapper


def set_default_server_args(args: "ServerArgs"):
    """
    Set default server arguments for NPU backend.
    """

    cfg = resolving_view(args)

    # NPU only works with "ascend" attention backend for now
    declare_resolution(
        args,
        "set_default_server_args",
        attention_backend="ascend",
    )
    declare_resolution(
        args,
        "set_default_server_args",
        prefill_attention_backend="ascend",
    )
    declare_resolution(
        args,
        "set_default_server_args",
        decode_attention_backend="ascend",
    )
    if cfg.page_size is None:
        declare_resolution(
            args,
            "set_default_server_args",
            page_size=128,
        )

    # NPU memory settings
    npu_mem = get_npu_memory_capacity()
    if npu_mem <= 32 * 1024:
        # Ascend 910B4,910B4_1
        # (chunked_prefill_size 4k, max_bs 16 if tp < 4 else 64)
        if cfg.chunked_prefill_size is None:
            declare_resolution(
                args,
                "set_default_server_args",
                chunked_prefill_size=4 * 1024,
            )
        if cfg.cuda_graph_config.decode.max_bs is None:
            if cfg.tp_size < 4:
                declare_resolution(
                    args,
                    "set_default_server_args",
                    cuda_graph_config=with_phase(
                        cfg.cuda_graph_config,
                        Phase.DECODE,
                        max_bs=16,
                    ),
                )
            else:
                declare_resolution(
                    args,
                    "set_default_server_args",
                    cuda_graph_config=with_phase(
                        cfg.cuda_graph_config,
                        Phase.DECODE,
                        max_bs=64,
                    ),
                )
    elif npu_mem <= 64 * 1024:
        # Ascend 910B1,910B2,910B2C,910B3,910_9391,910_9392,910_9381,910_9382,910_9372,910_9362
        # (chunked_prefill_size 8k, max_bs 64 if tp < 4 else 256)
        if cfg.chunked_prefill_size is None:
            declare_resolution(
                args,
                "set_default_server_args",
                chunked_prefill_size=8 * 1024,
            )
        if cfg.cuda_graph_config.decode.max_bs is None:
            if cfg.tp_size < 4:
                declare_resolution(
                    args,
                    "set_default_server_args",
                    cuda_graph_config=with_phase(
                        cfg.cuda_graph_config,
                        Phase.DECODE,
                        max_bs=64,
                    ),
                )
            else:
                declare_resolution(
                    args,
                    "set_default_server_args",
                    cuda_graph_config=with_phase(
                        cfg.cuda_graph_config,
                        Phase.DECODE,
                        max_bs=256,
                    ),
                )

    # NPU does not support CustomAllReduce
    declare_resolution(
        args,
        "set_default_server_args",
        disable_custom_all_reduce=True,
    )

    # Backup-only decode retraction also builds a HiCache host pool. The
    # inferred backend is resolved later, once the device KV pool exists.
    if (
        cfg.enable_hierarchical_cache
        or cfg.disaggregation_decode_enable_offload_kvcache
        or (
            cfg.disaggregation_mode == "decode"
            and cfg.disaggregation_decode_retraction_backup in (None, "host_pool")
        )
    ):
        declare_resolution(
            args,
            "set_default_server_args",
            hicache_io_backend="kernel_ascend",
        )
        from sglang.srt.configs.model_config import is_deepseek_v4

        # DSV4 and MLA require their own host layouts; other models use direct pages.
        if is_deepseek_v4(model_config_of(args).hf_config):
            declare_resolution(
                args,
                "set_default_server_args",
                hicache_mem_layout=(
                    "layer_first"
                    if cfg.hicache_mem_layout == "layer_first"
                    else "page_first"
                ),
            )
        elif use_mla_backend(args):
            declare_resolution(
                args,
                "set_default_server_args",
                hicache_mem_layout=(
                    "layer_first_kv_split"
                    if cfg.hicache_mem_layout in ("layer_first", "layer_first_kv_split")
                    else "page_first_kv_split"
                ),
            )
        else:
            declare_resolution(
                args,
                "set_default_server_args",
                hicache_mem_layout="page_first_direct",
            )


def _with_npu_models(init_runtime):
    init_once = _call_once(init_runtime)

    @functools.wraps(init_runtime)
    def initialize():
        init_once()
        # ModelRunner imports this module before the worker publishes its
        # config. Parallel bootstrap calls us again with the target selected.
        from sglang.srt.runtime_context import (
            get_context,
            get_exec,
            process_model_config,
        )

        if (
            get_context().is_config_namespace_published("exec")
            and get_exec().kernel.attention_backend == "dsv4"
        ):
            from sglang.srt.hardware_backend.npu.dsv4.bf16_weights import (
                maybe_configure_bf16,
            )

            maybe_configure_bf16(process_model_config())

    return initialize


@_with_npu_models
def init_npu_backend():
    """
    Initialize the process runtime once and register worker models when configured.
    """

    assert _is_npu, "NPU backend initialization called on non-NPU device."

    try:
        import sgl_kernel_npu  # noqa: F401
    except ImportError as e:
        logger.warning("NPU sgl-kernel-npu package unavailable: %s", e)

    import torch_npu

    def register_dsv41_vendor_ops():
        if is_npu_arch35():
            try:
                import cann_ops_transformer  # noqa: F401
            except ImportError as e:
                logger.warning("DeepSeek-V4.1 A5 operator extension unavailable: %s", e)

    # The A3 bundle registers overlapping Torch schemas (e.g. sparse_flash_mla).
    # Don't register them again through the standalone CANN wheel.
    # Select A5's vendor bindings after device selection. A3 uses sgl-kernel-npu.
    torch_npu.npu._lazy_call(register_dsv41_vendor_ops)

    # These imports lead to unpredictable behavior in diffusion models
    # and a significant reduction in performance.
    if "sglang.multimodal_gen" not in sys.modules:
        from torch_npu.contrib import transfer_to_npu  # noqa: F401

        # Re-mock torch.cuda.is_available cuz transfer_to_npu mocks it True
        torch.cuda.is_available = lambda: False
        torch.cuda.get_device_capability = lambda device=None: (0, 0)

        def configure_internal_format():
            if not is_ascend_950():
                torch_npu.npu.config.allow_internal_format = True

        # The SoC query initializes NPU state; defer it until device selection.
        torch_npu.npu._lazy_call(configure_internal_format)
    torch_npu.npu.set_compile_mode(jit_compile=False)

    # Register the expert format and runner contract before MoE layer construction.
    from sglang.srt.hardware_backend.npu.moe import paged_experts  # noqa: F401


def _is_nz_aligned(tensor: torch.Tensor) -> bool:
    """Check whether the last two dims satisfy FRACTAL_NZ alignment rules.

    A fractal tile is 16 rows by 32 bytes (the C0_32 in the op's error strings),
    so the row rule is always k % 16 and the column rule is 32 // itemsize:

      BF16 / FP16  : k % 16 == 0  and  n % 16 == 0
      INT8 / FP8   : k % 16 == 0  and  n % 32 == 0
      INT4         : k % 16 == 0  and  n % 64 == 0

    Unlisted dtypes fall through to True: this is a cheap pre-filter for known
    bad combinations, not an authority — the op itself is.
    """
    if tensor.dim() < 2:
        return False
    k, n = tensor.shape[-2], tensor.shape[-1]
    if tensor.dtype in (torch.bfloat16, torch.float16):
        return k % 16 == 0 and n % 16 == 0
    if tensor.dtype in (torch.int8, torch.float8_e4m3fn):
        # e4m3 is single-byte like int8, so it shares the column rule. Reached
        # only by the MXFP8 MoE weights; the packed-FP4 callers pass
        # customize_dtype and return before this check.
        return k % 16 == 0 and n % 32 == 0
    if tensor.dtype in (torch.uint8, torch.int32):
        # INT4 is typically packed into uint8/int32; be conservative
        return k % 16 == 0 and n % 64 == 0
    return True


def npu_format_cast(
    tensor: torch.Tensor,
    acl_format: NPUACLFormat = NPUACLFormat.ACL_FORMAT_FRACTAL_NZ,
    *,
    customize_dtype=None,
    input_dtype=None,
) -> torch.Tensor:
    """
    Cast a tensor to a specific NPU ACL format.

    Args:
        tensor (torch.Tensor): The input tensor.
        acl_format (NPUACLFormat): The target NPU ACL format.
        customize_dtype / input_dtype: packed-FP4 unpack kwargs (e.g.
            ``customize_dtype=torch.float8_e4m3fn``,
            ``input_dtype=torch.float4_e2m1fn_x2``). When either is set the unpack
            kwargs are forwarded to the op and the ``_is_nz_aligned`` ND fallback
            is skipped to preserve those callers' explicit unpack/NZ contract.
            This does not imply that every FP4 GMM requires NZ; W4A4 uses a
            separate packed-byte storage contract.

    Returns:
        torch.Tensor: The tensor cast to the specified NPU ACL format.
    """

    if not _is_npu:
        return tensor

    if envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT.get():
        return tensor

    if tensor.device == torch.device("cpu"):
        logger.warning_once(
            "Warning: The conversion from 'ND' to 'NZ' does not work on the CPU. "
            "Please disable offloading, otherwise the performance will be "
            "significantly reduced. --dit-cpu-offload false"
        )
        return tensor

    # Skip format cast for meta tensors (used in offloader)
    if tensor.device.type == "meta":
        return tensor

    # Forward explicit packed-FP4 unpack kwargs without the _is_nz_aligned
    # fallback: these callers must not silently lose their requested layout.
    if customize_dtype is not None or input_dtype is not None:
        from sgl_kernel_npu.operators.data_move import format_cast

        return format_cast(
            tensor,
            int(acl_format),
            customize_dtype=customize_dtype,
            input_dtype=input_dtype,
        )

    if acl_format == NPUACLFormat.ACL_FORMAT_FRACTAL_NZ and not _is_nz_aligned(tensor):
        k, n = tensor.shape[-2], tensor.shape[-1]
        logger.warning_once(
            "Skipping FRACTAL_NZ format cast: tensor shape (%d, %d) dtype %s "
            "is not aligned to NZ requirements. Falling back to 'ND' format, "
            "which may reduce NPU performance.",
            k,
            n,
            tensor.dtype,
        )
        return tensor

    from sgl_kernel_npu.operators.data_move import format_cast

    return format_cast(tensor, acl_format.value)


_NZ_CLONE_LIMIT_BYTES = 64 * 1024 * 1024
_NZ_EXPERT_WRITE_LOCK = threading.Lock()


def _nz_expert_blocks(full: torch.Tensor, first: int, end: int) -> torch.Tensor:
    """Borrow complete expert blocks with an independent NZ descriptor."""
    import torch_npu

    storage = full.untyped_storage()
    physical = torch.ops.npu.get_storage_size(full)
    if (
        physical < full.numel()
        or physical % len(full)
        or physical * full.element_size() > storage.nbytes()
    ):
        raise ValueError("Invalid physical storage size for Ascend NZ experts")
    expert_bytes = physical // len(full) * full.element_size()
    return torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(
        dict(
            dtype=full.dtype,
            size=(end - first, *full.shape[1:]),
            stride=full.stride(),
            storage_offset=0,
            npu_format=NPUACLFormat.ACL_FORMAT_FRACTAL_NZ.value,
        ),
        storage[first * expert_bytes : end * expert_bytes],
    )


def _nz_expert_window(dst: torch.Tensor) -> torch.Tensor:
    """Restrict NZ conversion to this window of complete expert blocks."""
    import torch_npu

    storage = dst.untyped_storage()
    full = torch_npu._C._tensor_construct_from_storage(storage)
    # Keep the original view unless the physical expert boundaries are known.
    if (
        full.ndim != 3
        or len(full) == len(dst)
        or full.dtype != dst.dtype
        or not full.is_contiguous()
        or full.stride() != dst.stride()
        or full.size(2) != dst.size(2)
        or not full.numel()
        or full.stride(0) != full.size(1) * full.size(2)
    ):
        return dst

    # Offsets count logical elements, while NZ storage may include padding.
    first, offset = divmod(dst.storage_offset(), full.stride(0))
    row, col = divmod(offset, full.size(2))
    end = first + len(dst)
    if col or end > len(full) or row + dst.size(1) > full.size(1):
        return dst

    try:
        window = _nz_expert_blocks(full, first, end)
    except ValueError:
        return dst
    window = window.narrow(1, row, dst.size(1))
    logger.info_once("Using expert-windowed NZ conversion for MoE w13 weight updates.")
    return window


def _load_cpu_bf16_nz_experts(
    dst: torch.Tensor,
    src: torch.Tensor,
    shard_dim: int,
    *,
    is_w13: bool = False,
) -> None:
    import torch_npu
    from sgl_kernel_npu.operators.data_move import format_cast

    full = torch_npu._C._tensor_construct_from_storage(dst.untyped_storage())
    count = dst.size(0) if dst.ndim == 3 else 1
    if (
        full.ndim != 3
        or full.dtype != dst.dtype
        or not full.is_contiguous()
        or not full.numel()
        or full.stride(0) != full.size(1) * full.size(2)
        or dst.stride() != full.stride()[-dst.ndim :]
    ):
        raise ValueError("Expected a slice of a contiguous Ascend NZ expert stack")
    # Tensor offsets are logical; expert block offsets in storage may include padding.
    first, offset = divmod(dst.storage_offset(), full.stride(0))
    row, col = divmod(offset, full.size(2))
    rows, cols = dst.shape[-2:]
    if (
        first + count > full.size(0)
        or row + rows > full.size(1)
        or col + cols > full.size(2)
    ):
        raise ValueError("Ascend NZ weight slice crosses an expert boundary")

    # A full w2 expert is overwritten completely, padding included.
    # w13 loads gate and up separately, so it must keep the other half.
    replaces_expert = (
        not is_w13
        and row == 0
        and col == 0
        and rows == full.size(1)
        and cols == full.size(2)
    )

    # Gate and up projections can be loaded by different threads into the same
    # expert. Enqueue each read-modify-write together on the same device stream.
    current = torch.npu.current_stream(dst.device)
    stream = torch.npu.default_stream(dst.device)
    with _NZ_EXPERT_WRITE_LOCK, torch.npu.stream(stream):
        if current != stream:
            stream.wait_stream(current)
        try:
            for i in range(count):
                block = _nz_expert_blocks(full, first + i, first + i + 1)
                if replaces_expert:
                    nd = torch.empty(
                        block.shape, dtype=block.dtype, device=block.device
                    )
                    target = nd
                else:
                    nd = format_cast(block, NPUACLFormat.ACL_FORMAT_ND.value)
                    target = nd[:, row : row + rows, col : col + cols]
                if dst.ndim == 2:
                    _load_moe_slice(target[0], src, shard_dim)
                else:
                    _load_moe_slice(target, src[i : i + 1], shard_dim)
                block.copy_(
                    format_cast(nd, NPUACLFormat.ACL_FORMAT_FRACTAL_NZ.value)
                )
        finally:
            if current != stream:
                current.wait_stream(stream)


def load_moe_weight(
    dst: torch.Tensor,
    src: torch.Tensor,
    shard_dim: int,
    *,
    is_w13: bool = False,
) -> None:
    if (
        src.device.type == "cpu"
        and dst.device.type == "npu"
        and dst.dtype == torch.bfloat16
        and dst.ndim in (2, 3)
        and src.ndim == dst.ndim
        and (dst.ndim == 2 or src.size(0) == dst.size(0))
        and dst.numel()
        and torch.ops.npu.get_npu_format(dst) == NPUACLFormat.ACL_FORMAT_FRACTAL_NZ
    ):
        # Direct host copies into an NZ view can overwrite other expert blocks.
        # Keep the live parameter in NZ and use ND scratch for one expert at a time.
        _load_cpu_bf16_nz_experts(dst, src, shard_dim, is_w13=is_w13)
        return

    _load_moe_slice(dst, src, shard_dim, is_w13=is_w13)


def _load_moe_slice(
    expert_data: torch.Tensor,
    loaded_weight: torch.Tensor,
    shard_dim: int,
    *,
    is_w13: bool = False,
) -> None:
    """Zero logical padding before handling the physical NZ layout."""
    if (
        loaded_weight.dim() == expert_data.dim()
        and shard_dim < expert_data.dim()
        and loaded_weight.shape[shard_dim] < expert_data.shape[shard_dim]
    ):
        loaded_size = loaded_weight.shape[shard_dim]
        expert_data.narrow(
            shard_dim, loaded_size, expert_data.shape[shard_dim] - loaded_size
        ).zero_()
        expert_data = expert_data.narrow(shard_dim, 0, loaded_size)

    if is_w13:
        copy_moe_w13(dst=expert_data, src=loaded_weight)
    else:
        expert_data.copy_(loaded_weight)


def copy_moe_w13(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Materialize flat views before copying into a fused NZ gate/up weight."""
    if (
        src.device.type != "npu"
        or dst.device.type != "npu"
        or torch.ops.npu.get_npu_format(dst) != NPUACLFormat.ACL_FORMAT_FRACTAL_NZ
    ):
        dst.copy_(src)
        return

    import torch_npu

    # Even a contiguous BF16 view can retain a 1D storage descriptor.
    base = torch_npu._C._tensor_construct_from_storage(src.untyped_storage())
    if base.ndim != 1 and base.dtype == src.dtype:
        dst.copy_(src)
    elif src.ndim == 3 and src.shape == dst.shape and src.numel():
        # TP leaves the expert axis intact. Bound both the clone and NZ conversion.
        count = max(1, _NZ_CLONE_LIMIT_BYTES // src[0].nbytes)
        for out, weight in zip(dst.split(count), src.split(count), strict=True):
            _nz_expert_window(out).copy_(
                weight.clone(memory_format=torch.contiguous_format)
            )
    else:
        dst.copy_(src.clone(memory_format=torch.contiguous_format))


def get_indexer_weight_stream():
    global indexer_weight_stream
    if indexer_weight_stream is None:
        indexer_weight_stream = torch.npu.Stream()
    return indexer_weight_stream


def init_zbal(world_size, gpu_id, world_rank, do_check=True):
    """
    init zbal, if is mix alloc mode, only register for sma & comm
    """
    zbal_mem_size = envs.SGLANG_ZBAL_LOCAL_MEM_SIZE.get()
    if not zbal_mem_size > 0:
        return 1

    global gva_is_inited
    from zbal import is_mix_alloc, switch_to_allocator, zbal_init

    if is_mix_alloc():
        switch_to_allocator()
        # use lazy init for mix alloc
        return 1
    else:
        if envs.SGLANG_ZBAL_BOOTSTRAP_URL.get():
            ret = zbal_init(
                world_size,
                gpu_id,
                world_rank,
                zbal_mem_size * (1024**2),
                ip_port=envs.SGLANG_ZBAL_BOOTSTRAP_URL.get(),
            )
        else:
            ret = zbal_init(world_size, gpu_id, world_rank, zbal_mem_size * (1024**2))

        gva_is_inited = True

        if do_check and not ret:
            logger.error("[ZBAL] zbal init failed!")
            sys.exit(-1)

        return ret


def lazy_init_zbal_gva_mem(
    device, gpu_id, world_rank, world_size, cpu_group=None, do_check=True
):
    """
    lazy init zbal gva mem, keep weights and kv remains alloc by dma vmm to avoid memory fragment
    """
    from zbal import is_mix_alloc, zbal_init

    if not is_mix_alloc():
        logger.info(
            "lazy init is supported only in mix alloc mode, this action will be passed"
        )
        return 1

    global gva_is_inited
    from sglang.srt.utils.device import get_available_gpu_memory

    # TODO need to use allgather if you want use total_memory stats from mem_get_info as unbalance os
    total_memory = 61.2  # 2.5GB for other (workspace & os) outside torch
    free_gpu_memory = get_available_gpu_memory(
        device,
        gpu_id,
        distributed=world_size > 1,
        cpu_group=cpu_group,
        empty_cache=True,
    )

    used_memory = total_memory - free_gpu_memory

    used_memory_in_mb = int(used_memory * 1024)
    gva_in_mb = envs.SGLANG_ZBAL_LOCAL_MEM_SIZE.get() - used_memory_in_mb
    gva_in_mb = gva_in_mb - gva_in_mb % 128  # align to 128MB
    print(f"[ZBAL] rank {world_rank} allocated {gva_in_mb} MB gva space.")

    assert not gva_is_inited, "zbal gva should be inited only once"
    # zbal_set_logger_level(0)
    if envs.SGLANG_ZBAL_BOOTSTRAP_URL.get():
        res = zbal_init(
            world_size,
            gpu_id,
            world_rank,
            gva_in_mb * (1024**2),
            ip_port=envs.SGLANG_ZBAL_BOOTSTRAP_URL.get(),
        )
    else:
        res = zbal_init(world_size, gpu_id, world_rank, gva_in_mb * (1024**2))

    gva_is_inited = True
    if do_check and not res:
        logger.error("[ZBAL] zbal lazy init failed!")
        sys.exit(-1)
    return res


share_stream = None


def get_share_stream():
    global share_stream
    return share_stream


def set_share_stream(stream):
    global share_stream
    share_stream = stream
    # TODO LKL: set stream limit has impact on precision
    # torch.npu.set_stream_limit(share_stream, 8, 16)


def wait_share_stream():
    stream = get_share_stream()
    if stream is not None:
        cur_stream = torch.get_device_module().current_stream()
        cur_stream.wait_stream(stream)


def process_shared_expert(hidden_states, forward_func):
    stream = get_share_stream()
    if stream is None:
        stream = torch.get_device_module().Stream()
        set_share_stream(stream)
    stream.wait_stream(torch.get_device_module().current_stream())
    with torch.get_device_module().stream(stream):
        shared_output = forward_func(hidden_states)
    return shared_output
