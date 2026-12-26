from __future__ import annotations

import threading
from collections import deque
from typing import TYPE_CHECKING, Literal, NamedTuple, Optional, Union, cast

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.layers.attention.dsa.utils import (
    INDEXER_K_CACHE_PRESHUFFLE_TILE,
    aiter_can_use_preshuffle_paged_mqa,
)
from sglang.srt.runtime_context import get_buffer
from sglang.srt.utils import is_gfx95_supported, is_hip, is_xpu

from .kv_layout import KVLayout
from .utils import make_name

_is_xpu = is_xpu()
if _is_xpu:
    from sgl_kernel import compress_norm_rope_store as compress_norm_rope_store_xpu
    from sgl_kernel import (
        flash_compress4_decode,
        flash_compress4_prefill,
        flash_compress128_decode,
        flash_compress128_prefill,
        plan_compress_decode,
        plan_compress_prefill,
    )

    _XPU_COMPRESS_FNS = {
        4: (flash_compress4_decode, flash_compress4_prefill),
        128: (flash_compress128_decode, flash_compress128_prefill),
    }


if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_compress_norm_rope_module(
    dtype: torch.dtype,
    head_dim: int,
    rope_dim: int,
    page_size: int,
    bf16_store: bool,
    layout: KVLayout,
    fp8_2buff: bool = False,
) -> Module:
    args = make_cpp_args(
        dtype,
        head_dim,
        rope_dim,
        page_size,
        INDEXER_K_CACHE_PRESHUFFLE_TILE if aiter_can_use_preshuffle_paged_mqa() else 0,
        bf16_store,
        layout.cpp_name,
        is_arch_support_pdl(),
    )
    cuda_wrappers = [("forward", f"FusedNormRopeKernel<{args}>::forward")]
    if head_dim == 128:
        cuda_wrappers.append(
            ("forward_fp4", f"FusedNormRopeKernel<{args}>::forward_fp4")
        )
    # elif because forward_fp8_2buff cannot even instantiate at head_dim 128 -- the kernel
    # static_asserts the two-pool store is latent-only. The default latent arm skips it as
    # well, so it doesn't carry a symbol nothing calls.
    elif fp8_2buff:
        cuda_wrappers.append(
            ("forward_fp8_2buff", f"FusedNormRopeKernel<{args}>::forward_fp8_2buff")
        )
    return load_jit(
        make_name(f"fused_norm_rope_v2"),
        *args,
        cuda_files=[f"deepseek_v4/fused_norm_rope_v2.cuh"],
        cuda_wrappers=cuda_wrappers,
    )


@cache_once
def _jit_compress_module(
    head_dim: int,
    dtype_buffer: torch.dtype,
    dtype_in: torch.dtype,
    dtype_out: torch.dtype,
    ratio: Literal[4, 128],
) -> Module:
    args = make_cpp_args(
        head_dim, dtype_buffer, dtype_in, dtype_out, is_arch_support_pdl()
    )
    kernel_class = f"FlashCompress{ratio}Kernel<{args}>"
    return load_jit(
        make_name(f"compress_{ratio}_v2"),
        *args,
        cuda_files=[f"deepseek_v4/c{ratio}_v2.cuh"],
        cuda_wrappers=[
            ("decode", f"{kernel_class}::run_decode"),
            ("prefill", f"{kernel_class}::run_prefill"),
        ],
        extra_cuda_cflags=["-use_fast_math"],
    )


@cache_once
def _jit_fused_compress_module(
    compress_ratio: int,
    head_dim: int,
    dtype_buffer: torch.dtype,
    dtype_in: torch.dtype,
    dtype_bias: torch.dtype,
    page_size: int,
    bf16_store: bool,
) -> Module:
    preshuffle = head_dim == 128 and aiter_can_use_preshuffle_paged_mqa()
    args = make_cpp_args(
        compress_ratio,
        head_dim,
        dtype_buffer,
        dtype_in,
        dtype_bias,
        page_size,
        INDEXER_K_CACHE_PRESHUFFLE_TILE if preshuffle else 0,
        bf16_store,
        is_arch_support_pdl(),
    )
    kernel_class = f"FusedCompressNormRopeKernel<{args}>"
    return load_jit(
        make_name("compress_norm_rope"),
        *args,
        cuda_files=["deepseek_v4/compress_norm_rope_hip.cuh"],
        cuda_wrappers=[
            ("decode", f"{kernel_class}::decode"),
            ("extend", f"{kernel_class}::extend"),
        ],
    )


@cache_once
def _jit_compress_128_online_module(
    head_dim: int, dtype_buffer: torch.dtype = torch.float32
) -> Module:
    assert head_dim == 512
    args = make_cpp_args(head_dim, dtype_buffer, is_arch_support_pdl())
    kernel_class = f"FlashCompress128OnlineKernel<{args}>"
    return load_jit(
        make_name(f"compress_128_online_v2"),
        *args,
        cuda_files=["deepseek_v4/c128_online_v2.cuh"],
        cuda_wrappers=[
            ("decode", f"{kernel_class}::run_decode"),
            ("prefill", f"{kernel_class}::run_prefill"),
            ("plan_decode", "plan_compress_128_online_decode"),
            ("plan_prefill", "plan_compress_128_online_prefill"),
        ],
        extra_cuda_cflags=["-use_fast_math"],
    )


@cache_once
def _jit_compress_plan_module() -> Module:
    return load_jit(
        make_name(f"compress_plan"),
        cuda_files=[f"deepseek_v4/c_plan.cuh"],
        cuda_wrappers=[
            ("plan_prefill", "plan_compress_prefill"),
            ("plan_decode", "plan_compress_decode"),
        ],
    )


# ----------------------------------------------------------------------------
# Pinned staging bytes per query token: one CompressPlan (16 B) and one
# WritePlan (8 B); must match the C++ structs in compress_v2.cuh.
# ----------------------------------------------------------------------------
_PREFILL_PLAN_BYTES = 24


# ----------------------------------------------------------------------------
# Pinned-plan lifetime fence.
# The CPU-input prefill planners (`plan_compress_prefill`,
# `plan_compress_128_online_prefill`) populate a PyTorch pinned host scratch
# tensor and issue a raw `cudaMemcpyAsync(H2D)` inside TVM-FFI C++ without
# registering an event with PyTorch's caching host allocator. Keeping `pin_buffer` only on `CompressorPrefillPlan` is
# insufficient whenever `attn_backend.forward_metadata` is overwritten before
# the stream executes that copy (e.g. PP multi-microbatch or overlap
# scheduling): dropping the old plan returns the pinned block to the host
# allocator immediately, letting another thread (such as HiCache prefetch I/O)
# or the next `generate()` call overwrite it while the H2D copy is still
# queued. Retain each pinned buffer until an event recorded after its copy
# completes on that stream (no host sync).
# ----------------------------------------------------------------------------
_PIN_PENDING_LOCK = threading.Lock()
_PIN_PENDING: dict[tuple[int, int], deque[tuple[torch.cuda.Event, torch.Tensor]]] = {}


def _retain_pin_buffer(pin_buffer: torch.Tensor, device: torch.device) -> None:
    if (
        pin_buffer.numel() == 0
        or device.type != "cuda"
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    stream = torch.cuda.current_stream(device_index)
    event = torch.cuda.Event()
    event.record(stream)
    key = (device_index, int(stream.cuda_stream))
    with _PIN_PENDING_LOCK:
        stale_keys = []
        for pending_key, pending in _PIN_PENDING.items():
            while pending and pending[0][0].query():
                pending.popleft()
            if not pending and pending_key != key:
                stale_keys.append(pending_key)
        for pending_key in stale_keys:
            del _PIN_PENDING[pending_key]
        _PIN_PENDING.setdefault(key, deque()).append((event, pin_buffer))


# ----------------------------------------------------------------------------
# Plan dataclasses. The element at index 1 is the consumer for
# `compress_norm_rope_store` (which reads ragged_id / seq_len from a
# 16-byte plan tensor --- both DecodePlan and CompressPlan satisfy that layout).
# ----------------------------------------------------------------------------


class CompressorDecodePlan(NamedTuple):
    compress_ratio: int
    plan_d: torch.Tensor  # [batch_size, 16] uint8 --- DecodePlan

    def copy_(self, other) -> None:
        assert isinstance(other, CompressorDecodePlan)
        assert self.compress_ratio == other.compress_ratio
        self.plan_d.copy_(other.plan_d)

    @staticmethod
    def generate(
        compress_ratio: Literal[4, 128],
        req_pool_indices: torch.Tensor,
        req_to_token: torch.Tensor,
        full_to_state: torch.Tensor,
        seq_lens: torch.Tensor,
        swa_page_size: int,
        ring_size: int,
        use_req_ring: bool = False,
    ) -> CompressorDecodePlan:
        if _is_xpu:
            fn = plan_compress_decode
        else:
            module = _jit_compress_plan_module()
            fn = module.plan_decode

        args = (
            req_pool_indices,
            req_to_token,
            full_to_state,
            seq_lens,
            int(compress_ratio),
            int(swa_page_size),
            int(ring_size),
        )
        assert not (_is_xpu and use_req_ring), (
            "use_req_ring is not supported by the XPU compress plan builder"
        )
        plan_d = fn(*args) if _is_xpu else fn(*args, bool(use_req_ring))
        return CompressorDecodePlan(compress_ratio, torch.from_dlpack(plan_d))

    @staticmethod
    def generate_online(
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        req_to_token: torch.Tensor,
        state_slot_offset: int = 0,
    ) -> CompressorDecodePlan:
        batch_size = int(seq_lens.shape[0])
        module = _jit_compress_128_online_module(512)
        plan_d = torch.empty(
            (batch_size, 16),
            dtype=torch.uint8,
            device=req_pool_indices.device,
        )
        module.plan_decode(
            seq_lens,
            req_pool_indices,
            req_to_token,
            plan_d,
            int(state_slot_offset),
        )
        return CompressorDecodePlan(128, plan_d)

    @property
    def is_decode(self) -> bool:
        return True


class CompressorPrefillPlan(NamedTuple):
    compress_ratio: int
    plan_c: torch.Tensor  # [num_q_tokens, 16] uint8 --- CompressPlan
    plan_w: torch.Tensor  # [num_q_tokens,  8] uint8 --- WritePlan
    pin_buffer: Optional[torch.Tensor] = None  # fenced via _retain_pin_buffer

    def copy_(self, other) -> None:
        assert isinstance(other, CompressorPrefillPlan)
        assert self.compress_ratio == other.compress_ratio
        self.plan_c.copy_(other.plan_c)
        self.plan_w.copy_(other.plan_w)

    @staticmethod
    def generate(
        compress_ratio: Literal[4, 128],
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        extend_lens: torch.Tensor,
        req_to_token: torch.Tensor,
        full_to_state: torch.Tensor,
        swa_page_size: int,
        ring_size: int,
        num_q_tokens: int,
        use_cuda_graph: bool = False,
        use_req_ring: bool = False,
    ) -> CompressorPrefillPlan:
        is_gpu_input = seq_lens.device.type in ["cuda", "xpu"]
        pin_buffer = torch.empty(
            0 if is_gpu_input else num_q_tokens * _PREFILL_PLAN_BYTES,
            dtype=torch.uint8,
            pin_memory=not is_gpu_input,
        )
        # DP-safe empty-batch guard: a TBO ubatch (or tail batch) can have 0
        # query tokens (num_q_tokens==0) on THIS rank while other DP ranks are
        # non-empty. The global TBO decision must stay uniform across ranks, so
        # return an empty plan here (downstream compressor then processes 0
        # tokens = no-op) instead of skipping TBO per-rank. Avoids the
        # c_plan.cuh RuntimeCheck(batch_size <= num_q_tokens) failure at B>=1.
        if int(num_q_tokens) == 0 and is_hip():
            _dev = req_to_token.device
            return CompressorPrefillPlan(
                compress_ratio,
                torch.empty((0, 16), dtype=torch.uint8, device=_dev),
                torch.empty((0, 8), dtype=torch.uint8, device=_dev),
                pin_buffer,
            )
        if _is_xpu:
            fn = plan_compress_prefill
        else:
            module = _jit_compress_plan_module()
            fn = module.plan_prefill

        args = (
            req_pool_indices,
            req_to_token,
            full_to_state,
            seq_lens,
            extend_lens,
            pin_buffer,
            int(num_q_tokens),
            int(compress_ratio),
            int(swa_page_size),
            int(ring_size),
        )
        assert not (_is_xpu and use_req_ring), (
            "use_req_ring is not supported by the XPU compress plan builder"
        )
        plan_c, plan_w = (
            fn(*args, bool(use_cuda_graph))
            if _is_xpu
            else fn(*args, bool(use_req_ring), bool(use_cuda_graph))
        )
        _retain_pin_buffer(pin_buffer, req_pool_indices.device)
        return CompressorPrefillPlan(
            compress_ratio,
            torch.from_dlpack(plan_c) if not _is_xpu else plan_c,
            torch.from_dlpack(plan_w) if not _is_xpu else plan_w,
            pin_buffer,
        )

    @staticmethod
    def generate_online(
        seq_lens: torch.Tensor,
        extend_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        req_to_token: torch.Tensor,
        num_q_tokens: int,
        use_cuda_graph: bool = False,
        state_slot_offset: int = 0,
    ) -> CompressorPrefillPlan:
        seq_lens_cpu = seq_lens.detach().to(torch.int64).cpu()
        extend_lens_cpu = extend_lens.detach().to(torch.int64).cpu()
        rid_i64 = req_pool_indices.to(torch.int64)
        r2t_i32 = req_to_token.to(torch.int32)
        pin_buffer = torch.empty(
            (2, num_q_tokens, 16), dtype=torch.uint8, pin_memory=True
        )
        plan_c_pin, plan_w_pin = pin_buffer[0], pin_buffer[1]
        device = req_pool_indices.device
        plan_c_dev = torch.empty((num_q_tokens, 16), dtype=torch.uint8, device=device)
        plan_w_dev = torch.empty((num_q_tokens, 16), dtype=torch.uint8, device=device)
        module = _jit_compress_128_online_module(512)  # NOTE: only support dim=512
        num_c, num_w = module.plan_prefill(
            seq_lens_cpu,
            extend_lens_cpu,
            rid_i64,
            r2t_i32,
            plan_c_pin,
            plan_w_pin,
            plan_c_dev,
            plan_w_dev,
            int(state_slot_offset),
            bool(use_cuda_graph),
        )
        _retain_pin_buffer(pin_buffer, device)
        return CompressorPrefillPlan(
            128,
            plan_c_dev[: int(num_c)],
            plan_w_dev[: int(num_w)],
            pin_buffer,
        )

    @property
    def is_decode(self) -> bool:
        return False


def compress_forward(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    plan: Union[CompressorDecodePlan, CompressorPrefillPlan],
    *,
    head_dim: int,
    compress_ratio: Literal[4, 128],
    out: Optional[torch.Tensor] = None,
    is_online: bool = False,
) -> torch.Tensor:
    if out is None:
        num_q_tokens = plan[1].shape[0]  # NOTE: decode = bs, prefill = dynamic
        out = kv_score_input.new_empty((num_q_tokens, head_dim))
    assert plan.compress_ratio == compress_ratio
    if is_online:
        assert compress_ratio == 128 and head_dim == 512
        module = _jit_compress_128_online_module(512, kv_score_buffer.dtype)
    else:
        if _is_xpu:
            decode_fn, prefill_fn = _XPU_COMPRESS_FNS[compress_ratio]
        else:
            dtype_in, dtype_out = kv_score_input.dtype, out.dtype
            module = _jit_compress_module(
                head_dim, kv_score_buffer.dtype, dtype_in, dtype_out, compress_ratio
            )

    if _is_xpu:
        fn = decode_fn if plan.is_decode else prefill_fn
    else:
        fn = module.decode if plan.is_decode else module.prefill

    # C4/C128 kernels use the same InputFloat type for APE and kv_score_input.
    # Keep the model parameter in FP32 but convert it to the kernel input dtype
    # at the fused-kernel boundary.
    if ape.dtype != kv_score_input.dtype:
        ape = ape.to(dtype=kv_score_input.dtype)
    fn(kv_score_buffer, kv_score_input, out, ape, *plan[1:3])
    return out


def compress_norm_rope_store(
    kv: torch.Tensor,
    plan: Union[CompressorDecodePlan, CompressorPrefillPlan],
    *,
    norm_weight: torch.Tensor,
    norm_eps: float,
    freq_cis: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    page_size: int,
    use_fp4: bool = False,
    bf16_store: bool = False,
    # HIP FP4 uses split scale storage and precomputed BF16 RoPE tables.
    kvcache_scale: Optional[torch.Tensor] = None,
    rope_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    fp4_k_write_metadata=None,
    layout: Union[KVLayout, str] = KVLayout.V4,
    fp8_2buff: bool = False,
    kvcache_rope: Optional[torch.Tensor] = None,
) -> None:
    layout = KVLayout.parse(layout)
    if layout is not KVLayout.V4:
        assert kv.shape[-1] == 512 and not use_fp4 and not bf16_store, (
            "the V4.1 layouts are paged FlashMLA main-KV caches"
        )
        assert not _is_xpu, "the V4.1 KV layouts are not supported on XPU"
        assert not is_hip() or is_gfx95_supported(), (
            "V4.1 KV stores on HIP require gfx950"
        )
    if use_fp4:
        assert kv.shape[-1] == 128
    if is_hip() and use_fp4:
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
            aiter_k_indexer_fp4_cache_write,
        )

        cos, sin = cast(tuple[torch.Tensor, torch.Tensor], rope_cache)
        aiter_k_indexer_fp4_cache_write(
            k=kv,
            norm_weight=norm_weight,
            norm_epsilon=norm_eps,
            cos=cos,
            sin=sin,
            plan=plan,
            out_loc=out_loc,
            k_payload=kvcache,
            k_scale=cast(torch.Tensor, kvcache_scale),
            write_metadata=fp4_k_write_metadata,
        )
        return

    if fp8_2buff:
        assert not (use_fp4 or bf16_store), "fp8 two-pool store is its own layout"
        assert layout is KVLayout.V4, "fp8 two-pool store is a V4 (584 B page) cache"
        assert kv.shape[-1] != 128, "fp8 two-pool store is the latent, not the indexer"
        assert kvcache_rope is not None, "fp8 two-pool store needs the rope pool"
        assert not _is_xpu, "fp8 two-pool store is only wired for the CUDA/HIP kernel"
    freq_cis = torch.view_as_real(freq_cis).flatten(-2)
    if _is_xpu:
        compress_norm_rope_store_xpu(
            kv,
            plan[1],
            norm_weight,
            norm_eps,
            freq_cis,
            out_loc,
            kvcache,
            plan.is_decode,
            plan.compress_ratio,
            page_size,
            use_fp4,
        )
    else:
        module = _jit_compress_norm_rope_module(
            kv.dtype,
            kv.shape[-1],
            freq_cis.shape[-1],
            page_size,
            bf16_store,
            layout,
            fp8_2buff,
        )
        if use_fp4:
            fn, extra = module.forward_fp4, ()
        elif fp8_2buff:
            fn, extra = module.forward_fp8_2buff, (kvcache_rope,)
        else:
            fn, extra = module.forward, ()
        if norm_weight.dtype != kv.dtype:
            norm_weight = norm_weight.to(dtype=kv.dtype)
        fn(
            kv,
            plan[1],
            norm_weight,
            norm_eps,
            freq_cis,
            out_loc,
            kvcache,
            *extra,
            plan.is_decode,
            plan.compress_ratio,
        )


def compress_fused_norm_rope_store(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    plan: Union[CompressorDecodePlan, CompressorPrefillPlan],
    *,
    norm_weight: torch.Tensor,
    norm_eps: float,
    freq_cis: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    page_size: int,
    bf16_store: bool = False,
) -> None:
    """`compress_forward` + `compress_norm_rope_store` in one launch: 512-dim C4/C128 V4 latent or C4 fp8 indexer."""
    module = _jit_fused_compress_module(
        plan.compress_ratio,
        ape.shape[-1],
        kv_score_buffer.dtype,
        kv_score_input.dtype,
        ape.dtype,
        page_size,
        bf16_store,
    )
    scratch = arrivals = None
    if plan.compress_ratio == 128:
        rows = plan[1].shape[0]
        scratch = kv_score_input.new_empty(rows, 512, dtype=torch.float32)
        arrivals = _c128_arrivals(rows, kv_score_input.device)
    fn = module.decode if plan.is_decode else module.extend
    fn(
        kv_score_buffer,
        kv_score_input,
        ape,
        norm_weight.float(),
        norm_eps,
        torch.view_as_real(freq_cis).flatten(-2),
        out_loc,
        kvcache,
        *plan[1:3],
        scratch,
        arrivals,
    )


def _c128_arrivals(rows: int, device: torch.device) -> torch.Tensor:
    # Per stream; outgrown buffers are kept so captured graphs keep valid addresses.
    stream = torch.cuda.current_stream(device).cuda_stream
    bufs = get_buffer(f"dsv4_c128_arrivals:{device}:{stream}", list)
    if not bufs or bufs[-1].numel() < rows:
        bufs.append(torch.zeros(max(rows, 4096), dtype=torch.int32, device=device))
    return bufs[-1]
