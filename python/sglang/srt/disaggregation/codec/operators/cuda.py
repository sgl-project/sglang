"""CUDA conversion operators (H200 fp8 E4M3 blockwise -> bf16 wire).

Framework/operator separation: this module owns CUDA-specific kernels and
how they address paged source views. The codec framework only selects these
operators through the registry (vendor ``cuda``) and never imports the
kernels directly.
"""

from __future__ import annotations

import torch

from sglang.srt.disaggregation.codec.operators.base import (
    ConversionOperator,
    OperatorCaps,
    OperatorPlan,
)
from sglang.srt.disaggregation.codec.resolver import (
    StateSliceSource,
    TailSliceSource,
)
from sglang.srt.disaggregation.codec.spi import (
    BlockDescriptor,
    CodecHandle,
    ComponentId,
    Direction,
    ExecutionDevice,
    ScalarType,
    SelfCheckReport,
    ShardRoute,
)
from sglang.srt.disaggregation.common.bf16_convert import (
    convert_index_k_layer,
    convert_mla_layer,
)

CUDA_E4M3_CODEC_ID = 7
QUANT_SRC = "blockwise_e4m3_128x128"
DIM_NOPE = 512
DIM_QUANT = DIM_NOPE + (DIM_NOPE // 128) * 4


def _src_device(src) -> torch.device:
    """The CUDA device the conversion must run on; the source carries it."""
    buffer = getattr(src, "buffer", None)
    if buffer is None:
        buffer = getattr(src, "tensor", None)
    if buffer is None:
        tensors = getattr(src, "tensors", None)
        buffer = tensors[0] if tensors else None
    if isinstance(buffer, torch.Tensor) and buffer.is_cuda:
        return buffer.device
    return torch.cuda.current_device()


def _paged_parts(src):
    """Extract (kv_buffer, page_ids, page_size) from a paged source view."""
    buffer = getattr(src, "buffer", None)
    page_ids = getattr(src, "page_ids", None)
    page_size = getattr(src, "page_size", None)
    if buffer is None or page_ids is None or page_size is None:
        raise TypeError(
            "expected a paged source (buffer/page_ids/page_size), got "
            f"{type(src).__name__}"
        )
    if not buffer.is_cuda:
        buffer = buffer.cuda()
    page_ids_t = torch.as_tensor(page_ids, dtype=torch.int64, device=buffer.device)
    return buffer, page_ids_t, int(page_size)


def export_paged_mla(
    src, descriptor: BlockDescriptor, payload_view, nbytes: int
) -> None:
    kv_buffer, page_ids, page_size = _paged_parts(src)
    device = kv_buffer.device
    packed = kv_buffer.shape[-1]
    packed_layout = (packed * 128) % 132 == 0
    row = packed * 128 // 132 if packed_layout else packed
    if row <= 0:
        raise ValueError(f"MLA row {packed}B is not a supported fp8 layout")
    num_tokens = int(page_ids.numel()) * page_size
    want = num_tokens * row * 2
    if nbytes != want:
        raise ValueError(
            f"payload {nbytes}B != whole-page expansion {want}B "
            f"({num_tokens} slots x {row} x bf16); planner/backend mismatch"
        )
    out = torch.empty(num_tokens, 1, row, dtype=torch.bfloat16, device=device)
    convert_mla_layer(
        kv_buffer=kv_buffer,
        page_ids=page_ids,
        page_size=page_size,
        out=out,
        packed=packed_layout,
    )
    out_bytes = out.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    payload_view[:nbytes] = out_bytes[:nbytes]


def export_paged_index_k(
    src, descriptor: BlockDescriptor, payload_view, nbytes: int
) -> None:
    kv_buffer, page_ids, page_size = _paged_parts(src)
    device = kv_buffer.device
    packed = kv_buffer.shape[-1]
    row = packed // page_size - 4
    if row <= 0 or (row + 4) * page_size != packed:
        raise ValueError(
            f"index-K packed page {packed}B is not "
            f"page_size*(dim+4) for page_size={page_size}"
        )
    num_tokens = int(page_ids.numel()) * page_size
    want = num_tokens * row * 2
    if nbytes != want:
        raise ValueError(
            f"payload {nbytes}B != whole-page expansion {want}B "
            f"({num_tokens} slots x {row} x bf16); planner/backend mismatch"
        )
    out = torch.empty(num_tokens, 1, row, dtype=torch.bfloat16, device=device)
    convert_index_k_layer(
        index_buffer=kv_buffer,
        page_ids=page_ids,
        index_page_size=page_size,
        index_head_dim=row,
        out=out.view(num_tokens, row),
    )
    out_bytes = out.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    payload_view[:nbytes] = out_bytes[:nbytes]


def export_plain_kv(src, payload_view, nbytes: int) -> None:
    """Gather standard-GQA K/V bf16 pages into the wire payload."""
    kv_buffer, page_ids, page_size = _paged_parts(src)
    if kv_buffer.dtype != torch.bfloat16:
        raise ValueError(f"plain KV source dtype {kv_buffer.dtype} != bfloat16")
    if kv_buffer.dim() == 3:
        rows, heads, head_dim = kv_buffer.shape
        row_bytes = heads * head_dim * kv_buffer.element_size()
        expected = int(page_ids.numel()) * page_size * row_bytes
        if nbytes != expected:
            raise ValueError(
                f"plain KV payload {nbytes}B != {page_ids.numel()} pages x "
                f"{page_size} tokens x {row_bytes}B"
            )
        page_rows = (
            page_ids[:, None] * page_size
            + torch.arange(page_size, device=kv_buffer.device)
        ).reshape(-1)
        flat = kv_buffer.contiguous().view(rows, heads * head_dim)
        out = flat.index_select(0, page_rows)
    elif kv_buffer.dim() == 4:
        num_pages, heads, pg, head_dim = kv_buffer.shape
        if pg != page_size:
            raise ValueError(
                f"plain KV page size {pg} != source page_size {page_size}"
            )
        row_bytes = heads * head_dim * kv_buffer.element_size()
        expected = int(page_ids.numel()) * page_size * row_bytes
        if nbytes != expected:
            raise ValueError(
                f"plain KV payload {nbytes}B != {page_ids.numel()} pages x "
                f"{page_size} tokens x {row_bytes}B"
            )
        flat = (
            kv_buffer.permute(0, 2, 1, 3)
            .contiguous()
            .view(num_pages, page_size * heads * head_dim)
        )
        out = flat.index_select(0, page_ids.to(torch.long))
    else:
        raise ValueError(
            f"plain KV source shape must be NHD or HND, got "
            f"{tuple(kv_buffer.shape)}"
        )
    out_bytes = out.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    if len(out_bytes) != nbytes:
        raise ValueError(
            f"plain KV gathered {len(out_bytes)}B != payload {nbytes}B"
        )
    payload_view[:nbytes] = out_bytes


def export_state_slice(src, payload_view, nbytes: int) -> None:
    """Gather TP-resliced state blocks into the payload."""
    tensor = src.tensor[src.slot].contiguous().reshape(-1).view(torch.uint8)
    view = payload_view if payload_view.format == "B" else payload_view.cast("B")
    sent = 0
    for src_off, dst_off, length in src.blocks:
        chunk = tensor[src_off:src_off + length].cpu().numpy().tobytes()
        try:
            view[dst_off:dst_off + length] = chunk
        except Exception as exc:  # noqa: BLE001 - reported with context
            raise ValueError(
                f"state gather failed at dst_off={dst_off} len={length} "
                f"view_len={len(view)} view_format={payload_view.format} "
                f"chunk={len(chunk)}: {exc}"
            ) from exc
        sent += length
    if sent != nbytes:
        raise ValueError(f"state gather wrote {sent}B != payload {nbytes}B")


def export_tail_slice(src, payload_view, nbytes: int) -> None:
    """Copy the two indexer-tail banks in ring-slot order (payload row i is
    slot i). Only the request's still-uncompressed rows are valid; every
    other row is zeroed so stale ring data never reaches the wire."""
    view = payload_view if payload_view.format == "B" else payload_view.cast("B")
    view[:] = b"\x00" * nbytes
    bank_bytes = nbytes // 2
    n_slots = len(src.slots)
    if n_slots <= 0 or bank_bytes % n_slots:
        raise ValueError(
            f"idx_tail geometry invalid: slots={n_slots} bank_bytes={bank_bytes}"
        )
    row_bytes = bank_bytes // n_slots
    for bank, tensor in enumerate(src.tensors):
        for slot in src.valid_slots:
            try:
                pos = src.slots.index(slot)
            except ValueError as exc:
                raise ValueError(
                    f"idx_tail valid slot {slot} not in payload rows {src.slots}"
                ) from exc
            row = tensor[src.req_pool_idx, slot].contiguous()
            data = row.reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
            if len(data) != row_bytes:
                raise ValueError(
                    f"idx_tail bank {bank} row {slot} carries {len(data)}B "
                    f"!= {row_bytes}B"
                )
            off = bank * bank_bytes + pos * row_bytes
            view[off:off + row_bytes] = data


def _as_bytes_view(payload_view):
    if isinstance(payload_view, memoryview):
        return payload_view if payload_view.format == "B" else payload_view.cast("B")
    return payload_view


def _copy_to_dst(payload, dst, nbytes: int) -> None:
    if dst is None:
        raise ValueError("import operator requires a destination view")
    if hasattr(dst, "write"):
        dst.write(bytes(payload)[:nbytes])
        return
    if isinstance(dst, memoryview) and dst.format != "B":
        dst = dst.cast("B")
    dst[:nbytes] = payload[:nbytes]


class _CudaExportOperator(ConversionOperator):
    def __init__(self, *, name: str, component: ComponentId, src: ScalarType,
                 dst: ScalarType, route: ShardRoute,
                 quant_src: str = "none"):
        self._caps = OperatorCaps(
            name=name,
            vendor="cuda",
            component=component,
            directions=[Direction.EXPORT],
            devices=[ExecutionDevice.CUDA],
            src=src,
            dst=dst,
            quant_src=quant_src,
            routes=[route],
            codec_ids=[CUDA_E4M3_CODEC_ID],
        )

    def describe(self) -> OperatorCaps:
        return self._caps

    def export_async(self, src, plan, payload_view, dependency=None) -> CodecHandle:
        handle = CodecHandle(f"cuda_e4m3 export op={self._caps.name}")
        try:
            with torch.cuda.device(_src_device(src)):
                self._export(src, plan, payload_view)
            handle.set_done(payload_bytes=int(plan.payload_bytes))
        except Exception as exc:  # noqa: BLE001 - reported via handle
            handle.set_done(error=exc)
        return handle

    def import_async(self, payload, plan, dst_view, dependency=None) -> CodecHandle:
        handle = CodecHandle(f"cuda_e4m3 import unsupported op={self._caps.name}")
        handle.set_done(
            error=NotImplementedError(
                f"operator {self._caps.name!r} implements export only"
            )
        )
        return handle

    def _export(self, src, plan, payload_view) -> None:
        raise NotImplementedError

    def selfcheck(self) -> SelfCheckReport:
        try:
            torch.manual_seed(3)
            num_tokens, dim_nope, group = 512, DIM_NOPE, 128
            dim_quant = dim_nope + (dim_nope // group) * 4
            q = torch.randn(num_tokens, dim_nope, device="cuda") * 0.5
            q8 = q.to(torch.float8_e4m3fn)
            scales = torch.rand(num_tokens, dim_nope // group, device="cuda") + 0.5
            packed = torch.cat(
                [q8.view(torch.uint8), scales.view(torch.uint8)], dim=1
            )
            kv_buffer = packed.view(num_tokens, 1, dim_quant).contiguous()
            out = torch.empty(
                num_tokens, 1, dim_nope, dtype=torch.bfloat16, device="cuda"
            )
            convert_mla_layer(
                kv_buffer=kv_buffer,
                page_ids=torch.arange(num_tokens // 64, device="cuda"),
                page_size=64,
                out=out,
            )
            ref = (
                q8.to(torch.bfloat16).view(num_tokens, dim_nope // group, group)
                * scales.to(torch.bfloat16).unsqueeze(-1)
            ).reshape(num_tokens, dim_nope)
            err = (
                (out.view(num_tokens, -1).float() - ref.float()).abs().max().item()
            )
            return SelfCheckReport(ok=err < 0.05, detail=f"max_err={err:.4f}")
        except Exception as exc:  # noqa: BLE001
            return SelfCheckReport(ok=False, detail=f"{type(exc).__name__}: {exc}")


class CudaMlaKVExportOperator(_CudaExportOperator):
    def __init__(self):
        super().__init__(
            name="cuda_mla_kv_fp8e4m3_to_bf16",
            component=ComponentId.MLA_KV,
            src=ScalarType.FP8_E4M3,
            dst=ScalarType.BF16,
            route=ShardRoute.REPLICATE,
            quant_src=QUANT_SRC,
        )

    def _export(self, src, plan, payload_view) -> None:
        export_paged_mla(src, plan.descriptor, _as_bytes_view(payload_view),
                         int(plan.payload_bytes))


class CudaIndexKExportOperator(_CudaExportOperator):
    def __init__(self):
        super().__init__(
            name="cuda_idx_k_fp8e4m3_to_bf16",
            component=ComponentId.IDX_K,
            src=ScalarType.FP8_E4M3,
            dst=ScalarType.BF16,
            route=ShardRoute.REPLICATE,
            quant_src=QUANT_SRC,
        )

    def _export(self, src, plan, payload_view) -> None:
        export_paged_index_k(src, plan.descriptor, _as_bytes_view(payload_view),
                             int(plan.payload_bytes))


class CudaPlainKVExportOperator(_CudaExportOperator):
    def __init__(self, component: ComponentId):
        super().__init__(
            name=f"cuda_{ComponentId(component).name.lower()}_bf16_gather",
            component=component,
            src=ScalarType.BF16,
            dst=ScalarType.BF16,
            route=ShardRoute.REPLICATE,
        )

    def _export(self, src, plan, payload_view) -> None:
        export_plain_kv(src, _as_bytes_view(payload_view), int(plan.payload_bytes))


class CudaSliceExportOperator(_CudaExportOperator):
    def __init__(self, component: ComponentId, src: ScalarType, route: ShardRoute):
        super().__init__(
            name=f"cuda_{ComponentId(component).name.lower()}_slice",
            component=component,
            src=src,
            dst=src,
            route=route,
        )

    def _export(self, src, plan, payload_view) -> None:
        view = _as_bytes_view(payload_view)
        nbytes = int(plan.payload_bytes)
        if isinstance(src, StateSliceSource):
            export_state_slice(src, view, nbytes)
        elif isinstance(src, TailSliceSource):
            export_tail_slice(src, view, nbytes)
        else:
            raw = src if not isinstance(src, torch.Tensor) else src.cpu().numpy()
            view[:nbytes] = bytes(raw)[:nbytes]


class CudaCopyImportOperator(ConversionOperator):
    """Decode-side import for a wire precision already equal to native."""

    def __init__(self, component: ComponentId, dtype: ScalarType,
                 route: ShardRoute = ShardRoute.REPLICATE):
        self._caps = OperatorCaps(
            name=f"cuda_{ComponentId(component).name.lower()}_import_copy",
            vendor="cuda",
            component=component,
            directions=[Direction.IMPORT],
            devices=[ExecutionDevice.CUDA, ExecutionDevice.CPU],
            src=dtype,
            dst=dtype,
            routes=[route],
            codec_ids=[CUDA_E4M3_CODEC_ID],
        )

    def describe(self) -> OperatorCaps:
        return self._caps

    def export_async(self, src, plan, payload_view, dependency=None) -> CodecHandle:
        handle = CodecHandle("cuda import copy export unsupported")
        handle.set_done(error=NotImplementedError("import-only operator"))
        return handle

    def import_async(self, payload, plan, dst_view, dependency=None) -> CodecHandle:
        handle = CodecHandle(f"cuda import copy op={self._caps.name}")
        try:
            _copy_to_dst(payload, dst_view, int(plan.payload_bytes))
            handle.set_done(payload_bytes=int(plan.payload_bytes))
        except Exception as exc:  # noqa: BLE001
            handle.set_done(error=exc)
        return handle

    def selfcheck(self) -> SelfCheckReport:
        return SelfCheckReport(ok=True, detail="cuda import copy")


def cuda_e4m3_operators() -> list[ConversionOperator]:
    """All CUDA codec operators in one bundle (built-ins, both directions)."""
    ops: list[ConversionOperator] = [
        CudaMlaKVExportOperator(),
        CudaIndexKExportOperator(),
        CudaPlainKVExportOperator(ComponentId.PLAIN_K),
        CudaPlainKVExportOperator(ComponentId.PLAIN_V),
        CudaSliceExportOperator(
            ComponentId.IDX_TAIL, ScalarType.BF16, ShardRoute.REPLICATE
        ),
        CudaSliceExportOperator(
            ComponentId.KDA_CONV, ScalarType.BF16, ShardRoute.SPLIT
        ),
        CudaSliceExportOperator(
            ComponentId.KDA_RECURRENT, ScalarType.FP32, ShardRoute.SPLIT
        ),
    ]
    for component, dtype, route in (
        (ComponentId.MLA_KV, ScalarType.BF16, ShardRoute.REPLICATE),
        (ComponentId.IDX_K, ScalarType.BF16, ShardRoute.REPLICATE),
        (ComponentId.IDX_TAIL, ScalarType.BF16, ShardRoute.REPLICATE),
        (ComponentId.KDA_CONV, ScalarType.BF16, ShardRoute.SPLIT),
        (ComponentId.KDA_RECURRENT, ScalarType.FP32, ShardRoute.SPLIT),
        (ComponentId.PLAIN_K, ScalarType.BF16, ShardRoute.REPLICATE),
        (ComponentId.PLAIN_V, ScalarType.BF16, ShardRoute.REPLICATE),
    ):
        ops.append(CudaCopyImportOperator(component, dtype, route))
    return ops


__all__ = [
    "CUDA_E4M3_CODEC_ID",
    "QUANT_SRC",
    "CudaCopyImportOperator",
    "CudaIndexKExportOperator",
    "CudaMlaKVExportOperator",
    "CudaPlainKVExportOperator",
    "CudaSliceExportOperator",
    "cuda_e4m3_operators",
    "export_paged_index_k",
    "export_paged_mla",
    "export_plain_kv",
    "export_state_slice",
    "export_tail_slice",
]
