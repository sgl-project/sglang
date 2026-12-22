"""
Copyright 2023-2026 SGLang Team
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

MambaCheckpointPool — the radix prefix cache's compressed store (int8 or nvfp4)
for cached linear-attention (KDA / GDN / Mamba2 gated-delta-rule) recurrent states.

It decouples the *cached* states (radix-owned, idle, compressed) from the *active*
``MambaPool`` (running requests, full precision, kernel-facing). The radix stores
one cached state per node HERE; on a prefix-cache hit it is dequantized back into
a fresh active slot (copy-on-write).

Per cached slot it holds:
  * the SSM temporal state compressed via either ``Int8CheckpointStore`` (~2x
    capacity vs bf16) or ``Nvfp4CheckpointStore`` (~3.24x capacity vs bf16,
    block-16 FP4 E2M1 + FP8 E4M3 block scales + FP32 global scale).
  * the conv1d window state at its native dtype (tiny, W-1 tokens; not worth
    quantizing).

This is strategy-agnostic: whether the active slot to be cached was produced by
the ``no_buffer`` donate (copy_from) or the ``extra_buffer`` ping-pong track
buffer (spec path), both converge on "an active slot becomes the cached
``mamba_value``" — which is exactly the (store_from_active) hook here. Slot
lifecycle is owned by the caller via the embedded ``MambaSlotAllocator``.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Callable, List, Optional

import torch

from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.runtime_context import get_exec

if TYPE_CHECKING:
    from sglang.srt.mem_cache.ple_state_pool import (
        NGramPool,
        PLECheckpoint,
        ShortConvPool,
    )
    from sglang.srt.mem_cache.pool_host.mamba_state_codec import MambaStateCodec
    from sglang.srt.mem_cache.state_vmm_backing import SlotStateVmmOwner

logger = logging.getLogger(__name__)


def _empty(shape, dtype, device):
    return torch.empty(shape, dtype=dtype, device=device)


class Int8CheckpointStore:
    """int8 store for cached multi-layer linear-attn states.

    Tensors (slot index handed out by the caller's allocator):
        qdata : [L, num_slots, H, d_v, d_k]  int8        (the quantized state)
        scale : [L, num_slots, H, 1,   d_k]  scale_dtype  (per layer,slot,head,k-chan)
    """

    QMAX = 127

    def __init__(
        self,
        *,
        num_layers: int,
        num_slots: int,
        num_heads: int,
        head_v_dim: int,
        head_k_dim: int,
        device: str,
        scale_dtype: torch.dtype = torch.bfloat16,
        alloc: Callable[..., torch.Tensor] = _empty,
    ):
        self.num_layers = num_layers
        self.num_slots = num_slots
        self.H = num_heads
        self.d_v = head_v_dim
        self.d_k = head_k_dim
        self.device = device
        self.qdata = alloc(
            (num_layers, num_slots, num_heads, head_v_dim, head_k_dim),
            torch.int8,
            device,
        )
        self.scale = alloc(
            (num_layers, num_slots, num_heads, 1, head_k_dim), scale_dtype, device
        )

    @classmethod
    def quantize(cls, state: torch.Tensor):
        """state [..., H, d_v, d_k] -> (qint8, scale[..., H, 1, d_k])."""
        state_fp32 = state.to(torch.float32)
        amax = state_fp32.abs().amax(dim=-2, keepdim=True).clamp(min=1e-8)
        scale = (amax / cls.QMAX).to(state.dtype)
        q = (
            torch.round(state_fp32 / scale.to(torch.float32))
            .clamp(-cls.QMAX, cls.QMAX)
            .to(torch.int8)
        )
        return q, scale

    @staticmethod
    def dequantize(q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype):
        return (q.to(torch.float32) * scale.to(torch.float32)).to(out_dtype)

    def store(self, slots: torch.Tensor, state: torch.Tensor) -> None:
        if state.dim() == 4:
            state = state.unsqueeze(1)
        q, scale = self.quantize(state)
        self.qdata[:, slots] = q
        self.scale[:, slots] = scale.to(self.scale.dtype)

    def load(self, slots: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        return self.dequantize(self.qdata[:, slots], self.scale[:, slots], out_dtype)

    def copy_to_pool(
        self,
        dst_temporal: torch.Tensor,
        src_slots: torch.Tensor,
        dst_slots: torch.Tensor,
    ) -> None:
        dst_temporal[:, dst_slots] = self.load(src_slots, dst_temporal.dtype)

    def store_from_pool(
        self,
        src_temporal: torch.Tensor,
        src_slots: torch.Tensor,
        dst_slots: torch.Tensor,
    ) -> None:
        self.store(dst_slots, src_temporal[:, src_slots])

    def mem_usage_bytes(self) -> int:
        return (
            self.qdata.numel() * self.qdata.element_size()
            + self.scale.numel() * self.scale.element_size()
        )

    def bytes_per_slot(self) -> int:
        return self.mem_usage_bytes() // max(1, self.num_slots)


class Nvfp4CheckpointStore:
    """Packed block-16 NVFP4 (E2M1 + E4M3 scales + FP32 global scale) store
    in a layer-first checkpoint pool."""

    def __init__(
        self,
        *,
        num_layers: int,
        num_slots: int,
        codec: MambaStateCodec,
        device: str,
        alloc: Callable[..., torch.Tensor] = _empty,
    ):
        self.num_layers = num_layers
        self.num_slots = num_slots
        self.codec = codec
        self.device = device
        self.packed = alloc(
            (num_layers, num_slots, codec.row_bytes), torch.uint8, device
        )
        self._masked_amax_bufs: dict[int, torch.Tensor] = {}
        self._all_true_masks: dict[int, torch.Tensor] = {}
        self._layer_amax_buf: Optional[torch.Tensor] = None

    def _get_all_true_mask(self, bs: int) -> torch.Tensor:
        mask = self._all_true_masks.get(bs)
        if mask is None:
            mask = torch.ones((bs,), dtype=torch.bool, device=self.packed.device)
            self._all_true_masks[bs] = mask
        return mask

    def _get_masked_amax_buf(self, buffer_bs: int) -> torch.Tensor:
        buf = self._masked_amax_bufs.get(buffer_bs)
        if buf is None:
            buf = torch.zeros(
                (self.packed.shape[0], buffer_bs),
                dtype=torch.int32,
                device=self.packed.device,
            )
            self._masked_amax_bufs[buffer_bs] = buf
        return buf

    def _get_layer_amax_buf(self, n_items: int) -> torch.Tensor:
        if self._layer_amax_buf is None or self._layer_amax_buf.numel() < n_items:
            cap = max(32, n_items)
            self._layer_amax_buf = torch.zeros(
                (cap,), dtype=torch.int32, device=self.packed.device
            )
        return self._layer_amax_buf

    def store_layer_states(
        self, layer: int, src_states: torch.Tensor, dst_slots: torch.Tensor
    ) -> None:
        if dst_slots.numel() == 0:
            return
        if self.packed.is_cuda and src_states.is_cuda:
            from sglang.srt.mem_cache.pool_host.nvfp4_encode_triton import (
                encode_layer_states_to_nvfp4,
            )

            encode_layer_states_to_nvfp4(
                src_states,
                self.packed,
                layer,
                dst_slots,
                self.codec.data_bytes,
                self.codec.scale_bytes,
                self._get_layer_amax_buf(int(dst_slots.numel())),
            )
            return
        self.packed[layer, dst_slots] = self.codec.encode(src_states)

    def store_from_pool_masked(
        self,
        src_temporal: torch.Tensor,
        mask: torch.Tensor,
        src_slots: torch.Tensor,
        dst_slots: torch.Tensor,
    ) -> None:
        bs = int(mask.shape[0])
        if bs == 0:
            return
        from sglang.srt.mem_cache.pool_host.nvfp4_encode_triton import (
            encode_active_masked_to_nvfp4,
        )

        encode_active_masked_to_nvfp4(
            src_temporal,
            self.packed,
            mask,
            src_slots,
            dst_slots,
            self.codec.data_bytes,
            self.codec.scale_bytes,
            self._get_masked_amax_buf(bs),
        )

    def store_from_pool(
        self,
        src_temporal: torch.Tensor,
        src_slots: torch.Tensor,
        dst_slots: torch.Tensor,
    ) -> None:
        n = int(dst_slots.numel())
        if n == 0:
            return
        if (
            self.packed.is_cuda
            and src_temporal.is_cuda
            and src_temporal.dim() == 5
            and src_temporal.stride(4) == 1
            and src_temporal.stride(3) == src_temporal.shape[4]
            and src_temporal.stride(2) == src_temporal.shape[3] * src_temporal.shape[4]
        ):
            src_s = src_slots.to(
                device=self.packed.device, dtype=torch.int64
            ).contiguous()
            dst_s = dst_slots.to(
                device=self.packed.device, dtype=torch.int64
            ).contiguous()
            self.store_from_pool_masked(
                src_temporal, self._get_all_true_mask(n), src_s, dst_s
            )
        else:
            self.packed[:, dst_slots] = self.codec.encode(src_temporal[:, src_slots])

    def copy_to_pool(
        self,
        dst_temporal: torch.Tensor,
        src_slots: torch.Tensor,
        dst_slots: torch.Tensor,
    ) -> None:
        n = int(src_slots.numel())
        if n == 0:
            return
        used_triton = False
        if self.packed.is_cuda and dst_temporal.is_cuda and dst_temporal.dim() == 5:
            from sglang.srt.mem_cache.pool_host.nvfp4_encode_triton import (
                decode_nvfp4_to_active,
            )

            src_s = src_slots.to(
                device=self.packed.device, dtype=torch.int64
            ).contiguous()
            dst_s = dst_slots.to(
                device=self.packed.device, dtype=torch.int64
            ).contiguous()
            used_triton = decode_nvfp4_to_active(
                self.packed,
                dst_temporal,
                src_s,
                dst_s,
                self.codec.data_bytes,
                self.codec.scale_bytes,
            )
        if not used_triton:
            dst_temporal[:, dst_slots] = self.codec.decode(
                self.packed[:, src_slots]
            ).to(dst_temporal.dtype)

    def mem_usage_bytes(self) -> int:
        return self.packed.numel() * self.packed.element_size()

    def bytes_per_slot(self) -> int:
        return self.mem_usage_bytes() // max(1, self.num_slots)


class MambaCheckpointPool:
    def __init__(
        self,
        *,
        num_layers: int,
        num_slots: int,
        num_heads: int,
        head_v_dim: int,
        head_k_dim: int,
        conv_shapes: List[tuple],
        conv_dtype: torch.dtype,
        device: str,
        temporal_dtype: Optional[torch.dtype] = None,
        codec: Optional[MambaStateCodec] = None,
        slot_backing: Optional[SlotStateVmmOwner] = None,
    ):
        self.num_slots = num_slots
        self.device = device
        self.ple: Optional[PLECheckpoint] = None
        # With a backing owner, ``num_slots`` is the reservation: two checkpoint
        # slots per state slot, backed after capture (finalize_slots).
        self.codec = codec
        self._slot_backing = slot_backing
        alloc = (
            _empty
            if slot_backing is None
            else lambda shape, dtype, _device: slot_backing.alloc(
                shape, dtype, slot_dim=1, slot_scale=2, fill=None
            )
        )
        if codec is not None:
            self.temporal = Nvfp4CheckpointStore(
                num_layers=num_layers,
                num_slots=num_slots + 1,  # slot 0 reserved (matches MambaSlotAllocator)
                codec=codec,
                device=device,
                alloc=alloc,
            )
        else:
            self.temporal = Int8CheckpointStore(
                num_layers=num_layers,
                num_slots=num_slots + 1,  # slot 0 reserved (matches MambaSlotAllocator)
                num_heads=num_heads,
                head_v_dim=head_v_dim,
                head_k_dim=head_k_dim,
                device=device,
                alloc=alloc,
                scale_dtype=(
                    temporal_dtype if temporal_dtype is not None else torch.bfloat16
                ),
            )
        # conv windows stay at their native dtype (small); one buffer per conv
        # tensor in the State
        self.conv = [
            alloc((num_layers, num_slots + 1) + tuple(shape), conv_dtype, device)
            for shape in conv_shapes
        ]
        self.allocator = MambaSlotAllocator(size=num_slots, device=device)

    def finalize_slots(self, num_slots: int) -> None:
        """Serve ``num_slots`` checkpoint slots once the backing owner backed them."""
        backing = self._slot_backing
        if isinstance(self.temporal, Nvfp4CheckpointStore):
            self.temporal.packed = backing.live_view(self.temporal.packed)
        else:
            self.temporal.qdata = backing.live_view(self.temporal.qdata)
            self.temporal.scale = backing.live_view(self.temporal.scale)
        self.temporal.num_slots = num_slots + 1
        self.conv = [backing.live_view(c) for c in self.conv]
        self.num_slots = num_slots
        if self.ple is not None:
            self.ple.finalize_slots(num_slots)
        self.allocator.resize(num_slots)

    # ---- lifecycle (delegates to the embedded allocator) ----

    def alloc(self, n: int = 1):
        return self.allocator.alloc(n)

    def free(self, slots: torch.Tensor):
        if slots is None or slots.numel() == 0:
            return
        self.allocator.free(slots)

    def available_size(self) -> int:
        return self.allocator.available_size()

    def clear(self) -> None:
        """Release every checkpoint slot (radix flush/reset). The quantized data is
        left as-is; slots are reused/overwritten on the next store."""
        self.allocator.clear()

    # ---- state transfer between the active MambaPool and this store ----

    def store_from_active(self, active_mamba_pool, active_slots, ckpt_slots) -> None:
        """Publish a complete snapshot from the active pool."""
        self._store_gdn(active_mamba_pool, active_slots, ckpt_slots)
        if self.ple is not None:
            self.ple.store(active_slots, ckpt_slots)

    def _store_gdn(self, active_mamba_pool, active_slots, ckpt_slots):
        cache = active_mamba_pool.mamba_cache
        self.temporal.store_from_pool(cache.temporal, active_slots, ckpt_slots)
        for i, c in enumerate(self.conv):
            c[:, ckpt_slots] = cache.conv[i][:, active_slots]

    def store_from_active_masked(
        self,
        active_mamba_pool,
        mask: torch.Tensor,
        active_slots: torch.Tensor,
        ckpt_slots: torch.Tensor,
    ) -> None:
        """Async masked encode + conv copy for CUDA-graph-safe decode tracking.

        Qwen4 writes its own PLE snapshots at the model boundary. The final GDN
        layer runs before the N-gram commit and cannot snapshot its active row.
        """
        cache = active_mamba_pool.mamba_cache
        if (
            isinstance(self.temporal, Nvfp4CheckpointStore)
            and self.temporal.packed.is_cuda
        ):
            from sglang.srt.mem_cache.pool_host.nvfp4_encode_triton import (
                copy_active_conv_masked,
            )

            self.temporal.store_from_pool_masked(
                cache.temporal, mask, active_slots, ckpt_slots
            )
            for i, c in enumerate(self.conv):
                copy_active_conv_masked(
                    cache.conv[i], c, mask, active_slots, ckpt_slots
                )
            return
        valid = mask.bool() & (active_slots >= 0) & (ckpt_slots >= 0)
        if valid.any():
            self._store_gdn(active_mamba_pool, active_slots[valid], ckpt_slots[valid])

    def store_layer_states(
        self, layer: int, src_states: torch.Tensor, ckpt_slots: torch.Tensor
    ) -> None:
        assert isinstance(self.temporal, Nvfp4CheckpointStore)
        self.temporal.store_layer_states(layer, src_states, ckpt_slots)

    def load_to_active(self, active_mamba_pool, ckpt_slots, active_slots) -> None:
        """Dequantize temporal + copy conv from checkpoint slots into the active pool
        (the cache-hit copy-on-write)."""
        cache = active_mamba_pool.mamba_cache
        self.temporal.copy_to_pool(cache.temporal, ckpt_slots, active_slots)
        for i, c in enumerate(self.conv):
            cache.conv[i][:, active_slots] = c[:, ckpt_slots].to(cache.conv[i].dtype)
        if self.ple is not None:
            self.ple.restore(ckpt_slots, active_slots)

    @staticmethod
    def estimate_mem_usage_bytes(
        *,
        num_layers: int,
        num_slots: int,
        num_heads: int,
        head_v_dim: int,
        head_k_dim: int,
        conv_shapes: List[tuple],
        conv_dtype: torch.dtype,
        temporal_dtype: torch.dtype,
        codec: Optional[MambaStateCodec] = None,
        ple_bytes_per_slot: int = 0,
    ) -> dict:
        """Estimate the pool's HBM footprint (bytes) WITHOUT allocating, so a
        caller can check it against free memory before construction. Mirrors the
        real layout including the reserved slot 0."""
        slots = num_slots + 1  # slot 0 reserved (matches MambaSlotAllocator)
        conv_isz = torch.empty((), dtype=conv_dtype).element_size()
        if codec is not None:
            qdata = num_layers * slots * codec.data_bytes
            scale = num_layers * slots * (codec.row_bytes - codec.data_bytes)
        else:
            scale_isz = torch.empty((), dtype=temporal_dtype).element_size()
            qdata = (
                num_layers * slots * num_heads * head_v_dim * head_k_dim
            )  # int8 = 1B
            scale = num_layers * slots * num_heads * head_k_dim * scale_isz
        conv = 0
        for shape in conv_shapes:
            n = 1
            for s in shape:
                n *= int(s)
            conv += num_layers * slots * n * conv_isz
        return {
            "qdata": qdata,
            "scale": scale,
            "conv": conv,
            "total": qdata + scale + conv + slots * ple_bytes_per_slot,
        }

    def mem_usage_bytes(self) -> int:
        conv_bytes = sum(c.numel() * c.element_size() for c in self.conv)
        return (
            self.temporal.mem_usage_bytes()
            + conv_bytes
            + (self.ple.mem_usage_bytes() if self.ple else 0)
        )


def resolve_mamba_checkpoint_format(mamba_cfg) -> Optional[str]:
    if mamba_cfg is None:
        return None
    fmt = getattr(mamba_cfg, "mamba_checkpoint_format", None)
    if fmt == "none":
        return None
    if fmt is not None:
        return fmt
    if getattr(mamba_cfg, "enable_int8_mamba_checkpoint", False):
        return "int8"
    return None


def resolve_mamba_checkpoint_size(
    mamba_cfg, mamba_size: Optional[int]
) -> Optional[int]:
    if mamba_cfg is None:
        return None
    explicit = getattr(mamba_cfg, "mamba_checkpoint_size", None)
    if explicit is None:
        explicit = getattr(mamba_cfg, "int8_mamba_ckpt_size", None)
    if explicit is not None:
        return explicit
    return (2 * mamba_size) if mamba_size is not None else None


def maybe_init_int8_mamba_checkpoint_pool(
    *,
    mamba_size: int,
    cache_params,
    mamba_layer_ids: List[int],
    device: str,
    slot_backing: Optional[SlotStateVmmOwner] = None,
    short_conv_pool: Optional[ShortConvPool] = None,
    ngram_pool: Optional[NGramPool] = None,
) -> Optional[MambaCheckpointPool]:
    """Build the optional compressed ``MambaCheckpointPool`` (int8 or nvfp4)
    when ``--mamba-checkpoint-format`` (or legacy ``--enable-int8-mamba-checkpoint``)
    is set and a global server-args context exists, else return ``None``."""
    try:
        mamba = get_exec().mamba
    except ValueError:
        mamba = None
    checkpoint_format = resolve_mamba_checkpoint_format(mamba)
    if checkpoint_format is None:
        return None

    GB = 1 << 30
    H, d_v, d_k = cache_params.shape.temporal
    ckpt_size = resolve_mamba_checkpoint_size(mamba, mamba_size)
    assert ckpt_size is not None
    # Explicit sizes are fixed even when the active pool is sized after capture.
    if resolve_mamba_checkpoint_size(mamba, None) is not None:
        slot_backing = None
    kwargs = dict(
        num_layers=len(mamba_layer_ids),
        num_slots=ckpt_size,
        num_heads=H,
        head_v_dim=d_v,
        head_k_dim=d_k,
        conv_shapes=list(cache_params.shape.conv),
        conv_dtype=cache_params.dtype.conv,
        temporal_dtype=cache_params.dtype.temporal,
    )

    codec = None
    if checkpoint_format == "nvfp4":
        from sglang.srt.mem_cache.pool_host.mamba_state_codec import MambaStateCodec

        torch_device = torch.device(device)
        if torch_device.type == "cuda":
            cap = torch.cuda.get_device_capability(torch_device)
            if cap < (8, 9):
                raise ValueError(
                    "NVFP4 L1 Mamba checkpoint on CUDA requires SM89+ (Ada/Hopper/Blackwell) "
                    f"for FP8 E4M3 block scales, got SM{cap[0]}{cap[1]}."
                )
        codec = MambaStateCodec(
            checkpoint_format, (H, d_v, d_k), cache_params.dtype.temporal
        )

    ple_bytes = 0
    if (
        short_conv_pool is not None
        and ngram_pool is not None
        and (short_conv_pool.enabled or ngram_pool.enabled)
    ):
        if checkpoint_format != "nvfp4":
            raise ValueError(
                "INT8 Mamba checkpoints are incompatible with Qwen4 PLE side states"
            )
        ple_bytes = sum(
            t.nbytes // (mamba_size + 1)
            for t in (short_conv_pool.conv_state, ngram_pool.context)
            if t is not None
        )
    est = MambaCheckpointPool.estimate_mem_usage_bytes(
        **kwargs, codec=codec, ple_bytes_per_slot=ple_bytes
    )
    free_bytes = None
    if isinstance(device, str) and device.startswith("cuda"):
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
        except Exception:
            free_bytes = None
    logger.info(
        f"{checkpoint_format} mamba checkpoint pool: {ckpt_size} slots, "
        f"{est['total'] / GB:.2f}GB (qdata {est['qdata'] / GB:.2f} + scale "
        f"{est['scale'] / GB:.2f} + conv {est['conv'] / GB:.2f}); active mamba "
        f"pool {mamba_size} slots"
        + (f"; PLE {ple_bytes} bytes/slot" if ple_bytes else "")
        + (f"; free HBM {free_bytes / GB:.2f}GB" if free_bytes is not None else "")
    )
    if slot_backing is None and free_bytes is not None and est["total"] >= free_bytes:
        raise RuntimeError(
            f"{checkpoint_format} mamba checkpoint pool needs ~{est['total'] / GB:.2f}GB "
            f"but only {free_bytes / GB:.2f}GB HBM is free. Lower --mamba-checkpoint-size "
            f"(currently {ckpt_size}) or --mem-fraction-static."
        )

    pool = MambaCheckpointPool(
        device=device, codec=codec, slot_backing=slot_backing, **kwargs
    )
    if ple_bytes:
        from sglang.srt.mem_cache.ple_state_pool import PLECheckpoint

        pool.ple = PLECheckpoint(short_conv_pool, ngram_pool, ckpt_size, slot_backing)
    if checkpoint_format == "nvfp4":
        _warmup_nvfp4_checkpoint_kernels(pool, cache_params)
    return pool


def _warmup_nvfp4_checkpoint_kernels(pool: MambaCheckpointPool, cache_params) -> None:
    """Pre-compile NVFP4 Triton encode/decode kernels during engine init so
    serving suffers zero runtime JIT stalls."""
    if (
        not isinstance(pool.temporal, Nvfp4CheckpointStore)
        or not pool.temporal.packed.is_cuda
    ):
        return
    started = time.perf_counter()
    device = pool.temporal.packed.device
    num_layers = pool.temporal.packed.shape[0]
    H, V, K = cache_params.shape.temporal
    dtype = cache_params.dtype.temporal
    try:
        dummy_active = torch.empty((num_layers, 1, H, V, K), dtype=dtype, device=device)
        # Negative slot indices make both kernels exit immediately after JIT compile
        # without mutating any live checkpoint slot.
        neg_slot = torch.tensor([-1], dtype=torch.int64, device=device)
        pool.temporal.store_from_pool(dummy_active, neg_slot, neg_slot)
        pool.temporal.copy_to_pool(dummy_active, neg_slot, neg_slot)
        for src_dtype in (dtype, torch.float32):
            dummy_layer_src = torch.empty((1, H, V, K), dtype=src_dtype, device=device)
            pool.temporal.store_layer_states(0, dummy_layer_src, neg_slot)
        torch.cuda.synchronize(device)
        logger.info(
            "Warmed up NVFP4 checkpoint Triton kernels in %.2fs",
            time.perf_counter() - started,
        )
    except Exception as e:
        logger.warning("NVFP4 checkpoint kernel warmup skipped due to error: %s", e)
