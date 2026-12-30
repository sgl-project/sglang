# SPDX-License-Identifier: Apache-2.0
"""VAEs for the single-stage MAGI-2 checkpoint."""

import contextlib
import hashlib
import json
import time
from pathlib import Path
from typing import NamedTuple

import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch import nn

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.models.vaes.magi2 import (
    Magi2TurboVAEConfig,
    Magi2VideoVAEConfig,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_world_group,
    get_world_rank,
    world_group_is_initialized,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import (
    _Magi2WeightsLoader,
    remap_wan_pth_state_dict,
)
from sglang.multimodal_gen.runtime.loader.skipped_component import SkippedVAEStub
from sglang.multimodal_gen.runtime.models.vaes.magi2_audio_vae import (
    remap_stable_audio_decoder_state_dict,
)
from sglang.multimodal_gen.runtime.models.vaes.magi2_ear import Magi2EarVAE
from sglang.multimodal_gen.runtime.models.vaes.magi2_turbo_vae import Magi2TurboVAE
from sglang.multimodal_gen.runtime.models.vaes.magi2_wan import Magi2WanEncoder
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args.server_args import VAELoadMode
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import (
    resolve_component_precision_override,
)

logger = init_logger(__name__)

# Cap staging buffer size so CPU-offloaded VAEs still broadcast fast over
# xGMI/NVLink without spiking device memory at startup.
_VAE_BCAST_BUCKET_BYTES = 32 << 20


def _collect_state_layout(
    model: nn.Module, component_name: str
) -> tuple[list[torch.Tensor], int, int]:
    """Include names, shapes, dtypes and contiguity in the cross-rank layout check."""
    tensors: list[torch.Tensor] = []
    seen: set[int] = set()
    hasher = hashlib.sha256()
    hasher.update(component_name.encode("utf-8"))
    total_bytes = 0
    for kind, named in (
        ("P", model.named_parameters()),
        ("B", model.named_buffers()),
    ):
        for name, tensor in named:
            tid = id(tensor)
            if tid in seen:
                continue
            seen.add(tid)
            tensors.append(tensor)
            total_bytes += tensor.numel() * tensor.element_size()
            hasher.update(
                f"|{kind}:{name}:{tuple(tensor.shape)}:{tensor.dtype}:{int(tensor.is_contiguous())}".encode(
                    "utf-8"
                )
            )
    digest_i64 = int.from_bytes(hasher.digest()[:8], "little", signed=True)
    return tensors, total_bytes, digest_i64


def _max_noncontig_tensor_bytes(tensors: list[torch.Tensor]) -> int:
    return max((t.nbytes for t in tensors if not t.is_contiguous()), default=0)


def _device_guard(device):
    return (
        torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
    )


def _broadcast_tensors_bucketed(
    tensors: list[torch.Tensor],
    *,
    total_bytes: int,
    src_rank: int,
    is_src: bool,
    group: dist.ProcessGroup,
    bcast_device: torch.device,
    bucket: torch.Tensor | None = None,
    noncontig_scratch: torch.Tensor | None = None,
    bucket_bytes: int = _VAE_BCAST_BUCKET_BYTES,
) -> None:
    """Broadcast raw bytes of ``tensors`` from ``src_rank`` in flat ``uint8`` buckets.

    Callers may preallocate ``bucket`` and ``noncontig_scratch`` inside a
    collectively agreed preparation phase so any rank-local OOM aborts all
    ranks cleanly before entering ``dist.broadcast``.
    """
    if total_bytes <= 0:
        return
    with _device_guard(bcast_device):
        if bucket is None:
            bucket = torch.empty(
                min(total_bytes, bucket_bytes), dtype=torch.uint8, device=bcast_device
            )
        cap = bucket.numel()
        if noncontig_scratch is None and (size := _max_noncontig_tensor_bytes(tensors)):
            device = next(
                t.device for t in tensors if t.numel() and not t.is_contiguous()
            )
            noncontig_scratch = torch.empty(size, dtype=torch.uint8, device=device)

        pending = []
        pos = 0

        def flush():
            nonlocal pos
            if not pos:
                return
            dist.broadcast(bucket[:pos], src=src_rank, group=group)
            for dest, source in pending:
                dest.copy_(source)
            if bcast_device.type == "cuda":
                # Complete transfers across RCCL/NCCL streams before reusing storage.
                torch.cuda.current_stream(bcast_device).synchronize()
            pending.clear()
            pos = 0

        for tensor in tensors:
            if not tensor.numel():
                continue
            tensor = tensor.detach()
            if tensor.is_contiguous():
                raw = tensor.reshape(-1).view(torch.uint8)
            else:
                # Keep scratch isolated from outstanding contiguous copies.
                flush()
                raw = noncontig_scratch[: tensor.nbytes]
                scratch = raw.view(tensor.dtype).view_as(tensor)
                if is_src:
                    scratch.copy_(tensor)

            offset = 0
            while offset < raw.numel():
                take = min(raw.numel() - offset, cap - pos)
                part = raw[offset : offset + take]
                slot = bucket[pos : pos + take]
                if is_src:
                    slot.copy_(part)
                else:
                    pending.append((part, slot))
                offset += take
                pos += take
                if pos == cap:
                    flush()

            if not tensor.is_contiguous():
                flush()
                if not is_src:
                    tensor.copy_(scratch)
        flush()


def _ear_state(weights, stats, *, load_decoder: bool = True):
    # The convolution stack has the same key layout as Stable Audio. The
    # separate two-layer latent transformer and statistics are specific to εar.
    state = (
        remap_stable_audio_decoder_state_dict(weights, num_blocks=5)
        if load_decoder
        else {}
    )
    state["mean"] = stats["mean"].reshape(64)
    state["std"] = stats["std"].reshape(64)
    for name, tensor in weights.items():
        if name.startswith("encoder.layers."):
            # Two sequential stacks around each Oobleck residual unit.
            key = name.replace(".layers.", ".", 2)
            if ".layers." in key:
                prefix, suffix = key.split(".layers.")
                index, param = suffix.split(".", 1)
                member = ("snake1", "conv1", "snake2", "conv2")[int(index)]
                key = f"{prefix}.{member}.{param}"
            if key.endswith((".alpha", ".beta")):
                tensor = tensor.reshape(1, -1, 1)
            state[key] = tensor
            continue
        if not load_decoder or name.startswith("decoder.layers."):
            continue
        key = (
            name.removeprefix("transformers.")
            .removeprefix("rotary_pos_emb.")
            .replace(".self_attn.", ".")
            .replace(".ff.ff.0.proj.", ".up_gate.")
            .replace(".ff.ff.2.", ".down.")
            .replace(".gamma", ".weight")
            .replace(".beta", ".bias")
        )
        state[key] = tensor
    return {k: v.contiguous() for k, v in state.items()}


class _BroadcastInfo(NamedTuple):
    group: dist.ProcessGroup
    device: torch.device
    ctrl_group: dist.ProcessGroup
    ctrl_device: torch.device
    rank: int
    src: int
    world_size: int


class _BaseVAELoader(_Magi2WeightsLoader):
    rank_zero_only = True
    supports_world_broadcast = False
    dtype: torch.dtype

    def load_skipped_stub(
        self,
        component_model_path: str,
        server_args,
        component_name: str,
    ):
        server_args.model_paths[component_name] = component_model_path
        logger.info(
            "Skipping VAE weight loading for %s (--vae-load-mode %s)",
            component_name,
            server_args.vae_load_mode,
        )
        return SkippedVAEStub(component_name=component_name, dtype=self.dtype), 0.0

    def _resolve_world_broadcast(
        self, target_device: torch.device
    ) -> _BroadcastInfo | None:
        if (
            self.rank_zero_only
            or not self.supports_world_broadcast
            or not world_group_is_initialized()
            or not (dist.is_available() and dist.is_initialized())
        ):
            return None
        world = get_world_group()
        if world.world_size <= 1 or world.device_group is None:
            return None
        group = world.device_group
        cpu = torch.device("cpu")
        if dist.get_backend(group) == "gloo":
            device = cpu
        else:
            # Stage CPU-offloaded VAEs over the device fabric when available.
            device = (
                target_device
                if target_device.type in ("cuda", "npu")
                else self.target_device(False)
            )
            if device.type not in ("cuda", "npu"):
                if world.cpu_group is None:
                    return None
                group, device = world.cpu_group, cpu
        ctrl = world.cpu_group if world.cpu_group is not None else group
        return _BroadcastInfo(
            group,
            device,
            ctrl,
            cpu if dist.get_backend(ctrl) == "gloo" else device,
            world.rank_in_group,
            world.ranks[0],
            world.world_size,
        )

    def _load_local(self, path, device, *, encoder_only: bool = False):
        return (
            self.load_vae(path, load_decoder=not encoder_only)
            .to(device=device, dtype=self.dtype)
            .eval()
            .requires_grad_(False)
        )

    def _extract_broadcast_meta(self, model: nn.Module) -> tuple[int, int]:
        raise NotImplementedError

    def _build_empty_from_meta(
        self, meta0: int, meta1: int, device: torch.device
    ) -> nn.Module:
        raise NotImplementedError

    @staticmethod
    def _alloc_bcast_bucket(num_bytes: int, device: torch.device) -> torch.Tensor:
        return torch.empty(num_bytes, dtype=torch.uint8, device=device)

    def _load_via_world_broadcast(
        self,
        path: Path,
        device: torch.device,
        component_name: str,
        bcast_info: _BroadcastInfo,
        *,
        encoder_only: bool = False,
    ) -> nn.Module:
        bcast_group, bcast_device, ctrl_group, ctrl_device, rank, src_rank, ws = (
            bcast_info
        )
        t0 = time.perf_counter()
        # Preallocate control buffers before disk/model allocation so even an
        # OOM during load, to_empty, or staging-bucket allocation reports failure
        # cleanly without hanging peers.
        header = torch.zeros(5, dtype=torch.int64, device=ctrl_device)
        prep_err = torch.zeros(1, dtype=torch.int64, device=ctrl_device)

        rank0_error: BaseException | None = None
        model: nn.Module | None = None
        tensors: list[torch.Tensor] = []
        if rank == 0:
            try:
                model = self._load_local(path, device, encoder_only=encoder_only)
                m0, m1 = self._extract_broadcast_meta(model)
                tensors, total_bytes, digest_i64 = _collect_state_layout(
                    model, component_name
                )
                header[0] = 0
                header[1] = total_bytes
                header[2] = digest_i64
                header[3] = m0
                header[4] = m1
            except Exception as exc:
                rank0_error = exc
                header[0] = 1

        dist.broadcast(header, src=src_rank, group=ctrl_group)
        failed, expected_bytes, expected_digest, m0, m1 = header.tolist()
        if failed:
            if rank0_error is not None:
                raise rank0_error
            raise RuntimeError(
                f"MAGI-2 {component_name}: rank 0 failed while loading {path}"
            )

        prep_error: BaseException | None = None
        bucket: torch.Tensor | None = None
        noncontig_scratch: torch.Tensor | None = None
        try:
            if rank != 0:
                model = self._build_empty_from_meta(m0, m1, device)
                tensors, local_bytes, local_digest = _collect_state_layout(
                    model, component_name
                )
                if local_bytes != expected_bytes or local_digest != expected_digest:
                    raise RuntimeError(
                        f"MAGI-2 {component_name}: rank {rank} state layout "
                        f"({local_bytes} B, digest={local_digest}) disagrees "
                        f"with rank 0 ({expected_bytes} B, digest={expected_digest})"
                    )
            if expected_bytes > 0:
                cap = min(expected_bytes, _VAE_BCAST_BUCKET_BYTES)
                with _device_guard(bcast_device):
                    bucket = self._alloc_bcast_bucket(cap, bcast_device)
                max_nc = _max_noncontig_tensor_bytes(tensors)
                if max_nc > 0:
                    noncontig_scratch = self._alloc_bcast_bucket(max_nc, device)
        except Exception as exc:
            prep_error = exc

        prep_err.fill_(1 if prep_error is not None else 0)
        dist.all_reduce(prep_err, op=dist.ReduceOp.MAX, group=ctrl_group)
        if int(prep_err.item()) != 0:
            del bucket, noncontig_scratch
            if prep_error is not None:
                raise prep_error
            raise RuntimeError(
                f"MAGI-2 {component_name}: a peer rank failed while preparing "
                "to receive broadcast weights from rank 0"
            )

        if expected_bytes > 0:
            _broadcast_tensors_bucketed(
                tensors,
                total_bytes=expected_bytes,
                src_rank=src_rank,
                is_src=(rank == 0),
                group=bcast_group,
                bcast_device=bcast_device,
                bucket=bucket,
                noncontig_scratch=noncontig_scratch,
            )
        del bucket, noncontig_scratch

        if rank == 0:
            logger.info(
                "[magi2] %s loaded on rank 0 and broadcast %.1f MiB to %d ranks in %.2fs",
                component_name,
                expected_bytes / (1024 * 1024),
                ws,
                time.perf_counter() - t0,
            )
        return model

    def load_customized(self, component_model_path, server_args, component_name):
        override = resolve_component_precision_override(server_args, component_name)
        if override is not None and override != self.dtype:
            raise ValueError(f"MAGI-2 {component_name} requires {self.dtype}")
        if (
            self.rank_zero_only
            and world_group_is_initialized()
            and get_world_rank() != 0
        ):
            return nn.Identity()
        encoder_only = server_args.vae_load_mode == VAELoadMode.ENCODER_ONLY.value
        device = self.target_device(
            server_args.should_start_component_on_cpu(component_name)
        )
        path = Path(component_model_path)
        bcast_info = self._resolve_world_broadcast(device)
        if bcast_info is not None:
            model = self._load_via_world_broadcast(
                path, device, component_name, bcast_info, encoder_only=encoder_only
            )
        else:
            model = self._load_local(path, device, encoder_only=encoder_only)
        self._post_load_optimize(model, device)
        return model

    @staticmethod
    def _post_load_optimize(model: nn.Module, device: torch.device) -> None:
        return None


class _MissingWanEncoder(nn.Module):
    def encode(self, pixels):
        raise FileNotFoundError(
            "MAGI-2 first frames and visual references require vae/Wan2.2_VAE.pth"
        )

    def encode_video_streaming(self, frames, device=None):
        return self.encode(frames)


class Magi2BaseWanLoader(_BaseVAELoader):
    # Load on every SP rank (~510 MB FP32; offloaded to CPU outside
    # ReferenceStage when component offloading is enabled) so multi-reference
    # cache misses shard Wan2.2 VAE encoding across all ranks. Rank 0 reads
    # the pickle checkpoint once and broadcasts weights to peers.
    rank_zero_only = False
    supports_world_broadcast = True
    supports_encoder_only_vae_load = True
    dtype = torch.float32

    @staticmethod
    def _extract_broadcast_meta(model: nn.Module) -> tuple[int, int]:
        return (0, 0) if isinstance(model, _MissingWanEncoder) else (1, 0)

    def _build_empty_from_meta(
        self, meta0: int, meta1: int, device: torch.device
    ) -> nn.Module:
        del meta1
        if meta0 == 0:
            return _MissingWanEncoder().eval().requires_grad_(False)
        config = Magi2VideoVAEConfig(
            load_decoder=False, use_parallel_encode=False, use_parallel_decode=False
        )
        with torch.device("meta"):
            model = Magi2WanEncoder(config)
        return (
            model.to(dtype=self.dtype)
            .to_empty(device=device)
            .eval()
            .requires_grad_(False)
        )

    @staticmethod
    def load_vae(path, *, load_decoder: bool = True):
        del load_decoder
        checkpoint = path / "Wan2.2_VAE.pth"
        if not checkpoint.is_file():
            # Text and audio-only requests can use a decoder-only installation.
            return _MissingWanEncoder()
        config = Magi2VideoVAEConfig(
            load_decoder=False, use_parallel_encode=False, use_parallel_decode=False
        )
        with torch.device("meta"):
            model = Magi2WanEncoder(config)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = remap_wan_pth_state_dict(
            {k: v for k, v in weights.items() if not k.startswith("decoder.")}
        )
        model.load_state_dict(state, strict=True, assign=True)
        return model

    @staticmethod
    def _post_load_optimize(model: nn.Module, device: torch.device) -> None:
        if not isinstance(model, Magi2WanEncoder):
            return
        from sglang.multimodal_gen.runtime.models.vaes.wan_vae_cuda_opt import (
            maybe_optimize_wan_vae,
        )

        maybe_optimize_wan_vae(model)
        if (
            current_platform.is_rocm()
            and device.type == "cuda"
            and envs.SGLANG_MAGI2_ROCM_VAE_WARMUP
        ):
            # Pre-compile MIOpen conv plans and verify exact norm+SiLU post-ops
            # for the primary aspect buckets so the first multi-ref request is warm.
            with torch.no_grad():
                for h, w in ((1024, 1024), (768, 1360), (1360, 768)):
                    dummy = torch.zeros(
                        (1, 3, 1, h, w), device=device, dtype=torch.float32
                    )
                    _ = model.encode(dummy)
                    del dummy
            torch.cuda.synchronize(device)


class Magi2EarLoader(_BaseVAELoader):
    # Replicate across SP ranks (~564 MiB FP32; CPU-offloaded outside Stage 1/5
    # under component offload) so multi-ref Stage 1 can overlap EAR-VAE audio
    # encoding on a light peer rank with Wan2.2 video encoding on heavy ranks.
    rank_zero_only = False
    supports_world_broadcast = True
    supports_encoder_only_vae_load = True
    dtype = torch.float32

    @staticmethod
    def _extract_broadcast_meta(model: nn.Module) -> tuple[int, int]:
        return (1 if getattr(model, "decoder", None) is not None else 0, 0)

    def _build_empty_from_meta(
        self, meta0: int, meta1: int, device: torch.device
    ) -> nn.Module:
        del meta1
        with torch.device("meta"):
            model = Magi2EarVAE(load_decoder=bool(meta0))
        return (
            model.to(dtype=self.dtype)
            .to_empty(device=device)
            .eval()
            .requires_grad_(False)
        )

    @staticmethod
    def load_vae(path, *, load_decoder: bool = True):
        weights = torch.load(
            path / "pretrained_weight" / "ear_vae_44k.pyt",
            map_location="cpu",
            weights_only=True,
        )
        stats = load_file(path.parent / "base" / "audio_latent_stats.safetensors")
        with torch.device("meta"):
            model = Magi2EarVAE(load_decoder=load_decoder)
        model.load_state_dict(
            _ear_state(weights, stats, load_decoder=load_decoder),
            strict=True,
            assign=True,
        )
        return model

    @staticmethod
    def _post_load_optimize(model: nn.Module, device: torch.device) -> None:
        if isinstance(model, Magi2EarVAE):
            model.fold_weight_norm()
            if torch.cuda.is_available():
                model.enable_gpu_fast_path()
                if (
                    current_platform.is_rocm()
                    and device.type == "cuda"
                    and envs.SGLANG_MAGI2_ROCM_VAE_WARMUP
                ):
                    model.warmup_gpu()


class Magi2BaseTurboLoader(_BaseVAELoader):
    rank_zero_only = False
    supports_world_broadcast = True
    supports_encoder_only_vae_load = True
    dtype = torch.bfloat16

    def should_skip_component_load(self, server_args, component_name: str) -> bool:
        del component_name
        # Turbo VAE is decoder-only and unused during encode-only rollouts.
        return server_args.vae_load_mode != VAELoadMode.FULL.value

    @staticmethod
    def _extract_broadcast_meta(model: nn.Module) -> tuple[int, int]:
        arch = model.config.arch_config
        return int(arch.first_chunk_size), int(arch.step_size)

    def _build_empty_from_meta(
        self, meta0: int, meta1: int, device: torch.device
    ) -> nn.Module:
        config = Magi2TurboVAEConfig(use_parallel_decode=False)
        config.arch_config.first_chunk_size = meta0
        config.arch_config.step_size = meta1
        with torch.device("meta"):
            model = Magi2TurboVAE(config)
        return (
            model.to(dtype=self.dtype)
            .to_empty(device=device)
            .eval()
            .requires_grad_(False)
        )

    @staticmethod
    def load_vae(path, *, load_decoder: bool = True):
        del load_decoder
        # The architecture matches the preview Turbo decoder, but the weights
        # are already inference-only and the window sizes come from the release.
        config = Magi2TurboVAEConfig(use_parallel_decode=False)
        arch = config.arch_config
        params = json.loads((path / "config.json").read_text())
        for key, value in params.items():
            if key.startswith("_"):
                continue
            if isinstance(value, list):
                value = tuple(value)
            if (
                key in ("first_chunk_size", "step_size")
                and isinstance(value, int)
                and value > 0
            ):
                setattr(arch, key, value)
            elif value != getattr(arch, key, None):
                raise ValueError(f"Unsupported MAGI-2 Turbo decoder {key}={value}")
        with torch.device("meta"):
            model = Magi2TurboVAE(config)
        model.load_state_dict(
            load_file(path / "model.safetensors"), strict=True, assign=True
        )
        return model

    @staticmethod
    def _post_load_optimize(model: nn.Module, device: torch.device) -> None:
        if isinstance(model, Magi2TurboVAE) and torch.cuda.is_available():
            model.enable_gpu_ndhwc_fast_path()
            if (
                current_platform.is_rocm()
                and device.type == "cuda"
                and envs.SGLANG_MAGI2_ROCM_VAE_WARMUP
            ):
                model.warmup_gpu()
