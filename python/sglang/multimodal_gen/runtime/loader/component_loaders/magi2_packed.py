# SPDX-License-Identifier: Apache-2.0
"""Load packed MAGI-2 Base experts and their dense and router weights."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import ExitStack

import torch
from safetensors import safe_open

from sglang.multimodal_gen.runtime.loader.weight_readers.parallel_safetensors import (
    read_safetensors_header,
)


def _untile(scales: torch.Tensor, k: int) -> torch.Tensor:
    # cuBLAS scale tiles store 128 rows x 4 blocks in [32, 4, 4] order.
    return (
        scales.view(torch.uint8)
        .reshape(-1, k // 64, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(scales.shape)
    )


def _group_gate_up(x: torch.Tensor) -> torch.Tensor:
    # Checkpoint [all gate | all up] -> CuTe [64 up | 64 gate] per tile.
    gate, up = x.chunk(2, dim=1)
    return torch.stack(
        (up.unflatten(1, (-1, 64)), gate.unflatten(1, (-1, 64))), dim=2
    ).reshape_as(x)


def _repack(q: torch.Tensor, scales: torch.Tensor, *, gate_up: bool):
    e, m, half_k = q.shape
    # Comfy puts the even value in the high nibble. FlashInfer uses the low one.
    q = (q << 4) | (q >> 4)
    sf = scales.view(torch.uint8)
    if gate_up:
        q = _group_gate_up(q)
        rows = _group_gate_up(_untile(sf, half_k * 2))
        sf = rows.reshape(-1, 4, 32, half_k // 32, 4).permute(0, 3, 2, 1, 4)
    return q, sf.reshape(e * m, half_k // 8)


def _decode_dense(
    dest: torch.Tensor, q: torch.Tensor, scales: torch.Tensor, alpha: torch.Tensor
):
    k = dest.shape[1]
    pos = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    lut = torch.tensor(pos + [-x for x in pos], device=q.device, dtype=torch.float32)
    # Bound intermediate indices even for the 98,304-row gate/up projection.
    for start in range(0, len(dest), 1024):
        sl = slice(start, start + 1024)
        codes = torch.stack((q[sl] >> 4, q[sl] & 15), dim=-1).reshape(-1, 16)
        sf = _untile(scales[sl], k).view(torch.float8_e4m3fn).float()
        values = lut[codes.long()] * (sf.reshape(-1, 1) * alpha)
        dest[sl].copy_(values.reshape(-1, k))


def _map_dense_projection(dest: torch.Tensor) -> None:
    # Decoded projections have no BF16 span in an NVFP4 checkpoint. Reserve
    # disk space before mapping so a full scratch volume cannot SIGBUS a worker.
    with tempfile.NamedTemporaryFile() as f:
        os.posix_fallocate(f.fileno(), 0, dest.nbytes)
        storage = torch.from_file(
            f.name, shared=True, size=dest.numel(), dtype=dest.dtype, device="cpu"
        )
        dest.set_(storage.view(dest.shape))


class Magi2PackedCheckpoint:
    def __init__(self, files, shard, device):
        self.files = files.copy()
        self.stack = ExitStack()
        self.handles = {}
        self.expert_files: dict[torch.Tensor, tuple[str, int]] | None = None
        self._headers = {}
        self.rows = slice(*shard.row_range) if shard.row_range else slice(None)
        self.total = shard.num_heads * shard.num_experts
        self.shard = shard
        self.device = device
        self.stream_heads = shard.ep_size in (1, 2)
        self.compute = (
            device
            if device.type == "cuda"
            else torch.device("cuda", torch.cuda.current_device())
        )

    def use_bf16_dense(self, files: dict[str, str]) -> None:
        # Only override quantized projections. The regular loader checks BF16 shapes
        # and dtypes, and still reads the experts and routers from the NVFP4 index.
        for key in tuple(self.files):
            if not key.endswith(".comfy_quant") or ".moe_mlp." in key:
                continue
            prefix = key.removesuffix("comfy_quant")
            weight = prefix + "weight"
            if weight not in files:
                raise ValueError(f"Missing MAGI-2 BF16 projection {weight}")
            self.files[weight] = files[weight]
            for suffix in ("comfy_quant", "weight_scale", "weight_scale_2"):
                del self.files[prefix + suffix]

    def _file(self, key):
        path = self.files.pop(key)
        if path not in self.handles:
            self.handles[path] = self.stack.enter_context(
                safe_open(path, framework="pt", device="cpu")
            )
        return self.handles[path]

    def _read(self, key, *, shape, dtype, expert=False, rows=None):
        if key not in self.files:
            raise ValueError(f"Missing MAGI-2 packed tensor {key}")
        path = self.files[key]
        handle = self._file(key)
        src = handle.get_slice(key)
        scalar = not shape and src.get_shape() in ([], [1])
        if (not scalar and src.get_shape() != list(shape)) or src.get_dtype() != dtype:
            raise ValueError(
                f"{key}: expected {shape} {dtype}, got {src.get_shape()} {src.get_dtype()}"
            )
        if scalar:
            return handle.get_tensor(key).reshape(())
        if expert and rows is None:
            rows = self.rows
        tensor = src[rows if rows is not None else slice(None)]
        if expert and self.expert_files is not None:
            # Both layouts shard contiguous rows, but GPTQ stores a full head per row.
            if path not in self._headers:
                self._headers[path] = read_safetensors_header(path)
            start, header = self._headers[path]
            begin, end = header[key]["data_offsets"]
            if (
                not tensor.is_contiguous()
                or end - begin != tensor.nbytes * self.shard.ep_size
            ):
                raise ValueError(f"Invalid packed expert span for {key}")
            self.expert_files[tensor] = (
                path,
                start + begin + self.shard.ep_rank * tensor.nbytes,
            )
        return tensor

    def _projection(self, name, m, k, *, expert):
        if m % 128 or k % 64:
            raise ValueError(f"{name}: NVFP4 requires 128-row and 64-column alignment")
        key = name + ".comfy_quant"
        if key not in self.files:
            raise ValueError(f"Missing MAGI-2 NVFP4 metadata {key}")
        metadata = self._file(key).get_tensor(key)
        if (
            metadata.dtype != torch.uint8
            or metadata.ndim != 1
            or metadata.numel() > 4096
        ):
            raise ValueError(f"Invalid MAGI-2 NVFP4 metadata {key}")
        cfg = json.loads(bytes(metadata.tolist()))
        count = self.total if expert else 1
        if cfg.get("format") != "nvfp4" or cfg.get("num_experts", count) != count:
            raise ValueError(f"Invalid NVFP4 format or expert count for {name}")
        batch = (count,) if expert else ()
        q = self._read(
            name + ".weight", shape=(*batch, m, k // 2), dtype="U8", expert=expert
        )
        sf = self._read(
            name + ".weight_scale",
            shape=(*batch, m, k // 16),
            dtype="F8_E4M3",
            expert=expert,
        )
        alpha = self._read(
            name + ".weight_scale_2", shape=batch, dtype="F32", expert=expert
        )
        if not (torch.isfinite(alpha) & (alpha > 0)).all():
            raise ValueError(f"{name}: invalid NVFP4 global scale")
        if self.stream_heads and expert:
            return q, sf, alpha
        return tuple(t.to(self.compute, non_blocking=True) for t in (q, sf, alpha))

    def _gptq_experts(self, prefix, experts):
        # Unlike NVFP4, GPTQ stores one entire routing head per leading row.
        n, d, i = (
            experts.num_experts_per_head,
            experts.head_dim,
            experts.intermediate_size,
        )
        if (n, d, i) != (256, 512, 2048):
            raise ValueError("Unsupported MAGI-2 GPTQ expert dimensions")
        rows = self.shard.row_range
        heads = slice(rows[0] // n, rows[1] // n) if rows else slice(None)
        packed = []
        for name, m, k in (("w13", n * 2 * i, d), ("w2", n * d, i)):
            for suffix, shape, dtype in (
                ("q", (m, k // 2), "U8"),
                ("s", (k // 64, m), "BF16"),
                ("z", (k // 64, m), "U8"),
            ):
                t = self._read(
                    f"{prefix}experts.{name}_{suffix}",
                    shape=(self.shard.num_heads, *shape),
                    dtype=dtype,
                    expert=True,
                    rows=heads,
                )
                packed.append(
                    t if self.stream_heads else t.to(self.compute, non_blocking=True)
                )
        return tuple(packed)

    def _experts(self, prefix, experts):
        i, d = experts.intermediate_size, experts.head_dim
        packed = []
        for suffix, m, k in (("W_gate_up", 2 * i, d), ("W_down", d, i)):
            name = prefix + suffix
            if self.shard.ep_size == 1 and name in self.files:
                from sglang.kernels.ops.diffusion.gemm.magi2_moe_fp4_sm120 import (
                    Magi2Sm120Experts,
                )

                weight = self._read(name, shape=(self.total, m, k), dtype="BF16")
                packed.extend(Magi2Sm120Experts.pack_host(weight, self.compute))
                continue
            q, sf, alpha = self._projection(name, m, k, expert=True)
            if not self.stream_heads:
                q, sf = _repack(q, sf, gate_up=suffix == "W_gate_up")
            packed.extend((q, sf, alpha))
        return tuple(packed)

    @torch.no_grad()
    def load(self, model, tier, checkpoint_key):
        # Keep zero-length parameters for the same released-weight contract as BF16 loading.
        for idx in model.config.moe_layers:
            model.blocks[idx].mlp.moe_mlp.experts._maybe_release_bf16_weights(True)
        mapped = self.device.type == "cpu" and (
            tier.expert_fmt == "gptq_int4"
            or (self.shard.ep_size == 1 and self.expert_files is not None)
        )
        if mapped:
            model.layerwise_prefer_mapped = True
        model.to_empty(device=self.device)
        model.post_load_weights()
        read_experts = (
            self._gptq_experts if tier.expert_fmt == "gptq_int4" else self._experts
        )
        with self.stack:
            for target, dest in model.state_dict(keep_vars=mapped).items():
                if ".moe_mlp.experts." in target:
                    continue
                key = checkpoint_key(target)
                prefix = key.removesuffix(".weight")
                if key.endswith(".weight") and prefix + ".comfy_quant" in self.files:
                    if dest.ndim != 2 or dest.dtype != torch.bfloat16:
                        raise ValueError(f"Unsupported packed MAGI-2 projection {key}")
                    if mapped:
                        _map_dense_projection(dest)
                    _decode_dense(
                        dest, *self._projection(prefix, *dest.shape, expert=False)
                    )
                else:
                    router = ".moe_mlp.router." in key
                    shape = (self.total, *dest.shape[1:]) if router else dest.shape
                    dtype = {torch.float32: "F32", torch.bfloat16: "BF16"}[dest.dtype]
                    source = self._read(
                        key,
                        shape=shape,
                        dtype=dtype,
                        rows=self.rows if router else None,
                    )
                    if mapped:
                        if source.shape != dest.shape or source.dtype != dest.dtype:
                            raise ValueError(f"Mapped weight mismatch for {key}")
                        dest.set_(source)
                    else:
                        dest.copy_(source)
            for idx, block in enumerate(model.blocks):
                packed = None
                if idx in model.config.moe_layers:
                    packed = read_experts(
                        f"block.layers.{idx}.mlp.moe_mlp.", block.mlp.moe_mlp.experts
                    )
                model.apply_tier_to_block(idx, tier, packed_experts=packed)
            if self.files:
                raise ValueError(
                    f"Unexpected MAGI-2 packed tensors: {sorted(self.files)[:4]}"
                )
        return model.eval().requires_grad_(False)
