# SPDX-License-Identifier: Apache-2.0
"""Opt-in FlashInfer PCIe-IPC all-reduce and all-gather for diffusion groups."""

from __future__ import annotations

import logging
import math
import socket
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.platforms import current_platform

logger = logging.getLogger(__name__)

SUPPORTED_WORLD_SIZES = (2, 4, 8)
AR_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
AG_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
PACK_BYTES = 16

# 4 MiB chunks keep IPC slabs small (36 MiB AR / 16 MiB AG at ws=2) and L2-hot
# while serving arbitrarily large tensors; >2-rank switch AR stays single-shot
# up to 64 MiB; >2 GPUs sharing one PHB root complex cap strictly at 256 KiB.
DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024
MULTI_RANK_SWITCH_AR_MAX_BYTES = 64 * 1024 * 1024
SINGLE_PHB_MULTI_GPU_MAX_BYTES = 256 * 1024
PROFILE_ROOTCPLX = "rootcplx-noswitch"


def _should_skip_fabric(
    *,
    cpu_group: ProcessGroup,
    device: torch.device,
    world_size: int,
    unique_name: str,
) -> bool:
    from sglang.multimodal_gen.runtime.platforms.cuda import (
        device_id_to_physical_device_id,
    )

    members: list[Any] = [None] * world_size
    dist.all_gather_object(
        members,
        (socket.gethostname(), device_id_to_physical_device_id(device.index)),
        group=cpu_group,
    )
    hosts = {host for host, _ in members}
    if len(hosts) > 1:
        logger.warning(
            f"FlashInfer PCIe-IPC disabled for {unique_name} "
            f"(group spans multiple hosts {sorted(hosts)}); falling back to NCCL."
        )
        return True
    phys_ids = sorted({pid for _, pid in members})
    if current_platform.is_full_nvlink(phys_ids):
        logger.info(
            f"FlashInfer PCIe-IPC skipped for {unique_name}: full NVLink fabric detected"
        )
        return True
    return False


def maybe_create_pcie_ipc_comm(
    *,
    group: ProcessGroup,
    cpu_group: ProcessGroup,
    device: torch.device,
    ranks: Sequence[int],
    unique_name: str,
    global_world_size: int,
) -> PcieIpcCommunicator | None:
    rank_tuple = tuple(ranks)
    world_size = len(rank_tuple)
    if (
        not envs.SGLANG_DIFFUSION_ENABLE_PCIE_IPC_COMM
        or world_size not in SUPPORTED_WORLD_SIZES
        or not current_platform.is_cuda()
    ):
        return None

    explicit_max_bytes = envs.SGLANG_DIFFUSION_PCIE_IPC_MAX_BYTES
    if explicit_max_bytes is not None and explicit_max_bytes < PACK_BYTES:
        return None

    # FlashInfer classifies NVLink (< HOSTBRIDGE) as switch-paired, and importing
    # flashinfer costs ~3 s even when unused.
    if _should_skip_fabric(
        cpu_group=cpu_group,
        device=device,
        world_size=world_size,
        unique_name=unique_name,
    ):
        return None

    try:
        from flashinfer.comm import PcieIpcAllGatherWorkspace  # noqa: F401
        from flashinfer.comm import PcieIpcAllReduceWorkspace  # noqa: F401
        from flashinfer.comm import pcie_ipc_default_cache_path  # noqa: F401
        from flashinfer.comm import (
            resolve_pcie_ipc_profile,
        )
    except ImportError:
        logger.warning(
            "SGLANG_DIFFUSION_ENABLE_PCIE_IPC_COMM is set but FlashInfer lacks "
            "PCIe-IPC workspaces; falling back to NCCL."
        )
        return None

    if explicit_max_bytes is not None:
        max_bytes: int | None = explicit_max_bytes - explicit_max_bytes % PACK_BYTES
    elif (
        global_world_size > 2
        and resolve_pcie_ipc_profile(group, device=device).profile == PROFILE_ROOTCPLX
    ):
        max_bytes = SINGLE_PHB_MULTI_GPU_MAX_BYTES
    else:
        max_bytes = None

    comm = PcieIpcCommunicator(
        group=group,
        cpu_group=cpu_group,
        ranks=rank_tuple,
        group_name=unique_name,
        max_bytes=max_bytes,
    )
    logger.info(
        f"FlashInfer PCIe-IPC enabled for {unique_name} "
        f"(world={world_size}/{global_world_size}, ranks={rank_tuple}, "
        f"max_bytes={comm.max_bytes}, ar_ws={comm.ar_workspace_bytes}, "
        f"ag_ws={comm.ag_workspace_bytes})"
    )
    return comm


class PcieIpcCommunicator:
    """Adapter between GroupCoordinator and FlashInfer PCIe-IPC workspaces."""

    def __init__(
        self,
        *,
        group: ProcessGroup,
        cpu_group: ProcessGroup,
        ranks: tuple[int, ...],
        group_name: str,
        max_bytes: int | None,
        ar_workspace_bytes: int | None = None,
        ag_workspace_bytes: int | None = None,
    ) -> None:
        self.group = group
        self.cpu_group = cpu_group
        self.ranks = ranks
        self.group_name = group_name
        self.world_size = len(ranks)
        self.max_bytes = max_bytes
        if ar_workspace_bytes is None:
            if self.world_size == 2:
                ar_workspace_bytes = (
                    DEFAULT_CHUNK_BYTES
                    if max_bytes is None
                    else min(max_bytes, DEFAULT_CHUNK_BYTES)
                )
            else:
                ar_workspace_bytes = (
                    MULTI_RANK_SWITCH_AR_MAX_BYTES if max_bytes is None else max_bytes
                )
        if ag_workspace_bytes is None:
            ag_workspace_bytes = (
                DEFAULT_CHUNK_BYTES
                if max_bytes is None
                else min(max_bytes, DEFAULT_CHUNK_BYTES)
            )
        self.ar_workspace_bytes = ar_workspace_bytes
        self.ag_workspace_bytes = ag_workspace_bytes
        # One 2-byte AR workspace serves both BF16 and FP16.
        self._ar_workspace: Any = None
        self._ar_failed = False
        self._ag_workspaces: dict[torch.dtype, Any] = {}
        self._ag_failed: set[torch.dtype] = set()
        self._ar_tuned_hiddens: set[tuple[torch.dtype, int]] = set()
        self._ar_resolved_keys: set[tuple[int, int, torch.dtype]] = set()

    def _is_eligible(
        self,
        inp: torch.Tensor,
        dtypes: tuple[torch.dtype, ...],
        min_bytes: int,
    ) -> bool:
        nbytes = inp.nbytes
        return (
            not torch.is_grad_enabled()
            and inp.dtype in dtypes
            and inp.is_contiguous()
            and nbytes >= min_bytes
            and (self.max_bytes is None or nbytes <= self.max_bytes)
            and nbytes % PACK_BYTES == 0
            and inp.data_ptr() % PACK_BYTES == 0
        )

    def _build_ar_workspace(self) -> Any:
        from flashinfer.comm import (
            PcieIpcAllReduceWorkspace,
            pcie_ipc_default_cache_path,
        )

        max_numel = self.ar_workspace_bytes // torch.bfloat16.itemsize
        rank_tag = "-".join(str(r) for r in self.ranks)
        # Include subgroup ranks so sibling groups (e.g. {0,1} and {2,3}) never
        # race on one autotune cache file.
        cache_path = str(
            Path(pcie_ipc_default_cache_path(self.world_size)).parent
            / f"diffusion_pcie_ipc_ar_ws{self.world_size}_r{rank_tag}.json"
        )
        try:
            ws = PcieIpcAllReduceWorkspace(
                group=self.group,
                max_numel=max_numel,
                dtype=torch.bfloat16,
                tune_batches=None,
                tune_cache=cache_path,
            )
        except Exception as exc:
            logger.warning(
                f"FlashInfer PCIe-IPC all-reduce workspace failed for {self.group_name} "
                f"(max_numel={max_numel}): {exc}; falling back to NCCL."
            )
            self._ar_failed = True
            return None

        self._ar_workspace = ws
        logger.info(
            f"FlashInfer PCIe-IPC all-reduce workspace built for {self.group_name} "
            f"(world={self.world_size}, max_numel={max_numel}, "
            f"profile={ws.profile}, memop={ws.memop_supported})"
        )
        return ws

    def _tune_ar(self, ws: Any, dtype: torch.dtype, hidden: int) -> None:
        from flashinfer.autotuner import AutoTuner

        if torch.cuda.is_current_stream_capturing() or AutoTuner.get().is_tuning_mode:
            return
        self._ar_tuned_hiddens.add((dtype, hidden))
        # ws.tune() clears FlashInfer's in-process resolved cache and skips
        # profiling for buckets already cached on disk.
        self._ar_resolved_keys.clear()
        try:
            tuned = ws.tune([hidden], dtype=dtype, tune_group=self.cpu_group)
        except Exception as exc:
            logger.warning(
                f"FlashInfer PCIe-IPC all-reduce autotune failed for {self.group_name} "
                f"(dtype={dtype}, hidden={hidden}): {exc}; keeping seed policy."
            )
            return
        logger.info(
            f"FlashInfer PCIe-IPC all-reduce tuned {len(tuned)} shape(s) "
            f"for {self.group_name} (dtype={dtype}, hidden={hidden})"
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor | None:
        # Deterministic mode forbids shape-dependent reduction order on >2 ranks;
        # 2-rank AR has one sum and AG moves opaque 16-byte packs bit-exactly.
        min_bytes = self.world_size * PACK_BYTES
        if (
            self._ar_failed
            or inp.dim() < 2
            or (self.world_size > 2 and torch.are_deterministic_algorithms_enabled())
            or not self._is_eligible(inp, AR_SUPPORTED_DTYPES, min_bytes)
        ):
            return None

        hidden = inp.shape[-1]
        if inp.nbytes <= self.ar_workspace_bytes:
            shape_key = (inp.numel(), hidden, inp.dtype)
            # Unresolved shapes run a collective host readback in FlashInfer
            # tuned_launch_config(), which raises during CUDA graph capture.
            if (
                shape_key not in self._ar_resolved_keys
                and torch.cuda.is_current_stream_capturing()
            ):
                return None
            ws = self._ar_workspace or self._build_ar_workspace()
            if ws is None or not ws.supports(inp):
                return None
            if (inp.dtype, hidden) not in self._ar_tuned_hiddens:
                self._tune_ar(ws, inp.dtype, hidden)
            ws.rebind_stream()
            out = ws.all_reduce(inp)
            self._ar_resolved_keys.add(shape_key)
            return out

        # Chunked row-wise all-reduce is limited to world_size == 2, where every
        # 16B-aligned chunk >= 32 B is unconditionally launchable.
        if self.world_size != 2:
            return None
        row_bytes = hidden * inp.element_size()
        row_align = PACK_BYTES // math.gcd(row_bytes, PACK_BYTES)
        chunk_rows = (self.ar_workspace_bytes // row_bytes) // row_align * row_align
        if chunk_rows * row_bytes < min_bytes:
            return None
        inp_2d = inp.view(-1, hidden)
        total_rows = inp_2d.shape[0]
        tail_rows = total_rows % chunk_rows
        if tail_rows > 0 and tail_rows * row_bytes < min_bytes:
            return None

        full_key = (chunk_rows * hidden, hidden, inp.dtype)
        tail_key = (tail_rows * hidden, hidden, inp.dtype) if tail_rows else None
        if (
            full_key not in self._ar_resolved_keys
            or (tail_key is not None and tail_key not in self._ar_resolved_keys)
        ) and torch.cuda.is_current_stream_capturing():
            return None

        ws = self._ar_workspace or self._build_ar_workspace()
        if ws is None or not ws.supports(inp_2d[:chunk_rows]):
            return None
        if tail_rows and not ws.supports(inp_2d[-tail_rows:]):
            return None

        if (inp.dtype, hidden) not in self._ar_tuned_hiddens:
            self._tune_ar(ws, inp.dtype, hidden)
        ws.rebind_stream()
        out = torch.empty_like(inp)
        out_2d = out.view(-1, hidden)
        for start in range(0, total_rows, chunk_rows):
            end = min(start + chunk_rows, total_rows)
            ws.all_reduce(inp_2d[start:end], out=out_2d[start:end])
        self._ar_resolved_keys.add(full_key)
        if tail_key is not None:
            self._ar_resolved_keys.add(tail_key)
        return out

    def _build_ag_workspace(self, dtype: torch.dtype) -> Any:
        from flashinfer.comm import PcieIpcAllGatherWorkspace

        max_numel = self.ag_workspace_bytes // dtype.itemsize
        try:
            ws = PcieIpcAllGatherWorkspace(
                group=self.group, max_numel=max_numel, dtype=dtype
            )
        except Exception as exc:
            logger.warning(
                f"FlashInfer PCIe-IPC all-gather workspace failed for {self.group_name} "
                f"(dtype={dtype}, max_numel={max_numel}): {exc}; falling back to NCCL."
            )
            self._ag_failed.add(dtype)
            return None

        self._ag_workspaces[dtype] = ws
        logger.info(
            f"FlashInfer PCIe-IPC all-gather workspace built for {self.group_name} "
            f"(world={self.world_size}, dtype={dtype}, max_numel={max_numel}, "
            f"ordered_4plus4={ws.ordered_4plus4})"
        )
        return ws

    def all_gather_into_tensor(self, out: torch.Tensor, inp: torch.Tensor) -> bool:
        if inp.dtype in self._ag_failed or not self._is_eligible(
            inp, AG_SUPPORTED_DTYPES, PACK_BYTES
        ):
            return False

        ws = self._ag_workspaces.get(inp.dtype)
        if ws is None and not torch.cuda.is_current_stream_capturing():
            ws = self._build_ag_workspace(inp.dtype)
        if ws is None:
            return False

        if inp.nbytes <= self.ag_workspace_bytes:
            inp_2d = inp.view(-1, inp.shape[-1])
            if not ws.supports(inp_2d):
                return False
            ws.rebind_stream()
            ws.all_gather(inp_2d, out=out.view(-1, inp.shape[-1]))
            return True

        chunk_numel = self.ag_workspace_bytes // inp.element_size()
        total_numel = inp.numel()
        inp_flat = inp.view(-1)
        tail_numel = total_numel % chunk_numel
        if not ws.supports(inp_flat[:chunk_numel].view(1, chunk_numel)):
            return False
        if tail_numel and not ws.supports(inp_flat[-tail_numel:].view(1, tail_numel)):
            return False

        ws.rebind_stream()
        staging = torch.empty(
            self.world_size * chunk_numel, dtype=inp.dtype, device=inp.device
        )
        out_2d = out.view(self.world_size, total_numel)
        for start in range(0, total_numel, chunk_numel):
            count = min(chunk_numel, total_numel - start)
            chunk_out = staging[: self.world_size * count].view(self.world_size, count)
            ws.all_gather(inp_flat[start : start + count].view(1, count), out=chunk_out)
            out_2d[:, start : start + count].copy_(chunk_out)
        return True

    def destroy(self) -> None:
        """Collectively release IPC workspaces while process groups are alive."""
        if self._ar_workspace is not None:
            self._ar_workspace.destroy()
            self._ar_workspace = None
        for ws in self._ag_workspaces.values():
            ws.destroy()
        self._ag_workspaces.clear()
        self._ar_failed = True
        self._ag_failed.update(AG_SUPPORTED_DTYPES)
