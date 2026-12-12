# SPDX-License-Identifier: Apache-2.0
"""The attention output's all-reduce + residual add + post-attention RMSNorm of a
tensor-parallel MiniMax-M3.1 decode layer on FlashInfer's one-shot Lamport
kernel.

``SGLANG_MINIMAX_M3_LOW_BATCH_ATTN_AR=trtllm|mnnvl`` takes the FFN-input
boundary of 1-32 decode / target-verify rows; anything else (and any batch
this declines) keeps the push-plane kernel, as does any run with
``--enforce-disable-flashinfer-allreduce-fusion``. The workspace is this
module's own: it is not the one ``--flashinfer-allreduce-fusion-backend``
registers, so plain all-reduces elsewhere keep their path. Inputs and outputs stay BF16; the sum
accumulates in FP32.
``SGLANG_MINIMAX_M3_LOW_BATCH_ATTN_AR_COMPARE=1`` also runs the push-plane
kernel on eager (non-captured) calls and logs the difference.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.layer_boundary import FfnInputFusion, SumGroup
from sglang.srt.layers.layer_boundary.fusions.custom_all_reduce_fusion import (
    CustomAllReduceFusion,
    _bf16_norm_gamma,
)
from sglang.srt.runtime_context import get_exec, get_parallel

logger = logging.getLogger(__name__)

MAX_ROWS = 32
BACKENDS = ("trtllm", "mnnvl")
_manager = None
_backend: Optional[str] = None
_compare_calls = 0
_announced = False


def backend() -> str:
    """The selected FlashInfer backend, or "" when the switch is off or
    ``--enforce-disable-flashinfer-allreduce-fusion`` is set. Read once."""
    global _backend
    if _backend is not None:
        return _backend
    name = envs.SGLANG_MINIMAX_M3_LOW_BATCH_ATTN_AR.get() or ""
    if name and name not in BACKENDS:
        raise ValueError(
            f"SGLANG_MINIMAX_M3_LOW_BATCH_ATTN_AR={name!r}: use trtllm or mnnvl"
        )
    if name and get_exec().comm.enforce_disable_flashinfer_allreduce_fusion:
        name = ""
    _backend = name
    return name


def prepare(hidden_size: int) -> bool:
    """Create the workspace on every TP rank. Call once after loading, before
    graph capture: it rendezvouses over the TP group, and every rank returns
    the same answer."""
    global _manager
    name = backend()
    if not name:
        return False
    if _manager is not None and _manager.initialized:
        return True
    from sglang.srt.distributed.parallel_state import in_the_same_node_as
    from sglang.srt.layers import flashinfer_comm_fusion as fi_comm

    tp = get_parallel().tp_group
    if tp.world_size <= 1:
        return False
    multi_node = not all(in_the_same_node_as(tp.cpu_group, source_rank=0))
    ok, name = _local_backend(fi_comm, name, multi_node)
    # A rank whose checks disagree (e.g. a failed NVML query on one rank)
    # must not enter initialize() alone: it would wait there for peers that
    # returned. Every rank goes on only if all resolved the same backend.
    if not _all_ranks_agree(ok, name, tp.cpu_group):
        if ok:
            logger.warning(
                "MiniMax-M3 low-batch attention all-reduce off: the TP ranks did "
                "not all resolve the FlashInfer %s backend. The push-plane kernel "
                "keeps the boundary.",
                name,
            )
        return False
    manager = fi_comm.FlashInferWorkspaceManager()
    # A failed workspace marks FlashInfer all-reduce unavailable process-wide;
    # it only concerns this candidate.
    unavailable = fi_comm._flashinfer_allreduce_unavailable
    try:
        manager.initialize(
            world_size=tp.world_size,
            rank=tp.rank_in_group,
            max_token_num=MAX_ROWS,
            hidden_dim=hidden_size,
            backend=name,
            group=tp.cpu_group,
            dtype=torch.bfloat16,
            use_oneshot=True,
            device_group=tp.device_group,
            cpu_group=tp.cpu_group,
        )
    finally:
        fi_comm._flashinfer_allreduce_unavailable = unavailable
    # Take the kernel only if every rank has its workspace: a rank on the push
    # plane while its peers wait in the Lamport kernel hangs.
    ready = torch.tensor(
        [int(manager.initialized and manager.workspace is not None)],
        dtype=torch.int32,
        device="cpu",
    )
    torch.distributed.all_reduce(
        ready, op=torch.distributed.ReduceOp.MIN, group=tp.cpu_group
    )
    if not ready.item():
        manager.cleanup()
        logger.warning(
            "MiniMax-M3 low-batch attention all-reduce: the FlashInfer %s workspace "
            "is unavailable on at least one rank; the push-plane kernel keeps the "
            "boundary.",
            name,
        )
        return False
    _manager = manager
    logger.info(
        "MiniMax-M3 low-batch attention all-reduce: FlashInfer %s workspace of "
        "%d ranks, up to %d rows",
        _manager.backend,
        tp.world_size,
        MAX_ROWS,
    )
    return True


def _local_backend(fi_comm, name: str, multi_node: bool) -> Tuple[bool, str]:
    """This rank's result of the backend and topology checks of
    --flashinfer-allreduce-fusion-backend, as (ok, backend)."""
    try:
        resolved = fi_comm._resolve_backend(name, is_multi_node=multi_node)
    except Exception as error:
        logger.warning(
            "MiniMax-M3 low-batch attention all-reduce off: %s The push-plane "
            "kernel keeps the boundary.",
            error,
        )
        return False, name
    return resolved in BACKENDS, resolved


def _all_ranks_agree(ok: bool, name: str, cpu_group) -> bool:
    """True on every rank iff every rank is ok and resolved the same backend."""
    index = BACKENDS.index(name) if ok else 0
    vote = torch.tensor([int(ok), index, -index], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(
        vote, op=torch.distributed.ReduceOp.MIN, group=cpu_group
    )
    all_ok, lowest, highest = vote[0].item(), vote[1].item(), -vote[2].item()
    return bool(all_ok) and lowest == highest


def run(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """``(norm(all_reduce(hidden_states) + residual), new residual)``, or None
    before touching anything when the batch does not fit. Every check is a
    function of shapes and dtypes only, so all ranks decide alike."""
    if _manager is None or not _manager.initialized:
        return None
    rows = hidden_states.shape[0]
    if not (
        0 < rows <= MAX_ROWS
        and hidden_states.dtype == residual.dtype == gamma.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and residual.is_contiguous()
    ):
        return None
    from sglang.srt.layers.flashinfer_comm_fusion import _flashinfer_comm as comm

    norm_out = torch.empty_like(hidden_states)
    residual_out = torch.empty_like(residual)
    kwargs = dict(
        input=hidden_states,
        workspace=_manager.workspace,
        pattern=comm.AllReduceFusionPattern.kARResidualRMSNorm,
        launch_with_pdl=True,
        residual_in=residual,
        residual_out=residual_out,
        norm_out=norm_out,
        rms_gamma=gamma,
        rms_eps=eps,
        use_oneshot=True,
    )
    if _manager.backend == "trtllm":
        kwargs["fp32_acc"] = True
    comm.allreduce_fusion(**kwargs)
    global _announced
    if not _announced:
        _announced = True
        logger.info(
            "MiniMax-M3 attention output all-reduce + residual add + norm runs "
            "on FlashInfer's one-shot %s kernel (first: %d rows)",
            _manager.backend,
            rows,
        )
    return norm_out, residual_out


class LamportFfnInputFusion(CustomAllReduceFusion):
    """``CustomAllReduceFusion`` whose FFN-input boundary tries the one-shot
    Lamport kernel first and keeps the push plane as the fallback."""

    def ffn_input_fusions(self, plan) -> tuple:
        given = super().ffn_input_fusions(plan)
        if not given:
            return given
        return (
            FfnInputFusion(
                completes=SumGroup.ATTN_TP,
                run=lambda h, r, fb: self._lamport(plan, h, r, fb),
            ),
            *given,
        )

    def _lamport(self, plan, hidden_states, residual, forward_batch):
        gamma = _bf16_norm_gamma(plan.norm)
        if (
            gamma is None
            or residual is None
            or not self._eligible(plan, forward_batch, int(hidden_states.shape[0]))
        ):
            return None
        eps = plan.norm.variance_epsilon
        if not _comparing():
            return run(hidden_states, residual, gamma, eps)
        h0, r0 = hidden_states.clone(), residual.clone()
        out = run(hidden_states, residual, gamma, eps)
        if out is not None:
            ref = self._ffn_input_add_norm(plan, h0, r0, forward_batch)
            if ref is not None:
                _log_compare(int(h0.shape[0]), out, ref)
        return out


def push_plane_fusion(**kwargs) -> CustomAllReduceFusion:
    """The layer's ``CustomAllReduceFusion``; with the switch set, the variant
    that tries the Lamport kernel at the FFN input."""
    return (LamportFfnInputFusion if backend() else CustomAllReduceFusion)(**kwargs)


def _comparing() -> bool:
    if not envs.SGLANG_MINIMAX_M3_LOW_BATCH_ATTN_AR_COMPARE.get():
        return False
    from sglang.srt.model_executor.runner import get_is_capture_mode

    return not get_is_capture_mode() and not torch.cuda.is_current_stream_capturing()


def _log_compare(rows: int, out, ref) -> None:
    """Log the Lamport kernel's (norm, residual) against the push plane's."""
    global _compare_calls
    _compare_calls += 1
    if _compare_calls > 400 and _compare_calls % 100:
        return
    parts = []
    for name, x, y in (("norm", out[0], ref[0]), ("residual", out[1], ref[1])):
        a, b = x.float(), y.float()
        cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
        parts.append(
            f"{name} cos={cos.item():.6f} max_abs={(a - b).abs().max().item():.4g} "
            f"ref_max={b.abs().max().item():.4g} identical={(x == y).float().mean().item():.3f}"
        )
    logger.info("m3_lowbatch_attn_ar compare rows=%d %s", rows, " | ".join(parts))
