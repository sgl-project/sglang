# SPDX-License-Identifier: Apache-2.0
"""Ulysses attention's two all-to-alls fused into its projections, on mori.

With Ulysses sequence parallelism, an attention layer runs the qkv projection on
this rank's rows, an all-to-all that trades rows for heads, attention over the
whole sequence on this rank's heads, an all-to-all back, and the output
projection. mori's ``GemmA2AOp`` runs the qkv projection and the first exchange
as one kernel: each finished output tile goes to the rank that owns its heads at
once, on the SDMA copy engines, so the exchange runs under the GEMM.
``A2aGemmOp`` is the reverse for the output projection: it starts on a source's
rows as they land. Neither exchange takes SMs from the GEMMs around it.

The model keeps everything between the two ops (q/k norm, RoPE, the attention,
which then runs on the received sequence), so it decides where the path applies;
see ``_minimax_h3_mori_fused_attention``. What stays here is SGLang's side of the
ops: the communicator over the Ulysses group and its window, building the ops on
every rank or on none, the qkv weight with its rows regrouped per destination,
and the RoPE rows of the whole sequence.

bf16 only, on gfx950 with mori's SDMA transport (``MORI_ENABLE_SDMA=1`` at
process start). Every rank's row count must be a multiple of ``GRANULE``.
"""

from __future__ import annotations

import logging
import weakref

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

# the bf16 ops' row granule: every rank's row count must be a multiple of it
GRANULE = 128
# room in the communicator's VMM reservation beyond the two ops' windows
_VMM_HEADROOM = 256 << 20
# the ops' bf16 GEMM main loop, in waves per workgroup (8 or 4); 4 was faster
# at every MiniMax-H3 Ulysses-8 shape measured (5 / 10 / 15 s video)
_WAVES = 4


def regroup_qkv_rows(weight: torch.Tensor, world_size: int) -> torch.Tensor:
    """A ``[q | k | v]`` projection weight with its rows regrouped per rank:
    ``[q_0 | k_0 | v_0 | q_1 | k_1 | v_1 | ...]``, where ``q_r`` is rank ``r``'s
    share of the q rows. The GEMM's column shard ``r`` is then rank ``r``'s
    heads' q, k and v, which is what ``GemmA2AOp`` sends to rank ``r``."""
    three_inner, hidden = weight.shape
    if three_inner % (3 * world_size):
        raise ValueError(
            f"{three_inner} qkv rows do not split into 3 x {world_size} shares"
        )
    with torch.no_grad():
        return (
            weight.view(3, world_size, three_inner // (3 * world_size), hidden)
            .transpose(0, 1)
            .reshape(three_inner, hidden)
            .contiguous()
        )


def _agreed(cpu_group, ok: bool) -> bool:
    """Whether every rank of ``cpu_group`` reports ok."""
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu_group)
    return bool(flag.item())


class _Ops:
    """This rank's communicator over the Ulysses group and the two ops. They
    serve every layer of the same shape and any M up to ``m_max``, and take the
    weight per call."""

    def __init__(self, group, cpu_group, *, n_qkv, hidden, inner, m_max, waves):
        from mori.cco import Communicator, UniqueId
        from mori.ops.a2a_gemm import A2aGemmOp
        from mori.ops.gemm_a2a import GemmA2AOp

        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.comm = self.qkv = self.out = None
        root = dist.get_global_rank(group, 0)
        # rank 0 makes the id inside the try, so that a failure there still
        # broadcasts instead of leaving its peers in the broadcast
        try:
            payload = [bytes(Communicator.get_unique_id()) if self.rank == 0 else None]
        except Exception:
            payload = [None]
            dist.broadcast_object_list(payload, src=root, group=cpu_group)
            raise
        dist.broadcast_object_list(payload, src=root, group=cpu_group)
        if payload[0] is None:
            raise RuntimeError("rank 0 could not make a unique id")
        # the windows are VMM memory outside torch's allocator, sized for m_max
        vmm = (
            GemmA2AOp.window_bytes_for(
                self.world_size, n=n_qkv, m_max=m_max, quant="bf16"
            )
            + A2aGemmOp.window_bytes_for(
                self.world_size, k=inner, m_max=m_max, quant="bf16"
            )
            + _VMM_HEADROOM
        )
        self.comm = Communicator.init(
            self.world_size,
            self.rank,
            UniqueId.from_bytes(payload[0]),
            per_rank_vmm=vmm,
        )
        try:
            self.qkv = GemmA2AOp(
                self.comm, n=n_qkv, k=hidden, m_max=m_max, quant="bf16", waves=waves
            )
            self.out = A2aGemmOp(
                self.comm, n=hidden, k=inner, m_max=m_max, quant="bf16", waves=waves
            )
        except Exception:
            self.close()
            raise

    def self_test(self) -> None:
        """The ops' own checks that the copy engines move bytes: a mori built or
        run without SDMA launches every kernel and moves nothing."""
        self.qkv.self_test()
        self.out.self_test()
        torch.cuda.synchronize()

    def close(self) -> None:
        for op in (self.out, self.qkv):
            if op is not None:
                op.close()
        self.qkv = self.out = None
        if self.comm is not None:
            self.comm.destroy()
            self.comm = None


class MoriFusedProj:
    """The process's fused projections: built by the first call that needs them,
    on every rank of the Ulysses group or on none, and then shared by every
    layer of the shape they were built for."""

    def __init__(self) -> None:
        self._ops: _Ops | None = None
        self.group = None
        self.failed = False
        self.dims: tuple[int, int, int] | None = None  # (n_qkv, hidden, inner)
        self.m_max = 0
        # by id: a tensor cannot key a WeakKeyDictionary (its == is elementwise)
        self._weights: dict[int, tuple] = {}
        self._rope_key = None
        self._rope_full = None

    def reset(self) -> None:
        """Release the ops, before the process groups go; the next call that
        needs them builds them again."""
        if self._ops is not None:
            self._ops.close()
        self.__init__()

    @property
    def world_size(self) -> int:
        return self._ops.world_size

    def ready(
        self,
        group,
        cpu_group,
        *,
        n_qkv: int,
        hidden: int,
        inner: int,
        m: int,
        m_max: int,
    ) -> bool:
        """Whether the ops serve a call of ``m`` rows per rank with these
        dimensions. The first call builds them for ``max(m, m_max)`` rows, which
        is collective: every rank of ``group`` makes it, with the same arguments.
        ``cpu_group`` is a CPU group over the same ranks."""
        if self.failed:
            return False
        if self._ops is not None and self.group is not group:
            self.reset()
        if self._ops is None:
            m_max = -(-max(m, m_max) // GRANULE) * GRANULE
            if not self._build(group, cpu_group, (n_qkv, hidden, inner), m_max):
                return False
        return self.dims == (n_qkv, hidden, inner) and m <= self.m_max

    def _build(self, group, cpu_group, dims, m_max) -> bool:
        """Build the ops on every rank, or turn the path off on every rank.

        Agreed after each stage that can fail on one rank, because the stage
        after it is collective: a rank that went on to the ops' cross-rank
        barriers while a peer fell back would spin on the GPU forever."""
        n_qkv, hidden, inner = dims
        err = None
        try:
            import mori.ops.a2a_gemm  # noqa: F401
            import mori.ops.gemm_a2a  # noqa: F401
        except Exception as exc:  # noqa: BLE001 - reported below
            err = exc
        if not _agreed(cpu_group, err is None):
            return self._disable(None, err, "imported")
        ops = None
        try:
            ops = _Ops(
                group,
                cpu_group,
                n_qkv=n_qkv,
                hidden=hidden,
                inner=inner,
                m_max=m_max,
                waves=_WAVES,
            )
        except Exception as exc:  # noqa: BLE001 - reported below
            err = exc
        if not _agreed(cpu_group, err is None):
            return self._disable(ops, err, "constructed")
        try:
            ops.self_test()
        except Exception as exc:  # noqa: BLE001 - reported below
            err = exc
        if not _agreed(cpu_group, err is None):
            return self._disable(ops, err, "self-tested")
        self._ops, self.group, self.dims, self.m_max = ops, group, dims, m_max
        logger.info(
            "mori fused attention projections on %d Ulysses ranks: M<=%d, "
            "%d waves, windows %.0f + %.0f MiB",
            ops.world_size,
            m_max,
            _WAVES,
            ops.qkv.window_bytes / 2**20,
            ops.out.window_bytes / 2**20,
        )
        return True

    def _disable(self, ops, err, stage: str) -> bool:
        self.failed = True
        if ops is not None:
            ops.close()
        if err is not None:
            logger.warning(
                "mori fused attention projections could not be %s on this rank; "
                "SGLang's path runs on every rank: %s",
                stage,
                err,
            )
        else:
            logger.warning(
                "mori fused attention projections could not be %s on a peer "
                "rank; SGLang's path runs on every rank",
                stage,
            )
        return False

    def qkv_weight(self, weight: torch.Tensor) -> torch.Tensor:
        """``weight`` regrouped for ``GemmA2AOp`` (``regroup_qkv_rows``): a copy,
        made once per weight, and again when it changes (a reload or a merged
        LoRA)."""
        try:
            key = (weight.data_ptr(), weight._version)
        except RuntimeError:  # made under inference_mode: no version counter
            key = (weight.data_ptr(), None)
        hit = self._weights.get(id(weight))
        if hit is not None and hit[0]() is weight and hit[1] == key:
            return hit[2]
        if hit is None or hit[0]() is not weight:  # the entry goes with the weight
            weakref.finalize(weight, self._weights.pop, id(weight), None)
        regrouped = regroup_qkv_rows(weight, self.world_size)
        self._weights[id(weight)] = (weakref.ref(weight), key, regrouped)
        return regrouped

    def full_sequence_rope(
        self, cos_sin_cache: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The RoPE rows of every token of the sequence, in order, and their
        positions: this rank's rows (``cos_sin_cache[positions]``) gathered over
        the group. Collective; gathered once per request, as every layer of
        every step passes the same tensors."""
        key = self._rope_key
        if key is not None and key[0]() is cos_sin_cache and key[1]() is positions:
            return self._rope_full
        local = cos_sin_cache.index_select(0, positions).contiguous()
        full = local.new_empty((self.world_size * local.shape[0], local.shape[1]))
        dist.all_gather_into_tensor(full, local, group=self.group)
        full_positions = torch.arange(
            full.shape[0], device=full.device, dtype=positions.dtype
        )
        self._rope_key = (weakref.ref(cos_sin_cache), weakref.ref(positions))
        self._rope_full = (full, full_positions)
        return self._rope_full

    def gemm_a2a(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """``x [M, hidden] @ weight.T``, exchanged: ``[world * M, n_qkv / world]``,
        this rank's heads' q | k | v for every row of the sequence, in order."""
        return self._ops.qkv(x, self.qkv_weight(weight))

    def send_buffer(self, m: int) -> torch.Tensor:
        """The ``[world * m, inner / world]`` buffer ``a2a_gemm`` sends from:
        the attention writes its output here."""
        return self._ops.out.send_buffer(m)

    def a2a_gemm(self, send: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """The output projection of ``send_buffer``'s rows, exchanged back:
        ``[M, hidden]``. The op's own output buffer, which its next call at the
        same M overwrites."""
        return self._ops.out(send, weight)


MORI_FUSED_PROJ = MoriFusedProj()
