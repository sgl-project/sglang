"""Row-owned pre-expert projection and router for Muse Spark's row-owned prefill pass.

In the row-owned pass (``muse_spark_owner_epilogue.py``) the boundary kernel hands each
rank its own rows. The rank computes the pre-expert projection for them with the
ordinary GEMM and all-gathers the rows; the router logits of the owned rows are two
cuBLASLt products run with the algorithm cuBLASLt selects for the FULL row count,
pinned at setup (``muse_spark/row_pooler.cuh``).

Bit identity with the full product rests on a tested property of cuBLAS, not on a
proof: a row count is admitted only if the heuristic picks algorithm 66 with no split
over K and no reduction scheme for the full row count and for one eighth of it. Three
``all_reduce(MIN)`` votes on the CPU group (row-count table, router plans, eligibility
after weight load) keep every rank on one path.
"""

import logging
import sys
from functools import lru_cache

import torch
import torch.distributed as dist

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.communication import muse_spark_exchange
from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule

_blas = torch.backends.cuda
logger = logging.getLogger(__name__)
_HAS_NAMES = hasattr(torch.Tensor, "has_names")


def _plain(t):
    return (
        type(t) in (torch.Tensor, torch.nn.Parameter)
        and not torch._C._functorch.is_functorch_wrapped_tensor(t)
        and not t.requires_grad
        and not t.is_neg()
        and (not _HAS_NAMES or not t.has_names())
        and t.is_contiguous()
        and t.data_ptr() % 256 == 0
    )


@lru_cache
def _extension():
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "muse_spark_row_pooler",
        cuda_files=["muse_spark/row_pooler.cuh"],
        cuda_wrappers=[
            ("prepare", "row_pooler::prepare"),
            ("prepare_router", "forced_router::prepare"),
        ]
        + [(n, "forced_router::" + n) for n in ("run", "release")],
        extra_ldflags=["-lcublasLt"],
    )


class RowPooler:
    @classmethod
    def create(cls, n, k, dtype, model=None):
        parallel = get_parallel()
        schedule = get_schedule()
        last = schedule.chunked_prefill_size or schedule.max_prefill_tokens
        ready = model is None or getattr(model, "_owner_epilogue", None) is not None
        blocked = (
            not ready
            or not muse_spark_exchange.ROW_POOLER
            or not torch.cuda.is_available()
            or torch.cuda.get_device_capability() != (9, 0)
            or not hasattr(
                getattr(torch._C, "_functorch", None), "is_functorch_wrapped_tensor"
            )
            or dtype != torch.bfloat16
            or n == k
            or n % 128
            or k % 128
            or last is None
            or last < k
            or (last + last // 8) * n * 2 > 256 * 1024 * 1024
            or parallel.tp_size != 8
            or parallel.moe_ep_size != parallel.tp_size
            or parallel.attn_dp_size != 1
            or parallel.attn_tp_size != parallel.tp_size
            or get_exec().deterministic.enable_deterministic_inference
            or get_exec().kernel.bf16_gemm_backend not in ("auto", "torch")
        )
        group = parallel.tp_group
        allow = torch.zeros((last or 0) + 1, dtype=torch.uint8, device="cpu")
        budget = -1
        try:
            if not blocked:
                budget = _blas.cublas_workspace_size()
                needed = last * n * 2 + budget + last * 256
                if needed <= torch.cuda.mem_get_info()[0] // 128:
                    _extension().prepare(allow, n, k, group.world_size, budget)
        except (AttributeError, ImportError, OSError, RuntimeError) as error:
            logger.info("Projection off: %s", error)
            allow.zero_()
        allow[0] = ready
        # Every rank votes, a blocked one with zeros: a row count is owned only if every rank's plan query allows it.
        dist.all_reduce(allow, op=dist.ReduceOp.MIN, group=group.cpu_group)
        if model is not None and not allow[0]:
            model._owner_epilogue = None
        allow[0] = 0
        if allow.any():
            return cls(group, n, k, last, allow.tolist(), budget)

    def __init__(self, group, n, k, last, allow, budget):
        self.group, self.n, self.k = group, n, k
        self.allow, self.budget = allow, budget
        self.output = torch.empty((last, n), dtype=torch.bfloat16, device="cuda")
        self.local = self.output[: last // group.world_size]
        self.owned_rows = None
        self.enabled = False

    def bind(self, owner, layers):
        ok = torch.zeros(1, dtype=torch.uint8, device="cpu")
        try:
            x = owner.large.output(
                max(self.k, self.local.shape[0]), self.k, torch.bfloat16
            )
            mlps = [l.mlp for l in layers if l.is_moe_layer]
            weights = [
                t for m in mlps for t in (m.pre_expert_proj.weight, m.gate.weight)
            ]
            buffers = (self.output, self.local, self.high, self.low, self.work, x)
            ok[0] = (
                bool(weights)
                and _plain(x)
                and x.ndim == 2
                and x.device == self.output.device
                and not any(torch._C._overlaps(x, b) for b in buffers[:-1])
                and x.dtype == torch.bfloat16
                and x.shape[1] == self.k
                and x.shape[0] >= self.local.shape[0]
                and all(
                    _plain(w)
                    and w.device == x.device
                    and not any(torch._C._overlaps(w, b) for b in buffers)
                    for w in weights
                )
                and all(
                    m.pre_expert_proj.weight.shape == (self.n, self.k)
                    and m.pre_expert_proj.weight.dtype == x.dtype
                    and m.gate.weight.shape == (self.high.shape[1], self.k)
                    and m.gate.weight.dtype == torch.float32
                    and 0 < m.top_k <= 32
                    and m._routing_op().num_valid_tokens is None
                    and m._routing_op().sol_topk_out is None
                    for m in mlps
                )
                and not torch.are_deterministic_algorithms_enabled()
                and not is_batch_invariant_mode_enabled()
                and not torch.is_autocast_enabled("cuda")
                and _blas.cublas_workspace_size() == self.budget
                and _blas.preferred_blas_library() == torch._C._BlasBackend.Cublas
                and _blas.matmul.allow_bf16_reduced_precision_reduction_split_k
                and _blas.matmul.allow_fp16_reduced_precision_reduction_split_k
            )
            if ok[0] and x.is_cuda:
                w = weights[1].t().bfloat16().contiguous()
                for m in self.router_rows:
                    if self.allow[m]:
                        self.router.run(x, w, self.high, self.work, self.plan, m)
                torch.cuda.synchronize()
        except (AttributeError, RuntimeError, TypeError):
            ok.zero_()
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
        self.enabled = bool(ok.item())
        logger.info("Owned ready: %s", self.enabled)

    def product(self, x, weight):
        m = self.owned_rows
        if m is None:
            return None
        count = m // self.group.world_size
        first = self.group.rank_in_group * count
        local = self.output[first : first + count]
        torch.mm(x[:count], weight.t(), out=local)
        output = self.output[:m]
        # Collective: owned_rows is set only from values every rank voted on at setup, so all ranks arrive here.
        self.group.all_gather_into_tensor(output, local)
        return output

    def prepare_router(self, experts):
        mask = torch.zeros(len(self.allow), dtype=torch.uint8, device="cpu")
        if experts * len(self.allow) <= 256 << 20 and self.budget <= 64 << 20:
            try:
                self.router = _extension()
                self.plan = self.router.prepare_router(
                    mask, experts, self.k, self.group.world_size, self.budget
                )
            except (AttributeError, ImportError, OSError, RuntimeError) as error:
                mask.zero_()
                logger.info("Router unavailable: %s", error)
        dist.all_reduce(mask, op=dist.ReduceOp.MIN, group=self.group.cpu_group)
        self.router_rows = mask.nonzero().flatten().tolist()
        if mask.any():
            self.work = torch.empty(0, dtype=torch.uint8, device=self.output.device)
            shape = (self.local.shape[0], experts)
            self.high = torch.empty(
                shape, dtype=torch.float32, device=self.output.device
            )
            self.low = torch.empty_like(self.high)

    def __del__(self):
        if sys is not None and not sys.is_finalizing() and hasattr(self, "plan"):
            self.router.release(self.plan)

    def can_own(self, owner, mlp, stream):
        return self.enabled and owner.m in self.router_rows and self.allow[owner.m]

    def logits(self, x, high, low):
        a, b = self.high[: x.shape[0]], self.low[: x.shape[0]]
        self.router.run(x, high, a, self.work, self.plan, self.owned_rows)
        self.router.run(x, low, b, self.work, self.plan, self.owned_rows)
        return torch.add(a, b, out=a)

    def route(self, op, hidden, logits, topk, renormalize, **kwargs):
        scores, ids, packed = op(hidden, logits, topk, renormalize, **kwargs)
        local = torch.cat((scores.view(torch.int32), ids, packed), dim=1)
        gathered = torch.empty(
            (self.owned_rows, topk * 3), dtype=torch.int32, device=logits.device
        )
        self.group.all_gather_into_tensor(gathered, local)
        scores, ids, packed = (v.contiguous() for v in gathered.split(topk, dim=1))
        return scores.view(torch.float32), ids, packed
