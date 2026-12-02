"""Row-owned layer boundaries for Muse Spark's large prefill passes (SM90, TP 8).

With the exchange of ``muse_spark_exchange.py`` enabled, a qualifying prefill pass
keeps the FP32 residual stream row-owned: rank ``r`` holds rows
``[r * chunk, (r + 1) * chunk)``. :meth:`MuseOwnerEpilogue.boundary` runs the fused
post-norm, residual add and pre-norm (``muse_spark/owner_epilogue.cuh``) on the owned
rows only, reading the branch as the sum over the ranks and publishing the normalised
BF16 rows to every rank through the exchange buffer's multicast address. The barriers
use the exchange's own symmetric semaphores.
"""

import logging

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import _launch_config
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)

logger = logging.getLogger(__name__)


@cache_once
def _module(hidden, threads, prefetch):
    args = make_cpp_args(hidden, threads, is_arch_support_pdl(), prefetch)
    return load_jit(
        "muse_owner_epilogue",
        *args,
        cuda_files=["muse_spark/owner_epilogue.cuh"],
        cuda_wrappers=[
            ("run_std", f"OwnerEpilogue<{args}, false>::run"),
            ("run_scale", f"OwnerEpilogue<{args}, true>::run"),
        ],
    )


class MuseOwnerEpilogue:
    @classmethod
    def create(cls, large, max_rows, hidden, device_group, all_gather=None):
        if hidden <= 0 or hidden % 1024:
            return None
        rows = min(max_rows, large.output_tensor.nbytes // (hidden * 2))
        owned = (rows + large.comm.world_size - 1) // large.comm.world_size
        extra = large.output_tensor.nbytes + owned * hidden * 6 + 16 * 1024 * 1024
        if rows <= 0 or extra > 400 * 1024 * 1024:
            return None
        return cls(large, rows, hidden, device_group, all_gather)

    def __init__(self, large, max_rows, hidden, device_group, all_gather=None):
        self.large, self.hidden = large, hidden
        self.comm = large.comm
        self.projection_safety = {}
        self.device_group = device_group
        self.all_gather = all_gather
        self.max_rows = min(max_rows, large.output_tensor.nbytes // (hidden * 2))
        self.max_owned = (
            self.max_rows + self.comm.world_size - 1
        ) // self.comm.world_size
        self.stream = torch.empty(
            (self.max_owned, hidden), dtype=torch.float32, device=self.comm.device
        )
        self.aux = torch.empty(
            (self.max_owned, hidden), dtype=torch.bfloat16, device=self.comm.device
        )
        # the exchange's own semaphores (one per block, the smallest SM count of the group)
        self.max_blocks = large.owner_blocks
        self.semaphores = large.owner_semaphores
        self.sem_mc = large.owner_semaphore_mc
        threads, prefetch = _launch_config(hidden, max_rows)
        _module(hidden, threads, prefetch)
        torch.cuda.synchronize(self.comm.device)
        dist.barrier(group=self.comm.group)

    def _project_view(self, output, weight, dispatch):
        """Fixed layout of :meth:`project`'s result: this rank's rows in ``aux``."""
        count = self.rows(output.shape[0])[1]
        return self.aux[:count, : weight.shape[0]]

    @eager_on_graph(output_factory=_project_view, pass_output=True)
    def project(self, output, weight, dispatch, out=None):
        """This rank's rows of ``output @ weight.T``; a graph break (it votes once)."""
        from sglang.srt.layers.quantization.unquant import get_bf16_gemm_backend

        if out is None:
            out = self._project_view(output, weight, dispatch)
        first, count, _ = self.rows(output.shape[0])
        key = (
            tuple(output.shape),
            tuple(output.stride()),
            output.dtype,
            tuple(weight.shape),
            tuple(weight.stride()),
            weight.dtype,
            get_bf16_gemm_backend(),
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        )
        safe = self.projection_safety.get(key)
        if safe is True:
            out.copy_(dispatch(output[first : first + count], weight, None))
            return out
        full = dispatch(output, weight, None)
        if safe is False or torch.cuda.is_current_stream_capturing():
            out.copy_(full[first : first + count])
            return out
        owned = dispatch(output[first : first + count], weight, None)
        equal = torch.all(
            full[first : first + count].view(torch.int16) == owned.view(torch.int16)
        ).to(torch.int32)
        # The owned-rows product is adopted only if every rank saw equal bits; one no
        # keeps the full product on every rank.
        dist.all_reduce(equal, op=dist.ReduceOp.MIN, group=self.device_group)
        safe = bool(equal.item())
        self.projection_safety[key] = safe
        logger.info(
            "Row-owned projection check: rows=%d weight=%s enabled=%s",
            output.shape[0],
            tuple(weight.shape),
            safe,
        )
        out.copy_(owned if safe else full[first : first + count])
        return out

    def rows(self, m):
        chunk = (m + self.comm.world_size - 1) // self.comm.world_size
        first = min(self.comm.rank * chunk, m)
        return first, min(chunk, m - first), chunk

    def begin(self, stream):
        self.m = stream.shape[0]
        first, count, chunk = self.rows(self.m)
        self.owned = self.stream[:count]
        self.stream[:chunk].zero_()
        self.owned.copy_(stream[first : first + count])

    def boundary(
        self,
        branch,
        *,
        reduce_branch,
        local_branch=False,
        post_eps,
        pre_eps,
        post_norm_is_input_scale=False,
        post_weight=None,
        pre_weight=None,
        alpha=None,
        beta=None,
        pre_norm_bf16=False,
        local_output=False,
    ):
        first, count, _ = self.rows(self.m)
        output = (
            self.large.output_tensor[: self.m * self.hidden * 2]
            .view(torch.bfloat16)
            .view(self.m, self.hidden)
        )
        if reduce_branch and not self.large.is_output(branch):
            raise ValueError("Owner reduction requires the reserved producer output")
        threads, prefetch = _launch_config(self.hidden, self.m)
        module = _module(self.hidden, threads, prefetch)
        fn = module.run_scale if post_norm_is_input_scale else module.run_std
        blocks = min(
            self.max_blocks,
            max(1, (self.m + self.comm.world_size - 1) // self.comm.world_size),
        )
        fn(
            branch,
            self.owned,
            output,
            post_weight,
            pre_weight,
            alpha,
            beta,
            float(post_eps),
            float(pre_eps),
            bool(pre_norm_bf16),
            first,
            count,
            self.large.output_mc,
            self.large.output_mc,
            self.semaphores,
            self.sem_mc,
            blocks,
            bool(reduce_branch),
            bool(local_branch),
            bool(local_output),
        )
        return output[first : first + count] if local_output else output

    def gather(self, dtype):
        _, count, chunk = self.rows(self.m)
        if dtype == torch.bfloat16:
            local = self.aux[:chunk]
            local.zero_()
            local[:count].copy_(self.owned)
        else:
            local = self.stream[:chunk]
        output = torch.empty(
            (chunk * self.comm.world_size, self.hidden),
            dtype=dtype,
            device=self.comm.device,
        )
        if self.all_gather is not None:
            self.all_gather(output, local)
        else:
            dist.all_gather_into_tensor(output, local, group=self.device_group)
        return output[: self.m]
