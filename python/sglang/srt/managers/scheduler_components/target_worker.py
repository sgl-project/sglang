from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Union

from sglang.srt.hardware_backend.mlx.runtime import use_mlx
from sglang.srt.runtime_context import get_device, get_schedule

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo


def create_target_worker(
    *,
    server_args: ServerArgs,
    nccl_port: int,
    spec_algorithm: Union[SpeculativeAlgorithm, CustomSpecAlgo],
    sampling_barrier: Callable[[], dict[Req, list[int]]],
):
    worker_kwargs = dict(
        server_args=server_args,
        gpu_id=get_device().gpu_id,
        nccl_port=nccl_port,
        sampling_barrier=(
            sampling_barrier
            if get_schedule().launches_before_result
            and (spec_algorithm.is_none() or spec_algorithm.supports_sampling_barrier())
            else None
        ),
    )

    if use_mlx():
        from sglang.srt.kv_canary.gate import refuse_mlx_if_canary_enabled

        refuse_mlx_if_canary_enabled()
        from sglang.srt.hardware_backend.mlx.tp_worker import MlxTpModelWorker

        return MlxTpModelWorker(**worker_kwargs)
    else:
        from sglang.srt.managers.tp_worker import TpModelWorker

        return TpModelWorker(**worker_kwargs)
