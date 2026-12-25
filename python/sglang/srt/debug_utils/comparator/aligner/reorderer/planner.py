from typing import Optional

from sglang.srt.debug_utils.comparator.aligner.reorderer.types import (
    InterleaveToNaturalParams,
    ReordererPlan,
    ZigzagToNaturalParams,
    ZigzagToNaturalThdParams,
)
from sglang.srt.debug_utils.comparator.aligner.unsharder.types import AxisInfo
from sglang.srt.debug_utils.comparator.dims_spec import (
    SEQ_DIM_NAME,
    TOKEN_DIM_NAME,
    DimSpec,
    Ordering,
    ParallelAxis,
)

_ALLOWED_REORDER_DIM_NAMES: set[str] = {SEQ_DIM_NAME, TOKEN_DIM_NAME}


def compute_reorderer_plans(
    dim_specs: list[DimSpec],
    parallel_infos: list[dict[ParallelAxis, AxisInfo]],
    *,
    thd_global_seq_lens: Optional[list[int]] = None,
) -> list[ReordererPlan]:
    plans: list[ReordererPlan] = []

    for spec in dim_specs:
        for modifier in spec.parallel_modifiers:
            if modifier.ordering is None or modifier.ordering == Ordering.NATURAL:
                continue

            if modifier.ordering not in (Ordering.ZIGZAG, Ordering.INTERLEAVE):
                raise ValueError(
                    f"Unsupported ordering {modifier.ordering!r} for dim {spec.name!r}"
                )

            if spec.name not in _ALLOWED_REORDER_DIM_NAMES:
                raise ValueError(
                    f"{modifier.ordering.value.capitalize()} ordering is only supported on sequence dims "
                    f"(dim name must be one of "
                    f"{sorted(_ALLOWED_REORDER_DIM_NAMES)}), "
                    f"but got dim name {spec.name!r} in {spec}"
                )

            if modifier.axis not in parallel_infos[0]:
                continue
            axis_size: int = parallel_infos[0][modifier.axis].axis_size

            if modifier.ordering == Ordering.INTERLEAVE:
                params = InterleaveToNaturalParams(
                    dim_name=spec.name,
                    cp_size=axis_size,
                )
            elif spec.name == TOKEN_DIM_NAME:
                if thd_global_seq_lens is None:
                    raise ValueError(
                        "thd_global_seq_lens is required for zigzag reorder on 't' dimension"
                    )
                params = ZigzagToNaturalThdParams(
                    dim_name=spec.name,
                    cp_size=axis_size,
                    seq_lens=thd_global_seq_lens,
                )
            elif spec.name == SEQ_DIM_NAME:
                params = ZigzagToNaturalParams(dim_name=spec.name, cp_size=axis_size)
            else:
                raise ValueError(
                    f"Unsupported zigzag dim name {spec.name!r}, "
                    f"expected one of {sorted(_ALLOWED_REORDER_DIM_NAMES)}"
                )

            plans.append(ReordererPlan(params=params))

    return plans
