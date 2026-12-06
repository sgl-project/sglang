# Copyright 2023-2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from dataclasses import dataclass
from typing import Literal, Optional

import torch

from sglang.kernels.ops.moe.eplb_map_record import eplb_map_and_record
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.runtime_context import get_exec


@dataclass
class ExpertLocationDispatchInfo:
    ep_dispatch_algorithm: Literal["static", "dynamic", "fake", "lp"]
    # (num_logical_experts,)
    partial_logical_to_rank_dispatch_physical_map: Optional[torch.Tensor]
    # (num_logical_experts, X)
    partial_logical_to_all_physical_map: torch.Tensor
    # (num_logical_experts,)
    partial_logical_to_all_physical_map_num_valid: torch.Tensor
    num_physical_experts: int
    # Whether every rank must pick the same physical expert for a token. True
    # without an a2a backend: all EP ranks then run the MoE over the same tokens
    # and sum their partial outputs, so a rank-dependent pick counts a replicated
    # logical expert several times. With one, each rank dispatches only its own
    # tokens and is free to disagree.
    rank_invariant: bool = False
    # This layer's MegaGate int32 (physical map, replica count); None casts per call.
    mega_gate_maps: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    @classmethod
    def init_new(cls, layer_id: int, *, is_draft: bool = False):
        if is_draft:
            return None
        ep_dispatch_algorithm = get_exec().moe.ep_dispatch_algorithm
        if ep_dispatch_algorithm is None:
            return None
        expert_location_metadata = get_global_expert_location_metadata()
        assert expert_location_metadata is not None, (
            "Expert dispatch requires placement metadata"
        )

        expert_location_metadata = get_global_expert_location_metadata()
        assert expert_location_metadata is not None, (
            "no expert location metadata: the model class is missing "
            "get_model_config_for_expert_location"
        )

        return cls(
            ep_dispatch_algorithm=ep_dispatch_algorithm,
            rank_invariant=get_exec().moe.moe_a2a_backend == "none",
            partial_logical_to_rank_dispatch_physical_map=(
                expert_location_metadata.logical_to_rank_dispatch_physical_map[
                    layer_id, :
                ]
                if expert_location_metadata.logical_to_rank_dispatch_physical_map
                is not None
                else None
            ),
            partial_logical_to_all_physical_map=expert_location_metadata.logical_to_all_physical_map[
                layer_id, :
            ],
            partial_logical_to_all_physical_map_num_valid=expert_location_metadata.logical_to_all_physical_map_num_valid[
                layer_id, :
            ],
            num_physical_experts=expert_location_metadata.num_physical_experts,
            mega_gate_maps=(
                tuple(
                    m[layer_id]
                    for m in expert_location_metadata.mega_gate_maps(
                        ep_dispatch_algorithm
                    )
                )
                if envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get()
                and ep_dispatch_algorithm in ("static", "dynamic")
                else None
            ),
        )


def transform_select_experts_inputs(
    router_logits: torch.Tensor,
    correction_bias: Optional[torch.Tensor],
    info: Optional[ExpertLocationDispatchInfo],
):
    if (info is not None) and (info.ep_dispatch_algorithm == "fake"):
        router_logits.uniform_(5, 10)
        if correction_bias is not None:
            correction_bias = torch.zeros_like(correction_bias)
    return router_logits, correction_bias


def solve_lplb_prob(
    topk_ids: torch.Tensor,
    info: Optional[ExpertLocationDispatchInfo],
    layer_id: Optional[int],
) -> Optional[torch.Tensor]:
    """Run this layer's LPLB solver for ``topk_ids``, if LP dispatch is active.

    The solver contains an EP all-reduce, so it must run outside any compiled
    region and every EP rank must call it on every forward (including ranks with
    an empty ``topk_ids``).  Callers pass the routed ids, without fused shared
    expert columns.
    """
    if info is None or info.ep_dispatch_algorithm != "lp":
        return None
    from sglang.srt.eplb.lplb_solver import get_global_lplb_solver

    lplb_solver = get_global_lplb_solver(layer_id)
    if lplb_solver is None:
        return None
    return lplb_solver.solve(topk_ids)


def topk_ids_logical_to_physical(
    topk_ids: torch.Tensor,
    info: Optional[ExpertLocationDispatchInfo],
    log2phy_prob: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if info is None:
        return topk_ids

    if info.ep_dispatch_algorithm == "static":
        return _topk_ids_logical_to_physical_static(topk_ids, info)
    if info.ep_dispatch_algorithm in ["dynamic", "fake"]:
        return _topk_ids_logical_to_physical_dynamic(topk_ids, info)
    if info.ep_dispatch_algorithm == "lp":
        if log2phy_prob is None:
            raise RuntimeError(
                "ep_dispatch_algorithm='lp' but log2phy_prob is None at dispatch "
                f"time (topk_ids.shape={tuple(topk_ids.shape)})."
            )
        return _topk_ids_logical_to_physical_probability(topk_ids, info, log2phy_prob)
    raise NotImplementedError(f"Unknown algorithm {info.ep_dispatch_algorithm}")


def topk_ids_logical_to_physical_and_record(
    topk_ids: torch.Tensor,
    info: Optional[ExpertLocationDispatchInfo],
    load_buffer: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    if info is not None and info.ep_dispatch_algorithm != "static":
        return None
    dispatch = (
        info.partial_logical_to_rank_dispatch_physical_map if info is not None else None
    )
    return eplb_map_and_record(topk_ids, dispatch, load_buffer, num_token_non_padded)


def _topk_ids_logical_to_physical_static(
    topk_ids: torch.Tensor, info: Optional[ExpertLocationDispatchInfo]
) -> torch.Tensor:
    physical_topk_ids = info.partial_logical_to_rank_dispatch_physical_map[topk_ids]
    if physical_topk_ids.dtype != topk_ids.dtype:
        physical_topk_ids = physical_topk_ids.to(topk_ids.dtype)
    return physical_topk_ids


def _topk_ids_logical_to_physical_dynamic(
    topk_ids: torch.Tensor, info: Optional[ExpertLocationDispatchInfo]
) -> torch.Tensor:
    """Spread each (token, logical expert) over that logical expert's replicas.

    Under ``rank_invariant`` the replica is picked by token row rather than at
    random: ``torch.randint`` reads the default CUDA generator, so agreement
    across ranks would rest on their philox offsets staying aligned, which
    nothing asserts, and it would make greedy requests non-reproducible. Both
    pick evenly, which is the load split EPLB's placement solver assumes.

    Row indexing leaves replicas unused for a single-row batch, where there is no
    imbalance to fix anyway.
    """
    topk_ids_original_shape = topk_ids.shape
    original_dtype = topk_ids.dtype
    device = topk_ids.device
    topk_ids = topk_ids.flatten()

    num_valid = info.partial_logical_to_all_physical_map_num_valid[topk_ids]
    if info.rank_invariant:
        slots_per_token = (
            topk_ids_original_shape[-1] if len(topk_ids_original_shape) > 1 else 1
        )
        row_index = (
            torch.arange(topk_ids.shape[0], dtype=num_valid.dtype, device=device)
            // slots_per_token
        )
        chosen_dispatch_index = row_index % num_valid
    else:
        chosen_dispatch_index = (
            torch.randint(0, 65536, topk_ids.shape, dtype=torch.int32, device=device)
            % num_valid
        )
    topk_ids = info.partial_logical_to_all_physical_map[topk_ids, chosen_dispatch_index]
    if topk_ids.dtype != original_dtype:
        topk_ids = topk_ids.to(original_dtype)

    topk_ids = topk_ids.view(topk_ids_original_shape)
    return topk_ids


def _topk_ids_logical_to_physical_probability(
    topk_ids: torch.Tensor,
    info: ExpertLocationDispatchInfo,
    log2phy_prob: torch.Tensor,
) -> torch.Tensor:
    """Select physical experts via the platform's fused dispatch kernel.

    CUDA runs the JIT kernel; Ascend NPU runs the Triton-Ascend port. There is
    no torch-reference fallback at runtime on either platform.
    """
    from sglang.srt.eplb.lplb_backend import get_lplb_backend

    return get_lplb_backend().dispatch_probability(
        topk_ids, log2phy_prob, info.partial_logical_to_all_physical_map
    )
