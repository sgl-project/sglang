"""Paged experts on Ascend: the runner contract for the Ascend MoE runner.

The Ascend runner applies router weights and combines top-k outputs internally via
``npu_moe_finalize_routing``. Each wave returns a partial ``[tokens, hidden]`` output
(with out-of-wave routes masked to weight 0 at slot 0); summing the waves matches the
unpaged runner's output. The runner uses ``num_experts = K`` so the routing tables match
the K physical slot IDs.

Registered with paged experts when this module is imported from ``ascend.py``, so the
shared ``paged_experts`` package carries no direct Ascend imports.
"""

from __future__ import annotations

from dataclasses import replace

from sglang.srt.layers.moe.paged_experts.runners import (
    CombiningContract,
    register_runner_contract,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend


class AscendRunnerContract(CombiningContract):
    """Contract for ``MoeRunnerBackend.ASCEND``."""

    drops_outside = False
    repacks = True

    def runner_config(self, moe_runner_config, num_slots: int):
        config = self.combining_config(moe_runner_config, num_slots)
        return replace(config, num_experts=num_slots)


register_runner_contract(MoeRunnerBackend.ASCEND.value, AscendRunnerContract())
