# SPDX-License-Identifier: Apache-2.0
"""Provider types for SGLang's NVIDIA megakernel binding."""

from typing import Any, Callable, Optional

from sglang.kernels.plugin_kernels.megakernel.spec import (
    BuiltMegakernel,
    MegakernelSpec,
    Requirements,
)


class NvidiaRequirements(Requirements, frozen=True):
    """Launch and device requirements for an NVIDIA provider."""

    resident_blocks: int = 0  # SMs the persistent grids need


class NvidiaMegakernelSpec(MegakernelSpec, frozen=True):
    """Target or draft provider served by the NVIDIA binding."""

    requires: NvidiaRequirements
    # Optional tensor entry for multi-token verify, given weights and a deadline.
    tensor_verify_binding_kind: int = 0
    tensor_verify_build: Optional[Callable[[Any, float], BuiltMegakernel]] = None
    # A key of binding.BINDING_KINDS. Empty selects by architecture.
    binding: str = ""
    # The build offers SupportsPrefillBody.
    prefill_graph: bool = False
