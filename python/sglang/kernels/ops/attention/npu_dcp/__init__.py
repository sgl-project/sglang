# Copyright 2023-2026 SGLang Team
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

"""Ascend NPU Triton kernels for decode context parallel (DCP) all-to-all."""

from sglang.kernels.ops.attention.npu_dcp.a2a_combine import (
    combine_npu_dcp_lse,
    pack_npu_dcp_output_lse,
)
from sglang.kernels.ops.attention.npu_dcp.sfa_exchange import (
    can_sfa_dcp_exchange,
    merge_sfa_dcp_exchange,
    pack_sfa_dcp_exchange,
)
from sglang.kernels.ops.attention.npu_dcp.triton_utils import (
    init_npu_triton_device_properties,
    is_triton_ascend_available,
)

__all__ = [
    "can_sfa_dcp_exchange",
    "combine_npu_dcp_lse",
    "init_npu_triton_device_properties",
    "is_triton_ascend_available",
    "merge_sfa_dcp_exchange",
    "pack_npu_dcp_output_lse",
    "pack_sfa_dcp_exchange",
]
