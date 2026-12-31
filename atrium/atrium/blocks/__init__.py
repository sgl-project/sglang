# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Logical KV blocks and the physical layouts of the locations that hold them (engine-independent, numpy only).

``spec``: a location's layout of one lifecycle (members, heads per member, pools, piece order); ``plan``: conversion
plans between two layouts of the same compat class, their addresses for a mover, a reference executor and a
layout-independent digest."""

from .plan import Template, addresses, apply, canonical, logical_digest, plan, staged
from .spec import LayerKV, Layout, MemberSpec, Pool, full_layout, heads_of, packed, tp_layout

__all__ = ["LayerKV", "Layout", "MemberSpec", "Pool", "Template", "addresses", "apply", "canonical", "full_layout",
           "heads_of", "logical_digest", "packed", "plan", "staged", "tp_layout"]
