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
"""Keyed profiles: one key, ``engine/model/system/ctx/gen/workload``, resolves to one profile: the values of atrium's
own settings, each with the file:line it came from. A key selects no code and holds no engine
configuration.

A process reads a profile only when asked, through one loader (load.py): the service's ``--profile KEY`` (or one
facet, ``--profile workload=agentx``). A profile's values apply
first and the command line wins; without one, nothing reads the files.

    python3 -m atrium.profiles list | explain KEY | validate | affected PATH ... | env SPEC --role ROLE

A role's ``<role>.rank.*`` values are its worker processes' environment: ``env`` prints them as shell lines a launcher
evaluates (rankenv.py), and the service started with ``--profile`` compares them with what each rank reports in its
hello (service/ranksettings.py).
"""

from .key import DIMENSIONS, ROLES, Key, Pattern
from .resolve import Profile, Resolver, Value

__all__ = ["DIMENSIONS", "ROLES", "Key", "Pattern", "Profile", "Resolver", "Value"]
