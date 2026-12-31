# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""atrium's SGLang adapter: PD serving with pipeline-parallel prefill servers and attention-DP decode servers.
SGLang loads it as a plugin (``connector.register``); ``connector.py`` is the only module that
imports SGLang, ``caps.py`` the only one that reads its parallel configuration."""
