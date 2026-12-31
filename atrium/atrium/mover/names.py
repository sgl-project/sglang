# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mover-owned environment variable names, with standard-library-only dependencies.

No values are read or parsed here.
"""
#: ``TRTLLM_ATRIUM_NIC_CONNECT_TIMEOUT_S``: longest wait for a new peer's connection (``NicAgent.connect``), e.g. 30.
#: Default 0, opt-in until a hardware smoke: no limit, the connect runs on the caller's thread as it always did
CONNECT_TIMEOUT_ENV = "TRTLLM_ATRIUM_NIC_CONNECT_TIMEOUT_S"
#: ``TRTLLM_ATRIUM_NATIVE_DIR``: where the native helpers (the copy pacer's, the NIC loop's, an adapter's) are built,
#: once per source version; default ``~/.cache/atrium`` (a container with a read-only home points it elsewhere)
NATIVE_DIR_ENV = "TRTLLM_ATRIUM_NATIVE_DIR"
