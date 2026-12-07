# SPDX-License-Identifier: Apache-2.0
"""Shared device runtime of the HIP monokernels (RFC #43949).

A resident grid with one workgroup per CU (``plan``), wave ops and buffer access
(``ops``), the tagged mailbox and sentinel regions between workgroups and GPUs
(``sync``), the deadlines and error words every wait runs under (``guard``),
symmetric uncached peer memory (``peer``) and launch tags from a host-bumped
step epoch (``tag``).

Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6 (MIT License,
Copyright (C) 2026, Advanced Micro Devices, Inc.) by way of the sgl-amd-mono
monokernels; each file names its origin.
"""
