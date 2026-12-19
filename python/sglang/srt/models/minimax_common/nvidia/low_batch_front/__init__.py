# SPDX-License-Identifier: Apache-2.0
"""Fused attention front (1-16 rows) of MiniMax-M3.1 at TP4 on SM100.

One CuTe DSL cluster kernel (``front_kernel``) with its peer-memory transport
and exchange helpers (``_comm``, ``_exchange``); the NVFP4 epilogue writes
SGLang's pool layout and block encoding.

``layer.py`` binds it to the model (``SGLANG_MINIMAX_M3_LOW_BATCH_FRONT``);
the kernel modules import ``cutlass`` and are loaded only when it is on.
"""
