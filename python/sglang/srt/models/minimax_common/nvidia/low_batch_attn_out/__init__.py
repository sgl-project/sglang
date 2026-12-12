# SPDX-License-Identifier: Apache-2.0
"""Low-batch (1-32 rows) attention output of MiniMax-M3.1 at TP4 or TP8 on SM100.

o_proj runs FlashInfer's low-latency MXFP8 GEMM with a fixed tactic per
activation tile. Under PDL only its activation loads wait for the producer
kernel, so the o_proj weights of a rank stream in while the attention (or the
input quantize) is still running.

Import is deferred to first use (``layer.get_low_batch_o_proj``): the package
pulls in ``cutlass`` and compiles kernels for the current device.
"""
