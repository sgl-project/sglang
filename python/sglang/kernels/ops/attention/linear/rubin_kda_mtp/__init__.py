# SPDX-License-Identifier: Apache-2.0
"""TensorRT-LLM's Rubin KDA multi-token verify (NVIDIA/TensorRT-LLM#22660, head 8bef3c58).

The kernels are vendored with one change: the raw conv inputs of the pending drafts live in
their own ``ct_q/ct_k/ct_v`` tensors instead of conv-state columns ``W-1..``, so the committed
window stays in sglang's packed ``[slot, W-1, q|k|v]`` conv pool; and a negative slot (a CUDA-graph
padded row) is read as the reserved padding slot 0.
"""
