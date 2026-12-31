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
"""The CUDA streams atrium makes for its own copies: the copy pacer's (an SGLang decode rank's demotions and its
landings' copies) and the SGLang decode rank's landing digests (ATRIUM_SGL_CHECKSUM_D).

``torch.cuda.Stream()`` makes no CUDA stream: it hands out one of PyTorch's pooled streams per priority level, round
robin over the process. The same pool serves the engine's forward stream, its side streams and the DWDP weight-pull
copy streams. A pooled stream given to atrium can therefore be one the engine queues work on: atrium's next command then
waits behind that work, and the engine's behind atrium's. Nothing in either program shows it.

TRTLLM_ATRIUM_OWN_STREAMS=1 (opt-in): every stream atrium makes is a CUDA stream of its own (cudaStreamCreateWithPriority,
non-blocking, at the priority asked; the default priority otherwise), wrapped in ``torch.cuda.ExternalStream``. The
streams live as long as the process. Off (the default): PyTorch's pooled streams, as before.
"""
import os
from typing import Optional

__all__ = ["make_stream", "own_streams"]

_MADE: list = []  # (stream object, CUDA handle) of every own stream: kept for the process's lifetime


def own_streams(environ=None) -> bool:
    """TRTLLM_ATRIUM_OWN_STREAMS=1: atrium's streams are CUDA streams of their own."""
    env = os.environ if environ is None else environ
    return (env.get("TRTLLM_ATRIUM_OWN_STREAMS", "0") or "0").strip() == "1"


def make_stream(device: int, priority: Optional[int] = None, torch_mod=None, cudart=None):
    """A stream on ``device`` (an object with ``cuda_stream``): PyTorch's pooled stream at ``priority`` (None: the
    default), or with TRTLLM_ATRIUM_OWN_STREAMS=1 a CUDA stream of its own at that priority."""
    if torch_mod is None:
        import torch as torch_mod
    if not own_streams():
        if priority is None:
            return torch_mod.cuda.Stream(device=device)
        return torch_mod.cuda.Stream(device=device, priority=priority)
    if cudart is None:
        from cuda.bindings import runtime as cudart
    with torch_mod.cuda.device(device):
        res = cudart.cudaStreamCreateWithPriority(cudart.cudaStreamNonBlocking, 0 if priority is None else int(priority))
    err, handle = res[0], res[1]
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaStreamCreateWithPriority failed: {err}")
    stream = torch_mod.cuda.ExternalStream(int(handle), device=device)
    _MADE.append((stream, handle))
    return stream
