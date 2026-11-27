# SPDX-License-Identifier: Apache-2.0
"""K3.1 sparse verify DSA indexer score as one PDL kernel (index_score.cuh), in place of DeepGEMM's
``fp8_paged_mqa_logits`` for verify steps of <= 8 query rows per request (opt-in: verify_binding.INDEX_SCORE).

Same scores as DeepGEMM's paged MQA logits over the FP8 index-K cache (FP32 accumulation; only summation orders
differ): ``logits[r, t] = kscale[t] * sum_h w[r, h] * relu(q8[r, h] . k8[t])`` for every position of the row's
request up to its longest row context (rounded up to the page); consumers read [0, contexts[r]). It is launched with
PDL right behind the index front on the same stream: before its wait it stages the index-K pages earlier steps wrote
(and prefetches the rest of its range into L2), after it the front's q8 / w and the pages of this step's keys.
"""

import os
from functools import cache
from pathlib import Path

import torch

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("load_jit", "make_cpp_args"),
}

MAX_Q = 8  # query rows per request (verify width) the kernel serves
MAX_REQUESTS = 64
PAGE = 64
BUFFERS = 12  # index-K pages staged per CTA and window (shared memory: 2 x 37 KB q + 9.25 KB per page)


# 1: FP8 products as exact f16 HMMA (m16n8k16 after an exact E4M3 -> f16 convert); 0: FP8 mma.sync m16n8k32
MMA = 1


@cache
def _load(buffers, mma=MMA):
    import sglang
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(buffers, mma)
    return load_jit(
        "k31_index_score",
        *args,
        cuda_files=[_cuh_file()],
        cuda_wrappers=[("run", f"k31_index_score::Binding<{args}>::run")],
        extra_include_paths=[str(Path(sglang.__file__).parent / "kernels/jit/csrc")],
    )


@cache
def _sm_count(index):
    return torch.cuda.get_device_properties(index).multi_processor_count


def serves(requests, query_width):
    return 1 <= query_width <= MAX_Q and 1 <= requests <= MAX_REQUESTS


class IndexerScore:
    """``run(q8, w, cache, table, contexts)`` -> fp32 logits [requests x q, pages x 64] (a fresh tensor per call, as
    DeepGEMM's: the CUDA-graph pool reuses it across layers)."""

    def __init__(self, device, *, buffers=BUFFERS, ctas=None, mma=MMA):
        self.device = torch.device(device)
        self.buffers = int(buffers)
        # CTAs: one per SM by default; SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE_CTAS overrides (development knob)
        ctas = ctas or int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE_CTAS", "0"))
        self.ctas = int(ctas) if ctas else _sm_count(self.device.index)
        self.module = _load(self.buffers, int(mma))

    def run(self, q8, w, cache, table, contexts, out=None):
        """``q8``: FP8 [rows, 32, 128] (or a [requests, q, 32, 128] view); ``w``: FP32 [rows, 32] (or [rows, 32, 1]);
        ``cache``: uint8 index-K pages [pages, 64 * 132] (or DeepGEMM's [pages, 64, 1, 132] view); ``table``: int32
        [requests, max pages]; ``contexts``: int32 [requests, q] keys per row."""
        requests, q = contexts.shape
        rows = requests * q
        q8 = q8.reshape(-1, 32, 128)[:rows].view(torch.uint8)
        w = w.reshape(-1, 32)
        cache = cache.view(torch.uint8).reshape(cache.shape[0], -1)
        width = table.shape[1] * PAGE
        if out is None:
            out = torch.empty((rows, width), dtype=torch.float32, device=q8.device)
        self.module.run(q8, w, cache, table, contexts, out, self.ctas)
        return out


def _cuh_file() -> str:
    """index_score.cuh, written from its vendored string constant (``index_score_cuh``) for load_jit."""
    from . import index_score_cuh
    from ._cuh import materialize

    return materialize(index_score_cuh)
