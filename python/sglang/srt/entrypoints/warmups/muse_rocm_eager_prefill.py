"""Muse Spark ROCm startup warmup: eager prefill / extend widths before the server reports ready.

The breakable prefill graphs and the decode / verify graphs compile and load their kernels at capture, but eager
prefill (every TP4 prefill, TP8 prefill above the largest bucket) and the DFlash draft extend meet their Triton
specializations (row counts divisible by 16 or not, per-width-class tiles), FlyDSL MoE tiles and extend-with-prefix
attention variants on the first request of each width class. Compiled and loaded while serving, each one stalls
every rank for the compile and needs device memory the caching allocator may already hold. This warmup sends one
request per width class (plus prefix-hit extends, a multi-chunk prompt and a mixed concurrent batch) so those loads
happen before /health answers. The dense GEMMs' hipBLASLt code objects are loaded earlier, before the KV pool is
sized (rocm_muse_spark/code_object_prewarm.py).
"""

import asyncio
import logging
import time
from typing import TYPE_CHECKING

import numpy as np

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.managers.io_struct import GenerateReqInput

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__name__)

# Single-request prefill widths: both sides of each multiple-of-16 specialization, the small / mid / large FlyDSL
# MoE tile classes (routed rows <= 64, <= 1024, above; M 512 / 1024 / 4096 switches), the hipBLASLt width classes
# of the eager dense GEMMs (1028, 1280, 4096) and a full chunk.
_WIDTHS = (
    1, 7, 16, 17, 100, 128, 129, 320, 333, 512, 513, 777, 1024, 1029, 1290, 2048, 2111,
    4096, 4111, 8192, 8203, 16384,
)


async def muse_rocm_eager_prefill_warmup(
    disaggregation_mode: str, tokenizer_manager: "TokenizerManager"
):
    rng = np.random.default_rng(20261209)

    def ids(n: int) -> list:
        # Plain-text token range; random ids keep the radix cache from matching earlier warmup prompts.
        return rng.integers(1000, 100000, size=n).tolist()

    async def run(input_ids: list, max_new_tokens: int = 3) -> None:
        req = GenerateReqInput(
            input_ids=input_ids,
            sampling_params={"max_new_tokens": max_new_tokens, "temperature": 0.0},
        )
        if disaggregation_mode != "null":
            req.bootstrap_room = 0
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        async for _ in tokenizer_manager.generate_request(req, None):
            pass

    tic = time.perf_counter()
    for n in _WIDTHS:
        await run(ids(n))
    # Extends over a cached prefix (prefix-hit attention / KV paths), and a prompt longer than one chunk.
    base = ids(4096)
    await run(base)
    for n in (1, 333, 2111):
        await run(base + ids(n))
    await run(ids(40000))
    # A mixed batch of concurrent prefills.
    await asyncio.gather(*(run(ids(n)) for n in (17, 129, 300, 700, 1000, 2500, 5000, 64)))
    logger.info(
        "Muse ROCm eager prefill warmup: %d requests in %.1f s",
        len(_WIDTHS) + 13,
        time.perf_counter() - tic,
    )
