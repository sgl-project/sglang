"""Build JIT kernel modules in a side thread while the model weights load.

With a cold JIT cache, each `load_jit` module compiles at its first call. Most
first calls come after the weight load (CUDA graph setup, graph capture, KV
cache build), so the compiles add to the startup critical path. Most module
keys depend only on the server args, the model config and the GPU, which are
all known before the weight load. A provider returns the builders for those
keys, and `JitPrewarm` runs them in a side thread during the weight load. The
first call then gets the module from the JIT cache. With a warm cache, each
builder is a cache hit.

To add a kernel family, write a provider next to the code that loads the
module and add its `module:function` path and relative compile cost to
`PROVIDERS`. A provider takes a
`JitPrewarmInputs` and returns builders: the `cache_once` module factory with
its arguments bound, as for `parallel_compile`. It must return the keys that
the runtime loads; test it against the runtime selection. A provider that
cannot derive its keys returns none, and its kernels compile on first use, as
without the prewarm.
"""

from __future__ import annotations

import dataclasses
import importlib
import logging
import threading
import time
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence

import torch

from sglang.kernels.jit.utils import parallel_compile
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)

Builder = Callable[[], object]


@dataclasses.dataclass(frozen=True)
class Provider:
    path: str
    weight: int
    enabled: Callable[[JitPrewarmInputs], bool] = lambda _: True


def _hicache_enabled(_: JitPrewarmInputs) -> bool:
    from sglang.srt.runtime_context import get_memory

    memory = get_memory()
    return memory.enable_hierarchical_cache and (
        memory.hicache_io_backend == "kernel" or memory.enable_hisparse
    )


def _dsa_topk_enabled(inputs: JitPrewarmInputs) -> bool:
    from sglang.srt.configs.model_config import is_deepseek_dsa

    return envs.SGLANG_OPT_USE_TOPK_V2.get() and is_deepseek_dsa(
        inputs.model_config.hf_config
    )


def _eagle_enabled(_: JitPrewarmInputs) -> bool:
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    return SpeculativeAlgorithm.from_string(get_spec().speculative_algorithm).is_eagle()


def _activation_enabled(inputs: JitPrewarmInputs) -> bool:
    model = inputs.model_config
    return getattr(
        getattr(model, "hf_text_config", None), "hidden_act", None
    ) == "silu" and model.dtype in (torch.bfloat16, torch.float16)


def _dsa_metadata_enabled(inputs: JitPrewarmInputs) -> bool:
    from sglang.srt.configs.model_config import is_deepseek_dsa

    return _eagle_enabled(inputs) and is_deepseek_dsa(inputs.model_config.hf_config)


PROVIDERS = (
    Provider(
        "sglang.srt.mem_cache.pool_host.jit_kernels:hicache_jit_prewarm_builders",
        weight=10,
        enabled=_hicache_enabled,
    ),
    Provider(
        "sglang.srt.layers.attention.dsa.dsa_topk_backend:dsa_topk_jit_prewarm_builders",
        weight=40,
        enabled=_dsa_topk_enabled,
    ),
    Provider(
        "sglang.srt.layers.activation:activation_jit_prewarm_builders",
        weight=8,
        enabled=_activation_enabled,
    ),
    Provider(
        "sglang.srt.speculative.eagle_utils:eagle_tree_jit_prewarm_builders",
        weight=5,
        enabled=_eagle_enabled,
    ),
    Provider(
        "sglang.srt.layers.attention.dsa.dsa_metadata_manager:dsa_metadata_copy_jit_prewarm_builders",
        weight=15,
        enabled=_dsa_metadata_enabled,
    ),
    Provider(
        "sglang.srt.layers.sampler:sampling_argmax_jit_prewarm_builders",
        weight=7,
        enabled=lambda inputs: getattr(inputs.model_config, "is_generation", False),
    ),
)


@dataclasses.dataclass(frozen=True)
class JitPrewarmInputs:
    """What a provider can use to derive its keys, before the weight load."""

    model_config: ModelConfig


class JitPrewarm:
    """The side thread that builds the provider keys. `wait` joins it."""

    def __init__(self, thread: Optional[threading.Thread] = None):
        self._thread = thread

    @classmethod
    def start(
        cls,
        inputs: JitPrewarmInputs,
        *,
        gpu_id: Optional[int],
        local_rank: int = 0,
        local_world_size: int = 1,
        providers: Sequence[Provider] = PROVIDERS,
    ) -> JitPrewarm:
        if (
            envs.SGLANG_CRASH_ON_JIT_COMPILE.get()
            or not envs.SGLANG_JIT_PREWARM.get()
            or not torch.cuda.is_available()
            or torch.version.hip
        ):
            return cls()
        budget = max(1, envs.SGLANG_JIT_PREWARM_MAX_WORKERS.get())
        participating_ranks = min(local_world_size, budget)
        if local_rank >= participating_ranks:
            return cls()
        workers, extra = divmod(budget, participating_ranks)
        builders = collect_builders(inputs, providers)[local_rank::participating_ranks]
        if not builders:
            return cls()
        thread = threading.Thread(
            target=_build_all,
            args=(builders, gpu_id, workers + (local_rank < extra)),
            name="jit-prewarm",
            daemon=True,
        )
        thread.start()
        return cls(thread)

    def wait(self) -> None:
        """Join the thread. Call before the first kernel load that can race it."""
        thread, self._thread = self._thread, None
        if thread is None:
            return
        tic = time.perf_counter()
        thread.join()
        logger.info("JIT prewarm wait: %.2f s.", time.perf_counter() - tic)


def collect_builders(
    inputs: JitPrewarmInputs, providers: Sequence[Provider] = PROVIDERS
) -> List[Builder]:
    """The builders of all providers. A provider that fails gives none."""
    builders: List[Builder] = []
    for entry in sorted(providers, key=lambda entry: entry.weight, reverse=True):
        path = entry.path
        module_name, _, attr = path.partition(":")
        try:
            if not entry.enabled(inputs):
                continue
            provider = getattr(importlib.import_module(module_name), attr)
            builders += list(provider(inputs))
        except Exception:
            logger.warning(
                "JIT prewarm provider %s failed; its kernels build on first use.",
                path,
                exc_info=True,
            )
    return builders


def _build_all(
    builders: List[Builder], gpu_id: Optional[int], max_workers: int
) -> None:
    tic = time.perf_counter()
    failed = [
        name
        for name in parallel_compile(
            (_guarded(b, gpu_id) for b in builders),
            max_workers=min(len(builders), max_workers),
        )
        if name is not None
    ]
    logger.info(
        "JIT prewarm built %d modules in %.2f s (%d failed).",
        len(builders),
        time.perf_counter() - tic,
        len(failed),
    )


def _guarded(builder: Builder, gpu_id: Optional[int]) -> Callable[[], Optional[str]]:
    """Run `builder`; return None, or its name if it failed."""

    def run() -> Optional[str]:
        try:
            if gpu_id is not None:
                # The CUDA current device is per thread.
                torch.cuda.set_device(gpu_id)
            builder()
            return None
        except Exception:
            name = _builder_name(builder)
            logger.warning(
                "JIT prewarm of %s failed; it builds on first use.",
                name,
                exc_info=True,
            )
            return name

    return run


def _builder_name(builder: Builder) -> str:
    func = getattr(builder, "func", builder)
    args = getattr(builder, "args", ())
    keywords = getattr(builder, "keywords", {})
    params = [repr(a) for a in args] + [f"{k}={v!r}" for k, v in keywords.items()]
    return f"{getattr(func, '__name__', repr(func))}({', '.join(params)})"
