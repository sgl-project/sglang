"""Build at scheduler init the kernels the first prefill or the first decode
verify would otherwise build, on every rank at once."""

import logging
import math
import time

from sglang.srt.runtime_context import get_disagg, get_spec

logger = logging.getLogger(__name__)
_META = {}  # runner class name -> {bs: replay-metadata seconds}
_ERRORS = []


def _spec_decode_on_dsa(attn_backend) -> bool:
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.utils import is_cuda

    if not (
        get_disagg().disaggregation_mode == "decode"
        and is_cuda()
        and SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        ).is_eagle()
    ):
        return False
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    return isinstance(attn_backend, DeepseekSparseAttnBackend)


def replay_capture_metadata(runner, attn_backend, forward_batch) -> None:
    """Run once, outside the graph, the replay metadata of the size just
    captured, so its per-size kernels build here and not at the first replay."""
    if not _spec_decode_on_dsa(attn_backend):
        return
    name, bs = type(runner).__name__, forward_batch.batch_size
    t = time.perf_counter()
    try:
        attn_backend.init_forward_metadata_out_graph(forward_batch)
    except Exception as e:  # the first real replay still builds it
        _ERRORS.append(f"{name} bs {bs}: {e!r}")
        logger.exception("INITJIT_META_ERROR %s bs %d", name, bs)
        return
    _META.setdefault(name, {})[bs] = time.perf_counter() - t


def load_eager_modules(sched) -> None:
    """The JIT modules the first verify / sampling step loads, built in
    parallel; AIR workspace reserved."""
    import torch

    from sglang.kernels.jit.utils import parallel_compile
    from sglang.kernels.ops.layernorm.norm import RMSNormMode, precompile_rmsnorm
    from sglang.kernels.ops.sampling import air_top_p_parallel as air
    from sglang.kernels.ops.sampling import argmax_jit, softmax_jit
    from sglang.kernels.ops.speculative import sampling as spec_sampling
    from sglang.kernels.ops.speculative import tree
    from sglang.srt.environ import envs

    hf, vocab = sched.model_config.hf_config, sched.model_config.vocab_size
    air_on = envs.SGLANG_OPT_AIR_TOP_P_PARALLEL.get()
    builds = [
        lambda: softmax_jit._precompile(torch.float32, vocab),
        lambda: argmax_jit._jit_argmax_module(torch.float32),
        lambda: spec_sampling._jit_sampling_module(math.gcd(4, vocab), True),
        tree._jit_tree_module,
    ]
    builds += [
        lambda d=d: precompile_rmsnorm(d, torch.bfloat16, RMSNormMode.PLAIN, False)
        for d in (hf.kv_lora_rank, hf.q_lora_rank)
    ]
    if air_on:
        builds.append(lambda: air._jit_module(air.CUDA_FILE))
    t = time.perf_counter()
    parallel_compile(builds)
    rows = cap = 0
    if air_on:
        rows = sched.max_running_requests * (
            get_spec().speculative_num_draft_tokens or 1
        )
        _, cap = air.reserve_air_top_p_workspace(rows, torch.device("cuda"))
    logger.info(
        "INITJIT eager modules: %d built in %.1f s (vocab %d, rmsnorm %d/%d); "
        "AIR %s rows %d capacity %d",
        len(builds),
        time.perf_counter() - t,
        vocab,
        hf.kv_lora_rank,
        hf.q_lora_rank,
        "on" if air_on else "off",
        rows,
        cap,
    )


def _warm_prefill_topk() -> None:
    from sglang.srt.layers.attention.dsa import hcb_prefill_port as hcb

    if not hcb.enabled() or hcb._TOPK != "fi_gvr2":
        return
    try:
        hcb._fi()  # lru_cached: the first prefill gets the same cache hit
    except Exception as e:  # the first prefill still runs it
        logger.exception("INITJIT P HCB_TOPK_FI FAILED: %r", e)
        return
    logger.info("INITJIT P: HCB_TOPK_FI warmed at scheduler init")


def warm_scheduler(sched) -> None:
    if get_disagg().disaggregation_mode == "prefill":
        _warm_prefill_topk()
    elif _spec_decode_on_dsa(sched.tp_worker.model_runner.attn_backend):
        meta = "; ".join(
            f"{k} {len(v)} sizes {min(v)}-{max(v)} {sum(v.values()):.1f}s"
            for k, v in sorted(_META.items())
        )
        logger.info(
            "INITJIT_META capture replay-metadata: %s; errors %d",
            meta or "none",
            len(_ERRORS),
        )
        try:
            load_eager_modules(sched)
        except Exception as e:  # the lazy first-use build still serves
            logger.exception("INITJIT eager modules FAILED: %r", e)
