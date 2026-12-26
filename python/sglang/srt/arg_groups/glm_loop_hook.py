from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sglang.srt.arg_groups.cuda_graph_hook import (
    apply_deepep_adjustments,
    generate_decode_cuda_graph_batch_sizes,
    generate_prefill_cuda_graph_batch_sizes,
)
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.runtime_context import get_platform

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

_GLM_LOOP_EAGLE_ALGOS = frozenset({"EAGLE", "EAGLE3", "NEXTN"})
_GLM_LOOP_MAX_AUTO_DECODE_CG_BS = 512
_GLM_LOOP_MAX_AUTO_PREFILL_CG_BS = 32768


def apply_glm_loop_defaults(server_args: ServerArgs, hf_config) -> None:
    """Apply safe GlmLoop-only runtime defaults while preserving explicit overrides."""
    from sglang.srt.configs.glm_loop import is_glm_loop_config

    if not is_glm_loop_config(hf_config):
        return
    cfg = resolving_view(server_args)
    if cfg.encoder_only:
        return

    attn_dp_size = max(1, getattr(cfg, "attn_dp_size", 1) or 1)
    pp_size = max(1, getattr(cfg, "pp_size", 1) or 1)

    spec_algo = (getattr(cfg, "speculative_algorithm", None) or "").upper()
    if spec_algo in _GLM_LOOP_EAGLE_ALGOS:
        spec_updates: dict[str, int] = {}
        topk = getattr(cfg, "speculative_eagle_topk", None)
        if topk is None:
            topk = 1
            spec_updates["speculative_eagle_topk"] = 1
        if not getattr(cfg, "speculative_adaptive", False):
            steps = getattr(cfg, "speculative_num_steps", None)
            draft_tokens = getattr(cfg, "speculative_num_draft_tokens", None)
            default_steps, default_draft_tokens = (
                (5, 6)
                if getattr(cfg, "moe_a2a_backend", None) == "megamoe"
                and attn_dp_size > 1
                else (3, 4)
            )
            if steps is None and draft_tokens is None:
                spec_updates["speculative_num_steps"] = default_steps
                spec_updates["speculative_num_draft_tokens"] = default_draft_tokens
            elif steps is not None and draft_tokens is None and topk == 1:
                spec_updates["speculative_num_draft_tokens"] = steps + 1
            elif (
                steps is None
                and draft_tokens is not None
                and topk == 1
                and draft_tokens >= 2
            ):
                spec_updates["speculative_num_steps"] = draft_tokens - 1
        if spec_updates:
            declare_resolution(server_args, "apply_glm_loop_defaults", **spec_updates)

    if (
        (
            cfg.disaggregation_mode == "prefill"
            and cfg.enable_prefill_cp
            and not getattr(cfg, "pp_stage_tp_sizes", None)
        )
        or cfg.disaggregation_mode == "decode"
    ) and not envs.SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER.is_set():
        envs.SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER.set(True)
        logger.info(
            "Enabling SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1 for "
            "GlmLoopForConditionalGeneration PD (%s).",
            cfg.disaggregation_mode,
        )

    if pp_size > 1 and not getattr(cfg, "pp_stage_tp_sizes", None):
        _default_loop_pipeline_graphs_off(server_args, cfg)

    max_running_requests = getattr(cfg, "max_running_requests", None)
    cg_config = getattr(cfg, "cuda_graph_config", None)
    locked = getattr(server_args, "_cuda_graph_config_locked", set())
    cg_updated = False
    prefill_cg_updated = False
    if (
        max_running_requests is not None
        and max_running_requests > 0
        and getattr(cfg, "device", "cuda") != "cpu"
        and cfg.disaggregation_mode != "prefill"
        and cg_config is not None
        and cg_config.decode.backend != Backend.DISABLED
        and (Phase.DECODE, "max_bs") not in locked
        and (Phase.DECODE, "bs") not in locked
    ):
        divisor = attn_dp_size * pp_size
        required_bs = min(
            (max_running_requests + divisor - 1) // divisor,
            _GLM_LOOP_MAX_AUTO_DECODE_CG_BS,
        )
        current_bs = cg_config.decode.max_bs or 0
        if current_bs < required_bs:
            cg_config = with_phase(
                cg_config,
                Phase.DECODE,
                max_bs=required_bs,
                bs=generate_decode_cuda_graph_batch_sizes(server_args, required_bs),
            )
            cg_updated = True

    chunked_prefill_size = getattr(cfg, "chunked_prefill_size", None)
    prefill_cg_active = cg_config is not None and (
        cg_config.prefill.backend == Backend.BREAKABLE
        or (
            getattr(cfg, "enable_prefill_cp", False)
            and pp_size == 1
            and (Phase.PREFILL, "backend") not in locked
        )
    )
    if (
        chunked_prefill_size is not None
        and chunked_prefill_size > 0
        and getattr(cfg, "device", "cuda") != "cpu"
        and cfg.disaggregation_mode != "decode"
        and prefill_cg_active
        and (Phase.PREFILL, "max_bs") not in locked
        and (Phase.PREFILL, "bs") not in locked
    ):
        required_prefill_bs = min(
            max(1, chunked_prefill_size // attn_dp_size),
            _GLM_LOOP_MAX_AUTO_PREFILL_CG_BS,
        )
        max_total_tokens = getattr(cfg, "max_total_tokens", None)
        if max_total_tokens is not None and max_total_tokens > 0:
            required_prefill_bs = min(required_prefill_bs, max_total_tokens)
        current_prefill_bs = cg_config.prefill.max_bs or 0
        if current_prefill_bs < required_prefill_bs:
            cg_config = with_phase(
                cg_config,
                Phase.PREFILL,
                max_bs=required_prefill_bs,
                bs=generate_prefill_cuda_graph_batch_sizes(required_prefill_bs),
            )
            cg_updated = True
            prefill_cg_updated = True

    if cg_updated:
        declare_resolution(
            server_args,
            "apply_glm_loop_defaults",
            cuda_graph_config=cg_config,
        )
        if prefill_cg_updated:
            apply_deepep_adjustments(server_args)


def _default_loop_pipeline_graphs_off(server_args: ServerArgs, cfg) -> None:
    """Run a pipeline that cuts the loop eagerly; validation rejects a graph
    backend the user picked."""
    graphs = cfg.cuda_graph_config
    for phase in (Phase.DECODE, Phase.PREFILL):
        if (phase, "backend") not in server_args._cuda_graph_config_locked:
            graphs = with_phase(graphs, phase, backend=Backend.DISABLED)
    declare_resolution(server_args, "apply_glm_loop_defaults", cuda_graph_config=graphs)


def apply_glm_loop_autotune_skips(server_args: ServerArgs, hf_config) -> None:
    from sglang.srt.configs.glm_loop import is_glm_loop_config

    if not is_glm_loop_config(hf_config):
        return
    cfg = resolving_view(server_args)
    # TRTLLM MLA has one tactic; synthetic LSE buckets can exceed its workspace.
    declare_resolution(
        server_args,
        "apply_glm_loop_autotune_skips",
        flashinfer_autotune_skip_ops=sorted(
            set(cfg.flashinfer_autotune_skip_ops or ()) | {"trtllm_batch_decode_mla"}
        ),
    )


def validate_glm_loop_server_args(server_args: ServerArgs, hf_config) -> None:
    """Reject deployments the expanded-slot layout does not serve.

    Each rejection names a mechanism the loop region breaks, not a preference:
    the cycles share one set of parameters, and a later cycle's attention
    reads two cache banks of the same batch.
    """
    from sglang.srt.configs.glm_loop import is_glm_loop_config

    if not is_glm_loop_config(hf_config):
        return
    text_config = getattr(hf_config, "text_config", hf_config)
    cfg = resolving_view(server_args)
    # An encoder-only server runs the vision tower alone; the loop region and
    # its attention backends never execute there.
    if cfg.encoder_only:
        return

    def reject(flag: str, value, requirement: str):
        raise ValueError(f"GLM LoopLM does not support {flag}={value!r}; {requirement}")

    if cfg.pp_stage_cp_sizes and not cfg.pp_stage_tp_sizes:
        reject(
            "--pp-stage-cp-sizes",
            cfg.pp_stage_cp_sizes,
            "it applies to the stages of --pp-stage-tp-sizes",
        )
    if cfg.pp_stage_ep_sizes and not cfg.pp_stage_tp_sizes:
        reject(
            "--pp-stage-ep-sizes",
            cfg.pp_stage_ep_sizes,
            "it applies to the stages of --pp-stage-tp-sizes",
        )
    if cfg.pp_stage_tp_sizes:
        _validate_stage_cp_sizes(cfg, reject)
        _validate_stage_ep_sizes(cfg, reject)
        if cfg.pp_size != 3:
            reject(
                "--pipeline-parallel-size",
                cfg.pp_size,
                "use one stage each for prelude, loop and coda",
            )
        if not text_config.loop_prelude_layers or not text_config.loop_coda_layers:
            reject(
                "--pp-stage-tp-sizes",
                cfg.pp_stage_tp_sizes,
                "each of the three pipeline stages requires at least one layer",
            )
    elif cfg.pp_size != 1:
        _validate_loop_pipeline(cfg, reject)
    if cfg.enable_two_batch_overlap:
        reject(
            "--enable-two-batch-overlap",
            True,
            "two interleaved micro-batches would share one loop pass's "
            "cycle-0 Top-K and damp state",
        )
    _validate_prefill_cp(cfg, reject)
    if cfg.dcp_size > 1:
        reject(
            "--dcp-size",
            cfg.dcp_size,
            "the dual-bank read requires both KV banks on the same attention rank",
        )
    if cfg.cpu_offload_gb > 0:
        reject(
            "--cpu-offload-gb",
            cfg.cpu_offload_gb,
            "an alias slot holds the cycle-0 storage, so offloading it would "
            "move the same weights twice",
        )
    if cfg.enable_aiter_allreduce_fusion:
        reject(
            "--enable-aiter-allreduce-fusion",
            True,
            "the fused allreduce + norm path is not validated on ROCm for the "
            "loop region's boundaries",
        )

    fp4 = cfg.kv_cache_dtype == "fp4_mx_block16"
    if fp4:
        _validate_fp4_kv(cfg, text_config, reject)

    if text_config.loop_cycles <= 1:
        return
    _validate_hybrid_swa(cfg, hf_config, reject)
    if cfg.enable_hisparse and cfg.disable_hybrid_swa_memory:
        reject(
            "--disable-hybrid-swa-memory",
            True,
            "with --enable-hisparse a later cycle's own KV must stay in the "
            "device-resident window sub-pool; a HiSparse buffer holds only the "
            "Top-K rows, not the current bank's window",
        )
    if cfg.speculative_eagle_topk not in (None, 1):
        reject(
            "--speculative-eagle-topk",
            cfg.speculative_eagle_topk,
            "the current-cycle window supports a linear draft chain",
        )
    if cfg.attention_backend != "dsa":
        reject(
            "--attention-backend",
            cfg.attention_backend,
            "the loop slots run DSA sparse attention",
        )
    two_bank_backends = ("flashmla_sparse", "trtllm", "prims_ts")
    for flag, backend, allowed in (
        ("--dsa-prefill-backend", cfg.dsa_prefill_backend, two_bank_backends),
        (
            "--dsa-decode-backend",
            cfg.dsa_decode_backend,
            (*two_bank_backends, "flashmla_kv"),
        ),
    ):
        if backend not in allowed:
            reject(
                flag,
                backend,
                "a later cycle merges two sparse banks, which is implemented "
                "for flashmla_sparse, trtllm and prims_ts, and for flashmla_kv "
                "at decode",
            )
    backends = {cfg.dsa_prefill_backend, cfg.dsa_decode_backend}
    fp8 = cfg.kv_cache_dtype == "fp8_e4m3"
    fp8_on_raw = fp8 and backends <= {"trtllm", "prims_ts"}
    # flashmla_kv decodes the tile-scaled rows a flashmla_sparse prefill stores.
    fp8_packed = (
        fp8
        and cfg.dsa_prefill_backend == "flashmla_sparse"
        and cfg.dsa_decode_backend in ("flashmla_sparse", "flashmla_kv")
    )
    if cfg.kv_cache_dtype not in ("bf16", "bfloat16") and not (
        fp8_on_raw or fp8_packed or fp4
    ):
        reject(
            "--kv-cache-dtype",
            cfg.kv_cache_dtype,
            "the dual-bank read takes bf16, fp4_mx_block16 on flashmla_sparse, "
            "or fp8_e4m3 with both "
            "--dsa-prefill-backend and --dsa-decode-backend on one row layout: "
            "trtllm and prims_ts read unscaled fp8 rows, flashmla_sparse and "
            "a flashmla_kv decode the tile-scaled rows, and the two layouts "
            "cannot share a pool",
        )
    if cfg.dsa_decode_backend == "flashmla_kv" and not fp8_packed:
        reject(
            "--dsa-decode-backend",
            cfg.dsa_decode_backend,
            "flashmla_kv reads the tile-scaled fp8 rows in place: pass "
            "--kv-cache-dtype fp8_e4m3 with --dsa-prefill-backend flashmla_sparse",
        )
    platform = get_platform()
    is_sm90 = platform.is_cuda and (platform.is_sm90 or platform.device_sm == 90)
    if is_sm90:
        for flag, backend in (
            ("--dsa-prefill-backend", cfg.dsa_prefill_backend),
            ("--dsa-decode-backend", cfg.dsa_decode_backend),
        ):
            if backend in ("trtllm", "prims_ts"):
                reject(
                    flag,
                    backend,
                    "trtllm and prims_ts sparse MLA require SM100/SM103; "
                    "on Hopper (SM90) use flashmla_sparse",
                )
        if cfg.dsa_decode_backend == "flashmla_kv":
            reject(
                "--dsa-decode-backend",
                cfg.dsa_decode_backend,
                "FlashMLA packed fp8 dual-bank decode with an extra cache "
                "requires SM100/SM103; on Hopper (SM90) use "
                "--dsa-decode-backend flashmla_sparse",
            )
    if fp8_packed:
        _validate_packed_kv(cfg, reject, allow_prefill_cp=is_sm90)


def _validate_loop_pipeline(cfg, reject) -> None:
    """A pipeline of one-GPU stages may cut the loop region at any slot; the
    cut hands over loop state that the paths rejected here do not carry."""
    graphs = cfg.cuda_graph_config
    for flag, value, requirement in (
        (
            "--tensor-parallel-size",
            None if cfg.tp_size == 1 else cfg.tp_size,
            "use one GPU per stage, or --pp-stage-tp-sizes for wider stages",
        ),
        (
            "--speculative-algorithm",
            cfg.speculative_algorithm,
            "a verify forward's loop state is not handed between stages",
        ),
        (
            "--cuda-graph-backend-decode",
            None
            if graphs.decode.backend == Backend.DISABLED
            else graphs.decode.backend,
            "a captured graph has no input buffers for the loop hand-off",
        ),
        (
            "--cuda-graph-backend-prefill",
            None
            if graphs.prefill.backend == Backend.DISABLED
            else graphs.prefill.backend,
            "a captured graph has no input buffers for the loop hand-off",
        ),
        (
            "--disaggregation-mode",
            "decode" if cfg.disaggregation_mode == "decode" else None,
            "a decode stage would receive no KV for its copies of an earlier "
            "stage's layers",
        ),
        (
            "--disaggregation-transfer-backend",
            None
            if cfg.disaggregation_mode == "null"
            or cfg.disaggregation_transfer_backend in ("mooncake", "fake")
            else cfg.disaggregation_transfer_backend,
            "only the Mooncake sender takes a stage with no full-length KV",
        ),
        (
            "--disable-hybrid-swa-memory",
            cfg.disable_hybrid_swa_memory,
            "only the hybrid pool holds the cycle-0 KV of another stage",
        ),
        (
            "--enable-unified-memory",
            cfg.enable_unified_memory,
            "the hand-off addresses the static pool's token slots",
        ),
        (
            "--enable-hierarchical-cache",
            cfg.enable_hierarchical_cache or cfg.enable_lmcache,
            "host load-back counts only the layers a stage runs",
        ),
        (
            "--enable-unified-cache-external-linker",
            cfg.enable_unified_cache_external_linker,
            "a load covers only the layers a stage runs, not its copies of an "
            "earlier stage's layers",
        ),
        (
            "--enable-hisparse",
            cfg.enable_hisparse,
            "a HiSparse buffer row is addressed through its own translation",
        ),
        (
            "--enable-dynamic-chunking",
            cfg.enable_dynamic_chunking,
            "its profiling forwards carry no loop state",
        ),
        (
            "SGLANG_PP_PARALLEL_DEEPGEMM_WARMUP",
            envs.SGLANG_PP_PARALLEL_DEEPGEMM_WARMUP.get(),
            "its warm-up forwards carry no loop state",
        ),
    ):
        if value:
            reject(flag, value, f"with --pipeline-parallel-size > 1: {requirement}")


def _validate_fp4_kv(cfg, text_config, reject) -> None:
    if (
        attention_backends_of(cfg) != ("dsa", "dsa")
        or cfg.dsa_prefill_backend != "flashmla_sparse"
        or cfg.dsa_decode_backend != "flashmla_sparse"
        or cfg.speculative_draft_attention_backend not in (None, "dsa")
    ):
        reject(
            "--kv-cache-dtype",
            cfg.kv_cache_dtype,
            "the packed FP4 rows require DSA with flashmla_sparse for both "
            "prefill and decode, including the draft worker",
        )
    if cfg.speculative_draft_kv_cache_dtype == "fp8_e5m2":
        reject(
            "--speculative-draft-kv-cache-dtype",
            cfg.speculative_draft_kv_cache_dtype,
            "flashmla_sparse has no E5M2 KV reader",
        )
    if (text_config.kv_lora_rank, text_config.qk_rope_head_dim) != (512, 64):
        reject(
            "--kv-cache-dtype",
            cfg.kv_cache_dtype,
            "the packed FP4 kernels require a 512-wide latent and 64-wide BF16 RoPE",
        )
    if cfg.enable_hierarchical_cache or cfg.enable_lmcache:
        reject(
            "--kv-cache-dtype",
            cfg.kv_cache_dtype,
            "the host KV pool does not preserve the packed DSA FP4 row layout",
        )
    _validate_packed_kv(cfg, reject)


def _validate_packed_kv(cfg, reject, *, allow_prefill_cp: bool = False) -> None:
    """The packed rows flashmla_sparse dequantizes are read on the
    static pool of one server; the paths that move or re-address rows are not
    wired to them."""
    for flag, value, requirement in (
        (
            "--enable-prefill-cp",
            cfg.enable_prefill_cp
            and not (allow_prefill_cp and cfg.cp_strategy == "interleave"),
            "a CP rank's ragged rows are not the batch's, which the "
            "dequantized banks index",
        ),
        (
            "--enable-unified-memory",
            cfg.enable_unified_memory,
            "the dequantized banks index the static pool's token ids",
        ),
        (
            "--enable-hisparse",
            cfg.enable_hisparse,
            "a HiSparse buffer row is addressed through its own translation",
        ),
        (
            "--disaggregation-mode",
            None if cfg.disaggregation_mode == "null" else cfg.disaggregation_mode,
            "KV transfer is not validated for these packed window rows",
        ),
    ):
        if value:
            reject(
                flag,
                value,
                f"with --kv-cache-dtype {cfg.kv_cache_dtype} on flashmla_sparse: {requirement}",
            )


def _validate_stage_cp_sizes(cfg, reject) -> None:
    """Query shards inside a pipeline stage divide its width and run the interleave CP prefill."""
    cp_sizes = cfg.pp_stage_cp_sizes
    if not cp_sizes:
        return
    widths = cfg.pp_stage_tp_sizes
    if len(cp_sizes) != len(widths) or any(
        c < 1 or w % c for c, w in zip(cp_sizes, widths)
    ):
        reject(
            "--pp-stage-cp-sizes",
            cp_sizes,
            "give one size per stage, each dividing that stage's --pp-stage-tp-sizes width",
        )
    if cp_sizes[0] != 1 or cp_sizes[-1] != 1:
        reject(
            "--pp-stage-cp-sizes",
            cp_sizes,
            "only the loop stage shards queries; the prelude and coda sizes must be 1",
        )
    if cfg.pp_stage_cp_min_tokens < 0:
        reject(
            "--pp-stage-cp-min-tokens",
            cfg.pp_stage_cp_min_tokens,
            "use a non-negative count",
        )
    if max(cp_sizes) > 1 and not (
        cfg.enable_prefill_cp and cfg.cp_strategy == "interleave"
    ):
        reject(
            "--pp-stage-cp-sizes",
            cp_sizes,
            "pass --enable-prefill-cp --cp-strategy interleave",
        )


def _validate_stage_ep_sizes(cfg, reject) -> None:
    """Expert groups inside a pipeline stage divide its width and run on the standard dispatcher or full-width A2A (megamoe, deepep)."""
    ep_sizes = cfg.pp_stage_ep_sizes
    if not ep_sizes:
        return
    widths = cfg.pp_stage_tp_sizes
    if len(ep_sizes) != len(widths) or any(
        e < 1 or w % e for e, w in zip(ep_sizes, widths)
    ):
        reject(
            "--pp-stage-ep-sizes",
            ep_sizes,
            "give one size per stage, each dividing that stage's --pp-stage-tp-sizes width",
        )
    if max(ep_sizes) > 1 and cfg.moe_a2a_backend not in ("none", "megamoe", "deepep"):
        reject(
            "--moe-a2a-backend",
            cfg.moe_a2a_backend,
            "stage expert groups run the standard dispatcher, megamoe or deepep",
        )
    if cfg.moe_a2a_backend in ("megamoe", "deepep") and any(
        e > 1 and e != w for e, w in zip(ep_sizes, widths)
    ):
        reject(
            "--pp-stage-ep-sizes",
            ep_sizes,
            f"with --moe-a2a-backend {cfg.moe_a2a_backend} a stage with experts "
            "sharded needs its expert group to span the whole stage width",
        )


def _validate_prefill_cp(cfg, reject) -> None:
    """Prefill CP runs a later cycle's two banks on each rank's interleaved
    query rows, over KV every rank stores whole."""
    if not cfg.enable_prefill_cp:
        if cfg.attn_cp_size > 1:
            reject(
                "--attn-cp-size",
                cfg.attn_cp_size,
                "context parallelism runs prefill only; pass --enable-prefill-cp "
                "--cp-strategy interleave",
            )
        return
    if cfg.cp_strategy != "interleave":
        reject(
            "--cp-strategy",
            cfg.cp_strategy,
            "DSA prefill CP runs the interleave strategy",
        )
    for flag, value in (
        ("--enable-dsa-cache-layer-split", cfg.enable_dsa_cache_layer_split),
        ("--enable-kv-cache-sharding", cfg.enable_kv_cache_sharding),
        ("--cp-kv-layout", cfg.cp_kv_layout),
    ):
        if value:
            reject(
                flag,
                value,
                "a later cycle reads both the cycle-0 slot's and its own KV "
                "layer on each CP rank, so every rank keeps every layer whole",
            )


def _validate_hybrid_swa(cfg, hf_config, reject) -> None:
    """The hybrid SWA layout runs on the static SWA pool, or on the unified
    arena with a sparse route that can address its entry layout; reject the
    deployments it is not validated with."""
    from sglang.srt.configs.glm_loop import glm_loop_window_slots

    if glm_loop_window_slots(hf_config) is None or cfg.disable_hybrid_swa_memory:
        return
    if cfg.enable_unified_memory and {
        cfg.dsa_prefill_backend,
        cfg.dsa_decode_backend,
    } != {"trtllm"}:
        # The arena keeps every layer of a token in one entry, so a layer's KV
        # rows are strided by the entry. trtllm-gen addresses the cache by row
        # from the base pointer, so the stride rides in the sparse index
        # (test/manual/kernels/attention/check_trtllm_sparse_mla_rows.py); the
        # other routes are neither measured nor wired for that layout.
        reject(
            "--dsa-prefill-backend/--dsa-decode-backend",
            (cfg.dsa_prefill_backend, cfg.dsa_decode_backend),
            "--enable-unified-memory strides a layer's KV rows by the whole "
            "token entry; only trtllm is measured to address that layout. "
            "Pass it for both, or drop --enable-unified-memory",
        )
