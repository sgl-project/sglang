import logging
import math
import sys
import time
from contextlib import ExitStack, contextmanager, nullcontext
from unittest.mock import patch

import torch
from msgspec.structs import replace
from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager import ConfigManager, Envs, StateManager
from sglang_simulator.simulation.sglang.forward_timing import (
    SIM_PP_TIMING_KEY,
    AttentionDPTimingCoordinator,
    ForwardTiming,
    ForwardTimingCoordinator,
    compute_pipelined_step_timing,
    offline_time,
)
from sglang_simulator.simulation.sglang.meta_layout import (
    MetaFactories,
    build_meta_model,
    storage_bytes,
)
from sglang_simulator.simulation.sglang.parallel import model_parallel_layout
from sglang_simulator.simulation.sglang.utils import (
    resolve_model_info,
    resolve_scheduler_config,
)
from sglang_simulator.simulation.types import SimulationMode
from sglang_simulator.time_predictor.base import ScheduleBatch, ScheduleRequest


def _local_batch(batch, num_proposed_drafts) -> ScheduleBatch:
    if batch.forward_mode.is_extend():
        lengths, prefixes = batch.extend_seq_lens_cpu, batch.extend_prefix_lens_cpu
        if lengths is None or prefixes is None:
            lengths, prefixes = (
                batch.extend_seq_lens.cpu(),
                batch.extend_prefix_lens.cpu(),
            )
        reqs = [
            ScheduleRequest(int(n), int(prefix))
            for n, prefix in zip(lengths, prefixes, strict=True)
        ]
    elif batch.forward_mode.is_decode():
        lengths = batch.seq_lens_cpu
        if lengths is None:
            lengths = batch.seq_lens.cpu()
        reqs = [ScheduleRequest(1 + num_proposed_drafts, int(n) - 1) for n in lengths]
    else:
        reqs = []
    return ScheduleBatch(
        reqs,
        prefill=batch.forward_mode.is_extend(),
        prefill_count=getattr(batch, "simulation_prefill_count", None),
    )


class _MockModelLoader:
    """Minimal loader state for upstream resident-weight accounting."""

    preloaded_weights_bytes = 0


def _make_mock_model_loader(model_runner_type):
    if hasattr(model_runner_type, "preloaded_weights_bytes"):
        return _MockModelLoader()
    return None


def _dspark_draft_swa_layers(server_args, model_config) -> int:
    if getattr(server_args, "_simulator_spec_algorithm", None) != "DSPARK":
        return 0
    if not getattr(server_args, "_simulator_verify_width", None):
        return 0
    hf_cfg = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    return len(getattr(hf_cfg, "dspark_target_layer_ids", ()) or ())


def _attach_dspark_draft_swa_layers(pool, draft_layers: int) -> None:
    if pool is None or draft_layers <= 0:
        return
    setattr(pool, "_sim_dspark_draft_swa_layers", draft_layers)
    swa_pool = getattr(pool, "swa_kv_pool", None)
    if swa_pool is not None:
        setattr(swa_pool, "_sim_dspark_draft_swa_layers", draft_layers)


@contextmanager
def _dsv4_target_kv_layout_scope(server_args):
    """Preserve deployment DeepSeek-V4.1 KV layout during pool sizing and creation.

    CPU compatibility neutralizes CUDA-only ``dsv4_attn_backend`` values
    (``flashmla_mega`` / ``trtllm``) to ``flashmla`` for worker startup, but
    memory-pool sizing, meta-buffer allocation, and HiCache transfer accounting
    must still use the target deployment's KV page layout.
    """
    from sglang_simulator.compat import capture_target_execution_config

    target_backend = capture_target_execution_config(server_args).dsv4_attn_backend
    if target_backend not in ("flashmla_mega", "trtllm"):
        yield
        return

    with ExitStack() as stack:
        if target_backend == "flashmla_mega":
            from sglang.srt.environ import envs
            from sglang.srt.mem_cache import deepseek_v4_memory_pool
            from sglang.srt.mem_cache.deepseek_v4_memory_pool import KVLayout

            def _select_target_dsv4_kv_layout():
                mode = envs.SGLANG_DSV4_KV_LAYOUT.get().lower()
                option = envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT.get().lower()
                if mode != "v41_new":
                    mode = "v41"
                return (KVLayout.V41_NEW if mode == "v41_new" else KVLayout.V41), option

            stack.enter_context(
                patch.object(
                    deepseek_v4_memory_pool,
                    "select_dsv4_kv_layout",
                    _select_target_dsv4_kv_layout,
                )
            )
            for mod_name in (
                "sglang.srt.mem_cache.kv_cache_configurator.configurator",
                "sglang.srt.mem_cache.kv_cache_configurator",
            ):
                mod = sys.modules.get(mod_name)
                if mod is not None and hasattr(mod, "select_dsv4_kv_layout"):
                    stack.enter_context(
                        patch.object(
                            mod,
                            "select_dsv4_kv_layout",
                            _select_target_dsv4_kv_layout,
                        )
                    )
            yield
            return

        # trtllm uses uniform FP8 pages (no V4.1 page pad). Temporarily restore
        # the backend in runtime context so pool_sizing and DeepSeekV4TokenToKVPool
        # select the exact uniform-FP8 path.
        from sglang.srt.runtime_context import get_context, get_exec

        ctx = get_context()
        prev_backend = getattr(get_exec().kernel, "dsv4_attn_backend", "flashmla")
        ctx.override("sim_dsv4_kv_layout", dsv4_attn_backend="trtllm")
        try:
            yield
        finally:
            ctx.override("sim_dsv4_kv_layout_restore", dsv4_attn_backend=prev_backend)


@contextmanager
def _dspark_swa_sizing_scope(server_args, model_config):
    """Preserve DSPARK verify width during SWA pool sizing."""
    if getattr(server_args, "_simulator_spec_algorithm", None) != "DSPARK":
        yield
        return
    width = getattr(server_args, "_simulator_verify_width", None)
    if not width:
        yield
        return

    import importlib

    from sglang.srt.runtime_context import get_context

    pool_configurator = None
    for mod_name in (
        "sglang.srt.mem_cache.kv_cache_configurator.pool_sizing",
        "sglang.srt.model_executor.pool_configurator",
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "compute_swa_request_cap"):
            pool_configurator = mod
            break
    if pool_configurator is None:
        yield
        return

    original_cap = pool_configurator.compute_swa_request_cap

    def dspark_swa_request_cap(*cap_args, **cap_kwargs):
        ctx = get_context()
        ctx.override(
            "sim_dspark_swa_cap",
            speculative_algorithm="DSPARK",
            speculative_num_draft_tokens=width,
        )
        try:
            return original_cap(*cap_args, **cap_kwargs)
        finally:
            ctx.override(
                "sim_dspark_swa_cap_restore",
                speculative_algorithm=None,
                speculative_num_draft_tokens=None,
            )

    with patch.object(
        pool_configurator, "compute_swa_request_cap", dspark_swa_request_cap
    ):
        yield


@contextmanager
def _cpu_meta_quant_compat(device):
    """Allow Blackwell NVFP4/MXFP4 meta-weight construction on a CPU simulator host."""
    if str(device) != "cpu":
        yield
        return

    with ExitStack() as stack:
        try:
            from sglang.srt.runtime_context import get_platform, override_platform
        except ImportError:
            pass
        else:
            platform = get_platform()
            overrides = {
                attr: True
                for attr in ("is_blackwell", "is_sm100")
                if hasattr(platform, attr) and not getattr(platform, attr)
            }
            if overrides:
                stack.enter_context(override_platform(**overrides))

        try:
            from sglang.srt.layers.linear import LinearBase
            from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
            from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        except ImportError:
            pass
        else:
            orig_get_quant_method = Mxfp4Config.get_quant_method

            def _compat_mxfp4_get_quant_method(self, layer, prefix):
                try:
                    return orig_get_quant_method(self, layer, prefix)
                except NotImplementedError:
                    if isinstance(layer, LinearBase):
                        return UnquantizedLinearMethod()
                    return None

            stack.enter_context(
                patch.object(
                    Mxfp4Config, "get_quant_method", _compat_mxfp4_get_quant_method
                )
            )

        yield


class C_ForwardBatchHook(BaseHook):
    HOOK_CLASS_NAME = "ForwardBatch"
    HOOK_MODULE_NAME = "sglang.srt.model_executor.forward_batch_info"

    @classmethod
    def hook(cls, target):
        init_new = target.init_new.__func__

        @classmethod
        def from_schedule_batch(cls, batch, *args, **kwargs):
            result = init_new(cls, batch, *args, **kwargs)
            if hasattr(batch, "num_prefill_rows"):
                count = batch.num_prefill_rows()
            elif batch.forward_mode.is_mixed():
                count = result.batch_size - len(batch.mix_running_indices_cpu)
            elif (
                batch.forward_mode.is_extend_without_speculative()
                and getattr(batch, "decoding_reqs", None) is None
            ):
                count = result.batch_size
            else:
                count = 0
            result.simulation_prefill_count = count
            return result

        target.init_new = from_schedule_batch


class C_ModelRunnerHook(BaseHook):
    HOOK_CLASS_NAME = "ModelRunner"
    HOOK_MODULE_NAME = "sglang.srt.model_executor.model_runner"

    @classmethod
    def hook(cls, target):
        def override_load_model(self):
            from sglang.srt.model_executor.model_runner import (
                resolve_sliding_window_size,
            )
            from sglang.srt.runtime_context import get_parallel

            with (
                getattr(self, "model_context", nullcontext)(),
                model_parallel_layout(self.server_args),
                _deployment_dcp(self.server_args),
                _cpu_meta_quant_compat(self.device),
            ):
                self.model = build_meta_model(self.model_config, self.device)
            self.dtype = self.model_config.dtype
            self.sliding_window_size = resolve_sliding_window_size(
                self.model, self.model_config
            )
            self.prefill_aware_swa = getattr(
                self.model, "is_prefill_aware_swa", lambda: False
            )()
            self.weight_load_mem_usage = storage_bytes(self.model) / (1 << 30)
            logging.getLogger(__name__).info(
                "Estimated rank-local resident weights and buffers: %.2f GiB",
                self.weight_load_mem_usage,
            )
            self.load_config = None
            self.loader = _make_mock_model_loader(type(self))

            model = resolve_model_info(self.model_config)
            ConfigManager.set_model_info(model)
            scheduler_config = resolve_scheduler_config(
                self.server_args, self.model_config
            )
            ConfigManager.set_scheduler_config(scheduler_config)
            self.simulation_num_proposed_drafts = scheduler_config.num_proposed_drafts
            parallel = get_parallel()
            coordinator = (
                AttentionDPTimingCoordinator(parallel)
                if parallel.attn_dp_enabled
                else ForwardTimingCoordinator()
            )
            self.simulation_predictor = None
            if coordinator.is_root:
                self.simulation_predictor = ConfigManager.get_inference_time_predictor(
                    model,
                    ConfigManager.get_accelerator_info(),
                    scheduler_config,
                    disaggregation_mode=self.server_args.disaggregation_mode,
                )
            self.simulation_coordinator = coordinator
            self.simulation_ready_at = 0.0
            self.simulation_mode = SimulationMode(Envs.simulation_mode())
            self.simulation_ignore_cpu_overhead = ConfigManager.ignore_cpu_overhead()
            self.simulation_pp_rank = int(getattr(parallel, "pp_rank", 0))
            self.simulation_pp_size = int(getattr(parallel, "pp_size", 1))

        def wrapped_forward(
            self, forward_batch, *args, pp_proxy_tensors=None, **kwargs
        ):
            from sglang.srt.layers.logits_processor import LogitsProcessorOutput
            from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
            from sglang.srt.model_executor.model_runner import ModelRunnerOutput

            upstream_pp = (
                pp_proxy_tensors.tensors.get(SIM_PP_TIMING_KEY)
                if pp_proxy_tensors is not None
                else None
            )
            pp_rank = getattr(self, "simulation_pp_rank", 0)
            pp_size = getattr(self, "simulation_pp_size", 1)

            # A blocking prediction consumes part of this device deadline in real time.
            if self.simulation_mode == SimulationMode.BLOCKING:
                launch_time = time.time()
            start = time.perf_counter()
            local_batch = _local_batch(
                forward_batch, self.simulation_num_proposed_drafts
            )
            coordinator = self.simulation_coordinator
            load, load_layers, load_fenced = StateManager.pop_hicache_l2_load_timing()
            write_back_backup = StateManager.pop_hicache_l2_write_back_dur()
            batches = coordinator.gather_batches(local_batch)
            stage_duration, hop_comm, error = None, 0.0, None
            stage_metrics_local: dict = {}
            if coordinator.is_root:
                try:
                    if pp_size > 1:
                        stage_duration = float(
                            self.simulation_predictor.predict_stage_step(
                                batches, pp_rank=pp_rank, pp_size=pp_size
                            )
                        )
                    else:
                        stage_duration = float(
                            self.simulation_predictor.predict_step(batches)
                        )
                    if not math.isfinite(stage_duration) or stage_duration < 0:
                        raise ValueError(
                            f"Invalid step latency {stage_duration} for {batches}"
                        )
                    if (
                        pp_rank > 0
                        and upstream_pp is not None
                        and any(b.reqs for b in batches)
                    ):
                        # Decode-only hop costs apply only if every active
                        # attention replica is decoding, regardless of rank order.
                        comm_batch = batches[0]
                        if len(batches) > 1:
                            comm_batch = max(
                                (b for b in batches if b.reqs),
                                key=lambda b: (b.is_prefill(), b.num_context_tokens),
                            )
                        hop_comm = float(
                            self.simulation_predictor.predict_pp_comm_time(
                                comm_batch,
                                src_stage=pp_rank - 1,
                                dst_stage=pp_rank,
                                pp_size=pp_size,
                            )
                        )
                        if not math.isfinite(hop_comm) or hop_comm < 0:
                            raise ValueError(
                                f"Invalid PP comm latency {hop_comm} for {local_batch}"
                            )
                    if pp_size > 1:
                        stage_metrics_local = (
                            self.simulation_predictor.get_stage_metrics(pp_rank)
                        )
                except Exception as exc:
                    error = exc
            stage_duration = coordinator.share_duration(stage_duration, error)
            if pp_size > 1:
                hop_comm = coordinator.share_duration(hop_comm, None)
            cost = time.perf_counter() - start
            StateManager.record_prediction_time(cost)

            upstream_ready_at = (
                float(upstream_pp["ready_at"]) + hop_comm
                if pp_rank > 0 and upstream_pp is not None
                else 0.0
            )
            if self.simulation_mode == SimulationMode.BLOCKING:
                now = launch_time
                sync_deadlines_fn = coordinator.shared_step_deadlines
            else:
                now = offline_time(self.simulation_ignore_cpu_overhead)
                sync_deadlines_fn = None
            # Transfers for this batch can pipeline layer-by-layer with this
            # batch's forward and overlap with PP upstream activation waits.
            # When the H2D copy was fenced behind forward_stream (overlap
            # scheduling), H2D cannot start until the prior forward finishes.
            # Kernel-backend H2D runs on GPU SMs and shares SM/HBM cycles with
            # forward_stream, so layer-wise hiding does not remove its cost.
            load_start = max(now, self.simulation_ready_at) if load_fenced else now
            effective_load_layers = (
                1
                if load > 0 and self.server_args.hicache_io_backend == "kernel"
                else load_layers
            )
            self.simulation_ready_at, visible_load = compute_pipelined_step_timing(
                now=now,
                prev_ready_at=self.simulation_ready_at,
                upstream_ready_at=upstream_ready_at,
                stage_duration=stage_duration,
                load_duration=load,
                load_layers=effective_load_layers,
                load_start=load_start,
                backup_duration=write_back_backup,
                sync_deadlines_fn=sync_deadlines_fn,
            )

            stage_predictor_metrics: tuple[dict, ...] = ()
            if pp_size > 1:
                if pp_rank > 0 and upstream_pp is not None:
                    upstream_m = tuple(
                        dict(m) for m in upstream_pp.get("stage_predictor_metrics", ())
                    )
                    if upstream_m or stage_metrics_local:
                        stage_predictor_metrics = (
                            *upstream_m,
                            dict(stage_metrics_local),
                        )
                elif stage_metrics_local:
                    stage_predictor_metrics = (dict(stage_metrics_local),)

            if pp_rank > 0 and upstream_pp is not None:
                stage_durations = (
                    *(float(d) for d in upstream_pp.get("stage_durations", ())),
                    stage_duration,
                )
                comm_duration = float(upstream_pp.get("comm_duration", 0.0)) + hop_comm
                total_duration = sum(stage_durations) + comm_duration
                total_pred_cost = float(upstream_pp.get("prediction_cost", 0.0)) + (
                    cost if coordinator.is_root else 0.0
                )
                total_load = max(float(upstream_pp.get("load_duration", 0.0)), load)
                total_visible_load = (
                    float(upstream_pp.get("visible_load", 0.0)) + visible_load
                )
            else:
                stage_durations = (stage_duration,)
                comm_duration = 0.0
                total_duration = stage_duration
                total_pred_cost = cost if coordinator.is_root else 0.0
                total_load = load
                total_visible_load = visible_load

            timing = ForwardTiming(
                batch=local_batch,
                duration=total_duration,
                ready_at=self.simulation_ready_at,
                prediction_cost=total_pred_cost,
                ignore_cpu_overhead=self.simulation_ignore_cpu_overhead,
                mode=self.simulation_mode,
                load_duration=total_load,
                visible_load=total_visible_load,
                stage_durations=stage_durations,
                comm_duration=comm_duration,
                stage_predictor_metrics=stage_predictor_metrics,
            )

            pp_group = getattr(self, "pp_group", None)
            if pp_group is not None and not pp_group.is_last_rank:
                # Non-last PP stages pass only lightweight causal timing metadata
                # through native PPProxyTensors — zero hidden-state tensor payload.
                proxy = PPProxyTensors({SIM_PP_TIMING_KEY: timing.to_pp_payload()})
                proxy.simulation_timing = timing
                return ModelRunnerOutput(
                    logits_output=proxy,
                    can_run_graph=False,
                    expert_distribution_metrics=None,
                )

            output = LogitsProcessorOutput(
                next_token_logits=torch.empty(
                    size=(forward_batch.batch_size, 1),
                    device=self.device,
                )
            )
            output.simulation_timing = timing
            return ModelRunnerOutput(
                logits_output=output,
                can_run_graph=False,
                expert_distribution_metrics=None,
            )

        def wrapped_sample(self, *args, **kwargs):
            logits = args[0]
            return torch.ones(
                size=(logits.next_token_logits.shape[0],),
                device=self.device,
                dtype=torch.int64,
            )

        def wrapped_compute_logprobs_only(*args, **kwargs):
            return None

        def wrapped_init_attention_backends(self):
            try:
                from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
                    resolve_attention_backend_strs,
                )
            except ImportError:
                default_backend = self.server_args.attention_backend
                self.prefill_attention_backend_str = (
                    self.server_args.prefill_attention_backend or default_backend
                )
                self.decode_attention_backend_str = (
                    self.server_args.decode_attention_backend or default_backend
                )
            else:
                resolved = resolve_attention_backend_strs(model_runner=self)
                self.prefill_attention_backend_str = resolved.prefill
                self.decode_attention_backend_str = resolved.decode

            self.attn_backend = None

        def wrapped_init_cuda_graphs(self, capture_decode_cuda_graph=True):
            self.graph_mem_usage = 0
            self.cuda_graph_runner = None
            self.eager_runner = None
            self.prefill_cuda_graph_runner = None
            self.decode_cuda_graph_runner = None

        # Keep SGLang's native initialize() and alloc_memory_pool() lifecycle.
        # Only operations that require model weights or GPU kernels are mocked.
        target.load_model = override_load_model
        target.forward = wrapped_forward
        target.sample = wrapped_sample
        target.compute_logprobs_only = wrapped_compute_logprobs_only
        target.init_attention_backends = wrapped_init_attention_backends
        target.init_cuda_graphs = wrapped_init_cuda_graphs


def _deployment_dcp(server_args):
    """Expose the deployment width for sizing, without changing CPU allocation."""
    topology = getattr(server_args, "_simulator_parallel", None)
    if topology is None or topology.dcp_size == 1:
        return nullcontext()

    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    width = topology.dcp_size
    return parallel.override(
        attn_dcp_size=width,
        attn_dcp_rank=parallel.attn_tp_rank % width,
        dcp_size=width,
        dcp_enabled=True,
    )


class C_KVCacheConfiguratorHook(BaseHook):
    HOOK_CLASS_NAME = "KVCacheConfigurator"
    HOOK_MODULE_NAME = (
        r"^sglang\.srt\.mem_cache\.kv_cache_configurator(?:\.configurator)?$"
    )
    REGEX = True

    @classmethod
    def hook(cls, target):
        original_profile = target._profile_available_bytes
        original_from_budget = target.config_from_budget
        original_resolve = target._resolve_memory_pool_config
        original_sizes = target._derive_pool_sizes
        original_configure = target.configure
        original_build_kv = target._build_token_to_kv_pool
        supports_cpu_fp8_quant_method = hasattr(target, "_build_mha_quant_method")

        def wrapped_configure(self, *args, **kwargs):
            if not (
                supports_cpu_fp8_quant_method
                and getattr(self, "device", None) == "cpu"
                and getattr(self, "kv_cache_dtype", None) == torch.float8_e4m3fn
            ):
                return original_configure(self, *args, **kwargs)

            # Newer SGLang runtimes validate CPU FP8 KV-cache support and select
            # an AMX-only quant method. The simulator executes scheduler state on
            # CPU while modeling the target accelerator's FP8 cache. Suppress the
            # physical-CPU predicate only while native compact pools are built;
            # all other platform capabilities and the logical dtype stay intact.
            from sglang.srt.platforms import current_platform

            original_is_cpu = current_platform.is_cpu
            current_platform.is_cpu = lambda: False
            try:
                return original_configure(self, *args, **kwargs)
            finally:
                current_platform.is_cpu = original_is_cpu

        def override_profile_available_bytes(self, pre_model_load_memory):
            from sglang.srt.eplb.expert_location import (
                get_global_expert_location_metadata,
            )

            kv_cache_configurator = sys.modules[target.__module__]

            capacity = ConfigManager.get_platform_config().device.hbm_capacity_gb
            if capacity is None:
                from sglang.srt.runtime_context import get_schedule

                if get_schedule().max_total_tokens is None:
                    raise ValueError(
                        "Set accelerator.hbm_capacity_gb or --max-total-tokens to size the KV pool"
                    )
                return None
            # Native slack is a fraction of free memory *after* device and
            # distributed initialization. Its other input is free memory after
            # loading this rank's model. Use the same starting point for both.
            baseline = capacity - 1.4
            weight_gib = storage_bytes(self.model) / (1 << 30)

            # The MoE placement tables live in runtime resources outside the
            # module. Count the device maps once, excluding their host mirrors.
            metadata = get_global_expert_location_metadata()
            resident_gib = weight_gib
            if metadata is not None:
                maps = (
                    metadata.physical_to_logical_map,
                    metadata.logical_to_all_physical_map,
                    metadata.logical_to_all_physical_map_num_valid,
                    metadata.logical_to_rank_dispatch_physical_map,
                )
                resident_gib = storage_bytes(
                    self.model, (t for t in maps if t is not None)
                ) / (1 << 30)
            free = baseline - resident_gib
            with (
                patch.object(
                    kv_cache_configurator, "get_available_gpu_memory", return_value=free
                ),
                patch.object(
                    kv_cache_configurator,
                    "get_device_memory_capacity",
                    return_value=capacity * 1024,
                ),
            ):
                budget = original_profile(self, baseline)
            logging.getLogger(__name__).info(
                "KV memory profile (GiB): capacity=%.4f pre_model_free=%.4f "
                "resident_weights=%.4f post_model_free=%.4f kv_budget=%.4f expert_maps=%.4f",
                capacity,
                baseline,
                weight_gib,
                free,
                budget / (1 << 30),
                resident_gib - weight_gib,
            )
            return budget

        def config_from_budget(self, budget_bytes, *, cap_tokens=None):
            if budget_bytes is not None:
                return original_from_budget(self, budget_bytes, cap_tokens=cap_tokens)
            from sglang.srt.mem_cache.kv_cache_configurator import (
                create_memory_pool_configurator,
            )
            from sglang.srt.runtime_context import get_schedule

            # A deployment may only supply a measured token limit. Use the
            # native constrained-layout path without inventing an HBM capacity.
            limit = self._apply_token_constraints(get_schedule().max_total_tokens)
            if cap_tokens is not None:
                limit = min(limit, cap_tokens)
            with _dsv4_target_kv_layout_scope(self.server_args):
                return create_memory_pool_configurator(
                    self
                ).calculate_pool_sizes_from_max_tokens(limit, get_schedule().page_size)

        def resolve_memory_pool_config(self, pre_model_load_memory):
            # Request limits and finalization must use per-rank physical rows.
            with _deployment_dcp(self.server_args):
                return original_resolve(self, pre_model_load_memory)

        def derive_pool_sizes(self, *, config):
            # Only the CPU allocator needs logical tokens. Keep the reusable
            # budget in physical rows, including any full/SWA sub-pool limits.
            with _deployment_dcp(self.server_args) as deployment:
                sizes = original_sizes(self, config=config)
                if deployment is None:
                    return sizes
                logical = self.logical_token_capacity(
                    max_total_num_tokens=sizes.max_total_num_tokens
                )
                return replace(sizes, max_total_num_tokens=logical)

        def wrapped_build_kv(self, *args, **kwargs):
            with (
                _dsv4_target_kv_layout_scope(self.server_args),
                MetaFactories(payload_only=True),
            ):
                pool = original_build_kv(self, *args, **kwargs)
            draft_layers = _dspark_draft_swa_layers(
                self.server_args, getattr(self, "model_config", None)
            )
            _attach_dspark_draft_swa_layers(pool, draft_layers)
            return pool

        def configure(self, *args, **kwargs):
            with (
                model_parallel_layout(self.server_args),
                _dsv4_target_kv_layout_scope(self.server_args),
                _dspark_swa_sizing_scope(
                    self.server_args, getattr(self, "model_config", None)
                ),
            ):
                return wrapped_configure(self, *args, **kwargs)

        target.config_from_budget = config_from_budget
        target._resolve_memory_pool_config = resolve_memory_pool_config
        target._derive_pool_sizes = derive_pool_sizes
        target.configure = configure
        target._profile_available_bytes = override_profile_available_bytes
        target._build_token_to_kv_pool = wrapped_build_kv


class C_MambaPoolHook(BaseHook):
    HOOK_CLASS_NAME = "MambaPool"
    HOOK_MODULE_NAME = "sglang.srt.mem_cache.memory_pool"

    @classmethod
    def hook(cls, target):
        original_init = target.__init__

        def init(self, *args, **kwargs):
            # Slot allocation and request-to-state mappings live outside this
            # pool. Its conv, temporal and checkpoint tensors are payload.
            with MetaFactories(payload_only=True):
                original_init(self, *args, **kwargs)

        target.__init__ = init


class C_PLEStatePoolHook(C_MambaPoolHook):
    # HiCache transfers these buffers together with the Mamba checkpoint.
    HOOK_MODULE_NAME = r"^sglang\.srt\.mem_cache\.ple_state_pool$"
    HOOK_CLASS_NAME = r"^(ShortConvPool|NGramPool)$"
    REGEX = True
    REQUIRED = False
