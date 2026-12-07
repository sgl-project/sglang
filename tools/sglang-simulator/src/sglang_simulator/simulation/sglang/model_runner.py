import logging
from contextlib import nullcontext
from unittest.mock import patch

import torch

from sglang_simulator.hook import BaseHook
from sglang_simulator.simulation.manager import ConfigManager, Envs
from sglang_simulator.simulation.sglang.forward_timing import ForwardClock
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


class _MockModelLoader:
    """Minimal loader state for upstream resident-weight accounting."""

    preloaded_weights_bytes = 0


def _make_mock_model_loader(model_runner_type):
    if hasattr(model_runner_type, "preloaded_weights_bytes"):
        return _MockModelLoader()
    return None


# DSV4 aligns each compressed sub-pool page to this many bytes.
DSV4_PAGE_ALIGNMENT = 576


def _dsv4_kv_bytes_per_token(pool) -> float | None:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    if not isinstance(pool, DeepSeekV4TokenToKVPool):
        return None
    c4, c128, indexer = pool.c4_kv_pool, pool.c128_kv_pool, pool.c4_indexer_kv_pool
    if c4 is None or c128 is None or indexer is None:
        return None

    def padded_page_bytes(sub):
        raw = sub.page_size * sub.get_bytes_per_token()
        aligned = -(-raw // DSV4_PAGE_ALIGNMENT) * DSV4_PAGE_ALIGNMENT
        return aligned * sub.layer_num

    bytes_per_page = (
        padded_page_bytes(c4)
        + padded_page_bytes(c128)
        + indexer.page_size * indexer.get_bytes_per_token() * indexer.layer_num
    )
    return bytes_per_page / pool.page_size


def record_kv_cache_geometry(pool, runtime_pp_size) -> None:
    """Record DSV4's page-padded KV size for one simulated pipeline stage."""
    composite = _dsv4_kv_bytes_per_token(pool)
    if composite is None:
        return
    # Native PP already allocates just this stage's layers. Legacy predictor
    # configs can model PP while the runtime allocates all layers on one rank.
    measured = composite
    if runtime_pp_size == 1:
        measured /= ConfigManager.get_scheduler_config().pp_size
    ConfigManager.set_measured_kv_cache_bytes_per_token(measured)
    logging.getLogger(__name__).info(
        "DSV4 KV cache: %.2f bytes/token per rank from pool.", measured
    )


class C_ModelRunnerHook(BaseHook):
    HOOK_CLASS_NAME = "ModelRunner"
    HOOK_MODULE_NAME = "sglang.srt.model_executor.model_runner"

    @classmethod
    def hook(cls, target):
        def override_load_model(self):
            from sglang.srt.model_executor.model_runner import (
                resolve_sliding_window_size,
            )

            with (
                model_parallel_layout(self.server_args),
                getattr(self, "model_context", nullcontext)(),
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
            ConfigManager.set_scheduler_config(
                resolve_scheduler_config(self.server_args, self.model_config)
            )
            predictor = ConfigManager.get_inference_time_predictor(
                model,
                ConfigManager.get_accelerator_info(),
                ConfigManager.get_scheduler_config(),
                disaggregation_mode=self.server_args.disaggregation_mode,
            )
            self.simulation_clock = ForwardClock(
                predictor,
                SimulationMode(Envs.simulation_mode()),
                ignore_cpu_overhead=ConfigManager.ignore_cpu_overhead(),
            )

        def wrapped_forward(self, forward_batch, *args, **kwargs):
            batch = forward_batch
            from sglang.srt.layers.logits_processor import LogitsProcessorOutput
            from sglang.srt.model_executor.model_runner import ModelRunnerOutput

            output = LogitsProcessorOutput(
                next_token_logits=torch.empty(
                    size=(batch.batch_size, self.model_config.vocab_size),
                    device=self.device,
                )
            )
            output.simulation_timing = self.simulation_clock.launch(batch)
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


class C_KVCacheConfiguratorHook(BaseHook):
    HOOK_CLASS_NAME = "KVCacheConfigurator"
    HOOK_MODULE_NAME = "sglang.srt.mem_cache.kv_cache_configurator"

    @classmethod
    def hook(cls, target):
        original_profile = target._profile_available_bytes
        original_from_budget = target.config_from_budget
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
            from sglang.srt.mem_cache.kv_cache_configurator import current_platform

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
            from sglang.srt.mem_cache import kv_cache_configurator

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
            from sglang.srt.model_executor.pool_configurator import (
                create_memory_pool_configurator,
            )
            from sglang.srt.runtime_context import get_schedule

            # A deployment may only supply a measured token limit. Use the
            # native constrained-layout path without inventing an HBM capacity.
            limit = self._apply_token_constraints(get_schedule().max_total_tokens)
            if cap_tokens is not None:
                limit = min(limit, cap_tokens)
            return create_memory_pool_configurator(
                self
            ).calculate_pool_sizes_from_max_tokens(limit, get_schedule().page_size)

        def wrapped_build_kv(self, *args, **kwargs):
            with MetaFactories(payload_only=True):
                return original_build_kv(self, *args, **kwargs)

        def configure(self, *args, **kwargs):
            with model_parallel_layout(self.server_args):
                return wrapped_configure(self, *args, **kwargs)

        target.config_from_budget = config_from_budget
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
