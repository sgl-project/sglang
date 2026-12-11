"""MLX model runner for Apple Silicon.

Slot allocation and radix-trie prefix matching are handled by the
scheduler (``TokenToKVPoolAllocator`` / ``RadixCache``).  This runner
reads cached attention KV from ``MlxAttentionKVPool``, restores any
native auxiliary layer state, runs the forward pass, and writes the new
cache state back.  Each request keeps model-shaped cache entries:
full-attention layers use ``ContiguousAttentionKVCache``, sliding-window
layers use a fixed-size ``WindowedAttentionKVCache`` on both KV paths,
and auxiliary layers use native ``mlx-lm`` cache objects.

The shared pool stores full-attention layers only, so no cross-request
SWA prefix KV exists: a radix prefix hit on a sliding-window model
recomputes the whole prefix (a trailing-band rebuild is inexact because
window receptive fields chain backwards through layers).  The
scheduler's slot bookkeeping is untouched.

The module also exposes a lazy-eval (`*_start` / `*_finalize`) surface
used by the MLX overlap scheduler to pipeline CPU bookkeeping with
GPU execution.  The lazy API is a thin split of the synchronous API:
``*_start`` builds the compute graph without materialising outputs,
``*_finalize`` blocks on the lazy token(s) and commits per-request
state.
"""

import logging
import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np
import psutil
from mlx.utils import tree_flatten
from mlx_lm import load as mlx_lm_load
from mlx_lm.utils import quantize_model as mlx_lm_quantize_model

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlx.aot import (
    MLX_AOT_KERNEL_REGISTRY,
    MlxAOTKernelSet,
)
from sglang.srt.hardware_backend.mlx.kv_cache import (
    AttentionOffsetCache,
    BatchedDecodeContext,
    ContiguousAttentionKVCache,
    MlxAttentionKVPool,
    MLXAttentionWrapper,
    MlxModelCacheLayout,
    PoolBackedAttentionKVCache,
    WindowedAttentionKVCache,
    clear_context,
    find_attention_layers,
    get_head_dim,
    get_layer_window_sizes,
    get_num_kv_heads,
    patch_model_attention,
    set_context,
    uses_sliding_window_attention,
)
from sglang.srt.hardware_backend.mlx.remote_code_gate import (
    ensure_remote_code_allowed,
    resolve_model_directory,
)
from sglang.srt.hardware_backend.mlx.sampling import (
    GREEDY_PARAMS,
    MlxLazyLogprobs,
    MlxLogprobSpec,
    MlxSamplingParams,
    MlxStepLogprobs,
    all_greedy,
    compute_logprobs,
    lazy_logprob_arrays,
    sample_tokens,
    sanitize_logits,
    scale_by_temperature,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.runtime_context import (
    mamba_cache_chunk_size,
)

logger = logging.getLogger(__name__)


@dataclass
class MlxPendingPrefill:
    """Lazy prefill state, finalised after ``mx.eval``/``async_eval``.

    ``cache`` is the per-layer cache list that will
    become ``_req_caches[req_id]`` once the request is committed.  It
    may have been converted from transient pool-backed attention caches
    already, so its ``state`` arrays are safe to hand to ``async_eval``.
    """

    lazy_token: mx.array
    cache: list[Any]
    req_id: str
    full_token_ids: list[int]
    req_pool_idx: int
    synced_offset: int
    lazy_logprobs: MlxLazyLogprobs | None = None
    req_kv: Any | None = None
    owned_len: int = 0
    _pending_pool_arrays: tuple[mx.array, ...] = ()


@dataclass
class MlxPendingExtend:
    """Lazy chunked-prefill-continuation state for an existing request.

    Mirrors :meth:`MlxModelRunner.extend` split into launch/finalize
    halves.  ``cache`` is the request's existing per-layer cache (not a
    fresh one) so the graph writes extend onto the already-materialised
    prefix.
    """

    lazy_token: mx.array
    cache: list[Any]
    req_id: str
    new_token_ids: list[int]
    new_synced_offset: int
    lazy_logprobs: MlxLazyLogprobs | None = None
    new_owned_len: int | None = None
    _pending_pool_arrays: tuple[mx.array, ...] = ()


@dataclass
class MlxPendingDecode:
    """Lazy decode state, finalised after ``mx.eval``/``async_eval``.

    ``caches`` is a per-request list of per-layer cache
    references (``caches[req_idx][layer_idx]``).  These are the same
    objects the attention wrapper writes into during the forward pass,
    so :meth:`decode_batch_start_chained` can launch the next step on
    top of the same caches without materialising this step first.
    """

    lazy_tokens: mx.array
    req_ids: list[str]
    caches: list[list[Any]]
    lazy_logprobs: MlxLazyLogprobs | None = None
    # Carried so a chained step recomputes the same logprob request.
    logprob_spec: MlxLogprobSpec | None = None
    # Carried so chained steps keep applying static logit_bias rows.
    # Never holds a grammar mask on the chained path: grammar batches are
    # not chain_safe, so their pendings never become a chain root.
    edit_rows: mx.array | None = None


_MLX_QUANTIZATION_PRESETS: dict[str, tuple[int, int]] = {
    # name -> (bits, group_size). group_size=64 matches the mlx-community convention.
    "mlx_q4": (4, 64),
    "mlx_q8": (8, 64),
}
_MLX_KV_QUANTIZATION_PRESETS: dict[str, tuple[int, int]] = {
    "mlx_q8": (8, 64),
    "mlx_q4": (4, 64),
}
_MLX_KV_FLOAT_DTYPES = {mx.float16, mx.bfloat16, mx.float32}


class MlxModelRunner:
    """MLX model runner with radix-cache prefix sharing."""

    # Class defaults cover unit tests that build runners via object.__new__
    # without running __init__/_load_model, which set the real values.
    # ``_trunk`` is the headless trunk, resolved in _load_model.
    _trunk = None
    _enable_sampling = False
    _sanitize_nan = False
    _deterministic_seeding = False
    _kv_cache_dtype = "auto"
    _kv_quant_bits: int | None = None
    _kv_quant_group_size: int = 64

    def __init__(
        self,
        model_path: str,
        trust_remote_code: bool = False,
        disable_radix_cache: bool = False,
        pool_size: int | None = None,
        mem_fraction_static: float = 0.8,
        quantization: str | None = None,
        kv_cache_dtype: str = "auto",
        revision: str | None = None,
        enable_sampling: bool = False,
        sampling_rng_seed: int = 0,
        deterministic_seeding: bool = False,
    ):
        self.model_path = model_path
        self.trust_remote_code = trust_remote_code
        self.revision = revision
        self.model = None
        self.disable_radix_cache = disable_radix_cache
        self._mem_fraction_static = mem_fraction_static
        self._enable_sampling = enable_sampling
        # --enable-deterministic-inference parity: seed every row (the
        # sampling module's DEFAULT_SAMPLING_SEED when the request has no
        # sampling_seed), like the pytorch backend.
        self._deterministic_seeding = deterministic_seeding
        self._sanitize_nan = envs.SGLANG_SANITIZE_NAN_LOGITS.get()
        # RNG state for unseeded sampled rows; split at every sampling
        # graph build, so runs are reproducible given the same seed and
        # request schedule.
        self._rng_key: mx.array | None = (
            mx.random.key(sampling_rng_seed) if enable_sampling else None
        )
        # Counter used to trigger periodic mx.clear_cache() calls.
        self._decode_step_ct: int = 0
        self._clear_steps = envs.SGLANG_MLX_CLEAR_CACHE_STEPS.get()
        # On-the-fly quantization preset (e.g. "mlx_q4"). None = no on-load quantization.
        # Pre-quantized HF repos load correctly regardless of this setting:
        # mlx_lm.load() detects the config and instantiates QuantizedLinear
        # modules directly.
        self._quantization: str | None = quantization
        self._kv_cache_dtype: str = kv_cache_dtype or "auto"
        if self._kv_cache_dtype == "auto":
            self._kv_quant_bits = None
            self._kv_quant_group_size = 64
        elif self._kv_cache_dtype in _MLX_KV_QUANTIZATION_PRESETS:
            self._kv_quant_bits, self._kv_quant_group_size = (
                _MLX_KV_QUANTIZATION_PRESETS[self._kv_cache_dtype]
            )
        else:
            raise ValueError(
                f"Unsupported MLX kv_cache_dtype: {self._kv_cache_dtype!r}. "
                f"Expected 'auto' or one of {sorted(_MLX_KV_QUANTIZATION_PRESETS)}."
            )

        # Optionally cap the buffer cache (recycled GPU buffers). MLX never
        # returns freed buffers to the OS, so without a cap the process
        # footprint ratchets up to the worst transient — which is model
        # load/quantization itself, so the cap must be in place before it.
        cache_limit_gb = envs.SGLANG_MLX_CACHE_LIMIT_GB.get()
        if cache_limit_gb is not None:
            if cache_limit_gb < 0:
                raise ValueError(
                    f"SGLANG_MLX_CACHE_LIMIT_GB must be >= 0, got {cache_limit_gb}"
                )
            mx.set_cache_limit(int(cache_limit_gb * (1024**3)))
            logger.info(f"MLX buffer cache limit set to {cache_limit_gb:.1f} GB")

        self._load_model()

        # Pin MLX allocations to prevent OS paging
        device_info = mx.device_info()
        max_wired = int(device_info.get("max_recommended_working_set_size", 0))
        if max_wired > 0:
            mx.set_wired_limit(max_wired)
            logger.info(f"Wired memory limit set to {max_wired / (1024**3):.1f} GB")

        patch_model_attention(self.model)

        layer_list, attn_attrs = find_attention_layers(self.model)
        self._cache_layout = MlxModelCacheLayout.from_attention_discovery(
            layer_list,
            attn_attrs,
            # Per-layer sliding windows (container convention, e.g. gpt-oss).
            layer_window_sizes=get_layer_window_sizes(self.model),
        )
        if self._cache_layout.num_attention_layers == 0:
            raise RuntimeError("MLX model has no supported attention layers")
        if self._kv_quant_bits is not None:
            self._validate_quantized_kv_model_caps()
        if self._cache_layout.has_auxiliary_state and not hasattr(
            self.model, "make_cache"
        ):
            raise RuntimeError(
                "MLX models with auxiliary cache state require model.make_cache()."
            )
        if (
            self._cache_layout.has_auxiliary_state
            and self._cache_layout.has_sliding_window_layers
        ):
            # Auxiliary-state restore assumes a prefix hit runs only the new
            # tokens; an SWA prefix hit recomputes the prefix on a fresh cache.
            raise NotImplementedError(
                "MLX runner does not support models with both auxiliary "
                "cache state and sliding-window attention layers."
            )
        if self._cache_layout.has_auxiliary_state:
            self._model_embed, self._model_norm, self._model_lm_head = (
                self._extract_model_components()
            )
        self._max_seq_len = 4096  # doubles on overflow

        self._req_caches: dict[str, list[Any]] = {}
        self._req_token_ids: dict[str, list[int]] = {}
        self._req_sampling: dict[str, MlxSamplingParams] = {}
        # Reusable cache lists, for models without auxiliary layer state.
        self._cache_pool: list[list[Any]] = []

        self._attention_kv_pool: MlxAttentionKVPool | None = None
        self._req_to_token_pool: ReqToTokenPool | None = None
        self._req_pool_idx: dict[str, int] = {}
        self._req_synced_offset: dict[str, int] = {}
        self._req_kv_info: dict[str, Any] = {}
        self._req_owned_len: dict[str, int] = {}

        self._pool_size = self._compute_pool_size(pool_size)
        self._aot_kernels = self._build_aot_kernels()

    @staticmethod
    def _extract_logits(model_output):
        """Extract logits from model output, handling both tuple and direct returns."""
        if isinstance(model_output, tuple):
            return model_output[0]
        return model_output

    def _new_cache_skeleton(self) -> list[Any]:
        """Create a model-shaped cache list before attention cache wiring."""
        if self._cache_layout.has_auxiliary_state:
            cache = self.model.make_cache()
            if len(cache) != self._cache_layout.num_layers:
                raise RuntimeError(
                    "model.make_cache() returned "
                    f"{len(cache)} entries for {self._cache_layout.num_layers} layers"
                )
        else:
            cache = [None] * self._cache_layout.num_layers
        return cache

    def _new_native_cache(self) -> list[Any]:
        """Create a model-shaped cache list with attention KV adapters."""
        cache = self._new_cache_skeleton()
        for layer_idx in self._cache_layout.attention_layer_indices:
            window = self._cache_layout.window_size(layer_idx)
            cache[layer_idx] = (
                WindowedAttentionKVCache(
                    window,
                    quant_bits=self._kv_quant_bits,
                    quant_group_size=self._kv_quant_group_size,
                )
                if window is not None
                else ContiguousAttentionKVCache(
                    max_seq_len=self._max_seq_len,
                    quant_bits=self._kv_quant_bits,
                    quant_group_size=self._kv_quant_group_size,
                )
            )
        return cache

    def _acquire_cache(self) -> list[Any]:
        """Get a reusable cache list from the pool, or create a new one."""
        if not self._cache_layout.has_auxiliary_state and self._cache_pool:
            cache = self._cache_pool.pop()
            for c in cache:
                c.reset()
            return cache
        return self._new_native_cache()

    def _release_cache(self, cache: list[Any]) -> None:
        """Reset and return a cache list to the pool for reuse."""
        if not self._cache_layout.has_auxiliary_state:
            for c in cache:
                c.reset()
            self._cache_pool.append(cache)

    def _first_attention_cache(self, cache: list[Any]) -> Any:
        return cache[self._cache_layout.first_attention_layer_index]

    def _get_auxiliary_state_pool_index(self, req_pool_idx: int) -> Any | None:
        if (
            not self._cache_layout.has_auxiliary_state
            or self._req_to_token_pool is None
            or not hasattr(self._req_to_token_pool, "get_auxiliary_state_indices")
        ):
            return None
        return self._req_to_token_pool.get_auxiliary_state_indices(req_pool_idx)

    def _get_auxiliary_state_pool(self) -> Any | None:
        return getattr(self._req_to_token_pool, "auxiliary_state_pool", None)

    def _restore_auxiliary_state(self, req_pool_idx: int, cache: list[Any]) -> bool:
        pool_index = self._get_auxiliary_state_pool_index(req_pool_idx)
        pool = self._get_auxiliary_state_pool()
        if pool_index is None or not hasattr(pool, "restore_cache"):
            return False
        return pool.restore_cache(
            pool_index,
            cache,
            self._cache_layout.auxiliary_layer_indices,
        )

    def _store_auxiliary_state(self, req_pool_idx: int, cache: list[Any]) -> None:
        pool_index = self._get_auxiliary_state_pool_index(req_pool_idx)
        pool = self._get_auxiliary_state_pool()
        if pool_index is None or not hasattr(pool, "store_cache"):
            return
        pool.store_cache(
            pool_index,
            cache,
            self._cache_layout.auxiliary_layer_indices,
        )

    def store_auxiliary_state_for_request(self, req_id: str) -> None:
        """Snapshot native auxiliary state before scheduler-owned radix insert."""
        req_pool_idx = self._req_pool_idx.get(req_id)
        cache = self._req_caches.get(req_id)
        if req_pool_idx is None or cache is None:
            return
        self._store_auxiliary_state(req_pool_idx, cache)

    def _select_auxiliary_state_track_len(
        self,
        *,
        prefix_len: int,
        new_token_count: int,
        full_len: int,
        req: Any | None,
    ) -> int | None:
        if (
            not self._cache_layout.has_auxiliary_state
            or req is None
            or new_token_count <= 0
        ):
            return None

        chunk_size = mamba_cache_chunk_size()
        track_len = prefix_len + (new_token_count // chunk_size) * chunk_size
        branching_len = req.mamba_branching_seqlen
        if (
            branching_len is not None
            and prefix_len < branching_len <= prefix_len + new_token_count
            and (branching_len - prefix_len) % chunk_size == 0
        ):
            track_len = branching_len

        if track_len <= prefix_len or track_len > full_len:
            return None
        return track_len

    def _store_tracked_auxiliary_state(
        self,
        req: Any | None,
        cache: list[Any],
        track_len: int | None,
    ) -> None:
        if (
            req is None
            or track_len is None
            or not self._cache_layout.has_auxiliary_state
        ):
            return
        pool = self._get_auxiliary_state_pool()
        if pool is None or not hasattr(pool, "store_cache"):
            return

        track_buffer = req.kv.mamba_ping_pong_track_buffer
        if track_buffer is None:
            track_buffer = pool.alloc(1)
            if track_buffer is None:
                logger.warning(
                    "MLX auxiliary-state track slot allocation failed; "
                    "falling back to leaf-only auxiliary-state radix caching."
                )
                return
            req.kv.mamba_ping_pong_track_buffer = track_buffer
            req.kv.mamba_ping_pong_empty = [False]
            req.kv.mamba_next_track_idx = 0
            req.kv.mamba_last_track_idx = 0

        pool.store_cache(
            track_buffer[0],
            cache,
            self._cache_layout.auxiliary_layer_indices,
        )
        req.kv.mamba_last_track_seqlen = track_len

    def _cache_with_pool_backed_attention(
        self, prefix_slot_ids: list[int], prefix_len: int
    ) -> list[Any]:
        """Build a prefill cache list gathering *prefix_len* pool tokens.

        Only reachable without sliding-window layers (SWA prefix hits
        recompute instead), so every attention layer here is pool-backed.
        """
        assert self._attention_kv_pool is not None
        slot_ids_mx = mx.array(prefix_slot_ids, dtype=mx.int32)
        cache = self._new_cache_skeleton()
        for layer_idx in self._cache_layout.attention_layer_indices:
            cache[layer_idx] = PoolBackedAttentionKVCache(
                self._attention_kv_pool,
                self._cache_layout.full_kv_pool_index(layer_idx),
                slot_ids_mx,
                prefix_len,
            )
        return cache

    def _materialize_pool_backed_attention(self, cache: list[Any]) -> list[Any]:
        contiguous_cache = self._acquire_cache()
        for layer_idx in self._cache_layout.attention_layer_indices:
            pbc = cache[layer_idx]
            if pbc._full_keys is not None:
                contiguous_cache[layer_idx].update_and_fetch(
                    pbc._full_keys, pbc._full_values
                )
        for layer_idx in self._cache_layout.auxiliary_layer_indices:
            contiguous_cache[layer_idx] = cache[layer_idx]
        return contiguous_cache

    @staticmethod
    def _cache_arrays(cache: Any) -> list[mx.array]:
        """Return every MLX array nested under ``cache.state`` or bound pool."""
        arrays: list[mx.array] = []

        def collect(value: Any) -> None:
            if isinstance(value, mx.array):
                arrays.append(value)
            elif value is None:
                return
            elif isinstance(value, (list, tuple)):
                for item in value:
                    collect(item)
            elif isinstance(value, dict):
                for item in value.values():
                    collect(item)

        collect(getattr(cache, "state", ()))
        if (
            isinstance(cache, ContiguousAttentionKVCache)
            and cache.keys is None
            and cache._pool_ref is not None
        ):
            pool, full_pool_idx = cache._pool_ref.pool, cache._pool_ref.full_pool_idx
            collect(pool.k_buffer[full_pool_idx])
            collect(pool.v_buffer[full_pool_idx])
            if getattr(pool, "is_quantized", False):
                collect(pool.k_scales[full_pool_idx])
                collect(pool.k_biases[full_pool_idx])
                collect(pool.v_scales[full_pool_idx])
                collect(pool.v_biases[full_pool_idx])
        return arrays

    @staticmethod
    def cache_state_arrays(caches: list[list[Any]]) -> list[mx.array]:
        """Flatten per-request cache lists (``caches[req][layer]``) to arrays.

        Pass ``[cache]`` for a single request.  Safe to hand to
        ``mx.eval`` / ``mx.async_eval``.
        """
        arrays: list[mx.array] = []
        seen: set[int] = set()
        for cache_list in caches:
            for cache in cache_list:
                for arr in MlxModelRunner._cache_arrays(cache):
                    arr_id = id(arr)
                    if arr_id not in seen:
                        seen.add(arr_id)
                        arrays.append(arr)
        return arrays

    def _load_model(self):
        """Load model using mlx_lm. If ``self._quantization`` requests a preset
        (e.g. ``mlx_q4``), quantize fp16 weights in-place via
        :func:`mlx_lm.utils.quantize_model` after load.
        """
        logger.info(f"Loading MLX model: {self.model_path}")
        start_time = time.time()

        # Resolve the checkpoint directory once and inspect that exact
        # directory before mlx-lm can execute any checkpoint-shipped
        # model_file; the same directory is then handed to mlx_lm_load
        # (identity resolution for local dirs), so the inspected and
        # executed snapshots cannot diverge.
        model_dir = resolve_model_directory(self.model_path, revision=self.revision)
        ensure_remote_code_allowed(model_dir, self.trust_remote_code)

        # We need the config dict to pass into quantize_model so it knows tied/embedding
        # layout. return_config=True is cheap and ignored when no quantization is requested.
        loaded = mlx_lm_load(
            str(model_dir),
            tokenizer_config={"trust_remote_code": self.trust_remote_code},
            return_config=True,
        )
        self.model, _tokenizer, config = loaded

        if self._quantization in _MLX_QUANTIZATION_PRESETS:
            bits, group_size = _MLX_QUANTIZATION_PRESETS[self._quantization]
            # Skip if the model was already loaded quantized (pre-quantized HF repo);
            # mlx_lm.load detects the config and instantiates QuantizedLinear directly,
            # so applying the preset on top would be redundant.
            if "quantization" in (config or {}):
                logger.info(
                    "MLX model is already quantized by the HF repo; "
                    f"ignoring --quantization={self._quantization}"
                )
            else:
                # Read weight-tensor totals from MLX array metadata (shape + dtype).
                # This is zero-cost — neither materializes the lazy fp16 weights nor
                # forces them to be peak-resident in memory at once (which on a 64 GB
                # Mac running a 32 B model would put us within a few GB of OOM).
                bytes_before = sum(
                    p.size * p.itemsize
                    for _, p in tree_flatten(self.model.parameters())
                )
                q_start = time.time()
                logger.info(
                    f"Quantizing MLX model on-the-fly: bits={bits} "
                    f"group_size={group_size} (preset={self._quantization})"
                )
                self.model, _new_config = mlx_lm_quantize_model(
                    self.model,
                    config or {},
                    group_size=group_size,
                    bits=bits,
                )
                bytes_after = sum(
                    p.size * p.itemsize
                    for _, p in tree_flatten(self.model.parameters())
                )
                q_time = time.time() - q_start
                pct_reduction = (1 - bytes_after / max(bytes_before, 1)) * 100
                logger.info(
                    f"Quantization complete in {q_time:.2f}s — "
                    f"weight bytes: {bytes_before / 1024**3:.2f} GB -> "
                    f"{bytes_after / 1024**3:.2f} GB ({pct_reduction:.1f}% reduction)"
                )

        # Force-evaluate weights so mx.get_active_memory() reflects
        # actual usage before attention KV pool sizing.
        mx.eval(self.model.parameters())

        load_time = time.time() - start_time
        logger.info(f"MLX model loaded in {load_time:.2f}s")

        # mlx-lm models expose the headless trunk as ``Model.model``; without
        # it, non-final chunked-prefill chunks cannot skip the logit head.
        trunk = getattr(self.model, "model", None)
        self._trunk = trunk if callable(trunk) else None
        if self._trunk is None:
            logger.info(
                "Model %s exposes no headless trunk (`.model`); non-final "
                "chunked-prefill chunks will compute full vocab logits.",
                type(self.model).__name__,
            )

        # Optional: Path B fusion — keep up_proj/gate_proj weights separate
        # (no matmul-kernel tile regression) but fuse the swiglu activation
        # into the gate matmul via a custom Metal kernel. Activated by
        # SGLANG_MLX_FUSE_SWIGLU=1. Mutually exclusive with FUSE_SWITCHGLU.
        # See: python/sglang/srt/hardware_backend/mlx/moe/fused_swiglu.py
        if envs.SGLANG_MLX_FUSE_SWIGLU.get():
            from sglang.srt.hardware_backend.mlx.moe.fused_swiglu import (
                patch_switch_glu_with_fused_swiglu,
            )

            n_patched = patch_switch_glu_with_fused_swiglu(self.model)
            logger.info(
                f"MLX SwiGLU activation fusion enabled: patched {n_patched} blocks"
            )

    def _attention_module_for_layer(self, layer_idx: int) -> Any:
        attn = getattr(
            self._cache_layout.layers[layer_idx],
            self._cache_layout.attention_attr(layer_idx),
        )
        if isinstance(attn, MLXAttentionWrapper):
            return attn._inner
        return attn

    def _validate_quantized_kv_model_caps(self) -> None:
        _, head_dim, _ = self._get_attn_config()
        if head_dim % self._kv_quant_group_size != 0:
            raise ValueError(
                f"--kv-cache-dtype {self._kv_cache_dtype} requires head_dim "
                f"divisible by {self._kv_quant_group_size}; got head_dim={head_dim}."
            )
        for layer_idx in self._cache_layout.attention_layer_indices:
            attn = self._attention_module_for_layer(layer_idx)
            if (
                getattr(attn, "sinks", None) is not None
                or getattr(attn, "attention_sink_bias", None) is not None
                or bool(getattr(attn, "has_sinks", False))
            ):
                raise ValueError(
                    f"--kv-cache-dtype {self._kv_cache_dtype} does not support "
                    f"models with attention sinks (layer {layer_idx})."
                )

    def _attention_kv_config_for_layer(
        self, layer_idx: int
    ) -> tuple[int, int, mx.Dtype]:
        layer = self._cache_layout.layers[layer_idx]
        sample_attn = self._attention_module_for_layer(layer_idx)
        unsized_window = self._cache_layout.window_size(layer_idx) is None
        if unsized_window and uses_sliding_window_attention(layer, sample_attn):
            raise NotImplementedError(
                f"Attention layer {layer_idx} declares sliding-window "
                "attention but the model exposes no per-layer window map "
                "(container `layer_types` plus a scalar window), so the MLX "
                "KV cache cannot bound its sliding-window KV."
            )
        n_kv_heads = get_num_kv_heads(sample_attn)
        if n_kv_heads is None:
            raise RuntimeError(
                f"Cannot determine n_kv_heads from attention module at layer {layer_idx}"
            )
        head_dim = get_head_dim(sample_attn)
        if head_dim is None:
            raise RuntimeError(
                f"Cannot determine head_dim from attention module at layer {layer_idx}"
            )
        dtype = mx.float16
        if hasattr(sample_attn, "k_proj") and hasattr(sample_attn.k_proj, "weight"):
            dtype = sample_attn.k_proj.weight.dtype
        if dtype not in _MLX_KV_FLOAT_DTYPES:
            # QuantizedLinear packs weights as integers, but the KV cache
            # stores dequantized projection outputs, which are produced in
            # the compute dtype carried by the quantization scales.  Storing
            # at that dtype instead of float32 halves pool bytes per slot
            # and keeps prefix-hit forwards in the same dtype as the no-hit
            # path (a float32 pool promoted every post-hit concat).
            scales = getattr(sample_attn.k_proj, "scales", None)
            if scales is not None and scales.dtype in _MLX_KV_FLOAT_DTYPES:
                dtype = scales.dtype
            else:
                dtype = mx.float32
        return n_kv_heads, head_dim, dtype

    def _get_attn_config(self) -> tuple[int, int, mx.Dtype]:
        """Return the uniform KV config shared by every attention layer.

        Sizes the shared pool and the AOT kernels; sliding-window layers
        must match the same shape because they share the decode kernels.
        """
        if self._cache_layout.num_attention_layers == 0:
            raise RuntimeError(
                "Cannot determine attention config: no attention module found"
            )
        first_layer_idx = self._cache_layout.first_attention_layer_index
        first_config = self._attention_kv_config_for_layer(first_layer_idx)
        for layer_idx in self._cache_layout.attention_layer_indices[1:]:
            config = self._attention_kv_config_for_layer(layer_idx)
            if config != first_config:
                raise NotImplementedError(
                    "MLX attention KV caching requires uniform softmax-attention "
                    "KV shape across layers. "
                    f"Layer {first_layer_idx} has {first_config}, "
                    f"but layer {layer_idx} has {config}. "
                    "Heterogeneous attention KV needs per-layer pools."
                )
        return first_config

    def _compute_pool_size(self, explicit_size: int | None) -> int:
        """Determine pool slot count (auto-size from available memory if needed)."""
        if explicit_size is not None:
            return explicit_size
        n_kv_heads, head_dim, dtype = self._get_attn_config()
        # Only full-attention layers occupy pool slots. All-SWA models have no
        # pool at all and fall back to the all-layer formula purely to keep the
        # scheduler's token budget finite.
        num_layers = (
            self._cache_layout.num_full_attention_layers
            or self._cache_layout.num_attention_layers
        )
        sys_available = psutil.virtual_memory().available
        mlx_limit = mx.device_info().get(
            "max_recommended_working_set_size",
            mx.device_info().get("memory_size", 0),
        )
        mlx_used = mx.get_active_memory()
        mlx_usable = int(mlx_limit * self._mem_fraction_static)
        kv_budget = min(
            max(mlx_usable - mlx_used, 0),
            int(sys_available * self._mem_fraction_static),
        )
        bytes_per_slot = (
            MlxAttentionKVPool.bytes_per_layer_slot(
                n_kv_heads,
                head_dim,
                dtype,
                quant_bits=self._kv_quant_bits,
                quant_group_size=self._kv_quant_group_size,
            )
            * num_layers
        )
        pool_size = max(kv_budget // bytes_per_slot, 256)
        logger.info(
            f"Auto-sized attention KV pool: "
            f"sys_available={sys_available / (1024**3):.2f} GB, "
            f"mlx_limit={mlx_limit / (1024**3):.1f} GB, "
            f"mlx_used={mlx_used / (1024**3):.2f} GB, "
            f"kv_budget={kv_budget / (1024**3):.2f} GB, "
            f"bytes_per_slot={bytes_per_slot}, pool_size={pool_size}"
        )
        return pool_size

    @property
    def pool_size(self) -> int:
        return self._pool_size

    def _build_aot_kernels(self) -> MlxAOTKernelSet:
        """Build model-level set of optional registered AOT kernels."""
        if self._cache_layout.num_attention_layers == 0:
            return MlxAOTKernelSet()
        from sglang.srt.hardware_backend.mlx.aot import (
            MlxAOTPagedDecodeKernel,
            MlxAOTRoPEKernel,
        )

        layer_idx = self._cache_layout.first_attention_layer_index
        sample_attn = getattr(
            self._cache_layout.layers[layer_idx],
            self._cache_layout.attention_attr(layer_idx),
        )
        n_kv_heads, head_dim, _ = self._get_attn_config()
        kernel_set = MLX_AOT_KERNEL_REGISTRY.build_kernel_set(
            sample_attn=sample_attn,
            n_kv_heads=int(n_kv_heads),
            head_dim=int(head_dim),
        )

        def _drop_selected(kernel_name: str) -> None:
            kernel_set.selected_kernel_names = tuple(
                name for name in kernel_set.selected_kernel_names if name != kernel_name
            )

        if self._kv_quant_bits is not None:
            # rope_pool_fused supports float pools only; always gate it off for quantized KV.
            if kernel_set.rope.enabled:
                kernel_set.rope = MlxAOTRoPEKernel()
                _drop_selected("metal_rope_pool_fused")
            if kernel_set.paged_decode_attn.enabled and not (
                kernel_set.paged_decode_attn.supports_quantized
                and self._kv_quant_bits in (4, 8)
                and self._kv_quant_group_size == 64
            ):
                logger.info(
                    "Quantized KV cache active (%s), but quantized Metal paged "
                    "decode kernels are unavailable; gating off paged decode AOT.",
                    self._kv_cache_dtype,
                )
                kernel_set.paged_decode_attn = MlxAOTPagedDecodeKernel()
                _drop_selected("metal_paged_decode_attn")

        if kernel_set.paged_decode_attn.enabled:
            from sglang.srt.hardware_backend.mlx.kv_cache.attention_contract import (
                get_num_heads,
            )

            expected_qo_heads = kernel_set.paged_decode_attn.num_qo_heads
            for full_layer_idx in self._cache_layout.full_attention_layer_indices:
                attn = self._attention_module_for_layer(full_layer_idx)
                if get_num_heads(attn) != expected_qo_heads:
                    logger.info(
                        "Heterogeneous num_qo_heads across full-attention layers; "
                        "disabling AOT Metal paged decode attention."
                    )
                    kernel_set.paged_decode_attn = MlxAOTPagedDecodeKernel()
                    _drop_selected("metal_paged_decode_attn")
                    break
        return kernel_set

    def init_cache_pools(self, req_to_token_pool: ReqToTokenPool | None) -> None:
        """Create the full-attention KV pool (+1 for padding slot 0)."""
        self._req_to_token_pool = req_to_token_pool
        if self.disable_radix_cache:
            return
        num_pool_layers = self._cache_layout.num_full_attention_layers
        if self._cache_layout.has_sliding_window_layers:
            # Allocating it anyway would burn the whole auto-sized KV budget
            # (_compute_pool_size fills mem_fraction_static) on a write-only
            # buffer.  This also disables the fused AOT RoPE + pool-scatter
            # kernel, which is opt-in (SGLANG_MLX_USE_CUSTOM_ROPE, default off).
            logger.info(
                "Model has %d sliding-window attention layers; skipping the "
                "shared attention KV pool (an SWA prefix hit recomputes the "
                "prefix, so the pool would never be read). Per-request "
                "windowed caches only.",
                len(self._cache_layout.swa_attention_layer_indices),
            )
            return
        if num_pool_layers == 0:
            return
        n_kv_heads, head_dim, dtype = self._get_attn_config()
        # +1 for padding slot 0
        self._attention_kv_pool = MlxAttentionKVPool(
            pool_size=self._pool_size + 1,
            num_layers=num_pool_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            quant_bits=self._kv_quant_bits,
            quant_group_size=self._kv_quant_group_size,
        )
        logger.info(
            f"Attention KV pool initialized: pool_size={self._pool_size} "
            f"(buffer size {self._pool_size + 1} incl. padding slot 0), "
            f"{num_pool_layers} full-attention layers "
            f"({len(self._cache_layout.swa_attention_layer_indices)} "
            "sliding-window layers stay per-request), "
            f"{n_kv_heads} kv_heads, {head_dim} head_dim"
        )

    def prefill(
        self,
        req_id: str,
        new_token_ids: list[int],
        full_token_ids: list[int],
        prefix_slot_ids: list[int],
        new_slot_ids: list[int],
        req_pool_idx: int,
        req: Any | None = None,
        needs_logits: bool = True,
    ) -> int:
        """Prefill a request.  Returns next_token_id.

        One-shot convenience wrapper around ``prefill_start`` /
        ``prefill_finalize``; logit edits and logprobs are only available
        through that lazy surface.
        """
        pending = self.prefill_start(
            req_id=req_id,
            new_token_ids=new_token_ids,
            full_token_ids=full_token_ids,
            prefix_slot_ids=prefix_slot_ids,
            new_slot_ids=new_slot_ids,
            req_pool_idx=req_pool_idx,
            req=req,
            needs_logits=needs_logits,
        )
        self.eval_pending(pending)
        return self.prefill_finalize(pending)

    def extend(
        self,
        req_id: str,
        new_token_ids: list[int],
        new_slot_ids: list[int],
        needs_logits: bool = True,
    ) -> int:
        """Continue prefill for a chunked request.  Returns next_token_id.

        One-shot convenience wrapper; see :meth:`prefill`.
        """
        pending = self.extend_start(
            req_id, new_token_ids, new_slot_ids, needs_logits=needs_logits
        )
        self.eval_pending(pending)
        return self.extend_finalize(pending)

    def _can_use_paged_decode_pool_direct(self) -> bool:
        """Whether full-attention KV can reside solely in the shared pool."""
        if getattr(self, "disable_radix_cache", True):
            return False
        pool = getattr(self, "_attention_kv_pool", None)
        if pool is None:
            return False
        layout = getattr(self, "_cache_layout", None)
        if (
            layout is None
            or layout.has_sliding_window_layers
            or layout.num_full_attention_layers <= 0
        ):
            return False
        aot_kernels = getattr(self, "_aot_kernels", None)
        if aot_kernels is None or not bool(aot_kernels.paged_decode_attn.enabled):
            return False
        if getattr(pool, "is_quantized", False):
            return (
                bool(aot_kernels.paged_decode_attn.supports_quantized)
                and getattr(pool, "quant_bits", None) in (4, 8)
                and getattr(pool, "quant_group_size", 64) == 64
            )
        return True

    def _pending_pool_buffers(self) -> tuple[mx.array, ...]:
        """Return shared pool buffer arrays for lazy-graph evaluation."""
        pool = getattr(self, "_attention_kv_pool", None)
        if pool is None:
            return ()
        return tuple(pool.all_buffers())

    def _pool_backed_cache_from_existing(
        self, cache: list[Any], slot_ids: list[int], prefix_len: int
    ) -> list[Any]:
        """Replace full-attention entries in *cache* with transient pool-backed shims."""
        assert self._attention_kv_pool is not None
        slot_ids_mx = mx.array(slot_ids, dtype=mx.int32)
        for layer_idx in self._cache_layout.full_attention_layer_indices:
            cache[layer_idx] = PoolBackedAttentionKVCache(
                self._attention_kv_pool,
                self._cache_layout.full_kv_pool_index(layer_idx),
                slot_ids_mx,
                prefix_len,
            )
        return cache

    def _resolve_existing_pool_slots(
        self, req_id: str, cache: list[Any], prefix_len: int
    ) -> list[int] | None:
        """Return validated pool slot IDs for *prefix_len* tokens of *cache*."""
        for layer_idx in self._cache_layout.full_attention_layer_indices:
            entry = cache[layer_idx]
            if (
                not isinstance(entry, ContiguousAttentionKVCache)
                or entry.offset != prefix_len
            ):
                return None
        if prefix_len == 0:
            return []
        first_idx = self._cache_layout.full_attention_layer_indices[0]
        first = cache[first_idx]
        if (
            first._materialized_offset == 0
            and first._pool_ref is not None
            and len(first._pool_ref.pending_slots) == prefix_len
        ):
            slots = list(first._pool_ref.pending_slots)
            if all(slot > 0 for slot in slots):
                return slots
        req_to_token_pool = getattr(self, "_req_to_token_pool", None)
        req_pool_idx = self._req_pool_idx.get(req_id)
        if req_to_token_pool is not None and req_pool_idx is not None:
            slots = (
                req_to_token_pool.req_to_token[req_pool_idx, :prefix_len]
                .to(dtype=int)
                .tolist()
            )
            if len(slots) == prefix_len and all(slot > 0 for slot in slots):
                return slots
        return None

    @staticmethod
    def _has_valid_new_slots(new_slot_ids: list[int], expected_count: int) -> bool:
        return (
            bool(new_slot_ids)
            and len(new_slot_ids) >= expected_count
            and all(slot > 0 for slot in new_slot_ids[:expected_count])
        )

    @staticmethod
    def _slice_transpose_kv(kv: Any, start: int, end: int) -> Any:
        if isinstance(kv, (tuple, list)):
            return tuple(arr[0, :, start:end, :].transpose(1, 0, 2) for arr in kv)
        return kv[0, :, start:end, :].transpose(1, 0, 2)

    @staticmethod
    def _stack_layer_kv(layer_kvs: list[Any]) -> Any:
        if layer_kvs and isinstance(layer_kvs[0], (tuple, list)):
            return tuple(mx.stack([kv[idx] for kv in layer_kvs]) for idx in range(3))
        return mx.stack(layer_kvs)

    def _write_layers_kv_to_pool(
        self,
        slot_ids: list[int],
        k_layers: list[Any],
        v_layers: list[Any],
    ) -> None:
        assert self._attention_kv_pool is not None
        slot_ids_mx = mx.array(slot_ids, dtype=mx.int32)
        self._attention_kv_pool.set_kv_all_layers(
            slot_ids_mx,
            self._stack_layer_kv(k_layers),
            self._stack_layer_kv(v_layers),
        )

    def _sync_pool_backed_new_kv_to_pool(
        self,
        cache: list[Any],
        slot_ids: list[int],
    ) -> None:
        """Scatter newly computed KV from PoolBackedAttentionKVCache to pool."""
        if not slot_ids or self._attention_kv_pool is None:
            return
        full_layer_indices = self._cache_layout.full_attention_layer_indices
        n_slots = len(slot_ids)
        self._write_layers_kv_to_pool(
            slot_ids,
            [
                self._slice_transpose_kv(cache[layer_idx]._new_keys, 0, n_slots)
                for layer_idx in full_layer_indices
            ],
            [
                self._slice_transpose_kv(cache[layer_idx]._new_values, 0, n_slots)
                for layer_idx in full_layer_indices
            ],
        )

    def _can_bind_pool_direct_slots(
        self,
        cache: list[Any],
        all_slot_ids: list[int],
        expected_new_count: int,
        new_slot_ids: list[int],
    ) -> bool:
        if not self._can_use_paged_decode_pool_direct():
            return False
        if expected_new_count > 0 and not self._has_valid_new_slots(
            new_slot_ids, expected_new_count
        ):
            return False
        cache_offset = self._first_attention_cache(cache).offset
        if len(all_slot_ids) < cache_offset:
            return False
        return all(slot > 0 for slot in all_slot_ids[:cache_offset])

    def _bind_cache_to_pooled_slots(
        self, cache: list[Any], slot_ids: list[int]
    ) -> None:
        """Bind full-attention layer caches directly to shared pool slots."""
        assert self._attention_kv_pool is not None
        pool = self._attention_kv_pool
        for layer_idx in self._cache_layout.full_attention_layer_indices:
            full_pool_idx = self._cache_layout.full_kv_pool_index(layer_idx)
            entry = cache[layer_idx]
            if not isinstance(entry, ContiguousAttentionKVCache):
                entry = ContiguousAttentionKVCache(
                    max_seq_len=self._max_seq_len,
                    quant_bits=self._kv_quant_bits,
                    quant_group_size=self._kv_quant_group_size,
                )
                cache[layer_idx] = entry
            entry.bind_pooled_slots(
                pool,
                full_pool_idx,
                slot_ids,
                pool.n_kv_heads,
                pool.head_dim,
                pool.dtype,
            )

    def _sync_new_kv_to_pool(
        self,
        cache: list[Any],
        cache_start: int,
        slot_ids: list[int],
    ) -> None:
        """Sync full-attention KV from contiguous caches to the pool slots.

        Sliding-window layers are skipped: they keep no pool KV, and their
        buffers are window-local so the absolute slicing below would not
        apply to them anyway.
        """
        if not slot_ids or self._attention_kv_pool is None:
            return
        full_layer_indices = self._cache_layout.full_attention_layer_indices
        for layer_idx in full_layer_indices:
            if hasattr(cache[layer_idx], "_materialize_pooled_tokens"):
                cache[layer_idx]._materialize_pooled_tokens()
        end = cache_start + len(slot_ids)
        # TODO: Standardize ContiguousAttentionKVCache size to avoid transpose
        # Transpose cache (1, n_kv_heads, S, width) to pool (S, n_kv_heads, width)
        self._write_layers_kv_to_pool(
            slot_ids,
            [
                self._slice_transpose_kv(cache[layer_idx].keys, cache_start, end)
                for layer_idx in full_layer_indices
            ],
            [
                self._slice_transpose_kv(cache[layer_idx].values, cache_start, end)
                for layer_idx in full_layer_indices
            ],
        )

    def _sync_decode_kv_to_pool(self, req_id: str, end: int | None = None) -> None:
        """Sync un-flushed decode KV for *req_id* to the shared pool, up to
        position *end* when given."""
        if self._attention_kv_pool is None or self._req_to_token_pool is None:
            return
        cache = self._req_caches.get(req_id)
        if cache is None:
            return
        current_offset = self._first_attention_cache(cache).offset
        if end is not None:
            current_offset = min(current_offset, end)
        synced_offset = self._req_synced_offset.get(req_id, 0)
        if current_offset <= synced_offset:
            return
        req_pool_idx = self._req_pool_idx.get(req_id)
        if req_pool_idx is None:
            return
        # Read slot IDs from scheduler's req_to_token_pool
        slot_ids = (
            self._req_to_token_pool.req_to_token[
                req_pool_idx, synced_offset:current_offset
            ]
            .to(dtype=int)
            .tolist()
        )
        self._sync_new_kv_to_pool(cache, synced_offset, slot_ids)
        self._req_synced_offset[req_id] = current_offset

    def release_request_row(self, req_id: str, owned_len: int) -> None:
        """Sync decode KV only within the first *owned_len* positions (chained
        decode steps own no slots past it), then forget the row, which the
        scheduler may reuse once released."""
        if not self.disable_radix_cache:
            self._sync_decode_kv_to_pool(req_id, end=owned_len)
        self._req_pool_idx.pop(req_id, None)
        if hasattr(self, "_req_kv_info"):
            self._req_kv_info.pop(req_id, None)
        if hasattr(self, "_req_owned_len"):
            self._req_owned_len.pop(req_id, None)

    def decode_batch(self, req_ids: list[str]) -> list[int]:
        """Decode one token per request.

        One-shot convenience wrapper; see :meth:`prefill`.
        """
        pending = self.decode_batch_start(req_ids)
        self.eval_pending(pending)
        return self.decode_batch_finalize(pending)

    def _finalize_pool_direct_prefill(
        self,
        *,
        lazy_token: mx.array,
        lazy_logprobs: Any,
        cache: list[Any],
        req_id: str,
        full_token_ids: list[int],
        req_pool_idx: int,
        req: Any | None,
        prefix_slot_ids: list[int],
        new_slot_ids: list[int],
        prefix_len: int,
        trusted_prefix_len: int,
        expected_new_count: int,
        pool_backed_attention: bool,
    ) -> MlxPendingPrefill:
        """Sync prefill KV to pool and bind zero-buffer pooled decode slots if eligible."""
        pending_pool_arrays: tuple[mx.array, ...] = ()
        all_slot_ids = prefix_slot_ids[:trusted_prefix_len] + list(new_slot_ids)
        cache_offset = self._first_attention_cache(cache).offset
        bind_direct = self._can_bind_pool_direct_slots(
            cache, all_slot_ids, expected_new_count, new_slot_ids
        )
        if pool_backed_attention:
            if bind_direct:
                if new_slot_ids:
                    self._sync_pool_backed_new_kv_to_pool(cache, new_slot_ids)
                    pending_pool_arrays = self._pending_pool_buffers()
                self._bind_cache_to_pooled_slots(cache, all_slot_ids[:cache_offset])
            else:
                # Convert pool-backed attention KV to contiguous attention KV for
                # decode. This appends a lazy slice-assign onto the forward graph;
                # the arrays get materialised when the caller evaluates lazy_token.
                cache = self._materialize_pool_backed_attention(cache)
                if new_slot_ids:
                    self._sync_new_kv_to_pool(cache, prefix_len, new_slot_ids)
                    pending_pool_arrays = self._pending_pool_buffers()
        else:
            if new_slot_ids:
                self._sync_new_kv_to_pool(cache, prefix_len, new_slot_ids)
                pending_pool_arrays = self._pending_pool_buffers()
            if bind_direct:
                self._bind_cache_to_pooled_slots(cache, all_slot_ids[:cache_offset])

        synced_len = prefix_len + len(new_slot_ids)
        return MlxPendingPrefill(
            lazy_token=lazy_token,
            cache=cache,
            req_id=req_id,
            full_token_ids=list(full_token_ids),
            req_pool_idx=req_pool_idx,
            synced_offset=synced_len,
            lazy_logprobs=lazy_logprobs,
            req_kv=getattr(req, "kv", None),
            owned_len=synced_len,
            _pending_pool_arrays=pending_pool_arrays,
        )

    def prefill_start(
        self,
        req_id: str,
        new_token_ids: list[int],
        full_token_ids: list[int],
        prefix_slot_ids: list[int],
        new_slot_ids: list[int],
        req_pool_idx: int,
        req: Any | None = None,
        needs_logits: bool = True,
        logit_edit_row: mx.array | None = None,
        logprob_spec: MlxLogprobSpec | None = None,
    ) -> MlxPendingPrefill:
        """Queue a prefill forward pass without evaluating.

        Returns an :class:`MlxPendingPrefill` containing the lazy
        next-token ``mx.array`` plus everything needed to commit the
        request in :meth:`prefill_finalize`.  The caller drives the GPU
        by handing ``lazy_token`` (and cache state) to ``mx.async_eval``.

        ``needs_logits=False`` marks the first chunk of a chunked prompt
        (its next-token output is discarded); see :meth:`extend_start`.
        """
        prefix_len = len(prefix_slot_ids)
        if req is not None:
            req.kv.mamba_last_track_seqlen = None
        if self._enable_sampling:
            self._req_sampling[req_id] = (
                MlxSamplingParams.from_req(
                    req, deterministic_seeding=self._deterministic_seeding
                )
                if req is not None
                else GREEDY_PARAMS
            )

        if self.disable_radix_cache:
            cache = self._acquire_cache()
            input_ids = mx.array([new_token_ids], dtype=mx.int32)
            lazy_token, lazy_logprobs = self._forward_lazy_token(
                input_ids, cache, needs_logits, req_id, logit_edit_row, logprob_spec
            )
            return MlxPendingPrefill(
                lazy_token=lazy_token,
                cache=cache,
                req_id=req_id,
                full_token_ids=list(full_token_ids),
                req_pool_idx=req_pool_idx,
                synced_offset=0,
                lazy_logprobs=lazy_logprobs,
            )

        # A pool is required only where one can actually be read: a model with
        # full-attention layers and no sliding-window layers.  init_cache_pools
        # skips it otherwise, and the gather path below is unreachable then.
        assert (
            self._attention_kv_pool is not None
            or self._cache_layout.num_full_attention_layers == 0
            or self._cache_layout.has_sliding_window_layers
        )

        new_token_count = len(new_token_ids)
        track_len = self._select_auxiliary_state_track_len(
            prefix_len=prefix_len,
            new_token_count=new_token_count,
            full_len=len(full_token_ids),
            req=req,
        )

        # Sliding-window layers keep no pool KV, so a prefix hit has nothing to
        # gather and re-runs the prefix. A trailing-band rebuild would not be
        # exact: each rebuilt position needs its own window of exact hidden
        # states, and that dependency chains back through every layer. Only the
        # run is clamped -- slot ids and synced offsets stay unclamped.
        if prefix_len > 0 and self._cache_layout.has_sliding_window_layers:
            trusted_prefix_len = 0
            run_token_ids = list(full_token_ids[:prefix_len]) + new_token_ids
        else:
            trusted_prefix_len = prefix_len
            run_token_ids = new_token_ids

        if trusted_prefix_len > 0:
            cache = self._cache_with_pool_backed_attention(
                prefix_slot_ids[:trusted_prefix_len], trusted_prefix_len
            )
            pool_backed_attention = True
            restored_auxiliary_state = (
                not self._cache_layout.has_auxiliary_state
                or self._restore_auxiliary_state(req_pool_idx, cache)
            )
            if self._cache_layout.has_auxiliary_state and (
                not restored_auxiliary_state or new_token_count == 0
            ):
                # TODO(MLX): exact full-prefix hits need auxiliary state at
                # prefix_len - 1 to recompute last-token logits. The unified
                # tree stores state at the match boundary today, so use a
                # full-prompt fallback for that edge while still syncing newly
                # allocated attention KV below.
                cache = self._acquire_cache()
                input_ids = mx.array([full_token_ids or new_token_ids], dtype=mx.int32)
                lazy_token, lazy_logprobs = self._forward_lazy_token(
                    input_ids, cache, needs_logits, req_id, logit_edit_row, logprob_spec
                )
                return self._finalize_pool_direct_prefill(
                    lazy_token=lazy_token,
                    lazy_logprobs=lazy_logprobs,
                    cache=cache,
                    req_id=req_id,
                    full_token_ids=full_token_ids,
                    req_pool_idx=req_pool_idx,
                    req=req,
                    prefix_slot_ids=prefix_slot_ids,
                    new_slot_ids=new_slot_ids,
                    prefix_len=prefix_len,
                    trusted_prefix_len=trusted_prefix_len,
                    expected_new_count=new_token_count,
                    pool_backed_attention=False,
                )
        else:
            track_new_count = track_len - prefix_len if track_len is not None else None
            has_track_split = (
                bool(run_token_ids)
                and track_new_count is not None
                and 0 < track_new_count < new_token_count
            )
            if (
                not has_track_split
                and self._can_use_paged_decode_pool_direct()
                and self._has_valid_new_slots(new_slot_ids, len(run_token_ids))
            ):
                cache = self._pool_backed_cache_from_existing(
                    self._new_cache_skeleton(), [], 0
                )
                pool_backed_attention = True
            else:
                cache = self._acquire_cache()
                pool_backed_attention = False

        if run_token_ids:
            track_new_count = track_len - prefix_len if track_len is not None else None
            if track_new_count is not None and 0 < track_new_count < new_token_count:
                # aux + SWA is rejected at init, so run_token_ids is
                # new_token_ids on this branch.
                input_ids = mx.array([new_token_ids[:track_new_count]], dtype=mx.int32)
                # Cache side effects only — this intermediate forward's
                # output is never read, so skip the head when possible.
                if self._trunk_forward(input_ids, cache) is None:
                    self.model(input_ids, cache=cache)
                self._store_tracked_auxiliary_state(req, cache, track_len)
                if pool_backed_attention:
                    cache = self._materialize_pool_backed_attention(cache)
                    pool_backed_attention = False
                extend_tokens = new_token_ids[track_new_count:]
            else:
                extend_tokens = run_token_ids
        else:
            # Full cache hit - rerun last token to get next-token logits.
            # Unreachable with SWA layers: a prefix rebuild always leaves run
            # tokens whose final logits already predict the next token.
            extend_tokens = full_token_ids[-1:]
            for c in cache:
                c.offset = max(c.offset - 1, 0)

        input_ids = mx.array([extend_tokens], dtype=mx.int32)
        lazy_token, lazy_logprobs = self._forward_lazy_token(
            input_ids, cache, needs_logits, req_id, logit_edit_row, logprob_spec
        )

        if track_len is not None and track_len == prefix_len + new_token_count:
            self._store_tracked_auxiliary_state(req, cache, track_len)

        return self._finalize_pool_direct_prefill(
            lazy_token=lazy_token,
            lazy_logprobs=lazy_logprobs,
            cache=cache,
            req_id=req_id,
            full_token_ids=full_token_ids,
            req_pool_idx=req_pool_idx,
            req=req,
            prefix_slot_ids=prefix_slot_ids,
            new_slot_ids=new_slot_ids,
            prefix_len=prefix_len,
            trusted_prefix_len=trusted_prefix_len,
            expected_new_count=len(run_token_ids),
            pool_backed_attention=pool_backed_attention,
        )

    def prefill_finalize(self, pending: MlxPendingPrefill) -> int:
        """Materialise a pending prefill and commit per-request state.

        Must be called *after* ``pending.lazy_token`` has been handed to
        ``mx.async_eval`` / ``mx.eval``.  ``.item()`` here is blocking on
        that specific lazy scalar.
        """
        next_token = int(pending.lazy_token.item())
        self._req_token_ids[pending.req_id] = list(pending.full_token_ids) + [
            next_token
        ]
        self._req_caches[pending.req_id] = pending.cache
        self._req_pool_idx[pending.req_id] = pending.req_pool_idx
        self._req_synced_offset[pending.req_id] = pending.synced_offset
        if hasattr(self, "_req_kv_info") and pending.req_kv is not None:
            self._req_kv_info[pending.req_id] = pending.req_kv
        if hasattr(self, "_req_owned_len"):
            self._req_owned_len[pending.req_id] = pending.owned_len
        self._store_auxiliary_state(pending.req_pool_idx, pending.cache)
        return next_token

    def extend_start(
        self,
        req_id: str,
        new_token_ids: list[int],
        new_slot_ids: list[int],
        needs_logits: bool = True,
        logit_edit_row: mx.array | None = None,
        logprob_spec: MlxLogprobSpec | None = None,
    ) -> MlxPendingExtend:
        """Queue chunked-prefill continuation without evaluating.

        ``needs_logits=False`` marks a non-final chunk whose next-token
        output the scheduler discards; the logit head is skipped when the
        model exposes a headless trunk.
        """
        assert req_id in self._req_caches, (
            f"extend_start called for unknown request {req_id}"
        )

        cache = self._req_caches[req_id]
        input_ids = mx.array([new_token_ids], dtype=mx.int32)
        synced = self._req_synced_offset.get(req_id, 0)
        pending_pool_arrays: tuple[mx.array, ...] = ()

        existing_slots: list[int] | None = None
        if (
            self._can_use_paged_decode_pool_direct()
            and not self.disable_radix_cache
            and self._has_valid_new_slots(new_slot_ids, len(new_token_ids))
        ):
            prefix_len = self._first_attention_cache(cache).offset
            if synced == prefix_len:
                existing_slots = self._resolve_existing_pool_slots(
                    req_id, cache, prefix_len
                )

        if existing_slots is not None:
            forward_cache = self._pool_backed_cache_from_existing(
                list(cache), existing_slots, prefix_len
            )
            lazy_token, lazy_logprobs = self._forward_lazy_token(
                input_ids,
                forward_cache,
                needs_logits,
                req_id,
                logit_edit_row,
                logprob_spec,
            )
            self._sync_pool_backed_new_kv_to_pool(forward_cache, new_slot_ids)
            pending_pool_arrays = self._pending_pool_buffers()
            all_slot_ids = existing_slots + list(new_slot_ids)
            cache_offset = self._first_attention_cache(forward_cache).offset
            self._bind_cache_to_pooled_slots(cache, all_slot_ids[:cache_offset])
        else:
            lazy_token, lazy_logprobs = self._forward_lazy_token(
                input_ids, cache, needs_logits, req_id, logit_edit_row, logprob_spec
            )
            if not self.disable_radix_cache and new_slot_ids:
                synced = self._req_synced_offset[req_id]
                self._sync_new_kv_to_pool(cache, synced, new_slot_ids)
                pending_pool_arrays = self._pending_pool_buffers()

        if not self.disable_radix_cache and new_slot_ids:
            new_synced_offset = synced + len(new_slot_ids)
            base_owned = (
                self._req_owned_len.get(req_id, synced)
                if hasattr(self, "_req_owned_len")
                else synced
            )
            new_owned_len: int | None = base_owned + len(new_slot_ids)
        else:
            new_synced_offset = synced
            new_owned_len = None

        return MlxPendingExtend(
            lazy_token=lazy_token,
            cache=cache,
            req_id=req_id,
            new_token_ids=list(new_token_ids),
            new_synced_offset=new_synced_offset,
            lazy_logprobs=lazy_logprobs,
            new_owned_len=new_owned_len,
            _pending_pool_arrays=pending_pool_arrays,
        )

    def extend_finalize(self, pending: MlxPendingExtend) -> int:
        """Materialise a pending extend and commit per-request state."""
        next_token = int(pending.lazy_token.item())

        prev_tokens = self._req_token_ids[pending.req_id]
        if prev_tokens:
            prev_tokens.pop()  # remove stale intermediate token
        prev_tokens.extend(pending.new_token_ids)
        prev_tokens.append(next_token)

        self._req_synced_offset[pending.req_id] = pending.new_synced_offset
        if hasattr(self, "_req_owned_len") and pending.new_owned_len is not None:
            self._req_owned_len[pending.req_id] = pending.new_owned_len
        self._store_auxiliary_state(
            self._req_pool_idx[pending.req_id],
            self._req_caches[pending.req_id],
        )
        return next_token

    def _trunk_forward(self, input_ids: mx.array, cache: list[Any]) -> mx.array | None:
        """Run the model WITHOUT its logit head, for cache side effects only.

        Non-final chunked-prefill chunks discard their next-token output
        (``extend_finalize`` pops it), yet the full model call still computes
        vocab-sized float32 logits for every chunk position — the largest
        transient allocation in the process.  Returns None when the model
        exposes no headless trunk, and the caller runs the full forward.
        """
        if self._trunk is None:
            return None
        return self._trunk(input_ids, cache=cache)

    def _forward_lazy_token(
        self,
        input_ids: mx.array,
        cache: list[Any],
        needs_logits: bool,
        req_id: str,
        logit_edit_row: mx.array | None = None,
        logprob_spec: MlxLogprobSpec | None = None,
    ) -> tuple[mx.array, MlxLazyLogprobs | None]:
        """Forward one chunk, returning (lazy next-token, lazy logprobs).

        Skips the logit head for discarded-output chunks when possible.
        """
        if not needs_logits:
            hidden = self._trunk_forward(input_ids, cache)
            if hidden is not None:
                return self._dummy_next_token(hidden), None
            # Headless trunk unavailable: run the full model, but keep the
            # discarded token on argmax — sampling here would consume RNG
            # state and make final output depend on prefill chunking.
            model_output = self.model(input_ids, cache=cache)
            logits = self._extract_logits(model_output)
            return mx.argmax(logits[:, -1, :], axis=-1), None
        model_output = self.model(input_ids, cache=cache)
        logits = self._extract_logits(model_output)
        edits = logit_edit_row[None, :] if logit_edit_row is not None else None
        return self._select_tokens_with_logprobs(
            logits[:, -1, :], [req_id], [cache], edits, logprob_spec
        )

    def _select_tokens_with_logprobs(
        self,
        last_logits: mx.array,
        req_ids: list[str],
        caches: list[list[Any]],
        edit_rows: mx.array | None = None,
        logprob_spec: MlxLogprobSpec | None = None,
    ) -> tuple[mx.array, MlxLazyLogprobs | None]:
        """Pick one token per row of ``last_logits`` — lazily, inside the graph.

        Greedy behavior (sampling disabled, or every row greedy with no logit
        edits) is exactly the pre-sampling ``mx.argmax``.  ``edit_rows`` is the
        worker's pre-combined additive [B, vocab] array (grammar mask +
        logit_bias), applied before token selection and logprobs, mirroring the
        CUDA ``SamplingPipeline`` order.  Positions for seeded
        rows come from the attention cache offsets; they are build-time Python
        ints, so this is chained-decode safe.
        """
        if not self._enable_sampling:
            return mx.argmax(last_logits, axis=-1), None
        params = [self._req_sampling[rid] for rid in req_ids]
        edited = self._edited_logits(last_logits, edit_rows)
        greedy = all_greedy(params)
        # Shared by sampling and logprobs; None when neither needs it.
        scaled = (
            scale_by_temperature(edited, params)
            if not greedy or logprob_spec is not None
            else None
        )
        if greedy:
            tokens = mx.argmax(edited, axis=-1)
        else:
            positions = [self._first_attention_cache(c).offset - 1 for c in caches]
            self._rng_key, key = mx.random.split(self._rng_key)
            tokens = sample_tokens(
                last_logits=edited,
                params=params,
                positions=positions,
                key=key,
                scaled=scaled,
            )
        lazy_logprobs = (
            compute_logprobs(
                last_logits=edited,
                params=params,
                tokens=tokens,
                spec=logprob_spec,
                scaled=scaled,
            )
            if logprob_spec is not None
            else None
        )
        return tokens, lazy_logprobs

    def _edited_logits(
        self, last_logits: mx.array, edit_rows: mx.array | None
    ) -> mx.array:
        """Apply the additive logit edits and env-gated NaN sanitization."""
        edited = last_logits
        if edit_rows is not None:
            # The edit rows are sized from SamplingBatchInfo.vocab_size while
            # these logits come from the model's lm_head.  A model whose head
            # is padded past the tokenizer vocabulary would otherwise fail as
            # an opaque broadcast error deep in the lazy graph.
            if edit_rows.shape[-1] != last_logits.shape[-1]:
                raise RuntimeError(
                    "Logit edit rows do not match the model's vocabulary: "
                    f"sampling_info.vocab_size={edit_rows.shape[-1]} vs "
                    f"lm_head width {last_logits.shape[-1]}"
                )
            edited = edited.astype(mx.float32) + edit_rows
        if self._sanitize_nan:
            edited = sanitize_logits(edited.astype(mx.float32))
        return edited

    def _run_logits_hook(self, last_logits: mx.array, logits_hook) -> mx.array:
        """Materialize logits and let the worker edit them on the CPU.

        Used for custom logit processors (arbitrary torch callables) — the one
        edit that cannot be expressed lazily.  Synchronizes the graph, so
        callers gate it to fresh, pure-decode launches.
        """
        logits32 = last_logits.astype(mx.float32)
        mx.eval(logits32)
        return mx.array(logits_hook(np.array(logits32)))

    def collect_logprobs(
        self, lazy_logprobs: MlxLazyLogprobs | None
    ) -> MlxStepLogprobs | None:
        """Materialize one step's lazy logprob arrays into Python lists."""
        if lazy_logprobs is None:
            return None
        mx.eval(*lazy_logprob_arrays(lazy_logprobs))
        spec = lazy_logprobs.spec
        if lazy_logprobs.top_val is not None:
            all_val = lazy_logprobs.top_val.tolist()
            all_idx = lazy_logprobs.top_idx.tolist()
            top_val = [all_val[i][:k] for i, k in enumerate(spec.top_ks)]
            top_idx = [all_idx[i][:k] for i, k in enumerate(spec.top_ks)]
        else:
            top_val = [[] for _ in spec.top_ks]
            top_idx = [[] for _ in spec.top_ks]
        return MlxStepLogprobs(
            chosen=lazy_logprobs.chosen.tolist(),
            top_val=top_val,
            top_idx=top_idx,
            token_ids_val=[
                a.tolist() if a is not None else [] for a in lazy_logprobs.token_ids_val
            ],
            token_ids_idx=[list(ids) if ids else [] for ids in spec.token_ids],
        )

    def eval_pending(
        self, pending: MlxPendingPrefill | MlxPendingExtend | MlxPendingDecode
    ) -> None:
        """Materialize a queued forward: token(s), cache writes and logprobs.

        One ``mx.eval`` for the whole pending, so the attention
        write-then-read ordering lands in a single kernel submission.
        """
        if isinstance(pending, MlxPendingDecode):
            tokens, caches = pending.lazy_tokens, pending.caches
        else:
            tokens, caches = pending.lazy_token, [pending.cache]
        eval_arrays = self.cache_state_arrays(caches)
        seen_ids = {id(arr) for arr in eval_arrays}
        for arr in getattr(pending, "_pending_pool_arrays", ()):
            arr_id = id(arr)
            if arr_id not in seen_ids:
                seen_ids.add(arr_id)
                eval_arrays.append(arr)
        mx.eval(
            tokens,
            *eval_arrays,
            *lazy_logprob_arrays(pending.lazy_logprobs),
        )

    @staticmethod
    def _dummy_next_token(hidden: mx.array) -> mx.array:
        """Graph-connected placeholder token for a skipped-head chunk.

        Value is always 0 (a valid vocab id); it is appended and then popped as
        the "stale intermediate token" by the next chunk's finalize.  Deriving
        it from ``hidden`` is what keeps the trunk in the lazy graph handed to
        ``mx.eval`` / ``mx.async_eval``.
        """
        return (hidden[:, -1, 0] * 0).astype(mx.int32)

    def _extract_model_components(self):
        """Cache embedding, norm, and lm_head for layer-by-layer hybrid forward."""
        root = getattr(self.model, "language_model", self.model)
        text_model = getattr(root, "model", root)
        embed = text_model.embed_tokens
        norm = text_model.norm
        if hasattr(root, "lm_head"):
            lm_head = root.lm_head
        elif hasattr(root, "args") and getattr(root.args, "tie_word_embeddings", False):
            lm_head = text_model.embed_tokens.as_linear
        else:
            lm_head = root.lm_head
        return embed, norm, lm_head

    def _decode_with_hybrid_batching(
        self,
        caches: list[list[Any]],
        batched_input: mx.array,
        req_ids: list[str],
    ) -> mx.array:
        """Layer-by-layer hybrid decode; returns [B, vocab] last-token logits.

        Attention layers run with batched hidden states via
        ``BatchedDecodeContext``. Auxiliary layers run batched when their
        native cache implements mlx-lm's merge/extract protocol, otherwise
        they fall back to per-request execution.
        """
        batch_size = len(caches)

        hidden_states = self._model_embed(batched_input)

        ctx = self._build_batched_decode_context(caches, req_ids)
        seq_lens = ctx.seq_lens
        max_offset = max(seq_lens)

        set_context(ctx)
        try:
            for layer_idx in range(self._cache_layout.num_layers):
                layer = self._cache_layout.layers[layer_idx]

                if self._cache_layout.attention_attrs[layer_idx] is not None:
                    shim = AttentionOffsetCache(offset=max_offset)
                    hidden_states = layer(hidden_states, mask=None, cache=shim)
                else:
                    layer_caches = [caches[i][layer_idx] for i in range(batch_size)]
                    hidden_states = self._decode_auxiliary_layer(
                        layer,
                        hidden_states,
                        layer_caches,
                    )
        finally:
            clear_context()

        self._mark_paged_decode_synced(ctx, caches, req_ids)
        hidden_states = self._model_norm(hidden_states)
        logits = self._extract_logits(self._model_lm_head(hidden_states))
        return logits[:, -1, :]

    def _decode_auxiliary_layer(
        self,
        layer: Any,
        hidden_states: mx.array,
        layer_caches: list[Any],
    ) -> mx.array:
        """Decode one auxiliary layer, batching when native cache supports it."""
        if self._can_batch_auxiliary_layer(layer, layer_caches):
            return self._decode_auxiliary_layer_batched(
                layer,
                hidden_states,
                layer_caches,
            )

        results = []
        for i, cache in enumerate(layer_caches):
            results.append(layer(hidden_states[i : i + 1], mask=None, cache=cache))
        return mx.concatenate(results, axis=0)

    @staticmethod
    def _can_batch_auxiliary_layer(layer: Any, layer_caches: list[Any]) -> bool:
        """Return whether an auxiliary layer can run with merged cache state.

        Qwen3.5/Qwen3-Next DeltaNet layers use the mlx-lm DecoderLayer shape
        below with ``ArraysCache``. Its ``merge``/``extract`` helpers can batch
        native state temporarily and split it back to per-request cache objects.
        """
        if not layer_caches:
            return False
        if not (
            getattr(layer, "is_linear", False)
            and hasattr(layer, "input_layernorm")
            and hasattr(layer, "linear_attn")
            and hasattr(layer, "post_attention_layernorm")
            and hasattr(layer, "mlp")
        ):
            return False

        cache_type = type(layer_caches[0])
        if not callable(getattr(cache_type, "merge", None)) or not all(
            isinstance(cache, cache_type) and callable(getattr(cache, "extract", None))
            for cache in layer_caches
        ):
            return False
        return True

    @staticmethod
    def _decode_auxiliary_layer_batched(
        layer: Any,
        hidden_states: mx.array,
        layer_caches: list[Any],
    ) -> mx.array:
        residual = hidden_states
        normed = layer.input_layernorm(hidden_states)

        batched_cache = MlxModelRunner._merge_auxiliary_caches(layer_caches)
        mixed = layer.linear_attn(normed, mask=None, cache=batched_cache)

        extract = getattr(batched_cache, "extract", None)
        if not callable(extract):
            raise RuntimeError(
                f"{type(batched_cache).__name__}.merge() returned a cache "
                "without extract(); cannot split auxiliary decode state"
            )
        for i, cache in enumerate(layer_caches):
            split_cache = extract(i)
            MlxModelRunner._replace_cache_contents(cache, split_cache)

        hidden_states = residual + mixed
        return hidden_states + layer.mlp(layer.post_attention_layernorm(hidden_states))

    @staticmethod
    def _merge_auxiliary_caches(layer_caches: list[Any]) -> Any:
        if MlxModelRunner._can_fast_merge_arrays_cache(layer_caches):
            return MlxModelRunner._fast_merge_arrays_cache(layer_caches)
        return type(layer_caches[0]).merge(layer_caches)

    @staticmethod
    def _can_fast_merge_arrays_cache(layer_caches: list[Any]) -> bool:
        cache_type = type(layer_caches[0])
        if cache_type.__name__ != "ArraysCache":
            return False
        return all(
            type(cache) is cache_type
            and isinstance(getattr(cache, "cache", None), list)
            and getattr(cache, "lengths", None) is None
            and getattr(cache, "left_padding", None) is None
            for cache in layer_caches
        )

    @staticmethod
    def _fast_merge_arrays_cache(layer_caches: list[Any]) -> Any:
        """Merge mlx-lm ArraysCache with concat instead of zero+slice writes."""
        cache_type = type(layer_caches[0])
        merged = cache_type(len(layer_caches[0].cache))
        slots = []
        for slot_idx in range(len(layer_caches[0].cache)):
            values = [cache.cache[slot_idx] for cache in layer_caches]
            first = next((value for value in values if value is not None), None)
            if first is None:
                slots.append(None)
                continue
            slots.append(
                mx.concatenate(
                    [
                        value if value is not None else mx.zeros_like(first)
                        for value in values
                    ],
                    axis=0,
                )
            )
        merged.cache = slots
        return merged

    @staticmethod
    def _replace_cache_contents(cache: Any, new_cache: Any) -> None:
        """Replace cache contents while preserving the original cache object."""
        if type(cache) is type(new_cache) and hasattr(cache, "__dict__"):
            cache.__dict__.clear()
            cache.__dict__.update(new_cache.__dict__)
            return
        if hasattr(cache, "state") and hasattr(new_cache, "state"):
            cache.state = new_cache.state
            return
        raise RuntimeError(
            f"Cannot copy {type(new_cache).__name__} state into {type(cache).__name__}"
        )

    def _decode_with_native_cache(
        self,
        caches: list[list[Any]],
        input_ids_by_request: list[mx.array],
    ) -> mx.array:
        lazy_logits_list = []
        for input_ids, cache in zip(input_ids_by_request, caches):
            model_output = self.model(input_ids, cache=cache)
            logits = self._extract_logits(model_output)
            lazy_logits_list.append(logits[:, -1, :])
        return (
            lazy_logits_list[0]
            if len(lazy_logits_list) == 1
            else mx.concatenate(lazy_logits_list, axis=0)
        )

    def _decode_with_batched_attention(
        self,
        caches: list[list[Any]],
        batched_input: mx.array,
        req_ids: list[str],
    ) -> mx.array:
        ctx = self._build_batched_decode_context(caches, req_ids)
        seq_lens = ctx.seq_lens
        set_context(ctx)
        try:
            max_offset = max(seq_lens)
            shim_cache = [
                AttentionOffsetCache(offset=max_offset)
                for _ in range(self._cache_layout.num_layers)
            ]
            model_output = self.model(batched_input, cache=shim_cache)
            logits = self._extract_logits(model_output)
            self._mark_paged_decode_synced(ctx, caches, req_ids)
            return logits[:, -1, :]
        finally:
            clear_context()

    def _resolve_req_owned_lens(self, req_ids: list[str]) -> dict[str, int]:
        kv_info_map = getattr(self, "_req_kv_info", {})
        owned_map = getattr(self, "_req_owned_len", {})
        resolved: dict[str, int] = {}
        for rid in req_ids:
            kv_info = kv_info_map.get(rid)
            if kv_info is not None and hasattr(kv_info, "kv_allocated_len"):
                resolved[rid] = int(kv_info.kv_allocated_len)
            else:
                resolved[rid] = int(owned_map.get(rid, 0))
        return resolved

    def _mark_paged_decode_synced(
        self,
        ctx: BatchedDecodeContext,
        caches: list[list[Any]],
        req_ids: list[str],
    ) -> None:
        """Record pooled offsets after paged decode so release skips double-sync."""
        if ctx.aot.paged_decode is None or getattr(self, "disable_radix_cache", True):
            return
        synced_map = getattr(self, "_req_synced_offset", None)
        if synced_map is None:
            return
        for i, rid in enumerate(req_ids):
            first_cache = self._first_attention_cache(caches[i])
            if not getattr(first_cache, "_has_unpooled_writes", False):
                synced_map[rid] = first_cache.offset

    def _build_batched_decode_context(
        self,
        caches: list[list[Any]],
        req_ids: list[str],
    ) -> BatchedDecodeContext:
        """Build the shared attention/AOT context for one decode step."""
        return BatchedDecodeContext.from_decode(
            caches=caches,
            req_ids=req_ids,
            aot_kernels=self._aot_kernels,
            kv_pool=self._attention_kv_pool,
            req_pool_idx=self._req_pool_idx,
            req_to_token_pool=self._req_to_token_pool,
            attention_layer_indices=self._cache_layout.attention_layer_indices,
            attention_pool_index_by_layer=(
                self._cache_layout.attention_pool_index_by_layer
            ),
            full_kv_pool_index_by_layer=self._cache_layout.full_kv_pool_index_by_layer,
            req_owned_lens=self._resolve_req_owned_lens(req_ids),
            req_synced_offset=getattr(self, "_req_synced_offset", None),
        )

    def decode_batch_start(
        self,
        req_ids: list[str],
        edit_rows: mx.array | None = None,
        logprob_spec: MlxLogprobSpec | None = None,
        logits_hook=None,
    ) -> MlxPendingDecode:
        """Queue a decode forward pass without evaluating.

        The caller is responsible for calling ``mx.async_eval`` on the
        returned ``lazy_tokens`` (and optionally per-cache state arrays)
        to kick off GPU work before :meth:`decode_batch_finalize`.
        """
        caches = [self._req_caches[rid] for rid in req_ids]
        last_tokens = [self._req_token_ids[rid][-1] for rid in req_ids]
        batched_input = mx.array(last_tokens, dtype=mx.int32)[:, None]

        if self._cache_layout.has_auxiliary_state:
            last_logits = self._decode_with_hybrid_batching(
                caches, batched_input, list(req_ids)
            )
        else:
            last_logits = self._decode_with_batched_attention(
                caches, batched_input, list(req_ids)
            )

        if logits_hook is not None:
            # CUDA edit order: grammar mask + logit_bias first, custom
            # processors second, sanitization last (inside selection).
            if edit_rows is not None:
                last_logits = last_logits.astype(mx.float32) + edit_rows
                edit_rows = None
            last_logits = self._run_logits_hook(last_logits, logits_hook)
        lazy_tokens, lazy_logprobs = self._select_tokens_with_logprobs(
            last_logits, list(req_ids), caches, edit_rows, logprob_spec
        )
        return MlxPendingDecode(
            lazy_tokens=lazy_tokens,
            req_ids=list(req_ids),
            caches=caches,
            lazy_logprobs=lazy_logprobs,
            logprob_spec=logprob_spec,
            edit_rows=edit_rows,
        )

    def decode_batch_start_chained(
        self,
        prev: MlxPendingDecode,
    ) -> MlxPendingDecode:
        """Build the next decode step on top of a still-lazy previous decode.

        Feeds ``prev.lazy_tokens`` (an unevaluated ``mx.array`` of shape
        ``(B,)``) as the next step's input ids, reusing
        ``prev.caches`` in-place so that per-layer attention KV writes from
        step N and step N+1 land in the same buffers.  MLX
        tracks the full dependency graph, so once ``mx.async_eval`` is
        called the GPU executes N+1 immediately after N with no gap.

        Caller contract:

        * ``prev`` MUST refer to the same set of requests (same order) as
          the batch the caller intends to run next.  Composition changes
          (finished reqs, new prefills) must break the chain instead.
        * After calling this, finalise ``prev`` BEFORE finalising the
          returned pending: state bookkeeping for step N has to happen
          before step N+1's bookkeeping.
        """
        caches = prev.caches

        # After prev's graph ran, each attention KV cache offset was
        # bumped by one per layer - attention wrapper's `write_token`
        # mutates the Python offset synchronously at graph-build time.
        # So layer-0 offsets reflect the position the NEW token will
        # be written at in step N+1 (and equivalently the RoPE offset).
        batched_input = prev.lazy_tokens[:, None]
        if self._cache_layout.has_auxiliary_state:
            last_logits = self._decode_with_hybrid_batching(
                caches, batched_input, prev.req_ids
            )
        else:
            last_logits = self._decode_with_batched_attention(
                caches, batched_input, prev.req_ids
            )

        lazy_tokens, lazy_logprobs = self._select_tokens_with_logprobs(
            last_logits, prev.req_ids, caches, prev.edit_rows, prev.logprob_spec
        )
        return MlxPendingDecode(
            lazy_tokens=lazy_tokens,
            req_ids=prev.req_ids,
            caches=caches,
            lazy_logprobs=lazy_logprobs,
            logprob_spec=prev.logprob_spec,
            edit_rows=prev.edit_rows,
        )

    def decode_batch_finalize(
        self,
        pending: MlxPendingDecode,
    ) -> list[int]:
        """Materialise a pending decode and update per-request token lists.

        ``pending.lazy_tokens.tolist()`` implicitly blocks until that
        specific lazy array (and its graph ancestors, including the
        per-request cache writes for this step) is evaluated.  The
        caller should have previously handed this pending's lazy_tokens
        to ``mx.async_eval`` (or to a subsequent chained step that will
        be async_eval'd).
        """
        raw = pending.lazy_tokens.tolist()
        if not isinstance(raw, list):
            raw = [raw]
        next_tokens = [int(t) for t in raw]

        for i, rid in enumerate(pending.req_ids):
            self._req_token_ids[rid].append(next_tokens[i])

        self._decode_step_ct += 1
        if self._clear_steps > 0 and self._decode_step_ct % self._clear_steps == 0:
            mx.clear_cache()

        return next_tokens

    def has_request(self, req_id: str) -> bool:
        """Check if a request has active state."""
        return req_id in self._req_caches

    def remove_request(self, req_id: str):
        """Release request state without syncing: decode KV reaches the pool
        only through release_request_row, while the request owns its row."""
        self._req_token_ids.pop(req_id, None)
        self._req_sampling.pop(req_id, None)
        cache = self._req_caches.pop(req_id, None)
        if cache is not None:
            self._release_cache(cache)
        self._req_pool_idx.pop(req_id, None)
        self._req_synced_offset.pop(req_id, None)
        if hasattr(self, "_req_kv_info"):
            self._req_kv_info.pop(req_id, None)
        if hasattr(self, "_req_owned_len"):
            self._req_owned_len.pop(req_id, None)

    def clear(self):
        """Clear all request states."""
        self._req_token_ids.clear()
        self._req_sampling.clear()
        for cache in self._req_caches.values():
            self._release_cache(cache)
        self._req_caches.clear()
        self._req_pool_idx.clear()
        self._req_synced_offset.clear()
        if hasattr(self, "_req_kv_info"):
            self._req_kv_info.clear()
        if hasattr(self, "_req_owned_len"):
            self._req_owned_len.clear()
        if self._attention_kv_pool is not None:
            self._attention_kv_pool.clear()
