import logging
import re
from typing import (
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    Union,
    overload,
)

import torch

from sglang.srt.distributed import (
    divide,
)
from sglang.srt.environ import envs
from sglang.srt.hf_transformers import AutoConfig
from sglang.srt.layers.utils import get_layer_id
from sglang.srt.lora.eviction_policy import get_eviction_policy
from sglang.srt.lora.layers import BaseLayerWithLoRA, unwrap_lora_layer
from sglang.srt.lora.lora import LoRAAdapter
from sglang.srt.lora.lora_config import LoRAConfig
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.lora.utils import (
    ATTN_TP_LORA_MODULE_NAMES,
    EMBEDDING_NAMES,
    LORA_FUSED_MEMBER_SLOTS,
    LORA_FUSED_MEMBERS,
    PRESERVED_LORA_TARGET_NAMES,
    REPLICATED_LINEAR_LORA_NAMES,
    ROW_PARALLELISM_LINEAR_LORA_NAMES,
    LoRAType,
    copy_weight_into_buffer,
    get_hidden_dim,
    get_lm_head_lora_b_shard_size,
    get_normalized_target_modules,
    get_stacked_multiply,
    get_target_module_name,
    shared_experts_count,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_pin_memory_available

_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()

logger = logging.getLogger(__name__)


class EmptySlot:
    """
    Singleton class to represent an empty slot in the memory pool.
    This is used to improve readability by not using special str as a placeholder.
    """

    __slots__ = ()

    def __repr__(self):
        return "|EMPTY|"

    def __new__(cls):
        if not hasattr(cls, "_instance"):
            cls._instance = super().__new__(cls)
        return cls._instance


EMPTY_SLOT = EmptySlot()


@overload
def append_cache_key_suffix(cache_keys: str, suffix: str) -> str: ...


@overload
def append_cache_key_suffix(
    cache_keys: Dict[int, str], suffix: str
) -> Dict[int, str]: ...


def append_cache_key_suffix(
    cache_keys: Union[str, Dict[int, str]],
    suffix: str,
) -> Union[str, Dict[int, str]]:
    if isinstance(cache_keys, dict):
        return {
            expert_id: f"{cache_key}#{suffix}"
            for expert_id, cache_key in cache_keys.items()
        }
    return f"{cache_keys}#{suffix}"


def _fused_member_slot(weight_name: str) -> Optional[Tuple[str, int]]:
    """(fused module, slot) of a dense per-member adapter weight, e.g. ``...self_attn.k_proj.lora_A.weight``."""
    if re.search(r"\.(?:experts|shared_experts?)\.", weight_name):
        return None
    module_path = weight_name.split(".lora_", 1)[0].split(".")
    if ".".join(module_path[-2:]) in PRESERVED_LORA_TARGET_NAMES:
        return None
    return LORA_FUSED_MEMBER_SLOTS.get(module_path[-1])


def _get_moe_ep_context() -> Tuple[int, int]:
    """Return `(moe_ep_size, moe_ep_rank)`, or `(1, 0)` if the MoE EP group
    is not initialized (hermetic tests or pure-TP launches)."""
    try:
        return get_parallel().moe_ep_size, get_parallel().moe_ep_rank
    except Exception:  # pragma: no cover - MoE EP group not initialized
        return 1, 0


def _get_moe_tp_context() -> Tuple[int, int]:
    """Return `(moe_tp_size, moe_tp_rank)`, or `(1, 0)` if the MoE TP group
    is not initialized. Under `--tp N --ep N` the outer attention TP group
    is consumed entirely by EP, leaving `moe_tp_size == 1`, so per-expert
    MoE weights are NOT sharded along their inner dim even though attention
    weights are."""
    try:
        return get_parallel().moe_tp_size, get_parallel().moe_tp_rank
    except Exception:  # pragma: no cover - MoE TP group not initialized
        return 1, 0


def _moe_runner_keeps_global_expert_ids() -> bool:
    """True if a supported LoRA runner keeps global expert IDs."""
    try:
        from sglang.srt.layers.moe.utils import get_moe_runner_backend

        b = get_moe_runner_backend()
        return (
            b.is_flashinfer_cutlass()
            or b.is_flashinfer_cutedsl()
            or b.is_flashinfer_trtllm()
            or b.is_flashinfer_trtllm_routed()
            or b.is_flashinfer_mxfp4()
            or b.is_hpc_ops()
        )
    except Exception:  # pragma: no cover - backend not initialized
        return False


def local_expert_range(base_model: torch.nn.Module) -> Optional[Tuple[int, int, int]]:
    """``(first, end, num_experts)`` of this rank's routed experts when the pool
    keys expert LoRA by local id, else None."""
    moe_ep_size, moe_ep_rank = _get_moe_ep_context()
    num_experts = LoRAMemoryPool._get_num_experts(base_model)
    if (
        moe_ep_size == 1
        or _moe_runner_keeps_global_expert_ids()
        or num_experts % moe_ep_size != 0
    ):
        return None
    num_local = num_experts // moe_ep_size
    return moe_ep_rank * num_local, (moe_ep_rank + 1) * num_local, num_experts


class LoRAMemoryPool:
    """Class for memory pool management of lora modules"""

    supports_dp_attention_overlap_loading = False

    def __init__(
        self,
        base_hf_config: AutoConfig,
        max_loras_per_batch: int,
        dtype: torch.dtype,
        max_lora_rank: int,
        target_modules: Set[str],
        base_model: torch.nn.Module,
        eviction_policy: str,
        lora_added_tokens_size: int,
        lora_layer_ids: Iterable[int],
        has_embed_tokens_lora: bool,
        has_lm_head_lora: bool,
        experts_shared_outer_loras: bool = False,
        strict_loading: bool = False,
        enable_lora_overlap_loading: bool = False,
        max_rank_spaced_layout: bool = False,
        lora_no_cpu_backup: bool = False,
    ):
        assert not (lora_no_cpu_backup and enable_lora_overlap_loading), (
            "--lora-no-cpu-backup drops the staged weights right after install, which overlap loading still reads"
        )
        self.lora_no_cpu_backup: bool = lora_no_cpu_backup
        self.invalid_uids: Set[str] = set()
        self.base_hf_config: AutoConfig = base_hf_config
        self.num_layer: int = base_hf_config.num_hidden_layers
        self.lora_layer_ids: frozenset[int] = frozenset(lora_layer_ids)
        self.has_embed_tokens_lora: bool = has_embed_tokens_lora
        self.has_lm_head_lora: bool = has_lm_head_lora
        self.max_loras_per_batch: int = max_loras_per_batch
        self.dtype: torch.dtype = dtype
        parallel = get_parallel()
        self.tp_size: int = parallel.tp_size
        self.tp_rank: int = parallel.tp_rank
        self.lora_added_tokens_size: int = lora_added_tokens_size
        self.max_lora_rank: int = max_lora_rank
        self.target_modules: Set[str] = target_modules
        self.experts_shared_outer_loras: bool = experts_shared_outer_loras
        self.strict_loading: bool = strict_loading
        self.enable_lora_overlap_loading: bool = enable_lora_overlap_loading
        # See BaseLoRABackend.uses_max_rank_spaced_lora_layout.
        self.max_rank_spaced_layout: bool = max_rank_spaced_layout
        self.pin_memory_available: bool = is_pin_memory_available()

        # Under EP with a Triton/DeepGEMM runner, `StandardDispatcher` remaps
        # global `topk_ids` -> local expert IDs before the MoE kernel, so
        # per-expert LoRA buffers must be sized and keyed by the local slice.
        # FlashInfer CUTLASS/CuteDSL/TRTLLM/MXFP4 keep global IDs, and an
        # uneven expert split (`num_experts % moe_ep_size != 0`, shouldn't
        # happen in practice) is also treated as globally-keyed so we don't
        # silently truncate experts.
        self.moe_ep_size, self.moe_ep_rank = _get_moe_ep_context()
        self.moe_use_local_expert_ids = local_expert_range(base_model) is not None

        # Per-expert MoE weights are sharded by `moe_tp_size`, NOT the outer
        # `tp_size`: `moe_tp_size = tp_size // ep_size // moe_dp_size`, so under
        # e.g. `--tp 4 --ep 4` each rank holds full-width expert weights
        # (`moe_tp_size == 1`). Sizing per-expert LoRA buffers by `tp_size`
        # here would yield a 4x-narrower inner dim than the adapter weight
        # (which MoE LoRA modules correctly skip-slice when
        # `moe_tp_size <= 1`), producing a shape-mismatch
        # assert during weight load.
        self.moe_tp_size, self.moe_tp_rank = _get_moe_tp_context()

        # Attention projections shard along the attention TP group, which
        # under attention DP is `attn_tp_size = tp_size // attn_dp_size`.
        # The corresponding LoRA wrappers slice weights by the base layer's
        # attn_tp-local rank, so the buffer shapes must match that shard.
        self.attn_tp_size: int = parallel.attn_tp_size

        # Initialize eviction policy
        self.eviction_policy = get_eviction_policy(eviction_policy)

        # Both A_buffer and B_buffer maps lora weight names to its buffer space.
        # Standard LoRA (3D): [num_loras, rank, hidden_dim]
        # MoE LoRA (4D): [num_loras, num_experts, rank, hidden_dim]
        # The dimensionality is determined by the module type (MoE vs standard)
        # None for layers with no LoRA modules on this rank,
        # e.g. other PP stages' layers.
        self.A_buffer: Dict[str, List[Optional[torch.Tensor]]] = {}
        self.B_buffer: Dict[str, List[Optional[torch.Tensor]]] = {}

        self.embedding_A_buffer: Dict[str, torch.Tensor] = {}
        self.embedding_B_buffer: Dict[str, torch.Tensor] = {}

        self.lm_head_A_buffer: Dict[str, torch.Tensor] = {}
        self.lm_head_B_buffer: Dict[str, torch.Tensor] = {}
        self.new_embeddings_buffer: Dict[str, torch.Tensor] = {}

        self.embedding_dim: int = self.base_hf_config.hidden_size

        # Lora uid -> buffer idx in memory pool
        self.uid_to_buffer_id: Dict[Optional[str], int] = {}

        # Buffer idx -> lora uid in memory pool
        # All uids are initialized as `EmptySlot` for empty buffer slots
        # Here we don't initialize to None since None is a valid uid
        self.buffer_id_to_uid: List[Union[str, None, EmptySlot]] = [
            EMPTY_SLOT
        ] * self.max_loras_per_batch

        # Cache lm_head shard_indices from the base model so that buffer
        # allocation uses the same sharding as the base ParallelLMHead layer.
        self.lm_head_shard_indices = None
        if "lm_head" in target_modules and self.tp_size > 1:
            from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

            for _, module in base_model.named_modules():
                if isinstance(module, ParallelLMHead):
                    self.lm_head_shard_indices = module.shard_indices
                    break

        self.init_buffers(base_model)

    def can_support(self, config: Union[LoRAConfig, Iterable[LoRAConfig]]) -> bool:
        """
        Check if the memory pool can support the given LoRA adapters.
        """

        def _can_support(config: LoRAConfig) -> bool:
            """
            Check if the memory pool can support a single LoRA adapter.
            """
            if config.r > self.max_lora_rank:
                return False
            if config.lora_added_tokens_size > self.lora_added_tokens_size:
                return False
            target_module_names = get_normalized_target_modules(
                config.target_modules, base_model=self.base_model
            )
            if "all" in target_module_names:
                return True
            return target_module_names.issubset(self.target_modules)

        if isinstance(config, LoRAConfig):
            return _can_support(config)
        else:
            return all(_can_support(x) for x in config)

    def is_moe_module(self, module_name: str) -> bool:
        """Check if module is part of MoE experts."""
        return "moe" in module_name

    @staticmethod
    def is_shared_moe_module(module_name: str) -> bool:
        """Whether this buffer belongs to the shared-expert MoE namespace."""
        return module_name.endswith("_shared_moe")

    def _effective_tp_size(self, module_name: str) -> int:
        """TP width the module's weights are actually sharded along: routed
        MoE experts shard by `moe_tp_size` (shared experts by the outer
        `tp_size` at EP=1), attention projections by `attn_tp_size` (smaller
        than the outer `tp_size` under attention DP), everything
        else by the outer `tp_size`."""
        if self.is_moe_module(module_name) and not self.is_shared_moe_module(
            module_name
        ):
            return self.moe_tp_size
        if module_name in ATTN_TP_LORA_MODULE_NAMES:
            return self.attn_tp_size
        return self.tp_size

    def _dense_linear(
        self, module_name: str, base_model: torch.nn.Module, layer_idx: int
    ) -> Optional[torch.nn.Module]:
        """The base linear named ``module_name`` in decoder layer ``layer_idx``, if any."""
        linears = getattr(self, "_dense_linears", None)
        if linears is None:
            linears = {}
            for name, module in base_model.named_modules():
                layer_id = get_layer_id(name)
                base_layer = unwrap_lora_layer(module)
                if layer_id is not None and (
                    hasattr(base_layer, "input_size_per_partition")
                    or hasattr(base_layer, "output_partition_sizes")
                ):
                    linears.setdefault((name.rsplit(".", 1)[-1], layer_id), base_layer)
            self._dense_linears = linears
        return linears.get((module_name, layer_idx))

    def _dense_local_dim(
        self,
        module_name: str,
        base_model: torch.nn.Module,
        layer_idx: int,
        axis: str,
    ) -> Optional[int]:
        """Per-rank LoRA width of a dense linear along ``axis``, read from its base layer."""
        if module_name in ATTN_TP_LORA_MODULE_NAMES or self.is_moe_module(module_name):
            return None
        base_layer = self._dense_linear(module_name, base_model, layer_idx)
        if base_layer is None:
            return None
        if axis == "input":
            return getattr(base_layer, "input_size_per_partition", None)
        partitions = getattr(base_layer, "output_partition_sizes", None)
        if not partitions:
            return None
        return sum(partitions[: get_stacked_multiply(module_name, base_model)])

    @staticmethod
    def _get_num_experts(base_model: torch.nn.Module) -> int:
        cfg = base_model.config
        if hasattr(cfg, "get_text_config"):
            cfg = cfg.get_text_config()
        return (
            getattr(cfg, "num_experts", None)
            or getattr(cfg, "num_local_experts", None)
            or getattr(cfg, "n_routed_experts", None)
            or 1
        )

    @staticmethod
    def _get_num_shared_experts(base_model: torch.nn.Module) -> int:
        cfg = base_model.config
        if hasattr(cfg, "get_text_config"):
            cfg = cfg.get_text_config()
        return getattr(cfg, "n_shared_experts", 0) or 1

    @staticmethod
    def _has_shared_fused_moe(base_model: torch.nn.Module) -> bool:
        """Whether shared experts require their own MoE LoRA pool namespace."""
        return any(
            getattr(m, "is_shared_fused_moe", False) for m in base_model.modules()
        )

    @staticmethod
    def _get_dense_module_layer_ids(
        base_model: torch.nn.Module, module_name: str
    ) -> Set[int]:
        """Decoder layers containing this linear outside the fused experts."""
        from sglang.srt.layers.linear import LinearBase

        return {
            layer_id
            for name, module in base_model.named_modules()
            if name.endswith(f".{module_name}")
            and (layer_id := get_layer_id(name)) is not None
            and isinstance(unwrap_lora_layer(module), LinearBase)
        }

    @staticmethod
    def _has_moe_module(base_model: torch.nn.Module) -> bool:
        # Config-only detection isn't reliable: some dense configs (e.g.
        # `Qwen3_5TextConfig`) inherit `num_experts > 1` from an MoE parent.
        # Walk the loaded model for an actual FusedMoE instance before we
        # commit to allocating 4D per-expert LoRA buffers.
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        # experts the model keeps out of LoRA are never wrapped, so they get no buffers
        should_apply_lora = getattr(base_model, "should_apply_lora", None)
        return any(
            isinstance(module, FusedMoE)
            # init_lora_modules() runs first, so wrapped experts sit at `<name>.base_layer`
            and (
                should_apply_lora is None
                or should_apply_lora(name.removesuffix(".base_layer"))
            )
            for name, module in base_model.named_modules()
        )

    @staticmethod
    def _get_fused_shared_moe(base_model: torch.nn.Module, layer_idx: int):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        return next(
            (
                module
                for module in base_model.modules()
                if isinstance(module, FusedMoE)
                and module.layer_id == layer_idx
                and module.num_fused_shared_experts > 0
            ),
            None,
        )

    def _get_moe_pool_expert_dim(self, base_model, layer_idx):
        fused_moe = self._get_fused_shared_moe(base_model, layer_idx)
        if fused_moe is None:
            return self._get_num_local_experts(base_model)
        assert not self.experts_shared_outer_loras, (
            "fused shared experts require per-expert LoRA factors"
        )
        assert self.moe_use_local_expert_ids or (
            fused_moe.num_experts
            == fused_moe._num_global_routed + fused_moe.num_fused_shared_experts
        ), "LoRA does not support global IDs with per-rank fused shared slots"
        return (
            fused_moe.num_local_experts
            if self.moe_use_local_expert_ids
            else fused_moe.num_experts
        )

    def _get_num_local_experts(self, base_model: torch.nn.Module) -> int:
        """Resident factor count; new MoE LoRA providers use EP-local factors."""
        total = self._get_num_experts(base_model)
        if not self.moe_use_local_expert_ids:
            return total
        return total // self.moe_ep_size

    def _global_to_local_expert_id(self, global_eid: int) -> Optional[int]:
        """Map a global expert id to this rank's local id, or `None` if
        the expert is not owned by this rank. Pass-through when buffers
        are globally-keyed."""
        if not self.moe_use_local_expert_ids:
            return global_eid
        local = global_eid - self.moe_ep_rank * self._num_experts_local
        return local if 0 <= local < self._num_experts_local else None

    def _iter_local_expert_weights(
        self,
        weights: Union[torch.Tensor, Dict[int, torch.Tensor]],
        cache_keys: Union[str, Dict[int, str]],
        *,
        localize: bool = True,
        fused_moe=None,
    ) -> Iterator[Tuple[int, torch.Tensor, str]]:
        """Yield `(expert_id, weight, cache_key)` triples for MoE LoRA A/B weights.

        By default global IDs are filtered and remapped to this rank. Set
        ``localize=False`` for replicated shared-expert weights.
        """
        if isinstance(weights, dict):
            assert isinstance(cache_keys, dict)
            for gid, w in weights.items():
                if fused_moe is not None and localize and self.moe_use_local_expert_ids:
                    lid = fused_moe._map_global_expert_id_to_local_expert_id(gid)
                    if lid < 0:
                        continue
                else:
                    lid = self._global_to_local_expert_id(gid) if localize else gid
                if lid is not None:
                    yield lid, w, cache_keys[gid]
            return

        if isinstance(weights, torch.Tensor) and weights.dim() == 3:
            assert isinstance(cache_keys, str)
            total = weights.shape[0]
            if self.moe_use_local_expert_ids and localize:
                start = self.moe_ep_rank * self._num_experts_local
                # LoRAAdapter keeps only this rank's experts of a routed stack.
                offset = 0 if total == self._num_experts_local else start
                count = max(0, min(self._num_experts_local, total - offset))
            else:
                start = offset = 0
                count = total
            for i in range(count):
                yield (
                    i,
                    weights[offset + i],
                    append_cache_key_suffix(cache_keys, f"expert{start + i}"),
                )
            return

        raise TypeError(
            f"Expected dict or 3D torch.Tensor, got {type(weights).__name__}."
        )

    def _get_standard_shape(
        self,
        module_name: str,
        base_model: torch.nn.Module,
        max_lora_dim: int,
        layer_idx: int,
    ) -> Tuple[int]:
        """Get 3D shape for standard (non-MoE) modules."""
        input_dim, _ = get_hidden_dim(
            module_name, self.base_hf_config, base_model, layer_idx
        )
        c = get_stacked_multiply(module_name, base_model)
        if self.tp_size > 1 and module_name in ROW_PARALLELISM_LINEAR_LORA_NAMES:
            input_dim = divide(input_dim, self.tp_size)
        return (self.max_loras_per_batch, max_lora_dim * c, input_dim)

    def get_lora_A_shape(
        self,
        module_name: str,
        base_model: torch.nn.Module,
        max_lora_dim: int,
        layer_idx: int,
    ) -> Tuple[int]:
        """
        Get shape for LoRA A weights. Automatically returns 3D or 4D based on module type.

        Returns:
            - Standard: [num_loras, rank, hidden_dim]
            - MoE: [num_loras, num_experts, rank, hidden_dim]
        """
        input_dim, _ = get_hidden_dim(
            module_name, self.base_hf_config, base_model, layer_idx
        )
        c = get_stacked_multiply(module_name, base_model)
        effective_tp_size = self._effective_tp_size(module_name)
        if (
            module_name in ROW_PARALLELISM_LINEAR_LORA_NAMES
            and module_name not in REPLICATED_LINEAR_LORA_NAMES
        ):
            local_dim = self._dense_local_dim(
                module_name, base_model, layer_idx, "input"
            )
            if local_dim is not None:
                input_dim = local_dim
            elif effective_tp_size > 1:
                input_dim = divide(input_dim, effective_tp_size)

        if self.is_moe_module(module_name):
            if self.is_shared_moe_module(module_name):
                expert_dim = self._get_num_shared_experts(base_model)
            else:
                expert_dim = self._get_moe_pool_expert_dim(base_model, layer_idx)
            if self.experts_shared_outer_loras and module_name in (
                "gate_up_proj_moe",
                "gate_up_proj_shared_moe",
            ):
                expert_dim = 1
            return (
                self.max_loras_per_batch,
                expert_dim,
                max_lora_dim * c,
                input_dim,
            )
        else:
            return (self.max_loras_per_batch, max_lora_dim * c, input_dim)

    def get_embedding_lora_A_shape(
        self,
        module_name: str,
        base_model: torch.nn.Module,
        max_lora_dim: int,
        layer_idx: int,
    ) -> Tuple[int]:
        input_dim, _ = get_hidden_dim(
            module_name, self.base_hf_config, base_model, 0, self.lora_added_tokens_size
        )
        # Embedding LoRA A is kept unsharded (full vocab) across TP ranks.
        # Each rank does a full lookup; no vocab-dimension splitting needed.
        return (
            self.max_loras_per_batch,
            max_lora_dim,
            input_dim,
        )

    def _column_parallel_lora_b_per_rank_dim(
        self,
        module_name: str,
        total_output_dim: int,
        effective_tp_size: int,
    ) -> int:
        """Per-rank LoRA B output dim for column-parallel modules.

        For most modules this is just an even split. For ``qkv_proj`` when
        ``effective_tp_size > num_key_value_heads``, the underlying
        :class:`QKVParallelLinear` *replicates* each KV head across
        ``tp_size // num_kv_heads`` ranks instead of dividing further, so
        each rank owns ``head_dim`` of K/V (not ``head_dim * num_kv_heads
        / tp_size``). A naive ``divide(total, tp_size)`` undersizes the
        buffer and produces a shape mismatch when the
        :meth:`QKVParallelLinearWithLoRA.slice_lora_b_weights` slice runs.
        """
        if module_name not in ("qkv_proj", "wqkv"):
            return divide(total_output_dim, effective_tp_size)

        cfg = self.base_hf_config
        if hasattr(cfg, "get_text_config"):
            cfg = cfg.get_text_config()
        num_kv_heads = getattr(cfg, "num_key_value_heads", None)
        if num_kv_heads is None or num_kv_heads >= effective_tp_size:
            return divide(total_output_dim, effective_tp_size)

        head_dim = getattr(cfg, "head_dim", None) or (
            cfg.hidden_size // cfg.num_attention_heads
        )
        kv_dim_total = 2 * num_kv_heads * head_dim
        q_dim_total = total_output_dim - kv_dim_total
        q_per_rank = divide(q_dim_total, effective_tp_size)
        return q_per_rank + 2 * head_dim

    def get_lora_B_shape(
        self,
        module_name: str,
        base_model: torch.nn.Module,
        max_lora_dim: int,
        layer_idx: int,
    ) -> Tuple[int]:
        """
        Get shape for LoRA B weights. Automatically returns 3D or 4D based on module type.

        Returns:
            - Standard: [num_loras, output_dim, rank]
            - MoE: [num_loras, num_experts, output_dim, rank]
        """
        _, output_dim = get_hidden_dim(
            module_name, self.base_hf_config, base_model, layer_idx
        )
        # Same sharding rule as get_lora_A_shape above.
        effective_tp_size = self._effective_tp_size(module_name)
        if (
            module_name not in ROW_PARALLELISM_LINEAR_LORA_NAMES
            and module_name not in REPLICATED_LINEAR_LORA_NAMES
        ):
            local_dim = self._dense_local_dim(
                module_name, base_model, layer_idx, "output"
            )
            if local_dim is not None:
                output_dim = local_dim
            elif effective_tp_size > 1:
                output_dim = self._column_parallel_lora_b_per_rank_dim(
                    module_name, output_dim, effective_tp_size
                )

        # Check if MoE module and return appropriate shape
        if self.is_moe_module(module_name):
            if self.is_shared_moe_module(module_name):
                expert_dim = self._get_num_shared_experts(base_model)
            else:
                expert_dim = self._get_moe_pool_expert_dim(base_model, layer_idx)
            if self.experts_shared_outer_loras and module_name in (
                "down_proj_moe",
                "down_proj_shared_moe",
            ):
                expert_dim = 1
            return (self.max_loras_per_batch, expert_dim, output_dim, max_lora_dim)
        else:
            return (self.max_loras_per_batch, output_dim, max_lora_dim)

    def get_embedding_lora_B_shape(
        self,
        module_name: str,
        base_model: torch.nn.Module,
        max_lora_dim: int,
        layer_idx: int,
    ) -> Tuple[int]:
        _, output_dim = get_hidden_dim(
            module_name, self.base_hf_config, base_model, 0, self.lora_added_tokens_size
        )
        # lm_head is column-parallel so B is sharded; embed_tokens B stays
        # unsharded (base output is all-reduced to full embed_dim).
        if module_name == "lm_head":
            output_dim = get_lm_head_lora_b_shard_size(
                output_dim,
                shard_indices=self.lm_head_shard_indices,
            )
        return (
            self.max_loras_per_batch,
            output_dim,
            max_lora_dim,
        )

    def init_buffers(self, base_model: torch.nn.Module):
        self.base_model = base_model
        device = next(base_model.parameters()).device

        # Cached once so the per-expert load path doesn't re-walk the HF
        # config for every adapter.
        self._num_experts_local: int = self._get_num_local_experts(base_model)
        dense_layer_ids = {
            name: self._get_dense_module_layer_ids(base_model, name)
            for name in self.target_modules & {"gate_up_proj", "down_proj"}
        }

        def alloc_per_layer(
            module_key: str,
            get_lora_shape_fn: Callable[[str, torch.nn.Module, int, int], Tuple[int]],
            layer_ids: Optional[Set[int]] = None,
        ) -> List[Optional[torch.Tensor]]:
            return [
                (
                    torch.zeros(
                        get_lora_shape_fn(
                            module_key, base_model, self.max_lora_rank, idx
                        ),
                        dtype=self.dtype,
                        device=device,
                    )
                    if idx in self.lora_layer_ids
                    and (layer_ids is None or idx in layer_ids)
                    else None
                )
                for idx in range(self.num_layer)
            ]

        def init_buffer(
            buffer: Dict[str, List[Optional[torch.Tensor]]],
            target_modules: Set[str],
            get_lora_shape_fn: Callable[[str, torch.nn.Module, int, int], Tuple[int]],
        ):
            cfg = base_model.config
            if hasattr(cfg, "get_text_config"):
                cfg = cfg.get_text_config()
            has_shared_experts = (
                getattr(cfg, "shared_expert_intermediate_size", 0) or 0
            ) > 0 or (shared_experts_count(cfg) or 0) > 0
            has_moe = self._has_moe_module(base_model)

            # Shape functions automatically handle both 3D (standard) and 4D (MoE)
            target_modules = target_modules - set(EMBEDDING_NAMES)
            for module_name in target_modules:
                if module_name.endswith("_moe"):
                    # The routed experts' target module; allocated with its projection.
                    continue
                # Special handling for ambiguous target modules that can be in different contexts
                ambiguous_modules = {"gate_up_proj", "down_proj"}
                if module_name in ambiguous_modules and has_moe:
                    # Hybrid models also need 3D buffers for their dense MLPs.
                    layer_ids = (
                        None if has_shared_experts else dense_layer_ids[module_name]
                    )
                    if layer_ids is None or layer_ids:
                        buffer[module_name] = alloc_per_layer(
                            module_name, get_lora_shape_fn, layer_ids
                        )

                    # MoE expert version (4D): for routed experts,
                    # and for fused shared experts that occupy an expert slot.
                    moe_key = f"{module_name}_moe"
                    if moe_key in target_modules or any(
                        self._get_fused_shared_moe(base_model, idx) is not None
                        for idx in range(self.num_layer)
                    ):
                        buffer[moe_key] = alloc_per_layer(moe_key, get_lora_shape_fn)
                        for idx, moe_buffer in enumerate(buffer[moe_key]):
                            if moe_buffer is None:
                                continue
                            fused_moe = self._get_fused_shared_moe(base_model, idx)
                            if fused_moe is not None:
                                num_experts = (
                                    fused_moe.num_local_experts
                                    if self.moe_use_local_expert_ids
                                    else fused_moe.num_experts
                                )
                                assert moe_buffer.shape[1] == num_experts, (
                                    "LoRA/base expert layout mismatch"
                                )

                    # Shared-expert MoE version (4D, separate sink namespace).
                    if self._has_shared_fused_moe(base_model):
                        shared_moe_key = f"{module_name}_shared_moe"
                        buffer[shared_moe_key] = alloc_per_layer(
                            shared_moe_key, get_lora_shape_fn
                        )
                else:
                    # Standard allocation for unambiguous modules
                    buffer[module_name] = alloc_per_layer(
                        module_name, get_lora_shape_fn
                    )

        def init_embedding_buffer(
            buffer: Dict[str, torch.Tensor],
            target_modules: Set[str],
            get_lora_shape_fn: Callable[[int], Tuple[int]],
        ):
            target_modules = target_modules & set(EMBEDDING_NAMES)
            for module_name in target_modules:
                buffer[module_name] = torch.zeros(
                    get_lora_shape_fn(
                        module_name,
                        base_model,
                        self.max_lora_rank,
                        0,
                    ),
                    dtype=self.dtype,
                    device=device,
                )

        if self.lora_added_tokens_size > 0 and self.has_embed_tokens_lora:
            self.new_embeddings_buffer["input_embeddings"] = torch.zeros(
                (
                    self.max_loras_per_batch,
                    self.lora_added_tokens_size,
                    self.embedding_dim,
                ),
                dtype=self.dtype,
                device=device,
            )

        if self.has_embed_tokens_lora:
            init_embedding_buffer(
                self.embedding_A_buffer,
                self.target_modules,
                self.get_embedding_lora_A_shape,
            )

            init_embedding_buffer(
                self.embedding_B_buffer,
                self.target_modules,
                self.get_embedding_lora_B_shape,
            )

        if self.has_lm_head_lora:
            init_embedding_buffer(
                self.lm_head_A_buffer,
                self.target_modules,
                self.get_embedding_lora_A_shape,
            )

            init_embedding_buffer(
                self.lm_head_B_buffer,
                self.target_modules,
                self.get_embedding_lora_B_shape,
            )

        init_buffer(
            self.A_buffer,
            self.target_modules,
            self.get_lora_A_shape,
        )

        init_buffer(
            self.B_buffer,
            self.target_modules,
            self.get_lora_B_shape,
        )

    def _get_maybe_cached_weight_for_transfer(
        self,
        pinned_weight_store: Dict[str, torch.Tensor],
        cache_key: str,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        if (
            not self.pin_memory_available
            or weight.device.type != "cpu"
            or weight.is_pinned()
        ):
            return weight

        if not self.enable_lora_overlap_loading:
            return weight.pin_memory()

        cached_weight = pinned_weight_store.get(cache_key)
        if cached_weight is None:
            cached_weight = weight.pin_memory()
            pinned_weight_store[cache_key] = cached_weight
        elif cached_weight.shape != weight.shape or cached_weight.dtype != weight.dtype:
            raise ValueError(
                f"LoRA pinned weight cache key collision for {cache_key!r}: "
                f"cached shape={cached_weight.shape}, dtype={cached_weight.dtype}; "
                f"new shape={weight.shape}, dtype={weight.dtype}."
            )

        return cached_weight

    def prepare_lora_batch(
        self,
        cur_uids: Set[Optional[str]],
        lora_adapters: Dict[str, LoRAAdapter],
        lora_modules: List[Dict[str, torch.nn.Module]],
        lora_refs: Dict[str, LoRARef],
        lora_embed_tokens_module: Optional[BaseLayerWithLoRA],
        lora_lm_head_module: Optional[BaseLayerWithLoRA],
    ):
        self.check_valid()
        # Python hash seeds differ by TP process; slot and LRU updates must not.
        ordered_uids = sorted(cur_uids, key=lambda uid: (uid is not None, uid or ""))

        def get_available_buffer_slot():
            # 1. Prioritize empty slots
            for buffer_id in range(self.max_loras_per_batch):
                if self.buffer_id_to_uid[buffer_id] == EMPTY_SLOT:
                    return buffer_id

            # 2. Memory pool is full, need to evict using policy
            candidates = set()

            for buffer_id in range(self.max_loras_per_batch):
                uid = self.buffer_id_to_uid[buffer_id]

                # Skip if this adapter is needed by current batch
                if uid in cur_uids:
                    continue

                # Skip if this adapter is pinned
                if uid is not None:
                    lora_ref = lora_refs.get(uid)
                    if lora_ref and lora_ref.pinned:
                        continue

                candidates.add(uid)

            if not candidates:
                raise ValueError(
                    "No available buffer slots found. Please ensure the number of active (pinned) loras is less than max_loras_per_batch."
                )

            # Prefer evicting LoRA adapters over the base model (None).
            # Only evict None when the batch consists entirely of LoRA requests
            # and no other adapters can be evicted.
            non_none_candidates = candidates - {None}
            if non_none_candidates:
                # Prioritize evicting actual LoRA adapters
                candidates_to_use = non_none_candidates
            else:
                # Only None is available for eviction (batch is all LoRA requests)
                candidates_to_use = candidates

            # Select victim using eviction policy
            victim_uid = self.eviction_policy.select_victim(candidates_to_use)
            if victim_uid is not None and self.lora_no_cpu_backup:
                raise RuntimeError(
                    f"Refusing to evict LoRA adapter '{victim_uid}': --lora-no-cpu-backup dropped its "
                    "staged weights after installation, so it could never be reloaded. Increase "
                    "--max-loras-per-batch."
                )

            # Evict the selected victim
            victim_buffer_id = self.uid_to_buffer_id[victim_uid]
            self.uid_to_buffer_id.pop(victim_uid)
            self.eviction_policy.remove(victim_uid)
            self.buffer_id_to_uid[victim_buffer_id] = EMPTY_SLOT
            logger.debug(
                f"Evicting LoRA {victim_uid} from buffer slot {victim_buffer_id}."
            )
            return victim_buffer_id

        # Mark all adapters in current batch as used (for LRU tracking)
        for uid in ordered_uids:
            self.eviction_policy.mark_used(uid)

        for uid in ordered_uids:
            if uid not in self.uid_to_buffer_id:
                buffer_id = get_available_buffer_slot()
                lora_adapter = lora_adapters.get(uid, None)
                self.load_lora_weight_to_buffer(
                    uid,
                    buffer_id,
                    lora_adapter,
                    lora_modules,
                    lora_embed_tokens_module,
                    lora_lm_head_module,
                )
                self.uid_to_buffer_id[uid] = buffer_id
                self.buffer_id_to_uid[buffer_id] = uid
                if self.lora_no_cpu_backup and lora_adapter is not None:
                    lora_adapter.release_staged_weights()

    def check_valid(self):
        if self.invalid_uids:
            raise RuntimeError(
                f"LoRA adapters {sorted(self.invalid_uids)} have incomplete GPU installs; "
                "refusing inference. This terminates the scheduler; restart the engine."
            )

    def install_streamed_adapter(
        self,
        uid: str,
        lora_adapter: LoRAAdapter,
        lora_modules: List[Dict[str, torch.nn.Module]],
        lora_embed_tokens_module: Optional[BaseLayerWithLoRA],
        lora_lm_head_module: Optional[BaseLayerWithLoRA],
    ) -> None:
        """Validate a streamed adapter before overwriting its only resident copy."""
        if uid in self.uid_to_buffer_id:
            buffer_id = self.uid_to_buffer_id[uid]
        elif EMPTY_SLOT in self.buffer_id_to_uid:
            buffer_id = self.buffer_id_to_uid.index(EMPTY_SLOT)
        elif None in self.uid_to_buffer_id:
            buffer_id = self.uid_to_buffer_id[None]
        else:
            raise RuntimeError(
                f"No free LoRA memory pool slot for streamed adapter '{uid}'; "
                "--lora-no-cpu-backup cannot evict, increase --max-loras-per-batch."
            )
        load_args = (
            uid,
            buffer_id,
            lora_adapter,
            lora_modules,
            lora_embed_tokens_module,
            lora_lm_head_module,
        )
        self.load_lora_weight_to_buffer(*load_args, validate_only=True)

        # No backup exists: a failed write must block inference until a complete reload.
        self.invalid_uids.add(uid)
        if self.buffer_id_to_uid[buffer_id] is None:
            del self.uid_to_buffer_id[None]
            self.eviction_policy.remove(None)
        self.uid_to_buffer_id[uid] = buffer_id
        self.buffer_id_to_uid[buffer_id] = uid
        self.load_lora_weight_to_buffer(*load_args)
        device = next(self.base_model.parameters()).device
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        self.eviction_policy.mark_used(uid)
        lora_adapter.release_staged_weights()
        self.invalid_uids.remove(uid)

    def _clear_buffer_slot_for_base(self, buffer_id: int) -> None:
        """Make an evicted slot safe for graph-captured base-model replay."""
        for buffers in (*self.A_buffer.values(), *self.B_buffer.values()):
            for tensor in buffers:
                if tensor is not None:
                    tensor[buffer_id].zero_()
        for buffers in (
            self.embedding_A_buffer,
            self.embedding_B_buffer,
            self.lm_head_A_buffer,
            self.lm_head_B_buffer,
            self.new_embeddings_buffer,
        ):
            for tensor in buffers.values():
                tensor[buffer_id].zero_()

    def remove_lora(self, uid: str) -> Optional[int]:
        """Remove a resident adapter and return its cleared pool slot."""
        buffer_id = self.uid_to_buffer_id.get(uid)
        if buffer_id is None:
            self.invalid_uids.discard(uid)
            return None

        self._clear_buffer_slot_for_base(buffer_id)
        del self.uid_to_buffer_id[uid]
        self.buffer_id_to_uid[buffer_id] = EMPTY_SLOT
        self.eviction_policy.remove(uid)
        self.invalid_uids.discard(uid)
        return buffer_id

    def load_lora_weight_to_buffer(
        self,
        uid: str,
        buffer_id: int,
        lora_adapter: LoRAAdapter,
        lora_modules: List[Dict[str, torch.nn.Module]],
        lora_embed_tokens_module: Optional[BaseLayerWithLoRA],
        lora_lm_head_module: Optional[BaseLayerWithLoRA],
        *,
        validate_only: bool = False,
    ):
        def load_lora_weight_tensor(
            buffer_view: torch.Tensor, weight: Optional[torch.Tensor]
        ):
            if weight is not None:
                assert buffer_view.shape == weight.shape, (
                    f"LoRA buffer shape {buffer_view.shape} does not match weight shape {weight.shape}."
                )
            if validate_only:
                return
            if weight is None:
                buffer_view.zero_()
            else:
                copy_weight_into_buffer(buffer_view, weight)

        if uid is None:
            assert not validate_only
            self._clear_buffer_slot_for_base(buffer_id)
            return

        assert lora_adapter is not None
        lora_rank = lora_adapter.config.r

        # Pre-validate weight names against target modules across all layers
        # and embedding weights.  This catches mismatches before any GPU
        # buffers are mutated.
        skipped_weight_names: set = set()
        matched_modules: set = set()
        all_weight_names: list = []
        for layer in lora_adapter.layers:
            all_weight_names.extend(layer.weights.keys())
        if lora_adapter.embedding_layers:
            all_weight_names.extend(lora_adapter.embedding_layers.keys())
        for name in all_weight_names:
            fused_member = _fused_member_slot(name)
            if fused_member is not None and fused_member[0] in self.target_modules:
                matched_modules.add(fused_member[0])
                continue
            try:
                target_module = get_target_module_name(name, self.target_modules)
                matched_modules.add(target_module)
            except ValueError:
                skipped_weight_names.add(name)
        if matched_modules:
            logger.info(
                "LoRA adapter '%s': loaded weights for target modules %s.",
                uid,
                sorted(matched_modules),
            )
        if skipped_weight_names:
            msg = (
                f"LoRA adapter '{uid}': {len(skipped_weight_names)} weight(s) "
                f"skipped because they did not match any target module in "
                f"{sorted(self.target_modules)}. Skipped weights: "
                f"{sorted(skipped_weight_names)}. This likely indicates a "
                f"mismatch between the adapter's target modules and the base "
                f"model architecture."
            )
            if self.strict_loading:
                raise ValueError(msg)
            else:
                logger.warning(msg)

        if self.max_rank_spaced_layout:
            # The kernels contract over the full max_lora_rank, so rank tails left
            # by an evicted higher-rank adapter must not survive into this slot.
            self._clear_buffer_slot_for_base(buffer_id)

        for layer_id in range(self.num_layer):
            layer = lora_adapter.layers[layer_id]
            layer_weights = layer.weights
            pinned_layer_weights = layer.pinned_weights
            cur_layer_modules = lora_modules[layer_id]
            has_shared_moe_module = any(
                getattr(
                    getattr(module, "base_layer", module), "is_shared_fused_moe", False
                )
                for module in cur_layer_modules.values()
            )
            # - Standard: module_name -> torch.Tensor
            # - MoE: module_name -> Dict[expert_id -> torch.Tensor]
            temp_A_buffer: Dict[str, Union[torch.Tensor, Dict[int, torch.Tensor]]] = {
                target_module: None for target_module in self.A_buffer
            }
            temp_B_buffer: Dict[str, Union[torch.Tensor, Dict[int, torch.Tensor]]] = {
                target_module: None for target_module in self.B_buffer
            }
            temp_A_cache_keys: Dict[str, Optional[Union[str, Dict[int, str]]]] = {
                target_module: None for target_module in self.A_buffer
            }
            temp_B_cache_keys: Dict[str, Optional[Union[str, Dict[int, str]]]] = {
                target_module: None for target_module in self.B_buffer
            }

            fused_member_modules = self._fused_member_modules(cur_layer_modules)
            # fused module -> {(side, slot): (member weight, cache key)}
            temp_member_weights: Dict[
                str, Dict[Tuple[str, int], Tuple[torch.Tensor, str]]
            ] = {target_module: {} for target_module in fused_member_modules}

            fused_moe = self._get_fused_shared_moe(self.base_model, layer_id)
            for name, weights in layer_weights.items():
                cache_name = name
                if fused_moe is not None and re.search(r"\.shared_experts?\.", name):
                    assert fused_moe.num_fused_shared_experts == 1
                    assert weights.dim() == 2
                    name = re.sub(
                        r"\.shared_experts?\.",
                        f".experts.{fused_moe._num_global_routed}.",
                        name,
                    )
                fused_member = _fused_member_slot(name)
                if fused_member is not None and fused_member[0] in fused_member_modules:
                    # PEFT may ship an untrained member as a zero-element placeholder.
                    if weights.numel() == 0:
                        continue
                    fused_module, slot = fused_member
                    side = "A" if "lora_A" in name else "B"
                    temp_member_weights[fused_module][(side, slot)] = (
                        weights,
                        cache_name,
                    )
                    continue
                if fused_member is not None and not any(
                    target in name for target in self.target_modules
                ):
                    # A member of a fused module this layer lacks (e.g. q_proj on a linear-attention
                    # layer) is not loaded, as a weight for any absent module is not.
                    continue
                target_module = get_target_module_name(name, self.target_modules)

                # Check if this is an MoE weight (has expert index in name)
                expert_match = re.search(r"experts\.(\d+)\.", name)
                is_shared_expert = re.search(r"\.shared_experts?\.", name) is not None
                shared_moe_target = f"{target_module}_shared_moe"

                if is_shared_expert and (
                    weights.dim() == 3
                    or (has_shared_moe_module and shared_moe_target in temp_A_buffer)
                ):
                    # Keep sink experts separate from routed experts for both
                    # packed 3D weights and named per-expert 2D weights.
                    target_module = shared_moe_target
                    if expert_match:
                        if temp_A_buffer[target_module] is None:
                            temp_A_buffer[target_module] = {}
                            temp_B_buffer[target_module] = {}
                            temp_A_cache_keys[target_module] = {}
                            temp_B_cache_keys[target_module] = {}
                        expert_id = int(expert_match.group(1))
                        if "lora_A" in name:
                            temp_A_buffer[target_module][expert_id] = weights
                            temp_A_cache_keys[target_module][expert_id] = cache_name
                        else:
                            temp_B_buffer[target_module][expert_id] = weights
                            temp_B_cache_keys[target_module][expert_id] = cache_name
                    elif "lora_A" in name:
                        temp_A_buffer[target_module] = weights
                        temp_A_cache_keys[target_module] = cache_name
                    else:
                        temp_B_buffer[target_module] = weights
                        temp_B_cache_keys[target_module] = cache_name
                elif is_shared_expert and expert_match:
                    # Without a shared-MoE destination, "shared_experts.<id>."
                    # would match "experts.<id>." and overwrite routed weights.
                    raise ValueError(
                        f"Cannot load LoRA weight {name!r}: layer {layer_id} has no "
                        "matching target for indexed shared-expert weights."
                    )
                elif expert_match:
                    # Per-expert MoE weight — 2D tensors, one per expert.
                    # Init A and B INDEPENDENTLY (both buffer and cache_keys). Under
                    # ``experts_shared_outer_loras`` one side of a projection is a
                    # shared 3D Tensor (set by the dim()==3 branch below) and the
                    # other is this per-expert dict: fc1 = shared A + per-expert B,
                    # fc2 = the opposite. The old coupled init keyed every dict off
                    # ``temp_A_buffer is None``, which either left the per-expert
                    # side's cache_keys as None (-> TypeError at
                    # ``[expert_id] = name``) or clobbered the shared side the 3D
                    # branch already populated. So each side now guards its own
                    # buffer + cache_keys and never touches the other side.
                    target_module = target_module + "_moe"
                    expert_id = int(expert_match.group(1))
                    if "lora_A" in name:
                        assert not isinstance(
                            temp_A_buffer[target_module], torch.Tensor
                        ), (
                            f"{target_module} lora_A already holds a shared-outer 3D "
                            f"tensor but also got per-expert weight '{name}'; a "
                            f"projection side must use one layout, not both."
                        )
                        if temp_A_buffer[target_module] is None:
                            temp_A_buffer[target_module] = {}
                        if temp_A_cache_keys[target_module] is None:
                            temp_A_cache_keys[target_module] = {}
                        temp_A_buffer[target_module][expert_id] = weights
                        temp_A_cache_keys[target_module][expert_id] = cache_name
                    else:
                        assert not isinstance(
                            temp_B_buffer[target_module], torch.Tensor
                        ), (
                            f"{target_module} lora_B already holds a shared-outer 3D "
                            f"tensor but also got per-expert weight '{name}'; a "
                            f"projection side must use one layout, not both."
                        )
                        if temp_B_buffer[target_module] is None:
                            temp_B_buffer[target_module] = {}
                        if temp_B_cache_keys[target_module] is None:
                            temp_B_cache_keys[target_module] = {}
                        temp_B_buffer[target_module][expert_id] = weights
                        temp_B_cache_keys[target_module][expert_id] = cache_name
                elif "experts" in name and weights.dim() == 3:
                    # Packed routed or shared-outer MoE factors
                    target_module = target_module + "_moe"
                    if fused_moe is not None:
                        # Merge packed routed factors with separately named shared factors.
                        buffer, cache_keys = (
                            (temp_A_buffer, temp_A_cache_keys)
                            if "lora_A" in name
                            else (temp_B_buffer, temp_B_cache_keys)
                        )
                        if buffer[target_module] is None:
                            buffer[target_module] = {}
                            cache_keys[target_module] = {}
                        first_expert = (
                            self.moe_ep_rank * self._num_experts_local
                            if self.moe_use_local_expert_ids
                            and weights.shape[0] == self._num_experts_local
                            else 0
                        )
                        for idx, weight in enumerate(weights):
                            expert_id = first_expert + idx
                            buffer[target_module][expert_id] = weight
                            cache_keys[target_module][expert_id] = (
                                append_cache_key_suffix(
                                    cache_name, f"expert{expert_id}"
                                )
                            )
                    elif "lora_A" in name:
                        temp_A_buffer[target_module] = weights
                        temp_A_cache_keys[target_module] = cache_name
                    else:
                        temp_B_buffer[target_module] = weights
                        temp_B_cache_keys[target_module] = cache_name
                else:
                    # Standard weight — single tensor per module
                    if "lora_A" in name:
                        temp_A_buffer[target_module] = weights
                        temp_A_cache_keys[target_module] = cache_name
                    else:
                        temp_B_buffer[target_module] = weights
                        temp_B_cache_keys[target_module] = cache_name

            # Track which buffer keys correspond to a real wrapped module on
            # this layer. `temp_A/B_buffer` is seeded with every key in the
            # global `A/B_buffer` (union across all layer types), but a
            # hybrid-architecture layer (e.g. Qwen3.5 linear-attn vs full-attn,
            # or first-k-dense MoE) only owns a subset of those modules. The
            # buffer-copy loops below skip non-owned keys to avoid the
            # redundant zero-fills on slots no `update_lora_info` ever points
            # a forward-time module at.
            active_target_modules: Set[str] = set()
            # fused module -> (A writes as (slot, weight, cache key), B writes as (row offset, weight, cache key))
            fused_member_writes: Dict[str, Tuple[list, list]] = {}
            from sglang.srt.lora.layers import FusedMoEWithLoRA

            for module_name, module in cur_layer_modules.items():
                if isinstance(module, FusedMoEWithLoRA) or getattr(
                    module, "is_shared_fused_moe", False
                ):
                    base_layer = getattr(module, "base_layer", module)
                    key_suffix = (
                        "_shared_moe" if base_layer.is_shared_fused_moe else "_moe"
                    )
                    moe_tp_rank = base_layer.moe_tp_rank
                    for canonical in ("gate_up_proj_moe", "down_proj_moe"):
                        # Slice methods key on canonical *_moe names; buffers are
                        # namespaced per module kind.
                        target_module = canonical.replace("_moe", key_suffix)
                        active_target_modules.add(target_module)
                        if temp_A_buffer.get(target_module) is not None:
                            temp_A_buffer[target_module] = (
                                module.slice_moe_lora_a_weights(
                                    temp_A_buffer[target_module],
                                    moe_tp_rank,
                                    canonical,
                                )
                            )
                            cache_keys = temp_A_cache_keys[target_module]
                            assert cache_keys is not None
                            temp_A_cache_keys[target_module] = append_cache_key_suffix(
                                cache_keys,
                                f"moe_tp{moe_tp_rank}",
                            )
                        if temp_B_buffer.get(target_module) is not None:
                            temp_B_buffer[target_module] = (
                                module.slice_moe_lora_b_weights(
                                    temp_B_buffer[target_module],
                                    moe_tp_rank,
                                    canonical,
                                )
                            )
                            cache_keys = temp_B_cache_keys[target_module]
                            assert cache_keys is not None
                            temp_B_cache_keys[target_module] = append_cache_key_suffix(
                                cache_keys,
                                f"moe_tp{moe_tp_rank}",
                            )

                    continue

                # Handle regular modules
                target_module = get_target_module_name(module_name, self.target_modules)
                # Mark active even if the adapter has no weights for this
                # module on this layer — the buffer still needs to be zeroed
                # (so a previously-evicted adapter's weights don't leak into
                # the new slot) and the wrapped layer module will read it.
                active_target_modules.add(target_module)

                if target_module in fused_member_modules:
                    fused_member_writes[target_module] = self._fused_member_writes(
                        module,
                        target_module,
                        member_weights=temp_member_weights[target_module],
                        fused_weights=(
                            temp_A_buffer[target_module],
                            temp_B_buffer[target_module],
                        ),
                        fused_cache_keys=(
                            temp_A_cache_keys[target_module],
                            temp_B_cache_keys[target_module],
                        ),
                        lora_rank=lora_rank,
                    )
                    continue

                if temp_A_buffer[target_module] is None:
                    # Skip weight slicing if the weight is not present in the adapter
                    continue

                # Handle standard modules
                temp_A_buffer[target_module] = module.slice_lora_a_weights(
                    temp_A_buffer[target_module]
                )
                cache_keys = temp_A_cache_keys[target_module]
                assert cache_keys is not None
                temp_A_cache_keys[target_module] = append_cache_key_suffix(
                    cache_keys,
                    f"tp{self.tp_rank}",
                )

                temp_B_buffer[target_module] = module.slice_lora_b_weights(
                    temp_B_buffer[target_module]
                )
                cache_keys = temp_B_cache_keys[target_module]
                assert cache_keys is not None
                temp_B_cache_keys[target_module] = append_cache_key_suffix(
                    cache_keys,
                    f"tp{self.tp_rank}",
                )

            a_row_stride = (
                self.max_lora_rank if self.max_rank_spaced_layout else lora_rank
            )
            for name, (a_writes, b_writes) in fused_member_writes.items():
                self._load_fused_member_writes(
                    a_view=self.A_buffer[name][layer_id][
                        buffer_id,
                        : a_row_stride * get_stacked_multiply(name, self.base_model),
                        :,
                    ],
                    b_buffer=self.B_buffer[name][layer_id][buffer_id],
                    a_writes=a_writes,
                    b_writes=b_writes,
                    lora_rank=lora_rank,
                    a_row_stride=a_row_stride,
                    pinned_layer_weights=pinned_layer_weights,
                    load_lora_weight_tensor=load_lora_weight_tensor,
                )

            for name, weights in temp_A_buffer.items():
                if name not in active_target_modules or name in fused_member_writes:
                    continue
                c = get_stacked_multiply(name, self.base_model)
                max_r = self.max_lora_rank
                target_buffer = self.A_buffer[name][layer_id]
                weights_cache_key = temp_A_cache_keys[name]

                if name in [
                    "gate_up_proj_moe",
                    "down_proj_moe",
                    "gate_up_proj_shared_moe",
                    "down_proj_shared_moe",
                ]:
                    if self.experts_shared_outer_loras and name in (
                        "gate_up_proj_moe",
                        "gate_up_proj_shared_moe",
                    ):
                        if weights is None or (
                            isinstance(weights, dict) and not weights
                        ):
                            representative_weight = None
                        elif isinstance(weights, torch.Tensor) and weights.dim() == 3:
                            if weights.shape[0] != 1:
                                raise ValueError(
                                    f"experts_shared_outer_loras is enabled but "
                                    f"gate_up_proj_moe lora_A has expert_dim="
                                    f"{weights.shape[0]} (expected 1)."
                                )
                            assert isinstance(weights_cache_key, str)
                            weights = self._get_maybe_cached_weight_for_transfer(
                                pinned_layer_weights,
                                weights_cache_key,
                                weights,
                            )
                            representative_weight = weights[0]
                        elif isinstance(weights, dict) and len(weights) > 0:
                            if len(weights) != 1:
                                raise ValueError(
                                    f"experts_shared_outer_loras is enabled but "
                                    f"gate_up_proj_moe lora_A dict has "
                                    f"{len(weights)} entries (expected 1)."
                                )
                            rep = next(iter(weights.values()))
                            assert isinstance(weights_cache_key, dict)
                            rep_cache_key = next(iter(weights_cache_key.values()))
                            rep = self._get_maybe_cached_weight_for_transfer(
                                pinned_layer_weights, rep_cache_key, rep
                            )
                            representative_weight = rep
                        else:
                            raise ValueError(
                                f"Unexpected weight format for shared outer gate_up_proj_moe lora_A: "
                                f"type={type(weights)}, "
                                f"shape={weights.shape if isinstance(weights, torch.Tensor) else 'N/A'}"
                            )
                        if representative_weight is not None:
                            expected_shape = target_buffer[
                                buffer_id, 0, : lora_rank * c, :
                            ].shape
                            assert representative_weight.shape == expected_shape, (
                                f"LoRA buffer shape {expected_shape} does not match "
                                f"weight shape {representative_weight.shape}."
                            )
                        # Place each stacked component at max_rank-spaced
                        # positions so the kernel's [:max_r] / [max_r:2*max_r]
                        # slicing is correct.
                        load_lora_weight_tensor(target_buffer[buffer_id, 0], None)
                        if representative_weight is not None:
                            for ci in range(c):
                                buffer_view = target_buffer[
                                    buffer_id, 0, ci * max_r : ci * max_r + lora_rank, :
                                ]
                                load_lora_weight_tensor(
                                    buffer_view,
                                    representative_weight[
                                        ci * lora_rank : (ci + 1) * lora_rank, :
                                    ],
                                )
                    elif weights is None:
                        load_lora_weight_tensor(target_buffer[buffer_id], None)
                    elif isinstance(weights, (torch.Tensor, dict)):
                        # Zero first so any local-expert slot the adapter
                        # doesn't fill (e.g. out-of-rank under EP) is clean;
                        # then load owned slots at max_rank-spaced offsets so
                        # the MoE kernel's [:max_r] / [max_r:2*max_r] slicing
                        # is correct.
                        load_lora_weight_tensor(target_buffer[buffer_id], None)
                        assert isinstance(weights_cache_key, (str, dict))
                        for (
                            local_eid,
                            expert_weight,
                            expert_cache_key,
                        ) in self._iter_local_expert_weights(
                            weights,
                            weights_cache_key,
                            localize=not self.is_shared_moe_module(name),
                            fused_moe=fused_moe,
                        ):
                            if expert_weight is None:
                                continue
                            expert_weight = self._get_maybe_cached_weight_for_transfer(
                                pinned_layer_weights,
                                expert_cache_key,
                                expert_weight,
                            )
                            for ci in range(c):
                                buffer_view = target_buffer[
                                    buffer_id,
                                    local_eid,
                                    ci * max_r : ci * max_r + lora_rank,
                                    :,
                                ]
                                load_lora_weight_tensor(
                                    buffer_view,
                                    expert_weight[
                                        ci * lora_rank : (ci + 1) * lora_rank, :
                                    ],
                                )
                else:
                    if weights is not None:
                        assert isinstance(weights_cache_key, str)
                        weights = self._get_maybe_cached_weight_for_transfer(
                            pinned_layer_weights,
                            weights_cache_key,
                            weights,
                        )
                    if self.max_rank_spaced_layout:
                        for ci in range(c):
                            load_lora_weight_tensor(
                                target_buffer[
                                    buffer_id, ci * max_r : ci * max_r + lora_rank, :
                                ],
                                (
                                    None
                                    if weights is None
                                    else weights[ci * lora_rank : (ci + 1) * lora_rank]
                                ),
                            )
                    else:
                        load_lora_weight_tensor(
                            target_buffer[buffer_id, : lora_rank * c, :], weights
                        )

            for name, weights in temp_B_buffer.items():
                if name not in active_target_modules or name in fused_member_writes:
                    continue
                target_buffer = self.B_buffer[name][layer_id]
                weights_cache_key = temp_B_cache_keys[name]

                if name in [
                    "gate_up_proj_moe",
                    "down_proj_moe",
                    "gate_up_proj_shared_moe",
                    "down_proj_shared_moe",
                ]:
                    if self.experts_shared_outer_loras and name in (
                        "down_proj_moe",
                        "down_proj_shared_moe",
                    ):
                        if weights is None or (
                            isinstance(weights, dict) and not weights
                        ):
                            buffer_view = target_buffer[buffer_id, 0, :, :lora_rank]
                            load_lora_weight_tensor(buffer_view, None)
                        elif isinstance(weights, torch.Tensor) and weights.dim() == 3:
                            if weights.shape[0] != 1:
                                raise ValueError(
                                    f"experts_shared_outer_loras is enabled but "
                                    f"down_proj_moe lora_B has expert_dim="
                                    f"{weights.shape[0]} (expected 1)."
                                )
                            buffer_view = target_buffer[buffer_id, 0, :, :lora_rank]
                            w = weights[0]
                            assert isinstance(weights_cache_key, str)
                            if w is not None:
                                w = w * lora_adapter.scaling
                                w = self._get_maybe_cached_weight_for_transfer(
                                    pinned_layer_weights,
                                    append_cache_key_suffix(
                                        weights_cache_key, "expert0"
                                    ),
                                    w,
                                )
                            load_lora_weight_tensor(buffer_view, w)
                        elif isinstance(weights, dict) and len(weights) > 0:
                            if len(weights) != 1:
                                raise ValueError(
                                    f"experts_shared_outer_loras is enabled but "
                                    f"down_proj_moe lora_B dict has "
                                    f"{len(weights)} entries (expected 1)."
                                )
                            rep = next(iter(weights.values()))
                            assert isinstance(weights_cache_key, dict)
                            rep_cache_key = next(iter(weights_cache_key.values()))
                            buffer_view = target_buffer[buffer_id, 0, :, :lora_rank]
                            if rep is not None:
                                rep = rep * lora_adapter.scaling
                                rep = self._get_maybe_cached_weight_for_transfer(
                                    pinned_layer_weights,
                                    rep_cache_key,
                                    rep,
                                )
                            load_lora_weight_tensor(buffer_view, rep)
                        else:
                            raise ValueError(
                                f"Unexpected weight format for shared outer down_proj_moe lora_B: "
                                f"type={type(weights)}, "
                                f"shape={weights.shape if isinstance(weights, torch.Tensor) else 'N/A'}"
                            )
                        # Zero beyond loaded rank — MoE kernel reads full max_rank.
                        load_lora_weight_tensor(
                            target_buffer[buffer_id, 0, :, lora_rank:], None
                        )
                    elif weights is None:
                        load_lora_weight_tensor(target_buffer[buffer_id], None)
                    elif isinstance(weights, (torch.Tensor, dict)):
                        # Zero out slots this rank owns but the adapter
                        # doesn't fill (padded-out / out-of-rank experts);
                        # then scale+load the ones it does.
                        load_lora_weight_tensor(target_buffer[buffer_id], None)
                        assert isinstance(weights_cache_key, (str, dict))
                        for (
                            local_eid,
                            w,
                            w_cache_key,
                        ) in self._iter_local_expert_weights(
                            weights,
                            weights_cache_key,
                            localize=not self.is_shared_moe_module(name),
                            fused_moe=fused_moe,
                        ):
                            if w is not None:
                                w = w * lora_adapter.scaling
                                w = self._get_maybe_cached_weight_for_transfer(
                                    pinned_layer_weights,
                                    w_cache_key,
                                    w,
                                )
                            buffer_view = target_buffer[
                                buffer_id, local_eid, :, :lora_rank
                            ]
                            load_lora_weight_tensor(buffer_view, w)
                else:
                    buffer_view = target_buffer[buffer_id, :, :lora_rank]
                    if weights is not None:
                        assert isinstance(weights_cache_key, str)
                        weights = self._get_maybe_cached_weight_for_transfer(
                            pinned_layer_weights,
                            weights_cache_key,
                            weights,
                        )
                    load_lora_weight_tensor(buffer_view, weights)
                    if _SGLANG_EXPERIMENTAL_LORA_OPTI:
                        # Zero beyond loaded rank: the experimental dense LoRA-B kernel
                        # contracts over the full padded max_rank, so the tail must be clean.
                        load_lora_weight_tensor(
                            target_buffer[buffer_id, :, lora_rank:], None
                        )

        if lora_adapter.embedding_layers:
            org_vocab_size = self.base_hf_config.vocab_size
            lora_added_tokens_size = lora_adapter.config.lora_added_tokens_size
            pinned_embedding_layers = lora_adapter.pinned_embedding_layers
            pinned_added_tokens_embeddings = lora_adapter.pinned_added_tokens_embeddings
            # Only when LoRA is applied to the embedding layer will it have the extra-token issue that needs to be resolved.
            # Load embeddings weights for extra tokens to buffer
            if (
                lora_adapter.added_tokens_embeddings
                and lora_embed_tokens_module is not None
            ):
                for name, weights in lora_adapter.added_tokens_embeddings.items():
                    if "input_embeddings" in name:
                        buffer_view = self.new_embeddings_buffer["input_embeddings"][
                            buffer_id, :lora_added_tokens_size
                        ]
                        weights = self._get_maybe_cached_weight_for_transfer(
                            pinned_added_tokens_embeddings,
                            name,
                            weights,
                        )
                        load_lora_weight_tensor(buffer_view, weights)

            # load vocab_emb and lm_head
            for name, weights in lora_adapter.embedding_layers.items():
                target_module = get_target_module_name(name, self.target_modules)
                if (
                    target_module == "embed_tokens"
                    and lora_embed_tokens_module is not None
                    and "embed_tokens" in name
                    and ("lora_embedding_A" in name or "lora_A" in name)
                ):
                    buffer_view = self.embedding_A_buffer[target_module][
                        buffer_id,
                        :lora_rank,
                        : (org_vocab_size + lora_added_tokens_size),
                    ]
                    weights = self._get_maybe_cached_weight_for_transfer(
                        pinned_embedding_layers,
                        name,
                        weights,
                    )
                    load_lora_weight_tensor(buffer_view, weights)
                elif (
                    target_module == "embed_tokens"
                    and lora_embed_tokens_module is not None
                    and "embed_tokens" in name
                    and ("lora_embedding_B" in name or "lora_B" in name)
                ):
                    lora_b_weights = weights
                    # TP is supported by keeping embedding LoRA B unsharded;
                    # no slicing needed.

                    buffer_view = self.embedding_B_buffer[target_module][
                        buffer_id, :, :lora_rank
                    ]
                    lora_b_weights = self._get_maybe_cached_weight_for_transfer(
                        pinned_embedding_layers,
                        name,
                        lora_b_weights,
                    )
                    load_lora_weight_tensor(buffer_view, lora_b_weights)

                elif (
                    target_module == "lm_head"
                    and lora_lm_head_module is not None
                    and "lm_head" in name
                    and ("lora_embedding_A" in name or "lora_A" in name)
                ):
                    buffer_view = self.lm_head_A_buffer[target_module][
                        # buffer_id, :, :lora_rank
                        buffer_id,
                        :lora_rank,
                        :,
                    ]
                    weights = self._get_maybe_cached_weight_for_transfer(
                        pinned_embedding_layers,
                        name,
                        weights,
                    )
                    load_lora_weight_tensor(buffer_view, weights)
                elif (
                    target_module == "lm_head"
                    and lora_lm_head_module is not None
                    and "lm_head" in name
                    and ("lora_embedding_B" in name or "lora_B" in name)
                ):
                    assert lora_lm_head_module is not None
                    lora_b_weights = weights
                    # Slice B along vocab dimension for this TP rank
                    if self.tp_size > 1:
                        lora_b_weights = lora_lm_head_module.slice_lora_b_weights(
                            lora_b_weights
                        )
                        cache_key = append_cache_key_suffix(name, f"tp{self.tp_rank}")
                    else:
                        cache_key = name

                    buffer_view = self.lm_head_B_buffer[target_module][
                        buffer_id,
                        : lora_b_weights.shape[0],
                        :lora_rank,
                    ]
                    lora_b_weights = self._get_maybe_cached_weight_for_transfer(
                        pinned_embedding_layers,
                        cache_key,
                        lora_b_weights,
                    )
                    load_lora_weight_tensor(buffer_view, lora_b_weights)
                elif (
                    target_module == "lm_head"
                    and "lm_head" in name
                    and (
                        "lora_embedding_A" in name
                        or "lora_A" in name
                        or "lora_embedding_B" in name
                        or "lora_B" in name
                    )
                ):
                    # Only assert for genuine LoRA A/B deltas. Non-LoRA adapter
                    # entries (e.g. `base_layer.weight` emitted by PEFT for
                    # tied-embedding lm_head) fall through and are handled by
                    # the base weight loader, mirroring embed_tokens behavior.
                    # Non-last PP stages do not own lm_head, so adapters can
                    # legitimately contain lm_head LoRA weights with no local
                    # module to load them into, otherwise we should have been able to load this weight.
                    assert not get_parallel().pp_group.is_last_rank, (
                        f"Failed to load lm_head LoRA weight: {name}, this is only expected to happen on non-last PP stages."
                    )
                    continue
        else:
            # Zero out embedding/lm_head buffers for adapters without embedding LoRA
            # to avoid using garbage values from uninitialized memory
            for k in self.embedding_A_buffer.keys():
                load_lora_weight_tensor(self.embedding_A_buffer[k][buffer_id], None)
            for k in self.embedding_B_buffer.keys():
                load_lora_weight_tensor(self.embedding_B_buffer[k][buffer_id], None)
            for k in self.lm_head_A_buffer.keys():
                load_lora_weight_tensor(self.lm_head_A_buffer[k][buffer_id], None)
            for k in self.lm_head_B_buffer.keys():
                load_lora_weight_tensor(self.lm_head_B_buffer[k][buffer_id], None)
            if (
                self.lora_added_tokens_size > 0
                and "input_embeddings" in self.new_embeddings_buffer
            ):
                load_lora_weight_tensor(
                    self.new_embeddings_buffer["input_embeddings"][buffer_id], None
                )

    def _fused_member_modules(
        self, layer_modules: Dict[str, torch.nn.Module]
    ) -> Dict[str, torch.nn.Module]:
        """This layer's fused modules that load member by member (LORA_FUSED_MEMBERS)."""
        from sglang.srt.lora.layers import FusedMoEWithLoRA

        modules = {}
        for module_name, module in layer_modules.items():
            if isinstance(module, FusedMoEWithLoRA) or getattr(
                module, "is_shared_fused_moe", False
            ):
                continue
            target_module = get_target_module_name(module_name, self.target_modules)
            if target_module in LORA_FUSED_MEMBERS:
                modules[target_module] = module
        return modules

    def _fused_member_writes(
        self,
        module: torch.nn.Module,
        fused_module: str,
        *,
        member_weights: Dict[Tuple[str, int], Tuple[torch.Tensor, str]],
        fused_weights: Tuple[Optional[torch.Tensor], Optional[torch.Tensor]],
        fused_cache_keys: Tuple[Optional[str], Optional[str]],
        lora_rank: int,
    ) -> Tuple[list, list]:
        """Each member's A slot and this rank's B rows, from per-member weights or one fused tensor."""
        num_slots = len(LORA_FUSED_MEMBERS[fused_module])
        fused_a, fused_b = fused_weights
        if fused_a is not None or fused_b is not None:
            assert fused_a is not None and fused_b is not None, (
                f"LoRA adapter carries only one of {fused_module}'s lora_A / lora_B"
            )
            assert not member_weights, (
                f"LoRA adapter carries {fused_module} both fused and as separate projections"
            )
            fused_a_key, fused_b_key = fused_cache_keys
            # One A shared by every member, or one stacked per member.
            if fused_a.shape[0] == lora_rank:
                a_parts = [fused_a] * num_slots
            else:
                assert fused_a.shape[0] == num_slots * lora_rank, (
                    f"{fused_module} lora_A has {fused_a.shape[0]} rows; expected {lora_rank} or "
                    f"{num_slots * lora_rank}"
                )
                a_parts = list(torch.split(fused_a, lora_rank, dim=0))
            b_parts = torch.split(fused_b, module.lora_b_member_full_rows(), dim=0)
            member_weights = {}
            for slot in range(num_slots):
                member_weights[("A", slot)] = (
                    a_parts[slot],
                    append_cache_key_suffix(fused_a_key, f"member{slot}"),
                )
                member_weights[("B", slot)] = (
                    b_parts[slot],
                    append_cache_key_suffix(fused_b_key, f"member{slot}"),
                )

        b_offsets = module.lora_b_member_local_offsets()
        a_writes, b_writes = [], []
        for (side, slot), (weight, cache_key) in member_weights.items():
            cache_key = append_cache_key_suffix(cache_key, f"tp{self.tp_rank}")
            if side == "A":
                a_writes.append((slot, module.slice_lora_a_weights(weight), cache_key))
            else:
                b_writes.append(
                    (
                        b_offsets[slot],
                        module.slice_lora_b_member(slot, weight),
                        cache_key,
                    )
                )
        return a_writes, b_writes

    def _load_fused_member_writes(
        self,
        *,
        a_view: torch.Tensor,
        b_buffer: torch.Tensor,
        a_writes: list,
        b_writes: list,
        lora_rank: int,
        a_row_stride: int,
        pinned_layer_weights: Dict[str, torch.Tensor],
        load_lora_weight_tensor,
    ) -> None:
        """Zero the adapter's fused slots, then write each present member; absent members stay zero."""
        load_lora_weight_tensor(a_view, None)
        for slot, weight, cache_key in a_writes:
            weight = self._get_maybe_cached_weight_for_transfer(
                pinned_layer_weights, cache_key, weight
            )
            a_start = slot * a_row_stride
            load_lora_weight_tensor(a_view[a_start : a_start + lora_rank], weight)
        b_view = b_buffer[:, :lora_rank]
        load_lora_weight_tensor(b_view, None)
        for row_offset, weight, cache_key in b_writes:
            weight = self._get_maybe_cached_weight_for_transfer(
                pinned_layer_weights, cache_key, weight
            )
            load_lora_weight_tensor(
                b_view[row_offset : row_offset + weight.shape[0]], weight
            )
        if _SGLANG_EXPERIMENTAL_LORA_OPTI:
            # Zero beyond loaded rank: the experimental dense LoRA-B kernel
            # contracts over the full padded max_rank, so the tail must be clean.
            load_lora_weight_tensor(b_buffer[:, lora_rank:], None)

    def get_embedding_tensor(
        self, target_module: str, lora_type: LoRAType
    ) -> Optional[torch.Tensor]:
        """
        Get LoRA tensor for non-layer modules (embed_tokens, lm_head).

        Args:
            target_module: Module name, either "embed_tokens" or "lm_head"
            lora_type: Either LoRAType.LORA_A or LoRAType.LORA_B

        Returns:
            The corresponding buffer tensor, or None if not available
        """

        if target_module == "added_tokens":
            if (
                self.lora_added_tokens_size is not None
                and self.lora_added_tokens_size > 0
            ):
                return self.new_embeddings_buffer.get("input_embeddings")
            return None
        elif target_module == "embed_tokens":
            if lora_type == LoRAType.LORA_A:
                return self.embedding_A_buffer[target_module]
            return self.embedding_B_buffer[target_module]
        elif target_module == "lm_head":
            if lora_type == LoRAType.LORA_A:
                return self.lm_head_A_buffer[target_module]
            return self.lm_head_B_buffer[target_module]

        raise ValueError(
            f"Invalid target_module '{target_module}'. "
            f"Expected 'embed_tokens' or 'lm_head'."
        )

    def get_tensor(
        self, target_module: str, layer_id: int, lora_type: LoRAType
    ) -> torch.Tensor:
        """
        Get LoRA tensor buffer (automatically handles both 3D and 4D tensors).

        if lora_type == LoRAType.LORA_A:
            return self.A_buffer[target_module][layer_id]

        Args:
            target_module: Target module name (e.g., 'gate_up_proj' or 'gate_up_proj_moe' for MoE)
            layer_id: Layer index
            lora_type: LoRAType.LORA_A or LoRAType.LORA_B

        Returns:
            - 3D tensor [num_loras, rank, hidden] for standard modules
            - 4D tensor [num_loras, num_experts, rank, hidden] for MoE modules
        """
        buffer_dict = self.A_buffer if lora_type == LoRAType.LORA_A else self.B_buffer

        return buffer_dict[target_module][layer_id]

    def get_buffer_id(self, lora_uid: str):
        return self.uid_to_buffer_id[lora_uid]
