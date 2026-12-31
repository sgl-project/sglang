# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
from abc import ABC, abstractmethod
from dataclasses import field
from types import SimpleNamespace

import torch
from torch import nn

from sglang.multimodal_gen.configs.models.encoders import (
    AudioEncoderConfig,
    BaseEncoderOutput,
    EncoderConfig,
    ImageEncoderConfig,
    TextEncoderConfig,
)
from sglang.multimodal_gen.runtime.cache.conditioning import cached_encoder_call
from sglang.multimodal_gen.runtime.distributed import (
    get_replica_group,
    get_sp_group,
    get_tp_group,
    get_world_group,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.distributed.group_coordinator import GroupCoordinator
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    use_tensor_parallel_group,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.srt.utils import get_int_env_var


def get_attention_head_partition(
    num_heads: int, num_kv_heads: int, tp_size: int
) -> tuple[int, int]:
    """Partition query heads and shard or replicate KV heads across TP ranks."""
    assert num_heads % tp_size == 0
    if num_kv_heads >= tp_size:
        assert num_kv_heads % tp_size == 0
    else:
        assert tp_size % num_kv_heads == 0
    return num_heads // tp_size, max(1, num_kv_heads // tp_size)


def get_folding_tp_group(config: EncoderConfig):
    """Return the TP group selected for an encoder."""
    mode = config.parallel_folding_mode
    if mode == "sp":
        return get_sp_group()
    if mode == "world":
        # the whole single-replica DiT (all GPUs), regardless of tp/sp/cfg.
        return get_world_group()
    if mode == "replica":
        # the ranks serving this rank's pipeline replica (== world when
        # dp_size is 1); the shape-independent choice for explicit folding
        return get_replica_group()
    if mode is None:
        return get_tp_group()
    raise ValueError(f"Unsupported encoder folding mode: {mode!r}")


# measured on 2/4xH100: folding wins only for wide encoders (T5-XXL 4096: -20%
# at batch 1, R-insensitive); narrower ones lose to the per-layer all_reduce
# (Qwen3 2560: +35%, CLIP 768: +50%)
FOLD_MIN_HIDDEN_SIZE = 4096
# below this width the encoder stays latency-bound across batch sizes, so
# data-parallel encoding saves no compute and the all_gather is a pure loss
# (CLIP 768: dp slower at every batch/R measured)
DP_MIN_HIDDEN_SIZE = 1024


_ENCODER_HIDDEN_KEYS = ("hidden_size", "d_model")
_ENCODER_HEAD_KEYS = ("num_attention_heads", "num_heads", "n_heads")
_ENCODER_INTERMEDIATE_KEYS = ("intermediate_size", "d_ff", "ffn_dim")
_ENCODER_DIM_KEYS = (
    *_ENCODER_HIDDEN_KEYS,
    *_ENCODER_HEAD_KEYS,
    *_ENCODER_INTERMEDIATE_KEYS,
)


def _encoder_dims(config: EncoderConfig):
    """Best-effort (hidden, attention_heads, mlp_intermediate) from a config,
    spelled differently across families (hidden_size/d_model, num_heads, d_ff)."""

    def first(names):
        for name in names:
            value = getattr(config, name, None)
            if isinstance(value, int) and value > 0:
                return value
        return None

    return (
        first(_ENCODER_HIDDEN_KEYS),
        first(_ENCODER_HEAD_KEYS),
        first(_ENCODER_INTERMEDIATE_KEYS),
    )


def resolve_encoder_dims_config(config: EncoderConfig, raw_config: dict | None = None):
    """Overlay top-level checkpoint config.json dims on an EncoderConfig without mutating it."""
    if not raw_config:
        return config
    merged = {
        key: value
        for key in _ENCODER_DIM_KEYS
        if isinstance(value := getattr(config, key, None), int) and value > 0
    }
    for key in _ENCODER_DIM_KEYS:
        value = raw_config.get(key)
        if isinstance(value, int) and value > 0:
            merged[key] = value
    return SimpleNamespace(**merged)


def _encoder_dims_divide(config: EncoderConfig, group_size: int) -> bool:
    """Whether the encoder's heads and MLP evenly divide the fold group -- a hard
    requirement to shard (fold) it at all, regardless of whether it is worth it."""
    _, heads, inter = _encoder_dims(config)
    return (
        group_size > 1
        and heads is not None
        and heads % group_size == 0
        and inter is not None
        and inter % group_size == 0
    )


def encoder_folding_worthwhile(config: EncoderConfig, group_size: int) -> bool:
    """size-based, so the same family at different parameter counts differs"""
    hidden, _, _ = _encoder_dims(config)
    return (
        _encoder_dims_divide(config, group_size)
        and hidden is not None
        and hidden >= FOLD_MIN_HIDDEN_SIZE
    )


def encoder_group_is_node_local(group, workers_per_node: int) -> bool:
    """The native launcher and torchrun assign consecutive ranks per node."""
    if workers_per_node <= 0:
        return False
    node = group.ranks[0] // workers_per_node
    return all(rank // workers_per_node == node for rank in group.ranks[1:])


def group_has_measured_topology(group) -> bool:
    """Whether the measured fold/dp verdicts transfer to this group's topology.

    Both thresholds above were measured on single-node H100s over NVLink. Their
    costs are pure interconnect: folding adds an all_reduce per layer, dp one
    all_gather per encode. Without peer-to-peer between the ranks (multi-node, or
    a host-routed topology) the traffic costs several times more and a rule that
    barely paid on NVLink can invert, so `auto` treats those topologies as
    unmeasured and stays replicated. An explicit --encoder-parallel still wins.
    """
    local_devices = torch.cuda.device_count()
    if group.world_size <= 1 or group.world_size > local_devices:
        return False
    return all(
        torch.cuda.can_device_access_peer(0, peer)
        for peer in range(1, group.world_size)
    )


def encoder_dp_capable(config: EncoderConfig) -> bool:
    """wide enough that splitting a batched encode beats its one all_gather"""
    hidden, _, _ = _encoder_dims(config)
    return hidden is not None and hidden >= DP_MIN_HIDDEN_SIZE


def encoder_dp_worthwhile(
    config: EncoderConfig, batch_size: int, measured_topology: bool
) -> bool:
    return measured_topology and batch_size > 1 and encoder_dp_capable(config)


def should_keep_encoder_folding(
    config: EncoderConfig,
    group_size: int,
    *,
    policy: str = "auto",
    prefer_dp: bool = False,
    group=None,
    workers_per_node: int | None = None,
) -> bool:
    """Shared eligibility check for keeping a proposed encoder fold group."""
    if group_size <= 1:
        return False
    if policy == "fold":
        # explicit: shard whenever the dims allow, topology is the caller's call
        return _encoder_dims_divide(config, group_size)
    if policy == "auto":
        # a batched encode prefers dp (one all_gather) over folding (an
        # all_reduce per layer), so leave a dp-capable encoder unsharded
        if (prefer_dp and encoder_dp_capable(config)) or not encoder_folding_worthwhile(
            config, group_size
        ):
            return False
        if workers_per_node is None:
            if not torch.distributed.is_torchelastic_launched():
                return False
            workers_per_node = get_int_env_var("LOCAL_WORLD_SIZE")
        if group is None:
            # Planning precedes group creation. Budget for a full encoder if
            # any contiguous world or SP group can cross a node boundary.
            if workers_per_node <= 0 or workers_per_node % group_size:
                return False
            group = SimpleNamespace(world_size=group_size)
        elif not encoder_group_is_node_local(group, workers_per_node):
            return False
        return group_has_measured_topology(group)
    return False


def finalize_encoder_folding(
    config: EncoderConfig,
    policy: str = "auto",
    prefer_dp: bool = False,
    *,
    workers_per_node: int | None = None,
) -> None:
    """resolve fold-vs-replicate once real dims are known (post update_model_arch,
    pre construction); folding shards the weights, so it rules out dp for the
    lifetime of the loaded model. `prefer_dp` means the runtime can engage dp."""
    if config.parallel_folding_mode is None:
        return
    group = get_folding_tp_group(config)
    if not should_keep_encoder_folding(
        config,
        group.world_size,
        policy=policy,
        prefer_dp=prefer_dp,
        group=group,
        workers_per_node=workers_per_node,
    ):
        config.parallel_folding_mode = None


class EncoderTensorParallelMixin:
    """Keep an encoder on the TP group that was used to build its shards."""

    _encoder_tp_group: GroupCoordinator | None = None
    checkpoint_quantization_backend = "diffusion"
    packed_modules_mapping: dict[str, list[str]] = {}

    @staticmethod
    def should_materialize_checkpoint_weight(name: str) -> bool:
        return True

    @classmethod
    def configure_component_paths(
        cls,
        config: EncoderConfig,
        component_paths: dict[str, str],
    ) -> None:
        """Apply optional runtime components before parallel layout is resolved."""

    def bind_encoder_tp_group(self, tp_group: GroupCoordinator) -> None:
        self._encoder_tp_group = tp_group

    def _prepare_encoder_kwargs(self, kwargs):
        return kwargs

    def __call__(self, *args, **kwargs):
        tp_group = self._encoder_tp_group
        forward = super().__call__
        cache_group = tp_group
        if cache_group is None and model_parallel_is_initialized():
            cache_group = get_tp_group()

        def run():
            def compute():
                return forward(*args, **self._prepare_encoder_kwargs(kwargs))

            return cached_encoder_call(self, args, kwargs, compute, cache_group)

        if tp_group is None:
            return run()
        with use_tensor_parallel_group(tp_group):
            return run()


class TextEncoder(
    EncoderTensorParallelMixin, nn.Module, ABC, LayerwiseOffloadableModuleMixin
):
    # Opt in per encoder to data-parallel batched encoding: the gather rebuilds a
    # BaseEncoderOutput, and subclasses are free to return their own output type
    # instead (Qwen2_5_VLForConditionalGeneration returns
    # Qwen2_5_VLCausalLMOutputWithPast). Off by default so a new encoder is
    # replicated rather than silently broken; flip it once dp is verified there.
    supports_dp_encode = False
    layerwise_offload_dit_group_enabled = False
    layer_names = [
        "layers",
        "encoder.block",
        "text_model.encoder.layers",
        "model.language_model.layers",
    ]
    _fsdp_shard_conditions: list = field(default_factory=lambda: [])
    # Methods that drive a forward pass without going through __call__. FSDP2
    # only unshards around the wrapped module's own forward, so anything the
    # shard conditions left in the root group stays sharded unless the entry
    # point is registered; loaders read this and register each name.
    _fsdp_forward_methods: tuple[str, ...] = ()
    _supported_attention_backends: set[AttentionBackendEnum] = (
        TextEncoderConfig()._supported_attention_backends
    )

    def __init__(self, config: TextEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self._fsdp_shard_conditions = config.arch_config._fsdp_shard_conditions
        if not self.supported_attention_backends:
            raise ValueError(
                f"Subclass {self.__class__.__name__} must define _supported_attention_backends"
            )

    @abstractmethod
    def forward(
        self,
        input_ids: torch.Tensor | None,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_hidden_states: bool | None = None,
        **kwargs,
    ) -> BaseEncoderOutput:
        pass

    @property
    def supported_attention_backends(self) -> set[AttentionBackendEnum]:
        return self._supported_attention_backends

    def validate_weight_update_source(self, *, weights_path: str | None) -> None:
        """Reject a weight update this encoder cannot stay coherent under.

        Called before any weight is written, so a rejection leaves the served
        model untouched. ``weights_path`` is the new on-disk source, or None
        for in-memory (tensor RPC) updates. Default no-op; encoders that hold
        load-time quantization state or weight-derived state override this.
        """
        return None


class ImageEncoder(
    EncoderTensorParallelMixin, nn.Module, ABC, LayerwiseOffloadableModuleMixin
):
    layerwise_offload_dit_group_enabled = False
    layer_names = [
        "layers",
        "vision_model.encoder.layers",
        "model.visual.blocks",
    ]
    _supported_attention_backends: set[AttentionBackendEnum] = (
        ImageEncoderConfig()._supported_attention_backends
    )

    def __init__(self, config: ImageEncoderConfig) -> None:
        super().__init__()
        self.config = config
        if not self.supported_attention_backends:
            raise ValueError(
                f"Subclass {self.__class__.__name__} must define _supported_attention_backends"
            )

    @abstractmethod
    def forward(self, pixel_values: torch.Tensor, **kwargs) -> BaseEncoderOutput:
        pass

    @property
    def supported_attention_backends(self) -> set[AttentionBackendEnum]:
        return self._supported_attention_backends


class AudioEncoder(nn.Module, ABC):
    _supported_attention_backends: set[AttentionBackendEnum] = (
        AudioEncoderConfig()._supported_attention_backends
    )

    def __init__(self, config: AudioEncoderConfig) -> None:
        super().__init__()
        self.config = config
        if not self.supported_attention_backends:
            raise ValueError(
                f"Subclass {self.__class__.__name__} must define _supported_attention_backends"
            )

    @property
    def supported_attention_backends(self) -> set[AttentionBackendEnum]:
        return self._supported_attention_backends
