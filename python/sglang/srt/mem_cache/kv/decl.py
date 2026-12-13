"""What each layer of a model stores in the unified KV pool, declared once.

A layer declares parts; each part has a geometry (its byte layout) and a
lifetime (who owns its ids and when they are freed). Parts with the same
lifetime and allocation unit share one sub-pool.
"""

import math
import re
from typing import Any, ClassVar, Iterable, Optional, Sequence, Tuple, Union

import msgspec
import torch


class FullLifetime(msgspec.Struct, frozen=True, tag="full"):
    """Kept for the whole request; owns the token id space."""

    rank: ClassVar[int] = 2

    def retention(self) -> Tuple[int, float]:
        return (self.rank, math.inf)


class WindowLifetime(msgspec.Struct, frozen=True, tag="window"):
    """Kept for the last ``window`` tokens of a request: the window its layers
    attend over; ``None`` when the model does not state its window."""

    window: Optional[int] = None
    rank: ClassVar[int] = 1

    def retention(self) -> Tuple[int, float]:
        return (self.rank, math.inf if self.window is None else self.window)


class StateLifetime(msgspec.Struct, frozen=True, tag="state"):
    """One fixed-size slot per request, overwritten as the request advances.
    A copy of it is valid only after a multiple of ``checkpoint_interval``
    tokens (the state kernel's chunk); ``None`` when no prefix is cached."""

    checkpoint_interval: Optional[int] = None
    rank: ClassVar[int] = 0

    def retention(self) -> Tuple[int, float]:
        return (self.rank, 0)


class RequestLifetime(msgspec.Struct, frozen=True, tag="request"):
    """One unit per request row, held while the row is bound and never cached
    by the prefix tree. Ranked with the windows, so it floats in the chain."""

    rank: ClassVar[int] = 1

    def retention(self) -> Tuple[int, float]:
        return (self.rank, 0)


KVLifetime = Union[FullLifetime, WindowLifetime, StateLifetime, RequestLifetime]


def declares_lifetime_beside_full(model_config) -> bool:
    """Whether a model's layers declare a sliding window or recurrent state
    beside full attention. Asks for the window first: argument resolution has
    not yet published what some state configs read to describe their state."""
    from sglang.srt.configs.hybrid_arch import mambaish_config

    return model_config.is_hybrid_swa or mambaish_config(model_config) is not None


# The part every token KV view holds; other parts get their own names.
KV_PART = "kv"
# A sparse-attention indexer's keys, beside a layer's KV in the same sub-pool,
# and the row family of their scales, which follow a page's keys.
INDEX_K_PART = "index_k"
INDEX_K_SCALE = "index_k_scale"
# A request's recurrent state, one slot per request, in the state sub-pool.
STATE_PART = "state"


class RowFamily(msgspec.Struct, frozen=True, kw_only=True):
    """One row per token (per layer of the part holding it): its name, its
    shape in elements of ``dtype`` (the logical dtype: FP8 rows are FP8), the
    elements at its start a value read takes when the row holds the value
    inside the key (`TypeRows.value_width`), the byte grid a page laid out
    layer by layer keeps its stride on, and the multiple of bytes, beyond the
    element size, its readers need a region of these rows to start at."""

    name: str
    row_shape: Tuple[int, ...]
    dtype: torch.dtype
    value_width: Optional[int] = None
    page_grid: int = 16
    start_align: int = 1

    @property
    def row_bytes(self) -> int:
        return math.prod(self.row_shape) * self.dtype.itemsize


class RowGeometry(msgspec.Struct, frozen=True, kw_only=True):
    """A part of one row family, which no view class reads (a label)."""

    family: RowFamily

    @property
    def part_name(self) -> str:
        return self.family.name

    def families(self) -> Tuple[RowFamily, ...]:
        return (self.family,)


class MHAGeometry(msgspec.Struct, frozen=True, kw_only=True):
    head_num: int  # per rank
    head_dim: int
    v_head_dim: int
    kv_cache_dtype: torch.dtype
    is_mxfp8: bool = False
    part_name: ClassVar[str] = KV_PART

    def __post_init__(self):
        if min(self.head_num, self.head_dim, self.v_head_dim) <= 0:
            raise ValueError(f"K/V rows need positive heads and widths; got {self}")

    def families(self) -> Tuple[RowFamily, ...]:
        """K and V rows, whose readers take regions starting on 16 B; MXFP8
        adds a block scale row each, one exponent byte per 32 values."""
        families = (
            RowFamily(
                name="k",
                row_shape=(self.head_num, self.head_dim),
                dtype=self.kv_cache_dtype,
                start_align=16,
            ),
            RowFamily(
                name="v",
                row_shape=(self.head_num, self.v_head_dim),
                dtype=self.kv_cache_dtype,
                start_align=16,
            ),
        )
        if self.is_mxfp8:
            families += tuple(
                RowFamily(
                    name=name,
                    row_shape=(self.head_num, dim // 32),
                    dtype=torch.float8_e8m0fnu,
                )
                for name, dim in (
                    ("k_scale", self.head_dim),
                    ("v_scale", self.v_head_dim),
                )
            )
        return families


# The stored latent row format of FP8 MLA with per-block scales: the FP8 NoPE
# values, one FP32 scale per 128 of them, then the BF16 RoPE tail.
FP8_DS_MLA = "fp8_ds_mla"


class MLARowFormat(msgspec.Struct, frozen=True, kw_only=True):
    """A stored latent row other than ``kv_lora_rank + qk_rope_head_dim``
    values of the cache dtype: its format, its width in bytes, and whether its
    block scales are rounded up to powers of two."""

    name: str
    row_bytes: int
    scale_ue8m0: bool = False


class MLAGeometry(msgspec.Struct, frozen=True, kw_only=True):
    """One latent row per token per layer. ``row_format`` stores rows in another
    format than the cache dtype's (None: plain rows). The RoPE part may be
    empty; which widths and formats a view reads is `latent_rows_refusal`."""

    kv_lora_rank: int
    qk_rope_head_dim: int
    kv_cache_dtype: torch.dtype
    row_format: Optional[MLARowFormat] = None
    part_name: ClassVar[str] = KV_PART

    def __post_init__(self):
        if self.kv_lora_rank <= 0 or self.qk_rope_head_dim < 0:
            raise ValueError(
                "latent rows need a positive latent width and a nonnegative "
                f"RoPE width; got {self}"
            )

    def row_bytes(self) -> int:
        if self.row_format is not None:
            return self.row_format.row_bytes
        return (
            self.kv_lora_rank + self.qk_rope_head_dim
        ) * self.kv_cache_dtype.itemsize

    def families(self) -> Tuple[RowFamily, ...]:
        """The latent row, whose readers take regions starting on 16 B and,
        laid out layer by layer, a page's rows by the page stride, which must
        then be whole rows. A value read takes its first ``kv_lora_rank``
        elements; a stored row format holds the value quantized, its scales
        after it, so no prefix is the value and it names no value width."""
        row_bytes = self.row_bytes()
        return (
            RowFamily(
                name="kv",
                row_shape=(1, row_bytes // self.kv_cache_dtype.itemsize),
                dtype=self.kv_cache_dtype,
                value_width=self.kv_lora_rank if self.row_format is None else None,
                page_grid=math.lcm(16, row_bytes),
                start_align=16,
            ),
        )


def latent_rows_refusal(geometry: MLAGeometry, *, layer_major: bool) -> Optional[str]:
    """Why no view reads ``geometry``'s latent rows from a layer-major page
    (``layer_major``) or from token entries, or None: the one check of the
    planner and the views. A layer-major page's view (`LayerMajorMLAView`)
    reads rows stored in the `fp8_ds_mla` format, with or without a RoPE part
    (FlashMLA reads a zero width as `V32_NO_ROPE`). The views of token
    entries (`MLAView`, `DraftMLAView`) read plain rows and write and read
    their RoPE part apart, so it must hold values."""
    row_format = geometry.row_format
    if layer_major:
        if row_format is None or row_format.name != FP8_DS_MLA:
            got = "plain rows" if row_format is None else repr(row_format.name)
            return (
                "layer-major latent rows are stored only in the "
                f"{FP8_DS_MLA!r} row format; got {got}"
            )
        return None
    if row_format is not None:
        return (
            f"latent rows stored in the {row_format.name!r} row format are read "
            "only from a layer-major page"
        )
    if geometry.qk_rope_head_dim <= 0:
        return (
            "plain latent rows need a positive RoPE width; got "
            f"qk_rope_head_dim={geometry.qk_rope_head_dim}"
        )
    return None


def latent_rows_writer_refusal(geometry: MLAGeometry) -> Optional[str]:
    """Why the writer of ``geometry``'s stored latent rows cannot fill them,
    or None: what a plan that runs must hold beyond what a view reads
    (`latent_rows_refusal`). `fp8_ds_mla` rows are written by
    `quantize_k_cache_separate` (`LayerMajorMLAView.set_mla_kv_buffer`), which
    encodes FP8 latent values in whole 128-value tiles and a RoPE part of 0
    or 64 values, into rows of `fp8_ds_mla_row_width` bytes. Plain rows have
    no stored format to fill."""
    from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
        fp8_ds_mla_row_width,
    )

    row_format = geometry.row_format
    if row_format is None or row_format.name != FP8_DS_MLA:
        return None
    latent, rope = geometry.kv_lora_rank, geometry.qk_rope_head_dim
    if geometry.kv_cache_dtype != torch.float8_e4m3fn:
        return (
            f"{FP8_DS_MLA!r} rows encode float8_e4m3fn latent values; got "
            f"{geometry.kv_cache_dtype}"
        )
    if latent % 128:
        return (
            f"{FP8_DS_MLA!r} rows encode latent values in whole 128-value "
            f"tiles; got kv_lora_rank={latent}"
        )
    if rope not in (0, 64):
        return (
            f"{FP8_DS_MLA!r} rows encode a RoPE part of 0 or 64 values; got "
            f"qk_rope_head_dim={rope}"
        )
    width = fp8_ds_mla_row_width(latent, rope)
    if row_format.row_bytes != width:
        return (
            f"{FP8_DS_MLA!r} rows of {latent} latent and {rope} RoPE values are "
            f"{width} B; the format declares {row_format.row_bytes} B"
        )
    return None


class IndexKeyGeometry(msgspec.Struct, frozen=True, kw_only=True):
    """A sparse-attention indexer's keys: one blob per page, the page's keys
    then their scales, as the paged index kernels read it. FP8 keys keep one
    FP32 scale per 128 values; FP4 keys pack two values per byte and keep one
    exponent byte per 32 values."""

    index_head_dim: int
    use_fp4: bool = False
    quant_block_size: ClassVar[int] = 128
    part_name: ClassVar[str] = INDEX_K_PART

    def families(self) -> Tuple[RowFamily, ...]:
        """A page's key rows, then their scale rows."""
        if self.use_fp4:
            key_shape, key_dtype = (self.index_head_dim // 2,), torch.float4_e2m1fn_x2
            scale_shape, scale_dtype = (
                (self.index_head_dim // 32,),
                torch.float8_e8m0fnu,
            )
        else:
            key_shape, key_dtype = (self.index_head_dim,), torch.float8_e4m3fn
            scale_shape = (self.index_head_dim // self.quant_block_size,)
            scale_dtype = torch.float32
        # The paged index kernels load keys and scales through TMA, whose
        # global addresses must be 16 B aligned.
        return tuple(
            RowFamily(name=name, row_shape=shape, dtype=dtype, start_align=16)
            for name, shape, dtype in (
                (INDEX_K_PART, key_shape, key_dtype),
                (INDEX_K_SCALE, scale_shape, scale_dtype),
            )
        )

    @property
    def key_bytes_per_token(self) -> int:
        return self.index_head_dim // 2 if self.use_fp4 else self.index_head_dim

    @property
    def bytes_per_token(self) -> int:
        if self.use_fp4:
            return self.index_head_dim // 2 + self.index_head_dim // 32
        return self.index_head_dim + self.index_head_dim // self.quant_block_size * 4


class StateReplay(msgspec.Struct, frozen=True, kw_only=True):
    decode: bool
    speculative: bool
    is_kda: bool
    cache_len: int
    key_heads: int


class StateGeometry(msgspec.Struct, frozen=True, kw_only=True):
    conv_state_shapes: Tuple[Tuple[int, ...], ...]
    conv_dtype: torch.dtype
    temporal_state_shape: Tuple[int, ...]
    temporal_dtype: torch.dtype
    conv_slice_axis: int = 0
    extra_parts: Tuple["TensorPartDecl", ...] = ()
    # Payload a running request owns beside its slot and the prefix tree never
    # caches; planned as the request sub-pool's entry (`RequestGeometry`).
    request_parts: Tuple["TensorPartDecl", ...] = ()
    scratch_parts: Tuple["TensorPartDecl", ...] = ()
    replay: Optional[StateReplay] = None
    part_name: ClassVar[str] = STATE_PART

    @classmethod
    def of(cls, cache_params) -> "StateGeometry":
        """The state entry a model's cache params describe."""
        shape = cache_params.shape
        return cls(
            conv_state_shapes=tuple(tuple(int(x) for x in s) for s in shape.conv),
            conv_dtype=cache_params.dtype.conv,
            temporal_state_shape=tuple(int(x) for x in shape.temporal),
            temporal_dtype=cache_params.dtype.temporal,
            # Only some state shapes carry a slice axis; the rest slice axis 0.
            conv_slice_axis=getattr(shape, "conv_slice_axis", 0),
        )


class RequestGeometry(msgspec.Struct, frozen=True, kw_only=True):
    """One request row's entry: the parts, each over its layers, with the
    alignments their consumers need (see ``TensorEntryLayout``). They are the
    state's request parts, so they go by the state's part name."""

    parts: Tuple["TensorPartDecl", ...]
    row_alignments: Tuple[Tuple[str, int], ...] = ()
    offset_alignments: Tuple[Tuple[str, int], ...] = ()
    pitch_multiple: int = 1
    part_name: ClassVar[str] = STATE_PART


PartGeometry = Union[
    MHAGeometry,
    MLAGeometry,
    IndexKeyGeometry,
    StateGeometry,
    RequestGeometry,
    RowGeometry,
]


class KVPartDecl(msgspec.Struct, frozen=True, kw_only=True):
    lifetime: KVLifetime
    geometry: PartGeometry


class KVLayerDecl(msgspec.Struct, frozen=True, kw_only=True):
    layer_id: int
    parts: Tuple[KVPartDecl, ...]


class WindowLayers(msgspec.Struct, frozen=True, kw_only=True):
    """Layers that attend through one window: their ids, their row geometry and
    the window (``None`` when the model does not state it)."""

    layer_ids: Tuple[int, ...]
    geometry: Union[MHAGeometry, MLAGeometry]
    window: Optional[int] = None


class FullLayerParts(msgspec.Struct, frozen=True, kw_only=True):
    """A part some full-attention layers keep beside their KV."""

    layer_ids: Tuple[int, ...]
    geometry: PartGeometry


def window_sub_pool_name(window: Optional[int]) -> str:
    """The sub-pool name of a window, from its own length alone: a window the
    model does not state the length of is ``window``."""
    return "window" if window is None else f"window_{window}"


# A sub-pool is named by the lifetime its parts share; a window by its length
# (`window_sub_pool_name`).
_SUB_POOL_NAMES = {
    FullLifetime: "full",
    StateLifetime: "mamba",
    RequestLifetime: "request",
}


def sub_pool_name(lifetime: KVLifetime) -> str:
    """The name of the sub-pool whose entries hold parts of ``lifetime``."""
    if isinstance(lifetime, WindowLifetime):
        return window_sub_pool_name(lifetime.window)
    return _SUB_POOL_NAMES[type(lifetime)]


def target_lifetimes(decls: Iterable[KVLayerDecl]) -> Tuple[KVLifetime, ...]:
    """The distinct lifetimes these layers' parts declare, in declaration order.
    The request lifetime the plan derives from state parts is not among them."""
    lifetimes = {}
    for decl in decls:
        for part in decl.parts:
            lifetimes.setdefault(part.lifetime, None)
    return tuple(lifetimes)


def shared_lifetime(
    lifetimes: Iterable[KVLifetime], lifetime: KVLifetime
) -> Optional[KVLifetime]:
    """The target lifetime whose retention matches the draft ``lifetime``, for
    fused-draft sharing; the draft takes that lifetime's sub-pool and its
    policy (a state draft inherits the target's checkpoint interval). None
    when none matches."""
    if isinstance(lifetime, WindowLifetime) and (
        lifetime.window is None or lifetime.window <= 0
    ):
        raise ValueError("draft window layers require a positive window length")
    retention = lifetime.retention()
    return next((lt for lt in lifetimes if lt.retention() == retention), None)


class DraftPartDecl(msgspec.Struct, frozen=True, kw_only=True):
    """A fused draft's layers of one lifetime, as one part of a sub-pool's
    entries: the draft's geometry, the draft config's layer ids each runner
    keeps there (in lane order), and how many token replicas each lane holds.
    Draft parts are never grouped with the target's parts, so equal
    geometries do not merge."""

    # ``draft.<sub_pool>``: never a target part name.
    name: str
    lifetime: KVLifetime
    geometry: Union[MHAGeometry, MLAGeometry, StateGeometry]
    runner_layers: Tuple[Tuple[int, ...], ...]
    token_replicas: int = 1

    @property
    def lane_num(self) -> int:
        return sum(len(layers) for layers in self.runner_layers)


def primary_window(windows: Iterable[Optional[int]]) -> Optional[int]:
    """Of the window lengths the target's layers declare, the one a
    single-window reader sizes and retains by: the longest (a window that
    states no length counts as longest). None without windows."""
    windows = list(windows)
    if not windows:
        return None
    return max(windows, key=lambda w: WindowLifetime(window=w).retention())


def kv_layer_decls(
    *,
    full_layer_ids: Sequence[int],
    full_geometry: Union[MHAGeometry, MLAGeometry],
    window_layer_ids: Sequence[int] = (),
    window_geometry: Optional[Union[MHAGeometry, MLAGeometry]] = None,
    window: Optional[int] = None,
    windows: Sequence[WindowLayers] = (),
    state_layer_ids: Sequence[int] = (),
    state_geometry: Optional[StateGeometry] = None,
    checkpoint_interval: Optional[int] = None,
    full_layer_parts: Sequence[FullLayerParts] = (),
) -> Tuple[KVLayerDecl, ...]:
    """One declaration per layer that stores anything, in layer order. A layer
    may hold an attention part and a state part at once. Window layers come as
    ``windows``, one group per window length, or as one group through the
    ``window_*`` arguments. ``full_layer_parts`` are further parts full
    layers keep with their KV, declared after it."""
    windows = list(windows)
    if window_layer_ids:
        assert window_geometry is not None, "window layers need their geometry"
        windows.append(
            WindowLayers(
                layer_ids=tuple(window_layer_ids),
                geometry=window_geometry,
                window=window,
            )
        )
    attending = [set(full_layer_ids), *(set(w.layer_ids) for w in windows)]
    assert sum(map(len, attending)) == len(set().union(*attending)), (
        "a layer attends either fully or through one window"
    )
    assert len({w.window for w in windows}) == len(windows), (
        "layers of one window length form one group"
    )
    parts = {}
    full = KVPartDecl(lifetime=FullLifetime(), geometry=full_geometry)
    for layer_id in full_layer_ids:
        parts.setdefault(layer_id, []).append(full)
    for extra in full_layer_parts:
        stray = set(extra.layer_ids) - set(full_layer_ids)
        assert not stray, f"layers {sorted(stray)} keep a part beside no full KV"
        part = KVPartDecl(lifetime=FullLifetime(), geometry=extra.geometry)
        for layer_id in extra.layer_ids:
            parts[layer_id].append(part)
    for group in windows:
        part = KVPartDecl(
            lifetime=WindowLifetime(window=group.window), geometry=group.geometry
        )
        for layer_id in group.layer_ids:
            parts.setdefault(layer_id, []).append(part)
    if state_layer_ids:
        assert state_geometry is not None, "state layers need their geometry"
        part = KVPartDecl(
            lifetime=StateLifetime(checkpoint_interval=checkpoint_interval),
            geometry=state_geometry,
        )
        for layer_id in state_layer_ids:
            parts.setdefault(layer_id, []).append(part)
    return tuple(
        KVLayerDecl(layer_id=layer_id, parts=tuple(parts[layer_id]))
        for layer_id in sorted(parts)
    )


# A part's owner: the target, or fused draft runner n as ``draft.<n>``
# (`kv/layout/unit.py`'s `draft_owner`).
_OWNER = re.compile(r"target|draft\.(?:0|[1-9][0-9]*)")


class PartDecl(msgspec.Struct, frozen=True, kw_only=True):
    """One part a sub-pool holds, as the planner normalizes every part: its
    name and lifetime, its rows' geometry, the layers that read it (model
    layers for the target's parts, lanes for a draft runner's; none for a part
    with one row per token), who writes it (``"target"``, or ``"draft.<n>"``
    for fused draft runner n), and for a draft replicated over DCP ranks, the
    rows each of the owner's tokens repeats over."""

    name: str
    lifetime: KVLifetime
    geometry: PartGeometry
    layer_ids: Tuple[int, ...] = ()
    owner: str = "target"
    token_replicas: int = 1

    def __post_init__(self):
        if not _OWNER.fullmatch(self.owner):
            raise ValueError(
                f"part {self.name!r} is written by the target or by a fused "
                f"draft runner ('draft.<runner>'); got owner {self.owner!r}"
            )


def token_parts(
    decls: Iterable[KVLayerDecl], *, name: str, geometry: RowGeometry
) -> Tuple[PartDecl, ...]:
    """Part ``name``, one ``geometry`` row per token, in every full and window
    lifetime the target's layers declare: a row beside each token the target
    keeps (a label). A draft's parts come from its placement instead."""
    return tuple(
        PartDecl(name=name, lifetime=lifetime, geometry=geometry)
        for lifetime in target_lifetimes(decls)
        if isinstance(lifetime, (FullLifetime, WindowLifetime))
    )


class TensorPartDecl(msgspec.Struct, frozen=True, kw_only=True):
    """One typed payload per id, optionally repeated over model layers.

    ``shape`` excludes the id and layer axes. Layered tensors have shape
    [layer, id, *shape]; request-wide tensors have shape [id, *shape].
    ``slice_axis`` names the TP axis within shape, or None for replicated data.
    """

    name: str
    shape: Tuple[int, ...]
    dtype: torch.dtype
    layer_ids: Tuple[int, ...] = ()
    reset_value: Union[int, float] = 0
    slice_axis: Optional[int] = None

    def __post_init__(self):
        if not self.name or any(n < 0 for n in self.shape):
            raise ValueError(f"invalid tensor part {self.name!r}: {self.shape}")
        if len(set(self.layer_ids)) != len(self.layer_ids):
            raise ValueError(f"duplicate layers in tensor part {self.name!r}")
        if self.slice_axis is not None and not 0 <= self.slice_axis < len(self.shape):
            raise ValueError(f"invalid TP axis for tensor part {self.name!r}")

    @property
    def row_axis(self) -> int:
        return int(bool(self.layer_ids))

    @property
    def row_bytes(self) -> int:
        return math.prod(self.shape) * max(1, len(self.layer_ids)) * self.dtype.itemsize

    def tensor_shape(self, rows: int) -> Tuple[int, ...]:
        prefix = (len(self.layer_ids),) if self.layer_ids else ()
        return (*prefix, rows, *self.shape)


def with_state_replay(
    geometry: StateGeometry,
    replay: StateReplay,
    *,
    layer_ids: Tuple[int, ...],
    speculative_num_draft_tokens: Optional[int],
) -> StateGeometry:
    """Declare ReplaySSM records in the coordinate space their kernels index."""
    if not (replay.decode or replay.speculative):
        return geometry
    hv, value_dim, key_dim = geometry.temporal_state_shape
    length = replay.cache_len
    if length <= 0:
        raise ValueError("ReplaySSM ring length must be positive")
    if (
        replay.speculative
        and replay.is_kda
        and (
            length & (length - 1)
            or (
                speculative_num_draft_tokens is not None
                and length < 2 * speculative_num_draft_tokens
            )
        )
    ):
        raise ValueError(
            "KDA speculative ring needs a power-of-two length and room for two verify windows"
        )
    if replay.speculative and not replay.is_kda:
        min_len = max(16, speculative_num_draft_tokens or 0)
        if length & (length - 1) or length < min_len:
            raise ValueError(
                "GDN speculative ring needs a power-of-two length of at least "
                f"{min_len} (16 and the draft tokens), got {length}"
            )
    dtype = geometry.conv_dtype if replay.speculative else geometry.temporal_dtype
    ring = [
        TensorPartDecl(
            name="replayssm_d",
            shape=(hv, length, value_dim),
            dtype=dtype,
            layer_ids=layer_ids,
            slice_axis=0,
        ),
        TensorPartDecl(
            name="replayssm_k",
            shape=(replay.key_heads, length, key_dim),
            dtype=dtype,
            layer_ids=layer_ids,
            slice_axis=0,
        ),
        TensorPartDecl(
            name="replayssm_g",
            shape=(hv, length, key_dim) if replay.is_kda else (hv, length),
            dtype=torch.float32,
            layer_ids=layer_ids,
            slice_axis=0,
        ),
    ]
    if replay.speculative and (replay.is_kda or dtype != torch.float32):
        ring.extend(
            (
                TensorPartDecl(
                    name="replayssm_rawv",
                    shape=(hv, length, value_dim),
                    dtype=geometry.conv_dtype,
                    layer_ids=layer_ids,
                    slice_axis=0,
                ),
                TensorPartDecl(
                    name="replayssm_rawk",
                    shape=(replay.key_heads, length, key_dim),
                    dtype=geometry.conv_dtype,
                    layer_ids=layer_ids,
                    slice_axis=0,
                ),
            )
        )
    if replay.speculative and replay.is_kda:
        ring.append(
            TensorPartDecl(
                name="replayssm_beta",
                shape=(hv, length),
                dtype=torch.float32,
                layer_ids=layer_ids,
                slice_axis=0,
            )
        )
    extras, requests = list(geometry.extra_parts), list(geometry.request_parts)
    if replay.speculative:
        # A verify's ring never enters a checkpoint (each commit folds what it
        # accepted into the state): it is the request's, not the slot's.
        requests.extend(ring)
        if not replay.is_kda:
            requests.extend(
                TensorPartDecl(name=name, shape=(), dtype=dtype)
                for name, dtype in (
                    ("replayssm_spec_write_pos", torch.int32),
                    ("replayssm_cache_base", torch.int32),
                    ("replayssm_is_flush", torch.int8),
                )
            )
    else:
        extras.extend(ring)
    if replay.decode:
        extras.append(
            TensorPartDecl(name="replayssm_write_pos", shape=(), dtype=torch.int32)
        )
    return msgspec.structs.replace(
        geometry,
        replay=replay,
        extra_parts=tuple(extras),
        request_parts=tuple(requests),
    )


def with_state_ple(
    geometry: StateGeometry,
    *,
    short_conv_layer_ids=(),
    short_conv_state_shape=None,
    ngram_context_len=0,
    ngram_eos_token_id=0,
    speculative_num_draft_tokens=None,
) -> StateGeometry:
    parts = []
    if short_conv_layer_ids and short_conv_state_shape is not None:
        parts.append(
            TensorPartDecl(
                name="short_conv",
                shape=tuple(short_conv_state_shape),
                dtype=geometry.conv_dtype,
                layer_ids=tuple(short_conv_layer_ids),
            )
        )
    if ngram_context_len:
        parts.append(
            TensorPartDecl(
                name="ngram",
                shape=(ngram_context_len,),
                dtype=torch.int64,
                reset_value=ngram_eos_token_id,
            )
        )
    scratch = (
        ()
        if speculative_num_draft_tokens is None
        else tuple(
            msgspec.structs.replace(
                part,
                name=f"intermediate_{part.name}",
                shape=(speculative_num_draft_tokens, *part.shape),
            )
            for part in parts
        )
    )
    return msgspec.structs.replace(
        geometry,
        extra_parts=(*geometry.extra_parts, *parts),
        scratch_parts=(*geometry.scratch_parts, *scratch),
    )


class Region(msgspec.Struct, frozen=True, kw_only=True):
    """A sub-pool's device memory as a PD peer registers it: one entry per
    buffer, and per entry the slices a peer of another TP size reads. A whole
    page envelope has no slices: both peers must lay it out identically."""

    ptrs: Tuple[int, ...]
    lens: Tuple[int, ...]
    item_lens: Tuple[int, ...]
    dim_per_tensor: Tuple[int, ...] = ()
    conv_shard_groups: Tuple[Any, ...] = ()
    slice_outer_counts: Tuple[int, ...] = ()
    layer_ids: Tuple[int, ...] = ()
    # The token KV byte layout both peers must share, for views that have one.
    kv_layout: Optional[str] = None
