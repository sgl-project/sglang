"""NPU interleaved RoPE cos/sin cache for DeepSeek-V4 on Ascend.

RoPE tables depend only on the RoPE configuration and device; layers with the
same configuration share one Dsv4NpuRoPE instance. Tables are built once at
init and registered as buffers on the shared rotary_emb, so model.to() moves
them and a captured aclgraph sees stable tensors; decode only does index_select.

mscale: cos/sin stored in freqs_cis must already be pre-multiplied by the YARN
mscale at precompute time (see precompute_freqs_cis). We just read what's stored.
"""

from typing import Optional

import torch


_HALF_SPLIT_TABLES: dict[
    tuple[tuple[tuple[str, object], ...], str], torch.Tensor
] = {}


def _rope_config_key(rope_kwargs: dict) -> tuple[tuple[str, object], ...]:
    return tuple(sorted(rope_kwargs.items()))


def shared_half_split_table(rope_kwargs: dict, device: torch.device) -> torch.Tensor:
    """[max_pos, rope_dim] fp32 [cos | sin] table shared across layers.

    The table is a pure function of the rope kwargs, so one entry per
    (kwargs, device) serves every layer with the same RoPE configuration;
    layers with a distinct compress ratio get their own.
    """
    key = (_rope_config_key(rope_kwargs), str(device))
    table = _HALF_SPLIT_TABLES.get(key)
    if table is None:
        from sglang.kernels.ops.attention.dsv4.rope import precompute_cos_sin_table

        table = precompute_cos_sin_table(**rope_kwargs).to(device)
        _HALF_SPLIT_TABLES[key] = table
    return table


class Dsv4NpuRoPE:
    """Interleaved cos/sin tables, layout [c0,c0,c1,c1,...] / [s0,s0,s1,s1,...]."""

    # id(freqs_cis) -> instance. freqs_cis is a module buffer, lives with the model.
    _instances: dict[int, "Dsv4NpuRoPE"] = {}
    # (rope config, device) -> shared instance.
    _keyed_instances: dict[
        tuple[tuple[tuple[str, object], ...], str], "Dsv4NpuRoPE"
    ] = {}

    def __init__(
        self,
        freqs_cis: torch.Tensor,
        rotary_emb: Optional[object] = None,
        rope_kwargs: Optional[dict] = None,
    ) -> None:
        self.freqs_cis = freqs_cis
        # cos/sin registered as buffers on this module (None -> fall back to _tables).
        self.rotary_emb = rotary_emb
        self.rope_kwargs = rope_kwargs
        # Contiguous real/imag halves of complex freqs_cis [max_pos, rope_dim/2];
        # .real/.imag are strided views, materialize once to avoid per-call
        # strided reads.
        self._real_imag: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._tables: dict[
            tuple[torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        # [max_pos, rope_dim] fp32 [cos | sin] half-split table for the vendored
        # fused-transform kernels; built lazily when a fused writer needs it.
        self._half_split: Optional[torch.Tensor] = None

    @classmethod
    def for_freqs(
        cls,
        freqs_cis: torch.Tensor,
        rotary_emb: Optional[object] = None,
        *,
        rope_kwargs: Optional[dict] = None,
    ) -> "Dsv4NpuRoPE":
        # rotary_emb is only used at creation; callers sharing a warmed-up freqs_cis may omit it.
        if rope_kwargs is not None:
            key = (_rope_config_key(rope_kwargs), str(freqs_cis.device))
            inst = cls._keyed_instances.get(key)
            if inst is not None:
                if rotary_emb is not None and inst.rotary_emb is None:
                    inst._attach_rotary_emb(rotary_emb)
                cls._instances[id(freqs_cis)] = inst
                return inst
        inst = cls._instances.get(id(freqs_cis))
        if (
            inst is not None
            and inst.rope_kwargs is None
            and inst.freqs_cis is not freqs_cis
        ):
            inst = None
        if inst is not None:
            if rotary_emb is not None and inst.rotary_emb is None:
                inst._attach_rotary_emb(rotary_emb)
            return inst
        inst = cls(freqs_cis, rotary_emb, rope_kwargs)
        cls._instances[id(freqs_cis)] = inst
        if rope_kwargs is not None:
            cls._keyed_instances[
                (_rope_config_key(rope_kwargs), str(freqs_cis.device))
            ] = inst
        return inst

    def _attach_rotary_emb(self, rotary_emb: object) -> None:
        self.rotary_emb = rotary_emb
        for (dtype, _device), (cos, sin) in self._tables.items():
            cos_name, sin_name = self._buffer_names(dtype)
            self._register_or_set_buffer(cos_name, cos)
            self._register_or_set_buffer(sin_name, sin)
        if self._half_split is not None:
            self._register_or_set_buffer(
                "_npu_half_split_rope_cache_float32", self._half_split
            )

    def _contig_real_imag(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._real_imag is None:
            self._real_imag = (
                self.freqs_cis.real.contiguous(),
                self.freqs_cis.imag.contiguous(),
            )
        return self._real_imag

    @staticmethod
    def _build_interleaved_table(src: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        max_pos, half_dim = src.shape
        table = torch.empty((max_pos, half_dim * 2), dtype=dtype, device=src.device)
        # Broadcast each strided real/imag value directly into its final pair.
        table.view(max_pos, half_dim, 2).copy_(src.unsqueeze(-1))
        return table

    @staticmethod
    def _buffer_names(dtype: torch.dtype) -> tuple[str, str]:
        suffix = str(dtype).replace("torch.", "").replace(".", "_")
        return (
            f"_npu_interleaved_rope_cos_cache_{suffix}",
            f"_npu_interleaved_rope_sin_cache_{suffix}",
        )

    def _register_or_set_buffer(self, name: str, tensor: torch.Tensor) -> None:
        owner = self.rotary_emb
        if hasattr(owner, "register_buffer"):
            if name in getattr(owner, "_buffers", {}):
                setattr(owner, name, tensor)
            else:
                owner.register_buffer(name, tensor, persistent=False)
        else:
            setattr(owner, name, tensor)

    def ensure_tables(
        self, dtype: torch.dtype, *, allow_build: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Returns [max_pos, rope_dim] tables. Call once at init (allow_build=True);
        # Decode uses allow_build=False to keep table construction out of the graph.
        expected_shape = (self.freqs_cis.shape[0], self.freqs_cis.shape[1] * 2)

        if self.rotary_emb is not None:
            cos_name, sin_name = self._buffer_names(dtype)
            cos = getattr(self.rotary_emb, cos_name, None)
            sin = getattr(self.rotary_emb, sin_name, None)
            if (
                cos is not None
                and sin is not None
                and tuple(cos.shape) == expected_shape
                and tuple(sin.shape) == expected_shape
                and cos.dtype == dtype
                and sin.dtype == dtype
                and cos.device == self.freqs_cis.device
                and sin.device == self.freqs_cis.device
            ):
                return cos, sin
        else:
            cached = self._tables.get((dtype, self.freqs_cis.device))
            if cached is not None:
                cos, sin = cached
                if (
                    tuple(cos.shape) == expected_shape
                    and tuple(sin.shape) == expected_shape
                ):
                    return cached

        if not allow_build:
            raise RuntimeError(
                "NPU interleaved RoPE cache is missing in a no-build path. "
                "Initialize it before forward to keep table construction out of decode."
            )

        real, imag = self._contig_real_imag()
        cos = self._build_interleaved_table(real, dtype)
        sin = self._build_interleaved_table(imag, dtype)

        if self.rotary_emb is not None:
            cos_name, sin_name = self._buffer_names(dtype)
            self._register_or_set_buffer(cos_name, cos)
            self._register_or_set_buffer(sin_name, sin)
        else:
            self._tables[(dtype, self.freqs_cis.device)] = (cos, sin)
        return cos, sin

    def ensure_half_split(self) -> torch.Tensor:
        """[max_pos, rope_dim] fp32 with [cos | sin] halves per row.

        The vendored fused-transform kernels gather rotary coefficients from
        this layout with lane selects: lane i reads cos at ``i % (dim/2)`` and
        sin at ``i % (dim/2) + dim/2``, so one rope_dim-wide row carries both
        members of every rotary pair. Registered like ``ensure_tables`` so a
        captured graph sees a stable tensor that model moves keep carrying.
        """
        expected_shape = (self.freqs_cis.shape[0], self.freqs_cis.shape[1] * 2)

        name = "_npu_half_split_rope_cache_float32"
        if self.rotary_emb is not None:
            cached = getattr(self.rotary_emb, name, None)
            if (
                cached is not None
                and tuple(cached.shape) == expected_shape
                and cached.dtype == torch.float32
                and cached.device == self.freqs_cis.device
            ):
                return cached
        elif self._half_split is not None:
            cached = self._half_split
            if (
                tuple(cached.shape) == expected_shape
                and cached.dtype == torch.float32
                and cached.device == self.freqs_cis.device
            ):
                return cached

        if self.rope_kwargs is not None:
            table = shared_half_split_table(self.rope_kwargs, self.freqs_cis.device)
        else:
            real, imag = self._contig_real_imag()
            table = torch.cat([real, imag], dim=-1).to(torch.float32).contiguous()
        self._half_split = table
        if self.rotary_emb is not None:
            self._register_or_set_buffer(name, table)
        return table

    def get_cos_sin(
        self,
        positions: torch.Tensor,
        dtype: torch.dtype,
        *,
        view_4d: bool = False,
        inverse: bool = False,
        allow_build: bool = True,
        cache_dtype: Optional[torch.dtype] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # positions: [T]. Returns [T, rope_dim], or [T, 1, 1, rope_dim] if view_4d.
        # Position-gathered tensors are forward-local; do not cache across forwards
        # or MTP decode reuses the previous step's RoPE when only positions change.
        cache_dtype = dtype if cache_dtype is None else cache_dtype
        cos_cache, sin_cache = self.ensure_tables(cache_dtype, allow_build=allow_build)
        cos = cos_cache.index_select(0, positions)
        sin = sin_cache.index_select(0, positions)
        if inverse:
            sin = -sin
        if cos.dtype != dtype:
            cos = cos.to(dtype)
            sin = sin.to(dtype)
        if view_4d:
            rope_dim = cos.shape[-1]
            cos = cos.view(-1, 1, 1, rope_dim)
            sin = sin.view(-1, 1, 1, rope_dim)
        return cos, sin

    @staticmethod
    def apply_rotary_mul_inplace(
        q_rope: torch.Tensor,
        kv_rope: Optional[torch.Tensor],
        cos4: torch.Tensor,
        sin4: torch.Tensor,
        qk_nope_dim: int = 0,
    ) -> None:
        # q_rope: [T, n_heads, head_dim]; cos4/sin4: [T, 1, 1, rope_dim];
        # kv_rope: [T, 1, head_dim] or None. Prefer the NPU kernel: torch accumulates
        # bf16 muls in bf16 while the kernel uses fp32; drift compounds and flips argmax.
        rope_dim = cos4.shape[-1]
        from sgl_kernel_npu.operators.rope import inplace_partial_rotary_mul

        inplace_partial_rotary_mul(
            q_rope.unsqueeze(1),
            cos4,
            sin4,
            rotary_mode="interleave",
            partial_slice=[qk_nope_dim, qk_nope_dim + rope_dim],
        )
        if kv_rope is not None:
            if kv_rope.dim() == 3:
                kv_view = kv_rope.unsqueeze(1)
            else:
                kv_view = kv_rope.view(-1, 1, 1, rope_dim)
            inplace_partial_rotary_mul(
                kv_view,
                cos4,
                sin4,
                rotary_mode="interleave",
                partial_slice=[qk_nope_dim, qk_nope_dim + rope_dim],
            )


def draft_rope_(x, positions, freqs_cis, rope_dim, *, inverse=False):
    cos, sin = Dsv4NpuRoPE.for_freqs(freqs_cis).get_cos_sin(
        positions, x.dtype, view_4d=True, inverse=inverse, cache_dtype=torch.float32
    )
    Dsv4NpuRoPE.apply_rotary_mul_inplace(x, None, cos, sin, x.shape[-1] - rope_dim)


def draft_query_rope(q, positions, freqs_cis, rope_dim, norm_weight, eps, q_out):
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

    # The 910 path indexes real cos/sin tables (no complex gather). Keep the
    # 950 no-norm path and its fused FP8 output when requested.
    if norm_weight is None and not is_npu_arch22():
        if q_out is not None and q_out.dtype == torch.float8_e4m3fn:
            from sglang.kernels.ops.attention.dsv4 import fused_q_norm_rope

            fused_q_norm_rope(q, q_out, None, freqs_cis, positions)
            return q_out
        tail = q[..., -rope_dim:]
        pairs = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)))
        rotated = pairs * freqs_cis[positions][:, None, :]
        tail.copy_(torch.view_as_real(rotated).flatten(-2))
    else:
        if norm_weight is not None:
            from sgl_kernel_npu.operators import norm as npu_norm_ops

            q = npu_norm_ops.rms_norm(q, norm_weight, eps)[0]
        draft_rope_(q, positions, freqs_cis, rope_dim)
    return q if q_out is None else q_out.copy_(q)


# Per-forward memo of position-gathered (cos, sin), stashed on the ForwardBatch
# under this attribute by prime_rope_cos_sin (the single writer).
_ROPE_MEMO_ATTR = "_dsv4_npu_rope_memo"


def prime_rope_cos_sin(
    attn_modules,
    forward_batch,
    positions,
    *,
    cache_dtype: torch.dtype = torch.bfloat16,
    allow_build: bool = False,
) -> None:
    """Gather one BF16 cos/sin pair per frequency table for this forward."""
    memo: dict = {}
    for attn in attn_modules:
        freqs_cis = attn.freqs_cis
        fwd_key = (id(freqs_cis), torch.bfloat16, False)
        if fwd_key in memo:
            continue
        cos, sin = Dsv4NpuRoPE.for_freqs(
            freqs_cis, getattr(attn, "rotary_emb", None)
        ).get_cos_sin(
            positions,
            torch.bfloat16,
            view_4d=True,
            inverse=False,
            allow_build=allow_build,
            cache_dtype=cache_dtype,
        )
        memo[fwd_key] = (positions, cos, sin)
        memo[(id(freqs_cis), torch.bfloat16, True)] = (positions, cos, -sin)
    setattr(forward_batch, _ROPE_MEMO_ATTR, memo)


def rope_cos_sin(
    freqs_cis: torch.Tensor,
    rotary_emb,
    forward_batch,
    positions: torch.Tensor,
    dtype: torch.dtype,
    *,
    inverse: bool = False,
    cache_dtype: Optional[torch.dtype] = None,
    allow_build: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the current forward's RoPE rows or gather them from the table."""
    memo = getattr(forward_batch, _ROPE_MEMO_ATTR, None)
    entry = memo.get((id(freqs_cis), dtype, inverse)) if memo is not None else None
    if entry is not None and entry[0] is positions:
        return entry[1], entry[2]
    # bf16 tables are ensured at layer init; gathering in the activation dtype
    # skips the fp32-gather + cast pair. Bit-identical values: rounding the
    # table once equals rounding each gathered element.
    if cache_dtype is None:
        cache_dtype = dtype if dtype == torch.bfloat16 else torch.float32
    return Dsv4NpuRoPE.for_freqs(freqs_cis, rotary_emb).get_cos_sin(
        positions,
        dtype,
        view_4d=True,
        inverse=inverse,
        allow_build=allow_build,
        cache_dtype=cache_dtype,
    )
