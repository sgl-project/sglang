"""Pre-compile the Mamba2 prefill Triton kernels during engine init.

Triton builds a kernel binary on first launch for each new specialization: a
new set of constexpr flags, an optional tensor argument switching between None
and a tensor (which also changes the autotuner's cache key, so the whole config
sweep runs again), or an integer argument moving between 1, a multiple of 16,
and anything else. In the packed prefill layout the token count reaches the
kernels through the sequence lengths, the chunk counts and the strides of the
conv1d output, so batches of new shapes keep hitting new specializations.

Models that capture prefill CUDA graphs pay for those compiles at capture time.
Models that run prefill eagerly pay for them on live traffic, where one compile
stalls the rank for seconds and, under TP, every rank waiting on its collectives.
``precompile_mamba2_prefill_kernels`` replays the mixer's prefill steps (causal
conv1d, then the SSD chunk scan) on dummy data over a sweep of batch layouts that
covers those classes, so the compiles happen before the engine starts serving.

The Triton causal conv1d also takes the conv cache's strides as constexpr arguments.
The sweep runs on a dense dummy cache, which matches the default pool.
Pools that store the conv state strided (unified memory, the page-major KV
layout) need their own binaries, so ``precompile_mamba2_prefill_conv_for_cache``
reruns the conv on those caches.

``precompile_mamba2_prefill_for_serving`` runs both from the kernel warmup, once
the state pool exists and before CUDA graph capture.
"""

from __future__ import annotations

import logging
import time
from typing import Iterable, Optional

import msgspec
import torch
from torch import nn

from sglang.srt.configs.mamba_utils import Mamba2CacheParams
from sglang.srt.layers.attention.mamba import mamba as mamba_layer
from sglang.srt.layers.attention.mamba.mamba2_metadata import Mamba2Metadata

logger = logging.getLogger(__name__)


class Mamba2PrefillDims(msgspec.Struct, frozen=True, kw_only=True):
    """Per-TP-rank sizes and dtypes of one Mamba2 mixer's prefill inputs."""

    num_heads: int
    head_dim: int
    n_groups: int
    state_size: int
    intermediate_size: int
    conv_dim: int
    conv_kernel: int
    chunk_size: int
    dtype: torch.dtype
    conv_state_dtype: torch.dtype
    ssm_state_dtype: torch.dtype


class Mamba2PrefillParams(msgspec.Struct, frozen=True, kw_only=True):
    """The mixer weights the prefill kernels read (A, D, dt_bias, conv1d)."""

    A: torch.Tensor
    D: torch.Tensor
    dt_bias: torch.Tensor
    conv_weight: torch.Tensor
    conv_bias: Optional[torch.Tensor]
    activation: str


@torch.inference_mode()
def precompile_mamba2_prefill_kernels(
    model: nn.Module,
    *,
    chunk_size: int,
    cache_params: Mamba2CacheParams,
    use_triton_causal_conv: bool,
    max_tokens: Optional[int] = None,
) -> int:
    """Compile the prefill kernels of every distinct Mamba2 mixer in ``model``.

    Mixers with the same sizes and dtypes share their kernels, so each distinct
    shape is swept once. ``max_tokens`` is the largest prefill batch the
    scheduler can build, or None when it has no fixed limit. Returns the number
    of prefill runs (0 without CUDA or without a Mamba2 mixer).
    """
    if not torch.cuda.is_available():
        return 0
    seen = set()
    cases = 0
    for module in model.modules():
        if not isinstance(module, mamba_layer.MambaMixer2):
            continue
        dims, params = _mixer_prefill_inputs(
            mixer=module, chunk_size=chunk_size, cache_params=cache_params
        )
        key = (
            dims,
            params.A.dtype,
            params.D.dtype,
            params.dt_bias.dtype,
            params.conv_bias is None,
            params.activation,
        )
        if key in seen:
            continue
        seen.add(key)
        cases += sweep_mamba2_prefill(
            dims=dims,
            params=params,
            use_triton_causal_conv=use_triton_causal_conv,
            max_tokens=max_tokens,
        )
    return cases


@torch.inference_mode()
def precompile_mamba2_prefill_conv_for_cache(
    mixer_conv_caches: Iterable[tuple[mamba_layer.MambaMixer2, torch.Tensor]],
    *,
    chunk_size: int,
    cache_params: Mamba2CacheParams,
    max_tokens: Optional[int] = None,
) -> int:
    """Compile the Triton causal conv1d for the serving conv caches.

    ``mixer_conv_caches`` pairs each Mamba2 mixer with the conv cache it serves
    from. Caches laid out like the dense dummy of ``precompile_mamba2_prefill_kernels``
    are skipped, as their binaries exist. For any other layout, the conv runs
    over the swept batch layouts on the serving cache itself, with every request
    on the reserved slot 0, so it takes no state memory and no request's state.
    Returns the number of conv runs (0 without CUDA or when every cache is dense).
    """
    if not torch.cuda.is_available():
        return 0
    seen = set()
    cases = 0
    for mixer, conv_states in mixer_conv_caches:
        if not conv_cache_needs_own_compile(conv_states):
            continue
        dims, params = _mixer_prefill_inputs(
            mixer=mixer, chunk_size=chunk_size, cache_params=cache_params
        )
        key = (
            dims,
            params.conv_bias is None,
            params.activation,
            conv_cache_specialization(conv_states),
        )
        if key in seen:
            continue
        seen.add(key)
        cases += sweep_mamba2_prefill_conv(
            dims=dims, params=params, conv_states=conv_states, max_tokens=max_tokens
        )
    return cases


def mamba2_chunk_size(model_config) -> int:
    """The SSD chunk size the Mamba2 backend serves with."""
    return getattr(model_config.hf_text_config, "mamba_chunk_size", 64)


def _mamba2_precompile_plan(model_runner):
    """The model's Mamba2 prefill conv choice and the sweep's token limit, or None
    when this runner serves no Mamba2 prefill to precompile for."""
    from sglang.srt.configs.hybrid_arch import mamba2_config
    from sglang.srt.runtime_context import get_disagg, max_prefill_buffer_tokens

    if (
        model_runner.device != "cuda"
        or mamba2_config(model_runner.model_config) is None
    ):
        return None
    # PD decode workers never run a prefill.
    if get_disagg().disaggregation_mode == "decode":
        return None
    # Models opt in by stating which causal conv function their prefill calls.
    use_triton_causal_conv = getattr(
        model_runner.model, "mamba2_prefill_triton_conv", None
    )
    if use_triton_causal_conv is None:
        return None
    return use_triton_causal_conv, max_prefill_buffer_tokens() or None


def precompile_mamba2_prefill_for_serving(model_runner) -> int:
    """Sweep the Mamba2 prefill kernels once the state pool exists.

    Startup calls this from the kernel warmup, before any CUDA graph capture.
    It runs whether or not a prefill graph will be captured.
    Breakable prefill graphs break at every Mamba2 layer, and capture runs with no
    cached prefix, so capture never compiles the initial-state variants.
    It sweeps the kernels on dense dummy caches, then reruns the conv on any
    strided state pool conv cache.
    Returns the number of prefill and conv runs.
    """
    from sglang.srt.runtime_context import get_memory

    # Elastic EP recapture reruns the warmup; the binaries from the first sweep stay.
    if getattr(model_runner, "_mamba2_prefill_precompiled", False):
        return 0
    plan = _mamba2_precompile_plan(model_runner)
    if plan is None:
        return 0
    use_triton_causal_conv, max_tokens = plan
    chunk_size = mamba2_chunk_size(model_runner.model_config)
    cache_params = _mamba2_cache_params(model_runner)
    logger.info("Precompiling Mamba2 prefill kernels before serving")
    start = time.perf_counter()
    prefill_runs = precompile_mamba2_prefill_kernels(
        model_runner.model,
        chunk_size=chunk_size,
        cache_params=cache_params,
        # The backend forces the Triton conv for the page-major layout.
        use_triton_causal_conv=use_triton_causal_conv
        or get_memory().enable_page_major_kv_layout,
        max_tokens=max_tokens,
    )
    # Either conv choice runs the Triton kernel on the mixer's strided prefill input.
    # So a strided pool conv cache needs its own binaries whatever the model states.
    conv_runs = precompile_mamba2_prefill_conv_for_cache(
        _mamba2_serving_conv_caches(model_runner),
        chunk_size=chunk_size,
        cache_params=cache_params,
        max_tokens=max_tokens,
    )
    if prefill_runs or conv_runs:
        # Release the dummy batches before the CUDA graphs are captured.
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    # Marked only once both sweeps and the cleanup succeed.
    model_runner._mamba2_prefill_precompiled = True
    logger.info(
        "Precompiled Mamba2 prefill kernels in %.1f s "
        "(%d prefill runs, %d conv runs on the state pool's conv cache)",
        time.perf_counter() - start,
        prefill_runs,
        conv_runs,
    )
    return prefill_runs + conv_runs


def _mamba2_cache_params(model_runner) -> Mamba2CacheParams:
    from sglang.srt.configs.hybrid_arch import mamba2_config

    return mamba2_config(model_runner.model_config).mamba2_cache_params


def _mamba2_serving_conv_caches(model_runner):
    """Each Mamba2 mixer with the conv cache its layer reads while serving."""
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
        Mamba2AttnBackend,
    )
    from sglang.srt.layers.attention.tbo_backend import TboAttnBackend

    attn_backend = model_runner.attn_backend
    if isinstance(attn_backend, TboAttnBackend):
        attn_backend = attn_backend.primary
    # Hybrid models wrap the Mamba2 backend; pure SSM models serve from it directly.
    mamba_backend = (
        attn_backend.linear_attn_backend
        if isinstance(attn_backend, HybridLinearAttnBackend)
        else attn_backend
    )
    if not isinstance(mamba_backend, Mamba2AttnBackend):
        return []
    return [
        (mixer, mamba_backend.state_layer_cache(layer_id).conv[0])
        for mixer, layer_id in _mamba2_mixer_layer_ids(model_runner.model)
    ]


def _mamba2_mixer_layer_ids(model: nn.Module):
    """Each Mamba2 mixer with the layer id its decoder layer passes to the backend."""
    for layer in model.modules():
        layer_id = getattr(layer, "layer_id", getattr(layer, "layer_idx", None))
        if layer_id is None:
            continue
        for child in layer.children():
            if isinstance(child, mamba_layer.MambaMixer2):
                yield child, layer_id


def conv_cache_specialization(conv_states: torch.Tensor) -> tuple:
    """What the causal conv1d kernel specializes on about its conv cache: the
    strides (constexpr arguments) and whether the base pointer is 16-byte aligned."""
    return tuple(conv_states.stride()), conv_states.data_ptr() % 16 == 0


def conv_cache_needs_own_compile(conv_states: torch.Tensor) -> bool:
    """Whether a (slots, dim, width) conv cache specializes the causal conv1d
    differently from the dense dummy cache that the main sweep runs on."""
    _, dim, width = conv_states.shape
    return conv_cache_specialization(conv_states) != ((dim * width, width, 1), True)


def sweep_mamba2_prefill_conv(
    *,
    dims: Mamba2PrefillDims,
    params: Mamba2PrefillParams,
    conv_states: torch.Tensor,
    max_tokens: Optional[int] = None,
) -> int:
    """Run the Triton causal conv1d of every swept layout on ``conv_states``.

    Every request writes the reserved slot 0, the pools' target for padding.
    """
    cases = 0
    device = params.A.device
    for seq_lens in prefill_layouts(dims.chunk_size, max_tokens=max_tokens):
        query_start_loc, _ = _packed_batch_indices(seq_lens=seq_lens, device=device)
        cache_indices = torch.zeros(len(seq_lens), dtype=torch.int32, device=device)
        for with_initial_states in (False, True):
            has_initial_states = torch.full(
                (len(seq_lens),), with_initial_states, dtype=torch.bool, device=device
            )
            _run_prefill_conv(
                dims=dims,
                params=params,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                cache_indices=cache_indices,
                has_initial_states=has_initial_states,
                use_triton_causal_conv=True,
                conv_states=conv_states,
            )
            cases += 1
    return cases


def sweep_mamba2_prefill(
    *,
    dims: Mamba2PrefillDims,
    params: Mamba2PrefillParams,
    use_triton_causal_conv: bool,
    max_tokens: Optional[int] = None,
) -> int:
    """Run every swept layout with and without initial states and tracking."""
    cases = 0
    for seq_lens in prefill_layouts(dims.chunk_size, max_tokens=max_tokens):
        for with_initial_states in (False, True):
            for with_track in (False, True):
                cases += run_mamba2_prefill(
                    dims=dims,
                    params=params,
                    seq_lens=seq_lens,
                    with_initial_states=with_initial_states,
                    with_track=with_track,
                    use_triton_causal_conv=use_triton_causal_conv,
                )
    return cases


def run_mamba2_prefill(
    *,
    dims: Mamba2PrefillDims,
    params: Mamba2PrefillParams,
    seq_lens: tuple[int, ...],
    with_initial_states: bool,
    with_track: bool,
    use_triton_causal_conv: bool,
    conv_states: Optional[torch.Tensor] = None,
) -> bool:
    """Run the mixer's prefill conv1d and SSD scan on dummy data.

    Builds the inputs with the same layout ``MambaMixer2.forward`` gives them
    (views into one projection, conv1d output transposed back), because the
    strides are kernel arguments too. ``conv_states`` replaces the dense dummy
    conv cache; it needs a slot per request after slot 0. Returns False when the
    requested variant does not exist for ``seq_lens`` (no request to track).
    """
    device = params.A.device
    c = dims.chunk_size
    num_tokens = sum(seq_lens)

    track_seq_idx = track_end_locs = None
    if with_track:
        tracked, end_locs = _tracked_requests(seq_lens=seq_lens, chunk_size=c)
        if not tracked:
            return False
        track_seq_idx = torch.tensor(tracked, dtype=torch.int64, device=device)
        track_end_locs = torch.tensor(end_locs, dtype=torch.int64, device=device)

    query_start_loc, seq_idx = _packed_batch_indices(seq_lens=seq_lens, device=device)
    # Slot 0 stays free, as the pool reserves it for padding.
    cache_indices = torch.arange(1, len(seq_lens) + 1, dtype=torch.int32, device=device)
    has_initial_states = torch.full(
        (len(seq_lens),), with_initial_states, dtype=torch.bool, device=device
    )
    x, B, C, dt = _run_prefill_conv(
        dims=dims,
        params=params,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        has_initial_states=has_initial_states,
        use_triton_causal_conv=use_triton_causal_conv,
        conv_states=conv_states,
    )

    initial_states = chunk_indices = chunk_offsets = None
    if with_initial_states:
        ssm_states = torch.zeros(
            len(seq_lens) + 1,
            dims.num_heads,
            dims.head_dim,
            dims.state_size,
            dtype=dims.ssm_state_dtype,
            device=device,
        )
        initial_states = torch.where(
            has_initial_states[:, None, None, None], ssm_states[cache_indices], 0
        )
        chunk_indices, chunk_offsets = (
            Mamba2Metadata._query_start_loc_to_chunk_indices_offsets(
                query_start_loc=query_start_loc,
                chunk_size=c,
                total_seqlens=num_tokens,
            )
        )

    out = torch.empty(
        num_tokens, dims.num_heads * dims.head_dim, dtype=dims.dtype, device=device
    )
    # Same arguments as the prefill branch of MambaMixer2.forward.
    mamba_layer.mamba_chunk_scan_combined(
        x.view(1, num_tokens, dims.num_heads, dims.head_dim),
        dt.unsqueeze(0),
        params.A,
        B.view(1, num_tokens, dims.n_groups, -1),
        C.view(1, num_tokens, dims.n_groups, -1),
        chunk_size=c,
        D=params.D,
        z=None,
        dt_bias=params.dt_bias,
        seq_idx=seq_idx,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        cu_seqlens=query_start_loc,
        initial_states=initial_states,
        return_varlen_states=True,
        return_final_states=False,
        return_track_states=True,
        track_seq_idx=track_seq_idx,
        track_end_locs=track_end_locs,
        dt_softplus=True,
        dt_limit=(0.0, float("inf")),
        out=out.view(1, num_tokens, -1, dims.head_dim),
        state_dtype=dims.ssm_state_dtype,
    )
    return True


def prefill_layouts(
    chunk_size: int, max_tokens: Optional[int] = None
) -> list[tuple[int, ...]]:
    """Per-request token counts of the swept prefill batches.

    Crosses request counts with batch token counts so that the request count,
    the token count and the chunk count each take all of Triton's integer
    classes (1, a multiple of 16, neither) in combination, with tokens split
    as evenly as possible. Two more layouts start long requests off the chunk
    grid, so the state-tracking path sees one and two tracked requests.

    With initial states, the kernels also take the number of logical chunks:
    the chunk count plus one for every request boundary that falls inside a
    chunk. The last group of layouts moves that number through its classes for
    each token count by putting 1-token requests in front.

    ``max_tokens`` caps the batch size at the largest prefill the scheduler
    can build. Under the cap, the two largest token counts of each class
    replace the ones that no longer fit.
    """
    c = chunk_size
    request_counts = (1, 2, 3, 16, 17)
    token_counts = (1, 7, 16, c + 44, 2 * c, 16 * c - 1, 16 * c)
    if max_tokens is not None and max_tokens < 16 * c:
        largest = (max_tokens // 16 * 16, max_tokens - (max_tokens % 16 == 0))
        token_counts = tuple(
            dict.fromkeys(
                [t for t in token_counts if t <= max_tokens]
                + [t for t in largest if t > 0]
            )
        )
    layouts = []
    for num_tokens in token_counts:
        for num_seqs in request_counts:
            if num_seqs > num_tokens:
                continue
            base, extra = divmod(num_tokens, num_seqs)
            layouts.append(tuple(base + (i < extra) for i in range(num_seqs)))
    layouts.append((c + 44, 2 * c + 7))
    layouts.append((c + 44, 2 * c + 7, 3 * c))
    # 17 tokens: the only way to get 16 logical chunks in one chunk with a
    # token count that is neither 1 nor a multiple of 16.
    for num_tokens in token_counts + (17,):
        num_chunks = -(-num_tokens // c)
        for num_logical in (1, 16, 32, num_chunks + 1, num_chunks + 2):
            # Each 1-token request in front ends off the chunk grid and adds
            # one logical chunk.
            num_short = num_logical - num_chunks
            if 0 <= num_short < num_tokens:
                layouts.append((1,) * num_short + (num_tokens - num_short,))
    if max_tokens is not None:
        layouts = [layout for layout in layouts if sum(layout) <= max_tokens]
    return list(dict.fromkeys(layouts))


def _run_prefill_conv(
    *,
    dims: Mamba2PrefillDims,
    params: Mamba2PrefillParams,
    seq_lens: tuple[int, ...],
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_states: torch.Tensor,
    use_triton_causal_conv: bool,
    conv_states: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the causal conv1d on a dummy projection; return x, B, C and dt.

    Without ``conv_states``, the conv cache is a dense dummy, laid out like the
    default state pool's.
    """
    device = params.A.device
    num_tokens = sum(seq_lens)
    projected = torch.zeros(
        num_tokens,
        dims.intermediate_size + dims.conv_dim + dims.num_heads,
        dtype=dims.dtype,
        device=device,
    )
    _, hidden_states_B_C, dt = torch.split(
        projected, [dims.intermediate_size, dims.conv_dim, dims.num_heads], dim=-1
    )
    if conv_states is None:
        conv_states = torch.zeros(
            len(seq_lens) + 1,
            dims.conv_dim,
            dims.conv_kernel - 1,
            dtype=dims.conv_state_dtype,
            device=device,
        )
    conv_fn = (
        mamba_layer.causal_conv1d_fn_triton
        if use_triton_causal_conv
        else mamba_layer.causal_conv1d_fn
    )
    # Same arguments as the prefill branch of MambaMixer2.forward.
    hidden_states_B_C = conv_fn(
        hidden_states_B_C.transpose(0, 1),
        params.conv_weight,
        params.conv_bias,
        activation=params.activation,
        conv_states=conv_states,
        has_initial_state=has_initial_states,
        cache_indices=cache_indices,
        query_start_loc=query_start_loc,
        seq_lens_cpu=list(seq_lens),
    ).transpose(0, 1)[:num_tokens]
    groups_state_size = dims.n_groups * dims.state_size
    x, B, C = torch.split(
        hidden_states_B_C,
        [dims.intermediate_size, groups_state_size, groups_state_size],
        dim=-1,
    )
    return x, B, C, dt


def _packed_batch_indices(
    *, seq_lens: tuple[int, ...], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return query_start_loc (int32) and the per-token request index."""
    query_start_loc = torch.zeros(len(seq_lens) + 1, dtype=torch.int32)
    query_start_loc[1:] = torch.tensor(seq_lens).cumsum(0)
    query_start_loc = query_start_loc.to(device)
    seq_idx = torch.repeat_interleave(
        torch.arange(len(seq_lens), dtype=torch.int32, device=device),
        query_start_loc.diff(),
        output_size=sum(seq_lens),
    ).unsqueeze(0)
    return query_start_loc, seq_idx


def _tracked_requests(
    *, seq_lens: tuple[int, ...], chunk_size: int
) -> tuple[list[int], list[int]]:
    """Requests whose tracked state must be recomputed off the chunk grid.

    Mirrors the Mamba2 branch of the hybrid backend's track metadata: a request
    of at least one chunk that starts off the grid of the flattened batch.
    """
    seq_idx, end_locs = [], []
    start = 0
    for i, seq_len in enumerate(seq_lens):
        aligned_len = (seq_len // chunk_size) * chunk_size
        if aligned_len > 0 and start % chunk_size != 0:
            seq_idx.append(i)
            end_locs.append(start + aligned_len)
        start += seq_len
    return seq_idx, end_locs


def _mixer_prefill_inputs(
    *,
    mixer: mamba_layer.MambaMixer2,
    chunk_size: int,
    cache_params: Mamba2CacheParams,
) -> tuple[Mamba2PrefillDims, Mamba2PrefillParams]:
    """Read one mixer's per-TP-rank sizes, dtypes and weights.

    The weights are copied to the current CUDA device when they live elsewhere,
    as with CPU offload, since serving runs the kernels on the GPU.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    tp_size = mixer.tp_size
    conv_weight = mixer.conv1d.weight.to(device)
    dims = Mamba2PrefillDims(
        num_heads=mixer.num_heads // tp_size,
        head_dim=mixer.head_dim,
        n_groups=mixer.n_groups // tp_size,
        state_size=mixer.ssm_state_size,
        intermediate_size=mixer.intermediate_size // tp_size,
        conv_dim=mixer.conv_dim // tp_size,
        conv_kernel=conv_weight.size(2),
        chunk_size=chunk_size,
        dtype=conv_weight.dtype,
        conv_state_dtype=cache_params.dtype.conv,
        ssm_state_dtype=cache_params.dtype.temporal,
    )
    conv_bias = mixer.conv1d.bias
    params = Mamba2PrefillParams(
        A=mixer.A.to(device),
        D=mixer.D.to(device),
        dt_bias=mixer.dt_bias.to(device),
        conv_weight=conv_weight.view(conv_weight.size(0), conv_weight.size(2)),
        conv_bias=None if conv_bias is None else conv_bias.to(device),
        activation=mixer.activation,
    )
    return dims, params
