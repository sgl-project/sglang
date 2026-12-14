# SPDX-License-Identifier: Apache-2.0
"""One resident GEN graph for repeated noisy passes of the first RGB chunk."""

from contextlib import contextmanager
from itertools import chain
from threading import Lock
from typing import NamedTuple

import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.sample.cosmos3_multiview import (
    COSMOS3_MULTIVIEW_HEIGHT,
    COSMOS3_MULTIVIEW_WIDTH,
)
from sglang.multimodal_gen.runtime.breakable_cuda_graph.replay_token import (
    get_request_lora_graph_key,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos3_sim_auto import ChunkReuse
from sglang.multimodal_gen.runtime.models.dits.cosmos3_simulation.multiview_fa4 import (
    Fa4BlockSparsity,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos3_simulation.sim_auto_attention import (
    ReplayFa4Mask,
)

# One qualified SM103 FA4 problem size. Two neighboring K lengths share
# the same graph by appending at most one invisible tile to the shorter one.
_PADDED_Q, _CAPACITY = 1024, 5888
_TILE = (256, 128)
_LOCK = Lock()


class _Layout(NamedTuple):
    current: int
    history: int
    frames: int
    latent_frames: int


def _accepts(mask, layout):
    return (
        isinstance(mask, ReplayFa4Mask)
        and (mask.q_len, mask.padded_q_len) == (layout.current, _PADDED_Q)
        and mask.padded_kv_len - _TILE[1] < mask.kv_len <= mask.padded_kv_len
        and mask.padded_kv_len in (_CAPACITY - _TILE[1], _CAPACITY)
        and (mask.sparsity.q_block_size, mask.sparsity.kv_block_size) == _TILE
    )


def _sparse_inputs(mask):
    s = mask.sparsity
    partial, full, groups = s.partial_indices, s.full_indices, s.k_group_ids
    if mask.padded_kv_len < _CAPACITY:
        # Append an unused tile without changing any counts. The first
        # empty history row has the run id for invisible padding keys.
        tile = mask.padded_kv_len // s.kv_block_size
        partial = torch.nn.functional.pad(partial, (0, 1), value=tile)
        full = torch.nn.functional.pad(full, (0, 1), value=tile)
        hole = groups[mask.q_len : mask.q_len + 1]
        groups = torch.cat((groups, hole.expand(s.kv_block_size)))
    return (
        s.partial_counts,
        partial,
        s.full_counts,
        full,
        s.q_word_base,
        groups,
        s.allowed_words,
    )


def _stage_kv(storage, current, captions, history):
    """The empty ring stays zero. Only current is writable after staging."""
    q = current[0][0].size(1)
    start = q + history
    stop = start + captions[0][0].size(1)
    for dest, chunk, text in zip(storage, current, captions, strict=True):
        for buf, kv, cap in zip(dest, chunk, text, strict=True):
            buf[:, :q].copy_(kv)
            buf[:, start:stop].copy_(cap)
    storage[:, :, :, stop:].zero_()


def _model_state(model):
    layers = model.gen_layers
    return (
        torch.is_inference_mode_enabled(),
        torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else None,
        tuple((id(m), m.training) for m in layers.modules()),
        tuple(
            (id(t), t.data_ptr(), t.shape, t.stride(), t.dtype, t.device)
            for t in chain(layers.parameters(), layers.buffers())
        ),
    )


class _Gen:
    def __init__(self, model, device, layout):
        self.layout = layout
        self.model = model
        self.state = _model_state(model)
        self.stream = torch.cuda.current_stream(device)
        self.storage = torch.zeros(
            (len(model.gen_layers), 2, 1, _CAPACITY, 8, 128),
            device=device,
            dtype=torch.bfloat16,
        )
        self.packed = [(k, v) for k, v in self.storage]

        def view(start, stop):
            return [(k[:, start:stop], v[:, start:stop]) for k, v in self.packed]

        end = layout.current + layout.history
        self.current = view(0, layout.current)
        self.history = view(layout.current, end)
        self.captions = view(end, _CAPACITY)

    def __call__(self, hidden, cos_sin_cache, rope_positions, rows, sparse):
        mask = ReplayFa4Mask(
            Fa4BlockSparsity(*sparse, *_TILE),
            self.layout.current,
            _CAPACITY,
            _PADDED_Q,
            _CAPACITY,
        )
        hidden, _ = self.model._run_gen_layers(
            hidden,
            cos_sin_cache=cos_sin_cache,
            rope_positions=rope_positions,
            und_kv=self.captions,
            history_kv=self.history,
            mask=mask,
            kv_only=False,
            replay=ChunkReuse(rows=rows, layer_kv=self.current),
            assembled=self.packed,
        )
        return hidden


class FirstChunkGraph:
    """Request-local binding. Only the runner and its storage outlive the chunk."""

    def __init__(self, runner, warmup, slots):
        self.slots = slots
        self.runner = runner
        self.warmup = warmup
        self.bound = None
        self.enabled = True
        self.key_len = None
        self.reduced_mask = None

    def _owns_workspace(self):
        gen = self.runner.transformer
        return (
            gen.model.first_chunk_runner is self.runner
            and not get_request_lora_graph_key()
            and torch.cuda.current_stream() == gen.stream
        )

    def stage(self, current, captions, mask):
        gen = self.runner.transformer
        layout = gen.layout
        if (
            not self.enabled
            or self.bound is not None
            or self.slots
            or not self._owns_workspace()
            or not _accepts(mask, layout)
        ):
            return False
        for layers, length in (
            (current, layout.current),
            (captions, mask.kv_len - layout.current - layout.history),
        ):
            if len(layers) != len(gen.current):
                return False
            if any(len(pair) != 2 for pair in layers):
                return False
            if any(
                t.shape != (1, length, 8, 128)
                or t.dtype != torch.bfloat16
                or t.device != self.runner.device
                or not t.is_contiguous()
                for pair in layers
                for t in pair
            ):
                return False
        _stage_kv(gen.storage, current, captions, layout.history)
        current[:] = gen.current
        self.bound = current
        self.key_len = mask.kv_len
        return True

    def require_owner(self, current):
        # Eager misses and the final clean pass also write through these
        # aliases. They must stay ordered with the next request's staging.
        gen = self.runner.transformer
        if (
            not self._owns_workspace()
            or current is not self.bound
            or current is None
            or len(current) != len(gen.current)
            or any(live is not fixed for live, fixed in zip(current, gen.current))
        ):
            raise RuntimeError("First-chunk GEN workspace ownership changed")

    def _capture(self, args):
        if self.runner.capture(**args):
            return True
        # A rejected capture can leave dry-run writes on the capture stream.
        # Drain those before eager reuses the same current K/V views.
        torch.cuda.synchronize(self.runner.device)
        return False

    def run(self, hidden, cache, positions, mask, reuse):
        runner = self.runner
        gen = runner.transformer
        self.require_owner(reuse.layer_kv)
        q = gen.layout.current
        if (
            not self.enabled
            or self.slots
            or not _accepts(mask, gen.layout)
            or mask.kv_len != self.key_len
        ):
            return None
        if (
            hidden.shape != (1, q // 2, gen.model.hidden_size)
            or hidden.dtype != torch.bfloat16
            or cache.shape != (q, 128)
            or cache.dtype != torch.float32
            or positions.shape != (q // 2,)
            or positions.dtype != torch.long
            or reuse.rows.shape != positions.shape
            or reuse.rows.dtype != torch.long
        ):
            return None
        if self.reduced_mask is None:
            self.reduced_mask = mask, _sparse_inputs(mask)
        cached_mask, sparse = self.reduced_mask
        if cached_mask is not mask:
            return None
        args = dict(
            hidden=hidden,
            cos_sin_cache=cache,
            rope_positions=positions,
            rows=reuse.rows,
            sparse=sparse,
        )
        if any(
            t.device != runner.device or not t.is_contiguous()
            for t in (hidden, cache, positions, reuse.rows, *sparse)
        ):
            return None
        if self.warmup and not runner.entries and not self._capture(args):
            return None
        entry = runner.entries.get(runner._signature(args))
        if entry is None or entry.num_segments != 1:
            return None
        return runner(**args)


def _eligible(stage, batch, session, device):
    args = stage.server_args
    q = 2 * session.rgb_grid.tokens_per_frame
    ring = session.ring

    # Only the resident SM103 inference path has been validated.
    if not (
        args.enable_breakable_cuda_graph
        and args.num_gpus == 1
        and envs.SGLANG_ENABLE_FUSED_QKNORM_ROPE
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (10, 3)
    ):
        return False
    if (
        args.should_start_component_on_cpu("transformer")
        or args.should_use_fsdp_for_component("transformer")
        or args.enable_torch_compile
        or args.dit_layerwise_offload
    ):
        return False
    if args.lora_path or args.lora_paths or get_request_lora_graph_key():
        return False
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False

    if not (
        stage.transformer.can_capture_first_chunk
        and stage.ulysses is None
        and stage.attention_backend == "fa4"
        and batch.sampling_params is not None
        and batch.sampling_params.quality == "lossless"
    ):
        return False

    # The graph reuses rows of one RGB view without a target frame.
    if not (
        session.num_views == 1
        and not session.joint
        and not session.rgb_condition_frames
        and session.reuse_enabled
    ):
        return False

    if not (
        session.fps == stage.manifest.default_fps
        and (batch.height, batch.width)
        == (COSMOS3_MULTIVIEW_HEIGHT, COSMOS3_MULTIVIEW_WIDTH)
        and batch.num_inference_steps == len(stage.manifest.t_list) > 1
        and session.latent_frames > stage.manifest.frames_per_chunk
    ):
        return False

    # The empty history and captions must fit the warmup layout.
    if ring.slots:
        return False
    if not (
        ring.cache_chunks == stage.manifest.cache_chunks
        and ring.capacity == q * stage.manifest.frames_per_chunk * ring.cache_chunks
        and _PADDED_Q - _TILE[0] < q <= _PADDED_Q
        and _CAPACITY - 2 * _TILE[1]
        < session.captions.num_tokens + q + ring.capacity
        <= _CAPACITY
    ):
        return False

    return (
        len(stage.transformer.gen_layers) == stage.transformer.num_hidden_layers
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and not any(
            m._forward_hooks or m._forward_pre_hooks
            for m in stage.transformer.modules()
        )
    )


@contextmanager
def first_chunk_graph(stage, batch, session):
    model = stage.transformer
    device = session.und_kv[0][0].device
    if not _eligible(stage, batch, session, device) or not _LOCK.acquire(
        blocking=False
    ):
        yield None
        return
    binding = None
    try:
        # One control and one generated RGB frame. Freeze the warmup horizon
        # and ring geometry, but allow different caption lengths in the bucket.
        layout = _Layout(
            2 * session.rgb_grid.tokens_per_frame,
            session.ring.capacity,
            batch.num_frames,
            session.latent_frames,
        )
        runner = model.first_chunk_runner
        if runner is not None and (
            runner.device != device or runner.transformer.state != _model_state(model)
        ):
            model.release_cuda_graphs("GEN placement changed")
            runner = None
        if runner is None and batch.is_warmup:
            from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
                BaseBreakableCudaGraphRunner,
            )

            try:
                runner = BaseBreakableCudaGraphRunner(
                    _Gen(model, device, layout), device
                )
            except torch.cuda.OutOfMemoryError:
                stage.log_warning("Not enough memory for the first-chunk GEN graph.")
            model.first_chunk_runner = runner
        if (
            runner is None
            or runner.transformer.layout != layout
            or (not batch.is_warmup and not runner.entries)
        ):
            yield None
            return
        binding = FirstChunkGraph(runner, batch.is_warmup, session.ring.slots)
        yield binding
        if binding.bound is not None:
            binding.require_owner(binding.bound)
        if not runner.entries or any(
            e.num_segments != 1 for e in runner.entries.values()
        ):
            model.release_cuda_graphs("no single-segment first-chunk capture")
    except BaseException:
        try:
            if binding is not None and binding.bound is not None:
                torch.cuda.synchronize(device)
        finally:
            model.release_cuda_graphs("first chunk failed")
        raise
    finally:
        if binding is not None:
            binding.bound = None
            binding.enabled = False
        _LOCK.release()
