"""The engine binding for the independent, asynchronous probe sidecar.

Only this module translates engine batches/commitments into the portable wire
contract. Feature rows are transient export buffers, never token-cache state.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path

import msgspec
import torch
from sglang_activation_monitor_sidecar.contract import (
    FeatureArray,
    Gap,
    RequestEnd,
    RequestStart,
    Rows,
)
from sglang_activation_monitor_sidecar.features import FeatureProjector
from sglang_activation_monitor_sidecar.transport import Publisher

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.distributed.parallel_state import get_tp_group
from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv.layout.mha import MHAView
from sglang.srt.mem_cache.kv.routed_cache import RoutedKVCache
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import (
    get_disagg,
    get_memory,
    get_observability,
    get_spec,
)
from sglang.srt.rust_extensions import load_rust_extension

_active_binding = None
_state_lock = threading.Lock()


class _EpochState(msgspec.Struct):
    retraction_count: int
    epoch: int
    active: bool = True
    retracted: bool = False


class ProbeConfig(msgspec.Struct, forbid_unknown_fields=True):
    name: str
    checkpoint: str


def validate_configuration(config):
    probes, endpoint = (
        config.activation_monitor_sidecar_probes,
        config.activation_monitor_sidecar_endpoint,
    )
    if not probes and endpoint is None:
        if config.activation_monitor_sidecar_input_scores:
            raise ValueError(
                "Input scores require configured sidecar probes and an endpoint"
            )
        return
    if not probes or not endpoint or not endpoint.startswith(("tcp://", "ipc://")):
        raise ValueError(
            "Sidecar export requires probes and a tcp:// or ipc:// endpoint"
        )
    specs = msgspec.convert(probes, type=list[ProbeConfig])
    names = [p.name for p in specs]
    if any(not n for n in names) or len(set(names)) != len(names):
        raise ValueError("Sidecar probe names must be nonempty and unique")
    if config.activation_monitor_sidecar_queue_bytes <= 0:
        raise ValueError("Sidecar queue bytes must be positive")
    # Qualify concrete execution layouts, not every combination of engine flags.
    # New cache/transfer paths need a round-trip test preserving KV and its IDs.
    supported = {
        "device": config.device == "cuda",
        "pipeline parallelism": config.pp_size == 1,
        "context parallelism": config.attn_cp_size == 1
        and config.dcp_size == 1
        and not config.enable_prefill_cp,
        "replicated residual layout": config.attn_dp_size == 1
        and not config.enable_layernorm_sp
        and not (
            not config.disable_attn_tp_gather
            and (
                config.moe_a2a_backend != "none" or config.moe_dense_tp_size is not None
            )
        ),
        "generation": not config.is_embedding and config.dllm_algorithm is None,
        "speculation": config.speculative_algorithm
        in (None, "EAGLE", "EAGLE3", "STANDALONE", "DFLASH")
        and not (
            config.speculative_algorithm == "DFLASH"
            and envs.SGLANG_RAGGED_VERIFY_MODE.get() not in ("static", "cap-accept")
        ),
        "execution": not config.enable_two_batch_overlap
        and not config.enable_nvidia_megakernel
        and not config.enable_amd_monokernel,
        "PD role": config.disaggregation_mode in ("null", "prefill", "decode")
        and not config.enable_pd_role_switch,
        # Page envelopes carry origins through L2, but not through L3 yet.
        "unified HiCache layout": not (
            config.enable_unified_memory
            and config.enable_hierarchical_cache
            and config.hicache_storage_backend is not None
            and (
                config.speculative_algorithm is not None
                or config.kv_cache_dtype == "mxfp8"
            )
        ),
    }
    if config.disaggregation_mode != "null":
        supported["PD transfer backend"] = config.disaggregation_transfer_backend in (
            "mooncake",
            "nixl",
        )
        supported["PD device transfer"] = (
            config.disaggregation_decode_host_receive_threshold >= 1
            and not config.disaggregation_decode_enable_offload_kvcache
        )
    rejected = [name for name, allowed in supported.items() if not allowed]
    if rejected:
        raise ValueError("Unqualified sidecar configuration: " + ", ".join(rejected))


@dataclass(frozen=True)
class RequestSnapshot:
    key: str
    rid: str
    room: str | None
    epoch: int
    prompt_len: int
    tokens: tuple[int, ...]
    output_length: int
    committed: int
    finished: bool
    aborted: bool
    token_offset: int = 0
    supported_inputs: bool = True
    lora_id: str | None = None
    engine_rid: str = ""
    epoch_state: _EpochState | None = None


@dataclass
class FeatureOutput:
    binding: SidecarBinding
    features: tuple[torch.Tensor, ...]
    tokens: torch.Tensor
    positions: torch.Tensor
    lengths: tuple[int, ...] | None
    origins: torch.Tensor
    history: torch.Tensor
    request_rows: torch.Tensor
    ready: torch.cuda.Event | None = None
    prefixes: tuple[int, ...] | None = None
    export_timestamp: float = 0.0
    input_origins: tuple[torch.Tensor | None, ...] = ()

    def select_rows(self, indices):
        rows = indices.clamp_min(0).reshape(-1).long()
        features = tuple(
            f.index_select(0, rows).view(*indices.shape, f.shape[-1])
            for f in self.features
        )
        tokens = self.tokens.index_select(0, rows).view(indices.shape)
        positions = self.positions.index_select(0, rows).view(indices.shape)
        positions = positions.masked_fill(indices < 0, -1)
        return FeatureOutput(
            self.binding,
            features,
            tokens,
            positions,
            None,
            origins=self.origins.index_select(0, rows).view(*indices.shape, 2),
            history=self.history,
            request_rows=self.request_rows.index_select(0, rows).view(indices.shape),
            input_origins=self.input_origins,
        )

    def copy_to_host(self, copy_tensor):
        # The background exporter owns readback. It never extends the sampler's
        # copy_done event or makes token delivery wait for feature serialization.
        if self.tokens.is_cuda:
            self.ready = torch.cuda.Event()
            self.ready.record()
        return self

    def consume(self, batch, commits):
        self.export_timestamp = time.time()
        snapshots = []
        fresh_reqs = []
        for i, (req, commit) in enumerate(zip(batch.reqs, commits, strict=True)):
            room = str(req.bootstrap_room) if req.bootstrap_room is not None else None
            count = (
                req.finished_len
                if req.finished_len is not None
                else len(req.output_ids)
            )
            state = self.binding._epoch_state(req)
            epoch = state.epoch
            fresh = self.binding.scheduled.get(req) != epoch
            start = (
                self.prefixes[i]
                if self.prefixes is not None
                else len(req.origin_input_ids)
                + (commit.output_index if commit is not None else count)
                - 1
            )
            width = (
                self.lengths[i]
                if self.lengths is not None
                else (0 if commit is None else len(commit.token_ids))
            )
            if self.lengths is None and width and req.finished():
                # Verify can retain the final visible token's KV, although its
                # score predicts a token beyond the public output boundary.
                width = min(
                    self.tokens.numel() // len(batch.reqs),
                    max(width, req.owned_kv_len() - start),
                )
            offset = 0 if fresh else start
            tokens = _token_slice(req, offset, start + width)
            if width:
                self.binding.scheduled[req] = epoch
            fresh_reqs.append(fresh)
            snapshots.append(
                RequestSnapshot(
                    room if self.binding.role != "aggregated" else req.rid,
                    self.binding.public_rid(req.rid),
                    room,
                    epoch,
                    len(req.origin_input_ids),
                    tokens,
                    count,
                    width
                    if self.lengths is None
                    else (0 if commit is None else len(commit.token_ids)),
                    req.finished(),
                    req.finished_reason is not None
                    and req.finished_reason.to_json()["type"] == "abort",
                    offset,
                    self.binding.supports_inputs(req),
                    req.lora_id,
                    req.rid,
                    state,
                )
            )
        size = sum(
            t.numel() * t.element_size()
            for t in (
                *self.features,
                self.tokens,
                self.positions,
                self.origins,
                self.history,
                self.request_rows,
            )
        )
        size += sum(512 + len(req.tokens) * 8 for req in snapshots)
        size += sum(
            t.numel() * t.element_size() for t in self.input_origins if t is not None
        )
        if not self.binding.publisher.submit(
            lambda: self.messages(snapshots),
            size,
            ((req.key, req.epoch) for req in snapshots),
        ):
            for req, snap, fresh in zip(batch.reqs, snapshots, fresh_reqs, strict=True):
                if snap.finished or (self.binding.role == "prefill" and snap.committed):
                    self.binding.retire(
                        req, snap.key, snap.epoch, snap.engine_rid or snap.rid
                    )
                elif fresh:
                    self.binding.scheduled.pop(req, None)
                    with _state_lock:
                        self.binding.input_seen.discard(snap.engine_rid or snap.rid)

    def messages(self, snapshots):
        if self.ready is not None:
            self.ready.synchronize()
        tokens = self.tokens.cpu().reshape(-1).tolist()
        if not tokens:
            return
        positions = self.positions.cpu().reshape(-1).tolist()
        features = tuple(f.cpu() for f in self.features)
        origins = self.origins.cpu().reshape(-1, 2).tolist()
        history = self.history.cpu().numpy()
        request_rows = self.request_rows.cpu().reshape(-1).tolist()
        cached = tuple(t for t in self.input_origins if t is not None)
        cached_host = torch.cat(cached).cpu().numpy() if cached else None
        cached_offset = 0
        # Materialize each batch once; requests only slice its host buffers.
        views = tuple(
            memoryview(f.contiguous().view(torch.uint8).numpy()).cast("B")
            for f in features
        )
        strides = tuple(f.shape[-1] * f.element_size() for f in features)
        row_width = self.tokens.numel() // len(snapshots) if snapshots else 0
        offset = 0
        for index, req in enumerate(snapshots):
            cached = self.input_origins[index] if self.input_origins else None
            cached_count = 0 if cached is None else len(cached)
            input_origins = (
                cached_host[cached_offset : cached_offset + cached_count]
                .astype("<i8", copy=False)
                .tobytes()
                if cached_count
                else b""
            )
            cached_offset += cached_count
            if self.lengths is not None:
                count = self.lengths[index]
                begin = offset
                offset += count
            else:
                begin = index * row_width
                count = min(row_width, req.committed)
            if req.epoch_state is not None and not req.epoch_state.active:
                continue
            # Mixed batches can outlive the preceding decode's final commitment.
            # Keep zero-output prefills, whose prompt history is still cacheable.
            if req.finished and req.output_length > 0 and not req.committed:
                continue
            stop = begin + count
            pos = positions[begin:stop]
            if not pos:
                continue
            start = pos[0]
            if (
                start < 0
                or pos != list(range(start, start + count))
                or start + count > req.token_offset + len(req.tokens)
            ):
                yield Gap(req.key, max(0, start), self.binding.producer_id, req.epoch)
                continue
            ids = tuple(tokens[begin:stop])
            if (
                ids
                != req.tokens[
                    start - req.token_offset : start - req.token_offset + count
                ]
            ):
                yield Gap(req.key, start, self.binding.producer_id, req.epoch)
                continue
            history_row = history[
                request_rows[begin], history.shape[1] - min(start, history.shape[1]) :
            ]
            selected_history = tuple(map(tuple, history_row.tolist()))
            yield from self.binding.start(
                req,
                start,
                selected_history,
                input_origins,
            )
            if not req.supported_inputs:
                yield Gap(req.key, 0, self.binding.producer_id, req.epoch)
                continue
            arrays = tuple(
                FeatureArray(
                    name,
                    projector.compatibility_id,
                    str(f.dtype).removeprefix("torch."),
                    (count, f.shape[-1]),
                    view[begin * stride : stop * stride].tobytes(),
                )
                for (name, projector), f, view, stride in zip(
                    self.binding.projectors, features, views, strides, strict=True
                )
            )
            yield Rows(
                req.key,
                start,
                ids,
                arrays,
                self.export_timestamp or time.time(),
                self.binding.producer_id,
                req.epoch,
                req.rid,
                req.prompt_len,
                tuple(map(tuple, origins[begin:stop])),
                selected_history,
                req.output_length if req.finished else None,
            )
            if req.finished:
                yield self.binding.end(req, "aborted" if req.aborted else "finished")
            elif self.binding.role == "prefill" and req.committed:
                yield self.binding.end(req, "handed_off")


@dataclass(frozen=True)
class JoinedOutput:
    outputs: tuple

    def select_rows(self, indices):
        return JoinedOutput(tuple(o.select_rows(indices) for o in self.outputs))

    def copy_to_host(self, copy_tensor):
        return JoinedOutput(tuple(o.copy_to_host(copy_tensor) for o in self.outputs))

    def consume(self, batch, commits):
        for output in self.outputs:
            output.consume(batch, commits)


class SidecarBinding:
    admitted = ()

    def __init__(self, allocation, model_config, revision):
        model_id = model_config.model_path
        global _active_binding
        cfg = get_observability()
        self.input_scores = cfg.activation_monitor_sidecar_input_scores
        self.input_seen = set()
        self.input_origins = ()
        projection_device = allocation.device if allocation.tp_rank == 0 else "cpu"
        self.projectors = tuple(
            (p.name, FeatureProjector(Path(p.checkpoint), projection_device))
            for p in msgspec.convert(
                cfg.activation_monitor_sidecar_probes, type=list[ProbeConfig]
            )
        )
        self.tap_ids = tuple(
            dict.fromkeys(tap for _, p in self.projectors for tap in p.config.tap_ids)
        )
        for _, projector in self.projectors:
            tap_layers = {}
            for tap_id in projector.config.tap_ids:
                tap = allocation.tap_specs.get(tap_id)
                if (
                    tap is None
                    or math.prod(tap.token_shape) != projector.input_width(tap.layer_id)
                    or tap.tp_layout != "replicated"
                ):
                    raise ValueError(
                        "Sidecar features require matching replicated residual taps"
                    )
                tap_layers[tap_id] = tap.layer_id
            if allocation.tp_rank == 0:
                projector.prepare(allocation.max_rows, tap_layers)
            expected = projector.config.base_model
            if expected.revision is not None and expected.revision != revision:
                raise ValueError("Sidecar checkpoint model revision mismatch")
            if expected.id is not None and expected.id != model_id:
                raise ValueError("Sidecar checkpoint model identity mismatch")
        self.buffers = tuple(
            torch.empty(
                (allocation.max_rows, p.output_width),
                dtype=p.dtype,
                device=allocation.device,
            )
            for _, p in self.projectors
            if allocation.tp_rank == 0
        )
        self.producer_id = uuid.uuid4().hex
        self.model_id = hashlib.sha256(
            json.dumps(
                [
                    model_id,
                    revision,
                    str(model_config.dtype),
                    model_config.quantization,
                    allocation.tp_size,
                    getattr(model_config.hf_config, "quantization_config", None),
                    [
                        [
                            tap.tap_id,
                            tap.layer_id,
                            tap.location,
                            tap.representation,
                            tap.token_shape,
                            str(tap.dtype),
                            tap.tp_layout,
                            tap.feature_order,
                        ]
                        for tap_id in self.tap_ids
                        for tap in [allocation.tap_specs[tap_id]]
                    ],
                ],
                sort_keys=True,
                default=str,
            ).encode()
        ).hexdigest()
        self.role = get_disagg().disaggregation_mode
        if self.role == "null":
            self.role = "aggregated"
        self.public_rid = (
            load_rust_extension(
                "sglang.srt.rust_extensions._server"
            ).client_facing_request_id
            if envs.SGLANG_RUST_SERVER.get()
            else str
        )
        self.publisher = (
            Publisher(
                cfg.activation_monitor_sidecar_endpoint,
                self.producer_id,
                cfg.activation_monitor_sidecar_queue_bytes,
            )
            if allocation.tp_rank == 0
            else None
        )
        self.started = {}
        self.scheduled = weakref.WeakKeyDictionary()
        self.epochs = weakref.WeakKeyDictionary()
        self.admitted = weakref.WeakSet()
        self.next_epoch = 0
        self.history_window = max(
            1,
            *(
                max(
                    getattr(p.config, "pool_window", 1) - 1,
                    getattr(p.config, "window_size", 0),
                )
                for _, p in self.projectors
            ),
        )
        if self.publisher is not None:
            _active_binding = self

    def on_tap(self, tap_id, hidden):
        if self.publisher is None:
            return
        for (_, projector), buffer in zip(self.projectors, self.buffers, strict=True):
            if tap_id in projector.config.tap_ids:
                projector.on_tap(tap_id, hidden, buffer)

    def supports_inputs(self, req):
        # Embedding-only requests have placeholder token IDs. Their computed
        # origins remain exact; qualify only the uncached aggregate path here.
        return (
            req.multimodal_inputs is None
            and req.positional_embed_overrides is None
            and (
                req.input_embeds is None
                or (
                    self.role == "aggregated"
                    and get_memory().disable_radix_cache
                    and get_spec().speculative_algorithm is None
                    and req.retraction_count == 0
                )
            )
        )

    def bind_cache(self, pool, request_pool, storage=None, runner_ids=None):
        self.cache_owner = pool
        # Fixed KV slots need no virtual-to-physical page translation.
        self.history_v2p = None
        # Origins are sized and registered once; KV resized after capture would
        # outgrow them.
        if pool.post_capture_active:
            raise ValueError("Sidecar history requires KV memory sized before capture")
        if type(pool) is RoutedKVCache:
            pool = self._bind_unified_cache(storage, runner_ids)
        else:
            if type(pool) is SWAKVPool:
                pool = pool.full_kv_pool
            if (
                type(pool) is not MHATokenToKVPool
                or pool.post_capture_active
                or pool.layer_num == 0
            ):
                raise ValueError("Sidecar history requires an MHA full-token KV pool")
            with pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
                pool.token_origins = torch.zeros(
                    (pool.size + pool.page_size, 2),
                    dtype=torch.int64,
                    device=pool.device,
                )
            pool.host_capacity_bytes = sum(pool.get_kv_size_bytes()) + (
                pool.token_origins.numel() * pool.token_origins.element_size()
            )
        self.page_size = pool.page_size
        self.token_origins = pool.token_origins
        self.origin_load_layer = pool.model_layer_ids[0] - self.cache_owner.start_layer
        self.req_to_token = request_pool.req_to_token
        # Peers in one TP group must export/transfer the same identities.
        self.next_origin = get_tp_group().broadcast_object(uuid.uuid4().int)

    def _bind_unified_cache(self, storage, runner_ids):
        """Adopt the arena's per-page origins for the full-attention owner.

        The storage plan declares them as a derived part of the owner, so the
        arena budgets them over every physical page and copies or resets them
        with the page on moves and hand-out. Request rows hold virtual slots;
        history reads translate them through the fixed-address page table.
        """
        if storage is None or runner_ids is None:
            raise ValueError("Unified sidecar history requires the KV storage and ids")
        view = storage.view(storage.owner)
        memory = storage.allocator.arena.page_parts.get(storage.owner)
        if (
            type(view) is not MHAView
            or view.layer_num == 0
            or memory is None
            or "token_origins" not in memory.tensors
        ):
            raise ValueError(
                "Unified sidecar history requires an MHA owner with token origins"
            )
        self.history_v2p = runner_ids.full_v2p_table
        if self.history_v2p is None:
            raise ValueError("Unified sidecar history requires a full page table")
        # One row per physical owner slot, the layout PD and HiCache read.
        view.token_origins = memory.tensors["token_origins"].view(-1, 2)
        return view

    def _physical_slots(self, slots):
        """Origins index physical slots; unified request rows hold virtual ones.
        Unbound pages map to slot 0, whose origin marks history unavailable."""
        slots = slots.long()
        if self.history_v2p is None:
            return slots
        return (
            self.history_v2p[slots // self.page_size] * self.page_size
            + slots % self.page_size
        ).clamp_min(0)

    def _epoch_state(self, req):
        previous = self.epochs.get(req)
        if previous is None or previous.retraction_count != req.retraction_count:
            self.next_epoch += 1
            previous = self.epochs[req] = _EpochState(
                req.retraction_count, self.next_epoch
            )
        return previous

    def epoch(self, req):
        return self._epoch_state(req).epoch

    def retire(self, req, key, epoch, rid):
        with _state_lock:
            previous = self.epochs.get(req)
            if previous is not None and previous.epoch == epoch:
                previous.active = False
                previous.retracted = False
            if self.started.get(key) == epoch:
                self.started.pop(key, None)
            self.input_seen.discard(rid)

    def prepare(self, batch):
        if batch.forward_mode.is_idle():
            return
        rows, requests = batch.input_ids.numel(), batch.req_pool_indices.numel()
        indices = torch.arange(requests, device=batch.input_ids.device)
        if batch.forward_mode.is_extend() and not batch.forward_mode.is_target_verify():
            lengths = batch.extend_seq_lens
            starts = batch.seq_lens - lengths
            self.request_rows = indices.repeat_interleave(lengths, output_size=rows)
        else:
            self.request_rows = indices.repeat_interleave(rows // requests)
            starts = batch.positions.reshape(requests, -1)[:, 0]
        positions = starts[:, None] - torch.arange(
            self.history_window, 0, -1, device=starts.device
        )
        slots = self.req_to_token[
            batch.req_pool_indices[:, None].long(), positions.clamp_min(0).long()
        ]
        # Origins restore with the first full-attention layer. Wait before this
        # read; the ordinary per-layer KV wait happens later in the forward.
        counter = self.cache_owner.layer_transfer_counter
        if counter is not None:
            counter.wait_until(self.origin_load_layer)
        # Snapshot before the forward: canonicalization may change these slots
        # by the time the asynchronous exporter consumes the result.
        self.history = self.token_origins[self._physical_slots(slots)].masked_fill(
            (positions < 0)[:, :, None], 0
        )
        # Capture once per admission, before KV canonicalization. No per-decode
        # copies or additional recurrent state; these are the existing KV IDs.
        self.input_origins = ()
        if (
            self.input_scores
            and self.publisher is not None
            and batch.forward_mode.is_extend_without_speculative()
            and batch.rids is not None
        ):
            cached = []
            for i, (rid, length) in enumerate(
                zip(batch.rids, batch.extend_prefix_lens_cpu, strict=True)
            ):
                value = None
                with _state_lock:
                    unseen = rid not in self.input_seen
                    if unseen:
                        self.input_seen.add(rid)
                if unseen:
                    positions = torch.arange(length, device=batch.input_ids.device)
                    slots = self.req_to_token[
                        batch.req_pool_indices[i : i + 1].long(), positions
                    ]
                    value = self.token_origins[self._physical_slots(slots)]
                cached.append(value)
            self.input_origins = tuple(cached)

    def result(self, batch, current):
        if batch.forward_mode.is_idle():
            return current
        rows = batch.input_ids.numel()
        high, low = divmod(self.next_origin, 1 << 64)

        def signed(value):
            return (value + (1 << 63)) % (1 << 64) - (1 << 63)

        offsets = torch.arange(rows, device=batch.input_ids.device)
        highs = torch.full_like(offsets, signed(high))
        if low + rows > 1 << 64:
            highs += (offsets >= (1 << 64) - low).long()
        origins = torch.stack((highs, offsets + signed(low)), dim=-1)
        self.next_origin += rows
        slots = batch.out_cache_loc.long()
        self.token_origins.index_copy_(
            0, slots, origins.masked_fill((slots == 0)[:, None], 0)
        )
        if self.publisher is None:
            return current
        for (_, projector), buffer in zip(self.projectors, self.buffers, strict=True):
            projector.finish(buffer[:rows])
        lengths = (
            tuple(batch.extend_seq_lens_cpu)
            if batch.forward_mode.is_extend()
            and not batch.forward_mode.is_target_verify()
            else None
        )
        output = FeatureOutput(
            self,
            tuple(b[:rows].clone() for b in self.buffers),
            batch.input_ids.clone(),
            batch.positions.clone(),
            lengths,
            prefixes=tuple(batch.extend_prefix_lens_cpu)
            if lengths is not None
            else None,
            origins=origins,
            history=self.history,
            request_rows=self.request_rows,
            input_origins=self.input_origins,
        )
        return output if current is None else JoinedOutput((current, output))

    def start(
        self,
        req,
        prefix_len,
        history_origins=(),
        input_origins=b"",
        *,
        replace_existing: bool = True,
    ):
        with _state_lock:
            if req.epoch_state is not None and not req.epoch_state.active:
                return
            old = self.started.get(req.key)
            if old == req.epoch:
                return
            if old is not None and not replace_existing:
                return
            if req.token_offset == 0:
                self.started[req.key] = req.epoch
            elif old is not None:
                self.started.pop(req.key, None)
        if old is not None:
            yield RequestEnd(
                req.key, "retracted", req.output_length, self.producer_id, old
            )
        if req.token_offset != 0:
            yield Gap(req.key, prefix_len, self.producer_id, req.epoch)
            return
        yield RequestStart(
            req.key,
            req.rid,
            req.room,
            self.role,
            req.tokens[:prefix_len],
            prefix_len,
            tuple(p.compatibility_id for _, p in self.projectors),
            self.model_id
            if req.lora_id is None
            else hashlib.sha256(f"{self.model_id}\0{req.lora_id}".encode()).hexdigest(),
            req.prompt_len,
            self.producer_id,
            req.epoch,
            history_origins,
            self.input_scores,
            input_origins[: req.prompt_len * 16],
            cache_page_size=self.page_size,
        )

    def end(self, req, reason):
        with _state_lock:
            self.input_seen.discard(req.engine_rid or req.rid)
            if self.started.get(req.key) == req.epoch:
                self.started.pop(req.key, None)
        return RequestEnd(
            req.key, reason, req.output_length, self.producer_id, req.epoch
        )


def notify_decode_admitted(req):
    binding = _active_binding
    if binding is not None and binding.role == "decode":
        binding.admitted.add(req)


def notify_lifecycle(reqs, reason=None):
    """Notify terminal/retraction events that do not necessarily run a forward."""
    binding = _active_binding
    if binding is None:
        return
    for req in reqs:
        if reason is None and not req.finished():
            continue
        key = str(req.bootstrap_room) if binding.role != "aggregated" else req.rid
        output_length = (
            req.finished_len if req.finished_len is not None else len(req.output_ids)
        )
        why = reason or (
            "aborted"
            if req.finished_reason.to_json()["type"] == "abort"
            else "finished"
        )
        expected_epoch = binding.scheduled.get(req)
        admission = None
        if (
            binding.role == "decode"
            and reason != "retracted"
            and expected_epoch is None
            and req.bootstrap_room is not None
            and req in binding.admitted
        ):
            # The prefill handoff can finish a request before decode runs a forward.
            state = binding._epoch_state(req)
            admission = RequestSnapshot(
                key,
                binding.public_rid(req.rid),
                key,
                state.epoch,
                len(req.origin_input_ids),
                tuple(req.origin_input_ids),
                output_length,
                0,
                True,
                why == "aborted",
                supported_inputs=binding.supports_inputs(req),
                lora_id=req.lora_id,
                engine_rid=req.rid,
                epoch_state=state,
            )
            expected_epoch = admission.epoch
            binding.scheduled[req] = expected_epoch
        if expected_epoch is None:
            if req in binding.epochs:
                with _state_lock:
                    binding.input_seen.discard(req.rid)
            continue
        epoch_state = binding.epochs.get(req)
        with _state_lock:
            binding.input_seen.discard(req.rid)

        def event(
            key=key,
            output_length=output_length,
            why=why,
            admission=admission,
            expected_epoch=expected_epoch,
            epoch_state=epoch_state,
        ):
            if admission is not None:
                yield from binding.start(
                    admission, admission.prompt_len, replace_existing=False
                )
            with _state_lock:
                if binding.started.get(key) == expected_epoch:
                    binding.started.pop(key, None)
                    if epoch_state is not None and epoch_state.epoch == expected_epoch:
                        epoch_state.retracted = why == "retracted"
                elif (
                    why == "aborted"
                    and key not in binding.started
                    and epoch_state is not None
                    and epoch_state.epoch == expected_epoch
                    and epoch_state.retracted
                ):
                    epoch_state.retracted = False
                else:
                    return
            if admission is not None and not admission.supported_inputs:
                yield Gap(key, 0, binding.producer_id, admission.epoch)
            yield RequestEnd(
                key, why, output_length, binding.producer_id, expected_epoch
            )

        size = 256 + (len(admission.tokens) * 8 if admission is not None else 0)
        if not binding.publisher.submit(event, size, ((key, expected_epoch),)):
            if admission is not None:
                binding.scheduled.pop(req, None)
            else:
                binding.retire(req, key, expected_epoch, req.rid)


def _token_slice(req, start, end):
    """Copy the committed segment; full prefixes are copied only at admission."""
    prompt = len(req.origin_input_ids)
    return tuple(req.origin_input_ids[start : min(end, prompt)]) + tuple(
        req.output_ids[max(0, start - prompt) : max(0, end - prompt)]
    )
