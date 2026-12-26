"""Rank-local attention layouts and storage I/O for HiCache v1."""

from __future__ import annotations

import ctypes
import hashlib
import json
import uuid
from contextlib import ExitStack
from importlib import import_module
from typing import NamedTuple

import torch

from sglang.srt.mem_cache.hicache_storage import STORAGE_BATCH_SIZE


def get_reshard_reader_type(name="gather"):
    try:
        sdk = import_module("mooncake.reshard.kv_cache")
    except ModuleNotFoundError as exc:
        if exc.name not in (
            "mooncake",
            "mooncake.reshard",
            "mooncake.reshard.kv_cache",
        ):
            raise
        return None
    if name != "gather" or not hasattr(sdk, "ObjectGeometry"):
        return None
    return getattr(sdk, "GatherPageReader", None)


def _component_tensor(pool, component):
    if component == "latent" and pool.layout == "page_unified":
        return pool.kv_buffer.unsqueeze(-2)
    if component in ("latent", "kv"):
        return pool.kv_buffer
    return pool.k_buffer if component == "key" else pool.v_buffer


def _page_view(pool, component):
    """View page zero as [group, layer, plane, token, head, dim] without copying."""
    tensor = _component_tensor(pool, component)
    if component == "kv":
        if tuple(tensor.shape) != pool.page_unified_layout.page_dims(tensor.shape[0]):
            raise ValueError("unexpected unified KV page storage")
        return tensor[0]
    if component in ("key", "value") and pool.layout == "page_first":
        page = tensor[: pool.page_size].transpose(0, 1)
    elif component in ("key", "value") and pool.layout == "layer_first":
        page = tensor[:, : pool.page_size]
    elif component in ("key", "value") and pool.layout == "page_head":
        page = tensor[0].permute(2, 1, 0, 3)
    else:
        page = tensor[0]
    return page.unsqueeze(0).unsqueeze(2)


class _ExportGeometry(NamedTuple):
    groups: int
    group_heads: int
    strides: tuple
    nbytes: int


def _describe_page(pool, component):
    """Describe the logical axes after concatenating the native page bytes."""
    page = _page_view(pool, component)
    groups, layers, planes, tokens, heads, dim = page.shape
    if (
        layers != pool.layer_num
        or tokens != pool.page_size
        or planes != (2 if component == "kv" else 1)
        or groups * heads != (1 if component == "latent" else pool.head_num)
        or dim != (pool.kv_cache_dim if component == "latent" else pool.head_dim)
        or page.stride(-1) != 1
    ):
        raise ValueError("unexpected Gather host page geometry")
    size = extent = page.element_size()
    strides = [size] * page.ndim
    run_bytes = size
    for axis in sorted(range(page.ndim), key=page.stride):
        length = page.shape[axis]
        if length == 1:
            continue
        step = page.stride(axis) * page.element_size()
        if step < extent:
            raise ValueError("overlapping Gather host page strides")
        strides[axis] = size
        if step == size:
            run_bytes *= length
        extent += (length - 1) * step
        size *= length
    if size // run_bytes > 100_000:
        raise ValueError("too many Gather source spans")
    return _ExportGeometry(groups, heads, tuple(strides), size)


def _head_ownership(metadata, rank):
    total, tp = metadata["total_kv_heads"], metadata["tp_size"]
    if total <= 0 or tp <= 0 or (total % tp and tp % total):
        raise ValueError("KV heads and TP size must divide one another")
    replicas = max(1, tp // total)
    heads = max(1, total // tp)
    if rank["heads"] != heads:
        raise ValueError("runtime head ownership differs from model topology")
    return (rank["tp"] // replicas) * heads, rank["tp"] % replicas == 0


def _page_slices(rank, head_start, component, dim, shape, strides, extent):
    """SGLang's logical axes are layer, [plane], token, KV head, dim."""
    from mooncake.reshard.kv_cache import ByteSlice

    group_step, layer_step, plane_step, token_step, head_step, dim_step = strides
    planes = (2,) if component == "kv" else ()
    # Dense attention stages own one contiguous interval of global layers.
    layers = rank["layers"]
    box = (len(layers),) + planes + (rank["page_size"], shape.group_heads, dim)
    steps = (
        (layer_step,)
        + ((plane_step,) if planes else ())
        + (token_step, head_step, dim_step)
    )
    for group in range(shape.groups):
        origin = (
            (layers[0],)
            + (0,) * len(planes)
            + (0, head_start + group * shape.group_heads, 0)
        )
        yield ByteSlice(origin, box, group * group_step, steps, extent)


def _upload_geometry(metadata, component, global_shape, itemsize):
    from mooncake.reshard.kv_cache import ObjectGeometry

    writers = []
    sizes = []
    pieces = []
    for rank in sorted(metadata["parts"], key=lambda r: (r["layers"], r["tp"])):
        first, elected = _head_ownership(metadata, rank)
        if not elected:
            continue
        shape = rank["exports"][component]
        pieces.extend(
            _page_slices(
                rank,
                first,
                component,
                global_shape[-1],
                shape,
                shape.strides,
                len(sizes),
            )
        )
        sizes.append(shape.nbytes)
        writers.append((rank["pp"], rank["tp"]))
    geometry = ObjectGeometry(global_shape, itemsize, tuple(sizes), tuple(pieces))
    geometry.require_complete()
    return writers, geometry


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _local_reshard_metadata(controller, config):
    from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
    from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
    from sglang.srt.runtime_context import get_server_args, process_model_config

    if getattr(controller, "storage_backend", None) is not None:
        raise RuntimeError(
            "Previous storage backend cleanup is pending; retry detach before attaching."
        )
    options = config.extra_config["kv_reshard"]
    pool = controller.storage_host_pool
    args = get_server_args()
    model = process_model_config()
    if not isinstance(options, dict) or not options.get("model_revision"):
        raise ValueError("kv_reshard requires an explicit model_revision")
    if options.get("storage_mode", "piece_put") != "piece_put":
        raise ValueError("KV reshard requires PiecePut storage mode")
    if (
        config.extra_config.get("dfs_replica_num", 0)
        or config.extra_config.get("replica_num", 1) != 1
    ):
        raise ValueError("KV reshard requires one memory replica")
    mla = isinstance(pool, MLATokenToKVPoolHost) and config.is_mla_model
    if (
        not (mla or isinstance(pool, MHATokenToKVPoolHost))
        or config.attn_cp_size != 1
        or config.dcp_size != 1
        or len(getattr(controller.mem_pool_host, "entries", ())) > 1
        or config.kv_sharded_store
        or getattr(pool, "storage_format_tag", None) == "hnd"
        or getattr(args, "dp_size", 1) != 1
        or getattr(args, "enable_lora", False)
        or getattr(model, "is_multimodal", False)
        or getattr(pool, "mtp_draft_device_pools", ())
        or config.tp_lcm_size
        or config.extra_config.get("enable_group_semantics", False)
    ):
        raise ValueError(
            "KV Store reshard requires dense MHA/GQA or MLA, DP1/CP1, "
            "no side pools, HND, LoRA or KV sharding"
        )
    if pool.layout not in (
        "page_first",
        "layer_first",
        "page_first_direct",
        "page_head",
        "page_unified",
    ) or pool.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("unsupported KV Store host layout or dtype")
    if mla and (
        pool.layout not in ("page_first_direct", "page_unified")
        or not config.is_rank_replicated
        or pool.kv_buffer is None
        or pool.dsa_kv_cache_store_fp8
    ):
        raise ValueError("expected a dense, TP-replicated MLA latent buffer")
    if (
        not mla and pool.v_head_dim != pool.head_dim
    ) or pool.layer_num != pool.target_layer_num:
        raise ValueError(
            "KV Store reshard requires matching K/V dimensions and plain model layers"
        )
    layers = list(range(pool.start_layer, pool.end_layer))
    if not layers or len(layers) != pool.layer_num:
        raise ValueError("Gather requires a contiguous dense layer interval")
    local = {
        "tp": config.tp_rank,
        "pp": config.pp_rank,
        "layers": layers,
        "heads": 1 if mla else pool.head_num,
        "head_dim": pool.kv_cache_dim if mla else pool.head_dim,
        "dtype": str(pool.dtype).removeprefix("torch."),
        "page_size": pool.page_size,
        "writer_instance": uuid.uuid4().hex,
    }
    names = (
        ("latent",)
        if mla
        else ("kv",)
        if pool.layout == "page_unified"
        else ("key", "value")
    )
    local["exports"] = {name: _describe_page(pool, name) for name in names}
    semantic = model.hf_config.to_dict()
    for field in ("_name_or_path", "transformers_version", "_commit_hash"):
        semantic.pop(field, None)
    local["model_info"] = {
        "total_kv_heads": 1 if mla else model.get_total_num_kv_heads(),
        "num_layers": model.num_hidden_layers,
        "model_name": config.model_name,
        "model_revision": options["model_revision"],
        "semantic": _digest(semantic),
    }
    return local


def collect_reshard_metadata(controller, config):
    """Exchange either metadata or a local error on both axes before returning."""
    try:
        local = _local_reshard_metadata(controller, config)
    except Exception as exc:
        local = {
            "pp": config.pp_rank,
            "tp": config.tp_rank,
            "error": f"{type(exc).__name__}: {exc}",
        }
    parts = [local]
    # TP first gathers one PP stage; PP then gathers every stage for each TP lane.
    for group in (controller.tp_group, controller.pp_group):
        if group is not None and torch.distributed.get_world_size(group) > 1:
            gathered = [None] * torch.distributed.get_world_size(group)
            torch.distributed.all_gather_object(gathered, parts, group=group)
            parts = [part for group_parts in gathered for part in group_parts]
    parts = sorted(parts, key=lambda part: (part["pp"], part["tp"]))
    errors = [f"PP{p['pp']}/TP{p['tp']}: {p['error']}" for p in parts if "error" in p]
    if errors:
        raise ValueError("KV Store reshard attach failed: " + "; ".join(errors))
    model_info = parts[0]["model_info"]
    expected = {
        (pp, tp) for pp in range(config.pp_size) for tp in range(config.tp_size)
    }
    if len(parts) != len(expected) or {(p["pp"], p["tp"]) for p in parts} != expected:
        raise ValueError("incomplete TP/PP ownership for KV Store reshard")
    stage_layers = {}
    for part in parts:
        if stage_layers.setdefault(part["pp"], part["layers"]) != part["layers"]:
            raise ValueError("inconsistent layer ownership across TP ranks")
        if part.pop("model_info") != model_info:
            raise ValueError("inconsistent KV Store model identity across ranks")
        if part["exports"].keys() != local["exports"].keys():
            raise ValueError("inconsistent Gather components across ranks")
        for field in ("head_dim", "dtype", "page_size"):
            if part[field] != local[field]:
                raise ValueError(f"inconsistent KV Store descriptor: {field}")
    return {
        **model_info,
        "parts": parts,
        "writer_id": _digest([(p["pp"], p["tp"], p["writer_instance"]) for p in parts]),
        "tp_size": config.tp_size,
    }


class _ComponentIO:
    """Source writer and rank-local buffer binding for one component."""

    def __init__(self, native_store, pool, config, component):
        from .piece_writer import PieceWriter

        self.pool = pool
        metadata = config.kv_reshard_metadata
        self._component = component
        participant = (config.pp_rank, config.tp_rank)
        local = next(r for r in metadata["parts"] if (r["pp"], r["tp"]) == participant)
        self.global_shape = (
            (metadata["num_layers"],)
            + ((2,) if component == "kv" else ())
            + (local["page_size"], metadata["total_kv_heads"], local["head_dim"])
        )
        writers, manifest = _upload_geometry(
            metadata, component, self.global_shape, self._tensor.element_size()
        )
        local_geometry = _describe_page(pool, component)
        if local_geometry != local["exports"][component]:
            raise ValueError("Gather host geometry changed during attach")
        self.model_domain = _digest(
            [
                config.extra_config.get("extra_backend_tag", "sglang"),
                metadata["model_name"],
                metadata["model_revision"],
                metadata["semantic"],
                local["dtype"],
                self.global_shape,
                component,
            ]
        )
        head_start, _ = _head_ownership(metadata, local)
        self.writer = None
        if participant in writers:
            self.writer = PieceWriter(
                native_store,
                manifest,
                writers.index(participant),
                _digest([metadata["writer_id"], component]),
            )
        self._pool_signature = self._current_pool_signature()
        self.target = self._page_binding(local, head_start, local_geometry)
        self.spans = self.target.spans
        # Separate wire namespace; the SDK receives this key verbatim.
        self.key_suffix = f"_m{self.model_domain}_gather_bytes_{component}"

    def object_keys(self, tagged_keys):
        return tuple(f"{key}{self.key_suffix}" for key in tagged_keys)

    @property
    def _tensor(self):
        return _component_tensor(self.pool, self._component)

    def _page_binding(self, rank, head_start, export):
        """Describe page zero. Every other slot is a byte translation of this template."""
        from mooncake.reshard.kv_cache import ObjectGeometry, StoreReadTarget

        tensor = self._tensor
        page = _page_view(self.pool, self._component)
        itemsize = tensor.element_size()
        capacity = (
            1
            + sum(
                (n - 1) * s for n, s in zip(tensor.shape, tensor.stride(), strict=True)
            )
        ) * itemsize
        strides = tuple(n * itemsize for n in page.stride())
        pieces = _page_slices(
            rank,
            head_start,
            self._component,
            self.global_shape[-1],
            export,
            strides,
            0,
        )
        return StoreReadTarget(
            ObjectGeometry(self.global_shape, itemsize, (capacity,), tuple(pieces)),
            tensor.data_ptr(),
        )

    def close(self) -> None:
        """Release adapter-owned resources after HiCache has drained pending I/O."""
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def _current_pool_signature(self):
        t = self._tensor
        return (
            self.pool.layout,
            self.pool.page_size,
            self.pool.size,
            t.data_ptr(),
            tuple(t.shape),
            tuple(t.stride()),
            t.dtype,
        )

    def page_bases(self, ptrs, sizes, width, planes):
        """Validate the host pool's page-major spans against the registered binding."""
        if self._current_pool_signature() != self._pool_signature:
            raise ValueError(
                "KV Store pool changed; reattach the backend before transfer"
            )
        plane = int(self._component == "value")
        end = self.target.address + self.target.nbytes
        bases = []
        for start in range(0, len(ptrs), width):
            base = ptrs[start + plane]
            if base < self.target.address or base + self.spans[-1][1] > end:
                raise ValueError("source page spans exceed the bound host region")
            # layer_first has one K/V pair per layer. The SDK coalesces
            # adjacent spans, including when the pool holds only one page.
            runs = []
            for j in range(start + plane, start + width, planes):
                offset = ptrs[j] - base
                if sizes[j] <= 0:
                    raise ValueError("expected a positive page buffer size")
                stop = offset + sizes[j]
                if runs and runs[-1][1] == offset:
                    offset = runs.pop()[0]
                runs.append((offset, stop))
            if tuple(runs) != self.spans:
                raise ValueError("HiCache page buffers differ from the Gather plan")
            bases.append(base)
        return bases

    def upload(self, keys, bases, *, backup_id: int):
        if self.writer is None:
            raise ValueError("only canonical Gather writers publish")
        pointers = [[base + lo for lo, _ in self.spans] for base in bases]
        sizes = [[hi - lo for lo, hi in self.spans]] * len(keys)
        return self.writer.upload(
            self.object_keys(keys), pointers, sizes, backup_id=backup_id
        )


class ReshardManager:
    """Read and write the logical pages selected by HiCache."""

    def __init__(self, store, pool, config):
        name = config.extra_config["kv_reshard"].get("reader", "gather")
        reader_type = get_reshard_reader_type(name)
        if reader_type is None:
            raise ImportError(
                "kv_reshard requires a Mooncake SDK with the basic Gather reader"
            )
        self.pool = pool
        self._store = store
        self._scratch_ptr = None
        self.components = []
        try:
            exports = config.kv_reshard_metadata["parts"][0]["exports"]
            for name in exports:
                self.components.append(_ComponentIO(store, pool, config, name))
            first, *others = [c.target for c in self.components]
            scratch_bytes = reader_type.scratch_bytes(STORAGE_BATCH_SIZE)
            self._scratch = bytearray(scratch_bytes)
            self.reader = reader_type(
                store, first, self._scratch, additional_targets=others
            )
            ptr = ctypes.addressof(ctypes.c_char.from_buffer(self._scratch))
            if store.register_buffer(ptr, len(self._scratch)) != 0:
                raise RuntimeError("failed to register GatherPageReader scratch")
            self._scratch_ptr = ptr
            # K and V share rank ownership. Every replica keeps its own read binding.
            config.storage_writer_override = self.components[0].writer is not None
        except BaseException:
            self.close()
            raise

    def object_keys(self, keys):
        return [f"{key}{c.key_suffix}" for key in keys for c in self.components]

    def _page_buffers(self, keys, indices):
        """Share the native host pool's address mapping between backup and prefetch."""
        page_size = self.pool.page_size
        if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("HiCache indices must be a one-dimensional integer tensor")
        if indices.numel() != len(keys) * page_size:
            raise ValueError("transfer keys and host indices differ")
        tokens = indices.tolist()
        slots = tokens[::page_size]
        for page, slot in enumerate(slots):
            if slot < 0 or slot + page_size > self.pool.size:
                raise ValueError("HiCache page outside host pool")
            if slot % page_size or tokens[
                page * page_size : (page + 1) * page_size
            ] != list(range(slot, slot + page_size)):
                raise ValueError("HiCache page slots must be aligned and contiguous")
        planes = len(self.components)
        width = planes * (
            self.pool.layer_num if self.pool.layout == "layer_first" else 1
        )
        ptrs, sizes = self.pool.get_page_buffer_meta(indices)
        if len(ptrs) != width * len(keys) or len(sizes) != len(ptrs):
            raise ValueError("HiCache page buffers differ from gather payload coverage")
        return [(c, c.page_bases(ptrs, sizes, width, planes)) for c in self.components]

    def read_pages(self, keys, host_indices):
        """One SDK call per target, with HiCache's page-major byte counts."""
        results = []
        for component, bases in self._page_buffers(keys, host_indices):
            target = component.target
            end = target.address + target.nbytes
            codes = self.reader.batch_get_into(
                component.object_keys(keys),
                bases,
                [end - base for base in bases],
                target_manifest=target,
            )
            if len(codes) != len(keys):
                raise ValueError("unexpected Gather read result length")
            results.append(codes)
        return [code for page in zip(*results, strict=True) for code in page]

    def batch_set_v1(self, keys, host_indices, *, backup_id: int):
        results = [
            c.upload(keys, bases, backup_id=backup_id)
            for c, bases in self._page_buffers(keys, host_indices)
        ]
        return [all(code == 0 for code in page) for page in zip(*results, strict=True)]

    def _unregister_scratch(self):
        if self._store.unregister_buffer(self._scratch_ptr) != 0:
            raise RuntimeError("failed to unregister GatherPageReader scratch")
        self._scratch_ptr = None

    def close(self):
        # Attempt each independent release, even if a previous one failed.
        # Clear ownership only on success so a second detach can finish cleanup.
        with ExitStack() as releases:
            if self._scratch_ptr is not None:
                releases.callback(self._unregister_scratch)
            for component in reversed(self.components):
                releases.callback(component.close)
            if close_reader := getattr(getattr(self, "reader", None), "close", None):
                close_reader()
            self.reader = None
