"""Capture a materialized, non-speculative text forward on a static KV pool."""

from dataclasses import asdict, fields

import torch


def cpu_copy(tensor, *, non_blocking=False):
    # Slices of graph buffers and of the sampling table can alias one another.
    return tensor.detach().to(
        "cpu",
        copy=True,
        non_blocking=non_blocking,
        memory_format=torch.contiguous_format,
    )


def route(kind, key):
    return {"kind": kind, "key": asdict(key) if key is not None else None}


def validate_pool(runner):
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    pool = runner.token_to_kv_pool
    if (
        type(pool) is not MHATokenToKVPool
        or pool.use_hnd
        or runner.runner_ids.reads_are_translated
    ):
        raise ValueError("Engine snapshot requires a standard NHD MHA/GQA KV pool")


def _rows(metadata, tensors, runner):
    table = runner.req_to_token_pool.req_to_token
    rows = tensors["batch.req_pool_indices"].tolist()
    lengths = tensors["batch.seq_lens"].tolist()
    if metadata["batch"]["forward_mode"] == "DECODE":
        prefixes = [n - 1 for n in lengths]
    else:
        prefixes = tensors["batch.extend_prefix_lens"].tolist()
    if not (
        len(rows) == len(lengths) == len(prefixes) == metadata["batch"]["batch_size"]
    ):
        raise ValueError("Inconsistent request counts")
    for row, n, prefix in zip(rows, lengths, prefixes):
        if not (0 < row < table.shape[0] and 0 <= prefix <= n <= table.shape[1]):
            raise ValueError(
                f"Request row {row} or length {n} does not fit the replay pool"
            )
        yield table[row, :n], prefix


def _check_slots(pool, slots):
    if slots.numel() and (slots.min() < 0 or slots.max() >= pool.size + pool.page_size):
        raise ValueError("Recorded KV slots do not fit the local pool")


class DecodeCheckpoint:
    """Reuse immutable prefix slots only across consecutive one-token appends."""

    def __init__(self, interval):
        if interval < 1:
            raise ValueError("--engine-snapshot-kv-interval must be positive")
        self.interval = interval
        self.reset()

    def reset(self):
        self.base = None
        self.batch = None
        self.rows = []
        self.age = 0

    def select(self, batch, tensors, prefixes, layout):
        rids = batch.get("rids")
        if (
            self.interval == 1
            or batch["forward_mode"] != "DECODE"
            or not rids
            or len(rids) != len(prefixes)
        ):
            self.reset()
            return prefixes

        rows = [tensors[f"row.{i}"] for i in range(len(prefixes))]
        identity = (tuple(rids), tensors["batch.req_pool_indices"].tolist())
        writes = tensors["batch.out_cache_loc"].reshape(-1)
        if (
            not torch.equal(writes, torch.stack([row[-1] for row in rows]))
            or torch.isin(writes, torch.cat(prefixes)).any()
        ):
            self.reset()
            return prefixes

        if (
            self.age + 1 < self.interval
            and identity == self.batch
            and all(
                torch.equal(prefix, old) for prefix, old in zip(prefixes, self.rows)
            )
        ):
            self.age += 1
            layout["base"] = self.base
            # Include the entire tail since the checkpoint, never a chain of deltas.
            prefixes = [prefix[-self.age :] for prefix in prefixes]
        else:
            self.age = 0
            self.base = layout
        self.batch = identity
        self.rows = rows
        return prefixes


def _copy_packed_kv(pool, indices):
    """Use the native all-layer transfer for matching, densely packed K/V rows."""
    from sgl_kernel.kvcacheio import transfer_kv_all_layer_lf_pf

    key = pool.k_buffer[0]
    row_bytes = key.stride(0) * key.element_size()
    packed = torch.empty(
        (2, len(indices), pool.layer_num, *key.shape[1:]),
        dtype=key.dtype,
        device="cpu",
        pin_memory=True,
    )
    transfer_kv_all_layer_lf_pf(
        src_k_layers=pool.k_data_ptrs,
        dst_k=packed[0],
        src_v_layers=pool.v_data_ptrs,
        dst_v=packed[1],
        src_indices=indices,
        dst_indices=torch.arange(len(indices), device=indices.device),
        item_size=row_bytes,
        dst_layout_dim=row_bytes * pool.layer_num,
        num_layers=pool.layer_num,
    )
    torch.cuda.current_stream(indices.device).synchronize()
    return packed


def capture_kv(runner, metadata, tensors, checkpoint=None):
    pool = runner.token_to_kv_pool
    layout = metadata["kv"] = {"layers": pool.layer_num, "page_size": pool.page_size}
    rows = list(_rows(metadata, tensors, runner))
    for i, (row, _) in enumerate(rows):
        tensors[f"row.{i}"] = cpu_copy(row, non_blocking=True)
    table = runner.req_to_token_pool.req_to_token
    if table.is_cuda:
        torch.cuda.current_stream(table.device).synchronize()
    prefixes = []
    for i, (_, prefix) in enumerate(rows):
        mapping = tensors[f"row.{i}"]
        _check_slots(pool, mapping)
        prefixes.append(mapping[:prefix])
    if checkpoint is not None:
        prefixes = checkpoint.select(metadata["batch"], tensors, prefixes, layout)
    # Shared prefixes appear in many rows but need only one copy. The suffix
    # consists of output slots; reading them would leak unrelated stale data.
    slots = torch.cat(prefixes).long().unique()
    tensors["slots"] = slots
    _check_slots(pool, tensors["batch.out_cache_loc"])
    if not slots.numel():
        return
    indices = slots.to(runner.device, non_blocking=True)
    if indices.is_cuda and pool.k_scale_buffer is None:
        key = pool.k_buffer[0]
        if key.stride(0) * key.element_size() % 8 == 0 and all(
            buf.shape == key.shape and buf.dtype == key.dtype and buf.is_contiguous()
            for buf in (*pool.k_buffer, *pool.v_buffer)
        ):
            tensors["kv"] = _copy_packed_kv(pool, indices)
            return
    chunks = pool.get_cpu_copy(indices)
    layout["chunks"] = [[len(chunk) for chunk in layer] for layer in chunks]
    for layer, entries in enumerate(chunks):
        for part, chunk in enumerate(entries):
            for j, data in enumerate(chunk):
                tensors[f"kv.{layer}.{part}.{j}"] = data.contiguous()


def _load_kv(pool, layout, tensors, device):
    slots = tensors["slots"]
    if not slots.numel():
        return
    if "kv" in tensors:
        parts = tensors["kv"].split(pool.cpu_offloading_chunk_size, dim=1)
        chunks = [
            [[part[0, :, layer], part[1, :, layer]] for part in parts]
            for layer in range(pool.layer_num)
        ]
    else:
        chunks = [
            [
                [tensors[f"kv.{layer}.{part}.{j}"] for j in range(count)]
                for part, count in enumerate(parts)
            ]
            for layer, parts in enumerate(layout["chunks"])
        ]
    pool.load_cpu_copy(chunks, slots.to(device))


def restore_kv(runner, metadata, tensors, base=None):
    pool = runner.token_to_kv_pool
    layout = metadata["kv"]
    if (layout["layers"], layout["page_size"]) != (pool.layer_num, pool.page_size):
        raise ValueError("Incompatible KV layer count or page size")
    _check_slots(pool, tensors["batch.out_cache_loc"])
    rows = list(_rows(metadata, tensors, runner))
    prefixes = []
    for i, (row, prefix) in enumerate(rows):
        mapping = tensors[f"row.{i}"]
        _check_slots(pool, mapping)
        if row.shape != mapping.shape:
            raise ValueError("Invalid request-to-token mapping")
        prefixes.append(mapping[:prefix])
    slots = tensors["slots"]
    if "base" in layout:
        if base is None:
            raise ValueError("Missing KV checkpoint")
        slots = torch.cat([base["slots"], slots]).sort().values
    if not torch.equal(torch.cat(prefixes).long().unique(), slots):
        raise ValueError("Saved KV slots do not match the prefix rows")
    if "base" in layout:
        _load_kv(pool, layout["base"], base, runner.device)
    _load_kv(pool, layout, tensors, runner.device)
    for i, (row, _) in enumerate(rows):
        row.copy_(tensors[f"row.{i}"])


def _pack(obj, name, omit, tensors, devices):
    # Rebuild only the known dataclasses, never pickle a live worker or pool.
    values = {}
    for field in fields(obj):
        key = field.name
        value = getattr(obj, key)
        if key in omit or not field.init:
            continue
        if value is None:
            if key == "seq_lens_sum":
                values[key] = None
            continue
        if isinstance(value, torch.Tensor):
            label = f"{name}.{key}"
            tensors[label] = cpu_copy(value, non_blocking=True)
            devices[label] = value.device.type
        elif key == "forward_mode":
            values[key] = value.name
        elif isinstance(value, (int, float, str, list, bool)):
            values[key] = value
        else:
            raise NotImplementedError(f"Unsupported engine snapshot field {name}.{key}")
    return values


def capture(runner, batch, checkpoint=None):
    import msgspec

    if batch.forward_mode.name not in ("EXTEND", "DECODE", "MIXED") or (
        batch.input_ids_from_graph or batch.positions is None or batch.input_ids is None
    ):
        raise NotImplementedError(
            "Expected a materialized text prefill or decode batch"
        )
    if (
        any(batch.mm_inputs or ())
        or batch.beam is not None
        or batch.spec_info is not None
        or batch.ngram_embedding_info is not None
        or batch.return_logprob
    ):
        raise NotImplementedError(
            "Snapshot requires standard text generation without logprobs"
        )
    sampling = batch.sampling_info
    facts = sampling.facts
    if (
        facts.grammar
        or facts.penalties
        or facts.watermark
        or facts.logit_bias
        or facts.custom_logit_processor
    ):
        raise NotImplementedError(
            "Snapshot requires stateless sampling without logit processors"
        )

    tensors, devices = {}, {}
    metadata = {
        "batch": _pack(
            batch,
            "batch",
            {"iteration_ids", "spec_algorithm", "sampling_info"},
            tensors,
            devices,
        ),
        "sampling": _pack(sampling, "sampling", {"facts", "device"}, tensors, devices),
        "facts": msgspec.structs.asdict(facts),
        "devices": devices,
    }
    if "cuda" in devices.values():
        torch.cuda.current_stream(runner.device).synchronize()
    capture_kv(runner, metadata, tensors, checkpoint)
    return metadata, tensors


def restore(runner, metadata, tensors, base=None):
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    restore_kv(runner, metadata, tensors, base)
    kwargs = {name: metadata[name].copy() for name in ("batch", "sampling")}
    for label, device in metadata["devices"].items():
        name, field = label.split(".")
        kwargs[name][field] = tensors[label].to(
            "cpu" if device == "cpu" else runner.device, copy=True
        )
    batch = kwargs["batch"]
    batch["forward_mode"] = ForwardMode[batch["forward_mode"]]
    for name, cls in (
        ("global_forward_mode", ForwardMode),
        ("capture_hidden_mode", CaptureHiddenMode),
    ):
        if name in batch:
            batch[name] = cls(batch[name])
    fb = ForwardBatch(
        **batch,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        sampling_info=SamplingBatchInfo(
            **kwargs["sampling"],
            device=runner.device,
            facts=SamplingFacts(**metadata["facts"]),
        ),
    )
    runner.runner_ids.bind_own_plan(fb)
    return fb


def outputs(logits_output):
    result = {}
    logits = logits_output.next_token_logits
    if logits is not None:
        result["logits"] = cpu_copy(logits)
    return result
