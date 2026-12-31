"""Read safetensors headers and reconcile each index with its own shards."""

import hashlib
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import PurePosixPath

MAX_HEADER = 100_000_000


def unique_keys(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate JSON key: {name}")
        result[name] = value
    return result


def read_header(path):
    size = path.stat().st_size
    # A buffered reader can prefetch the first data page when a header is short.
    with path.open("rb", buffering=0) as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("Truncated safetensors length")
        length = struct.unpack("<Q", prefix)[0]
        if not 0 < length <= min(MAX_HEADER, size - 8):
            raise ValueError(f"Invalid header length: {length}")
        raw = stream.read(length)
    header = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(header, dict):
        raise ValueError("Expected a safetensors header object")
    header.pop("__metadata__", None)
    spans = []
    for name, spec in header.items():
        if not isinstance(spec, dict) or not isinstance(spec.get("dtype"), str):
            raise ValueError(f"Missing dtype: {name}")
        shape, offsets = spec.get("shape"), spec.get("data_offsets")
        if not isinstance(shape, list) or any(
            type(n) is not int or n < 0 for n in shape
        ):
            raise ValueError(f"Invalid shape: {name}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(x) is not int for x in offsets)
        ):
            raise ValueError(f"Invalid offsets: {name}")
        start, end = offsets
        if not 0 <= start <= end <= size - 8 - length:
            raise ValueError(f"Offsets outside shard: {name}")
        spans.append((start, end, name))
    cursor = 0
    for start, end, name in sorted(spans):
        if start != cursor:
            raise ValueError(f"Non-contiguous data offsets: {name}")
        cursor = end
    if cursor != size - 8 - length:
        raise ValueError("Unaccounted bytes after final tensor")
    return header, hashlib.sha256(prefix + raw).hexdigest()


def check_index(index, mapping, shards):
    # A sibling draft or optional rotation file is not a missing main-model key.
    expected = defaultdict(set)
    for name, filename in mapping.items():
        if not isinstance(filename, str) or not filename.endswith(".safetensors"):
            raise ValueError(f"Invalid shard for {name}")
        path = PurePosixPath(filename)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe shard path: {filename}")
        expected[str(PurePosixPath(index).parent / path)].add(name)
    missing_files = sorted(expected.keys() - shards.keys())
    missing, extra = {}, {}
    for shard, names in expected.items():
        if shard not in shards:
            continue
        if diff := names - shards[shard]:
            missing[shard] = sorted(diff)
        if diff := shards[shard] - names:
            extra[shard] = sorted(diff)
    # Extra entries may be second copies of keys explicitly routed to another shard.
    # Header inspection cannot establish that their values or loader precedence agree.
    duplicates = {
        name: mapping[name]
        for names in extra.values()
        for name in names
        if name in mapping
    }
    complete = bool(mapping) and not (missing_files or missing)
    return dict(
        tensors=len(mapping),
        shards=len(expected),
        missing_shards=missing_files,
        missing_from_shard=missing,
        unlisted_in_shard=extra,
        extra_entries=sum(map(len, extra.values())),
        duplicate_targets=duplicates,
        complete=complete,
        matches=complete and not extra,
    ), expected.keys()


def scan_weights(files, out):
    shards, hashes, indexes, issues = {}, {}, {}, {}
    dtypes = Counter()
    patterns = defaultdict(Counter)
    with (out / "tensors.jsonl").open("x", encoding="utf-8") as inventory:
        for rel, path in files.items():
            if not rel.endswith(".safetensors"):
                continue
            try:
                header, hashes[rel] = read_header(path)
            except (OSError, ValueError) as exc:
                issues[rel] = str(exc)
                continue
            shards[rel] = set(header)
            for name, spec in header.items():
                dtype, shape = spec["dtype"], spec["shape"]
                dtypes[dtype] += 1
                pattern = re.sub(r"(?<=\.)\d+(?=\.|$)", "#", name)
                patterns[pattern][f"{dtype} {shape}"] += 1
                row = dict(shard=rel, name=name, dtype=dtype, shape=shape)
                print(json.dumps(row, separators=(",", ":")), file=inventory)

    referenced = set()
    for rel, path in files.items():
        if not rel.endswith(".safetensors.index.json"):
            continue
        try:
            data = json.loads(path.read_bytes(), object_pairs_hook=unique_keys)
            if not isinstance(data, dict) or not isinstance(
                data.get("weight_map"), dict
            ):
                raise ValueError("Missing weight_map")
            report, names = check_index(rel, data["weight_map"], shards)
            indexes[rel] = report
            referenced.update(names)
            if not report["complete"]:
                issues[rel] = (
                    "Empty index, missing shard or missing mapped key; see weights.json"
                )
        except (OSError, ValueError) as exc:
            issues[rel] = str(exc)
    standalone = {rel: len(shards[rel]) for rel in sorted(shards.keys() - referenced)}
    detail = dict(
        header_sha256=hashes, indexes=indexes, standalone=standalone, patterns=patterns
    )
    (out / "weights.json").write_text(
        json.dumps(detail, indent=2, sort_keys=True), encoding="utf-8"
    )
    brief = dict(
        shards=len(shards),
        tensors=sum(dtypes.values()),
        dtypes=dtypes,
        patterns=len(patterns),
        indexes={
            k: {
                f: v[f]
                for f in ("tensors", "shards", "complete", "matches", "extra_entries")
            }
            for k, v in indexes.items()
        },
        standalone=len(standalone),
    )
    return brief, issues
