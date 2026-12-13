"""Merge Chrome or Perfetto trace files from multiple ranks (TP, DP, PP, EP)."""

import glob
import gzip
import io
import json
import logging
import os
import re
import tarfile
import zlib
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Protobuf wire-format constants for `perfetto.protos.Trace` and `TracePacket`.
_WIRE_VARINT = 0
_WIRE_64BIT = 1
_WIRE_LEN = 2
_WIRE_SGROUP = 3
_WIRE_EGROUP = 4
_WIRE_32BIT = 5
_TRACE_PACKET_FIELD = 1
_PACKET_CLOCK_SNAPSHOT_FIELD = 6
_PACKET_COMPRESSED_PACKETS_FIELD = 50
_PACKET_MACHINE_ID_FIELD = 98
_PACKET_ZSTD_COMPRESSED_PACKETS_FIELD = 133


def _decompress_zstd(data: bytes) -> Optional[bytes]:
    try:
        from compression import zstd as stdlib_zstd  # type: ignore[import-not-found]

        return stdlib_zstd.decompress(data)
    except Exception:
        pass
    for mod_name in ("zstandard", "pyzstd"):
        try:
            mod = __import__(mod_name)
            if hasattr(mod, "decompress"):
                return mod.decompress(data)
            return mod.ZstdDecompressor().decompress(data)
        except Exception:
            continue
    return None


def _read_varint_from_stream(stream: BinaryIO) -> Optional[int]:
    """Read a base-128 varint from ``stream``; returns ``None`` at clean EOF."""
    first = stream.read(1)
    if not first:
        return None
    result = first[0] & 0x7F
    shift = 7
    b = first[0]
    while b & 0x80:
        if shift >= 64:
            raise ValueError("Malformed protobuf varint in .pftrace stream")
        nxt = stream.read(1)
        if not nxt:
            raise ValueError("Truncated protobuf varint in .pftrace stream")
        b = nxt[0]
        result |= (b & 0x7F) << shift
        shift += 7
    return result


def _read_varint_from_bytes(buf: memoryview, pos: int) -> Tuple[int, int]:
    """Read a base-128 varint from ``buf[pos:]``, returning ``(value, next_pos)``."""
    n = len(buf)
    result = 0
    shift = 0
    while pos < n:
        if shift >= 64:
            raise ValueError("Malformed protobuf varint in TracePacket")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    raise ValueError("Truncated protobuf varint in TracePacket")


def _skip_group_in_bytes(view: memoryview, pos: int, group_field: int) -> int:
    n = len(view)
    stack = [group_field]
    while stack:
        if pos >= n:
            raise ValueError("Unterminated protobuf group in TracePacket")
        tag, pos = _read_varint_from_bytes(view, pos)
        fn = tag >> 3
        wt = tag & 0x7
        if fn == 0:
            raise ValueError("Invalid protobuf field number 0 in TracePacket")
        if wt == _WIRE_VARINT:
            _, pos = _read_varint_from_bytes(view, pos)
        elif wt == _WIRE_64BIT:
            if pos + 8 > n:
                raise ValueError("Truncated fixed64 field in TracePacket")
            pos += 8
        elif wt == _WIRE_LEN:
            length, pos = _read_varint_from_bytes(view, pos)
            if pos + length > n:
                raise ValueError("Truncated length-delimited field in TracePacket")
            pos += length
        elif wt == _WIRE_SGROUP:
            stack.append(fn)
        elif wt == _WIRE_EGROUP:
            expected = stack.pop()
            if fn != expected:
                raise ValueError("Mismatched protobuf end-group tag in TracePacket")
        elif wt == _WIRE_32BIT:
            if pos + 4 > n:
                raise ValueError("Truncated fixed32 field in TracePacket")
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt} in TracePacket")
    return pos


def _skip_group_in_stream(f: BinaryIO, group_field: int, source_label: str) -> None:
    stack = [group_field]
    while stack:
        tag = _read_varint_from_stream(f)
        if tag is None:
            raise ValueError(f"Unterminated protobuf group in {source_label}")
        fn = tag >> 3
        wt = tag & 0x7
        if fn == 0:
            raise ValueError(f"Invalid protobuf tag in {source_label}")
        if wt == _WIRE_VARINT:
            if _read_varint_from_stream(f) is None:
                raise ValueError(f"Truncated varint field in {source_label}")
        elif wt == _WIRE_64BIT:
            if len(f.read(8)) != 8:
                raise ValueError(f"Truncated fixed64 field in {source_label}")
        elif wt == _WIRE_LEN:
            length = _read_varint_from_stream(f)
            if length is None:
                raise ValueError(f"Truncated length varint in {source_label}")
            f.seek(length, os.SEEK_CUR)
        elif wt == _WIRE_SGROUP:
            stack.append(fn)
        elif wt == _WIRE_EGROUP:
            expected = stack.pop()
            if fn != expected:
                raise ValueError(f"Mismatched protobuf end-group tag in {source_label}")
        elif wt == _WIRE_32BIT:
            if len(f.read(4)) != 4:
                raise ValueError(f"Truncated fixed32 field in {source_label}")
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt} in {source_label}")


def _scan_trace_packet(payload: bytes) -> Tuple[bool, Optional[int]]:
    """Inspect one serialized ``TracePacket`` for ``clock_snapshot`` and ``machine_id``."""
    view = memoryview(payload)
    pos = 0
    n = len(view)
    has_clock_snapshot = False
    machine_id: Optional[int] = None
    while pos < n:
        tag, pos = _read_varint_from_bytes(view, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if field_num == 0:
            raise ValueError("Invalid protobuf field number 0 in TracePacket")
        if wire_type == _WIRE_VARINT:
            val, pos = _read_varint_from_bytes(view, pos)
            if field_num == _PACKET_MACHINE_ID_FIELD:
                machine_id = val & 0xFFFFFFFF
        elif wire_type == _WIRE_64BIT:
            if pos + 8 > n:
                raise ValueError("Truncated fixed64 field in TracePacket")
            pos += 8
        elif wire_type == _WIRE_LEN:
            length, pos = _read_varint_from_bytes(view, pos)
            if pos + length > n:
                raise ValueError("Truncated length-delimited field in TracePacket")
            if field_num == _PACKET_CLOCK_SNAPSHOT_FIELD:
                has_clock_snapshot = True
            elif field_num in (
                _PACKET_COMPRESSED_PACKETS_FIELD,
                _PACKET_ZSTD_COMPRESSED_PACKETS_FIELD,
            ):
                nested_raw = bytes(view[pos : pos + length])
                decompressed = (
                    zlib.decompress(nested_raw)
                    if field_num == _PACKET_COMPRESSED_PACKETS_FIELD
                    else _decompress_zstd(nested_raw)
                )
                if decompressed is not None:
                    _, nested_clock, nested_mid = _scan_trace_stream(
                        io.BytesIO(decompressed), "<compressed_packets>"
                    )
                    if nested_clock:
                        has_clock_snapshot = True
                    if nested_mid:
                        machine_id = nested_mid
            pos += length
        elif wire_type == _WIRE_SGROUP:
            pos = _skip_group_in_bytes(view, pos, field_num)
        elif wire_type == _WIRE_32BIT:
            if pos + 4 > n:
                raise ValueError("Truncated fixed32 field in TracePacket")
            pos += 4
        else:
            raise ValueError(
                f"Unsupported protobuf wire type {wire_type} in TracePacket"
            )
    return has_clock_snapshot, machine_id


def _scan_trace_stream(
    f: BinaryIO, source_label: str
) -> Tuple[bool, bool, Optional[int]]:
    saw_packet = False
    has_clock_snapshot = False
    machine_id: Optional[int] = None

    while True:
        tag = _read_varint_from_stream(f)
        if tag is None:
            break
        field_num = tag >> 3
        wire_type = tag & 0x7
        if field_num == 0:
            raise ValueError(f"Invalid protobuf tag in {source_label}")
        if wire_type == _WIRE_LEN:
            length = _read_varint_from_stream(f)
            if length is None:
                raise ValueError(f"Truncated length varint in {source_label}")
            if field_num == _TRACE_PACKET_FIELD:
                saw_packet = True
                payload = f.read(length)
                if len(payload) != length:
                    raise ValueError(f"Truncated TracePacket payload in {source_label}")
                pkt_has_clock, pkt_machine_id = _scan_trace_packet(payload)
                if pkt_has_clock:
                    has_clock_snapshot = True
                if pkt_machine_id:
                    machine_id = pkt_machine_id
                if has_clock_snapshot and machine_id:
                    return saw_packet, has_clock_snapshot, machine_id
            else:
                f.seek(length, os.SEEK_CUR)
        elif wire_type == _WIRE_VARINT:
            if _read_varint_from_stream(f) is None:
                raise ValueError(f"Truncated varint field in {source_label}")
        elif wire_type == _WIRE_64BIT:
            if len(f.read(8)) != 8:
                raise ValueError(f"Truncated fixed64 field in {source_label}")
        elif wire_type == _WIRE_SGROUP:
            _skip_group_in_stream(f, field_num, source_label)
        elif wire_type == _WIRE_32BIT:
            if len(f.read(4)) != 4:
                raise ValueError(f"Truncated fixed32 field in {source_label}")
        else:
            raise ValueError(
                f"Unsupported protobuf wire type {wire_type} in {source_label}"
            )

    return saw_packet, has_clock_snapshot, machine_id


def validate_pftrace_file(path: str) -> int:
    """Verify ``path`` is a Perfetto trace carrying a ``ClockSnapshot`` and ``machine_id``.

    Returns the validated non-zero ``machine_id`` and stops scanning as soon as
    both preamble fields are observed so large traces are not read into memory.
    """
    with open(path, "rb") as f:
        saw_packet, has_clock_snapshot, machine_id = _scan_trace_stream(f, path)

    if not saw_packet:
        raise ValueError(f"Perfetto trace {path} contains no TracePacket records")
    if not has_clock_snapshot:
        raise ValueError(
            f"Perfetto trace {path} is missing a ClockSnapshot packet required for merging"
        )
    if not machine_id:
        raise ValueError(
            f"Perfetto trace {path} is missing a non-zero machine_id required for merging"
        )
    return machine_id


class ProfileMerger:
    """Merge profile traces from all parallelism types: TP, DP, PP, EP."""

    def __init__(self, output_dir: str, profile_id: str, profile_prefix: str = ""):
        self.output_dir = output_dir
        self.profile_id = profile_id
        self.profile_prefix = profile_prefix or ""
        self._last_merged_format: Optional[str] = None
        self.merged_trace_path = os.path.join(
            output_dir, f"merged-{profile_id}.trace.json.gz"
        )
        self.merged_perfetto_path = os.path.join(
            output_dir, f"merged-{profile_id}.pftrace.tar"
        )

        # Rank types in priority order (used for sorting and labeling)
        self.rank_types = ["tp", "dp", "pp", "ep"]

        # Sort index multipliers: DP (highest) > EP > PP > TP (lowest)
        # These ensure proper visual ordering in trace viewer
        self.sort_index_multipliers = {
            "dp_rank": 100_000_000,
            "ep_rank": 1_000_000,
            "pp_rank": 10_000,
            "tp_rank": 100,
        }

        # PID threshold for sort_index updates (only update for system PIDs < 1000)
        self.pid_sort_index_threshold = 1000

    def merge_chrome_traces(self) -> str:
        """Merge Chrome traces from all ranks into a single trace.

        Returns:
            Path to merged trace file.

        Raises:
            ValueError: If no trace files found.
        """
        trace_files = self._discover_trace_files()
        if not trace_files:
            raise ValueError(f"No trace files found for profile_id: {self.profile_id}")

        logger.info(f"Found {len(trace_files)} trace files to merge")

        merged_trace = {"traceEvents": []}
        all_device_properties = []

        for trace_file in sorted(trace_files, key=self._get_rank_sort_key):
            rank_info = self._extract_rank_info(trace_file)
            logger.info(f"Processing {trace_file} with rank info: {rank_info}")

            output = self._handle_file(trace_file, rank_info)

            merged_trace["traceEvents"].extend(output["traceEvents"])

            if "deviceProperties" in output:
                all_device_properties.extend(output["deviceProperties"])
                del output["deviceProperties"]

            for key, value in output.items():
                if key != "traceEvents" and key not in merged_trace:
                    merged_trace[key] = value

        if all_device_properties:
            merged_trace["deviceProperties"] = all_device_properties

        with gzip.open(self.merged_trace_path, "wb") as f:
            f.write(json.dumps(merged_trace).encode("utf-8"))

        self._last_merged_format = "chrome"
        logger.info(f"Merged profile saved to: {self.merged_trace_path}")
        logger.info(f"Total events merged: {len(merged_trace['traceEvents'])}")

        return self.merged_trace_path

    def _expected_stem_prefixes(self) -> Tuple[str, ...]:
        if self.profile_prefix:
            return (f"{self.profile_prefix}-{self.profile_id}-TP-",)
        return (f"{self.profile_id}-TP-",)

    def _discover_trace_files(self) -> List[str]:
        """Discover trace files matching profile_id (supports TP/DP/PP/EP formats)."""
        prefix_part = f"{self.profile_prefix}-" if self.profile_prefix else ""
        patterns = [f"{prefix_part}{self.profile_id}*.trace.json.gz"]

        trace_files = []
        for pattern in patterns:
            search_pattern = os.path.join(self.output_dir, pattern)
            trace_files.extend(glob.glob(search_pattern))

        trace_files = [
            f
            for f in trace_files
            if not f.endswith(f"merged-{self.profile_id}.trace.json.gz")
            and not f.endswith("-memory.pickle")
            and "TP-" in f
        ]
        trace_files = list(set(trace_files))
        return trace_files

    def _discover_perfetto_files(self) -> List[str]:
        """Discover ``.pftrace`` files matching ``profile_id`` across TP/DP/PP/EP ranks."""
        expected_prefixes = self._expected_stem_prefixes()
        merged_basename = os.path.basename(self.merged_perfetto_path)
        matches = set()
        for prefix in expected_prefixes:
            search_pattern = os.path.join(self.output_dir, f"{prefix}*.pftrace")
            for filepath in glob.glob(search_pattern):
                basename = os.path.basename(filepath)
                if basename != merged_basename and basename.startswith(prefix):
                    matches.add(filepath)
        return list(matches)

    def merge_perfetto_traces(self) -> str:
        """Validate per-rank ``.pftrace`` files and bundle them into a POSIX ``.tar`` archive.

        Perfetto UI and ``trace_processor`` natively ingest ``.tar`` archives of
        ``.pftrace`` files and align events across ranks/hosts via each file's
        ``ClockSnapshot`` and ``machine_id``.
        """
        trace_files = self._discover_perfetto_files()
        if not trace_files:
            raise ValueError(
                f"No .pftrace files found for profile_id: {self.profile_id}"
            )

        ordered_files = sorted(trace_files, key=self._get_rank_sort_key)
        for trace_file in ordered_files:
            validate_pftrace_file(trace_file)

        partial_path = self.merged_perfetto_path + ".tmp"
        try:
            with tarfile.open(
                partial_path, "w", format=tarfile.USTAR_FORMAT
            ) as archive:
                for trace_file in ordered_files:
                    logger.info(f"Archiving Perfetto trace: {trace_file}")
                    archive.add(trace_file, arcname=os.path.basename(trace_file))
            os.replace(partial_path, self.merged_perfetto_path)
        except BaseException:
            if os.path.exists(partial_path):
                os.remove(partial_path)
            raise

        self._last_merged_format = "perfetto"
        logger.info(f"Merged Perfetto archive saved to: {self.merged_perfetto_path}")
        return self.merged_perfetto_path

    def _extract_rank_info(self, filename: str) -> Dict[str, int]:
        """Extract rank info (TP/DP/PP/EP) from filename."""
        basename = os.path.basename(filename)
        rank_info = {}

        for rank_type in self.rank_types:
            match = re.search(rf"{rank_type.upper()}-(\d+)", basename)
            if match:
                rank_info[f"{rank_type}_rank"] = int(match.group(1))

        return rank_info

    def _create_rank_label(self, rank_info: Dict[str, int]) -> str:
        parts = []
        for rank_type in self.rank_types:
            rank_key = f"{rank_type}_rank"
            if rank_key in rank_info:
                parts.append(f"{rank_type.upper()}{rank_info[rank_key]:02d}")

        return f"[{'-'.join(parts)}]" if parts else "[Unknown]"

    def _handle_file(self, path: str, rank_info: Dict[str, int]) -> Dict[str, Any]:
        logger.info(f"Processing file: {path}")

        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                trace = json.load(f)

            output = {
                key: value for key, value in trace.items() if key != "traceEvents"
            }
            output["traceEvents"] = self._process_events(
                trace.get("traceEvents", []), rank_info
            )
            return output

        except Exception as e:
            logger.error(f"Failed to process trace file {path}: {e}")
            return {"traceEvents": []}

    def _process_events(
        self, events: List[Dict], rank_info: Dict[str, int]
    ) -> List[Dict]:
        """Process events: update sort_index and add rank labels to PIDs."""
        rank_label = self._create_rank_label(rank_info)

        for event in events:
            if event.get("name") == "process_sort_index":
                pid = self._maybe_cast_int(event.get("pid"))
                if pid is not None and pid < self.pid_sort_index_threshold:
                    event["args"]["sort_index"] = self._calculate_sort_index(
                        rank_info, pid
                    )

            event["pid"] = f"{rank_label} {event['pid']}"

        return events

    def _calculate_sort_index(self, rank_info: Dict[str, int], pid: int) -> int:
        sort_index = pid
        for rank_type, multiplier in self.sort_index_multipliers.items():
            sort_index += rank_info.get(rank_type, 0) * multiplier
        return sort_index

    def _get_rank_sort_key(self, path: str) -> Tuple[int, int, int, int]:
        rank_info = self._extract_rank_info(path)
        return tuple(
            rank_info.get(f"{rank_type}_rank", 0)
            for rank_type in ["dp", "ep", "pp", "tp"]
        )

    def _maybe_cast_int(self, x) -> Optional[int]:
        try:
            return int(x)
        except (ValueError, TypeError):
            return None

    def get_merge_summary(self) -> Dict[str, Any]:
        use_perfetto = self._last_merged_format == "perfetto" or (
            self._last_merged_format is None
            and os.path.exists(self.merged_perfetto_path)
            and not os.path.exists(self.merged_trace_path)
        )
        if use_perfetto and os.path.exists(self.merged_perfetto_path):
            try:
                with tarfile.open(self.merged_perfetto_path, "r") as archive:
                    members = [m.name for m in archive.getmembers() if m.isfile()]
                return {
                    "merged_file": self.merged_perfetto_path,
                    "total_files": len(members),
                    "source_files": members,
                    "profile_id": self.profile_id,
                }
            except Exception as e:
                return {"error": f"Failed to read merged Perfetto archive: {str(e)}"}

        if not os.path.exists(self.merged_trace_path):
            return {"error": "Merged trace file not found"}

        try:
            with gzip.open(self.merged_trace_path, "rt") as f:
                merged_data = json.load(f)

            trace_files = self._discover_trace_files()

            return {
                "merged_file": self.merged_trace_path,
                "total_events": len(merged_data.get("traceEvents", [])),
                "total_files": len(trace_files),
                "source_files": [os.path.basename(f) for f in trace_files],
                "profile_id": self.profile_id,
                "device_properties_count": len(merged_data.get("deviceProperties", [])),
            }
        except Exception as e:
            return {"error": f"Failed to read merged trace: {str(e)}"}
