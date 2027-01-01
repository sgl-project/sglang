# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from __future__ import annotations

import copy
import dataclasses
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Union

from sglang.srt.constants import ROUTING_KEY_HEADER
from sglang.srt.environ import envs
from sglang.srt.multimodal.media_io import ImageData, VideoData
from sglang.srt.runtime_context import get_context, get_exec
from sglang.srt.sampling.watermarking.redaction import (
    WATERMARK_CONTAINER_FIELD_NAMES,
    WATERMARK_SECRET_FIELD_NAMES,
    redact_watermark_secrets,
)
from sglang.srt.utils.log_utils import create_log_targets, log_json

if TYPE_CHECKING:
    import fastapi

    from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput

logger = logging.getLogger(__name__)

_DEFAULT_WHITELISTED_HEADERS = [ROUTING_KEY_HEADER]
WHITELISTED_HEADERS = _DEFAULT_WHITELISTED_HEADERS + [
    h.lower() for h in envs.SGLANG_LOG_REQUEST_HEADERS.get()
]

# OpenAI chat content-part type -> modality name in the logged summary.
_OPENAI_PART_MODALITIES = {
    "image_url": "image",
    "video_url": "video",
    "audio_url": "audio",
    "input_audio": "audio",
}


def _media_payload_len(item: Any) -> int:
    """Length of a media item's inline payload or reference (characters of a data
    URI, URL or path, or bytes of raw data); 0 for decoded objects."""
    if isinstance(item, (str, bytes)):
        return len(item)
    if isinstance(item, dict):
        payload = item.get("url", item.get("data"))
        return len(payload) if isinstance(payload, (str, bytes)) else 0
    if isinstance(item, (ImageData, VideoData)):
        return len(item.url)
    return 0


def _parallel_sample_count(obj: Union[GenerateReqInput, EmbeddingReqInput]) -> int:
    # Only normalized generation requests carry this field.
    return getattr(obj, "parallel_sample_num", 1)


def _summarize_multimodal(
    obj: Union[GenerateReqInput, EmbeddingReqInput],
) -> Dict[str, Dict[str, int]]:
    """Per-modality item count and payload length, so a log line records that a
    request carried media without carrying the media itself."""
    summary: Dict[str, Dict[str, int]] = {}
    # Normalization repeats the media lists once per parallel sample; count what
    # the client sent.
    num_samples = _parallel_sample_count(obj)
    for value, modality in (
        (obj.image_data, "image"),
        (obj.video_data, "video"),
        (obj.audio_data, "audio"),
    ):
        if value is None:
            continue
        if isinstance(value, list) and num_samples > 1:
            value = value[: len(value) // num_samples]
        count = payload_len = 0
        for item in value if isinstance(value, list) else [value]:
            # A batch request holds one list of items per sub-request.
            for leaf in item if isinstance(item, list) else [item]:
                if leaf is None:
                    continue
                count += 1
                payload_len += _media_payload_len(leaf)
        if count:
            summary[modality] = {"count": count, "payload_len": payload_len}
    return summary


def _summarize_openai_multimodal(obj: Any) -> Dict[str, Dict[str, int]]:
    """Media content parts of a dumped chat request, per modality."""
    summary: Dict[str, Dict[str, int]] = {}
    messages = obj.get("messages") if isinstance(obj, dict) else None
    for message in messages if isinstance(messages, list) else ():
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            modality = _OPENAI_PART_MODALITIES.get(part_type)
            if modality is None:
                continue
            payload = part.get(part_type)
            if isinstance(payload, dict):
                payload = payload.get("url", payload.get("data"))
            entry = summary.setdefault(modality, {"count": 0, "payload_len": 0})
            entry["count"] += 1
            entry["payload_len"] += (
                len(payload) if isinstance(payload, (str, bytes)) else 0
            )
    return summary


def _extract_whitelisted_headers(
    request: Optional[fastapi.Request],
) -> Optional[Dict[str, str]]:
    if request is None:
        return None
    return {h: v for h in WHITELISTED_HEADERS if (v := request.headers.get(h))}


class RequestLogger:
    def __init__(
        self,
        log_requests: bool,
        log_requests_level: int,
        log_requests_format: str,
        log_requests_target: Optional[List[str]],
    ):
        self.log_requests = log_requests
        self.log_requests_level = log_requests_level
        self.log_requests_format = log_requests_format
        self.log_requests_target = log_requests_target

        self.metadata: Tuple[Optional[int], Optional[Set[str]], Optional[Set[str]]] = (
            self._compute_metadata()
        )
        self.targets = self._setup_targets()

        self.log_exceeded_ms = envs.SGLANG_LOG_REQUEST_EXCEEDED_MS.get()

    def _setup_targets(self) -> List[logging.Logger]:
        return create_log_targets(
            targets=self.log_requests_target, name_prefix=__name__
        )

    def configure(
        self,
        log_requests: Optional[bool] = None,
        log_requests_level: Optional[int] = None,
        log_requests_format: Optional[str] = None,
        log_requests_target: Optional[List[str]] = None,
    ) -> None:
        if log_requests is not None:
            self.log_requests = log_requests
        if log_requests_level is not None:
            self.log_requests_level = log_requests_level
        if log_requests_format is not None:
            self.log_requests_format = log_requests_format
        if log_requests_target is not None:
            self.log_requests_target = log_requests_target

        self.metadata = self._compute_metadata()
        self.targets = self._setup_targets()

    def logs_field_on_finish(self, name: str) -> bool:
        _, skip_names, _ = self.metadata
        return self.log_requests and name not in (skip_names or ())

    def log_received_request(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        tokenizer: Any = None,
        request: Optional[fastapi.Request] = None,
    ) -> None:
        if not self.log_requests:
            return

        obj = self._with_decoded_text(obj, tokenizer)
        max_length, skip_names, _ = self.metadata
        headers = _extract_whitelisted_headers(request)
        multimodal = _summarize_multimodal(obj)
        obj_to_log = _redact_client_watermark(obj)
        if self.log_requests_format == "json":
            log_data = {
                "rid": obj.rid,
                "obj": _transform_data_for_logging(obj_to_log, max_length, skip_names),
            }
            if multimodal:
                log_data["multimodal"] = multimodal
            if headers:
                log_data["headers"] = headers
            log_json(self.targets, "request.received", log_data)
        else:
            multimodal_str = f", multimodal={multimodal}" if multimodal else ""
            headers_str = f", headers={headers}" if headers else ""
            self._log(
                f"Receive: obj={_dataclass_to_string_truncated(obj_to_log, max_length, skip_names=skip_names)}{multimodal_str}{headers_str}"
            )

    def _with_decoded_text(self, obj: Any, tokenizer: Any) -> Any:
        if (
            self.log_requests_level < 2
            or obj.text is not None
            or obj.input_ids is None
            or tokenizer is None
        ):
            return obj

        # Bound decoding work as well as the formatted output at partial level.
        # Share the budget across batch members rather than decoding it per row.
        budget = 2048 if self.log_requests_level == 2 else None

        def decode(ids, token_budget):
            if token_budget is None or len(ids) <= token_budget:
                return tokenizer.decode(ids, skip_special_tokens=False)
            head = token_budget // 2
            tail = token_budget - head
            return (
                tokenizer.decode(ids[:head], skip_special_tokens=False)
                + " ... "
                + tokenizer.decode(ids[-tail:], skip_special_tokens=False)
            )

        ids = obj.input_ids
        if ids and isinstance(ids[0], list):
            omitted = budget is not None and len(ids) > budget
            if omitted:
                head = budget // 2
                ids = ids[:head] + ids[-(budget - head) :]
            per_row = budget // len(ids) if budget is not None else None
            # Parallel sampling repeats references to the same rows. Reuse a
            # preview only within this record, after fixing the per-row budget.
            if _parallel_sample_count(obj) > 1:
                previews = {}
                decoded = []
                for row in ids:
                    key = id(row)
                    if key not in previews:
                        previews[key] = decode(row, per_row)
                    decoded.append(previews[key])
            else:
                decoded = [decode(row, per_row) for row in ids]
            if omitted:
                decoded.insert(head, "...")
        else:
            decoded = decode(ids, budget)

        # Keep the sampling count for media summaries without replacing the
        # inference request's text. dataclasses.replace drops normalized state.
        preview = copy.copy(obj)
        preview.text = decoded
        return preview

    def log_openai_received_request(
        self,
        obj: Any,
        request: Optional[fastapi.Request] = None,
    ) -> None:
        """Log the raw OpenAI request payload before request adaptation/tokenization."""
        max_length, _, _ = self.metadata
        max_length = max_length if max_length is not None else 2048
        headers = _extract_whitelisted_headers(request)

        if hasattr(obj, "model_dump"):
            obj_to_log = obj.model_dump(exclude_none=True)
        else:
            obj_to_log = obj
        obj_to_log = _redact_client_watermark(obj_to_log)
        multimodal = _summarize_openai_multimodal(obj_to_log)

        if self.log_requests_format == "json":
            log_data = {
                "obj": _transform_data_for_logging(obj_to_log, max_length=max_length),
            }
            if multimodal:
                log_data["multimodal"] = multimodal
            if headers:
                log_data["headers"] = headers
            log_json(self.targets, "request.received.openai", log_data)
        else:
            multimodal_str = f", multimodal={multimodal}" if multimodal else ""
            headers_str = f", headers={headers}" if headers else ""
            self._log(
                f"Receive OpenAI: obj={_dataclass_to_string_truncated(obj_to_log, max_length)}{multimodal_str}{headers_str}"
            )

    def log_finished_request(
        self,
        obj: Union[GenerateReqInput, EmbeddingReqInput],
        out: Any,
        request: Optional[fastapi.Request] = None,
        tokenizer: Any = None,
    ) -> None:
        if not self.log_requests:
            return

        e2e_latency_ms = out["meta_info"].get("e2e_latency", 0) * 1000
        if self.log_exceeded_ms > 0 and e2e_latency_ms < self.log_exceeded_ms:
            return

        obj = self._with_decoded_text(obj, tokenizer)
        max_length, skip_names, out_skip_names = self.metadata
        headers = _extract_whitelisted_headers(request)
        multimodal = _summarize_multimodal(obj)
        obj_to_log = _redact_client_watermark(obj)
        if self.log_requests_format == "json":
            log_data = {
                "rid": obj.rid,
                "obj": _transform_data_for_logging(obj_to_log, max_length, skip_names),
            }
            if multimodal:
                log_data["multimodal"] = multimodal
            if headers:
                log_data["headers"] = headers
            log_data["out"] = _transform_data_for_logging(
                out, max_length, out_skip_names
            )
            log_json(self.targets, "request.finished", log_data)
        else:
            obj_str = _dataclass_to_string_truncated(
                obj_to_log, max_length, skip_names=skip_names
            )
            out_str = f", out={_dataclass_to_string_truncated(out, max_length, skip_names=out_skip_names)}"
            multimodal_str = f", multimodal={multimodal}" if multimodal else ""
            headers_str = f", headers={headers}" if headers else ""
            self._log(f"Finish: obj={obj_str}{multimodal_str}{headers_str}{out_str}")

    def _compute_metadata(
        self,
    ) -> Tuple[Optional[int], Optional[Set[str]], Optional[Set[str]]]:
        max_length: Optional[int] = None
        skip_names: Optional[Set[str]] = None
        out_skip_names: Optional[Set[str]] = None
        if self.log_requests:
            if self.log_requests_level == 0:
                max_length = 1 << 30
                skip_names = {
                    "text",
                    "input_ids",
                    "input_embeds",
                    "image_data",
                    "audio_data",
                    "video_data",
                    "lora_path",
                    "sampling_params",
                }
                out_skip_names = {"text", "output_ids", "embedding"}
            elif self.log_requests_level == 1:
                max_length = 1 << 30
                skip_names = {
                    "text",
                    "input_ids",
                    "input_embeds",
                    "image_data",
                    "audio_data",
                    "video_data",
                    "lora_path",
                }
                out_skip_names = {"text", "output_ids", "embedding"}
            elif self.log_requests_level == 2:
                max_length = 2048
            elif self.log_requests_level == 3:
                max_length = 1 << 30
            else:
                raise ValueError(
                    f"Invalid --log-requests-level: {self.log_requests_level=}"
                )
        return max_length, skip_names, out_skip_names

    def _log(self, msg: str) -> None:
        for target in self.targets:
            target.info(msg)


def _watermark_redaction_enabled() -> bool:
    # Standalone formatting keeps redaction when no server config is published.
    return (
        not get_context().is_config_namespace_published("exec")
        or get_exec().features.enable_watermark
    )


def _maybe_redact_watermark_secrets(data: Any) -> Any:
    if not _watermark_redaction_enabled():
        return data
    return redact_watermark_secrets(data)


def _has_client_watermark(obj: Any) -> bool:
    # Look only where a client can put a watermark config; walking the request
    # would scan its token-id lists.
    if isinstance(obj, dict):
        # The OpenAI request, dumped to a dict.
        return obj.get("watermark") is not None
    # EmbeddingReqInput has no watermark field.
    watermark = getattr(obj, "watermark", None)
    watermarks = watermark if isinstance(watermark, list) else [watermark]
    sampling_params = obj.sampling_params
    if isinstance(sampling_params, dict):
        sampling_params = [sampling_params]
    return any(item is not None for item in watermarks) or any(
        isinstance(params, dict) and params.get("watermark") is not None
        for params in sampling_params or ()
    )


def _redact_client_watermark(obj: Any) -> Any:
    # A client can send a watermark key to a server without --enable-watermark,
    # and the request is logged before validation rejects it.
    if not _has_client_watermark(obj) or _watermark_redaction_enabled():
        return obj
    if isinstance(obj, dict):
        # Redact only the OpenAI request's watermark config; walking the whole
        # dict would scan its prompt.
        return {
            **obj,
            "watermark": redact_watermark_secrets(
                obj["watermark"], in_watermark_config=True
            ),
        }
    return redact_watermark_secrets(obj)


def _redact_field(name: str, value: Any) -> Any:
    # Redact by name instead of walking the whole object: requests carry
    # ~100k-entry token-id lists, and the recursive walk costs tens of ms.
    if not _watermark_redaction_enabled():
        return value
    if name in WATERMARK_SECRET_FIELD_NAMES:
        return "<redacted>"
    if name in WATERMARK_CONTAINER_FIELD_NAMES:
        return redact_watermark_secrets(value, in_watermark_config=name == "watermark")
    return value


# TODO unify this w/ `_transform_data_for_logging` if we find performance enough
def _dataclass_to_string_truncated(
    data: Any, max_length: int = 2048, skip_names: Optional[Set[str]] = None
) -> str:
    if skip_names is None:
        skip_names = set()
    if isinstance(data, str):
        if len(data) > max_length:
            half_length = max_length // 2
            return f"{repr(data[:half_length])} ... {repr(data[-half_length:])}"
        else:
            return f"{repr(data)}"
    elif isinstance(data, (list, tuple)):
        if len(data) > max_length:
            half_length = max_length // 2
            return (
                str(_maybe_redact_watermark_secrets(data[:half_length]))
                + " ... "
                + str(_maybe_redact_watermark_secrets(data[-half_length:]))
            )
        else:
            return str(_maybe_redact_watermark_secrets(data))
    elif isinstance(data, dict):
        parts = []
        for k, v in data.items():
            if k in skip_names:
                continue
            rendered = _dataclass_to_string_truncated(_redact_field(k, v), max_length)
            parts.append(f"'{k}': {rendered}")
        return "{" + ", ".join(parts) + "}"
    elif dataclasses.is_dataclass(data):
        parts = []
        for f in dataclasses.fields(data):
            if f.name in skip_names:
                continue
            value = _redact_field(f.name, getattr(data, f.name))
            parts.append(
                f"{f.name}={_dataclass_to_string_truncated(value, max_length)}"
            )
        return f"{data.__class__.__name__}(" + ", ".join(parts) + ")"
    else:
        return str(_maybe_redact_watermark_secrets(data))


def _transform_data_for_logging(
    data: Any, max_length: int = 2048, skip_names: Optional[Set[str]] = None
) -> Any:
    if skip_names is None:
        skip_names = set()
    if isinstance(data, str):
        if len(data) > max_length:
            half_length = max_length // 2
            return data[:half_length] + "..." + data[-half_length:]
        return data
    elif isinstance(data, (list, tuple)):
        if len(data) > max_length:
            half_length = max_length // 2
            return (
                [_transform_data_for_logging(v, max_length) for v in data[:half_length]]
                + ["..."]
                + [
                    _transform_data_for_logging(v, max_length)
                    for v in data[-half_length:]
                ]
            )
        return [_transform_data_for_logging(v, max_length) for v in data]
    elif isinstance(data, dict):
        return {
            k: _transform_data_for_logging(_redact_field(k, v), max_length)
            for k, v in data.items()
            if k not in skip_names
        }
    elif dataclasses.is_dataclass(data):
        return {
            f.name: _transform_data_for_logging(
                _redact_field(f.name, getattr(data, f.name)), max_length
            )
            for f in dataclasses.fields(data)
            if f.name not in skip_names
        }
    elif isinstance(data, (int, float, bool, type(None))):
        return data
    else:
        return str(_maybe_redact_watermark_secrets(data))
