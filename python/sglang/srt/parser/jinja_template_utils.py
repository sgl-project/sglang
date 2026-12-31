"""Template utilities for Jinja template processing.

This module provides utilities for analyzing and processing Jinja chat templates,
including content format detection and message processing.
"""

import logging
from typing import Optional

import jinja2
import jinja2.meta
import transformers.utils.chat_template_utils as hf_chat_utils

from sglang.srt.multimodal.media_io import GLM_MEDIA_CONFIG_KEYS, ImageData, VideoData

logger = logging.getLogger(__name__)

MEDIA_URL_PART_TYPES = ("image_url", "input_image", "video_url", "audio_url")

# ============================================================================
# JINJA TEMPLATE CONTENT FORMAT DETECTION
# ============================================================================
#
# This adapts vLLM's approach for detecting chat template content format:
# https://github.com/vllm-project/vllm/blob/02f0c7b220422792f5e53de2a7d51d2d3ff2df28/vllm/entrypoints/chat_utils.py#L296-L313
# - Analyzes Jinja template AST to detect content iteration patterns
# - 'openai' format: templates with {%- for content in message['content'] -%} loops
# - 'string' format: templates that expect simple string content
# - Processes content accordingly to match template expectations


def _is_var_access(node: jinja2.nodes.Node, varname: str) -> bool:
    """Check if node is a variable access like {{ varname }}"""
    if isinstance(node, jinja2.nodes.Name):
        return node.ctx == "load" and node.name == varname
    return False


def _is_attr_access(node: jinja2.nodes.Node, varname: str, key: str) -> bool:
    """Check if node is an attribute access like {{ varname['key'] }} or {{ varname.key }}"""
    if isinstance(node, jinja2.nodes.Getitem):
        return (
            _is_var_access(node.node, varname)
            and isinstance(node.arg, jinja2.nodes.Const)
            and node.arg.value == key
        )

    if isinstance(node, jinja2.nodes.Getattr):
        return _is_var_access(node.node, varname) and node.attr == key

    return False


def _is_var_or_elems_access(
    node: jinja2.nodes.Node,
    varname: str,
    key: str = None,
) -> bool:
    """Check if node accesses varname or varname[key] with filters/tests"""
    if isinstance(node, jinja2.nodes.Filter):
        return node.node is not None and _is_var_or_elems_access(
            node.node, varname, key
        )
    if isinstance(node, jinja2.nodes.Test):
        return _is_var_or_elems_access(node.node, varname, key)

    if isinstance(node, jinja2.nodes.Getitem) and isinstance(
        node.arg, jinja2.nodes.Slice
    ):
        return _is_var_or_elems_access(node.node, varname, key)

    return _is_attr_access(node, varname, key) if key else _is_var_access(node, varname)


def _try_extract_ast(chat_template: str):
    """Try to parse the Jinja template into an AST"""
    try:
        jinja_compiled = hf_chat_utils._compile_jinja_template(chat_template)
        return jinja_compiled.environment.parse(chat_template)
    except Exception as e:
        logger.debug(f"Error when compiling Jinja template: {e}")
        return None


def detect_jinja_template_content_format(chat_template: str) -> str:
    """
    Detect whether a chat template expects 'string' or 'openai' content format.

    - 'string': content is a simple string (like DeepSeek templates)
    - 'openai': content is a list of structured dicts (like Llama4 templates)

    Detection logic:
    - If template has loops like {%- for content in message['content'] -%} → 'openai'
    - Otherwise → 'string'
    """
    # Shortcut for multimodal templates
    if any(
        keyword in chat_template for keyword in ["image", "audio", "video", "vision"]
    ):
        return "openai"

    jinja_ast = _try_extract_ast(chat_template)
    if jinja_ast is None:
        return "string"

    try:
        # Look for patterns like: {%- for content in message['content'] -%}
        for loop_ast in jinja_ast.find_all(jinja2.nodes.For):
            loop_iter = loop_ast.iter

            # Check if iterating over message['content'] or similar
            if _is_var_or_elems_access(loop_iter, "message", "content"):
                return "openai"  # Found content iteration → openai format

            # Also check for patterns like: {%- for item in msg.content -%} or {%- for item in m.content -%}
            if _is_var_or_elems_access(
                loop_iter, "msg", "content"
            ) or _is_var_or_elems_access(loop_iter, "m", "content"):
                return "openai"  # Found content iteration → openai format (glm4v)

        return "string"  # No content loops found → string format
    except Exception as e:
        logger.debug(f"Error when parsing AST of Jinja template: {e}")
        return "string"


def jinja_template_may_reorder_tool_results(chat_template: str) -> bool:
    """Detect templates that associate tool results with tool_calls by tool_call_id.

    Such templates may emit media placeholders in tool_calls order rather than
    request message order. Templates that sort/group by the tool_call_id string
    value are intentionally excluded: their order cannot be reproduced from
    message order alone.

    This is an over-approximation: templates that merely print or validate
    tool_call_id while rendering in message order (e.g. Mistral) also match.
    That is safe because canonicalization keeps extraction and rendering
    consistent for those templates too; it only reorders prompts the client
    had already sent out of tool_calls order.
    """
    if not isinstance(chat_template, str):
        return False

    jinja_ast = _try_extract_ast(chat_template)
    if jinja_ast is None:
        return False

    def is_tool_call_id(node: jinja2.nodes.Node) -> bool:
        return isinstance(node, jinja2.nodes.Const) and node.value == "tool_call_id"

    if any(
        node.attr == "tool_call_id" for node in jinja_ast.find_all(jinja2.nodes.Getattr)
    ):
        return True

    if any(
        is_tool_call_id(node.arg) for node in jinja_ast.find_all(jinja2.nodes.Getitem)
    ):
        return True

    for call in jinja_ast.find_all(jinja2.nodes.Call):
        if (
            isinstance(call.node, jinja2.nodes.Getattr)
            and call.node.attr == "get"
            and call.args
            and is_tool_call_id(call.args[0])
        ):
            return True

    attribute_filters = {"map", "rejectattr", "selectattr"}
    for filter_node in jinja_ast.find_all(jinja2.nodes.Filter):
        if filter_node.name not in attribute_filters:
            continue
        if filter_node.args and is_tool_call_id(filter_node.args[0]):
            return True
        if any(
            keyword.key == "attribute" and is_tool_call_id(keyword.value)
            for keyword in filter_node.kwargs
        ):
            return True

    return False


def _append_image_data(chunk: dict, image_data: list, modalities: list) -> None:
    image_obj = chunk.get("image_url") or {}
    if isinstance(image_obj, str):
        image_obj = {"url": image_obj, "detail": chunk.get("detail")}
    mdp = image_obj.get("max_dynamic_patch", None)
    image_data.append(
        ImageData(
            url=image_obj["url"],
            detail=image_obj.get("detail") or "auto",
            max_dynamic_patch=mdp,
            content_hash=image_obj.get("content_hash"),
            max_long_side_pixel=image_obj.get("max_long_side_pixel"),
        )
    )
    if chunk.get("modalities"):
        modalities.append(chunk.get("modalities"))


def _append_video_data(chunk: dict, video_data: list, modalities: list) -> None:
    video_obj = chunk.get("video_url") or {}
    if isinstance(video_obj, str):
        video_obj = {"url": video_obj}
    mdp = video_obj.get("max_dynamic_patch", None)
    preprocess_kwargs = {
        key: video_obj[key]
        for key in GLM_MEDIA_CONFIG_KEYS
        if video_obj.get(key) is not None
    }
    if mdp is not None:
        preprocess_kwargs["max_dynamic_patch"] = mdp
    max_long_side_pixel = video_obj.get("max_long_side_pixel")
    if not preprocess_kwargs and max_long_side_pixel is None:
        video_data.append(video_obj["url"])
    else:
        # VideoData survives load_video on every processor; a
        # plain dict only the GLM consumer understands.
        video_data.append(
            VideoData(
                url=video_obj["url"],
                preprocess_kwargs=preprocess_kwargs or None,
                max_long_side_pixel=max_long_side_pixel,
            )
        )
    if chunk.get("modalities"):
        modalities.append(chunk.get("modalities"))


def _flatten_content_with_media_placeholders(
    content: list,
    media_placeholders: dict[str, str],
    image_data: list,
    video_data: list,
    audio_data: list,
    modalities: list,
) -> str:
    parts = []
    previous_is_text = False
    for chunk in content:
        if not isinstance(chunk, dict):
            continue
        chunk_type = chunk.get("type")
        if chunk_type in ("text", "input_text"):
            if previous_is_text:
                parts.append(" ")
            parts.append(chunk["text"])
            previous_is_text = True
            continue
        if chunk_type in ("image_url", "input_image"):
            _append_image_data(chunk, image_data, modalities)
            modality = "image"
        elif chunk_type == "video_url":
            _append_video_data(chunk, video_data, modalities)
            modality = "video"
        elif chunk_type == "audio_url":
            audio_data.append(chunk["audio_url"]["url"])
            modality = "audio"
        else:
            continue
        parts.append(media_placeholders.get(modality, ""))
        previous_is_text = False
    return "".join(parts)


def jinja_template_reads_variable(chat_template: str, name: str) -> bool:
    """Whether the template reads the top-level render variable ``name``."""
    if not isinstance(chat_template, str):
        return False
    jinja_ast = _try_extract_ast(chat_template)
    return jinja_ast is not None and name in jinja2.meta.find_undeclared_variables(
        jinja_ast
    )


def jinja_template_reads_reasoning_content(chat_template: str) -> bool:
    if not isinstance(chat_template, str):
        return False

    jinja_ast = _try_extract_ast(chat_template)
    if jinja_ast is None:
        return False

    def is_reasoning_content(node: jinja2.nodes.Node) -> bool:
        return (
            isinstance(node, jinja2.nodes.Const) and node.value == "reasoning_content"
        )

    return (
        any(
            node.attr == "reasoning_content"
            for node in jinja_ast.find_all(jinja2.nodes.Getattr)
        )
        or any(
            is_reasoning_content(node.arg)
            for node in jinja_ast.find_all(jinja2.nodes.Getitem)
        )
        or any(
            isinstance(call.node, jinja2.nodes.Getattr)
            and call.node.attr == "get"
            and call.args
            and is_reasoning_content(call.args[0])
            for call in jinja_ast.find_all(jinja2.nodes.Call)
        )
    )


def fold_thinking_parts(message: dict) -> dict:
    """``message`` with the thinking parts of an assistant's content moved to
    ``reasoning_content``, where prompt renderers read prior-turn reasoning. A
    ``reasoning_content`` already set, even to "", wins over the parts."""
    content = message.get("content")
    if message.get("role") != "assistant" or not isinstance(content, list):
        return message
    thinking = []
    rest = []
    for part in content:
        if isinstance(part, dict) and part.get("type") in ("thinking", "reasoning"):
            text = part.get("thinking")
            thinking.append(text if text is not None else part["text"])
        else:
            rest.append(part)
    if not thinking:
        return message
    folded = {**message, "content": rest}
    if message.get("reasoning_content") is None:
        folded["reasoning_content"] = "".join(thinking)
    return folded


def process_content_for_template_format(
    msg_dict: dict,
    content_format: str,
    image_data: list,
    video_data: list,
    audio_data: list,
    modalities: list,
    use_dpsk_v32_encoding: bool = False,
    media_placeholders: Optional[dict[str, str]] = None,
    audio_placeholder: str | None = None,
) -> dict:
    """
    Process message content based on detected template format.

    Args:
        msg_dict: Message dictionary with content
        content_format: 'string' or 'openai' (detected via AST analysis)
        image_data: List to append extracted image URLs
        video_data: List to append extracted video URLs
        audio_data: List to append extracted audio URLs
        modalities: List to append modalities
        use_dpsk_v32_encoding: If True, extract multimodal data and convert content to string (for DeepSeek-V3.2 encoding)
        media_placeholders: For 'string' format, modality -> placeholder text. When set,
            media parts are kept and replaced by their placeholder in content order.

    Returns:
        Processed message dictionary
    """
    if not isinstance(msg_dict.get("content"), list):
        # Already a string or None, no processing needed
        return {k: v for k, v in msg_dict.items() if v is not None}

    msg_dict = fold_thinking_parts(msg_dict)

    if content_format == "openai" or use_dpsk_v32_encoding:
        # OpenAI format: preserve structured content list, normalize types
        # V32 encoding: extract multimodal data but convert content to string
        processed_content_parts = []
        text_parts = []
        for chunk in msg_dict["content"]:
            if isinstance(chunk, dict):
                chunk_type = chunk.get("type")

                if chunk_type in ("image_url", "input_image"):
                    _append_image_data(chunk, image_data, modalities)
                    # Normalize to simple 'image' type for template compatibility
                    processed_content_parts.append({"type": "image"})
                elif chunk_type in ("video_url", "video_audio_url"):
                    video_obj = chunk.get("video_url") or {}
                    if isinstance(video_obj, str):
                        video_obj = {"url": video_obj}
                    paired_audio = chunk.get("audio_url")
                    if isinstance(paired_audio, dict):
                        paired_audio = paired_audio.get("url")
                    if not video_obj.get("url"):
                        if chunk_type != "video_audio_url" or not paired_audio:
                            raise ValueError("Video part requires a video URL")
                        audio_data.append(paired_audio)
                        processed_content_parts.append(
                            {"type": "text", "text": audio_placeholder}
                            if audio_placeholder is not None
                            else {"type": "audio"}
                        )
                        continue
                    if audio_placeholder is None:
                        if paired_audio:
                            raise ValueError(
                                "Paired audio in video_audio_url is only supported for WeMM models"
                            )
                        _append_video_data(chunk, video_data, modalities)
                    else:
                        video_options = {
                            key: video_obj[key]
                            for key in (
                                "max_dynamic_patch",
                                "min_dynamic_patch",
                                "fps",
                                "num_frames",
                                "nframes",
                                "min_frames",
                                "max_frames",
                                "total_pixels",
                                "min_pixels",
                                "max_pixels",
                                "use_audio",
                                "audio",
                            )
                            if video_obj.get(key) is not None
                        }
                        if paired_audio:
                            # Same-part audio rides the video modality, preserving
                            # the interleaved WeMM video/audio token layout.
                            video_options["audio"] = paired_audio
                        if chunk.get("uuid") is not None:
                            video_options["uuid"] = str(chunk["uuid"])
                        video_data.append(
                            {"url": video_obj["url"], **video_options}
                            if video_options
                            else video_obj["url"]
                        )
                        if chunk.get("modalities"):
                            modalities.append(chunk.get("modalities"))
                    # Normalize to simple 'video' type for template compatibility
                    processed_content_parts.append({"type": "video"})
                elif chunk_type == "audio_url":
                    audio_options = chunk["audio_url"]
                    options = {}
                    if audio_placeholder is not None:
                        value = chunk.get("timestamp_interval_sec")
                        if value is None:
                            value = audio_options.get("timestamp_interval_sec")
                        if value is not None:
                            options["timestamp_interval_sec"] = value
                    audio_data.append(
                        {"url": audio_options["url"], **options}
                        if options
                        else audio_options["url"]
                    )
                    # Normalize to simple 'audio' type
                    processed_content_parts.append(
                        {"type": "text", "text": audio_placeholder}
                        if audio_placeholder is not None
                        else {"type": "audio"}
                    )
                elif chunk_type in ("text", "input_text"):
                    # For v32 encoding, collect text parts separately
                    if use_dpsk_v32_encoding:
                        text_parts.append(chunk["text"])
                    else:
                        # Keep text content as-is for openai format
                        processed_content_parts.append(
                            {"type": "text", "text": chunk["text"]}
                        )
                elif chunk_type == "tool_reference":
                    # Preserve this extension because GLM templates resolve referenced tool schemas by function name.
                    processed_content_parts.append(chunk)

        new_msg = {
            k: v for k, v in msg_dict.items() if v is not None and k != "content"
        }
        if use_dpsk_v32_encoding:
            new_msg["content"] = " ".join(text_parts) if text_parts else ""
        else:
            new_msg["content"] = processed_content_parts
        return new_msg

    elif content_format == "string" and media_placeholders is not None:
        new_msg = {k: v for k, v in msg_dict.items() if v is not None}
        new_msg["content"] = _flatten_content_with_media_placeholders(
            msg_dict["content"],
            media_placeholders,
            image_data,
            video_data,
            audio_data,
            modalities,
        )
        return new_msg

    elif content_format == "string":
        # String format: flatten to text only (for templates like DeepSeek)
        text_parts = []
        for chunk in msg_dict["content"]:
            if isinstance(chunk, dict) and chunk.get("type") in ("text", "input_text"):
                text_parts.append(chunk["text"])
            # Note: For string format, we ignore images/audio since the template
            # doesn't expect structured content - multimodal placeholders would
            # need to be inserted differently

        new_msg = msg_dict.copy()
        new_msg["content"] = " ".join(text_parts) if text_parts else ""
        new_msg = {k: v for k, v in new_msg.items() if v is not None}
        return new_msg

    else:
        raise ValueError(f"Invalid content format: {content_format}")
