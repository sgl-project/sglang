"""What a scheduler loads before it needs its GPU: model config, tokenizer and
processor, grammar backend. A scheduler that stops for a process checkpoint
(sglang._checkpoint_stop) loads them before its stop point."""

import logging
from typing import Any, Optional

import msgspec

from sglang._checkpoint_stop import stop_at_checkpoint, stops_at_checkpoint
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.constrained.grammar_manager import create_scheduler_grammar_backend
from sglang.srt.hf_transformers import (
    get_processor,
    get_tokenizer,
    get_tokenizer_from_processor,
)
from sglang.srt.managers.multimodal_processor import get_mm_processor, import_processors
from sglang.srt.multimodal.token_space_mm_process.registry import (
    register_token_space_models,
)
from sglang.srt.parser.reasoning_parser import (
    BaseReasoningFormatDetector,
    ReasoningParser,
)
from sglang.srt.parser.response_template import ResponseTemplateReasoningDetector
from sglang.srt.runtime_context import get_disagg, get_mm, get_model, get_serving
from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


class SchedulerTokenizer(msgspec.Struct, frozen=True):
    tokenizer: Any
    processor: Any
    # For the M-RoPE fallback computation.
    mm_processor: Any


class SchedulerPreload(msgspec.Struct, frozen=True):
    model_config: ModelConfig
    tokenizer: SchedulerTokenizer
    grammar_backend: Any
    # len() of the tokenizer the grammar backend was built for; None if unknown.
    grammar_tokenizer_len: Optional[int]


def preload_and_stop_for_checkpoint(
    server_args: ServerArgs,
) -> Optional[SchedulerPreload]:
    """No-op unless this scheduler stops for a checkpoint: then it loads what needs
    no GPU, stops, and returns it for the Scheduler built after the restore."""
    if not stops_at_checkpoint():
        return None
    model_config = ModelConfig.from_server_args(server_args)
    tokenizer = load_scheduler_tokenizer(
        server_args=server_args,
        model_config=model_config,
        skip_tokenizer_init=get_serving().skip_tokenizer_init,
    )
    if get_serving().reasoning_parser and tokenizer.tokenizer:
        apply_reasoning_token_ids(
            model_config=model_config, tokenizer=tokenizer.tokenizer
        )
    preload = SchedulerPreload(
        model_config=model_config,
        tokenizer=tokenizer,
        grammar_backend=(
            None
            if get_serving().skip_tokenizer_init
            else create_scheduler_grammar_backend(
                server_args=server_args,
                tokenizer=tokenizer.tokenizer,
                model_config=model_config,
            )
        ),
        grammar_tokenizer_len=_tokenizer_len(tokenizer.tokenizer),
    )
    stop_at_checkpoint()
    return preload


def scheduler_model_config(
    preloaded: Optional[SchedulerPreload], *, server_args: ServerArgs
) -> ModelConfig:
    if preloaded is not None:
        return preloaded.model_config
    return ModelConfig.from_server_args(server_args)


def scheduler_tokenizer(
    preloaded: Optional[SchedulerPreload],
    *,
    server_args: ServerArgs,
    model_config: ModelConfig,
    skip_tokenizer_init: bool,
) -> SchedulerTokenizer:
    # The preload applied the reasoning token ids to the model config it hands over.
    if preloaded is not None:
        return preloaded.tokenizer
    loaded = load_scheduler_tokenizer(
        server_args=server_args,
        model_config=model_config,
        skip_tokenizer_init=skip_tokenizer_init,
    )
    if get_serving().reasoning_parser and loaded.tokenizer:
        apply_reasoning_token_ids(model_config=model_config, tokenizer=loaded.tokenizer)
    return loaded


def prebuilt_grammar_backend(
    preloaded: Optional[SchedulerPreload], *, tokenizer
) -> Any:
    """The preloaded grammar backend, unless the tokenizer changed since (a worker
    adds a missing DFLASH mask token to it); None builds it anew."""
    if preloaded is None or preloaded.grammar_tokenizer_len is None:
        return None
    if preloaded.grammar_tokenizer_len != _tokenizer_len(tokenizer):
        return None
    return preloaded.grammar_backend


def load_scheduler_tokenizer(
    *, server_args: ServerArgs, model_config: ModelConfig, skip_tokenizer_init: bool
) -> SchedulerTokenizer:
    if skip_tokenizer_init:
        return SchedulerTokenizer(tokenizer=None, processor=None, mm_processor=None)
    if not model_config.is_multimodal:
        tokenizer = get_tokenizer(
            get_serving().tokenizer_path,
            tokenizer_mode=get_serving().tokenizer_mode,
            trust_remote_code=get_model().trust_remote_code,
            revision=get_model().revision,
            tokenizer_backend=get_serving().tokenizer_backend,
        )
        return SchedulerTokenizer(
            tokenizer=tokenizer, processor=None, mm_processor=None
        )
    processor = get_processor(
        get_serving().tokenizer_path,
        tokenizer_mode=get_serving().tokenizer_mode,
        trust_remote_code=get_model().trust_remote_code,
        revision=get_model().revision,
        image_processor_backend=get_mm().image_processor_backend,
        tokenizer_backend=get_serving().tokenizer_backend,
        model_name=get_model().model_path,
    )
    return SchedulerTokenizer(
        tokenizer=get_tokenizer_from_processor(processor),
        processor=processor,
        mm_processor=_load_mm_processor(
            server_args=server_args, model_config=model_config, processor=processor
        ),
    )


def _load_mm_processor(
    *, server_args: ServerArgs, model_config: ModelConfig, processor
):
    if processor is None or get_disagg().language_model_only:
        return None
    try:
        import_processors("sglang.srt.multimodal.processors")
        register_token_space_models()
        return get_mm_processor(
            model_config.hf_config,
            server_args,
            processor,
            "default",
            skip_mm_pool=True,
        )
    except Exception:
        logger.warning(
            "Failed to load multimodal processor in scheduler; "
            "M-RoPE fallback will not be available."
        )
        return None


def apply_reasoning_token_ids(*, model_config: ModelConfig, tokenizer) -> None:
    reasoning_parser = ReasoningParser(
        model_type=get_serving().reasoning_parser,
        stream_reasoning=False,
        tokenizer=tokenizer,
    )
    think_end_ids = reasoning_parser.detector.get_think_end_token_ids(tokenizer)
    if think_end_ids:
        detector = reasoning_parser.detector
        model_config.think_end_ids = think_end_ids
        model_config.think_end_lookahead_id = detector.get_think_end_lookahead_id(
            tokenizer
        )
        model_config.self_opened_think_start_ids = (
            detector.get_self_opened_think_start_token_ids(tokenizer)
        )
        optional_start_ids = (
            [optional_id]
            if isinstance(detector, BaseReasoningFormatDetector)
            and (optional_id := detector.get_optional_think_start_token_id(tokenizer))
            is not None
            else (
                detector.get_think_start_token_ids(tokenizer)
                if isinstance(detector, ResponseTemplateReasoningDetector)
                else None
            )
        )
        model_config.think_start_ids = (
            model_config.self_opened_think_start_ids or optional_start_ids
        )
        implicit_end_tokens = (
            detector.get_think_implicit_end_tokens()
            if isinstance(detector, BaseReasoningFormatDetector)
            else (
                ((detector.tool_start_token, False),)
                if detector.tool_start_token
                else ()
            )
        )
        lookahead_id = model_config.think_end_lookahead_id
        seen_implicit: set[tuple[int, ...]] = set()
        implicit_end_sequences: list[tuple[list[int], bool]] = []
        for marker, skip_in_stop in implicit_end_tokens:
            encoded = tokenizer.encode(marker, add_special_tokens=False)
            if not encoded or (lookahead_id is not None and encoded == [lookahead_id]):
                continue
            key = tuple(encoded)
            if key not in seen_implicit:
                seen_implicit.add(key)
                implicit_end_sequences.append((encoded, skip_in_stop))
        if implicit_end_sequences:
            model_config.think_implicit_end_ids = implicit_end_sequences
    else:
        logger.warning(
            "Reasoning parser think_end_token %r (tool_start_token %r) has "
            "no usable token ids; grammar-gated reasoning is disabled.",
            reasoning_parser.detector.think_end_token,
            reasoning_parser.detector.tool_start_token,
        )

    selectable_tokens = getattr(
        reasoning_parser.detector,
        "request_selectable_think_end_tokens",
        (),
    )
    if selectable_tokens:
        selectable_sequences = []
        for end_token in selectable_tokens:
            token_ids = tokenizer.encode(end_token, add_special_tokens=False)
            if not token_ids:
                raise ValueError(
                    f"Request-selectable reasoning terminator {end_token!r} "
                    "could not be encoded"
                )
            selectable_sequences.append(token_ids)
        model_config.request_selectable_think_end_id_sequences = [
            list(sequence)
            for sequence in dict.fromkeys(
                tuple(sequence) for sequence in selectable_sequences
            )
        ]


def _tokenizer_len(tokenizer) -> Optional[int]:
    if tokenizer is None:
        return None
    try:
        return len(tokenizer)
    except TypeError:
        return None
