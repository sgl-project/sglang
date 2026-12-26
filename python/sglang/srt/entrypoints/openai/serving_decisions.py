from __future__ import annotations

import asyncio
import json
import logging
import math
import string
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Set, Tuple

import msgspec
from fastapi import Request
from transformers import PreTrainedTokenizerBase

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionMessageContentImageURL,
    DecisionAnswer,
    DecisionChoiceQuestion,
    DecisionQuestion,
    DecisionRequest,
    DecisionResponse,
    DecisionScoreQuestion,
    DecisionText,
    UsageInfo,
    is_blank_decision_text,
)
from sglang.srt.entrypoints.openai.serving_base import (
    OpenAIServingBase,
    request_chat_template_error,
)
from sglang.srt.entrypoints.openai.serving_chat import (
    _CHAT_TEMPLATE_CLIENT_ERRORS,
    _QWEN4_REASONING_EFFORTS,
)
from sglang.srt.entrypoints.systemone.nemotron_decision import create_decision_encoder
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.parser.jinja_template_utils import process_content_for_template_format
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils.json_response import ORJSONResponse

if TYPE_CHECKING:
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens

logger = logging.getLogger(__name__)

EncodedQuestion = Tuple[List[int], List[int], List[ImageData]]

# Version of the server-owned prompt wording and answer labels.
# Any change to a rendering /v1/decisions can produce needs a new version.
PROMPT_FORMAT_VERSION = 1

# Parser defaults that name the chat template kwarg toggling reasoning.
_PARSER_TOGGLE_MODES = (
    "thinking",
    "enable_thinking",
    "explicit_thinking",
    "explicit_enable_thinking",
)
# Answer text of a finished reply, rendered only to see what precedes an answer.
_REPLY_SENTINEL = "DECISION_ANSWER"
_UNSET = object()


class QuestionView(msgspec.Struct, frozen=True):
    """A question as the renderer and scorer see it, shared by the decision routes."""

    # choice, score, or yes_no
    kind: str
    # None or blank when the question has no text of its own
    question: Any
    # Option names, level indices, or yes and no, in candidate order
    names: List[str]
    # Option descriptions, levels, or the yes and no descriptions
    details: List[Any]


class OpenAIServingDecisions(OpenAIServingBase):
    """Handler for /v1/decisions requests, answered by candidate scoring without generation"""

    # Named in setup refusals, so each decision route reports itself.
    route = "/v1/decisions"

    def __init__(self, chat_serving: OpenAIServingChat, question_encoder: Any = _UNSET):
        super().__init__(chat_serving.tokenizer_manager)
        # Render the way the chat route does, and refuse where it renders differently.
        self.template_manager = chat_serving.template_manager
        self.default_chat_template_kwargs = chat_serving.default_chat_template_kwargs
        self.chat_encoding_spec = chat_serving.chat_encoding_spec
        self.prompt_text_is_lossy = chat_serving._prompt_text_round_trip_is_lossy
        self.decision_config = self.tokenizer_manager.model_config.decision_config
        self.joint_head_config = self.tokenizer_manager.model_config.joint_head_config
        self.pointer_head = self.tokenizer_manager.model_config.pointer_head
        tokenizer = self.tokenizer_manager.tokenizer
        self.question_encoder = (
            create_decision_encoder(
                self.tokenizer_manager.model_config,
                tokenizer,
                self.tokenizer_manager.max_req_input_len,
            )
            if question_encoder is _UNSET
            else question_encoder
        )
        self.prompt_format_version = (
            PROMPT_FORMAT_VERSION
            if self.question_encoder is None
            else self.question_encoder.prompt_format_version
        )
        # Other tokenizers skip the shortcut in _encode_labels and check the full prompt.
        self.added_tokens = (
            {i: token for token, i in tokenizer.get_added_vocab().items()}
            if isinstance(tokenizer, PreTrainedTokenizerBase)
            else {}
        )
        # The configured reasoning parser, or the one the chat template suggests,
        # tells where reasoning blocks start and end and whether answers open one.
        parser = (
            chat_serving.reasoning_parser
            or self.template_manager.suggested_reasoning_parser
        )
        self.reasoning_markers = None
        self.answers_open_reasoning = False
        # The kwarg that turns reasoning on and off: the template's, else, when
        # detection finds no config, the one the configured or suggested parser names.
        config = self.template_manager.reasoning_config
        self.reasoning_toggle = config.toggle_param if config is not None else None
        if parser is not None:
            try:
                detector = ReasoningParser(
                    model_type=parser, tokenizer=tokenizer
                ).detector
            except ValueError as e:
                logger.warning(
                    "No reasoning block check for %s with parser '%s': %s",
                    self.route,
                    parser,
                    e,
                )
            else:
                mode = detector.reasoning_default
                if config is None and mode in _PARSER_TOGGLE_MODES:
                    self.reasoning_toggle = mode.removeprefix("explicit_")
                if detector.think_start_token and detector.think_end_token:
                    self.reasoning_markers = (
                        detector.think_start_token,
                        detector.think_end_token,
                    )
                    self.answers_open_reasoning = detector.reasoning_default == "always"
        # Native Qwen4 text decisions: prompt ids come straight from the encoder,
        # never from rendered text re-encoded. A tokenizer that fails any
        # precondition leaves this False and keeps the lossy-text refusal.
        self.native_qwen4_ids = False
        self.native_qwen4_think_ids: Optional[Tuple[int, int]] = None
        self.native_qwen4_control_ids: Set[int] = set()
        self._init_native_qwen4(chat_serving)

    def _init_native_qwen4(self, chat_serving: OpenAIServingChat) -> None:
        """Enable the native Qwen4 path only when every precondition holds."""
        tokenizer = self.tokenizer_manager.tokenizer
        if not chat_serving.is_qwen4_tokenizer:
            return
        if tokenizer is None or not callable(
            getattr(tokenizer, "tokenize_segment", None)
        ):
            return
        if not callable(getattr(tokenizer, "apply_chat_template", None)):
            return
        if (
            self.chat_encoding_spec is not None
            or self.template_manager.chat_template_name is not None
            or self.question_encoder is not None
            or self.decision_config is not None
            or self.joint_head_config is not None
            or self.pointer_head is not None
            or self.reasoning_markers is None
        ):
            return
        # Control ids come from the tokenizer itself, not self.added_tokens,
        # which is only filled for transformers tokenizers.
        get_added_vocab = getattr(tokenizer, "get_added_vocab", None)
        control_ids = (
            set(get_added_vocab().values()) if callable(get_added_vocab) else set()
        )
        # The empty reasoning pair must be two distinct control tokens.
        ids = tuple(
            tokenizer.convert_tokens_to_ids(marker) for marker in self.reasoning_markers
        )
        if (
            len(ids) != 2
            or not all(isinstance(i, int) for i in ids)
            or ids[0] == ids[1]
            or any(i not in control_ids for i in ids)
        ):
            return
        self.native_qwen4_ids = True
        self.native_qwen4_think_ids = ids
        self.native_qwen4_control_ids = control_ids

    def _request_id_prefix(self) -> str:
        return "decision-"

    def _validate_request(self, request: DecisionRequest) -> Optional[str]:
        error = self._validate_read_kwargs(request.read_kwargs)
        if error is not None:
            return error
        error = self._validate_server(request.model) or self._validate_images(
            request.images
        )
        if error is not None:
            return error
        if self.decision_config is not None:
            return (
                f"{self.route} does not serve decision checkpoints, use /v1/systemone, "
                "which renders the prompt and answer codes they were trained with"
            )
        if request.images and request.return_prompt_token_ids:
            return (
                "return_prompt_token_ids cannot replay image inputs through /v1/score"
            )
        # Token IDs alone cannot replay the packed attention mask.
        if (
            self.question_encoder is not None
            and request.return_prompt_token_ids
            and self.question_encoder.resolve_attention_layout(request.read_kwargs)
            == "state_sees_no_questions"
        ):
            return "return_prompt_token_ids cannot replay shared attention through /v1/score"
        version = request.prompt_format_version
        if version is not None and version != self.prompt_format_version:
            return (
                f"prompt_format_version {version} is not served, this server "
                f"uses version {self.prompt_format_version}"
            )
        return self._validate_reasoning(request.chat_template_kwargs)

    def _validate_read_kwargs(self, read_kwargs) -> Optional[str]:
        if self.question_encoder is None:
            return "This model does not support read_kwargs" if read_kwargs else None
        try:
            self.question_encoder.resolve_attention_layout(read_kwargs)
        except ValueError as e:
            return str(e)
        return None

    def _validate_server(self, model: str) -> Optional[str]:
        """Refuse servers this route cannot render faithfully."""
        route = self.route
        if not self.tokenizer_manager.is_generation:
            return f"{route} requires a generation model"
        if self.tokenizer_manager.tokenizer is None:
            return f"{route} requires the server tokenizer"
        if self.chat_encoding_spec is not None:
            return (
                f"{route} requires a chat template, but this model's chat "
                f"route uses the {self.chat_encoding_spec!r} encoder"
            )
        # The native Qwen4 path never re-encodes rendered text, so the lossy-text
        # refusal does not apply to it. Every other lossy tokenizer is still refused.
        if self.prompt_text_is_lossy and not self.native_qwen4_ids:
            return (
                f"{route} places answer labels on the rendered chat text, "
                "which this tokenizer does not encode back to the same ids"
            )
        if self.template_manager.chat_template_name is not None:
            return (
                f"{route} renders the tokenizer's Jinja chat template, but "
                "this server uses the built-in chat template "
                f"{self.template_manager.chat_template_name!r}"
            )
        if get_exec().features.enable_mis:
            return f"{route} does not support --enable-mis"
        if get_exec().dllm.dllm_algorithm is not None:
            return (
                f"{route} does not support diffusion language models "
                "served with --dllm-algorithm"
            )
        _, adapter = self._parse_model_parameter(model)
        if adapter is not None and self.question_encoder is None:
            return (
                f"model names the LoRA adapter {adapter!r}, which {route} "
                "does not support"
            )
        return None

    def _validate_images(
        self, images: List[ChatCompletionMessageContentImageURL]
    ) -> Optional[str]:
        if not images:
            return None
        if self.native_qwen4_ids:
            # Text only: image placeholders would need the lossy decode+retokenize path.
            return (
                f"{self.route} does not support images with the native Qwen4 tokenizer"
            )
        if not self.tokenizer_manager.model_config.is_multimodal:
            return (
                f"{self.route} images require a model served with multimodal "
                "input, and some vision models need --enable-multimodal"
            )
        if self.template_manager.jinja_template_content_format != "openai":
            return f"{self.route} images require a chat template accepting image parts"
        if self.tokenizer_manager.allow_auto_truncate:
            return (
                f"{self.route} images require --allow-auto-truncate to be disabled "
                "to preserve the answer position after image processing"
            )
        return None

    def _validate_reasoning(
        self, chat_template_kwargs: Dict[str, Any]
    ) -> Optional[str]:
        """The answer position must follow the reasoning block, not sit inside it."""
        if self.native_qwen4_ids:
            return self._native_qwen4_kwargs_error(chat_template_kwargs)
        if self.question_encoder is not None:
            return None
        config = self.template_manager.reasoning_config
        if config is not None and config.always_on:
            return (
                f"{self.route} does not support chat templates that always "
                "reason before answering"
            )
        toggle = self.reasoning_toggle
        if toggle in chat_template_kwargs and chat_template_kwargs[toggle] is not False:
            return (
                f"chat_template_kwargs sets {toggle!r} to "
                f"{chat_template_kwargs[toggle]!r}, but decisions need it false or unset"
            )
        return None

    def _native_qwen4_kwargs_error(
        self, chat_template_kwargs: Dict[str, Any]
    ) -> Optional[str]:
        """Decisions run with thinking off. Chat-side defaults cannot turn it back on."""
        if "chat_template" in chat_template_kwargs:
            return (
                f"{self.route} does not accept a chat_template with the native "
                "Qwen4 tokenizer"
            )
        thinking = chat_template_kwargs.get("enable_thinking", False)
        if thinking is not False:
            return (
                f"chat_template_kwargs sets 'enable_thinking' to {thinking!r}, "
                "but decisions need it false or unset"
            )
        effort = chat_template_kwargs.get("reasoning_effort")
        if effort is not None and _QWEN4_REASONING_EFFORTS.get(str(effort)) != "off":
            return (
                f"chat_template_kwargs sets 'reasoning_effort' to {effort!r}, "
                "but decisions need thinking off"
            )
        return None

    def _chat_template_kwargs(self, request_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        if self.native_qwen4_ids:
            # Fixed, not merged: server defaults and request kwargs never reach the
            # native render, and _validate_reasoning has already refused anything else.
            return {"enable_thinking": False}
        # Every /v1/decisions and /v1/systemone render takes its kwargs from here.
        template_error = request_chat_template_error(
            request_kwargs, self.default_chat_template_kwargs
        )
        if template_error is not None:
            raise ValueError(template_error)
        if self.question_encoder is not None:
            return {**self.default_chat_template_kwargs, **request_kwargs}
        kwargs = {}
        if self.reasoning_toggle is not None:
            kwargs[self.reasoning_toggle] = False
        for key, value in self.default_chat_template_kwargs.items():
            kwargs.setdefault(key, value)
        kwargs.update(request_kwargs)
        return kwargs

    def _convert_to_internal_request(
        self,
        request: DecisionRequest,
        raw_request: Request = None,
    ) -> Tuple[Iterator[EncodedQuestion], DecisionRequest]:
        # Lazy, so the handler can let other requests run between questions.
        return self._encoded_questions(request), request

    def _encoded_questions(self, request: DecisionRequest) -> Iterator[EncodedQuestion]:
        """Prompt and label ids for each question, in request order."""
        if self.question_encoder is not None:
            yield from self.question_encoder.encode_decisions(
                request, self._chat_template_kwargs(request.chat_template_kwargs)
            )
            return
        text = render_text(request.input)
        chat_template_kwargs = self._chat_template_kwargs(request.chat_template_kwargs)
        for question in request.questions:
            view = _decision_view(question)
            labels = default_labels(view)
            try:
                encoded = self._encode_question(
                    content=render_question(text=text, view=view, labels=labels),
                    labels=labels,
                    chat_template_kwargs=chat_template_kwargs,
                    images=request.images,
                )
            except ValueError as e:
                raise ValueError(f"question {question.id!r}: {e}") from e
            yield encoded

    def _encode_question(
        self,
        content: str,
        labels: List[str],
        chat_template_kwargs: Dict[str, Any],
        images: List[ChatCompletionMessageContentImageURL],
        system: Optional[str] = None,
    ) -> EncodedQuestion:
        if self.native_qwen4_ids:
            # Fail closed: this branch is text only. _validate_images already refuses
            # images, and this guards any caller that reaches the encoder directly.
            if images:
                raise ValueError(
                    "images are not supported with the native Qwen4 tokenizer"
                )
            return self._encode_question_native_qwen4(content, labels, system)
        tokenizer = self.tokenizer_manager.tokenizer
        image_data = []
        message_content = content
        if images:
            message = process_content_for_template_format(
                {
                    "role": "user",
                    "content": [
                        *(
                            {"type": "image_url", "image_url": image.model_dump()}
                            for image in images
                        ),
                        {"type": "text", "text": content},
                    ],
                },
                self.template_manager.jinja_template_content_format,
                image_data,
                [],
                [],
                [],
            )
            message_content = message["content"]
        prompt = self._apply_chat_template(
            message_content, chat_template_kwargs, system
        )
        if images:
            # Image marker metadata is an optional native processor capability.
            tokens = getattr(self.tokenizer_manager.mm_processor, "mm_tokens", None)
            if tokens is None or tokens.image_token_regex is None:
                raise ValueError("images require a processor exposing image markers")
            if _has_media_marker(content, tokens, tokenizer):
                raise ValueError(
                    "the input and questions must not contain multimodal marker "
                    "text when images are attached"
                )
            if sum(1 for _ in tokens.image_token_regex.finditer(prompt)) != len(images):
                raise ValueError(
                    "the chat template must preserve one complete marker per image"
                )
        if self.reasoning_markers is not None:
            # Look only after the message, whose last line is fixed text.
            closing = content.rsplit("\n", 1)[-1]
            cut = prompt.rfind(closing)
            generation_prompt = prompt if cut < 0 else prompt[cut + len(closing) :]
            start, end = self.reasoning_markers
            opened = generation_prompt.rfind(start)
            closed = generation_prompt.rfind(end)
            if opened > closed:
                raise ValueError(
                    "the chat template leaves a reasoning block open at the "
                    "answer position, so this model is not supported with these "
                    "chat_template_kwargs"
                )
            if self.answers_open_reasoning and closed < 0:
                raise ValueError(
                    "the reasoning parser for this model expects answers to start "
                    "with a reasoning block, and the chat template does not close "
                    "one. Send chat_template_kwargs that turn thinking off, if the "
                    "template supports it"
                )
            # The template's own finished reply shows whether answers start with
            # a reasoning block that the generation prompt leaves out.
            reply = self._render_reply(closing, chat_template_kwargs)
            begin = reply.rfind(closing) if reply is not None else -1
            answer = reply.find(_REPLY_SENTINEL, begin) if begin >= 0 else -1
            if answer >= 0 and reply[begin:answer].count(start) > (
                generation_prompt.count(start)
            ):
                raise ValueError(
                    "the chat template starts every answer with a reasoning "
                    "block, so this model is not supported"
                )
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        # Refuse here because --allow-auto-truncate would cut off the answer position.
        max_req_input_len = self.tokenizer_manager.max_req_input_len
        if len(prompt_ids) > max_req_input_len:
            raise ValueError(
                f"the prompt has {len(prompt_ids)} tokens, which does not fit "
                f"the context length on this server (at most {max_req_input_len} "
                "prompt tokens)"
            )
        label_ids = _encode_labels(
            tokenizer=tokenizer,
            prompt=prompt,
            prompt_ids=prompt_ids,
            labels=labels,
            added_tokens=self.added_tokens,
        )
        return prompt_ids, label_ids, image_data

    def _encode_question_native_qwen4(
        self,
        content: str,
        labels: List[str],
        system: Optional[str] = None,
    ) -> EncodedQuestion:
        """Prompt and label ids from the native Qwen4 encoder, with no text round trip.

        The tokenizer encodes message text with special tokens disabled, so
        control-token text in the input stays inside the user turn. The rendered
        string is never re-encoded, which is what the lossy-text guard prevents.
        """
        tokenizer = self.tokenizer_manager.tokenizer
        messages = [] if system is None else [{"role": "system", "content": system}]
        messages.append({"role": "user", "content": content})
        try:
            prompt_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                **self._chat_template_kwargs({}),
            )
        except _CHAT_TEMPLATE_CLIENT_ERRORS as e:
            raise ValueError(f"the chat template failed: {e}") from e
        if hasattr(prompt_ids, "keys"):
            prompt_ids = prompt_ids["input_ids"]
        prompt_ids = list(prompt_ids)
        if not prompt_ids or not all(
            isinstance(i, int) and not isinstance(i, bool) for i in prompt_ids
        ):
            raise ValueError("the native Qwen4 encoder returned no usable prompt ids")
        # Check the answer position on ids: a decoded-string match would pass text
        # that encodes to different control ids.
        opening, closing = self.native_qwen4_think_ids
        if prompt_ids[-2:] != [opening, closing] or prompt_ids.count(
            opening
        ) != prompt_ids.count(closing):
            raise ValueError(
                "the native Qwen4 prompt does not end with an empty closed reasoning "
                "block at the answer position, so this model is not supported with "
                "these chat_template_kwargs"
            )
        # Refuse here because --allow-auto-truncate would cut off the answer position.
        max_req_input_len = self.tokenizer_manager.max_req_input_len
        if len(prompt_ids) > max_req_input_len:
            raise ValueError(
                f"the prompt has {len(prompt_ids)} tokens, which does not fit "
                f"the context length on this server (at most {max_req_input_len} "
                "prompt tokens)"
            )
        # Labels are data segments: ordinary text, never control tokens, one token each.
        label_ids: List[int] = []
        for label in labels:
            segment = tokenizer.tokenize_segment(label, allow_special=False)
            if (
                len(segment) != 1
                or segment[0] in label_ids
                or segment[0] in self.native_qwen4_control_ids
            ):
                raise ValueError(
                    f"the answer label {label!r} is not one distinct token after the "
                    "chat prompt for this tokenizer, so this model is not supported"
                )
            label_ids.append(segment[0])
        return prompt_ids, label_ids, []

    def _apply_chat_template(
        self,
        content: str | List[Dict[str, Any]],
        chat_template_kwargs: Dict[str, Any],
        system: Optional[str] = None,
    ) -> str:
        messages = [] if system is None else [{"role": "system", "content": system}]
        try:
            return self.tokenizer_manager.tokenizer.apply_chat_template(
                [*messages, {"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
                **chat_template_kwargs,
            )
        except _CHAT_TEMPLATE_CLIENT_ERRORS as e:
            raise ValueError(f"the chat template failed: {e}") from e

    def _render_reply(
        self, message: str, chat_template_kwargs: Dict[str, Any]
    ) -> Optional[str]:
        try:
            return self.tokenizer_manager.tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": _REPLY_SENTINEL},
                ],
                tokenize=False,
                **chat_template_kwargs,
            )
        except _CHAT_TEMPLATE_CLIENT_ERRORS:
            # The generation prompt checks above still apply.
            return None

    async def _score(
        self,
        adapted_request: Iterator[EncodedQuestion],
        raw_request: Request,
        temperature: float = 1.0,
        lora_path: Optional[str] = None,
        read_kwargs: Optional[Dict[str, Any]] = None,
    ):
        prompts, label_token_ids, image_data = await _encode_all(adapted_request)
        if self.question_encoder is None:
            result = await self.tokenizer_manager.score_prompts(
                prompts=prompts,
                label_token_ids=label_token_ids,
                apply_softmax=True,
                request=raw_request,
                temperature=temperature,
                return_token_logprobs=True,
                image_data=image_data if any(image_data) else None,
            )
        else:
            result = await self.question_encoder.score(
                manager=self.tokenizer_manager,
                prompts=prompts,
                label_token_ids=label_token_ids,
                request=raw_request,
                read_kwargs=read_kwargs,
                temperature=temperature,
                lora_path=lora_path,
            )
        return prompts, label_token_ids, result

    async def _handle_non_streaming_request(
        self,
        adapted_request: Iterator[EncodedQuestion],
        request: DecisionRequest,
        raw_request: Request,
    ) -> ORJSONResponse:
        adapter = (
            self._resolve_lora_path(request.model, None)
            if self.question_encoder is not None
            else None
        )
        # Checkpoint temperatures vary by question type, so calibrate after scoring.
        prompts, label_token_ids, result = await self._score(
            adapted_request=adapted_request,
            raw_request=raw_request,
            read_kwargs=request.read_kwargs,
            temperature=request.temperature if self.question_encoder is None else 1.0,
            lora_path=adapter,
        )
        answers = {}
        for i, question in enumerate(request.questions):
            probabilities = result.scores[i]
            if self.question_encoder is not None:
                probabilities = self.question_encoder.calibrate(
                    "noul" if question.type == "yes_no" else question.type,
                    probabilities,
                    result.token_logprobs[i],
                    temperature=request.temperature,
                )
            answer = _build_answer(
                question=question,
                view=_decision_view(question),
                probabilities=probabilities,
                token_logprobs=result.token_logprobs[i],
            )
            if request.return_prompt_token_ids:
                answer.prompt_token_ids = prompts[i]
                answer.label_token_ids = label_token_ids[i]
            answers[question.id] = answer
        response = DecisionResponse(
            model=request.model,
            prompt_format_version=self.prompt_format_version,
            answers=answers,
            usage=UsageInfo(
                prompt_tokens=result.prompt_tokens,
                total_tokens=result.prompt_tokens,
            ),
        )
        return ORJSONResponse(content=response.model_dump(exclude_none=True))


def render_text(value: Optional[DecisionText]) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


async def _encode_all(
    encoded: Iterator[EncodedQuestion],
) -> Tuple[List[List[int]], List[List[int]], List[List[ImageData]]]:
    """Collect prompt and label ids, letting other requests run between questions."""
    prompts, label_token_ids, image_data = [], [], []
    for prompt_ids, label_ids, images in encoded:
        prompts.append(prompt_ids)
        label_token_ids.append(label_ids)
        image_data.append(images)
        # Yield between questions to keep other requests moving.
        await asyncio.sleep(0)
    return prompts, label_token_ids, image_data


def _has_media_marker(
    text: str, tokens: MultimodalSpecialTokens, tokenizer: Any
) -> bool:
    """Whether text holds a processor media marker, which would misalign the images."""
    if tokens.get_combined_regex().search(text):
        return True
    ids = [tokens.image_token_id, tokens.video_token_id, tokens.audio_token_id]
    return any(
        marker and marker in text
        for marker in (tokenizer.decode([i]) for i in ids if i is not None)
    )


def _decision_view(question: DecisionQuestion) -> QuestionView:
    if isinstance(question, DecisionChoiceQuestion):
        return QuestionView(
            kind="choice",
            question=question.question,
            names=[option.name for option in question.options],
            details=[option.description for option in question.options],
        )
    if isinstance(question, DecisionScoreQuestion):
        return QuestionView(
            kind="score",
            question=question.question,
            names=[str(level) for level in range(len(question.levels))],
            details=list(question.levels),
        )
    return QuestionView(
        kind="yes_no",
        question=question.question,
        names=["yes", "no"],
        details=[question.yes, question.no],
    )


def default_labels(view: QuestionView) -> List[str]:
    """Single-token labels in candidate order: A to Z, level indices, or yes and no."""
    if view.kind == "choice":
        return list(string.ascii_uppercase[: len(view.names)])
    return list(view.names)


def render_question(text: str, view: QuestionView, labels: List[str]) -> str:
    """Prompt wording of PROMPT_FORMAT_VERSION."""
    # Every /v1/decisions question has text. A question without its own text
    # drops the question line, and a yes or no question keeps its lead in.
    question_text = (
        "" if is_blank_decision_text(view.question) else render_text(view.question)
    )
    if view.kind == "choice":
        lines = [f"Question: {question_text}"] if question_text else []
        for label, name, description in zip(labels, view.names, view.details):
            detail = render_text(description)
            lines.append(
                f"{label}: {name} - {detail}" if detail else f"{label}: {name}"
            )
        lines.append("Answer with the letter of one option only.")
    elif view.kind == "score":
        lines = [f"Question: {question_text}"] if question_text else []
        lines += [
            f"{label}: {render_text(level)}"
            for label, level in zip(labels, view.details)
        ]
        lines.append("Answer with the number of one level only.")
    else:
        lines = [
            f"Is the following true? {question_text}"
            if question_text
            else "Is the following true?"
        ]
        for label, description in zip(labels, view.details):
            detail = render_text(description)
            if detail:
                lines.append(f"{label}: {detail}")
        lines.append("Answer with yes or no only.")
    return "\n".join([text, "", *lines])


def label_context(
    tokenizer: Any,
    prompt: str,
    prompt_ids: List[int],
    added_tokens: Dict[int, str],
) -> Tuple[str, List[int], bool]:
    """Text and ids after which labels are checked, and whether the shortcut applies."""
    # Added tokens are split off before tokenization.
    # The text after the last one tokenizes on its own,
    # so the check does not grow with the input.
    # When the prompt ends with an added token, each label starts a new segment,
    # which is how the model continues after that token.
    last = next(
        (i for i in reversed(range(len(prompt_ids))) if prompt_ids[i] in added_tokens),
        None,
    )
    if last is not None:
        token = added_tokens[prompt_ids[last]]
        start = prompt.rfind(token)
        suffix = prompt[start + len(token) :]
        if start >= 0 and (
            tokenizer.encode(suffix, add_special_tokens=False) == prompt_ids[last + 1 :]
        ):
            return suffix, prompt_ids[last + 1 :], True
    return prompt, prompt_ids, False


def label_token_id(
    tokenizer: Any, text: str, text_ids: List[int], label: str
) -> Optional[int]:
    """The token a label adds after the text, or None when it is not exactly one."""
    ids = tokenizer.encode(text + label, add_special_tokens=False)
    if len(ids) != len(text_ids) + 1 or ids[:-1] != text_ids:
        return None
    return ids[-1]


def _encode_labels(
    tokenizer: Any,
    prompt: str,
    prompt_ids: List[int],
    labels: List[str],
    added_tokens: Dict[int, str],
) -> List[int]:
    """Check that each label adds exactly one distinct token after the prompt."""
    text, text_ids, _ = label_context(tokenizer, prompt, prompt_ids, added_tokens)
    label_ids = []
    for label in labels:
        token_id = label_token_id(tokenizer, text, text_ids, label)
        if token_id is None or token_id in label_ids:
            raise ValueError(
                f"the answer label {label!r} is not one distinct token after the "
                "chat prompt for this tokenizer, so this model is not supported"
            )
        label_ids.append(token_id)
    return label_ids


def label_mass(token_logprobs: List[float]) -> float:
    return math.fsum(math.exp(logprob) for logprob in token_logprobs)


def _build_answer(
    question: DecisionQuestion,
    view: QuestionView,
    probabilities: List[float],
    token_logprobs: List[float],
) -> DecisionAnswer:
    names = view.names
    value = {}
    if view.kind == "choice":
        value["choice"] = names[probabilities.index(max(probabilities))]
    elif view.kind == "score":
        value["score"] = math.fsum(i * p for i, p in enumerate(probabilities))
    return DecisionAnswer(
        type=question.type,
        probabilities=dict(zip(names, probabilities)),
        label_mass=label_mass(token_logprobs),
        **value,
    )
