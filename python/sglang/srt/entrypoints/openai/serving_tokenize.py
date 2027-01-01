import logging
from http import HTTPStatus
from typing import List, Optional, Union

from fastapi import Request

from sglang.srt.entrypoints.openai.protocol import (
    DetokenizeRequest,
    DetokenizeResponse,
    ErrorResponse,
    TokenizeRequest,
    TokenizeResponse,
)
from sglang.srt.entrypoints.openai.serving_base import OpenAIServingBase
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.hf_transformers.mistral_utils import (
    uses_mistral_common_image_placeholders,
)

logger = logging.getLogger(__name__)


def _max_token_len(tokenizer) -> int:
    """Length of the tokenizer's longest vocabulary entry, in characters.

    Each token consumes between 1 and this many characters, so a prompt of
    C characters can never produce more than C tokens but also never fewer
    than C / max_token_len. Deriving the pre-encode cap from the tokenizer's
    own vocabulary (instead of a fixed chars-per-token ratio) keeps the CPU
    cost bounded while never rejecting a prompt that would have tokenized
    within the model context.
    """
    cached = getattr(tokenizer, "_fo_max_token_len", None)
    if isinstance(cached, int) and cached > 0:
        return cached
    try:
        vocab = tokenizer.get_vocab()
        longest = max((len(entry) for entry in vocab), default=0)
    except Exception:
        longest = 0
    if longest <= 0:
        # Conservative fallback when the vocabulary is unavailable.
        longest = 128
    try:
        tokenizer._fo_max_token_len = longest
    except Exception:
        pass
    return longest


class OpenAIServingTokenize(OpenAIServingBase):
    """Handler for /v1/tokenize requests"""

    def __init__(self, tokenizer_manager, template_manager=None):
        super().__init__(tokenizer_manager)
        self.chat_serving: Optional[OpenAIServingChat] = (
            OpenAIServingChat(tokenizer_manager, template_manager)
            if template_manager is not None
            else None
        )

    def _request_id_prefix(self) -> str:
        return "tok-"

    def _convert_to_internal_request(
        self, request: TokenizeRequest, raw_request: Request
    ) -> tuple[TokenizeRequest, TokenizeRequest]:
        return request, request

    async def _handle_non_streaming_request(
        self,
        adapted_request: TokenizeRequest,
        request: TokenizeRequest,
        raw_request: Request,
    ) -> Union[TokenizeResponse, ErrorResponse]:
        try:
            tokenizer = self.tokenizer_manager.tokenizer
            max_model_len = getattr(tokenizer, "model_max_length", -1)
            # ORJSON accepts signed negative and unsigned positive 64-bit integers.
            if isinstance(max_model_len, int) and not (
                -(2**63) <= max_model_len < 2**64
            ):
                max_model_len = self.tokenizer_manager.model_config.context_len

            # Bound the work and response size: refuse inputs that would
            # tokenize beyond the model context (same class as vLLM
            # GHSA-8gqf-xp94-xwp3). The pre-encode character cap, derived from
            # the tokenizer's own longest vocabulary entry, keeps the CPU cost
            # bounded without rejecting prompts that would have fit; the
            # post-encode checks make the limit exact.
            context_len = self.tokenizer_manager.model_config.context_len
            max_chars = context_len * _max_token_len(tokenizer)

            if request.messages is not None:
                token_ids = await self._tokenize_chat_request(request)
                tokens = token_ids
                count = len(token_ids)
                if count > context_len:
                    return self.create_error_response(
                        f"Prompt is too long: {count} tokens > max context length {context_len} tokens.",
                        status_code=HTTPStatus.BAD_REQUEST,
                    )
            elif isinstance(request.prompt, str):
                if len(request.prompt) > max_chars:
                    return self.create_error_response(
                        f"Prompt is too long: {len(request.prompt)} characters exceeds the limit of {max_chars} characters.",
                        status_code=HTTPStatus.BAD_REQUEST,
                    )
                token_ids = tokenizer.encode(
                    request.prompt,
                    add_special_tokens=request.add_special_tokens,
                )
                tokens = token_ids
                count = len(token_ids)
                if count > context_len:
                    return self.create_error_response(
                        f"Prompt is too long: {count} tokens > max context length {context_len} tokens.",
                        status_code=HTTPStatus.BAD_REQUEST,
                    )
            elif isinstance(request.prompt, list):
                if sum(len(text) for text in request.prompt) > max_chars:
                    return self.create_error_response(
                        f"Prompt is too long: total characters exceed the limit of {max_chars} characters.",
                        status_code=HTTPStatus.BAD_REQUEST,
                    )
                token_ids_list = [
                    tokenizer.encode(
                        text, add_special_tokens=request.add_special_tokens
                    )
                    for text in request.prompt
                ]
                tokens = token_ids_list
                count = [len(ids) for ids in token_ids_list]
                if any(c > context_len for c in count):
                    return self.create_error_response(
                        f"Prompt is too long: one of the inputs exceeds the max context length of {context_len} tokens.",
                        status_code=HTTPStatus.BAD_REQUEST,
                    )
            else:
                return self.create_error_response(
                    f"Invalid prompt type: {type(request.prompt)}. Expected str or List[str]."
                )

            return TokenizeResponse(
                tokens=tokens, count=count, max_model_len=max_model_len
            )
        except ValueError as e:
            return self.create_error_response(str(e))
        except Exception as e:
            logger.error("Error during tokenization", exc_info=True)
            return self.create_error_response(
                f"Internal server error during tokenization: {e}",
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    async def _tokenize_chat_request(self, request: TokenizeRequest) -> List[int]:
        if self.chat_serving is None:
            raise ValueError("Chat template tokenization requires a template manager.")

        chat_request = request.to_chat_completion_request()
        validation_error = self.chat_serving._validate_request(chat_request)
        if validation_error:
            raise ValueError(validation_error)
        if chat_request._format_add_generation_prompt is not None:
            if (
                self.chat_serving.template_manager.chat_template_name is not None
                or self.chat_serving.chat_encoding_spec is not None
            ):
                raise ValueError(
                    "add_generation_prompt is supported only with a Jinja chat template."
                )
            if (
                chat_request.continue_final_message
                and not chat_request._format_add_generation_prompt
            ):
                raise ValueError(
                    "continue_final_message needs add_generation_prompt to open the "
                    "assistant turn."
                )

        self.chat_serving._prepare_reasoning_effort(chat_request)
        is_multimodal = self.tokenizer_manager.model_config.is_multimodal
        processed_messages = self.chat_serving._process_messages(
            chat_request, is_multimodal
        )

        prompt_ids = processed_messages.prompt_ids
        uses_image_placeholders = uses_mistral_common_image_placeholders(
            uses_mistral_common=self.chat_serving._uses_mistral_common_tokenizer,
            lossy_round_trip=self.chat_serving._prompt_text_round_trip_is_lossy,
            image_data=processed_messages.image_data,
            video_data=processed_messages.video_data,
            audio_data=processed_messages.audio_data,
        )
        if uses_image_placeholders and isinstance(prompt_ids, list):
            return await self._expand_image_placeholders(
                prompt_ids, processed_messages.image_data
            )
        if isinstance(prompt_ids, list) and (
            prompt_ids or not processed_messages.prompt
        ):
            return prompt_ids
        if isinstance(prompt_ids, str):
            return self.tokenizer_manager.tokenizer.encode(
                prompt_ids, add_special_tokens=False
            )
        if processed_messages.prompt:
            return self.tokenizer_manager.tokenizer.encode(
                processed_messages.prompt, add_special_tokens=False
            )

        raise ValueError("Failed to render chat messages into token ids.")

    async def _expand_image_placeholders(
        self, prompt_ids: List[int], image_data
    ) -> List[int]:
        mm_processor = self.tokenizer_manager.mm_processor
        if mm_processor is None:
            raise ValueError(
                "Image chat tokenization requires the multimodal processor."
            )
        from sglang.srt.multimodal.multimodal_processor_mixin import (
            gpu_mm_request_slot,
        )

        async with gpu_mm_request_slot(mm_processor):
            mm_inputs = await mm_processor.process_mm_data_async(
                image_data=image_data,
                input_text=prompt_ids,
                request_obj=None,
            )
        return mm_inputs.input_ids


class OpenAIServingDetokenize(OpenAIServingBase):
    """Handler for /v1/detokenize requests"""

    def _request_id_prefix(self) -> str:
        return "detok-"

    def _convert_to_internal_request(
        self, request: DetokenizeRequest, raw_request: Request
    ) -> tuple[DetokenizeRequest, DetokenizeRequest]:
        return request, request

    async def _handle_non_streaming_request(
        self,
        adapted_request: DetokenizeRequest,
        request: DetokenizeRequest,
        raw_request: Request,
    ) -> Union[DetokenizeResponse, ErrorResponse]:
        try:
            tokenizer = self.tokenizer_manager.tokenizer
            context_len = self.tokenizer_manager.model_config.context_len

            if (
                isinstance(request.tokens, list)
                and request.tokens
                and isinstance(request.tokens[0], int)
            ):
                if not all(isinstance(t, int) for t in request.tokens):
                    return self.create_error_response(
                        "Invalid input: 'tokens' must be a list of integers."
                    )
                if len(request.tokens) > context_len:
                    return self.create_error_response(
                        f"Input is too long: {len(request.tokens)} tokens > max context length {context_len} tokens.",
                        status_code=HTTPStatus.BAD_REQUEST,
                    )
                if (error := self._out_of_vocab_error(request.tokens)) is not None:
                    return error
                tokens_to_decode = [int(t) for t in request.tokens]
                text = tokenizer.decode(
                    tokens_to_decode, skip_special_tokens=request.skip_special_tokens
                )
                text_out: Union[str, List[str]] = text
            elif (
                isinstance(request.tokens, list)
                and request.tokens
                and isinstance(request.tokens[0], list)
            ):
                texts: List[str] = []
                for token_list in request.tokens:
                    if not all(isinstance(t, int) for t in token_list):
                        return self.create_error_response(
                            f"Invalid input: Sublist in 'tokens' must contain only integers. Found: {token_list}"
                        )
                    if len(token_list) > context_len:
                        return self.create_error_response(
                            f"Input is too long: {len(token_list)} tokens > max context length {context_len} tokens.",
                            status_code=HTTPStatus.BAD_REQUEST,
                        )
                    if (error := self._out_of_vocab_error(token_list)) is not None:
                        return error
                    decoded_text = tokenizer.decode(
                        [int(t) for t in token_list],
                        skip_special_tokens=request.skip_special_tokens,
                    )
                    texts.append(decoded_text)
                text_out = texts
            elif isinstance(request.tokens, list) and not request.tokens:
                text_out = ""
            else:
                return self.create_error_response(
                    f"Invalid tokens type: {type(request.tokens)}. Expected List[int] or List[List[int]]."
                )

            return DetokenizeResponse(text=text_out)
        except Exception as e:
            logger.error("Error during detokenization", exc_info=True)
            if "decode" in str(e).lower():
                return self.create_error_response(
                    f"Error decoding tokens: {e}. Input tokens might be invalid for the model.",
                    err_type="DecodeError",
                    status_code=HTTPStatus.BAD_REQUEST,
                )
            return self.create_error_response(
                f"Internal server error during detokenization: {e}",
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def _out_of_vocab_error(self, token_ids: List[int]) -> Optional[ErrorResponse]:
        vocab_size = self.tokenizer_manager.model_config.vocab_size
        for token_id in token_ids:
            if token_id < 0 or token_id >= vocab_size:
                return self.create_error_response(
                    f"Invalid input: token id {token_id} is out of vocabulary; "
                    f"valid range is [0, {vocab_size})."
                )
        return None
