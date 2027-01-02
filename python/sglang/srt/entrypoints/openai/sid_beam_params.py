"""OpenAI adapters for native beam search and model-bundled SID tries."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    CompletionRequest,
)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.io_struct import GenerateReqInput


def apply_beam_params(
    request: CompletionRequest | ChatCompletionRequest,
    adapted: GenerateReqInput,
    model_config: ModelConfig,
) -> None:
    params = adapted.sampling_params
    width = request.beam_width
    assert isinstance(params, dict) and width is not None
    params["beam_width"] = width
    if width == 1:
        return

    if request.n > width:
        raise ValueError(f"n ({request.n}) cannot exceed beam_width ({width}).")
    if adapted.stream:
        raise ValueError("Beam search requires stream=false.")
    if adapted.return_logprob or adapted.top_logprobs_num:
        raise ValueError(
            "Beam search does not support token logprobs. See sglext.sequence_scores."
        )
    if (
        adapted.lora_path
        or request.session_id is not None
        or request.session_params is not None
    ):
        raise ValueError("Beam search does not support LoRA or sessions.")
    if (
        adapted.return_hidden_states
        or adapted.return_routed_experts
        or adapted.return_sampling_mask
    ):
        raise ValueError(
            "Beam search cannot return hidden states, routed experts or sampling masks."
        )
    if isinstance(request, CompletionRequest) and request.best_of is not None:
        raise ValueError("Use n with beam_width instead of best_of.")
    if (
        isinstance(request, ChatCompletionRequest)
        and request.tools
        and request.tool_choice != "none"
    ):
        raise ValueError("Beam search does not support tools.")
    if adapted.custom_logit_processor or request.seed is not None:
        raise ValueError("Beam search does not support custom_logit_processor or seed.")
    if request.min_tokens:
        raise ValueError("Beam search requires min_tokens=0.")
    if request.watermark and (
        request.watermark.get("enabled") or request.watermark.get("key")
    ):
        raise ValueError("Beam search does not support watermarking.")
    for key in (
        "logit_bias",
        "stop_regex",
        "regex",
        "ebnf",
        "json_schema",
        "structural_tag",
    ):
        if params.get(key):
            raise ValueError(f"Beam search does not support {key}.")

    # The coordinator scores raw log probabilities. Do not inherit sampling
    # defaults from generation_config.json or silently discard client overrides.
    for key, neutral in (
        ("temperature", 1.0),
        ("top_p", 1.0),
        ("top_k", -1),
        ("min_p", 0.0),
        ("frequency_penalty", 0.0),
        ("presence_penalty", 0.0),
        ("repetition_penalty", 1.0),
    ):
        if getattr(request, key) not in (None, neutral):
            raise ValueError(f"Beam search requires {key}={neutral}.")
        params[key] = neutral

    _apply_trie_constraints(request, params, model_config)


def _apply_trie_constraints(
    request: CompletionRequest | ChatCompletionRequest,
    params: dict[str, Any],
    model_config: ModelConfig,
) -> None:
    from sglang.srt.beam_search.trie_config import get_beam_trie_config

    trie = get_beam_trie_config(model_config)
    if request.stop or (trie is None and params["stop"]):
        raise ValueError(
            "Beam search does not support stop strings. Use stop_token_ids."
        )
    if trie is None:
        return

    # SID output has fixed depth. Template stop strings and special-token
    # filtering can terminate or hide an otherwise valid catalog entry.
    params["stop"] = None
    if "skip_special_tokens" not in request.model_fields_set:
        params["skip_special_tokens"] = False
    explicit_limit = request.model_fields_set & {"max_tokens", "max_completion_tokens"}
    if explicit_limit and params["max_new_tokens"] not in (None, trie.num_codebooks):
        raise ValueError(
            f"SID beam search requires max_tokens or max_completion_tokens to equal {trie.num_codebooks}."
        )
    params["max_new_tokens"] = trie.num_codebooks
    if not request.ignore_eos and any(
        trie.token_start <= token < trie.token_end
        for token in request.stop_token_ids or ()
    ):
        raise ValueError("stop_token_ids must not overlap the SID codebooks.")


def expand_beam_results(
    results: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[float]]:
    # Each prompt's first beam already carries the group's aggregate token
    # counts. Keep native order and do not repeat the leader or its usage.
    choices = []
    scores = []
    for result in results:
        for candidate in result["meta_info"]["beam_results"]:
            if "prompt_token_ids" in result:
                candidate = {
                    **candidate,
                    "prompt_token_ids": result["prompt_token_ids"],
                }
            choices.append(candidate)
            scores.append(candidate["meta_info"]["sequence_score"])
    return choices, scores
