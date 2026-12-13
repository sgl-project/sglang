# SPDX-License-Identifier: Apache-2.0
import math

import torch

_MAX_CLOVER_BIAS = 1e4


class CloverPenaltyState:
    """CPU history metadata for think-end tracking alongside PenaltyStatePool."""

    def __init__(self):
        self._histories = {}

    def clear(self):
        self._histories.clear()

    def discard(self, rid):
        self._histories.pop(rid, None)

    def retain(self, reqs):
        active = {req.rid for req in reqs}
        self._histories = {
            key: value for key, value in self._histories.items() if key in active
        }

    def history(self, req, vocab_size):
        previous = self._histories.get(req.rid)
        output = req.output_ids
        if previous is None or previous[0] is not output or previous[1] > len(output):
            old_len, seen = 0, set()
        else:
            old_len, seen = previous[1:]
        seen.update(t for t in output[old_len:] if 0 <= t < vocab_size)
        self._histories[req.rid] = (output, len(output), seen)
        return seen


def _apply_native_penalties(scores, additive, scaling):
    if (
        scores.is_cuda
        and scores.dtype == torch.float32
        and scores.stride(1) == 1
        and scores.shape[0] <= 128
    ):
        from sglang.kernels.ops.sampling.clover_penalty import clover_penalty

        clover_penalty(scores, additive, scaling)
        return
    if additive is not None:
        scores.add_(additive)
    if scaling is not None:
        from sglang.srt.sampling.penalties import apply_scaling_penalties

        apply_scaling_penalties(scores, scaling[None, :])


def validate_clover_penalties(req, *, generation_config=None):
    sp = req.sampling_params
    custom = {
        "dllm_length_penalty": 10.0,
        "dllm_think_end_bias": 10.0,
        "dllm_think_end_start": 4096,
        **(sp.custom_params or {}),
    }
    for key in ("dllm_length_penalty", "dllm_think_end_bias"):
        value = custom.get(key, 0.0)
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
            or value > _MAX_CLOVER_BIAS
        ):
            return (
                f"CLOVER custom_params.{key} must be finite and in "
                f"[0, {_MAX_CLOVER_BIAS:g}]"
            )
    for key, default, minimum in (
        ("dllm_length_penalty_start", 8192, 0),
        ("dllm_length_penalty_window", 8192, 1),
        ("dllm_think_end_start", 4096, 0),
        ("dllm_think_end_window", 4096, 1),
    ):
        value = custom.get(key, default)
        if type(value) is not int or value < minimum:
            return f"CLOVER custom_params.{key} must be an integer >= {minimum}"
    token = custom.get("dllm_think_end_token_id")
    tokenizer = req.tokenizer
    if custom.get("dllm_think_end_bias", 0) > 0 and token is None:
        token = _default_think_end_token(tokenizer, generation_config)
        if token is None:
            return "CLOVER think-end bias requires a single dllm_think_end_token_id"
    if token is not None:
        if (
            type(token) is not int
            or token < 0
            or (req.vocab_size is not None and token >= req.vocab_size)
            or (tokenizer is not None and token >= len(tokenizer))
        ):
            return "CLOVER dllm_think_end_token_id must be a valid vocabulary ID"
        custom["dllm_think_end_token_id"] = token
    sp.custom_params = custom
    return None


def _default_think_end_token(tokenizer, generation_config):
    # The checkpoint names the id, so requests without a tokenizer still resolve it.
    if generation_config is not None:
        token = generation_config.to_dict().get("dllm_think_end_token_id")
        if token is not None:
            return token
    if tokenizer is None:
        return None
    encoded = tokenizer.encode("</think>", add_special_tokens=False)
    if len(encoded) != 1 or encoded[0] == tokenizer.unk_token_id:
        return None
    return encoded[0]


def _stop_tokens(req, vocab_size):
    tokenizer = req.tokenizer
    stops = set(req.sampling_params.stop_token_ids or ())
    stops.update(req.eos_token_ids or ())
    if tokenizer is not None:
        if tokenizer.additional_stop_token_ids is not None:
            stops.update(tokenizer.additional_stop_token_ids)
        if tokenizer.eos_token_id is not None:
            stops.add(tokenizer.eos_token_id)
    return sorted(t for t in stops if t is not None and 0 <= t < vocab_size)


def apply_clover_penalties(
    logits, reqs, visible_tokens, *, state, preview=False, penalties=None
):
    """Apply penalties to [batch, width, vocab] logits in place.

    Row zero of the preview is an already committed pending token; row one
    predicts the next output. Verify row zero predicts that same next output.
    Length ramps use actual output lengths plus these aligned offsets. Output
    penalties and custom biases apply only to speculative rounds, not prefill.
    """
    _, width, vocab_size = logits.shape
    state.retain(reqs)
    for row, req in enumerate(reqs):
        sp = req.sampling_params
        custom = sp.custom_params or {}
        length_bias = custom.get("dllm_length_penalty", 0.0)
        think_bias = custom.get("dllm_think_end_bias", 0.0)
        if not (
            sp.frequency_penalty
            or sp.presence_penalty
            or sp.repetition_penalty != 1
            or length_bias
            or think_bias
        ):
            continue
        scores = logits[row]
        history = state.history(req, vocab_size)
        if sp.frequency_penalty or sp.presence_penalty or sp.repetition_penalty != 1:
            if penalties is None:
                raise ValueError(
                    "Clover output penalties require synchronized native buffers"
                )
            additive, scaling = (
                buf[row] if buf is not None else None for buf in penalties
            )
            if additive is not None or scaling is not None:
                _apply_native_penalties(scores, additive, scaling)

        # One-based response positions of the token predicted by each row.
        first_position = len(req.output_ids) + (0 if preview else 1)
        positions = range(first_position, first_position + width)
        stops = _stop_tokens(req, vocab_size)
        if (
            length_bias
            and stops
            and not sp.ignore_eos
            and first_position + width - 1
            > custom.get("dllm_length_penalty_start", 8192)
        ):
            start = custom.get("dllm_length_penalty_start", 8192)
            window = custom.get("dllm_length_penalty_window", 8192)
            ramp = torch.tensor(
                [length_bias * min(max((p - start) / window, 0), 1) for p in positions],
                device=logits.device,
                dtype=logits.dtype,
            )
            scores[:, stops] += ramp[:, None]
        token = custom.get("dllm_think_end_token_id")
        if think_bias and token is not None and token not in history:
            start = custom.get("dllm_think_end_start", 4096)
            window = custom.get("dllm_think_end_window", 4096)
            # Only the first eligible position gets a bias. During verification
            # an uncommitted draft </think> must not disable its own bias.
            index = max(int(preview), start + 1 - first_position)
            if index < width:
                bias = think_bias * min((first_position + index - start) / window, 1)
                if preview:
                    bias = bias * ~(visible_tokens[row] == token).any()
                scores[index, token] += bias
