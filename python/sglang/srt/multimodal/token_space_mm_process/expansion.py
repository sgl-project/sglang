"""Expand media placeholders without decoding the caller's token IDs."""

from collections.abc import Mapping, Sequence


# TODO(rockdu): port to rust/sglang-mm (the `_multimodal` PyO3 extension) so
# expansion runs without holding the GIL on the processor worker thread.
def expand_token_placeholders(
    input_ids: Sequence[int],
    mm_token_expansion_spec: Mapping[int, Sequence[Sequence[int]]],
    mm_token_expansion_start_len: int = 0,
    mm_token_wrappers: Mapping[int, tuple[int, int]] | None = None,
) -> list[int]:
    """Replace each placeholder token after the prefix with its media's tokens.

    The first `mm_token_expansion_start_len` IDs are already expanded, so the
    placeholders after them take the trailing expansions; inserted tokens are
    never scanned again.

    `mm_token_wrappers` maps a placeholder token to the (left, right) IDs that
    are replaced together with it when they directly wrap it, e.g. the chat
    template's vision_start/end around a Qwen3-VL video, whose expansion wraps
    every frame itself. A placeholder without that pair is replaced alone.
    """
    start = mm_token_expansion_start_len
    if not isinstance(start, int) or not 0 <= start <= len(input_ids):
        raise ValueError("mm_token_expansion_start_len must be in [0, len(input_ids)].")
    input_ids = list(input_ids)
    placements = []
    for token_id, expansions in mm_token_expansion_spec.items():
        positions = _token_positions(input_ids, token_id, start)
        count = len(positions)
        # A full expansion must use every media; a partial one only the last few.
        if count > len(expansions) or (start == 0 and count != len(expansions)):
            raise ValueError(
                f"Found {count} placeholders for token {token_id}, "
                f"but received {len(expansions)} media expansions"
            )
        wrapper = (mm_token_wrappers or {}).get(token_id)
        placements.extend(
            (position, expansion, wrapper)
            for position, expansion in zip(
                positions, expansions[len(expansions) - count :]
            )
        )
    placements.sort(key=lambda placement: placement[0])
    # Copy the runs between placeholders as slices; Python loops only per media.
    expanded_input_ids = input_ids[:start]
    end = start
    for position, expansion, wrapper in placements:
        first, last = position, position
        if (
            wrapper is not None
            and end < position < len(input_ids) - 1
            and (input_ids[position - 1], input_ids[position + 1]) == wrapper
        ):
            first, last = position - 1, position + 1
        expanded_input_ids += input_ids[end:first]
        expanded_input_ids += expansion
        end = last + 1
    expanded_input_ids += input_ids[end:]
    return expanded_input_ids


def _token_positions(input_ids: list[int], token_id: int, start: int) -> list[int]:
    positions = []
    position = start - 1
    try:
        while True:
            position = input_ids.index(token_id, position + 1)
            positions.append(position)
    except ValueError:
        return positions
