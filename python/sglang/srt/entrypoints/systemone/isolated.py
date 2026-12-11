"""Pure protocol helpers, independently testable without a model or scheduler."""

import math


def pack_questions(encoded, separator, marker, max_length):
    if not encoded:
        raise ValueError("isolated requests need at least one question")
    prefix, packed, anchors, candidates = None, [], [], []
    for ids, labels, images in encoded:
        if (
            images
            or ids.count(separator) != 1
            or ids.count(marker) != 1
            or ids[-1] != marker
        ):
            raise ValueError(
                "expected text-only protocol-v4 question with one final marker"
            )
        boundary = ids.index(separator) + 1
        if prefix is None:
            prefix = ids[:boundary]
            packed.extend(prefix)
        elif prefix != ids[:boundary]:
            raise ValueError("isolated questions must share the exact encoded report")
        packed.extend(ids[boundary:])
        anchors.append(len(packed) - 1)
        candidates.append(labels)
    if len(packed) > max_length:
        raise ValueError(
            f"isolated prompt has {len(packed)} tokens, limit is {max_length}; no truncation"
        )
    return packed, anchors, candidates


def probabilities(logprob_rows, candidates, temperature):
    if (
        len(logprob_rows) != len(candidates)
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise RuntimeError("incomplete isolated marker scores or invalid temperature")
    results = []
    for raw, labels in zip(logprob_rows, candidates):
        by_id = {token: value for value, token, _ in raw}
        if not labels or any(
            token not in by_id or not math.isfinite(by_id[token]) for token in labels
        ):
            raise RuntimeError("missing or nonfinite isolated candidate logits")
        logits = [by_id[token] for token in labels]
        maximum = max(logits)
        weights = [math.exp((value - maximum) / temperature) for value in logits]
        total = math.fsum(weights)
        results.append([value / total for value in weights])
    return results
