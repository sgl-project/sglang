"""Snapshot model work before SGLang's run_batch can mutate prepared inputs."""

from statistics import pvariance

from sglang_simulator.time_predictor.base import ScheduleBatch


def capture_batch_metrics(batch) -> dict:
    mode = getattr(getattr(batch, "forward_mode", None), "name", "").lower()
    reqs = list(batch.reqs)
    if not reqs:
        return _metrics([])
    if mode not in {"extend", "decode", "mixed"}:
        raise ValueError(f"AISimulate cannot estimate forward mode {mode!r}")
    decoding = set()
    if hasattr(batch, "num_prefill_rows"):
        # SGLang puts decode rows after the leading prefill rows.
        decoding = {id(req) for req in reqs[batch.num_prefill_rows() :]}
    elif mode == "mixed" or (
        mode == "extend" and getattr(batch, "decoding_reqs", None)
    ):
        decoding = {id(r) for r in (getattr(batch, "decoding_reqs", None) or [])}
        if not decoding or not decoding.issubset({id(r) for r in reqs}):
            raise ValueError("Batch has missing or inconsistent decoding_reqs")
    seq_lens = getattr(batch, "seq_lens_cpu", None)
    if seq_lens is None:
        seq_lens = getattr(batch, "seq_lens", None)
    if mode in {"decode", "mixed"} or decoding:
        if seq_lens is None or len(seq_lens) < len(reqs):
            raise ValueError("Decode prediction needs prepared sequence lengths")
        # Beam member rows (batch_tail.append_beam_tail) ride a pure-decode
        # batch after the reqs-aligned rows; they are computed rows, so only
        # that layout may extend seq_lens past len(reqs).
        if len(seq_lens) > len(reqs) and (
            mode != "decode" or getattr(batch, "beam_tail", None) is None
        ):
            raise ValueError("Decode prediction needs prepared sequence lengths")
    rows = []
    # Batch-owned vectors are constant for the whole batch; request fields
    # support older SGLang when the batch does not carry them.
    lengths = getattr(batch, "extend_lens", None)
    prefixes = getattr(batch, "prefix_lens", None)
    # Pure decode may still carry stale vectors from a previous prefill.
    if mode != "decode" and len(decoding) < len(reqs):
        for name, vector in (("extend_lens", lengths), ("prefix_lens", prefixes)):
            if vector is not None and len(vector) != len(reqs):
                raise ValueError(f"{name} must contain one entry per request")
    for i, req in enumerate(reqs):
        is_decode = mode == "decode" or id(req) in decoding
        if is_decode:
            # Prepared decode lengths include the current query token.
            extend, prior = 1, int(seq_lens[i]) - 1
        else:
            extend = (
                lengths[i]
                if lengths is not None
                else getattr(req, "extend_input_len", None)
            )
            if extend is None:
                extend = getattr(req, "extend_len", None)
            prior = (
                prefixes[i]
                if prefixes is not None
                else getattr(req, "prefix_len", None)
            )
            if extend is None or prior is None:
                raise ValueError("Prefill prediction needs extend and prefix lengths")
            extend, prior = int(extend), int(prior)
        if extend < 1 or prior < 0:
            raise ValueError("Invalid scheduled token counts")
        rows.append((extend, prior, is_decode))
    # Beam member rows share their leader's prepared decode length; each is
    # one computed decode slot, so the estimator input must count them.
    if mode == "decode":
        for i in range(len(reqs), len(seq_lens)):
            extend, prior = 1, int(seq_lens[i]) - 1
            if extend < 1 or prior < 0:
                raise ValueError("Invalid scheduled token counts")
            rows.append((extend, prior, True))
    return _metrics(rows)


def batch_to_fpm_metrics(batch: ScheduleBatch) -> dict:
    """The simulated ForwardBatch has already captured the prepared lengths."""
    count = batch.num_ctx_requests
    return _metrics(
        [
            (r.extend_length, r.past_kv_length, i >= count)
            for i, r in enumerate(batch.reqs)
        ]
    )


def _metrics(rows):
    """Preserve scheduler order and count only prior KV for decode."""
    lengths = [n for n, _, decode in rows if not decode]
    decode_kv = [p for _, p, decode in rows if decode]
    return {
        "scheduled_requests": {
            "num_prefill_requests": len(lengths),
            "sum_prefill_tokens": sum(lengths),
            "sum_prefill_kv_tokens": sum(p for _, p, decode in rows if not decode),
            "var_prefill_length": pvariance(lengths) if lengths else 0.0,
            "num_decode_requests": len(decode_kv),
            "sum_decode_kv_tokens": sum(decode_kv),
            "var_decode_kv_tokens": pvariance(decode_kv) if decode_kv else 0.0,
            "extend_lengths": [n for n, _, _ in rows],
            "past_kv_lengths": [p for _, p, _ in rows],
        }
    }
