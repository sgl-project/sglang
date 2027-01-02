from sglang.srt.runtime_context import get_model, publish_role


def is_int_exact() -> bool:
    """Whether the model being built or run uses quantization="int_exact"; layers then take
    the exact forwards of sglang.srt.layers.quantization.int_exact."""
    return publish_role() is not None and get_model().quantization == "int_exact"


def refuse_without_exact_form(op) -> None:
    """Under quantization="int_exact", refuse an op that has no exact form (it would run its
    batch-dependent default kernel)."""
    if is_int_exact():
        raise NotImplementedError(f"int_exact: {type(op).__name__} has no exact form")
