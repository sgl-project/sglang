"""Runner and layout cases shared by MLA attention backends."""

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.kits.attention_unittest.attention_methods.mla_attention import (
    MLAAttentionCase,
)


def decode(
    backend: str,
    name: str,
    *,
    prefix_lens: tuple[int, ...],
    page_size: int = 16,
) -> MLAAttentionCase:
    return MLAAttentionCase(
        name=name,
        backend=backend,
        forward_mode=ForwardMode.DECODE,
        num_heads=4,
        page_size=page_size,
        prefix_lens=prefix_lens,
    )


def extend(
    backend: str,
    name: str,
    *,
    prefix_lens: tuple[int, ...],
    extend_lens: tuple[int, ...],
    page_size: int = 16,
) -> MLAAttentionCase:
    return MLAAttentionCase(
        name=name,
        backend=backend,
        forward_mode=ForwardMode.EXTEND,
        num_heads=4,
        page_size=page_size,
        prefix_lens=prefix_lens,
        extend_lens=extend_lens,
    )


def layout_cases(backend: str, *, page_size: int = 16) -> tuple[MLAAttentionCase, ...]:
    return (
        extend(
            backend,
            "layout_mla_extend_prefix_exact_page",
            prefix_lens=(page_size,),
            extend_lens=(2,),
            page_size=page_size,
        ),
        decode(
            backend,
            "layout_mla_decode_page_boundary",
            prefix_lens=(page_size - 2, page_size - 1, page_size),
            page_size=page_size,
        ),
    )


def verify(backend: str, name: str, *, page_size: int = 16) -> MLAAttentionCase:
    return MLAAttentionCase(
        name=name,
        backend=backend,
        forward_mode=ForwardMode.TARGET_VERIFY,
        num_heads=4,
        page_size=page_size,
        prefix_lens=(4, 7),
        extend_lens=(3, 3),
    )


def triton_verify_cases(
    *, cuda_graph: bool = False
) -> tuple[tuple[MLAAttentionCase, int, str], ...]:
    prefix = "runner_cuda_graph" if cuda_graph else "runner"
    return tuple(
        (verify("triton", f"{prefix}_{kind}_verify_mla_{shape}"), topk, kind)
        for kind, shape, topk in (
            ("eagle", "chain", 1),
            ("eagle", "tree", 2),
            ("frozen_kv_mtp", "chain", 1),
            ("dflash", "chain", 1),
            ("ngram", "chain", 1),
        )
    )
