"""Runner and layout cases shared by the dense and sliding-window backends."""

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DenseAttentionCase,
)


def decode(
    backend: str,
    name: str,
    *,
    prefix_lens: tuple[int, ...],
    num_kv_heads: int = 4,
    page_size: int = 16,
    sliding_window_size: int | None = None,
) -> DenseAttentionCase:
    return DenseAttentionCase(
        name=name,
        backend=backend,
        forward_mode=ForwardMode.DECODE,
        num_heads=4,
        num_kv_heads=num_kv_heads,
        page_size=page_size,
        prefix_lens=prefix_lens,
        sliding_window_size=sliding_window_size,
    )


def decode_cases(
    backend: str, *, prefix: str = "runner_cuda_graph"
) -> tuple[DenseAttentionCase, ...]:
    return (
        decode(backend, f"{prefix}_decode_page_boundary", prefix_lens=(14, 15, 16)),
        decode(
            backend,
            f"{prefix}_gqa_decode_page_boundary",
            prefix_lens=(14, 15, 16),
            num_kv_heads=2,
        ),
        decode(backend, f"{prefix}_mqa_decode_bsz1", prefix_lens=(7,), num_kv_heads=1),
    )


def split_op_cases(backend: str) -> tuple[tuple[DenseAttentionCase, int], ...]:
    common = dict(
        backend=backend, forward_mode=ForwardMode.EXTEND, num_heads=4, page_size=16
    )
    return (
        (
            DenseAttentionCase(
                name="runner_split_op_mha_extend_ragged_page_boundary",
                num_kv_heads=4,
                prefix_lens=(0, 8, 16),
                extend_lens=(15, 8, 1),
                **common,
            ),
            32,
        ),
        (
            DenseAttentionCase(
                name="runner_split_op_gqa_extend_cross_page_boundary",
                num_kv_heads=2,
                prefix_lens=(15,),
                extend_lens=(2,),
                **common,
            ),
            4,
        ),
    )


def layout_cases(backend: str) -> tuple[DenseAttentionCase, ...]:
    common = dict(backend=backend, num_heads=12, num_kv_heads=12, page_size=16)
    return (
        DenseAttentionCase(
            name="layout_extend_two_request_ragged",
            forward_mode=ForwardMode.EXTEND,
            prefix_lens=(8, 16),
            extend_lens=(8, 16),
            **common,
        ),
        DenseAttentionCase(
            name="layout_decode_page_boundary",
            forward_mode=ForwardMode.DECODE,
            prefix_lens=(15, 16, 17),
            **common,
        ),
    )


def draft_extend(backend: str, name: str) -> DenseAttentionCase:
    return DenseAttentionCase(
        name=name,
        backend=backend,
        forward_mode=ForwardMode.DRAFT_EXTEND_V2,
        num_heads=4,
        num_kv_heads=4,
        page_size=16,
        prefix_lens=(4, 7),
        extend_lens=(3, 3),
    )


def eagle_draft_cases(backend: str) -> tuple[tuple[DenseAttentionCase, int, int], ...]:
    return (
        (
            decode(
                backend,
                "runner_eagle_draft_decode_cuda_graph_chain",
                prefix_lens=(4, 7),
            ),
            1,
            3,
        ),
        (
            decode(
                backend,
                "runner_eagle_draft_decode_cuda_graph_tree",
                prefix_lens=(4, 7),
                page_size=1,
            ),
            2,
            4,
        ),
    )


def verify(
    backend: str,
    name: str,
    *,
    prefix_lens: tuple[int, ...],
    sliding_window_size: int | None = None,
) -> DenseAttentionCase:
    return DenseAttentionCase(
        name=name,
        backend=backend,
        forward_mode=ForwardMode.TARGET_VERIFY,
        num_heads=4,
        num_kv_heads=4,
        page_size=16,
        prefix_lens=prefix_lens,
        extend_lens=(3,) * len(prefix_lens),
        sliding_window_size=sliding_window_size,
    )


def verify_cases(
    backend: str, *, cuda_graph: bool = False
) -> tuple[tuple[DenseAttentionCase, int, str], ...]:
    prefix = "runner_cuda_graph" if cuda_graph else "runner"
    return tuple(
        (
            verify(backend, f"{prefix}_{kind}_verify_{shape}", prefix_lens=prefix_lens),
            topk,
            kind,
        )
        for kind, shape, topk, prefix_lens in (
            ("eagle", "chain", 1, (4, 7)),
            ("eagle", "tree", 2, (4, 7) if cuda_graph else (5, 6)),
            ("frozen_kv_mtp", "chain", 1, (4, 7)),
            ("dflash", "chain", 1, (4, 7)),
            ("ngram", "chain", 1, (4, 7)),
        )
    )


def fa_verify_chain_cases(
    backend: str, *, cuda_graph: bool = False
) -> tuple[tuple[DenseAttentionCase, str], ...]:
    # EAGLE tree (topk=2) drifts ~0.16 from the bf16 HF reference on FA3 and FA4.
    prefix = "runner_cuda_graph" if cuda_graph else "runner"
    return tuple(
        (
            verify(
                backend, f"{prefix}_{backend}_{kind}_verify_chain", prefix_lens=(4, 7)
            ),
            kind,
        )
        for kind in ("eagle", "frozen_kv_mtp", "dflash", "ngram")
    )


def swa_decode_cases(backend: str) -> tuple[DenseAttentionCase, ...]:
    return (
        decode(
            backend,
            "runner_cuda_graph_swa_decode_within_window",
            prefix_lens=(1, 2, 3),
            sliding_window_size=4,
        ),
        # Exercise min(seq_lens, window) clipping in the replay metadata.
        decode(
            backend,
            "runner_cuda_graph_swa_decode_above_window",
            prefix_lens=(7, 8, 9),
            sliding_window_size=4,
        ),
    )


def swa_split_op_cases(
    backend: str, *, with_prefix: bool
) -> tuple[tuple[DenseAttentionCase, int], ...]:
    common = dict(
        backend=backend,
        forward_mode=ForwardMode.EXTEND,
        num_heads=4,
        num_kv_heads=4,
        page_size=16,
        sliding_window_size=4,
    )
    no_prefix = DenseAttentionCase(
        name="runner_split_op_swa_extend_no_prefix_window_edges",
        prefix_lens=(0, 0, 0),
        extend_lens=(3, 4, 5),
        **common,
    )
    if not with_prefix:
        return ((no_prefix, 16),)
    prefix = DenseAttentionCase(
        name="runner_split_op_swa_extend_prefix_within_window",
        prefix_lens=(1, 2, 3),
        extend_lens=(1, 1, 1),
        **common,
    )
    return ((no_prefix, 16), (prefix, 4))


def swa_verify(
    backend: str,
    kind: str,
    *,
    cuda_graph: bool = False,
    shape: str = "chain",
    prefix_lens: tuple[int, ...] = (3, 5),
) -> tuple[DenseAttentionCase, int, str]:
    prefix = "runner_cuda_graph" if cuda_graph else "runner"
    case = verify(
        backend,
        f"{prefix}_{kind}_verify_swa_{shape}",
        prefix_lens=prefix_lens,
        sliding_window_size=4,
    )
    return case, 2 if shape == "tree" else 1, kind
