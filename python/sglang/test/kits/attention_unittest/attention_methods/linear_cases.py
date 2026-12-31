"""Input grids shared by GDN, KDA and Lightning attention tests."""

from sglang.srt.model_executor.forward_mode import ForwardMode


def make_linear_cases(case_type, family: str, backend: str, **heads):
    def extend(name, prefix_lens, extend_lens, page_size=16):
        return case_type(
            name=f"{family}_extend_{name}",
            backend=backend,
            forward_mode=ForwardMode.EXTEND,
            page_size=page_size,
            prefix_lens=prefix_lens,
            extend_lens=extend_lens,
            **heads,
        )

    def decode(name, prefix_lens):
        return case_type(
            name=f"{family}_decode_{name}",
            backend=backend,
            forward_mode=ForwardMode.DECODE,
            page_size=16,
            prefix_lens=prefix_lens,
            **heads,
        )

    return (
        extend("page_size_1", (2, 4), (3, 1), page_size=1),
        extend("zero_prefix_exact_page", (0,), (16,)),
        extend("zero_prefix_input_page_edges", (0, 0, 0), (15, 16, 17)),
        extend("prefix_exact_page", (16,), (2,)),
        extend("total_exact_page", (8,), (8,)),
        extend("cross_page_boundary", (15,), (2,)),
        extend("ragged_page_boundary", (0, 8, 16), (15, 8, 1)),
        extend("page32_cross_boundary", (31,), (2,), page_size=32),
        decode("page_boundary", (14, 15, 16)),
        decode("bsz1_nonzero_prefix", (7,)),
    )
