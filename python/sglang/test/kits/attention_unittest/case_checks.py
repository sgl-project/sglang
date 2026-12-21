"""Shared subtest matrices for attention backend tests."""


def run_cases(test, cases, run_case, **kwargs):
    for case in cases:
        with test.subTest(case=case.name, backend=case.backend):
            run_case(test, case, **kwargs)


def check_layouts(test, cases, run_case, *, known_failures=None, **kwargs):
    # Shuffled pages are already covered by the default cases.
    for case in cases:
        for layout in ("interleaved_pages", "non_monotonic_extend"):
            if layout == "non_monotonic_extend" and case.forward_mode.is_decode():
                continue
            if known_failures is not None:
                reason = known_failures.get((case.name, layout))
                if reason is not None:
                    print(
                        f"[layout-known-failure] {case.name} x {layout}: {reason}",
                        flush=True,
                    )
                    continue
            with test.subTest(case=case.name, layout=layout):
                run_case(test, case, loc_layout=layout, **kwargs)


def check_split_op(test, cases, run_case, **kwargs):
    for case, static_num_tokens in cases:
        for breakable in (False, True):
            runner = "bcg" if breakable else "pcg"
            with test.subTest(case=case.name, backend=case.backend, runner=runner):
                run_case(
                    test,
                    case,
                    breakable=breakable,
                    static_num_tokens=static_num_tokens,
                    **kwargs,
                )


def check_spec_verify(test, cases, run_case, **kwargs):
    for case, topk, spec_kind in cases:
        with test.subTest(
            case=case.name, backend=case.backend, topk=topk, spec_kind=spec_kind
        ):
            run_case(test, case, topk=topk, spec_kind=spec_kind, **kwargs)


def check_draft_extend(test, cases, run_case, **kwargs):
    # Capture with no padding, 50% padding and 75% padding.
    for case in cases:
        for pad_style in ("small_real", "prod_fill"):
            for capture_bs in (
                case.batch_size,
                case.batch_size * 2,
                case.batch_size * 4,
            ):
                with test.subTest(
                    case=case.name,
                    backend=case.backend,
                    pad_style=pad_style,
                    capture_bs=capture_bs,
                ):
                    run_case(
                        test,
                        case,
                        cuda_graph_capture_batch_size=capture_bs,
                        pad_style=pad_style,
                        **kwargs,
                    )


def check_eagle_draft(test, cases, run_case, **kwargs):
    for case, topk, num_draft_tokens in cases:
        with test.subTest(case=case.name, backend=case.backend, topk=topk):
            run_case(
                test,
                case,
                topk=topk,
                speculative_num_draft_tokens=num_draft_tokens,
                **kwargs,
            )
