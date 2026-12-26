"""Full prefill CUDA graph runner mode for dense attention unit tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Sequence

import torch

from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode

from ..attention_methods.dense_attention import (
    DEFAULT_DEVICE,
    DEFAULT_DTYPE,
    DEFAULT_HEAD_DIM,
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_MAX_CONTEXT_LEN,
    DENSE_ATOL,
    DENSE_RTOL,
    DenseAttentionCase,
    _populate_prefix_kv,
    build_dense_attention_fixture,
    make_loc_fn,
    run_dense_fixture_eager,
)


def _pad_to_bucket(num_tokens: int, buckets: Sequence[int]) -> int:
    for bucket in sorted(buckets):
        if num_tokens <= bucket:
            return bucket
    raise ValueError(
        f"num_tokens={num_tokens} exceeds largest captured bucket {max(buckets)}"
    )


def _capture_slot_lens(
    num_tokens: int, req_slots: int, max_context_len: int
) -> list[int]:
    lens = [
        min(max_context_len, num_tokens - start)
        for start in range(0, num_tokens, max_context_len)
    ]
    if len(lens) > req_slots:
        raise ValueError(
            f"Bucket {num_tokens} needs {len(lens)} slots (> req_slots={req_slots})"
        )
    lens.extend([0] * (req_slots - len(lens)))
    return lens


def _make_static_buffers(
    *,
    req_slots: int,
    max_bucket: int,
    hidden_size: int,
    dtype: torch.dtype,
    device: str,
) -> dict[str, torch.Tensor]:
    return {
        "hidden": torch.zeros((max_bucket, hidden_size), dtype=dtype, device=device),
        "input_ids": torch.zeros((max_bucket,), dtype=torch.int64, device=device),
        "positions": torch.zeros((max_bucket,), dtype=torch.int64, device=device),
        "out_cache_loc": torch.zeros((max_bucket,), dtype=torch.int64, device=device),
        "req_pool_indices": torch.arange(req_slots, dtype=torch.int64, device=device),
        "seq_lens": torch.zeros((req_slots,), dtype=torch.int32, device=device),
        "extend_seq_lens": torch.zeros((req_slots,), dtype=torch.int32, device=device),
        "extend_prefix_lens": torch.zeros(
            (req_slots,), dtype=torch.int32, device=device
        ),
        "extend_start_loc": torch.zeros((req_slots,), dtype=torch.int32, device=device),
    }


def _make_graph_batch(
    *,
    runner,
    static: dict[str, torch.Tensor],
    req_slots: int,
    bucket_tokens: int,
    seq_lens_cpu: list[int],
    prefix_lens_cpu: list[int],
    extend_lens_cpu: list[int],
    full_cg_prefill_no_prefix: bool,
) -> ForwardBatch:
    batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=req_slots,
        input_ids=static["input_ids"][:bucket_tokens],
        req_pool_indices=static["req_pool_indices"][:req_slots],
        seq_lens=static["seq_lens"][:req_slots],
        out_cache_loc=static["out_cache_loc"][:bucket_tokens],
        seq_lens_sum=sum(seq_lens_cpu),
        seq_lens_cpu=torch.tensor(seq_lens_cpu, dtype=torch.int32, device="cpu"),
        positions=static["positions"][:bucket_tokens],
        extend_num_tokens=bucket_tokens,
        extend_seq_lens=static["extend_seq_lens"][:req_slots],
        extend_prefix_lens=static["extend_prefix_lens"][:req_slots],
        extend_start_loc=static["extend_start_loc"][:req_slots],
        extend_seq_lens_cpu=list(extend_lens_cpu),
        extend_prefix_lens_cpu=list(prefix_lens_cpu),
        full_cg_prefill_no_prefix=full_cg_prefill_no_prefix,
    )
    runner.runner_ids.bind_own_plan(batch)
    return batch


def run_dense_full_prefill_cuda_graph_cases(
    testcase,
    cases: Sequence[DenseAttentionCase],
    *,
    buckets: Sequence[int] = (64, 32),
    req_slots: int = 4,
    head_dim: int = DEFAULT_HEAD_DIM,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    max_context_len: int = DEFAULT_MAX_CONTEXT_LEN,
    dtype: torch.dtype = DEFAULT_DTYPE,
    kv_cache_dtype: torch.dtype | None = None,
    device: str = DEFAULT_DEVICE,
    dual_variant: bool = False,
    atol: float | None = None,
    rtol: float | None = None,
):
    """Capture full-prefill CUDA graphs for ``buckets`` and replay ``cases``.

    Every replay is compared directly against eager attention on the exact same
    weights, inputs, and populated KV prefix cache. When ``dual_variant=True``,
    each bucket captures both a ``no_prefix`` (ragged-only) variant and a
    ``prefixed`` (ragged+paged+merge) variant mirroring ``PrefillCudaGraphRunner``.
    """
    if not cases:
        raise ValueError("Expected at least one DenseAttentionCase")
    first = cases[0]
    max_bucket = max(buckets)
    fixture = build_dense_attention_fixture(
        testcase,
        first,
        head_dim=head_dim,
        hidden_size=hidden_size,
        max_context_len=max_context_len,
        dtype=dtype,
        kv_cache_dtype=kv_cache_dtype,
        device=device,
        disable_cuda_graph=False,
        runner_batch_size=req_slots,
    )
    backend = fixture.backend
    runner = fixture.runner
    module = fixture.actual_module
    backend.init_cuda_graph_state(max_bs=req_slots, max_num_tokens=max_bucket)

    static = _make_static_buffers(
        req_slots=req_slots,
        max_bucket=max_bucket,
        hidden_size=hidden_size,
        dtype=dtype,
        device=device,
    )
    # Use a dedicated scratch write slot during capture so capture writes stay
    # inside the allocated pool without colliding with replay slots.
    scratch_loc = runner.token_to_kv_pool.size - 1

    graphs: dict[tuple[int, bool], tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
    variant_flags = (True, False) if dual_variant else (False,)

    # Capture largest bucket first, matching PrefillCudaGraphRunner._capture_one_stream.
    for bucket in sorted(buckets, reverse=True):
        slot_lens = _capture_slot_lens(bucket, req_slots, max_context_len)
        starts = [0]
        for ln in slot_lens[:-1]:
            starts.append(starts[-1] + ln)

        for no_prefix_variant in variant_flags:
            static["seq_lens"].copy_(torch.tensor(slot_lens, device=device))
            static["extend_seq_lens"].copy_(torch.tensor(slot_lens, device=device))
            static["extend_prefix_lens"].zero_()
            static["extend_start_loc"].copy_(torch.tensor(starts, device=device))
            static["req_pool_indices"].copy_(torch.arange(req_slots, device=device))
            static["out_cache_loc"][:bucket].fill_(scratch_loc)
            static["positions"][:bucket].copy_(torch.arange(bucket, device=device))

            capture_batch = _make_graph_batch(
                runner=runner,
                static=static,
                req_slots=req_slots,
                bucket_tokens=bucket,
                seq_lens_cpu=slot_lens,
                prefix_lens_cpu=[0] * req_slots,
                extend_lens_cpu=slot_lens,
                full_cg_prefill_no_prefix=no_prefix_variant,
            )
            with torch.no_grad(), forward_context(ForwardContext(attn_backend=backend)):
                backend.init_forward_metadata_out_graph(capture_batch, in_capture=True)
                for _ in range(2):
                    module(static["hidden"][:bucket], capture_batch)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out_buf = module(static["hidden"][:bucket], capture_batch)
                torch.cuda.synchronize()
            graphs[(bucket, no_prefix_variant)] = (graph, out_buf)

    check_atol = DENSE_ATOL if atol is None else atol
    check_rtol = DENSE_RTOL if rtol is None else rtol

    for idx, case in enumerate(cases):
        with testcase.subTest(case=case.name):
            assert case.forward_mode.is_extend()
            assert case.batch_size <= req_slots
            bucket = _pad_to_bucket(case.num_input_tokens, buckets)
            seed = 4096 + idx * 31 + len(case.name)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

            prefix_hidden = [
                torch.randn(length, hidden_size, dtype=dtype, device=device)
                for length in case.prefix_lens
            ]
            input_hidden = torch.randn(
                case.num_input_tokens, hidden_size, dtype=dtype, device=device
            )
            loc_fn = make_loc_fn(
                "shuffled_pages",
                batch_size=case.batch_size,
                seq_lens=case.seq_lens,
                prefix_lens=case.prefix_lens,
                page_size=case.page_size,
                max_context_len=max_context_len,
                seed=seed,
            )

            # Populate prefix KV and run eager baseline on identical state.
            runner.req_to_token_pool.req_to_token.zero_()
            _populate_prefix_kv(
                module,
                case,
                runner,
                prefix_hidden,
                max_context_len=max_context_len,
                loc_fn=loc_fn,
            )
            eager_out_locs = []
            eager_starts = []
            pos_list = []
            offset = 0
            for req_idx, (p_len, e_len) in enumerate(
                zip(case.prefix_lens, case.extend_lens)
            ):
                eager_starts.append(offset)
                offset += e_len
                for tok in range(e_len):
                    loc = loc_fn(req_idx, p_len + tok)
                    runner.req_to_token_pool.req_to_token[req_idx, p_len + tok] = loc
                    eager_out_locs.append(loc)
                    pos_list.append(p_len + tok)

            eager_batch = ForwardBatch(
                forward_mode=ForwardMode.EXTEND,
                batch_size=case.batch_size,
                input_ids=torch.zeros(
                    (case.num_input_tokens,), dtype=torch.int64, device=device
                ),
                req_pool_indices=torch.arange(
                    case.batch_size, dtype=torch.int64, device=device
                ),
                seq_lens=torch.tensor(case.seq_lens, dtype=torch.int32, device=device),
                out_cache_loc=torch.tensor(
                    eager_out_locs, dtype=torch.int64, device=device
                ),
                seq_lens_sum=sum(case.seq_lens),
                seq_lens_cpu=torch.tensor(
                    case.seq_lens, dtype=torch.int32, device="cpu"
                ),
                positions=torch.tensor(pos_list, dtype=torch.int64, device=device),
                extend_num_tokens=case.num_input_tokens,
                extend_seq_lens=torch.tensor(
                    case.extend_lens, dtype=torch.int32, device=device
                ),
                extend_prefix_lens=torch.tensor(
                    case.prefix_lens, dtype=torch.int32, device=device
                ),
                extend_start_loc=torch.tensor(
                    eager_starts, dtype=torch.int32, device=device
                ),
                extend_seq_lens_cpu=list(case.extend_lens),
                extend_prefix_lens_cpu=list(case.prefix_lens),
            )
            runner.runner_ids.bind_own_plan(eager_batch)
            eager_fixture = SimpleNamespace(
                backend=backend,
                actual_module=module,
                input_hidden=input_hidden,
                forward_batch=eager_batch,
            )
            eager_out = run_dense_fixture_eager(eager_fixture).clone()

            # Reset KV pool prefix state so graph replay sees the exact same KV state.
            runner.req_to_token_pool.req_to_token.zero_()
            _populate_prefix_kv(
                module,
                case,
                runner,
                prefix_hidden,
                max_context_len=max_context_len,
                loc_fn=loc_fn,
            )
            for req_idx, (p_len, e_len) in enumerate(
                zip(case.prefix_lens, case.extend_lens)
            ):
                for tok in range(e_len):
                    runner.req_to_token_pool.req_to_token[req_idx, p_len + tok] = (
                        loc_fn(req_idx, p_len + tok)
                    )

            bs = case.batch_size
            num_toks = case.num_input_tokens
            static["hidden"][:bucket].zero_()
            static["hidden"][:num_toks].copy_(input_hidden)
            static["out_cache_loc"][:bucket].fill_(scratch_loc)
            static["out_cache_loc"][:num_toks].copy_(
                torch.tensor(eager_out_locs, dtype=torch.int64, device=device)
            )
            static["positions"][:bucket].zero_()
            static["positions"][:num_toks].copy_(
                torch.tensor(pos_list, dtype=torch.int64, device=device)
            )

            padded_seq_lens = list(case.seq_lens) + [0] * (req_slots - bs)
            padded_prefix_lens = list(case.prefix_lens) + [0] * (req_slots - bs)
            padded_extend_lens = list(case.extend_lens) + [0] * (req_slots - bs)
            padded_starts = list(eager_starts) + [num_toks] * (req_slots - bs)
            padded_req_ids = list(range(bs)) + [0] * (req_slots - bs)

            static["seq_lens"].copy_(torch.tensor(padded_seq_lens, device=device))
            static["extend_prefix_lens"].copy_(
                torch.tensor(padded_prefix_lens, device=device)
            )
            static["extend_seq_lens"].copy_(
                torch.tensor(padded_extend_lens, device=device)
            )
            static["extend_start_loc"].copy_(torch.tensor(padded_starts, device=device))
            static["req_pool_indices"].copy_(
                torch.tensor(padded_req_ids, device=device)
            )

            use_no_prefix_variant = (
                dual_variant and max(case.prefix_lens, default=0) == 0
            )
            replay_batch = _make_graph_batch(
                runner=runner,
                static=static,
                req_slots=req_slots,
                bucket_tokens=bucket,
                seq_lens_cpu=padded_seq_lens,
                prefix_lens_cpu=list(case.prefix_lens),
                extend_lens_cpu=list(case.extend_lens),
                full_cg_prefill_no_prefix=use_no_prefix_variant,
            )
            graph, out_buf = graphs[(bucket, use_no_prefix_variant)]
            with torch.no_grad(), forward_context(ForwardContext(attn_backend=backend)):
                backend.init_forward_metadata_out_graph(replay_batch, in_capture=False)
                graph.replay()
                torch.cuda.synchronize()
            actual = out_buf[:num_toks].clone()
            torch.testing.assert_close(
                actual, eager_out, atol=check_atol, rtol=check_rtol
            )

    return backend
