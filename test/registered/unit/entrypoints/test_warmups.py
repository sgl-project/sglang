"""Unit tests for `--warmups all` and context-length bounded prefill warmups."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from sglang.srt.entrypoints import warmup as warmup_mod
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeTokenizerManager:
    def __init__(
        self,
        *,
        context_len: int = 65536,
        max_req_input_len: int | None = None,
        reserved: int = 0,
        vocab_size: int = 151936,
        is_generation: bool = True,
    ):
        self.requests = []
        self.flush_count = 0
        self.is_generation = is_generation
        self.skip_tokenizer_init = False
        self.context_len = context_len
        self.num_reserved_tokens = reserved
        self.max_req_input_len = (
            context_len - 6 if max_req_input_len is None else max_req_input_len
        )
        self.model_config = SimpleNamespace(
            vocab_size=vocab_size, context_len=context_len
        )
        self.server_args = SimpleNamespace(
            grammar_backend="xgrammar",
            context_length=context_len,
            chunked_prefill_size=4096,
            max_prefill_tokens=16384,
            max_queued_requests=None,
        )
        self.tokenizer = SimpleNamespace(
            encode=MagicMock(return_value=[1, 2]),
            chat_template="{{ messages }}",
            apply_chat_template=MagicMock(return_value="Warmup."),
        )
        self.async_dynamic_batch_tokenizer = SimpleNamespace(
            encode=AsyncMock(return_value=[1, 2])
        )

    async def generate_request(self, req, request=None):
        n_in = len(req.input_ids) + self.num_reserved_tokens
        max_new = int((req.sampling_params or {}).get("max_new_tokens", 0) or 0)
        if n_in >= self.context_len or n_in + max_new > self.context_len:
            raise ValueError(f"{n_in=} + {max_new=} exceeds {self.context_len=}")
        if (
            self.max_req_input_len is not None
            and len(req.input_ids) > self.max_req_input_len
        ):
            raise ValueError(f"{len(req.input_ids)=} > {self.max_req_input_len=}")
        if any(not (0 <= tok < self.model_config.vocab_size) for tok in req.input_ids):
            raise ValueError("token id out of vocab range")
        if (
            req.return_logprob
            and req.top_logprobs_num is not None
            and req.top_logprobs_num > self.model_config.vocab_size
        ):
            raise ValueError("top_logprobs_num exceeds vocab_size")
        self.requests.append(req)
        yield {"text": "ok"}

    async def flush_cache(self, timeout_s=None):
        self.flush_count += 1
        return SimpleNamespace(success=True, message="")


def test_warmup_all_covers_all_paths_without_flushing_grammar_cache():
    tm = _FakeTokenizerManager(context_len=65536, max_req_input_len=40960)
    asyncio.run(warmup_mod.execute_warmups("null", ["all"], tm))

    lengths = [len(r.input_ids) for r in tm.requests if r.input_ids]
    assert max(lengths) == 32768
    assert {16, 32, 80, 128}.issubset(lengths)
    assert any(r.return_logprob and r.logprob_start_len == 0 for r in tm.requests)
    assert any(
        (r.sampling_params or {}).get("repetition_penalty") == 1.05 for r in tm.requests
    )
    assert any((r.sampling_params or {}).get("min_p") == 0.05 for r in tm.requests)
    assert any("json_schema" in (r.sampling_params or {}) for r in tm.requests)
    assert any("regex" in (r.sampling_params or {}) for r in tm.requests)
    tm.async_dynamic_batch_tokenizer.encode.assert_awaited_once()
    tm.tokenizer.apply_chat_template.assert_called_once()
    assert tm.flush_count == 0


@pytest.mark.parametrize(
    ("ctx", "unset_max_req", "res"),
    [
        (4096, True, 0),
        (512, False, 0),
        (64, False, 0),
        (24, False, 0),
        (8208, False, 48),
    ],
)
@pytest.mark.parametrize("name", ["all", "prefill_shapes"])
def test_warmups_never_exceed_small_context_length(ctx, unset_max_req, res, name):
    tm = _FakeTokenizerManager(context_len=ctx, reserved=res)
    if unset_max_req:
        tm.max_req_input_len = None
    asyncio.run(warmup_mod.execute_warmups("null", [name], tm))
    assert all(
        len(r.input_ids)
        + res
        + int((r.sampling_params or {}).get("max_new_tokens", 0) or 0)
        <= ctx
        for r in tm.requests
    )


def test_warmup_all_handles_tiny_vocab_and_non_generation_models():
    tiny_vocab_tm = _FakeTokenizerManager(context_len=128, vocab_size=3)
    asyncio.run(warmup_mod.execute_warmups("null", ["all"], tiny_vocab_tm))
    assert len(tiny_vocab_tm.requests) > 0

    embed_tm = _FakeTokenizerManager(context_len=512, is_generation=False)
    asyncio.run(warmup_mod.execute_warmups("null", ["all"], embed_tm))
    assert len(embed_tm.requests) == 0
    assert embed_tm.flush_count == 0
    embed_tm.async_dynamic_batch_tokenizer.encode.assert_awaited_once()


def test_warmup_all_respects_max_prefill_size_env(monkeypatch):
    monkeypatch.setenv("SGLANG_WARMUP_MAX_PREFILL_SIZE", "256")
    tm = _FakeTokenizerManager(context_len=65536, max_req_input_len=40960)
    asyncio.run(warmup_mod.execute_warmups("null", ["all"], tm))
    assert max(len(r.input_ids) for r in tm.requests) == 256


def test_warmup_all_skips_unsupported_speculative_features():
    tm = _FakeTokenizerManager(context_len=512)
    tm.server_args.speculative_algorithm = "DFLASH"
    orig_generate = tm.generate_request

    async def _dflash_generate(req, request=None):
        params = req.sampling_params or {}
        if params.get("min_p", 0) > 0:
            raise AssertionError("min_p should be skipped under speculative decoding")
        if params.get("repetition_penalty") is not None:
            raise ValueError("DFLASH megakernel does not support sampling penalties")
        if "json_schema" in params or "regex" in params:
            raise ValueError("Grammar decoding not supported")
        async for out in orig_generate(req, request):
            yield out

    tm.generate_request = _dflash_generate
    asyncio.run(warmup_mod.execute_warmups("null", ["all"], tm))
    assert len(tm.requests) > 0
    assert tm.flush_count == 0
    assert all((r.sampling_params or {}).get("min_p", 0) == 0 for r in tm.requests)


def test_warmup_all_skips_grammar_probes_on_decode():
    tm = _FakeTokenizerManager(context_len=512)
    orig_generate = tm.generate_request

    async def _decode_generate(req, request=None):
        params = req.sampling_params or {}
        if "json_schema" in params or "regex" in params:
            raise RuntimeError("500: fake handoff token rejected by grammar")
        async for out in orig_generate(req, request):
            yield out

    tm.generate_request = _decode_generate
    asyncio.run(warmup_mod.execute_warmups("decode", ["all"], tm))
    assert len(tm.requests) > 0
    assert all(
        "json_schema" not in (r.sampling_params or {})
        and "regex" not in (r.sampling_params or {})
        for r in tm.requests
    )


@pytest.mark.parametrize("name", ["all", "prefill_shapes"])
@pytest.mark.parametrize(
    ("mode", "reserve", "largest_probe"),
    [
        ("prefill", None, 12288),  # Bootstrap admits only 127 pages.
        ("decode", 512, 12288),
        ("decode", 256, 16384),  # Exact fit after the decode reserve.
        ("decode", 16640 - 127, 0),  # Less than one page left.
    ],
)
def test_pd_warmups_respect_queue_limits(name, mode, reserve, largest_probe):
    """A 16K probe can exceed bootstrap or wait forever for decode preallocation."""
    from sglang.srt.managers.scheduler import Scheduler

    tm = _FakeTokenizerManager(context_len=16390)
    scheduler = SimpleNamespace(
        disagg_prefill_bootstrap_queue=(
            SimpleNamespace(max_input_len=16256) if mode == "prefill" else None
        ),
        disagg_decode_prealloc_queue=(
            None
            if mode == "prefill"
            else SimpleNamespace(
                max_total_num_tokens=16640,
                num_reserved_decode_tokens=reserve,
                token_to_kv_pool_allocator=SimpleNamespace(
                    page_size=128, pools_share_memory=False
                ),
                _uses_swa_tail_prealloc=lambda: False,
            )
        ),
    )
    tm.pd_warmup_input_limit = Scheduler.pd_warmup_input_limit.fget(scheduler)
    asyncio.run(warmup_mod.execute_warmups(mode, [name], tm))
    assert max((len(r.input_ids) for r in tm.requests), default=0) == largest_probe


def _swa_allocator(full_capacity, swa_capacity, shared):
    import torch

    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang.test.unified_allocator_fixtures import build_test_unified_pools

    layers = dict(
        head_num=1,
        head_dim=8,
        swa_attention_layer_ids=[1],
        full_attention_layer_ids=[0],
    )
    if shared:
        return build_test_unified_pools(
            **layers,
            device="cpu",
            kv_cache_dtype=torch.float16,
            page_size=64,
            start_layer=0,
            end_layer=2,
            swa_head_num=1,
            swa_head_dim=8,
            full_max_total_num_tokens=full_capacity,
            swa_max_total_num_tokens=swa_capacity,
        ).token_to_kv_pool_allocator

    pool = dict(
        size=full_capacity,
        size_swa=swa_capacity,
        page_size=64,
        dtype=torch.float16,
        device="cpu",
    )
    return SWATokenToKVPoolAllocator(
        **pool, kvcache=SWAKVPool(**pool, **layers), need_sort=False
    )


@pytest.mark.parametrize("name", ["all", "prefill_shapes"])
@pytest.mark.parametrize(
    ("shared", "swa_capacity", "window", "radix", "expected_limit", "largest_probe"),
    [
        (False, 576, 512, True, 64, 64),  # The 80-token probe needs two pages.
        (False, 640, 512, True, 128, 128),
        (False, 640, 64, True, 16128, 12288),
        (False, 1088, 512, True, 16128, 12288),
        (False, 576, 512, False, 16128, 12288),  # No SWA reserve.
        (False, 575, 512, True, 0, 0),
        # The shared pool cannot fit 4608 full + 640 window tokens at 4096.
        # Even 3969 needs 4544 + 704 because its tail spans three pages.
        (True, 576, 127, True, 3968, 3072),
        (True, 704, 127, True, 4096, 4096),
        (True, 576, 127, False, 4096, 4096),
    ],
)
def test_pd_decode_warmups_respect_swa_pool_capacity(
    name, shared, swa_capacity, window, radix, expected_limit, largest_probe
):
    from sglang.srt.disaggregation.decode import DecodePreallocQueue
    from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
    from sglang.srt.runtime_context import get_context

    tm = _FakeTokenizerManager(context_len=16390)
    with get_context().override_server_args(
        device="cpu",
        disaggregation_mode="decode",
        disaggregation_decode_enable_radix_cache=radix,
        disable_radix_cache=not radix,
    ):
        full_capacity = 4608 if shared else 16640
        allocator = _swa_allocator(full_capacity, swa_capacity, shared)
        storage = kv_storage_of(SimpleNamespace(holds_state_slots=False), allocator)
        storage.bind_window_retention(window, None)
        queue = SimpleNamespace(
            max_total_num_tokens=full_capacity,
            num_reserved_decode_tokens=512,
            token_to_kv_pool_allocator=allocator,
            _uses_swa_tail_prealloc=lambda: True,
            _window_tails=lambda length: storage.window_tails(
                length, keep_insert_boundary=radix
            ),
        )
        tm.pd_warmup_input_limit = warmup_mod.decode_warmup_input_limit(queue)
        assert tm.pd_warmup_input_limit == expected_limit
        asyncio.run(warmup_mod.execute_warmups("decode", [name], tm))
        assert max((len(r.input_ids) for r in tm.requests), default=0) == largest_probe
        for probe in tm.requests:
            req = SimpleNamespace(origin_input_ids=probe.input_ids, output_ids=[])
            full, windows = DecodePreallocQueue._prealloc_required(queue, req)
            if shared:
                assert allocator.prealloc_ceiling_fits(KVDemand(full, windows))
            else:
                assert max(windows.values()) <= swa_capacity


def test_warmup_all_keeps_short_probes_with_a_short_context():
    # The context limit alone bounds the short probes, whatever the page size.
    tm = _FakeTokenizerManager(context_len=256)
    asyncio.run(warmup_mod.execute_warmups("prefill", ["all"], tm))
    assert any(len(r.input_ids) == 32 for r in tm.requests)


def test_warmup_all_avoids_concurrent_gather_when_max_queued_requests_is_one():
    tm = _FakeTokenizerManager(context_len=512)
    tm.server_args.max_queued_requests = 1
    orig_generate = tm.generate_request
    in_flight = 0

    async def _single_queue_generate(req, request=None):
        nonlocal in_flight
        in_flight += 1
        try:
            await asyncio.sleep(0)
            if in_flight > 1:
                raise RuntimeError("503: The request queue is full.")
            async for out in orig_generate(req, request):
                yield out
        finally:
            in_flight -= 1

    tm.generate_request = _single_queue_generate
    asyncio.run(warmup_mod.execute_warmups("null", ["all"], tm))
    assert len(tm.requests) > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
