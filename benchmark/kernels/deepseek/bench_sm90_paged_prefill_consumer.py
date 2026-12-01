"""Benchmark fresh and reused Hopper paged prefill consumers from the repository root."""

import argparse
import hashlib
import importlib.util
import json
import random
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
from sglang.srt.layers.attention.dsv4.v41_indexer import dense_blocks, scoring
from sglang.srt.layers.attention.dsv4.v41_indexer.types import PrefillInputs
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4IndexerPool


def load_fixture():
    path = Path("test/registered/kernels/ops/attention/test_dense_prefill_indexer.py")
    spec = importlib.util.spec_from_file_location("dense_fixture", path)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    return fixture


def timed(fn):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def measure(rows, context, rounds, seed):
    fixture = load_fixture()
    fixture_inputs = fixture.make_inputs([(rows, context)], seed=seed)
    k, sf = fixture_inputs["kv"]
    # CUDA FP4 index pool stores payload then scales in every physical page.
    p = 64
    buffer = torch.cat(
        (
            k.view(torch.uint8).reshape(-1, p * 64),
            sf.view(torch.uint8).reshape(-1, p * 4),
        ),
        dim=1,
    )
    pool = SimpleNamespace(
        use_fp4_indexer=True,
        start_layer=0,
        page_size=p,
        index_k_with_scale_buffer=[buffer],
    )
    source = SimpleNamespace(
        source_layer_of=lambda layer: 0,
        get_low_ratio_index_k_fp4=lambda layer, slots: (
            DeepSeekV4IndexerPool.get_index_k_fp4(pool, 0, slots)
        ),
        get_low_ratio_index_k_dequant=lambda layer, slots: (
            DeepSeekV4IndexerPool.get_index_k_dequant(pool, 0, slots)
        ),
    )
    packed_q = []
    bf16_q = []
    for i in range(4):
        q = torch.randn(rows * 32, 128, device="cuda", dtype=torch.bfloat16)
        payload, scales = fixture.quantize_fp4_indexer_tensor(q, rne=True)
        packed_q.append(
            (
                payload.view(rows, 32, 64),
                scales.view(rows, 32),
                torch.rand(rows, 32, device="cuda"),
            )
        )
        bf16_q.append(
            fixture.dequant_fp4(payload, scales).view(rows, 32, 128).bfloat16()
        )
    active = 0
    # Both paths start with already projected, numerically identical Q and weights.
    indexer = SimpleNamespace(
        index_topk=512,
        queries=lambda *_: bf16_q[active],
        head_weights=lambda *_: packed_q[active][2],
        scores=lambda *args: DeepseekV41Indexer.scores(None, *args),
    )
    raw = torch.empty(rows, 512, device="cuda", dtype=torch.int32)
    data = fixture.prefill_data(fixture_inputs)
    inputs = PrefillInputs(
        indexer=indexer,
        layer_id=0,
        compress_ratio=1,
        freqs_cis=torch.empty((context, 0), device="cuda"),
        x=torch.empty((rows, 0), device="cuda"),
        q_lora=torch.empty((rows, 0), device="cuda"),
        positions=data.compress_lens.long() - 1,
        req_rows=None,
        req_pool_indices=torch.arange(1, device="cuda"),
        k_slots=data.k_slots,
        index_plans={},
        paged_index_k_caches={},
        kv_page_table=torch.empty(0, device="cuda"),
        seq_lens_cpu=[context],
        rows_per_request=[rows],
        rows_per_request_device=torch.tensor([rows], device="cuda", dtype=torch.int32),
        out_raw_indices=raw,
        out_page_indices=torch.empty_like(raw),
    )
    candidate_count = 2048
    blocks = torch.rand(rows, context // 8, device="cuda").topk(candidate_count).indices
    blocks = blocks.sort(dim=1).values.int().contiguous()
    published = dense_blocks.BlockIds(blocks=blocks, rows_per_request=[rows])
    backend = dense_blocks.DenseBlocksBackend(
        token_to_kv_pool=source,
        req_to_token=torch.empty(0, device="cuda"),
        candidate_topk_blocks=candidate_count,
        candidate_block_size=8,
        use_deep_gemm_publish=True,
        use_deep_gemm_consume=False,
        use_sm90_deep_gemm_consume=True,
    )

    def reset():
        inputs.paged_index_k_caches.clear()
        published.sm90_page_map = None

    def run(path, count):
        nonlocal active
        backend.use_sm90_deep_gemm_consume = path == "paged"
        for active in range(count):
            backend.consume_prefill(inputs, published)

    saved = scoring._index_q_and_weights
    scoring._index_q_and_weights = lambda **_: packed_q[active]
    try:
        for _ in range(5):
            for path in ("torch", "paged"):
                reset()
                run(path, 4)
        torch.cuda.synchronize()
        mechanisms = {}
        for mode in ("cold", "keys_cached", "both_cached"):
            times = []
            for _ in range(rounds):
                reset()
                if mode != "cold":
                    run("paged", 1)
                    if mode == "keys_cached":
                        published.sm90_page_map = None
                torch.cuda.synchronize()
                times.append(timed(lambda: run("paged", 1)))
            mechanisms[mode] = times

        # Isolate the two constructors with the same warmed allocator and inputs.
        # Their times need not sum to the whole consumer's elapsed time.
        active = 0
        prepared = scoring.get_deep_gemm_prefill_data(inputs)
        cached_k = backend._sm90_paged_k_cache(inputs, prepared, 0)
        builders = {
            "build_k": lambda: backend._sm90_paged_k_cache(inputs, prepared, 0),
            "build_map": lambda: backend._sm90_paged_candidate_map(
                inputs, prepared, blocks, cached_k.request_page_starts
            ),
        }
        for name, build in builders.items():
            build()
            torch.cuda.synchronize()
            mechanisms[name] = [timed(build) for _ in range(rounds)]

        timings = {}
        cases = [(path, n) for path in ("paged", "torch") for n in range(1, 5)]
        rng = random.Random(seed)
        for _ in range(rounds):
            rng.shuffle(cases)
            for path, n in cases:
                reset()
                elapsed = timed(lambda: run(path, n))
                timings.setdefault(f"{path}_{n}", []).append(elapsed)
        reset()
        run("torch", 1)
        reference = raw.clone()
        run("paged", 1)
        assert published.sm90_page_map is not None and inputs.paged_index_k_caches
        member = torch.zeros((rows, context // 8), dtype=torch.bool, device="cuda")
        member.scatter_(1, blocks.long(), True)
        for selected in (reference, raw):
            assert ((selected >= 0) & (selected < data.compress_lens[:, None])).all()
            assert member.gather(1, selected.long() // 8).all()
            assert (selected.sort(dim=1).values.diff(dim=1) > 0).all()
        assert torch.equal(raw, inputs.out_page_indices)
        hits = torch.zeros(rows, context, dtype=torch.bool, device="cuda")
        hits.scatter_(1, reference.long(), True)
        overlap = hits.gather(1, raw.long()).float().mean().item()
        digest = hashlib.sha256()
        score_digest = hashlib.sha256()
        cached_outputs = []
        checked = []
        select = dense_blocks._select_candidate_positions

        def check_selection(logits, positions, lens, starts, out):
            select(logits, positions, lens, starts, out)
            # The selection kernel may emit the same top-k in a different order,
            # and any tied cutoff position is legal. Check actual score values.
            columns = torch.arange(logits.shape[1], device=logits.device)
            valid = columns[None, :] < lens[:, None]
            scores = logits.masked_fill(~valid, -torch.inf)
            expected = scores.topk(out.size(1), dim=1).values
            by_position = scores.new_full((rows, context), -torch.inf)
            logical = (positions + starts[:, None]).long()
            row_ids = torch.arange(rows, device=logits.device)[:, None].expand_as(
                logical
            )
            by_position[row_ids[valid], logical[valid]] = scores[valid]
            actual = (
                by_position.gather(1, out.long()).sort(dim=1, descending=True).values
            )
            assert torch.equal(actual, expected), (
                "selected values differ from exact top-k"
            )
            assert (out.sort(dim=1).values.diff(dim=1) > 0).all()
            checked.append(expected)

        dense_blocks._select_candidate_positions = check_selection
        try:
            for active in range(4):
                backend.consume_prefill(inputs, published)
                cached_outputs.append(raw.sort(dim=1).values)
            set_differences = 0
            for active, cached in enumerate(cached_outputs):
                reset()
                backend.consume_prefill(inputs, published)
                sorted_cold = raw.sort(dim=1).values
                set_differences += int((sorted_cold != cached).any(dim=1).sum().item())
                assert torch.equal(checked[active], checked[active + 4])
                digest.update(cached.cpu().numpy().tobytes())
                score_digest.update(checked[active].cpu().numpy().tobytes())
        finally:
            dense_blocks._select_candidate_positions = select
        samples = {**mechanisms, **timings}
        return dict(
            rows=rows,
            context=context,
            seed=seed,
            overlap=overlap,
            selected_sha256=digest.hexdigest(),
            selected_scores_sha256=score_digest.hexdigest(),
            tied_set_changes=set_differences,
            median_ms={k: statistics.median(v) for k, v in samples.items()},
            samples_ms=samples,
        )
    finally:
        scoring._index_q_and_weights = saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    with torch.inference_mode():
        for rows, context in ((64, 32768), (128, 65536)):
            print(
                json.dumps(measure(rows, context, args.rounds, args.seed)), flush=True
            )
