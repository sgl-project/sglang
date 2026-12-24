# SPDX-License-Identifier: Apache-2.0
"""Causal TP4 prefill partitions and the staggered SDMA rendezvous."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from copy import copy
from threading import Event

import torch

MIN_BATCH = 2048  # The prefill graph covers what is below.
MAX_BATCH = 32768
ALIGN = 4 * 32  # Every TP rank needs whole 32-row UE8M0 groups.


def partitions(tokens: int, paired: bool) -> tuple[slice, ...]:
    if not MIN_BATCH <= tokens <= MAX_BATCH:
        return ()
    if not paired or tokens < 16384:
        return (slice(0, tokens),)
    # Keep the first lane aligned. Only the trailing lane may pad.
    cut = (tokens // 2 + ALIGN - 1) // ALIGN * ALIGN
    return slice(0, cut), slice(cut, tokens)


def can_split(fb, tokens: int) -> bool:
    """Decline before any handoff unless both lanes can rebuild causal lengths."""
    ext, seq = fb.extend_seq_lens_cpu, fb.seq_lens_cpu
    if (
        not ext
        or seq is None
        or seq.device.type != "cpu"
        or seq.shape != (len(ext),)
        or fb.req_pool_indices is None
        or fb.req_pool_indices.numel() < len(ext)
        or fb.out_cache_loc is None
        or fb.out_cache_loc.numel() < tokens
        or fb.extend_seq_lens is None
        or sum(ext) != tokens
    ):
        return False
    prefix = fb.extend_prefix_lens_cpu
    if prefix is not None and len(prefix) != len(ext):
        return False
    return all(
        0 <= q <= s and (prefix is None or prefix[i] == s - q)
        for i, (q, s) in enumerate(zip(ext, seq.tolist()))
    )


def split_batches(fb, cuts):
    """A request spanning the cut sees lane 0's new tokens as lane 1's prefix."""
    device = fb.out_cache_loc.device

    def tensor(values, dtype):
        return torch.tensor(
            values, dtype=dtype, device="cpu", pin_memory=device.type == "cuda"
        ).to(device, non_blocking=True)

    lengths = list(zip(fb.extend_seq_lens_cpu, fb.seq_lens_cpu.tolist(), strict=True))
    batches = []
    for cut in cuts:
        indices, ext, seq = [], [], []
        start = 0
        for i, (q, s) in enumerate(lengths):
            end = start + q
            lo, hi = max(start, cut.start), min(end, cut.stop)
            if lo < hi:
                indices.append(i)
                ext.append(hi - lo)
                seq.append(s - (end - hi))
            start = end
        prefix = [s - q for s, q in zip(seq, ext, strict=True)]
        sub = copy(fb)
        sub.batch_size = len(ext)
        sub.extend_num_tokens = cut.stop - cut.start
        sub.out_cache_loc = fb.out_cache_loc[cut].contiguous()
        sub.req_pool_indices = fb.req_pool_indices.index_select(
            0, tensor(indices, torch.int64)
        )
        sub.seq_lens_sum = sum(seq)
        sub.seq_lens_cpu = torch.tensor(seq, dtype=fb.seq_lens_cpu.dtype, device="cpu")
        sub.seq_lens = tensor(seq, fb.seq_lens.dtype)
        sub.extend_seq_lens_cpu = ext
        sub.extend_seq_lens = tensor(ext, fb.extend_seq_lens.dtype)
        sub.extend_prefix_lens_cpu = prefix
        sub.extend_prefix_lens = tensor(
            prefix,
            fb.seq_lens.dtype
            if fb.extend_prefix_lens is None
            else fb.extend_prefix_lens.dtype,
        )
        sub.minimax_m3_precached_sparse_layers = set()
        batches.append(sub)
    return tuple(batches)


class Pair:
    """Interleave two producers on the same stream, yielding at SDMA boundaries."""

    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="m31-sdma")

    def close(self):
        self._pool.shutdown(wait=True)

    def run(self, fn):
        resume = [Event(), Event()]
        yielded = [Event(), Event()]
        done = [False, False]
        phases = [0, 0]
        errors = []

        def worker(i):
            def start():
                if not resume[i].wait(timeout=120):
                    raise TimeoutError(f"SDMA lane {i} did not resume")
                resume[i].clear()
                if errors:
                    raise RuntimeError("SDMA partner failed") from errors[0]

            def switch():
                phases[i] += 1
                yielded[i].set()
                start()

            try:
                start()
                return fn(i, switch)
            except BaseException as exc:
                errors.append(exc)
            finally:
                done[i] = True
                yielded[i].set()

        workers = []
        try:
            for i in range(2):
                workers.append(self._pool.submit(copy_context().run, worker, i))
            step = 0
            while not all(done) and not errors:
                # The second lane must trail by two phases so its attention
                # can read the first lane's KV writes for a shared request.
                for i in range(2):
                    if (i == 1 and step < 2) or done[i]:
                        continue
                    yielded[i].clear()
                    resume[i].set()
                    if not yielded[i].wait(timeout=120):
                        raise TimeoutError(f"SDMA lane {i} timed out at step {step}")
                    if errors:
                        break
                step += 1
        except BaseException as exc:
            errors.append(exc)
        finally:
            for event in resume:
                event.set()
            results = tuple(worker.result() for worker in workers)
        if errors:
            raise errors[0]
        if phases[0] != phases[1]:
            raise RuntimeError(f"SDMA lanes have different phase counts: {phases}")
        return results
