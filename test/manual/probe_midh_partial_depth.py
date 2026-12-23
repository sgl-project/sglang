#!/usr/bin/env python3
"""Probe mid-h cost: slot-boundary vs deep-partial (T=4096, CP=1)."""

from __future__ import annotations

import importlib.util
import statistics
from pathlib import Path

import torch

from sglang.srt.layers.cp.base import init_cp_strategy
from sglang.srt.layers.cp.kda_kcp import flash_kda_kcp_available

_bench = Path(__file__).resolve().parent / "bench_kcp_track_sbase_tax.py"
_spec = importlib.util.spec_from_file_location("bench_kcp_track_sbase_tax", _bench)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
_cuda_time_ms = _mod._cuda_time_ms
_fmt = _mod._fmt
_install_parallel = _mod._install_parallel
_make_backend = _mod._make_backend
_make_batch = _mod._make_batch
_make_layer = _mod._make_layer
_restore_parallel = _mod._restore_parallel


def main():
    assert flash_kda_kcp_available()
    T, H, D = 4096, 16, 128
    device = torch.device("cuda")
    orig = _install_parallel(1, 0)
    init_cp_strategy(enable_prefill_cp=True, cp_size=1, cp_strategy="zigzag")
    layer = _make_layer(H, D, device)
    slots = torch.tensor([0], device=device, dtype=torch.int32)
    dim = layer.q_dim + layer.k_dim + layer.v_dim
    mixed = torch.randn(T, dim, device=device, dtype=torch.bfloat16) * 0.02
    a = torch.randn(1, T, H * D, device=device, dtype=torch.bfloat16) * 0.02
    b = torch.rand(1, T, H, device=device, dtype=torch.bfloat16)

    backend0, state0 = _make_backend(layer, slots, T, track=False, aligned_len=0)
    batch0 = _make_batch(T, device, prefix=0, aligned_len=0)

    def run0():
        state0.temporal.zero_()
        state0.conv[0].zero_()
        return backend0._forward_extend_zigzag_kcp(layer, batch0, mixed, a, b)

    run0()
    t0 = _cuda_time_ms(run0, warmup=3, iters=10)
    med0 = statistics.median(t0)
    print(f"no-track                 {_fmt(t0)}")

    # CP1: early=2048, late=2048. aligned=2048 → pure slot fold, no partial.
    for al in [2048, 2050, 3072, 4095]:
        backend, state = _make_backend(layer, slots, T, track=True, aligned_len=al)
        batch = _make_batch(T, device, prefix=0, aligned_len=al)

        def run():
            state.temporal.zero_()
            state.conv[0].zero_()
            return backend._forward_extend_zigzag_kcp(layer, batch, mixed, a, b)

        run()
        times = _cuda_time_ms(run, warmup=3, iters=10)
        med = statistics.median(times)
        partial = max(al - 2048, 0) if al > 2048 else 0
        kind = "boundary" if al == 2048 else f"partial={partial}"
        print(f"aligned={al:4d} ({kind:12s}) {_fmt(times)}  delta={med - med0:+.3f}ms")

    _restore_parallel(*orig)


if __name__ == "__main__":
    main()
