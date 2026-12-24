#!/usr/bin/env python3
"""Layer-group planning test: transfer.layers_per_group = N layers per wire
envelope.

Checks, on the Qwen3 geometry (28 layers x 8 kv-heads x 128 head-dim x bf16
= 2048 B per token per layer):

  N=0  legacy: one envelope per (component, dst_rank) holding all 28 layers,
       descriptor layer_id = LAYER_ALL, layer_count = 28
  N=4  seven groups per component, ascending contiguous runs
       [0..3]..[24..27], group payload = 4 x covered x 2048
  N=5  uneven tail: six groups, the last holding layers [25..27]
  byte invariance: sum of group payloads equals the legacy single payload
  FLAG_LAST stays chunk-level: every group of the last chunk carries it
  _build_rings: page shrinks to one group's payload; slot count below
  ceil(28/N) fails closed
"""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))  # repo python/

from sglang.srt.disaggregation.codec.adapters import plan_chunk_frames
from sglang.srt.disaggregation.codec.adapters.qwen3 import Qwen3Adapter
from sglang.srt.disaggregation.codec.session import (
    CodecSessionConfig,
    _build_rings,
)
from sglang.srt.disaggregation.codec.spi import ComponentId

TEXT_CONFIG = {
    "num_hidden_layers": 28,
    "num_key_value_heads": 8,
    "head_dim": 128,
}
PER_TOKEN = 8 * 128 * 2          # 2048 B per token per layer per component
BLOCK = 1536
PAGE = 16
CONTRACT_HASH = b"\x11" * 16

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def plan(layers_per_group, position_start=0, position_end=1536,
         last_chunk=False, dst_tp=1):
    return plan_chunk_frames(
        Qwen3Adapter(), TEXT_CONFIG, src_tp=1, dst_tp=dst_tp,
        position_start=position_start, position_end=position_end,
        last_chunk=last_chunk, epoch=1, codec_id=7, src_rank=0,
        block_tokens=BLOCK, contract_hash=CONTRACT_HASH,
        native_page_size=PAGE, layers_per_group=layers_per_group,
    )


def legacy_rings_config():
    return CodecSessionConfig(
        model_profile="qwen3", chunk_tokens=1536, block_tokens=BLOCK,
        ring_slots={"plain_k": 2, "plain_v": 2}, layers_per_group=0,
    )


def group_rings_config(slots):
    return CodecSessionConfig(
        model_profile="qwen3", chunk_tokens=1536, block_tokens=BLOCK,
        ring_slots={"plain_k": slots, "plain_v": slots}, layers_per_group=4,
    )


def main() -> int:
    covered = ((1536 + PAGE - 1) // PAGE - 0 // PAGE) * PAGE   # 1536

    # ---- legacy N=0 -------------------------------------------------------
    msgs = plan(0)
    check("legacy: one message per component",
          len(msgs) == 2 and {m.descriptor.component for m in msgs} ==
          {ComponentId.PLAIN_K, ComponentId.PLAIN_V}, f"{len(msgs)} msgs")
    k = next(m for m in msgs if m.descriptor.component == ComponentId.PLAIN_K)
    check("legacy: LAYER_ALL + count 28 + whole payload",
          int(k.descriptor.layer_count) == 28
          and k.payload_bytes == 28 * covered * PER_TOKEN
          and len(k.frames) == 28
          and k.offsets[0] == 0
          and k.offsets[-1] + k.frames[-1].payload_bytes == k.payload_bytes,
          f"{k.payload_bytes}B")
    check("legacy: no FLAG_LAST mid-chunk",
          not (k.flags & 1))

    # ---- N=4 --------------------------------------------------------------
    msgs4 = plan(4)
    check("N=4: 14 messages (7 groups x 2 components)", len(msgs4) == 14,
          f"{len(msgs4)} msgs")
    ks = [m for m in msgs4 if m.descriptor.component == ComponentId.PLAIN_K]
    runs = [(int(m.descriptor.layer_id), int(m.descriptor.layer_count))
            for m in ks]
    expect = [(i, 4) for i in range(0, 28, 4)]
    check("N=4: ascending contiguous runs of 4", runs == expect, f"{runs}")
    check("N=4: group payload 4 x covered x per-token",
          all(m.payload_bytes == 4 * covered * PER_TOKEN for m in ks),
          f"{ks[0].payload_bytes}B")
    check("N=4: byte invariance vs legacy",
          sum(m.payload_bytes for m in ks) == k.payload_bytes)
    frames = [f for m in ks for f in m.frames]
    check("N=4: frame layer ids cover 0..27 in order",
          [int(f.descriptor.layer_id) for f in frames] == list(range(28)))

    # ---- chunk-level flags ------------------------------------------------
    last = plan(4, last_chunk=True)
    check("N=4 last chunk: every group carries FLAG_LAST",
          all(m.flags & 1 for m in last), f"{[hex(m.flags) for m in last]}")
    mid = plan(4, last_chunk=False)
    check("N=4 mid chunk: no group carries FLAG_LAST",
          all(not (m.flags & 1) for m in mid))

    # ---- uneven tail N=5 --------------------------------------------------
    msgs5 = plan(5, position_start=0, position_end=PAGE)  # small chunk, fast
    vs = [m for m in msgs5 if m.descriptor.component == ComponentId.PLAIN_V]
    runs5 = [(int(m.descriptor.layer_id), int(m.descriptor.layer_count))
             for m in vs]
    check("N=5: six groups with short tail",
          runs5 == [(0, 5), (5, 5), (10, 5), (15, 5), (20, 5), (25, 3)],
          f"{runs5}")

    # ---- dst_tp routing ---------------------------------------------------
    msgs_d2 = plan(4, dst_tp=2)
    check("N=4 dst_tp=2: 28 messages (7 groups x 2 comps x 2 dsts)",
          len(msgs_d2) == 28, f"{len(msgs_d2)} msgs")

    # ---- page-cover alignment --------------------------------------------
    try:
        plan(4, position_start=PAGE // 2, position_end=PAGE)
        check("unaligned chunk start rejected", False)
    except ValueError:
        check("unaligned chunk start rejected", True)

    # ---- negative group size ----------------------------------------------
    try:
        plan(-1)
        check("negative layers_per_group rejected", False)
    except ValueError:
        check("negative layers_per_group rejected", True)

    # ---- ring sizing ------------------------------------------------------
    rings0, _, _ = _build_rings(Qwen3Adapter(), TEXT_CONFIG,
                                legacy_rings_config(),
                                Qwen3Adapter().components(TEXT_CONFIG, 1),
                                types.SimpleNamespace(max_frame_bytes=0))
    whole = 28 * 1536 * PER_TOKEN + 64
    check("legacy rings: chunk-sized page",
          rings0[ComponentId.PLAIN_K] == (2, whole),
          f"{rings0[ComponentId.PLAIN_K]}")

    rings4, _, _ = _build_rings(Qwen3Adapter(), TEXT_CONFIG,
                                group_rings_config(16),
                                Qwen3Adapter().components(TEXT_CONFIG, 1),
                                types.SimpleNamespace(max_frame_bytes=0))
    group = 4 * 1536 * PER_TOKEN + 64
    check("N=4 rings: group-sized page",
          rings4[ComponentId.PLAIN_K] == (16, group),
          f"{rings4[ComponentId.PLAIN_K]}")

    try:
        _build_rings(Qwen3Adapter(), TEXT_CONFIG, group_rings_config(2),
                     Qwen3Adapter().components(TEXT_CONFIG, 1),
                     types.SimpleNamespace(max_frame_bytes=0))
        check("N=4 with 2 slots fails closed", False)
    except ValueError as e:
        check("N=4 with 2 slots fails closed", "7 ring slots" in str(e),
              str(e)[:90])

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED: {FAILS}")
        return 1
    print("all layer-group checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
