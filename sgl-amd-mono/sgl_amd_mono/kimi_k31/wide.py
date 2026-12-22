# SPDX-License-Identifier: Apache-2.0
"""Wide-row verify steps (R requests x L rows, R >= 2, L = the server's draft tokens,
5, 6 or 8) on the layer launch (``gfx950/layer.py``), eager v0.

A step walks the layers as SGLang's backbone does, except for every run of covered
layers (KDA attention + latent MoE: all but layer 0, which has a dense MLP, and the
DSA layers), which go launch by launch:

    enter    after a DSA layer (MoE on the merged front): SGLang runs that layer up
             to its MoE's TP partials and the first launch runs its tail (t1 on);
             else the stream after the previous layer, folded to the full prefix.
             The bank -> this rank's column slices
    layer i  launch i (MoE tail of i - 1 unless it starts the run; restart on a
             block-write layer; DSpark capture of i - 1 when asked; reads the conv
             state from SGLang's cache by slot and writes the verify windows for
             SGLang's accept) -> a written bank row gathered into SGLang's bank
             -> SGLang's routed experts on the launch's latent and router logits
    leave    the last layer's MoE tail on SGLang (``_column_split_tail``), this rank's
             prefix columns added into its shared columns before the tail's all-reduce
             -> the stream the next standard layer reads

The column-sharded state lives only inside a run, so the standard layers see exactly
what they see today. Rows are padded to a bucket (padded requests have no KDA
state: slot -1).
"""

import contextlib
import os

import torch

# The SGLang names this module reads (test/unit/test_contract.py).
SGLANG_READS = {
    "srt/runtime_context.py": ("get_spec",),
    "srt/models/kimi_k3.py": (
        "KimiK3MoE",
        "AuxHiddenStateList",
        "_cdiv",
        # the routed experts the launch's top-k / sort feed (_routed, _experts)
        "_forward_routed",
        "_route_quant_fuse_eligible",
        "_hip",
        # DSA layers stop before o_proj for dsa_post
        "forward_pre_o_proj",
        "use_output_gate",
        "mlp_res_norm",
        "mlp_res_proj",
        "prev_valid_blocks",
    ),
    "srt/layers/layer_boundary/__init__.py": (
        "AttentionInputs",
        "get_attn_tp_context",
    ),
    "srt/layers/layer_boundary/adapters/attention.py": (
        "set_attn_inputs",
        "clear_attn_inputs",
    ),
    "srt/models/deepseek_v2.py": ("prepare_qkv_latent",),
    "srt/layers/activation.py": ("SituAndMul", "beta", "linear_beta"),
    # the new dev_amd moved KimiK3MoE's ROCm paths into kimi_k3_amd
    # NextAttnRead.max_tokens: the row cap of SGLang's column tail, which
    # _column_exit must not exceed
    "srt/models/kimi_k3_amd/moe.py": (
        "max_tokens",
        "_vector_aligned",
        "_forward_shared_casting_routed",
        # read off KimiK3MoE._hip (_tail_front, _column_exit, _exit_stream)
        "next_attn_read",
        "_defer_routed_cast_eligible",
        "_fused_latent_tail_eligible",
        "_column_tail_and_next_read",
        "_column_split_tail",
        # KimiK3MoE._hip's A8W4 routed path (KimiK3MoE._forward_routed_a8w4
        # until sglang#51369 composed the gfx950 paths into KimiK3MoEHip)
        "forward_routed_a8w4",
    ),
    # _launch_topk_ok: when SGLang's top-k post-processing is a no-op
    "srt/environ.py": (
        "envs",
        "SGLANG_SIMULATE_UNIFORM_EXPERTS",
        "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS",
    ),
    "srt/layers/moe/__init__.py": ("get_moe_a2a_backend",),
    "srt/layers/moe/topk.py": (
        "TopKOutputFormat",
        "is_expert_remapping_enabled",
        "build_precomputed_topk_output",
        "num_shared_topk_slots",
        "waterfill_balancer",
        "enable_waterfill",
    ),
    # _experts: the routed experts on the launch's top-k / sort
    "srt/layers/zero_copy_context.py": ("set_moe_output",),
    "srt/layers/moe/route_quant_handoff.py": ("stage", "clear"),
    "srt/layers/attn_residual_hip.py": ("gather_covers",),
    "srt/layers/attention/linear/utils.py": (
        "select_verify_intermediate_state_indices",
    ),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/layers/layer_boundary/residual/batch.py": (
        "written_residual",
        "final_norm",
        "fold",
        "set_written",
        "start",
    ),
    # re-exported by srt/distributed/__init__.py
    "srt/distributed/communication_op.py": (
        "tensor_model_parallel_all_reduce",
        "tensor_model_parallel_all_gather",
    ),
    "srt/utils/common.py": ("BumpAllocator",),
    # the layer's place in the state pool
    "srt/layers/attention/hybrid_linear_attn_backend.py": ("state_layer",),
    "srt/mem_cache/kv/router.py": ("view_layer_id",),
    # the non-ReplaySSM state (per-token snapshots) and the host-only request ring
    "srt/mem_cache/memory_pool.py": ("intermediate_ssm", "replayssm_request_ring"),
}

TP, H, SL, E, NF, LAT, KO, SI = 8, 7168, 896, 896, 2096, 3584, 1536, 768
# Requests a bucket holds. The launch's sort serves only a step that fills its bucket (else aiter runs its
# own sort on every MoE layer), so every request count up to 32 is a bucket.
REQ_BUCKETS = (*range(2, 33), *range(36, 61, 4))
SUPPORTED_L = (5, 6, 8)
BUCKETS = tuple(8 * r for r in REQ_BUCKETS)
CFGS = {  # rows -> (up, in_proj, o_proj, front, shared down): bm:bn:wm:wn:ks; a bucket of b rows takes
    # the smallest key >= b (the largest key past them all), then the *_ROW_RANGES overrides below
    16: (
        "16:128:1:8:8",
        "16:128:1:8:4",
        "16:128:1:8:4",
        "16:128:1:8:8",
        "16:128:1:8:1",
    ),
    32: (
        "32:128:2:4:8",
        "32:128:2:4:4",
        "32:128:2:4:2",
        "32:128:2:4:8",
        "32:128:2:4:1",
    ),
    64: ("64:128:2:4:8", "64:128:2:4:4", "64:64:2:4:2", "64:128:2:4:8", "64:64:2:4:1"),
    128: (
        "128:32:4:2:8",
        "128:128:2:4:4",
        "64:64:2:4:1",
        "128:128:2:4:8",
        "64:64:2:4:1",
    ),
    256: (
        "128:32:4:2:8",
        "128:128:2:4:4",
        "128:64:2:4:1",
        "128:128:2:4:8",
        "128:64:2:4:1",
    ),
    384: (
        "128:32:4:2:4",
        "192:128:4:2:2",
        "192:64:4:2:1",
        "128:128:2:4:4",
        "128:64:2:4:1",
    ),
}
# Sorted (lo, hi, cfg) row ranges overriding CFGS where its tiles need a second BLOCKS round or pad a row tile past b.
# They keep all five tile stages in one round at every row count up to max(SUPPORTED_L) x REQ_BUCKETS[-1] (unit
# tested): 256's up takes 448 tasks anywhere in 129 .. 256 rows and 384's up and shared down 336 in 257 .. 384, so
# their ranges span those whole; past 384 rows all five stages would overflow without the 385 .. 480 ranges.
# Timed up to 448 rows; 449 .. 480 (only 8 tokens at 57 .. 60 requests) keep the 385 .. 448 tiles, which stay in one
# round there, except in_proj, whose 224-row tiles would take 300 tasks: 256-row tiles, untimed.
FRONT_ROW_RANGES = (
    (65, 96, "96:128:2:4:8"),
    (129, 191, "96:128:2:4:4"),
    (192, 192, "64:128:2:4:4"),
    (193, 288, "96:128:2:4:4"),
    (385, 480, "160:128:2:4:4"),
)
INP_ROW_RANGES = (
    (65, 96, "96:128:2:4:4"),
    (129, 192, "192:128:4:2:4"),
    (193, 256, "128:128:2:4:2"),
    (385, 448, "224:128:2:4:2"),
    (449, 480, "256:128:4:2:2"),
)
OPROJ_ROW_RANGES = ((385, 480, "128:128:2:4:1"),)
UP_ROW_RANGES = (
    (65, 96, "96:64:2:4:8"),
    (129, 192, "96:64:2:4:8"),
    (193, 256, "128:64:4:2:8"),
    (257, 288, "96:64:2:4:4"),
    (289, 384, "96:128:2:4:8"),
    (385, 480, "128:128:2:4:8"),
)
SDOWN_ROW_RANGES = (
    (257, 288, "96:128:2:4:1"),
    (289, 384, "192:64:4:2:1"),
    (385, 480, "128:128:2:4:1"),
)
_TUNED_ROW_KEYS = tuple(sorted(CFGS))
# OPT_ROW_FIT (kimi_k31.opt): row tiles cut to the bucket where the tuned ones compute rows past it (a tile's MFMAs
# run on its padding rows too). At 129 .. 192 rows o_proj and the shared down take two 128-row tiles a column
# tile: 256 rows of work for 140. Two 96-row tiles are the same tasks, K pieces and sums on 3/4 of the MFMAs.
# Timed at 140 and 144 rows; in_proj / front tiles on a 1 x 8 wave grid (112 or 144 rows) were slower.
FIT_OPROJ = ((129, 192, "96:64:2:4:1"),)
FIT_SDOWN = ((129, 192, "96:64:2:4:1"),)
# OPT_FRONT_COLS (kimi_k31.opt): at 97 .. 128 rows the front's 17 column tiles x 8 K slices run on 136 of the 256
# CTAs, each loading a 128-row x tile and a 128-row weight tile a K step. 96-column tiles are 22 x 8 = 176 tasks
# with 3/4 of the weight bytes and MFMAs a task: the tile GEMM alone 21.3 -> 18.2 us at 120 rows, the launch
# -0.6 .. -1.3 us at 108 rows (three interleaved pairs). Not at 65 .. 96 rows: a 96 x 96 tile has no 8-wave grid of
# 16 x 16 MFMA tiles, and 128-row tiles there were no faster (84 rows).
FIT_FRONT = ((97, 128, "128:96:4:2:8"),)
# OPT_FRONT_COLS_SMALL (kimi_k31.opt): the same at 33 .. 64 rows, where a 64 x 96 tile has a 4 x 2 wave grid (16 x 48
# a wave): the launch -1.1 us at 48 rows, -0.6 at 60 (KDA layer). 64-column tiles would be 264 tasks.
FIT_FRONT_SMALL = ((33, 64, "64:96:4:2:8"),)


def _row_override(
    b: int, ranges: tuple[tuple[int, int, str], ...], default: str
) -> str:
    for lo, hi, cfg in ranges:
        if lo <= b <= hi:
            return cfg
    return default


NARROW = 8  # rows up to this run Kimi-K3's launches (the wide launch starts at 2 requests above 8 rows)


def tokens() -> int:
    """Rows a request takes in this server's verify steps (DSpark / DFLASH draft tokens)."""
    from sglang.srt.runtime_context import get_spec

    spec = get_spec()
    if spec.speculative_algorithm is None:
        return 1
    return int(spec.speculative_num_draft_tokens or 1)


def req_buckets() -> tuple:
    # SGLANG_AMD_MONO_K31_WIDE_BUCKETS lists rows at 8 tokens a request
    env = os.environ.get("SGLANG_AMD_MONO_K31_WIDE_BUCKETS")
    if not env:
        return REQ_BUCKETS
    out = []
    for raw in env.split(","):
        item = raw.strip()
        try:
            val = int(item)
        except ValueError as err:
            raise ValueError(
                f"SGLANG_AMD_MONO_K31_WIDE_BUCKETS entry {raw!r} is not an integer"
            ) from err
        if val <= 0 or val % 8 != 0 or val // 8 not in REQ_BUCKETS:
            raise ValueError(
                f"SGLANG_AMD_MONO_K31_WIDE_BUCKETS entry {raw!r} is not 8 * r for "
                f"any supported request bucket r in {list(REQ_BUCKETS)}"
            )
        out.append(val // 8)
    return tuple(sorted(set(out)))


def buckets(L: int = 8, *, max_rows: int | None = None) -> tuple:
    bs = tuple(L * r for r in req_buckets())
    if max_rows is None:
        return bs
    top = next((b for b in bs if b >= max_rows), bs[-1])
    return tuple(b for b in bs if b <= top)


def cfg_rows(b: int, L: int, opt: int = 0) -> tuple[str, str, str, str, str]:
    """The tile configs of an L-token bucket of b rows (they depend on b only). ``opt``: the launches' option
    bits (``kimi_k31.opt``); OPT_ROW_FIT takes the FIT_OPROJ / FIT_SDOWN tiles, OPT_FRONT_COLS FIT_FRONT,
    OPT_FRONT_COLS_SMALL FIT_FRONT_SMALL."""
    assert b % L == 0 and b // L in REQ_BUCKETS, (b, L)
    return _row_cfgs(b, opt)


def _row_cfgs(b: int, opt: int = 0) -> tuple[str, str, str, str, str]:
    from sgl_amd_mono.kimi_k31.opt import (
        OPT_FRONT_COLS,
        OPT_FRONT_COLS_SMALL,
        OPT_ROW_FIT,
    )

    tuned_rows = next((k for k in _TUNED_ROW_KEYS if k >= b), _TUNED_ROW_KEYS[-1])
    up, inp, oproj, front, sdown = CFGS[tuned_rows]
    cfgs = (
        _row_override(b=b, ranges=UP_ROW_RANGES, default=up),
        _row_override(b=b, ranges=INP_ROW_RANGES, default=inp),
        _row_override(b=b, ranges=OPROJ_ROW_RANGES, default=oproj),
        _row_override(b=b, ranges=FRONT_ROW_RANGES, default=front),
        _row_override(b=b, ranges=SDOWN_ROW_RANGES, default=sdown),
    )
    if opt & OPT_ROW_FIT:
        up, inp, oproj, front, sdown = cfgs
        cfgs = (
            up,
            inp,
            _row_override(b=b, ranges=FIT_OPROJ, default=oproj),
            front,
            _row_override(b=b, ranges=FIT_SDOWN, default=sdown),
        )
    if opt & OPT_FRONT_COLS:
        up, inp, oproj, front, sdown = cfgs
        cfgs = (
            up,
            inp,
            oproj,
            _row_override(b=b, ranges=FIT_FRONT, default=front),
            sdown,
        )
    if opt & OPT_FRONT_COLS_SMALL:
        up, inp, oproj, front, sdown = cfgs
        cfgs = (
            up,
            inp,
            oproj,
            _row_override(b=b, ranges=FIT_FRONT_SMALL, default=front),
            sdown,
        )
    return cfgs


def widths_at(L: int, *, use_env: bool = True) -> tuple:
    """The rows of every verify step the wide launch serves at L draft tokens: L x r for
    every r in (lo, top] past NARROW rows, where lo is the REQ_BUCKETS entry below the
    bucket override's first bucket (1 without one) and top its last. A graph capture
    must not meet a cold bucket; steps past NARROW rows of up to lo requests stay on
    SGLang's own path."""
    if L not in SUPPORTED_L:
        return ()
    rs = req_buckets() if use_env else REQ_BUCKETS
    lo = max((x for x in REQ_BUCKETS if x < rs[0]), default=1)
    return tuple(L * r for r in range(max(2, lo + 1), rs[-1] + 1) if L * r > NARROW)


def wide_widths(*, use_env: bool = True) -> tuple:
    """Union of ``widths_at(L)`` across ``SUPPORTED_L`` (each L's own widths and no
    others). Static ``DeviceLimits.widths`` is built with ``use_env=False`` from
    ``REQ_BUCKETS`` as the fallback when no step policy is active, while
    ``_K3MonoSpec.widths()`` recomputes active wide widths from the live
    ``SGLANG_AMD_MONO_K31_WIDE_BUCKETS`` override; ``Wide.serves`` remains the
    runtime guard."""
    return tuple(
        sorted({w for L in SUPPORTED_L for w in widths_at(L, use_env=use_env)})
    )


def _say(msg):
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"[k31 wide] {msg}", flush=True)


def _launch_sort(b):
    """The sort kind bucket b's launches also make (with the output zeroing), or None
    (``SGLANG_AMD_MONO_K31_WIDE_LAUNCH_SORT=1``, needs ``..._LAUNCH_TOPK=1``; m <= 64):
    "aux16" (aiter's BM16 aux sort, handed over by ``aiter.presorted_moe.register_presorted_moe``) when aiter
    has that API, else "sgl" (SGLang's BM32 small sort + mxfp8 quant, ``presort.injected``)."""
    from sgl_amd_mono.kimi_k31 import presort
    from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf

    if not (
        os.environ.get("SGLANG_AMD_MONO_K31_WIDE_LAUNCH_SORT", "1") == "1"
        and os.environ.get("SGLANG_AMD_MONO_K31_WIDE_LAUNCH_TOPK", "1") == "1"
    ):
        return None
    kind = presort.sort_kind()
    # the routed experts read the sort only when a step fills its bucket (rows == b); every
    # bucket is a width its L serves (unit tested), so a full step reaches each one
    if kind is None or b > mf.sort_max_rows(kind):
        return None
    return kind


def _layer_opt() -> int:
    """The KDA layer and DSA post launches' option bits (``kimi_k31.opt``): ``opt.WIDE_OPT`` (every bit, each bit
    for bit the launch without it) unless ``SGLANG_AMD_MONO_K31_WIDE_OPT`` gives another word (debugging: 0 is the
    launches before the bits)."""
    from sgl_amd_mono.kimi_k31.opt import WIDE_OPT

    env = os.environ.get("SGLANG_AMD_MONO_K31_WIDE_OPT")
    return WIDE_OPT if env is None else int(env)


def _tl_dump() -> str:
    """Debug: ``SGLANG_AMD_MONO_K31_WIDE_TL_DUMP=<dir>`` builds the wide launches with per-CTA stage stamps
    (a record a launch slot) and a thread a rank samples them into ``<dir>/tl_<kind>_r<rank>_b<bucket>.pt``
    while the file ``<dir>/go`` exists (create it once the server is up: a copy during a graph capture fails
    the capture)."""
    return os.environ.get("SGLANG_AMD_MONO_K31_WIDE_TL_DUMP", "")


def _tl_sampler(wide, period=0.25, keep=400, flush_s=4.0):
    """The stamp records of every bucket that ran since the last look, copied on a side stream (a copy
    that overlaps a launch tears that launch's record: the reader drops records whose CTAs disagree)."""
    import time

    stream, go = None, _tl_dump() + "/go"
    last, out, saved = {}, {}, time.time()
    while True:
        time.sleep(period)
        if not os.path.exists(go):
            continue
        stream = stream or torch.cuda.Stream(device=wide.device)
        for b, bufs in list(wide.bufs.items()):
            for kind, key in (("kda", "scratch"), ("dsa", "scratch_dsa")):
                span = bufs.get("tl_" + kind)
                if span is None or len(out.get((b, kind), ())) >= keep:
                    continue
                with torch.cuda.stream(stream):
                    t = bufs[key][span[0] : span[0] + span[1]].cpu()
                if (b, kind) in last and torch.equal(last[(b, kind)], t):
                    continue
                last[(b, kind)] = t
                out.setdefault((b, kind), []).append((time.time(), t.view(torch.int64)))
        if time.time() - saved > flush_s:
            saved = time.time()
            for (b, kind), v in out.items():
                torch.save(
                    dict(
                        t=[x[0] for x in v],
                        tl=torch.stack([x[1] for x in v]),
                        # slot -> (layer, nvb, block write, t1)
                        slots={
                            (wide.slots if kind == "kda" else wide.slots_dsa)[i]: (
                                i,
                                pk.nvb,
                                int(getattr(pk, "write", 0)),
                                int(getattr(pk, "t1", 0)),
                            )
                            for i, pk in (
                                wide.layers if kind == "kda" else wide.dsa_layers
                            ).items()
                        },
                    ),
                    f"{_tl_dump()}/tl_{kind}_r{wide.rank}_b{b}.pt",
                )


def _gram_cache() -> bool:
    """OPT_GRAM_CACHE (``kimi_k31.opt``): a seam reads the Gram entries among the bank snapshots that an
    earlier seam of the step stored in its launch kind's scratch."""
    from sgl_amd_mono.kimi_k31.opt import OPT_GRAM_CACHE

    return bool(_layer_opt() & OPT_GRAM_CACHE)


def _sort_views(buf, m, kind="sgl"):
    """Tensor views of the launch's sort buffer (``moe_front.sort_layout``): as SGLang's small sort returns them
    ("sgl"), or under ``register_presorted_moe``'s key names ("aux16")."""
    from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf

    ly = mf.sort_layout(m, kind)
    o = ly["offs"]

    def at(k, n):
        return buf[o[k] : o[k] + n]

    if kind == "aux16":
        maxp, nblk = ly["maxp"], ly["nblk"]
        return dict(
            kind=kind,
            sorted_token_ids=at("ids", 4 * maxp).view(torch.int32),
            sorted_weights=at("w", 4 * maxp).view(torch.float32),
            sorted_expert_ids=at("eids", 4 * nblk).view(torch.int32),
            num_valid_ids=at("nv", 8).view(torch.int32),
            m_indices=at("mi", 4 * maxp).view(torch.int32),
            reverse_sorted=at("dest", 4 * m * mf.TOPK).view(torch.int32),
        )
    maxp, nblk, srows = ly["maxp"], ly["nblk"], ly["srows"]
    return dict(
        kind=kind,
        ids=at("ids", 4 * maxp).view(torch.int32),
        w=at("w", 4 * maxp).view(torch.float32),
        eids=at("eids", 4 * nblk).view(torch.int32),
        nv=at("nv", 8).view(torch.int32),
        q=at("q", m * LAT).view(torch.float8_e4m3fn).view(m, LAT),
        qs=at("qs", srows * mf.SCALE_COLS).view(srows, mf.SCALE_COLS),
    )


def _launch_topk_ok(moe) -> bool:
    """Whether the routed experts may take the launch's own top-16 (ids, w) instead of SGLang's
    ``self.topk``: the launch's route stage is sigmoid + bias, ungrouped top-16, renormalized (10.18), so only a
    STANDARD output whose post-processing is a no-op (no padding mask / EPLB remap / waterfill) qualifies."""
    if os.environ.get("SGLANG_AMD_MONO_K31_WIDE_LAUNCH_TOPK", "1") != "1":
        return False
    ok = getattr(moe, "_k31_launch_topk_ok", None)
    if ok is None:
        # SGLang's precomputed_topk_postprocess_is_noop is CUDA-only. On HIP, select_experts' post-processing
        # (_post_process_topk_ids) is a no-op for K3's call (no num_token_non_padded, no shared slots) unless
        # EPLB remapping, megamoe or a routing simulation is on, so check exactly those.
        bad = []
        try:
            from sglang.srt.environ import envs
            from sglang.srt.layers.moe import get_moe_a2a_backend
            from sglang.srt.layers.moe.topk import (
                TopKOutputFormat,
                is_expert_remapping_enabled,
            )

            cfg = moe.topk.topk_config
            checks = {
                "output_format": cfg.output_format in (None, TopKOutputFormat.STANDARD),
                "sigmoid": cfg.scoring_func == "sigmoid",
                "bias": cfg.correction_bias is not None,
                "ungrouped": (cfg.num_expert_group or 1) == 1
                and (cfg.topk_group or 1) == 1,
                "top16": cfg.top_k == 16,
                "no_shared_slots": cfg.num_shared_topk_slots == 0,
                "no_waterfill": moe.topk.waterfill_balancer is None
                and not moe.topk.enable_waterfill,
                "no_eplb_remap": not is_expert_remapping_enabled(),
                "no_megamoe": not get_moe_a2a_backend().is_megamoe(),
                "no_sim": not envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
                and not envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get(),
            }
            bad = [k for k, v in checks.items() if not v]
        except Exception as e:
            bad = [f"{type(e).__name__}: {e}"]
        ok = not bad
        moe._k31_launch_topk_ok = ok
        _say(
            f"launch top-k {'on' if ok else 'off'} (layer {moe.layer_idx})"
            + ("" if ok else f": {', '.join(bad)}")
        )
    return ok


_REQUIRED_MOE_HIP_ATTRS = (
    "next_attn_read",
    "_defer_routed_cast_eligible",
    "_fused_latent_tail_eligible",
    "_column_tail_and_next_read",
    "_column_split_tail",
    "_forward_shared_casting_routed",
)


def _moe_hip(moe):
    """SGLang's gfx950 MoE paths: ``moe._hip`` (``KimiK3MoEHip``, since sglang#51369),
    else ``moe`` itself (the earlier ``KimiK3MoEHipMixin``)."""
    hip = getattr(moe, "_hip", None)
    return moe if hip is None else hip


def _missing_moe_hip_attrs(moe) -> list[str]:
    hip = _moe_hip(moe)
    return [attr for attr in _REQUIRED_MOE_HIP_ATTRS if not hasattr(hip, attr)]


def _routed_a8w4(moe):
    """SGLang's A8W4 routed-expert entry (``forward_routed_a8w4`` since sglang#51369,
    ``_forward_routed_a8w4`` before), or None where SGLang has neither."""
    hip = _moe_hip(moe)
    fn = getattr(hip, "forward_routed_a8w4", None)
    return fn if fn is not None else getattr(hip, "_forward_routed_a8w4", None)


def _routed(moe, lat, logits, ids, w, out, sortv=None):
    """SGLang's ``KimiK3MoE._forward_routed(lat, logits, lat, out)``, with the launch's (ids, w) in place of
    ``self.topk`` when ``SGLANG_AMD_MONO_K31_WIDE_LAUNCH_TOPK=1`` (saves aiter's topk kernel a layer)."""
    if not _launch_topk_ok(moe):
        return moe._forward_routed(lat, logits, lat, out)
    fn = _routed_a8w4(moe)
    if fn is not None and fn(lat, logits, lat, out):
        return
    _experts(moe, lat, ids, w, out, sortv)


def _experts(moe, lat, ids, w, out, sortv):
    """SGLang's routed experts on the launch's (ids, w) -> out; with ``sortv``, on the launch's sort + quant."""
    from sglang.srt.layers.moe.route_quant_handoff import clear, stage
    from sglang.srt.layers.moe.topk import build_precomputed_topk_output
    from sglang.srt.layers.zero_copy_context import set_moe_output

    if moe._route_quant_fuse_eligible:
        stage(lat, layer=moe.experts)
    try:
        topk_output = build_precomputed_topk_output(
            w, ids, moe.topk.topk_config, moe.layer_idx
        )
        with contextlib.ExitStack() as es:
            inj = None
            if sortv is not None:
                from sgl_amd_mono.kimi_k31 import presort

                cm = (
                    presort.registered(sortv, ids, w, out)
                    if sortv["kind"] == "aux16"
                    else presort.injected(sortv, ids.shape[0], ids, out)
                )
                inj = es.enter_context(cm)
            with set_moe_output(out):
                y = moe.experts(lat, topk_output)
            if inj is not None and not getattr(moe, "_k31_sort_said", False):
                moe._k31_sort_said = True
                _say(
                    f"launch sort {sortv['kind']} {'on' if inj['used'] else 'NOT used'} "
                    f"(layer {moe.layer_idx})"
                )
    finally:
        clear()
    if y.data_ptr() != out.data_ptr():
        out.copy_(y)


class _Layer:
    """A covered layer's weights as the launch reads them (views where SGLang's
    layout already fits; the front rows and the folded up projection are copies)."""

    def __init__(self, backbone, i, rank, tails):
        from sgl_amd_mono.kimi_k3 import spec as k3_spec
        from sgl_amd_mono.kimi_k3.gfx950 import k1 as k1_mod
        from sgl_amd_mono.kimi_k31.gfx950 import pre_attn as pa

        bf = torch.bfloat16
        layer = backbone.layers[i]
        attn, moe = layer.self_attn, layer.mlp
        self.i, self.layer, self.moe = i, layer, moe
        self.t1 = (i - 1) in tails  # the previous layer's MoE tail runs in this launch
        self.write = bool(layer.is_block_write_layer)
        self.nvb = layer.prev_valid_blocks
        r = rank
        # bf16 or Quark FP8 (merged or split) in_proj, and a bf16 or Quark FP8 o_proj
        self.ip_fmt, w_ip, w_ip_scale, w_ip_fab, w_fb = k1_mod._in_proj_operands(attn)
        self.ip_split = w_ip_fab is not None
        self.o_fmt, wo, w_o_scale = k3_spec._o_proj_operands(attn.o_proj)
        self.w = dict(
            w_ip=w_ip,
            cw_a=(
                layer.self_attention_res_norm.weight.float()
                * layer.self_attention_res_proj.weight.view(H).float()
            ).contiguous(),
            w_in=layer.input_layernorm.weight,
            wo=wo,
            cw_m=(
                layer.mlp_res_norm.weight.float()
                * layer.mlp_res_proj.weight.view(H).float()
            ).contiguous(),
            w_ln=layer.post_attention_layernorm.weight,
            bias=moe.gate.e_score_correction_bias.float().contiguous(),
            w_sd=moe.shared_experts.down_proj.weight,
        )
        self.w["wf"], self.front_rows = _front_weight(moe, r)
        self.up_norm = False
        if self.t1:
            prev = backbone.layers[i - 1].mlp
            up = prev.routed_expert_up_proj.weight[r * SL : (r + 1) * SL]
            if up.is_contiguous():
                # SGLang's rows as is; the launch scales the gathered latent by the norm weight
                self.w["w_up"], self.up_norm = up, True
                self.w["bias"] = torch.cat(
                    [self.w["bias"], prev.routed_expert_norm.weight.float()]
                )
            else:
                self.w["w_up"] = pa.fold_up(
                    prev.routed_expert_up_proj.weight, prev.routed_expert_norm.weight, r
                )
        self.kda_w = dict(
            w_fb=w_fb,
            conv_w=attn.qkv_conv1d.weight.squeeze(1),
            a_log=attn.A_log.detach().reshape(-1).contiguous(),
            dt_bias=attn.dt_bias,
            on_w=attn.o_norm.weight.data.to(bf).contiguous(),
            w_ip_scale=w_ip_scale,
            w_ip_fab=w_ip_fab,
            w_o_scale=w_o_scale,
        )
        self.eps = layer.input_layernorm.variance_epsilon
        self.onorm_eps = float(attn.o_norm.eps)
        self.mamba_idx = None
        mods = (layer, backbone.layers[i - 1]) if self.t1 else (layer,)
        self.shared = {
            t.untyped_storage().data_ptr() for mod in mods for t in mod.parameters()
        }


def _front_weight(moe, rank):
    """(wf, front_rows) for the layer launch's MoE front: SGLang's merged front weight
    (``_merge_front_weights``: router, latent down and shared gate_up as views of one
    bf16 buffer) with the rows this rank's slices start at, else a copy of this rank's
    [router | latent down | shared gate_up] rows (front_rows None)."""
    from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf

    parts = (
        moe.gate.weight[rank * mf.E_R : (rank + 1) * mf.E_R],
        moe.routed_expert_down_proj.weight[rank * mf.L_R : (rank + 1) * mf.L_R],
        moe.shared_experts.gate_up_proj.weight,
    )
    st = {p.untyped_storage().data_ptr() for p in parts}
    if len(st) == 1 and all(
        p.dtype == torch.bfloat16 and p.stride() == (H, 1) for p in parts
    ):
        storage = parts[0].untyped_storage()
        base = torch.empty(0, dtype=torch.bfloat16, device=parts[0].device).set_(
            storage, 0, (storage.nbytes() // (2 * H), H)
        )
        return base, tuple((p.data_ptr() - base.data_ptr()) // (2 * H) for p in parts)
    return torch.cat([p.to(torch.bfloat16) for p in parts]).contiguous(), None


def _capture_stream(bb) -> str:
    # sgl-project/sglang#52503 adds dspark_aux_hidden_stream; older SGLang captures attn_res.
    # Read it directly, and list it in SGLANG_READS, once the CI image has #52503.
    stream = getattr(bb, "dspark_aux_hidden_stream", "attn_res")
    if stream not in ("attn_res", "prefix"):
        raise ValueError(f"unsupported dspark_aux_hidden_stream: {stream!r}")
    return stream


def _is_covered(layer) -> bool:
    from sglang.srt.models.kimi_k3 import KimiK3MoE

    return hasattr(layer.self_attn, "qkv_conv1d") and isinstance(layer.mlp, KimiK3MoE)


def _tail_fusable(layer) -> bool:
    """A standard layer (DSA) whose MoE tail the next run's first launch can take:
    a stream-writing latent MoE on the merged front."""
    from sglang.srt.models.kimi_k3 import KimiK3MoE

    mlp = layer.mlp
    return (
        isinstance(mlp, KimiK3MoE)
        and layer._ffn_writes_stream
        and mlp._eligible_for_fused_front
        and not getattr(layer, "_sp_moe", False)
        and not getattr(mlp, "_use_mega_moe", False)
    )


def _dsa_fusable(layer) -> bool:
    """Whether a non-KDA (DSA) layer can run its post-attention chain in ``dsa_post``."""
    if os.environ.get("SGLANG_AMD_MONO_K31_WIDE_DSA_POST", "1") != "1":
        return False
    attn = layer.self_attn
    if (
        not _tail_fusable(layer)
        or getattr(layer, "is_block_write_layer", False)
        or getattr(layer, "all_reduce_fusion", False)
        or not getattr(attn, "use_output_gate", False)
        or not hasattr(attn, "forward_pre_o_proj")
        or getattr(layer, "mlp_res_norm", None) is None
        or getattr(layer, "mlp_res_proj", None) is None
    ):
        return False
    from sgl_amd_mono.kimi_k3.spec import _o_proj_operands

    try:
        # a contiguous bf16 or Quark FP8 [H, KO] o_proj without a bias
        _o_proj_operands(attn.o_proj)
    except (AttributeError, ValueError):
        return False
    ln = getattr(layer, "post_attention_layernorm", None)
    w_ln = getattr(ln, "weight", None)
    res_norm = layer.mlp_res_norm
    res_proj_w = getattr(layer.mlp_res_proj, "weight", None)
    from sglang.srt.layers.activation import SituAndMul

    shared = getattr(layer.mlp, "shared_experts", None)
    act_fn = getattr(shared, "act_fn", None)
    w_sd = getattr(getattr(shared, "down_proj", None), "weight", None)
    return (
        w_ln is not None
        and w_ln.dtype == torch.bfloat16
        and tuple(w_ln.shape) == (H,)
        and w_ln.is_contiguous()
        and res_proj_w is not None
        and res_proj_w.numel() == H
        and res_proj_w.is_contiguous()  # read as .view(H)
        and getattr(ln, "variance_epsilon", None) is not None
        and getattr(res_norm, "variance_epsilon", None) == ln.variance_epsilon
        and isinstance(getattr(res_norm, "weight", None), torch.Tensor)
        and tuple(res_norm.weight.shape) == (H,)
        and isinstance(act_fn, SituAndMul)
        and act_fn.beta == 4.0
        and act_fn.linear_beta == 25.0
        and w_sd is not None
        and getattr(shared.down_proj, "bias", None) is None
        and w_sd.dtype == torch.bfloat16
        and tuple(w_sd.shape) == (H, SI)
        and w_sd.is_contiguous()
    )


def _pre_o_proj(layer, x, positions, fb, zero_allocator):
    """Run ``layer.self_attn`` up to the gated bf16 ``[rows, KO]`` input of ``o_proj``."""
    from sglang.srt.layers.layer_boundary import (
        AttentionInputs,
        get_attn_tp_context,
    )

    attn = layer.self_attn
    latent = getattr(attn, "prepare_qkv_latent", None)
    if latent is not None:
        get_attn_tp_context().set_attn_inputs(AttentionInputs(x, fb, latent))
    try:
        return attn.forward_pre_o_proj(
            hidden_states=x,
            positions=positions,
            forward_batch=fb,
            zero_allocator=zero_allocator,
        )
    finally:
        if latent is not None:
            get_attn_tp_context().clear_attn_inputs()


class _DSALayer:
    """A fusable DSA layer's weights as ``dsa_post`` reads them."""

    def __init__(self, backbone, i, rank):
        from sgl_amd_mono.kimi_k3.spec import _o_proj_operands

        layer = backbone.layers[i]
        attn, moe = layer.self_attn, layer.mlp
        self.i, self.layer, self.moe = i, layer, moe
        self.nvb = layer.prev_valid_blocks
        self.eps = layer.post_attention_layernorm.variance_epsilon
        self.o_fmt, wo, wo_s = _o_proj_operands(attn.o_proj)  # bf16 or Quark FP8
        self.w = dict(
            wo=wo,
            wo_s=wo_s,
            cw_m=(
                layer.mlp_res_norm.weight.float()
                * layer.mlp_res_proj.weight.view(H).float()
            ).contiguous(),
            w_ln=layer.post_attention_layernorm.weight,
            bias=moe.gate.e_score_correction_bias.float().contiguous(),
            w_sd=moe.shared_experts.down_proj.weight,
        )
        self.w["wf"], self.front_rows = _front_weight(moe, rank)
        self.shared = {t.untyped_storage().data_ptr() for t in layer.parameters()}


def _gather_rank_sets(group, items: set, *, intersect: bool = False) -> list:
    """Gather a per-rank set across ``group`` and return the sorted union (or intersection)."""
    if group is not None and torch.distributed.is_initialized():
        gathered = [None] * torch.distributed.get_world_size(group)
        torch.distributed.all_gather_object(gathered, items, group=group)
        combined = set.intersection(*gathered) if intersect else set().union(*gathered)
        return sorted(combined)
    return sorted(items)


class Wide:
    def __init__(self, model, rank, group, device, *, L=8, max_rows=None):
        from sgl_amd_mono.common import guard
        from sgl_amd_mono.kimi_k3.gfx950 import k1 as k1_mod

        assert L in SUPPORTED_L, L
        self.L = L
        # the KDA state dtype (fp32 or bf16) and whether it is the ReplaySSM ring or
        # per-token snapshots: fixed for the server's life
        self.state_bf16, state_reasons = k1_mod._state_config()
        if state_reasons:  # before any buffer or warmup, whatever the spec predicted
            raise ValueError("; ".join(state_reasons))
        self.ring = k1_mod._ring_mode()
        lm = getattr(model, "language_model", model)
        self.bb = bb = lm.model
        self.rank, self.group, self.device = rank, group, device
        idx = [
            i for i in range(bb.start_layer, bb.end_layer) if _is_covered(bb.layers[i])
        ]
        cov = set(idx)
        # standard layers whose MoE tail runs in the next run's first launch (t1 on):
        # SGLang runs them up to the routed / shared partials only
        self.entry = {
            i - 1
            for i in idx
            if (i - 1) not in cov
            and i - 1 >= bb.start_layer
            and _tail_fusable(bb.layers[i - 1])
        }
        local_dsa = {
            i
            for i in range(bb.start_layer, bb.end_layer)
            if i not in cov and _dsa_fusable(bb.layers[i])
        }
        dsa_idx = _gather_rank_sets(group, local_dsa, intersect=True)
        a0 = torch.cuda.memory_allocated()
        self.layers = {i: _Layer(bb, i, rank, cov | self.entry) for i in idx}
        self.dsa_layers = {i: _DSALayer(bb, i, rank) for i in dsa_idx}
        a1 = torch.cuda.memory_allocated()
        for i in dsa_idx:
            if i not in self.entry and (i + 1) in self.layers:
                raise ValueError(f"non-entry DSA layer {i} precedes KDA layer {i + 1}")
        self.slots = {
            i: n for n, i in enumerate(idx)
        }  # a KDA launch's slot in the step
        self.slots_dsa = {
            i: n for n, i in enumerate(dsa_idx)
        }  # a DSA launch's slot in its own peer ring
        caps = set(bb.dspark_layers_to_capture or ())
        self.peers, self.bufs, self.half = {}, {}, {}
        self.peers_dsa, self.half_dsa = {}, {}
        self._size(L, max_rows)
        self.tabs = {}  # (bucket, layer) -> KDA table: every pointer in it is fixed once built
        self.epoch = torch.zeros(guard.GUARD_WORDS, dtype=torch.int32, device=device)
        # long enough for a capture variant's first compile on one rank while the
        # others already wait (every other variant is compiled by warmup())
        ticks = guard.deadline_ticks(
            float(os.environ.get("SGLANG_AMD_MONO_K31_WIDE_DEADLINE_S", "900"))
        )
        lo = ticks & 0xFFFFFFFF
        self.epoch[guard.GUARD_DEADLINE] = lo - (1 << 32) if lo >= 1 << 31 else lo
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
        self.cols = slice(rank * SL, (rank + 1) * SL)
        self.kda_ready = False
        _say(
            f"{len(idx)} covered layers ({idx[0]} .. {idx[-1]}), {len(dsa_idx)} dsa_post layers"
            + (f" ({dsa_idx[0]} .. {dsa_idx[-1]})" if dsa_idx else "")
            + f", {L} tokens a request, buckets {self.buckets}, captures {sorted(caps)}, "
            f"block-write {[i for i in idx if self.layers[i].write]}, tails into a run's first launch "
            f"{sorted(self.entry)}"
        )
        own, seen = {}, set()
        for ly in (*self.layers.values(), *self.dsa_layers.values()):
            for k, t in (*ly.w.items(), *getattr(ly, "kda_w", {}).items()):
                if t is None:  # a bf16 weight's absent FP8 scale or tail
                    continue
                st = t.untyped_storage()
                if st.data_ptr() in ly.shared or st.data_ptr() in seen:
                    continue
                seen.add(st.data_ptr())
                own[k] = own.get(k, 0) + st.nbytes()
        _say(f"layers: torch allocated {(a1 - a0) / 2**30:.2f} GiB")
        _say(
            "weight copies: "
            + ", ".join(
                f"{k} {v / 2**20:.0f} MiB"
                for k, v in sorted(own.items(), key=lambda x: -x[1])
            )
        )

    def _size(self, L: int, max_rows) -> None:
        # each bucket holds buffers and compiles a launch
        self.buckets = buckets(L=L, max_rows=max_rows)
        # the steps this L serves (the final runtime membership set checked by serves())
        self.widths = frozenset(w for w in widths_at(L) if w <= self.buckets[-1])

    def serves(self, rows: int) -> bool:
        """Final runtime membership check for whether a routed step of ``rows`` runs
        the wide launch. With an active step policy ``_K3MonoSpec.widths()`` filters
        widths to the active ``L``; when the unconfigured static cross-length union
        fallback is used, widths from other draft lengths fall through to SGLang here."""
        return rows in self.widths

    # ------------------------------------------------------------ per bucket
    def _cfg(self, b):
        from sgl_amd_mono.kimi_k31.gfx950 import layer as lay
        from sgl_amd_mono.kimi_k31.gfx950.chain import Gemm

        return lay.LayerCfg(
            *(
                Gemm(*(int(v) for v in c.split(":")))
                for c in cfg_rows(b, self.L, _layer_opt())
            )
        )

    def _variant(self, pk, *, captures, capture_stream):
        cap = capture_stream if (pk.i - 1) in captures else False
        return dict(
            nvb_a=pk.nvb,
            nvb_m=pk.nvb + int(pk.write),
            write_a=pk.write,
            capture=cap,
            t1=pk.t1,
            restart=pk.write,
        )

    def _ensure(self, *, b, L):
        """Peer buffer and activation buffers of bucket b (collective on first use:
        every rank reaches it on the same step)."""
        if b in self.bufs:
            return self.bufs[b]
        from sgl_amd_mono.common.peer import PeerBuffer
        from sgl_amd_mono.kimi_k31.gfx950 import dsa_post as dp
        from sgl_amd_mono.kimi_k31.gfx950 import layer as lay

        cfg = self._cfg(b)
        half, half_dsa, scratch, scratch_dsa = 0, 0, 0, 0
        tl_kda, tl_dsa = (
            set(),
            set(),
        )  # the stamp region's offset: one for every variant
        for pk in self.layers.values():
            nvb_a, nvb_m = pk.nvb, pk.nvb + int(pk.write)
            # sized for either capture stream too: the captured layers come later
            for cap in (False, "attn_res", "prefix"):
                pl = lay.plan(
                    b,
                    cfg,
                    L,
                    nvb_a=nvb_a,
                    nvb_m=nvb_m,
                    nf=NF,
                    capture=cap,
                    timeline=len(self.layers) if _tl_dump() else False,
                    gram_cache=_gram_cache(),
                    tail_groups=lay.tail_groups(
                        b, cfg, NF, _launch_sort(b), _layer_opt()
                    ),
                )[0]
                half, scratch = (
                    max(half, pl.peer_offsets[1]),
                    max(scratch, pl.scratch_bytes()),
                )
                if _tl_dump():
                    tl_kda.add(pl.scratch_offsets[0]["tl"])
        for pk in self.dsa_layers.values():
            pl = dp.plan(
                b,
                cfg.oproj,
                cfg.front,
                cfg.sdown,
                NF,
                pk.nvb,
                len(self.dsa_layers) if _tl_dump() else False,
                gram_cache=_gram_cache(),
                tail_groups=dp.tail_groups(
                    b, cfg.front, cfg.sdown, NF, _launch_sort(b), _layer_opt()
                ),
            )[0]
            half_dsa = max(half_dsa, pl.peer_offsets[1])
            scratch_dsa = max(scratch_dsa, pl.scratch_bytes())
            if _tl_dump():
                tl_dsa.add(pl.scratch_offsets[0]["tl"])
        from sgl_amd_mono.common import guard

        self.half[b] = (
            half  # one layout for every variant: same halves, the guard's flags after both
        )
        need = 2 * half + guard.FLAG_BYTES
        self.peers[b] = PeerBuffer(need, self.group, self.rank, TP, self.device)
        self.peers[b].bytes.zero_()
        if self.dsa_layers:
            # Dedicated peer ring for dsa_post so DSA mailbox flags never alias KDA raw BF16 payloads.
            self.half_dsa[b] = half_dsa
            self.peers_dsa[b] = PeerBuffer(
                2 * half_dsa + guard.FLAG_BYTES, self.group, self.rank, TP, self.device
            )
            self.peers_dsa[b].bytes.zero_()
        dev, bf = self.device, torch.bfloat16

        def z(*shape, dt=bf):
            return torch.zeros(*shape, dtype=dt, device=dev)

        from sgl_amd_mono.kimi_k3.gfx950.attention import kda as k1

        # the routed latent and shared partials of a ping share one buffer: the column exit
        # reduces the pair in one collective, as SGLang's fused front does
        flat = [z(b * (LAT + H)), z(b * (LAT + H))]
        # the launch's hand-off mailboxes uncached (as the K3 launches): a consumer reads a line at its home memory,
        # not through the producer XCD's L2. A one-rank peer buffer, never freed while the process lives.
        scr_pb = PeerBuffer(scratch, self.group, self.rank, 1, dev)
        scr = scr_pb.bytes
        scr.zero_()
        scr_dsa_pb = (
            PeerBuffer(max(scratch_dsa, 256), self.group, self.rank, 1, dev)
            if self.dsa_layers
            else None
        )
        scr_dsa = scr_dsa_pb.bytes if scr_dsa_pb is not None else None
        if scr_dsa is not None:
            scr_dsa.zero_()
        bufs = dict(
            cfg=cfg,
            mid=z(b, SL),
            bank=z(b, 8, SL),
            pout=[z(b, H), z(b, H)],
            lat=z(b, LAT),
            flat=flat,
            lat_p=[f[: b * LAT].view(b, LAT) for f in flat],
            sh=[f[b * LAT :].view(b, H) for f in flat],
            ids=z(b, 16, dt=torch.int32),
            w=z(b, 16, dt=torch.float32),
            logits=z(b, E, dt=torch.float32),
            cap=z(b, H),
            core=z(b, k1.PROJ),
            ip_buf=z(b, k1.NPROJ),
            acc_u=z(b, SL),
            acc_o=z(b * H),
            cnt=torch.zeros(lay.counters(b, cfg, NF), dtype=torch.int32, device=dev),
            cnt_dsa=(
                torch.zeros(
                    dp.counters(b, cfg.oproj, cfg.front, NF),
                    dtype=torch.int32,
                    device=dev,
                )
                if self.dsa_layers
                else None
            ),
            scratch=scr,
            scratch_pb=scr_pb,
            scratch_dsa=scr_dsa,
            scratch_dsa_pb=scr_dsa_pb,
            st_idx=torch.full((b // L, L), -1, dtype=torch.int32, device=dev),
            init_slot=torch.full((b // L,), -1, dtype=torch.int32, device=dev),
            ramp=torch.arange(L, dtype=torch.int32, device=dev).view(1, L),
            num_acc=torch.ones(b // L, dtype=torch.int32, device=dev),
            win_row=torch.full((b // L,), -1, dtype=torch.int32, device=dev),
        )
        # the launch's sort + quant (sort builds); a placeholder pointer otherwise
        from sgl_amd_mono.kimi_k31.gfx950.stages import moe_front as mf

        kind = _launch_sort(b)
        if kind:
            bufs["sort"] = torch.zeros(
                mf.sort_layout(b, kind)["nbytes"], dtype=torch.uint8, device=dev
            )
            mf.sort_init(bufs["sort"], b, kind)
            bufs["sortv"] = _sort_views(bufs["sort"], b, kind)
        else:
            bufs["sort"] = torch.zeros(256, dtype=torch.uint8, device=dev)
            bufs["sortv"] = None
        if _tl_dump():
            from sgl_amd_mono.common.plan import BLOCKS

            assert len(tl_kda) == 1 and len(tl_dsa) <= 1, (tl_kda, tl_dsa)
            bufs["tl_kda"] = (
                tl_kda.pop(),
                len(self.layers) * BLOCKS * lay.TL_POINTS * 8,
            )
            if tl_dsa:
                bufs["tl_dsa"] = (
                    tl_dsa.pop(),
                    len(self.dsa_layers) * BLOCKS * dp.TL_POINTS * 8,
                )
            if not getattr(self, "_tl_thread", None):
                import threading

                os.makedirs(_tl_dump(), exist_ok=True)
                self._tl_thread = threading.Thread(
                    target=_tl_sampler, args=(self,), daemon=True
                )
                self._tl_thread.start()
        self.bufs[b] = bufs
        _say(f"bucket {b}: peer {need / 1e6:.1f} MB, scratch {scratch / 1e6:.1f} MB")
        return bufs

    def _launch_args(self, pk, b, bufs, tab, ping, slot, prefix=None):
        """``prefix``: SGLang's prefix [rows, H] a run's first launch reads (else the
        previous launch's ``pout``); the launch reads / writes this rank's columns."""
        w, zt = pk.w, bufs["mid"]
        prev, cur = ping, 1 - ping
        col0 = 2 * self.cols.start
        pre = bufs["pout"][prev] if prefix is None else prefix
        return (
            bufs["lat_p"][prev].data_ptr(),
            bufs["sh"][prev].data_ptr(),
            w.get("w_up", zt).data_ptr(),
            pre.data_ptr() + col0,
            bufs["mid"].data_ptr(),
            bufs["pout"][cur].data_ptr() + col0,
            bufs["bank"].data_ptr(),
            w["cw_a"].data_ptr(),
            w["w_in"].data_ptr(),
            w["w_ip"].data_ptr(),
            bufs["ip_buf"].data_ptr(),
            bufs["acc_u"].data_ptr(),
            tab.data_ptr(),
            bufs["core"].data_ptr(),
            w["wo"].data_ptr(),
            w["cw_m"].data_ptr(),
            w["w_ln"].data_ptr(),
            w["wf"].data_ptr(),
            bufs["acc_o"].data_ptr(),
            w["bias"].data_ptr(),
            bufs["lat"].data_ptr(),
            bufs["ids"].data_ptr(),
            bufs["w"].data_ptr(),
            w["w_sd"].data_ptr(),
            bufs["sh"][cur].data_ptr(),
            bufs["cap"].data_ptr(),
            H,
            bufs["logits"].data_ptr(),
            bufs["cnt"].data_ptr(),
            bufs["scratch"].data_ptr(),
            self.peers[b].addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            slot,
            pre.shape[0] * H * 2 - col0,
            bufs["sort"].data_ptr(),
        )

    def _build_launch(self, pk, b, L, v, cfg, gram_cached=None):
        from sgl_amd_mono.kimi_k31.gfx950 import layer as lay

        return lay.kda_layer(
            b,
            cfg,
            L,
            NF,
            nvb_a=v["nvb_a"],
            nvb_m=v["nvb_m"],
            write_a=v["write_a"],
            nbk=8,
            launches=len(self.layers),
            eps=pk.eps,
            eps_n=pk.onorm_eps,
            capture=v["capture"],
            t1=v["t1"],
            restart=v["restart"],
            half_bytes=self.half[b],
            front_rows=pk.front_rows,
            up_norm=pk.up_norm,
            sort=_launch_sort(b),
            ip_fmt=pk.ip_fmt,
            ip_split=pk.ip_split,
            o_fmt=pk.o_fmt,
            state_bf16=self.state_bf16,
            ring=self.ring,
            opt=_layer_opt(),
            timeline="slots" if _tl_dump() else False,
            gram_cached=gram_cached,
        )[0]

    def _dsa_launch_args(self, pk, b, bufs, core, prefix, cur, slot):
        from sgl_amd_mono.kimi_k3.gfx950.stages import wfmt

        w = pk.w
        col0 = 2 * self.cols.start
        rows = core.shape[0]
        assert core.shape == (rows, KO), (core.shape, rows, KO)
        assert bufs["core"].shape == (b, KO), bufs["core"].shape
        assert bufs["pout"][cur].shape == (b, H), bufs["pout"][cur].shape
        assert core.dtype == torch.bfloat16 and prefix.dtype == torch.bfloat16, (
            core.dtype,
            prefix.dtype,
        )
        if rows == b and core.stride() == (KO, 1):
            core_ptr = core.data_ptr()
        else:
            bufs["core"][:rows].copy_(core)
            if rows < b:
                bufs["core"][rows:].zero_()
            core_ptr = bufs["core"].data_ptr()
        if prefix.stride() == (H, 1):
            pre = prefix
            pfx_bytes = pre.shape[0] * H * 2 - col0
        else:
            # attn_boundary.prepare already materialized the previous layer's stream on this stream.
            pre = bufs["pout"][1 - cur]
            pre[:rows, self.cols] = prefix[:, self.cols]
            pfx_bytes = rows * H * 2 - col0
        return (
            core_ptr,
            w["wo"].data_ptr(),
            w["wo_s"].data_ptr() if pk.o_fmt != wfmt.BF16 else 0,
            pre.data_ptr() + col0,
            bufs["pout"][cur].data_ptr() + col0,
            bufs["bank"].data_ptr(),
            w["cw_m"].data_ptr(),
            w["w_ln"].data_ptr(),
            w["wf"].data_ptr(),
            bufs["acc_o"].data_ptr(),
            w["bias"].data_ptr(),
            bufs["lat"].data_ptr(),
            bufs["ids"].data_ptr(),
            bufs["w"].data_ptr(),
            w["w_sd"].data_ptr(),
            bufs["sh"][cur].data_ptr(),
            bufs["lat_p"][cur].data_ptr(),
            bufs["logits"].data_ptr(),
            bufs["cnt_dsa"].data_ptr(),
            bufs["scratch_dsa"].data_ptr(),
            self.peers_dsa[b].addresses.data_ptr(),
            self.rank,
            self.epoch.data_ptr(),
            slot,
            pfx_bytes,
            bufs["sort"].data_ptr(),
        )

    def _dsa_variant(self, pk, b):
        return dict(
            nvb_m=pk.nvb,
            nbk=8,
            launches=len(self.dsa_layers),
            eps=pk.eps,
            half_bytes=self.half_dsa[b],
            front_rows=pk.front_rows,
            sort=_launch_sort(b),
            o_fmt=pk.o_fmt,
            opt=_layer_opt(),
            timeline="slots" if _tl_dump() else False,
        )

    def _build_dsa_launch(self, pk, b, cfg, gram_cached=None):
        from sgl_amd_mono.kimi_k31.gfx950 import dsa_post as dp

        return dp.dsa_post(
            b,
            cfg.oproj,
            cfg.front,
            cfg.sdown,
            NF,
            **self._dsa_variant(pk, b),
            gram_cached=gram_cached,
        )[0]

    def warmup(self, buckets=None):
        """Compile every non-capture variant of every bucket by launching it once on
        the real weights and dummy activations, with no KDA state (every slot -1).
        Every rank runs the same launches in the same order, before any step."""
        import time

        L = self.L
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        from sgl_amd_mono.kimi_k3.gfx950.attention import kda as k1
        from sgl_amd_mono.kimi_k31.gfx950 import pre_attn as pa

        t0 = time.time()
        dev, bf, f32 = self.device, torch.bfloat16, torch.float32
        sdt = bf if self.state_bf16 else f32
        dummy = dict(
            conv_state=torch.zeros(
                1, k1.CONV_W - 1, 3 * k1.PROJ, dtype=bf, device=dev
            ).mT,
            conv_win=torch.zeros(
                1, L, k1.CONV_W - 1, 3 * k1.PROJ, dtype=bf, device=dev
            ),
            rstate=torch.zeros(
                1 if self.ring else L, k1.NH, k1.HD, k1.HD, dtype=sdt, device=dev
            ),
            ring=(
                (
                    torch.zeros(1, k1.NH, 16, k1.HD, dtype=bf, device=dev),
                    torch.zeros(1, k1.NH, 16, k1.HD, dtype=bf, device=dev),
                    torch.zeros(1, k1.NH, 16, k1.HD, dtype=f32, device=dev),
                    torch.zeros(1, k1.NH, 16, dtype=f32, device=dev),
                )
                if self.ring
                else None
            ),
            rstate0=(
                None
                if self.ring
                else torch.zeros(1, k1.NH, k1.HD, k1.HD, dtype=sdt, device=dev)
            ),
        )
        n = 0
        for b in buckets or self.buckets:
            bufs = self._ensure(b=b, L=L)
            st_idx = torch.full((b // L, L), -1, dtype=torch.int32, device=dev)
            init_slot = torch.full((b // L,), -1, dtype=torch.int32, device=dev)
            num_acc = torch.ones(b // L, dtype=torch.int32, device=dev)
            win_row = torch.full((b // L,), -1, dtype=torch.int32, device=dev)
            # one launch per distinct build; the weight formats are per layer, so the
            # ranks agree on the warmed set before any collective launch
            seen, need = set(), set()
            for pk in self.layers.values():
                v = self._variant(pk, captures=set(), capture_stream="attn_res")
                key = (
                    tuple(sorted(v.items())),
                    pk.ip_fmt,
                    pk.ip_split,
                    pk.o_fmt,
                    pk.front_rows,
                    pk.up_norm,
                )
                if key not in seen:
                    seen.add(key)
                    need.add(pk.i)
            warm_kda = _gather_rank_sets(self.group, need)
            for idx in warm_kda:
                pk = self.layers[idx]
                v = self._variant(pk, captures=set(), capture_stream="attn_res")
                tab = pa.kda_table(
                    dev,
                    **pk.kda_w,
                    **dummy,
                    st_idx=st_idx,
                    init_slot=None if self.ring else init_slot,
                    num_acc=num_acc,
                    win_row=win_row,
                    core_out=bufs["core"],
                )
                self.epoch[0] += 1
                _run_compiled(
                    self._build_launch(pk=pk, b=b, L=L, v=v, cfg=bufs["cfg"]),
                    *self._launch_args(pk, b, bufs, tab, 0, self.slots[pk.i]),
                    torch.cuda.current_stream(),
                )
                n += 1
            seen_dsa, need_dsa = set(), set()
            for pk in self.dsa_layers.values():
                bkey = (pk.nvb, pk.front_rows, pk.eps, pk.o_fmt)
                if bkey not in seen_dsa:
                    seen_dsa.add(bkey)
                    need_dsa.add(pk.i)
            warm_ids = _gather_rank_sets(self.group, need_dsa)
            for idx in warm_ids:
                pk = self.dsa_layers[idx]
                self.epoch[0] += 1
                _run_compiled(
                    self._build_dsa_launch(pk, b, bufs["cfg"]),
                    *self._dsa_launch_args(
                        pk,
                        b,
                        bufs,
                        bufs["core"],
                        bufs["pout"][0],
                        1,
                        self.slots_dsa[pk.i],
                    ),
                    torch.cuda.current_stream(),
                )
                n += 1
            torch.cuda.synchronize()
        _say(f"warmup: {n} launches compiled and run in {time.time() - t0:.0f} s")

    # ------------------------------------------------------------ KDA state
    def _kda_step(self, fb, R, L, bufs):
        """The step's KDA state (K1's prepare, for R requests). Device work only:
        a graph replays it."""
        from sglang.srt.layers.attention.linear.utils import (
            select_verify_intermediate_state_indices,
        )
        from sglang.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend().linear_attn_backend
        pool, meta = backend.req_to_token_pool, backend.forward_metadata
        cache = pool.mamba_pool.mamba_cache
        if self.ring:
            assert getattr(cache, "replayssm_rawv", None) is not None, (
                "ReplaySSM is enabled, but replayssm_rawv is missing on the Mamba cache"
            )
            assert not pool.mamba_pool.replayssm_request_ring, (
                "the wide launch requires slot-scoped ReplaySSM rings "
                "(disable SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT or ReplaySSM)"
            )
        else:
            assert cache.intermediate_ssm is not None, (
                "non-ReplaySSM wide launch requires cache.intermediate_ssm"
            )
        if not self.kda_ready:
            self.kda_ready = True
            for pk in self.layers.values():
                pk.mamba_idx = backend.state_layer(
                    pk.layer.self_attn.attn.layer_id
                ).view_layer_id
        slots = meta.mamba_cache_indices[:R]
        vrows = select_verify_intermediate_state_indices(
            backend.verify_intermediate_state_indices,
            fb.req_pool_indices,
            slots >= 0,
            pool.size,
        )[:R]
        vrows_i32 = vrows.to(torch.int32)
        slots_i32 = slots.to(torch.int32)
        bufs["st_idx"].fill_(-1)
        if self.ring:
            bufs["st_idx"][:R] = slots_i32.view(R, 1)
        else:
            # per-token snapshots: the initial state by slot, then a row per verify token
            bufs["init_slot"].fill_(-1)
            bufs["init_slot"][:R] = slots_i32
            valid = vrows_i32.view(R, 1) >= 0
            bufs["st_idx"][:R] = torch.where(
                valid, vrows_i32.view(R, 1) * L + bufs["ramp"], -1
            )
        bufs["win_row"].fill_(-1)
        bufs["win_row"][:R] = vrows_i32
        return dict(cache=cache)

    def _kda_table(self, pk, ks, b, bufs):
        """The launch reads the conv state from SGLang's cache by slot (``st_idx`` or
        ``init_slot``) and writes the verify windows at ``win_row`` (K1's ``finish``)."""
        from sgl_amd_mono.kimi_k31.gfx950 import pre_attn as pa

        tab = self.tabs.get((b, pk.i))
        if tab is None:
            # a host-to-device copy: the eager warmup forwards before a capture build it
            assert not torch.cuda.is_current_stream_capturing(), (
                f"KDA table ({b}, {pk.i}) first built in a capture"
            )
            c, i = ks["cache"], pk.mamba_idx
            conv, win = c.conv[0][i], c.intermediate_conv_window[0][i]
            assert conv.shape[1:] == win.shape[2:] and conv.shape[1] == 3, (
                tuple(conv.shape),
                tuple(win.shape),
            )
            want_dt = torch.bfloat16 if self.state_bf16 else torch.float32
            assert c.temporal[i].dtype == want_dt, (c.temporal[i].dtype, want_dt)
            if self.ring:
                ring = (
                    c.replayssm_rawk[i],
                    c.replayssm_rawv[i],
                    c.replayssm_g[i],
                    c.replayssm_beta[i],
                )
                rstate, rstate0, init_slot = c.temporal[i], None, None
            else:
                ring = None
                inter = c.intermediate_ssm[i]
                assert inter.dtype == want_dt and inter.shape[1] == self.L, (
                    inter.dtype,
                    want_dt,
                    tuple(inter.shape),
                    self.L,
                )
                rstate = inter.view(-1, *inter.shape[2:])
                rstate0, init_slot = c.temporal[i], bufs["init_slot"]
            tab = self.tabs[(b, pk.i)] = pa.kda_table(
                self.device,
                **pk.kda_w,
                conv_state=conv.mT,
                rstate=rstate,
                rstate0=rstate0,
                init_slot=init_slot,
                st_idx=bufs["st_idx"],
                num_acc=bufs["num_acc"],
                core_out=bufs["core"],
                conv_win=win,
                win_row=bufs["win_row"],
                ring=ring,
            )
        return tab

    # ------------------------------------------------------------ the step
    def _tail_front(
        self, layer, hidden, positions, fb, zero_allocator, bufs, rows, ping
    ):
        """A standard layer whose MoE tail the next launch takes: SGLang's layer up to
        the MoE's TP partials (routed latent -> lat_p, shared -> sh) and this rank's
        prefix the tail adds (the launch reads its columns), the next launch's T1 inputs."""
        from sglang.srt.layers.layer_boundary.residual.batch import written_residual

        h = layer.attn_boundary.prepare(hidden, fb, capture_gathered=None)
        h = layer._run_self_attn(h, positions, fb, zero_allocator)
        h = layer.attn_boundary.finish(h, fb)
        x = layer.ffn_boundary.prepare(h, fb)
        prefix = written_residual(fb)
        assert (
            x.shape == (rows, H) and prefix is not None and prefix.shape == (rows, H)
        ), (x.shape, prefix)
        from sglang.srt.models.kimi_k3_amd.moe import _vector_aligned

        moe = layer.mlp
        # as SGLang's fused front: the routed input's bf16 cast rides the shared SiTU launch
        hip_moe = _moe_hip(moe)
        defer = hip_moe._defer_routed_cast_eligible
        gate_up, logits, routed = moe._fused_front(x, cast_routed=not defer)
        if defer and not _vector_aligned(routed):
            defer, routed = False, routed.to(x.dtype)
        sh = bufs["sh"][ping][:rows]
        if defer:
            routed = hip_moe._forward_shared_casting_routed(gate_up, sh, routed)
        else:
            moe._forward_shared(gate_up, sh)
        moe._forward_routed(x, logits, routed, bufs["lat_p"][ping][:rows])
        return prefix

    def _column_exit(self, moe, b, rows, bufs, ping):
        """A run's exit as SGLang's column tail (up to its row cap): one all-reduce of the
        [latent | shared] pair, this rank's stream columns (its prefix columns added
        there), and the stream's all-gather that also stages the next layer's attention
        read. None, before anything runs, when SGLang's kernels do not take the batch."""
        import sglang.kernels.ops.attention.k3_attn_res_read_hip as hip
        from sglang.srt.distributed import tensor_model_parallel_all_reduce
        from sglang.srt.layers.attn_residual_hip import gather_covers

        hip_moe = _moe_hip(moe)
        read = hip_moe.next_attn_read
        if (
            read is None
            # _column_tail_and_next_read's own cap: past it, it would decline after the all-reduce
            or rows > read.max_tokens
            or not hip_moe._fused_latent_tail_eligible
        ):
            return None
        prefix = bufs["pout"][ping][:rows]  # this rank's columns written, the others 0
        if not (
            hip.tail_covered(bufs["sh"][ping][:rows], prefix)
            and gather_covers(read.bank.require(), rows, SL, read.writes_block)
        ):
            return None
        red = tensor_model_parallel_all_reduce(bufs["flat"][ping])
        stream = hip_moe._column_tail_and_next_read(
            red[: b * LAT].view(b, LAT)[:rows], red[b * LAT :].view(b, H)[:rows], prefix
        )
        assert stream is not None
        return stream

    def _exit_stream(self, moe, b, rows, bufs, ping):
        """Leave column-sharded state to a full stream for the next standard layer or final norm."""
        stream = self._column_exit(moe, b, rows, bufs, ping)
        if stream is None:
            # this rank's prefix columns ride in its columns of the shared partial, so
            # the tail's all-reduce carries them (in place: no launch reads sh after)
            sh = bufs["sh"][ping][:rows]
            sh[:, self.cols] += bufs["pout"][ping][:rows, self.cols]
            stream = _moe_hip(moe)._column_split_tail(
                bufs["lat_p"][ping][:rows], sh, None, cols=self.cols
            )
        return stream

    def _dsa_step(
        self,
        pk,
        hidden,
        positions,
        fb,
        zero_allocator,
        b,
        bufs,
        rows,
        ping,
        gram_cached=None,
    ):
        """One fusable DSA layer: attention up to ``forward_pre_o_proj``,
        ``dsa_post`` launch, then SGLang's routed experts onto ``lat_p[cur]``."""
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
        from sglang.srt.layers.layer_boundary.residual.batch import written_residual

        layer = pk.layer
        h = layer.attn_boundary.prepare(hidden, fb, capture_gathered=None)
        prefix = written_residual(fb)
        assert prefix is not None and prefix.shape == (rows, H), (prefix, rows)
        core = _pre_o_proj(layer, h, positions, fb, zero_allocator)
        assert core.shape == (rows, KO), (core.shape, rows, KO)
        cur = 1 - ping
        _run_compiled(
            self._build_dsa_launch(
                pk,
                b,
                bufs["cfg"],
                **({} if gram_cached is None else {"gram_cached": gram_cached}),
            ),
            *self._dsa_launch_args(
                pk, b, bufs, core, prefix, cur, self.slots_dsa[pk.i]
            ),
            torch.cuda.current_stream(),
        )
        _routed(
            pk.moe,
            bufs["lat"][:rows],
            bufs["logits"][:rows],
            bufs["ids"][:rows],
            bufs["w"][:rows],
            bufs["lat_p"][cur][:rows],
            sortv=bufs["sortv"] if rows == b else None,
        )
        return cur

    def backbone(self, built, input_ids, fb, input_embeds):
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
        from sglang.srt.distributed import tensor_model_parallel_all_gather
        from sglang.srt.layers.layer_boundary.residual.batch import (
            final_norm,
            fold,
            set_written,
            start,
        )
        from sglang.srt.models.kimi_k3 import AuxHiddenStateList, _cdiv
        from sglang.srt.utils.common import BumpAllocator

        m = self.bb
        hidden = m.embed_tokens(input_ids) if input_embeds is None else input_embeds
        rows = hidden.shape[0]
        L = int(fb.spec_info.draft_token_num)
        assert L == self.L and rows % L == 0, (rows, L, self.L)
        captures = set(m.dspark_layers_to_capture or ())
        capture_stream = _capture_stream(m) if captures else "attn_res"
        if not getattr(self, "_said", False):
            self._said = True
            _say(
                f"first wide step: rows {rows}, L {L}, "
                f"captures {sorted(captures)} ({capture_stream})"
            )
        R = rows // L
        b = next(x for x in self.buckets if x >= rows)
        bufs = self._ensure(b=b, L=L)
        cfg = bufs["cfg"]
        start(fb)
        zero_allocator = BumpAllocator(
            buffer_size=2 * (m.end_layer - m.start_layer),
            dtype=torch.float32,
            device=hidden.device,
        )
        m.attn_bank.open(hidden, _cdiv(m.end_layer, m.config.attn_res_block_size), None)
        aux = AuxHiddenStateList()
        ks = self._kda_step(fb, R, L, bufs)
        self.epoch[0].add_(1)
        cols = self.cols
        i = m.start_layer
        ping = 0
        entry_prefix = None  # SGLang's prefix the next run's first launch reads (kept alive until it is enqueued)
        bank_synced_nvb = 0
        # OPT_GRAM_CACHE: the leading bank snapshots whose Gram entries a seam of this step has stored, in the
        # KDA layer launches' scratch and in the DSA post launches' (a snapshot is written once a step)
        gc_on, gc_kda, gc_dsa = _gram_cache(), 0, 0

        def sync_bank(res):
            nonlocal bank_synced_nvb
            nvb = res.num_valid_blocks
            if nvb > bank_synced_nvb:
                bufs["bank"][:rows, bank_synced_nvb:nvb] = res.block_residual[
                    :rows, bank_synced_nvb:nvb, cols
                ]
                bank_synced_nvb = nvb
            return nvb

        while i < m.end_layer:
            if i in self.dsa_layers:
                res = m.attn_bank.require()
                nvb = sync_bank(res)
                pk = self.dsa_layers[i]
                assert nvb == pk.nvb, (i, nvb, pk.nvb)
                ping = self._dsa_step(
                    pk,
                    hidden,
                    built._positions,
                    fb,
                    zero_allocator,
                    b,
                    bufs,
                    rows,
                    ping,
                    min(gc_dsa, nvb) if gc_on else None,
                )
                gc_dsa = max(gc_dsa, nvb)
                # When i is in self.entry, the next KDA launch (i+1, t1=True) consumes
                # pout[ping], sh[ping], and lat_p[ping] directly via entry_prefix=None
                # (and performs DSpark capture of layer i if i is in captures).
                entry_prefix = None
                if i not in self.entry:
                    hidden = set_written(
                        self._exit_stream(pk.moe, b, rows, bufs, ping), fb
                    )
                    if i in captures:
                        aux.append(m._dspark_capture_stream(i, hidden, fb))
                i += 1
                continue
            if i in self.entry:
                prefix = self._tail_front(
                    m.layers[i],
                    hidden,
                    built._positions,
                    fb,
                    zero_allocator,
                    bufs,
                    rows,
                    ping,
                )
                if prefix.stride() == (H, 1):
                    entry_prefix = prefix
                else:
                    bufs["pout"][ping][:rows, cols] = prefix[:, cols]
                i += 1
                continue
            if i not in self.layers:
                hidden = m.layers[i](
                    positions=built._positions,
                    hidden_states=hidden,
                    forward_batch=fb,
                    zero_allocator=zero_allocator,
                    capture_gathered=None,
                )
                if i in captures and (i + 1) not in self.layers:
                    aux.append(m._dspark_capture_stream(i, hidden, fb))
                i += 1
                continue
            # a run of covered layers
            res = m.attn_bank.require()
            if not self.layers[
                i
            ].t1:  # else its first launch runs the previous layer's MoE tail
                full = fold(hidden, fb)
                bufs["mid"][:rows] = full[:, cols]
            # copy only the bank rows bufs["bank"] does not hold yet: the launches write theirs into it
            # themselves (then gathered into SGLang's bank)
            sync_bank(res)
            run = []
            while i in self.layers:
                run.append(i)
                i += 1
            for n, li in enumerate(run):
                pk = self.layers[li]
                v = self._variant(pk, captures=captures, capture_stream=capture_stream)
                assert v["t1"] == (n > 0 or (li - 1) in self.entry)
                assert res.num_valid_blocks == pk.nvb, (
                    li,
                    res.num_valid_blocks,
                    pk.nvb,
                )
                tab = self._kda_table(pk, ks, b, bufs)
                cur = 1 - ping
                pre = entry_prefix if n == 0 else None
                gram = None
                if gc_on:
                    assert not v["write_a"] or gc_kda <= v["nvb_a"], (li, gc_kda)
                    nc_a = min(gc_kda, v["nvb_a"])
                    gc_kda = max(gc_kda, v["nvb_a"] + int(v["write_a"]))
                    gram = (nc_a, min(gc_kda, v["nvb_m"]))
                    gc_kda = max(gc_kda, v["nvb_m"])
                _run_compiled(
                    self._build_launch(
                        pk=pk,
                        b=b,
                        L=L,
                        v=v,
                        cfg=cfg,
                        **({} if gram is None else {"gram_cached": gram}),
                    ),
                    *self._launch_args(pk, b, bufs, tab, ping, self.slots[li], pre),
                    torch.cuda.current_stream(),
                )
                if n == 0:
                    entry_prefix = None
                if v["capture"]:
                    aux.append(bufs["cap"][:rows].clone())
                if pk.write:
                    res.write(
                        tensor_model_parallel_all_gather(
                            bufs["bank"][:rows, pk.nvb].contiguous(), dim=-1
                        )
                    )
                    bank_synced_nvb = max(bank_synced_nvb, pk.nvb + 1)
                lat_p = bufs["lat_p"][cur]
                _routed(
                    pk.moe,
                    bufs["lat"][:rows],
                    bufs["logits"][:rows],
                    bufs["ids"][:rows],
                    bufs["w"][:rows],
                    lat_p[:rows],
                    # the launch sorted all b rows: usable only when the step fills its bucket (pad = M = rows)
                    sortv=bufs["sortv"] if rows == b else None,
                )
                ping = cur
            # leave: the last layer's MoE tail on SGLang
            last = self.layers[run[-1]]
            hidden = set_written(self._exit_stream(last.moe, b, rows, bufs, ping), fb)
            if run[-1] in captures:
                aux.append(m._dspark_capture_stream(run[-1], hidden, fb))
        hidden = final_norm(hidden, fb, m._final_read, capture=None, skip_empty=True)
        m.attn_bank.close()
        if m.dspark_layers_to_capture is not None:
            return hidden, aux
        return hidden
