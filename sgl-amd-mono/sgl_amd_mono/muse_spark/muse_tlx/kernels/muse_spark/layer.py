"""One Muse Spark decode layer (layers 1 .. 60: MXFP4 experts) of one TP8 rank as one persistent launch.

The kernel runs the stages in plan order (``layer_plan``: the task split and placement), with the ``layer & 1``
peer-region parity, one region layout for sliding and full layers, and the code warm stage first. The launcher
compiles first (``warmup``) and passes the compiled binary's code range to the code warm stage.

The BF16 experts (layers 0 and 61) are not covered: the launcher raises. A launch can also run the fused next-layer
QKV projection (``qnext``: ``proj_out``, ``next_qkvg``), and a launch can read one (``proj_in``); the runner does
not enable them yet.
"""

from __future__ import annotations


import torch
import triton
import triton.language as tl

from .. import code_warm, mailbox, schedule
from .._scheduling import sched_compile_options
from ..plan import Plan, Stage
from . import attention, attn_tail, moe_experts, moe_pool, moe_route, moe_tail, qkvg
from .dims import HIDDEN, WORLD

SLIDING_SPLITS = 16
FULL_SPLITS = 128
WINDOW = attention.WINDOW

# Each stage's first CTA: BASES for one row, CHAINED_BASES for more, NEXT_BASES for a launch that also runs qnext.
BASES = {
    "qkvg": 0,
    "gate": 0,
    "head": 158,
    "attn": 162,
    "merge": 240,
    "oproj": 0,
    "tail": 128,
    "router": 136,
    "topk": 152,
    "pool": 192,
    "slt": 152,
    "xq": 240,
    "ex1": 0,
    "exr": 192,
    "ex2": 0,
    "comb": 64,
    "unpool": 128,
    "out": 216,
}
# Up to 8 rows the comb tasks take CTAs 0 .. 63, so the 128 unpool tasks on CTAs 64 .. 191 follow ex2 tasks only
# (behind a comb task, an unpool poll would also wait for comb's cmb puts).
CHAINED_BASES = {**BASES, "tail": 64, "router": 160, "pool": 224, "merge": 128, "exr": 0, "comb": 0, "unpool": 64}
NEXT_BASES = {**CHAINED_BASES, "qnext": 192, "out": 96, "exr": 128}
# WIDE / WIDE_NEXT_EXR: past 8 rows the attention tail takes CTAs 64 .. 191 (8 tasks a row),
# so the router and topk move to CTAs 192 .., the pool's two row groups to 208 .., xq to 160 .. and comb to 192 ..;
# with qnext exr runs in 4 parts from CTA 0.
WIDE = {"router": 192, "topk": 192, "pool": 208, "xq": 160, "comb": 192}
WIDE_NEXT_EXR = (0, 4)


def _bases(rows: int, next_qkvg: bool, *names: str) -> dict[str, int]:
    table = NEXT_BASES if next_qkvg else BASES if rows == 1 else CHAINED_BASES
    if rows > 8:
        table = {**table, **WIDE}
        if next_qkvg:
            table = {**table, "exr": WIDE_NEXT_EXR[0]}
    return {name: table[name] for name in names}


MAX_ROWS = 16  # past 8 rows: the slot table of 128 picks, ex2 in two batches, the WIDE placement


def served_multi_req(full: bool, rows: int, chain: int) -> bool:
    """The per-kind mode of a launch of one-token requests (``chain`` 1, ``rows`` > 1): a full
    layer shares its attn tasks out over the rows by their keys (``multi_req``: 128 tasks a KV head in all, where
    the request loop runs 128 a request, 8 rounds at 8 rows); a sliding layer keeps the request loop (16 tasks a
    request fit the grid: attention, K / V and expert ids bit-exact per request with the single-request launch; route
    weights within 3 FP32 ULP, the router reducing 1 row and more rows in different orders)."""
    return full and chain == 1 and rows > 1


def attn_splits(full: bool, rows: int, multi_req: bool) -> int:
    """The kernel's ``SPLITS``: attn tasks a KV head and request, or with ``multi_req`` a KV head in all
    (``attention.multi_splits``: 128 on a full layer, ``16 rows`` up to 128 on a sliding one)."""
    if multi_req:
        return attention.multi_splits(rows, 0 if full else WINDOW)
    return FULL_SPLITS if full else SLIDING_SPLITS


KV_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)
CODE_TASKS = 64
# The code warm stage runs on CTAs 192 .. 255, which at that time only wait for qkvg's rows (sliding: merge and two
# attn tasks; full: attn), so it does not delay qkvg and the gate on CTAs 0 .. 63.
CODE_BASE = 192
# The full layer's gate runs on CTAs 160 .. 31 (wrapping), off most of the CTAs that run qkvg: an attention task
# waits for its CTA's earlier qkvg and gate tasks. Not with qnext: without qkvg the attention inputs are ready at
# once, and every CTA holds an attention task.
GATE_BASE_FULL = 160


def _exr_parts(rows: int, next_qkvg: bool) -> int:
    """The exr tasks' parts: one at one row, past it two with qnext (four past 8 rows), else ``EXR_PARTS``."""
    if rows == 1:
        return 1
    if next_qkvg:
        return WIDE_NEXT_EXR[1] if rows > 8 else 2
    return int(moe_experts.EXR_PARTS)


def layer_plan(full: bool, rows: int, chain: int, own_qkvg: bool, next_qkvg: bool, bf16_experts: bool,
               multi_req: bool = False) -> Plan:
    """The plan of one layer's launch: ``rows`` rows of requests of ``chain`` tokens. ``own_qkvg``: the launch
    computes its own projection (else it reads one, ``proj_in``); ``next_qkvg``: it also runs the next layer's
    (qnext). ``multi_req`` (``chain`` 1): the rows are one-token requests whose attn tasks are shared out over the
    rows by their keys (``attention.stages(..., multi_req=True)``, :func:`attn_splits`)."""
    if not 1 <= rows <= MAX_ROWS or rows % chain:
        raise ValueError(f"a launch serves 1 to {MAX_ROWS} rows of requests of {chain}, got {rows}")
    if next_qkvg and rows == 1:
        raise ValueError("qnext needs more than one row")
    if bf16_experts:
        raise NotImplementedError("the TLX layer covers MXFP4 experts")
    splits = attn_splits(full, rows, multi_req)
    # One region layout for both kinds of layer: attention's regions sized for the full layer's splits.
    regions = (qkvg.REGIONS + attention.regions(FULL_SPLITS) + attn_tail.regions() + moe_route.regions() +
               moe_pool.regions() + moe_experts.regions() + moe_tail.regions())
    nq = next_qkvg
    qg = _bases(rows, nq, "qkvg", "gate")
    if full and not nq:
        qg["gate"] = GATE_BASE_FULL
    stages = ((Stage("code", CODE_TASKS, CODE_BASE), ) + qkvg.stages(qg, own_qkvg) +
              attention.stages(_bases(rows, nq, "head", "attn", "merge"), splits, rows, chain, own_qkvg, multi_req) +
              attn_tail.stages(_bases(rows, nq, "oproj", "tail"), rows) +
              moe_route.stages(_bases(rows, nq, "router", "topk"), rows) +
              moe_pool.stages(_bases(rows, nq, "pool"), rows) +
              moe_experts.stages(_bases(rows, nq, "slt", "xq", "ex1", "exr", "ex2"), rows, _exr_parts(rows, next_qkvg),
                                 bf16_experts) +
              moe_tail.stages(_bases(rows, nq, "comb", "unpool", "out"), rows, 8 if next_qkvg else 16, next_qkvg) +
              (qkvg.next_stages(_bases(rows, nq, "qnext")) if next_qkvg else ()))
    peers = attn_tail.PEERS + moe_route.PEERS + moe_pool.PEERS + moe_experts.PEERS + moe_tail.PEERS
    return Plan(grid=256, stages=stages, regions=regions, rows=rows, chain=chain, world=int(WORLD), peers=peers)


@triton.jit(do_not_specialize=["layer", "code_offset", "code_quads"])
def tlx_muse_spark_layer_gfx950(scratch, step, layer, bases, attn_ops, moe_ops, tap, tap_col, tap_row, code_offset,
                                code_quads, proj_in, proj_out, w_next, PLAN: tl.constexpr, RANK: tl.constexpr,
                                SPLITS: tl.constexpr, WIN: tl.constexpr, ROPE: tl.constexpr, TAP: tl.constexpr,
                                WHOLE_ROWS: tl.constexpr, BF16_EXPERTS: tl.constexpr, MAX_RETRIES: tl.constexpr,
                                KV_PAGE: tl.constexpr = attention.PAGE, MULTI: tl.constexpr = False):
    """One decode step of one layer on rank ``RANK``: every stage of ``PLAN`` in plan order."""
    tl.static_assert(not BF16_EXPERTS, "the TLX layer covers the MXFP4 experts")
    peers = mailbox.load_peers(bases, RANK, layer & 1, WORLD)
    mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step, layer), PLAN, peers, MAX_RETRIES)
    task, active = schedule.stage_task(PLAN, "code")
    if active:
        code_warm.code_warm_stage(task, schedule.stage_tasks(PLAN, "code"), scratch, code_offset, code_quads)
    (w_qkvg, a_in, seq_len, slot, page_table, table_stride, k_cache, v_cache, cos_sin, w_o, h_in, alpha1, beta1,
     pre_gain) = attn_ops
    (router_w, router_bias, w_pool, w13, w13s, s13_we, s13_se, s13_lin, s13_nb, w2, w2s, s2_we, s2_se, s2_lin, s2_nb,
     pre_exp_gain, pen_gain, w_post, post_gain, alpha2, beta2, in_gain, h_next, a_out) = moe_ops

    OWN: tl.constexpr = schedule.has_stage(PLAN, "qkvg")
    if OWN:
        task, active = schedule.stage_task(PLAN, "qkvg")
        if active:
            qkvg.qkvg_stage(mb, task, w_qkvg, a_in, HIDDEN)
    task, active = schedule.stage_task(PLAN, "gate")
    if active:
        qkvg.gate_stage(mb, task, w_qkvg, a_in, HIDDEN)
    task, active = schedule.stage_task(PLAN, "head")
    if active:
        attention.head_stage(mb, task, seq_len, slot, k_cache, v_cache, cos_sin, proj_in, ROPE, OWN, KV_PAGE)
    G: tl.constexpr = schedule.grid(PLAN)
    attn_task, attn_rounds = schedule.stage_rounds(PLAN, "attn")
    for i in range(attn_rounds):
        attention.attn_stage(mb, attn_task + i * G, seq_len, page_table, table_stride, k_cache, v_cache, cos_sin,
                             proj_in, ROPE, OWN, SPLITS, WIN, KV_PAGE, MULTI)
    task, active = schedule.stage_task(PLAN, "merge")
    if active:
        attention.merge_stage(mb, task, SPLITS, seq_len, WIN, MULTI)
    task, active = schedule.stage_task(PLAN, "oproj")
    if active:
        attn_tail.oproj_stage(mb, task, w_o, RANK)
    task, active = schedule.stage_task(PLAN, "tail1")
    if active:
        attn_tail.tail_stages(mb, task, h_in, alpha1, beta1, pre_gain, RANK)
    task, active = schedule.stage_task(PLAN, "router")
    if active:
        moe_route.router_stage(mb, task, router_w, pre_gain, h_in, alpha1, beta1, RANK)
    task, active = schedule.stage_task(PLAN, "topk")
    if active:
        moe_route.topk_stage(mb, task, router_bias)
    task, active = schedule.stage_task(PLAN, "pool")
    if active:
        moe_pool.pool_stage(mb, task, w_pool, RANK)
    task, active = schedule.stage_task(PLAN, "slt")
    if active:
        moe_experts.slot_table_stage(mb)
    task, active = schedule.stage_task(PLAN, "xq")
    if active:
        moe_experts.xq_stage(mb, task, pre_exp_gain)
    # A CTA's ex1 and ex2 tasks run in parts: ex1's routes and weights, the A operand, ex1's products, the K sums
    # (exr), then ex2's weights ahead of ex2's gather.
    task1, active1 = schedule.stage_task(PLAN, "ex1")
    task1 = tl.where(active1, task1, 0)
    task2, active2 = schedule.stage_task(PLAN, "ex2")
    task2 = tl.where(active2, task2, 0)
    # The first slots' experts come from route alone, so their weights go out before the slot-table wait; from
    # EX1_PREFETCH_ROWS rows the second slot's B tiles go to LDS during the A poll.
    e1, e2 = moe_experts.ex1_first_experts(mb, task1, task2)
    loads1 = moe_experts.ex1_issue(task1, active1, e1, w13, w13s, s13_we, s13_se, s13_lin, s13_nb)
    union = moe_experts.union_of(moe_experts.ex1_poll_slt(mb))
    pre1 = moe_experts.ex1_prefetch(mb, task1, active1, union, w13, s13_we)
    a1 = moe_experts.ex1_xq(mb, task1)
    if active1:
        moe_experts.ex1_finish(mb, task1, a1, loads1, e1, union, pre1, w13, w13s, s13_we, s13_se, s13_lin, s13_nb)
    task, active = schedule.stage_task(PLAN, "exr")
    if active:
        moe_experts.exr_stage(mb, task, union, False, "exr")
    loads2 = moe_experts.ex2_issue(mb, task2, active2, e2, w2, w2s, s2_we, s2_se, s2_lin, s2_nb)
    if active2:
        moe_experts.ex2_finish(mb, task2, loads2, e2, union, w2, w2s, s2_we, s2_se, s2_lin, s2_nb, RANK)
    task, active = schedule.stage_task(PLAN, "comb1")
    if active:
        moe_tail.comb_stages(mb, task, pen_gain, RANK)
    task, active = schedule.stage_task(PLAN, "unpool")
    if active:
        moe_tail.unpool_stages(mb, task, w_post, post_gain, alpha2, beta2, RANK)
    task, active = schedule.stage_task(PLAN, "out")
    if active:
        moe_tail.out_stage(mb, task, post_gain, beta2, in_gain, a_out, h_next, tap, tap_col, tap_row, RANK, TAP,
                           WHOLE_ROWS,
                           schedule.stage_tasks(PLAN, "out") // schedule.rows(PLAN), schedule.has_stage(PLAN, "qnext"))
    if schedule.has_stage(PLAN, "qnext"):
        task, active = schedule.stage_task(PLAN, "qnext")
        if active:
            qkvg.qnext_stage(mb, task, w_next, proj_out, schedule.stage_tasks(PLAN, "out") // schedule.rows(PLAN))


def launch_layer(scratch, step, layer, bases, attn_ops, moe_ops, tap, tap_slot, proj_in, proj_out, next_qkvg,
                 rank: int, full: bool, rows: int, chain: int, whole_rows: bool, bf16_experts: bool,
                 compile_only: bool, multi_req: bool | None = None, kv_page: int = 64, window: int = WINDOW,
                 max_retries: int = mailbox.DEFAULT_RETRIES):
    """Compile layer ``layer``'s launch (``warmup``), then, unless ``compile_only``, launch it with the binary's code
    range. ``proj_in``, ``proj_out`` and ``next_qkvg``: the fused next-layer QKV projection, ``None`` without it.

    ``multi_req``: ``rows`` one-token requests, ``chain`` 1 (see :func:`layer_plan`; ``None``: the per-kind mode,
    :func:`served_multi_req`). ``kv_page``: tokens a KV page, 64 (BF16 cache) or 16 (SGLang's FP8 e4m3 serving
    cache). ``window``: a sliding layer's attended keys, its own included (SGLang's ``sliding_window - 1``, 2047)."""
    if multi_req is None:
        multi_req = served_multi_req(full, rows, chain)
    if kv_page not in (64, 16) or (kv_page == 16 and attn_ops[6].dtype != torch.float8_e4m3fn):
        raise ValueError("kv_page: 64, or 16 with an FP8 e4m3 cache")
    plan = layer_plan(full, rows, chain, proj_in is None, proj_out is not None, bf16_experts, multi_req)
    if tap is None:
        tap_args = (attn_ops[0], 0, 0)
    else:
        tap_args = (tap, tap_slot * tap.shape[2], tap.stride(0))
    proj_args = (scratch.view(torch.int32) if proj_in is None else proj_in,
                 scratch.view(torch.int32) if proj_out is None else proj_out,
                 attn_ops[0] if next_qkvg is None else next_qkvg)

    def kernel_args(code):
        return (scratch, step, layer, bases, attn_ops, moe_ops, *tap_args, *code, *proj_args, plan.key, rank,
                attn_splits(full, rows, multi_req), 0 if full else window, not full, tap is not None, whole_rows,
                bf16_experts, max_retries, kv_page, multi_req)

    # FP fusion is passed explicitly: both compilers fuse by default today, and upstream Triton turns that default
    # off in 3.10, which would change the numerics silently on a Triton bump.
    options = dict(num_warps=8, enable_fp_fusion=True, **sched_compile_options())
    kernel = tlx_muse_spark_layer_gfx950.warmup(*kernel_args((0, 0)), grid=(plan.grid, ), **options)
    if compile_only:
        return kernel
    tlx_muse_spark_layer_gfx950[(plan.grid, )](*kernel_args(code_warm.text_range(kernel)), **options)
    return kernel
