"""H53: per-stage DSA replay metadata in one launch (opt-in, bitwise on every element a consumer reads).

The EAGLE topk-1 spec step refreshes the DSA attention metadata of three stages on every cycle: the draft decode
steps (one backend per step, siblings of the first), the target verify and the draft extend. The stock replay path
does it in ~12-25 graph nodes per stage (fused kpool metadata kernel with a mostly-empty 1+bs*8192/bs grid,
precompute + full-width page-table copies, DeepGEMM paged-MQA schedules + their copies, pooled tables, the KPool write
plan, the 2D context lengths). ``SGLANG_OPT_DSA_STAGE_METADATA_KERNEL=1`` writes all of them with one kernel per stage
(``kernels/jit/csrc/speculative/h53_stage_meta.cuh``).

Exactness: integer formulas copied from the stock kernels (C division where the stock op is triton, floor where it is
torch); DeepGEMM's schedule is the legacy SM100 algorithm, its SPLIT_KV calibrated against deep_gemm itself at the
first eager call (and the whole schedule compared on a random sweep; any mismatch disables H53). Page tables are
written over each row's live prefix only (the stock path also writes uninitialised precompute tails, which no consumer
reads: they bound reads by the seqlens).

``SGLANG_OPT_DSA_STAGE_METADATA_KERNEL_CHECK=1``: every call also runs the stock path into the real buffers and H53 into shadow buffers, and
compares every element H53 writes (page tables over the live prefix) on the device, captured into the graphs; counts
are logged by ``check_report()`` (spec-step stats). The served values are the stock ones in this mode.
"""

from __future__ import annotations

import logging
import os
import random
from typing import Dict, List, Optional, Tuple

import torch

from sglang.srt.presets.glm53_flash import C1, log_dispatch_once

logger = logging.getLogger(__name__)


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


ENABLED = _on("SGLANG_OPT_DSA_STAGE_METADATA_KERNEL")
CHECK = _on("SGLANG_OPT_DSA_STAGE_METADATA_KERNEL_CHECK")
SHARED_DRAFT_PREFIX = _on("SGLANG_OPT_DSA_DRAFT_SHARED_PREFIX")
DIAG = _on("SGLANG_OPT_DSA_STAGE_METADATA_KERNEL_DIAG")
STAGES = os.environ.get("SGLANG_OPT_DSA_STAGE_METADATA_KERNEL_STAGES", "decode,verify,extend").split(",")
PAGE_CTAS = int(os.environ.get("SGLANG_OPT_DSA_STAGE_METADATA_KERNEL_PAGE_CTAS", "592"))
# One request, one backend, GLM KPool 4 and MTP5. Zero keeps the general kernel.
B1_STAGE = _on("SGLANG_OPT_DSA_B1_STAGE")
BATCH_STAGE = not C1 and _on("SGLANG_OPT_DSA_BATCH_STAGE")

MODE_DECODE, MODE_VERIFY, MODE_EXTEND = 0, 1, 2
_MODE_NAME = {MODE_DECODE: "decode", MODE_VERIFY: "verify", MODE_EXTEND: "extend"}

# Slot layout: must match h53_stage_meta.cuh (enum H53Slot / H53DstSlot).
_G = [
    "mode", "bs", "nb", "next_n", "rows", "max_len", "topk", "kpool", "pps", "ips", "num_sms", "split_main",
    "split_pool", "seq_add", "seq_ptr", "seq_is64", "seq_stride", "req_ptr", "req_is64", "req_stride", "r2t_ptr",
    "r2t_s0", "r2t_s1", "acc_ptr", "acc_is64", "acc_stride", "kp_on", "kp_max_closed", "kp_has_per_q",
    "kp_rpt_cols", "page_ctas", "b1_stage",
]
_D = [
    "cache", "cu", "pt1", "pt1_s0", "rpt", "rpt_s0", "dsa", "dsa_cu", "sexp", "sched", "ctx", "ctx_s0", "ctx_s1",
    "pseq", "prpt", "prpt_s0", "prpt_cols", "psched", "k_req", "k_ws", "k_tls", "k_wloc", "k_wloc_s0", "k_ppq",
    "k_pq", "k_psched", "k_effn",
]
_GI = {k: i for i, k in enumerate(_G)}
_DI = {k: i for i, k in enumerate(_D)}
_BASE, _PER, _MAX_NB = 32, 32, 4
_NSLOT = _BASE + _MAX_NB * _PER
assert len(_G) <= _BASE and len(_D) <= _PER

_logged = set()
_state = {"split": {}, "disabled": None, "calibrated": False, "v2w": None}
_V2_PROBE_ROWS = 1024


def _v2_written(rows: int) -> Optional[bool]:
    """Whether plan_topk_v2 writes a plan for `rows` lengths (the host gate depends on the row count only).
    None: not probed yet and capturing (probing syncs)."""
    if _state["v2w"] is None:
        if _capturing():
            return None
        from sglang.kernels.ops.attention.dsv4.topk import topk_v2_plan_is_written

        dev = torch.device("cuda", torch.cuda.current_device())
        _state["v2w"] = [False] + [
            topk_v2_plan_is_written(torch.ones(r, dtype=torch.int32, device=dev)) for r in range(1, _V2_PROBE_ROWS + 1)]
        w = [r for r in range(1, _V2_PROBE_ROWS + 1) if _state["v2w"][r]]
        _log_once("v2w", "top-k v2 plan written for rows %s", f"{w[0]}..{w[-1]}" if w else "none")
    if rows > _V2_PROBE_ROWS:
        return True
    return _state["v2w"][rows]
_stats = {MODE_DECODE: [0, 0], MODE_VERIFY: [0, 0], MODE_EXTEND: [0, 0]}  # host calls, declines
_check = {}  # mode -> (checked device counter, mismatch device counter)
_last_report = {}


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info("H53 stage meta: " + msg, *args)


def _decline(mode: int, reason: str) -> bool:
    _stats[mode][1] += 1
    _log_once(f"decline:{mode}:{reason}", "%s declined: %s (stock path)", _MODE_NAME[mode], reason)
    return False


def _capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


@torch.compiler.disable
def _module():
    from sglang.kernels.jit.utils import load_jit

    if "mod" not in _state:
        _state["mod"] = load_jit(
            "speculative_h53_stage_meta",
            cuda_files=["speculative/h53_stage_meta.cuh"],
            cuda_wrappers=[("h53_stage_meta", "h53_stage_meta")],
        )
    return _state["mod"]


# ---------------------------------------------------------------------------------------------------------------
# DeepGEMM schedule calibration (legacy SM100 paged-MQA metadata; SPLIT_KV is chosen by deep_gemm's host code)
# ---------------------------------------------------------------------------------------------------------------


def _py_schedule(ctx: List[int], next_n: int, split: int, num_sms: int) -> List[Tuple[int, int]]:
    """CPU model of sm100_paged_mqa_logits_metadata (non-varlen): ctx = per-request context length."""
    m = 0xFFFFFFFF
    prefix, acc = [], 0
    for c in ctx:
        acc = (acc + ((c + split - 1) // split) * next_n) & m
        prefix.append(acc)
    total = prefix[-1] if prefix else 0
    q, rem = total // num_sms, total % num_sms
    out = []
    for sm in range(num_sms + 1):
        w = (sm * q + min(sm, rem)) & m
        lo, hi = 0, len(prefix)
        while lo < hi:
            mid = (lo + hi) // 2
            if prefix[mid] <= w:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(prefix):
            w_in = w - (prefix[lo - 1] if lo else 0)
            out.append((lo * next_n, w_in // next_n))
        else:
            out.append((len(prefix) * next_n, 0))
    return out


def _dg_schedule(lens2d: torch.Tensor, block_kv: int, num_sms: int) -> List[Tuple[int, int]]:
    import deep_gemm

    s = deep_gemm.get_paged_mqa_logits_metadata(lens2d, block_kv, num_sms).cpu().tolist()
    return [tuple(r) for r in s]


def _calibrate(block_kvs, num_sms: int, device) -> bool:
    """Find SPLIT_KV per block_kv such that the CPU model equals deep_gemm on a random sweep; eager only."""
    rng = random.Random(53)
    for bkv in sorted(set(block_kvs)):
        if bkv in _state["split"]:
            continue
        cases = []
        for _ in range(48):
            r = rng.choice([1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, 96])
            nn = rng.choice([1, 1, 2, 5, 6]) if r <= 16 else 1
            hi = rng.choice([2000, 40000, 300000, 1100000])
            cases.append([[rng.randint(1, hi) for _ in range(nn)] for _ in range(r)])
        # 2D [R, N] lens; the schedule reads the last column (kIsContextLens2D) and N tokens per request
        dg = []
        for c in cases:
            t = torch.tensor(c, dtype=torch.int32, device=device)
            dg.append(_dg_schedule(t, bkv, num_sms))
        found = None
        for split in (bkv, 2 * bkv, 4 * bkv, 8 * bkv, 16 * bkv, 32 * bkv):
            if all(_py_schedule([row[-1] for row in c], len(c[0]), split, num_sms) == d for c, d in zip(cases, dg)):
                found = split
                break
        if found is None:
            _state["disabled"] = f"no SPLIT_KV reproduces deep_gemm schedules for block_kv {bkv}"
            logger.warning("H53 stage meta: %s; H53 off", _state["disabled"])
            return False
        _state["split"][bkv] = found
        _log_once(f"split:{bkv}", "deep_gemm paged-MQA schedule SPLIT_KV %d for block_kv %d (48 random cases equal)",
                  found, bkv)
    return True


# ---------------------------------------------------------------------------------------------------------------
# Slot building
# ---------------------------------------------------------------------------------------------------------------


def _ptr(t: Optional[torch.Tensor]) -> int:
    return 0 if t is None else t.data_ptr()


def _int_vec(t: torch.Tensor) -> Tuple[int, int, int]:
    assert t.dtype in (torch.int32, torch.int64), t.dtype
    return t.data_ptr(), int(t.dtype == torch.int64), t.stride(0)


def _check_i32(t: Optional[torch.Tensor], name: str, numel_min: int = 0) -> Optional[str]:
    if t is None:
        return None
    if t.dtype != torch.int32:
        return f"{name} dtype {t.dtype}"
    if not t.is_contiguous():
        return f"{name} not contiguous"
    if t.numel() < numel_min:
        return f"{name} numel {t.numel()} < {numel_min}"
    return None


class _Plan:
    """Slots for one (stage, bs) plus the CHECK compare spec. Rebuilt when any buffer pointer changes."""

    def __init__(self, mode, slots, dsts, page_spec, key):
        self.mode = mode
        self.slots = slots  # CPU int64 [_NSLOT]
        self.dsts = dsts  # per backend: {field: (tensor, compare_numel or None for page tables)}
        self.page_spec = page_spec  # (rows, max_len, pps, kpool, next_n, add) for the live masks
        self.key = key
        self.shadow = None
        self.shadow_slots = None
        self.refresh = []


_plans: Dict[tuple, _Plan] = {}


def _metadata_dsts(backend, md, mode: int, bs: int, n: int) -> Tuple[Optional[str], dict]:
    """The destination buffers of one backend's metadata, with the element counts H53 writes."""
    if getattr(md, "flashmla_metadata", None) is not None:
        return "flashmla metadata", {}
    if getattr(md, "indexer_page_table", None) is not None:
        return "indexer page table", {}
    rows = bs if mode == MODE_DECODE else bs * n
    d = {}
    for name, t, need in (
        ("cache", md.cache_seqlens_int32, bs),
        ("cu", md.cu_seqlens_k, bs + 1),
        ("dsa", md.dsa_cache_seqlens_int32, rows),
        ("dsa_cu", md.dsa_cu_seqlens_k, rows + 1),
    ):
        err = _check_i32(t, name, need)
        if t is None or err:
            return err or f"{name} missing", {}
        d[name] = (t, need)
    if md.cache_seqlens_int32.numel() != bs:
        return "cache_seqlens buffer != bs (the 2D schedule lens view the whole buffer)", {}
    if mode != MODE_DECODE:
        t = md.dsa_seqlens_expanded
        err = _check_i32(t, "dsa_seqlens_expanded", rows)
        if t is None or err:
            return err or "dsa_seqlens_expanded missing", {}
        if mode == MODE_EXTEND and t.numel() != rows:
            return f"dsa_seqlens_expanded numel {t.numel()} != {rows} (schedule reads the whole buffer)", {}
        d["sexp"] = (t, rows)
    # page tables
    if md.page_table_1 is not None:
        t = md.page_table_1
        if t.dtype != torch.int32 or t.stride(1) != 1 or t.shape[0] < rows:
            return "page_table_1 layout", {}
        d["pt1"] = (t, None)
    rpt = md.real_page_table
    if rpt is None or rpt.dtype != torch.int32 or rpt.stride(1) != 1 or rpt.shape[0] < rows:
        return "real_page_table layout", {}
    if md.page_table_1 is not None and rpt.data_ptr() == md.page_table_1.data_ptr():
        return "real_page_table aliases page_table_1 (page size 1)", {}
    d["rpt"] = (rpt, None)
    # schedule + 2D context lens
    sched = md.paged_mqa_schedule_metadata
    if sched is None:
        return "no paged-MQA schedule buffer", {}
    if sched.dtype != torch.int32 or not sched.is_contiguous() or sched.dim() != 2 or sched.shape[1] != 2:
        return f"schedule layout {tuple(sched.shape)}", {}
    d["sched"] = (sched, sched.numel())
    ctx = md.paged_mqa_ctx_lens_2d
    if ctx is None:
        return "paged_mqa_ctx_lens_2d not set yet", {}
    if ctx.dtype != torch.int32 or ctx.dim() != 2:
        return "paged_mqa_ctx_lens_2d layout", {}
    want = (bs, n) if mode == MODE_VERIFY else ((bs, 1) if mode == MODE_DECODE else (rows, 1))
    if tuple(ctx.shape) != want:
        return f"paged_mqa_ctx_lens_2d shape {tuple(ctx.shape)} != {want}", {}
    d["ctx"] = (ctx, None)
    # pooled
    if mode == MODE_DECODE:
        if md.pooled_cache_seqlens_int32 is not None:
            t = md.pooled_cache_seqlens_int32
            err = _check_i32(t, "pooled_cache_seqlens", bs)
            if err:
                return err, {}
            if t.numel() != bs and md.pooled_paged_mqa_schedule_metadata is not None:
                return "pooled seqlens buffer != bs (pool schedule reads the whole buffer)", {}
            d["pseq"] = (t, bs)
        if md.pooled_paged_mqa_schedule_metadata is not None:
            t = md.pooled_paged_mqa_schedule_metadata
            if t.dtype != torch.int32 or not t.is_contiguous() or t.shape != sched.shape:
                return "pooled schedule layout", {}
            d["psched"] = (t, t.numel())
    if md.pooled_real_page_table is not None:
        t = md.pooled_real_page_table
        if t.dtype != torch.int32 or t.stride(1) != 1 or t.shape[0] < rows:
            return "pooled real page table layout", {}
        d["prpt"] = (t, None)
    plan = md.kpool_write_plan
    if plan is not None:
        if getattr(plan, "pool_context_lens_per_req", None) is not None:
            return "kpool pool_context_lens_per_req", {}
        if plan.req.dtype != torch.int64 or plan.write_loc.dtype != torch.int64 or plan.write_loc.stride(1) != 1:
            return "kpool plan dtypes", {}
        if plan.write_loc.shape[0] != bs:
            return "kpool write_loc rows", {}
        d["k_req"] = (plan.req, bs)
        for nm, t in (("k_ws", plan.write_start), ("k_tls", plan.tail_logical_start)):
            err = _check_i32(t, nm, bs)
            if err:
                return err, {}
            d[nm] = (t, bs)
        d["k_wloc"] = (plan.write_loc, None)
        npq = 1 if mode == MODE_DECODE else n
        if plan.pool_seqlens_per_q is not None:
            for nm, t in (("k_ppq", plan.pool_seqlens_per_q), ("k_pq", plan.seqlens_per_q)):
                err = _check_i32(t, nm, bs * npq)
                if t is None or err:
                    return err or "per-q buffer missing", {}
                d[nm] = (t, bs * npq)
            if plan.pool_schedule_metadata is not None:
                if plan.pool_seqlens_per_q.numel() != bs * npq:
                    return "pool_seqlens_per_q buffer != rows (plan schedule reads the whole buffer)", {}
                t = plan.pool_schedule_metadata
                if t.dtype != torch.int32 or not t.is_contiguous() or t.shape != sched.shape:
                    return "plan schedule layout", {}
                d["k_psched"] = (t, t.numel())
        elif plan.pool_schedule_metadata is not None:
            return "plan schedule without per-q lens", {}
        if plan.effective_n_per_batch is not None:
            if mode != MODE_EXTEND:
                return "effective_n outside extend", {}
            err = _check_i32(plan.effective_n_per_batch, "k_effn", bs)
            if err:
                return err, {}
            d["k_effn"] = (plan.effective_n_per_batch, bs)
    return None, d


def _common_checks(backend) -> Optional[str]:
    if _state["disabled"]:
        return _state["disabled"]
    if not backend.experimental_kpool_metadata_fusion or backend.dsa_index_kpool <= 1:
        return "kpool metadata fusion off"
    if backend.physical_page_size <= 1:
        return "page size 1"
    if getattr(backend, "dsa_shards_index_k", False):
        return "DCP-sharded index"
    if backend._read_v2p() is not None:
        return "virtual page table"
    from sglang.srt.layers.attention.dsa.utils import _use_torch_mqa_logits

    if _use_torch_mqa_logits():
        return "torch paged-MQA fallback"
    from sglang.srt.utils.device import is_sm100_supported

    if not is_sm100_supported():
        return "not SM100"
    rt = backend.req_to_token
    if rt.dtype != torch.int32:
        return f"req_to_token dtype {rt.dtype}"
    return None


def _build(mode, backends, mds, bs, seq_lens, req_pool_indices, acc, add) -> Tuple[Optional[str], Optional[_Plan]]:
    b0 = backends[0]
    n = 1 if mode == MODE_DECODE else b0.speculative_num_draft_tokens
    rows = bs if mode == MODE_DECODE else bs * n
    dsts = []
    for be, md in zip(backends, mds):
        err, d = _metadata_dsts(be, md, mode, bs, n)
        if err:
            return err, None
        dsts.append(d)
    if any(set(d) != set(dsts[0]) for d in dsts):
        return "siblings expose different buffers", None
    # Top-k v2 plans: plan_topk_v2 writes them only for some row counts (host gate on the count); otherwise the
    # stock refresh launches nothing or copies an unwritten buffer that no consumer reads at that count. When it
    # does write, rerun the stock refresh after the H53 launch (it reads the seqlens H53 wrote; same values).
    refresh = []
    for be, md in zip(backends, mds):
        cands = [("dsa", md.topk_v2_plan, md.dsa_seqlens_expanded, None),
                 ("pool", md.pooled_topk_v2_plan, md.pooled_cache_seqlens_int32, None)]
        kp = md.kpool_write_plan
        if kp is not None:
            cands.append(("kplan", getattr(kp, "pool_topk_v2_plan", None), kp.pool_seqlens_per_q, None))
        for kind, t, lens, _ in cands:
            if t is None:
                continue
            if lens is None:
                return f"top-k v2 plan ({kind}) without lengths", None
            w = _v2_written(int(lens.shape[0]))
            if w is None:
                return "top-k v2 plan gate not probed yet (first call under capture)", None
            if not w:
                continue
            if mode == MODE_DECODE:
                return f"top-k v2 plan ({kind}) written at decode rows {int(lens.shape[0])}", None
            if kind == "dsa":
                refresh.append(lambda be=be, md=md: be._refresh_topk_v2_plan(md))
            else:
                from sglang.srt.layers.attention.dsa.kpool_fp8_index import refresh_kpool_topk_v2_plan

                refresh.append(lambda t=t, lens=lens, f=refresh_kpool_topk_v2_plan: f(plan=t, pool_lens=lens))
    if mode == MODE_DECODE:
        pt = mds[0].page_table_1
        max_len = pt.shape[1] if pt is not None else b0.max_kv_len
    else:
        max_len = b0._graph_page_table_width(mds[0])
    num_sms = mds[0].paged_mqa_schedule_metadata.shape[0] - 1
    ips = b0._kpool_index_page_size()
    if not _state["calibrated"]:
        if _capturing():
            return "schedule not calibrated yet (first call under capture)", None
        if not _calibrate([64, ips], num_sms, seq_lens.device):
            return _state["disabled"], None
        _state["calibrated"] = True
    if 64 not in _state["split"] or ips not in _state["split"]:
        return "schedule split missing", None
    for be in backends:
        if be._kpool_index_page_size() != ips or be.real_page_span != b0.real_page_span:
            return "siblings differ in page geometry", None
    rpt_cols = mds[0].real_page_table.shape[1]
    if any(md.real_page_table.shape[1] != rpt_cols for md in mds):
        return "siblings differ in real page table width", None
    plan0 = mds[0].kpool_write_plan
    s = [0] * _NSLOT
    g = dict(
        mode=mode, bs=bs, nb=len(backends), next_n=n, rows=rows, max_len=max_len, topk=b0.dsa_index_topk,
        kpool=b0.dsa_index_kpool, pps=b0.real_page_span, ips=ips, num_sms=num_sms, split_main=_state["split"][64],
        split_pool=_state["split"][ips], seq_add=add, r2t_ptr=b0.req_to_token.data_ptr(),
        r2t_s0=b0.req_to_token.stride(0), r2t_s1=b0.req_to_token.stride(1), kp_on=int(plan0 is not None),
        kp_max_closed=plan0.write_loc.shape[1] if plan0 is not None else 0,
        kp_has_per_q=int(plan0 is not None and plan0.pool_seqlens_per_q is not None), kp_rpt_cols=rpt_cols,
        page_ctas=PAGE_CTAS, b1_stage=int(B1_STAGE) | (int(BATCH_STAGE) << 1),
    )
    g["seq_ptr"], g["seq_is64"], g["seq_stride"] = _int_vec(seq_lens)
    g["req_ptr"], g["req_is64"], g["req_stride"] = _int_vec(req_pool_indices)
    if acc is not None:
        g["acc_ptr"], g["acc_is64"], g["acc_stride"] = _int_vec(acc)
    elif "k_effn" in dsts[0]:
        return "effective_n buffer without num_accept_tokens", None
    for k, v in g.items():
        s[_GI[k]] = int(v)
    for j, d in enumerate(dsts):
        base = _BASE + j * _PER
        for k, (t, _) in d.items():
            s[base + _DI[k]] = t.data_ptr()
        if "pt1" in d:
            s[base + _DI["pt1_s0"]] = d["pt1"][0].stride(0)
        s[base + _DI["rpt_s0"]] = d["rpt"][0].stride(0)
        s[base + _DI["ctx_s0"]] = d["ctx"][0].stride(0)
        s[base + _DI["ctx_s1"]] = d["ctx"][0].stride(1)
        if "prpt" in d:
            s[base + _DI["prpt_s0"]] = d["prpt"][0].stride(0)
            s[base + _DI["prpt_cols"]] = d["prpt"][0].shape[1]
        if "k_wloc" in d:
            s[base + _DI["k_wloc_s0"]] = d["k_wloc"][0].stride(0)
    slots = torch.tensor(s, dtype=torch.int64, device="cpu")
    page_spec = (rows, max_len, b0.real_page_span, b0.dsa_index_kpool, n, add, bs)
    pl = _Plan(mode, slots, dsts, page_spec, None)
    pl.refresh = refresh
    return None, pl


def _get_plan(mode, backends, mds, bs, seq_lens, req_pool_indices, acc, add):
    tensors = [seq_lens, req_pool_indices, acc, backends[0].req_to_token]
    for md in mds:
        tensors += [md.cache_seqlens_int32, md.cu_seqlens_k, md.page_table_1, md.real_page_table,
                    md.dsa_cache_seqlens_int32, md.dsa_cu_seqlens_k, md.dsa_seqlens_expanded,
                    md.paged_mqa_schedule_metadata, md.paged_mqa_ctx_lens_2d, md.pooled_cache_seqlens_int32,
                    md.pooled_real_page_table, md.pooled_paged_mqa_schedule_metadata]
        p = md.kpool_write_plan
        if p is not None:
            tensors += [p.req, p.write_start, p.tail_logical_start, p.write_loc, p.pool_seqlens_per_q,
                        p.seqlens_per_q, p.pool_schedule_metadata, p.effective_n_per_batch]
    key = (mode, bs, add, tuple(id(b) for b in backends)) + tuple(
        (_ptr(t), None if t is None else (tuple(t.shape), tuple(t.stride()), t.dtype)) for t in tensors)
    pl = _plans.get(key)
    if pl is None:
        err, pl = _build(mode, backends, mds, bs, seq_lens, req_pool_indices, acc, add)
        if err:
            return err, None
        pl.key = key
        _plans[key] = pl
        if DIAG:
            _log_once(f"diag:{mode}:{bs}", "%s bs %d plan: %s", _MODE_NAME[mode], bs,
                      {k: v for k, v in zip(_G, pl.slots.tolist()) if not k.endswith("ptr")})
            for j, d in enumerate(pl.dsts):
                _log_once(f"diagd:{mode}:{bs}:{j}", "%s bs %d dst %d: %s", _MODE_NAME[mode], bs, j,
                          {k: (tuple(t.shape), str(t.dtype).replace("torch.", ""), cnt) for k, (t, cnt) in d.items()})
    return None, pl


def _launch(slots: torch.Tensor, anchor: torch.Tensor) -> None:
    _module().h53_stage_meta(slots, anchor)
    log_dispatch_once("h53_stage_meta", __file__, b1=B1_STAGE, batch=BATCH_STAGE)


# ---------------------------------------------------------------------------------------------------------------
# CHECK: shadow launch + on-device compare (captured)
# ---------------------------------------------------------------------------------------------------------------


_SENT = -1515870811  # 0xA5A5A5A5 as int32


def _check_counters(mode, device):
    c = _check.get(mode)
    if c is None:
        c = (torch.zeros(1, dtype=torch.int64, device=device), torch.zeros(1, dtype=torch.int64, device=device),
             torch.zeros(1, dtype=torch.int64, device=device))
        _check[mode] = c
    return c


def _live_cols(pl: _Plan, seq_lens: torch.Tensor) -> torch.Tensor:
    rows, max_len, pps, kpool, n, add, bs = pl.page_spec
    s = seq_lens[:bs].to(torch.int32)
    if pl.mode == MODE_DECODE:
        kv = s + add
    elif pl.mode == MODE_VERIFY:
        kv = (s + n).repeat_interleave(n)
    else:
        kv = s.repeat_interleave(n)
    blocks = torch.div(kv + 127, 128, rounding_mode="trunc").clamp(min=0, max=(max_len + 127) // 128)
    return (blocks * 128).clamp(max=max_len).to(torch.int64)  # [rows]


def _run_check(pl: _Plan, seq_lens: torch.Tensor, anchor: torch.Tensor) -> None:
    device = anchor.device
    if pl.shadow is None:
        shadow = []
        s = pl.slots.clone()
        for j, d in enumerate(pl.dsts):
            sd = {}
            for k, (t, cnt) in d.items():
                st = torch.empty_like(t)
                sd[k] = st
                s[_BASE + j * _PER + _DI[k]] = st.data_ptr()
            shadow.append(sd)
        pl.shadow, pl.shadow_slots = shadow, s
    for sd in pl.shadow:
        for st in sd.values():
            st.fill_(_SENT)
    _launch(pl.shadow_slots, anchor)
    checked, bad, bad_first = _check_counters(pl.mode, device)
    rows, max_len, pps, kpool, n, add, bs = pl.page_spec
    live = _live_cols(pl, seq_lens)  # [rows]
    for j, d in enumerate(pl.dsts):
        for k, (t, cnt) in d.items():
            st = pl.shadow[j][k]
            if cnt is not None:
                diff = (st.reshape(-1)[:cnt] != t.reshape(-1)[:cnt]).sum()
            elif k in ("pt1", "rpt", "prpt"):
                div = 1 if k == "pt1" else (pps if k == "rpt" else pps * kpool)
                lc = torch.div(live + div - 1, div, rounding_mode="floor")
                if k == "prpt":
                    lc = lc.clamp(max=t.shape[1])
                cols = torch.arange(t.shape[1], device=device)
                mask = cols[None, :] < lc[:, None]
                diff = ((st[:rows] != t[:rows]) & mask).sum()
            elif k == "ctx":
                diff = (st != t).sum()
            elif k == "k_wloc":
                diff = (st[:bs] != t[:bs]).sum()
            else:
                continue
            bad.add_(diff)
            bad_first.add_(torch.where((bad_first == 0) & (diff > 0), 1000 * (j + 1) + _DI[k], 0))
    checked.add_(1)


def check_report(force: bool = False) -> Optional[str]:
    """Read the CHECK counters (one D2H per stage); call outside capture."""
    if not CHECK or not _check or _capturing():
        return None
    parts = []
    for mode, (c, b, f) in sorted(_check.items()):
        cv, bv, fv = int(c.item()), int(b.item()), int(f.item())
        parts.append(f"{_MODE_NAME[mode]} checked {cv} mismatched {bv}" + (f" first dst/field code {fv}" if bv else ""))
    msg = "; ".join(parts)
    if force or msg != _last_report.get("m"):
        _last_report["m"] = msg
        logger.info("H53 CHECK: %s; host calls/declines %s", msg,
                    {_MODE_NAME[m]: tuple(v) for m, v in _stats.items()})
    return msg


# ---------------------------------------------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------------------------------------------


def bind_shared_draft_prefix(runner) -> None:
    """Bind the read-only DSA prefix before capturing any draft graph variant.

    Keep the individual metadata allocations intact. H53 declines and its
    CHECK reference can therefore still fill all siblings normally. The
    captured forwards read step zero in either case. Counters, write slots,
    positions and indexer results stay local to the draft steps.
    """
    if not (ENABLED and SHARED_DRAFT_PREFIX and "decode" in STAGES):
        return
    from sglang.srt.layers.attention.dsa_backend import (
        DeepseekSparseAttnBackend,
        DeepseekSparseAttnMultiStepBackend,
    )
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend,
    )
    from sglang.srt.runtime_context import get_exec, get_spec

    multi = runner.draft_attn_backend
    if type(multi) is not DeepseekSparseAttnMultiStepBackend:
        return
    multi._h53_shared_prefix = None
    if (
        runner.max_bs != 1
        or runner.attn_dp_size != 1
        or runner.pp_size != 1
        or runner.topk != 1
        or type(runner.backend) is not FullCudaGraphBackend
        or get_exec().overlap.enable_two_batch_overlap
        or get_spec().speculative_algorithm != "EAGLE"
        or get_spec().speculative_adaptive
        or getattr(runner.model_runner.model_config.hf_config, "model_type", None) != "glm5_next"
    ):
        return
    steps = tuple(multi.attn_backends)
    if len(steps) != multi.speculative_num_steps - 1 or not 2 <= len(steps) <= 5:
        return
    first = steps[0]
    if not all(
        type(be) is DeepseekSparseAttnBackend
        and be.req_to_token is first.req_to_token
        and be.max_kv_len == first.max_kv_len
        and be.dsa_index_topk == 2048
        and be.dsa_index_kpool == 4
        and be.physical_page_size == 64
        and be.dsa_decode_impl == be.dsa_prefill_impl == "trtllm"
        and not be.draft_decode_len
        and not be.requires_eager_metadata
        and not be.needs_cpu_seq_lens
        and be.attn_dcp_size == 1
        and be.hisparse_coordinator is None
        and _common_checks(be) is None
        for be in steps
    ):
        return
    mds = tuple(be.decode_cuda_graph_metadata.get(1) for be in steps)
    if any(md is None or md is not be.forward_metadata for be, md in zip(steps, mds)):
        return
    for be in steps[1:]:
        be.forward_metadata = mds[0]
    multi._h53_shared_prefix = (steps, mds)
    _log_once("shared:capture", "BS=1 draft graphs share one prefix across %d steps", len(steps))


def _uses_shared_prefix(multi, bs, backends, mds):
    state = getattr(multi, "_h53_shared_prefix", None)
    if bs != 1 or state is None:
        return False
    bound, captured = state
    return len(bound) == len(backends) and all(
        be is expected and md is frozen and not be.draft_decode_len
        for be, expected, md, frozen in zip(backends, bound, mds, captured)
    )


def _stage_meta_decode_multi_impl(multi, forward_batch) -> bool:
    """DeepseekSparseAttnMultiStepBackend._init_forward_metadata_replay (CUDA, kpool fusion path)."""
    if not ENABLED or "decode" not in STAGES:
        return False
    _stats[MODE_DECODE][0] += 1
    backends = multi.attn_backends[: multi.speculative_num_steps - 1]
    if backends and backends[0].draft_decode_len:
        backends = list(multi.attn_backends)  # the stock chain branch refreshes every backend
    if not backends:
        return _decline(MODE_DECODE, "no draft backends")
    err = _common_checks(backends[0])
    if err:
        return _decline(MODE_DECODE, err)
    bs = forward_batch.batch_size
    mds = [be.decode_cuda_graph_metadata.get(bs) for be in backends]
    if any(md is None for md in mds):
        return _decline(MODE_DECODE, "no graph metadata for bs")
    seq_lens = forward_batch.seq_lens[:bs]
    req = forward_batch.req_pool_indices[:bs]
    shared = SHARED_DRAFT_PREFIX and _uses_shared_prefix(multi, bs, backends, mds)
    # H53 takes at most four destination slots. A six-step draft has
    # five backends, but a single verified shared prefix still uses one
    # destination. Keep distinct, disjoint groups if no shared binding or
    # a different graph shape is present.
    groups = [(backends[:1], mds[:1], 0)] if shared else [
        (backends[i : i + _MAX_NB], mds[i : i + _MAX_NB], 0)
        for i in range(0, len(backends), _MAX_NB)
    ]
    if backends[0].draft_decode_len:
        groups = [([be], [md], be.draft_decode_len) for be, md in zip(backends, mds)]
    plans = []
    for bes, ms, add in groups:
        err, pl = _get_plan(MODE_DECODE, bes, ms, bs, seq_lens, req, None, add)
        if err:
            return _decline(MODE_DECODE, err)
        plans.append(pl)
    if CHECK:
        multi._h53_stock_replay(forward_batch)
        for pl in plans:
            _run_check(pl, seq_lens, seq_lens)
        return True
    for be in backends:
        be.set_dsa_prefill_impl(forward_batch=None)
    for pl in plans:
        _launch(pl.slots, seq_lens)
    for be, md in zip(backends, mds):
        be.forward_metadata = mds[0] if shared else md
    if shared:
        _log_once("shared:replay", "BS=1 draft metadata writes one shared prefix")
    _log_once("on:decode", "decode (draft steps) on: %d backends in %d launch(es)", len(backends), len(plans))
    return True


def _stage_meta_apply_impl(backend, bs, req_pool_indices, seq_lens, forward_mode, spec_info) -> bool:
    """DeepseekSparseAttnBackend._apply_cuda_graph_metadata for target verify / draft extend v2 (CUDA)."""
    if not ENABLED:
        return False
    if forward_mode.is_target_verify():
        mode = MODE_VERIFY
    elif forward_mode.is_draft_extend_v2():
        mode = MODE_EXTEND
    else:
        return False
    if _MODE_NAME[mode] not in STAGES:
        return False
    _stats[mode][0] += 1
    err = _common_checks(backend)
    if err:
        return _decline(mode, err)
    md = backend.decode_cuda_graph_metadata.get(bs)
    if md is None:
        return _decline(mode, "no graph metadata for bs")
    n = backend.speculative_num_draft_tokens
    if not n or n < 2:
        return _decline(mode, "next_n < 2")
    acc = None
    if mode == MODE_EXTEND and spec_info is not None:
        acc = getattr(spec_info, "num_accept_tokens", None)
        if acc is not None:
            acc = acc[:bs]
    seq_lens = seq_lens[:bs]
    req = req_pool_indices[:bs]
    err, pl = _get_plan(mode, [backend], [md], bs, seq_lens, req, acc, 0)
    if err:
        return _decline(mode, err)
    if CHECK:
        return False  # caller runs the stock path, then calls stage_meta_apply_check
    backend.set_dsa_prefill_impl(forward_batch=None)
    _launch(pl.slots, seq_lens)
    for f in pl.refresh:
        f()
    backend.forward_metadata = md
    _log_once(f"on:{mode}", "%s on (one launch)", _MODE_NAME[mode])
    return True


def _stage_meta_apply_check_impl(backend, bs, req_pool_indices, seq_lens, forward_mode, spec_info) -> None:
    """CHECK mode, after the stock _apply_cuda_graph_metadata: shadow H53 launch + compare."""
    if not (ENABLED and CHECK):
        return
    mode = MODE_VERIFY if forward_mode.is_target_verify() else (
        MODE_EXTEND if forward_mode.is_draft_extend_v2() else None)
    if mode is None or _MODE_NAME[mode] not in STAGES or _common_checks(backend):
        return
    md = backend.decode_cuda_graph_metadata.get(bs)
    if md is None:
        return
    acc = None
    if mode == MODE_EXTEND and spec_info is not None:
        acc = getattr(spec_info, "num_accept_tokens", None)
        if acc is not None:
            acc = acc[:bs]
    err, pl = _get_plan(mode, [backend], [md], bs, seq_lens[:bs], req_pool_indices[:bs], acc, 0)
    if err:
        _decline(mode, err)
        return
    _run_check(pl, seq_lens[:bs], seq_lens)


def _guard(fn, mode_of, *args):
    """Any H53 exception disables H53 for the process (stock path from then on) instead of killing the server."""
    if _state["disabled"]:
        return False
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        _state["disabled"] = f"exception in {fn.__name__}: {e!r}"
        logger.exception("H53 stage meta: %s; H53 off", _state["disabled"])
        return False


def stage_meta_decode_multi(multi, forward_batch) -> bool:
    if not ENABLED:
        return False
    return _guard(_stage_meta_decode_multi_impl, None, multi, forward_batch)


def stage_meta_apply(backend, bs, req_pool_indices, seq_lens, forward_mode, spec_info) -> bool:
    if not ENABLED:
        return False
    return _guard(_stage_meta_apply_impl, None, backend, bs, req_pool_indices, seq_lens, forward_mode, spec_info)


def stage_meta_apply_check(backend, bs, req_pool_indices, seq_lens, forward_mode, spec_info) -> None:
    if not ENABLED:
        return None
    _guard(_stage_meta_apply_check_impl, None, backend, bs, req_pool_indices, seq_lens, forward_mode, spec_info)
