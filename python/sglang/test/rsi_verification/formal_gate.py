"""Gate 1: Z3 SMT arithmetic and ordering proofs with deterministic bounded fallback."""

from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Optional, Sequence, Tuple, Union

import msgspec

from sglang.srt.managers.policy_sandbox import WaitingReqView
from sglang.srt.mem_cache.evict_policy import EvictionNodeView
from sglang.srt.mem_cache.kv.alloc.demand import request_demand
from sglang.srt.mem_cache.prefill_budget import estimate_swa_kv_tokens

try:
    import z3  # type: ignore[import-untyped]

    _HAS_Z3 = True
except ImportError:
    z3 = None
    _HAS_Z3 = False


def has_z3() -> bool:
    return _HAS_Z3


class ProofResult(msgspec.Struct, frozen=True):
    passed: bool
    theorem: str
    backend: str
    counterexample: Optional[str] = None


def sglang_swa_z3_expr(
    extend_input_len: Any,
    max_new_tokens: Any,
    *,
    sliding_window_size: Any,
    page_size: Any,
    host_hit_Pages: Any = 0,
) -> Any:
    """Symbolic Z3 encoding of `estimate_swa_kv_tokens` in prefill_budget.py."""
    tail_raw = extend_input_len - sliding_window_size
    allocated_tail = z3.If(tail_raw > 0, tail_raw, 0)
    span = extend_input_len + max_new_tokens
    capped_span = z3.If(span < sliding_window_size, span, sliding_window_size)
    return allocated_tail + capped_span + page_size + host_hit_Pages * page_size


def verify_swa_admission_invariants(
    concrete_fn: Callable[..., int] = estimate_swa_kv_tokens,
    symbolic_z3_fn: Optional[Callable[..., Any]] = sglang_swa_z3_expr,
    *,
    backend: str = "auto",
) -> ProofResult:
    """Prove quiescent-pool admissibility, chunk monotonicity, and step coverage."""
    use_z3 = _HAS_Z3 if backend == "auto" else (backend == "z3")
    if use_z3 and symbolic_z3_fn is not None:
        if not _HAS_Z3:
            raise RuntimeError("z3 backend requested, but z3-solver is not installed")
        solver = z3.Solver()
        page = z3.Int("page_size")
        window = z3.Int("window_size")
        ext = z3.Int("extend_input_len")
        max_new = z3.Int("max_new_tokens")
        locked = z3.Int("cached_locked")
        capacity = z3.Int("pool_capacity")
        c_small = z3.Int("chunk_small")
        c_large = z3.Int("chunk_large")

        solver.add(page >= 1, page <= 256)
        solver.add(window >= page, window <= 131072)
        solver.add(ext >= 1, ext <= 131072)
        solver.add(max_new >= 0, max_new <= 65536)
        solver.add(locked >= 0, locked <= window)
        # Pool holds at least two windows plus two rounding pages.
        solver.add(capacity >= 2 * window + 2 * page)
        solver.add(c_small >= 1, c_large >= c_small, c_large <= 131072)

        min_ext = z3.If(ext < page, ext, page)
        res_resume = symbolic_z3_fn(
            min_ext,
            1,
            sliding_window_size=window,
            page_size=page,
            host_hit_Pages=0,
        )
        solver.push()
        solver.add(locked + res_resume > capacity)
        if solver.check() == z3.sat:
            return ProofResult(
                False,
                "quiescent_window_admissibility",
                "z3",
                str(solver.model()),
            )
        solver.pop()

        r_small = symbolic_z3_fn(
            c_small,
            max_new,
            sliding_window_size=window,
            page_size=page,
            host_hit_Pages=0,
        )
        r_large = symbolic_z3_fn(
            c_large,
            max_new,
            sliding_window_size=window,
            page_size=page,
            host_hit_Pages=0,
        )
        solver.push()
        solver.add(r_small > r_large)
        if solver.check() == z3.sat:
            return ProofResult(
                False,
                "swa_chunk_monotonicity",
                "z3",
                str(solver.model()),
            )
        solver.pop()

        step_need = z3.If(c_small < window, c_small, window) + page
        solver.push()
        solver.add(r_small < step_need)
        if solver.check() == z3.sat:
            return ProofResult(
                False,
                "swa_step_coverage",
                "z3",
                str(solver.model()),
            )
        solver.pop()

    # Always run concrete boundary verification as well so Python callables without
    # a separate symbolic encoding are directly checked on critical corner points.
    pages = (1, 16, 64, 128)
    for ps in pages:
        for win_mult in (1, 2, 8, 32):
            win = ps * win_mult
            capacity = 2 * win + 2 * ps
            locked = win
            for resume_len in (1, max(1, ps // 2), ps):
                res = concrete_fn(
                    resume_len,
                    1,
                    sliding_window_size=win,
                    page_size=ps,
                    host_hit_length=0,
                )
                if locked + res > capacity:
                    return ProofResult(
                        False,
                        "quiescent_window_admissibility",
                        "z3+bounded" if (use_z3 and symbolic_z3_fn) else "bounded",
                        f"page_size={ps}, window={win}, resume_len={resume_len}, "
                        f"locked={locked}, reserved={res}, capacity={capacity}",
                    )
            chunks = tuple(
                sorted({1, max(1, ps - 1), ps, ps + 1, win, win + ps, 2 * win})
            )
            for max_new in (0, 1, ps, win):
                prev: Optional[int] = None
                for c in chunks:
                    cur = concrete_fn(
                        c,
                        max_new,
                        sliding_window_size=win,
                        page_size=ps,
                        host_hit_length=0,
                    )
                    if cur < min(c, win) + ps:
                        return ProofResult(
                            False,
                            "swa_step_coverage",
                            "bounded",
                            f"page_size={ps}, window={win}, chunk={c}, reserved={cur}",
                        )
                    if prev is not None and prev > cur:
                        return ProofResult(
                            False,
                            "swa_chunk_monotonicity",
                            "bounded",
                            f"page_size={ps}, window={win}, max_new={max_new}: "
                            f"prev={prev} > cur={cur} at chunk={c}",
                        )
                    prev = cur

    return ProofResult(
        True,
        "swa_admission_invariants",
        "z3+bounded" if (use_z3 and symbolic_z3_fn is not None) else "bounded",
    )


def verify_request_demand_monotonicity(
    demand_fn: Callable[..., Any] = request_demand,
) -> ProofResult:
    """Prove `request_demand` never falls as chunk_size grows (binary-search soundness)."""
    if _HAS_Z3 and demand_fn is request_demand:
        solver = z3.Solver()
        inp = z3.Int("input_tokens")
        max_new = z3.Int("max_new_tokens")
        win = z3.Int("window")
        ps = z3.Int("page_size")
        p_lag = z3.Int("prefill_retire_lag")
        d_lag = z3.Int("decode_retire_lag")
        ev_int = z3.Int("eviction_interval")
        ckpt = z3.Int("checkpoint_interval")
        cached = z3.Int("cached_tokens")
        c1 = z3.Int("chunk_small")
        c2 = z3.Int("chunk_large")

        solver.add(ps >= 1, ps <= 256)
        solver.add(win >= ps, win % ps == 0)
        solver.add(inp >= 1, inp <= 131072)
        solver.add(max_new >= 0, max_new <= 32768)
        solver.add(p_lag >= 0, d_lag >= 0, ev_int >= 1, ckpt >= 0)
        solver.add(cached >= 0, cached <= inp)
        solver.add(c1 >= 1, c2 >= c1, c2 <= 131072)

        def _sym_window_bound(chunk: Any) -> Any:
            last_chunk = z3.If(inp < chunk, inp, chunk)
            decodes = max_new > 0
            retention = z3.If(decodes, z3.If(ev_int > ckpt, ev_int, ckpt), 0)
            ahead = z3.If(decodes, d_lag, 0)
            rows = inp + max_new
            in_prefix = z3.If(win < cached, win, cached)
            tail = z3.If(ckpt - 1 > last_chunk, ckpt - 1, last_chunk)
            cand_a = p_lag + last_chunk + tail
            beside = z3.If(cand_a > retention - 1, cand_a, retention - 1)
            cap = win + beside + ahead - in_prefix
            held = z3.If(rows + ahead < cap, rows + ahead, cap)
            return held + ps

        solver.add(_sym_window_bound(c1) > _sym_window_bound(c2))
        if solver.check() == z3.sat:
            return ProofResult(
                False,
                "request_demand_chunk_monotonicity",
                "z3",
                str(solver.model()),
            )

    for ps in (4, 64):
        win = 8 * ps
        for inp in (ps, 3 * ps + 1, 12 * ps):
            for max_new in (0, 16):
                for ckpt in (0, 2 * ps):
                    prev_full = -1
                    prev_win = -1
                    for chunk in (ps, 2 * ps, 4 * ps, 16 * ps):
                        dem = demand_fn(
                            inp,
                            max_new,
                            windows={"swa": win},
                            page_size=ps,
                            prefill_retire_lag=0,
                            eviction_interval=1,
                            checkpoint_interval=ckpt,
                            decode_retire_lag=1,
                            chunk_size=chunk,
                            cached_tokens=ps,
                        )
                        w_val = dem.window_tokens["swa"]
                        if dem.full_tokens < prev_full or w_val < prev_win:
                            return ProofResult(
                                False,
                                "request_demand_chunk_monotonicity",
                                "bounded",
                                f"non-monotonic at chunk={chunk}: full={dem.full_tokens}, win={w_val}",
                            )
                        prev_full = dem.full_tokens
                        prev_win = w_val

    return ProofResult(
        True,
        "request_demand_chunk_monotonicity",
        "z3+bounded" if (_HAS_Z3 and demand_fn is request_demand) else "bounded",
    )


def _is_finite_key(key: Any, arity: Optional[int]) -> Tuple[bool, Optional[int], str]:
    if isinstance(key, (int, float)) and not isinstance(key, bool):
        if not math.isfinite(float(key)):
            return False, arity, f"non-finite scalar key {key!r}"
        if arity is not None and arity != 1:
            return False, arity, f"mixed scalar and tuple arity {arity}"
        return True, 1, ""
    if isinstance(key, tuple) and len(key) > 0:
        for elem in key:
            if not isinstance(elem, (int, float)) or isinstance(elem, bool):
                return False, arity, f"non-numeric tuple element {elem!r}"
            if not math.isfinite(float(elem)):
                return False, arity, f"non-finite tuple element {elem!r}"
        if arity is not None and arity != len(key):
            return False, arity, f"inconsistent tuple arity {len(key)} != {arity}"
        return True, len(key), ""
    return False, arity, f"unsupported key type {key!r}"


def verify_eviction_total_order(
    score_fn: Callable[[EvictionNodeView], Any],
) -> ProofResult:
    """Verify finiteness, homogeneous arity, and strict weak ordering across boundary views."""
    sample_views: list[EvictionNodeView] = []
    for access_t, create_t in ((0.0, 0.0), (-0.0, 0.0), (1.5, 1.0), (1e9, 50.0)):
        for hits, prio in ((0, 0), (1, -1), (2, 5), (1000, 0)):
            for key_len, hist_len in ((1, 1), (64, 4096), (512, 512)):
                sample_views.append(
                    EvictionNodeView(
                        last_access_time=access_t,
                        creation_time=create_t,
                        hit_count=hits,
                        priority=prio,
                        key_len=key_len,
                        tlru_history_len=hist_len,
                        tlru_cached_prefix_len=hist_len,
                    )
                )

    arity: Optional[int] = None
    keys: list[Tuple[EvictionNodeView, Any]] = []
    for view in sample_views:
        try:
            k = score_fn(view)
        except Exception as exc:
            return ProofResult(
                False,
                "eviction_strict_weak_order",
                "bounded",
                f"exception on {view}: {exc!r}",
            )
        ok, arity, err = _is_finite_key(k, arity)
        if not ok:
            return ProofResult(
                False,
                "eviction_strict_weak_order",
                "bounded",
                f"{err} on {view}",
            )
        keys.append((view, k))

    # Check irreflexivity, asymmetry, transitivity, and equivalence transitivity on a diverse subset.
    subset = keys[::3]
    for va, ka in subset:
        if ka < ka:
            return ProofResult(
                False,
                "eviction_strict_weak_order",
                "bounded",
                f"irreflexive fail on {va}",
            )
    for (va, ka), (vb, kb) in itertools.permutations(subset, 2):
        if (ka < kb) and (kb < ka):
            return ProofResult(
                False,
                "eviction_strict_weak_order",
                "bounded",
                f"asymmetry fail on {va} vs {vb}",
            )
    for (_, ka), (_, kb), (_, kc) in itertools.combinations(subset, 3):
        if (ka < kb) and (kb < kc) and not (ka < kc):
            return ProofResult(
                False, "eviction_strict_weak_order", "bounded", "transitivity fail"
            )
        eq_ab = not (ka < kb) and not (kb < ka)
        eq_bc = not (kb < kc) and not (kc < kb)
        eq_ac = not (ka < kc) and not (kc < ka)
        if eq_ab and eq_bc and not eq_ac:
            return ProofResult(
                False,
                "eviction_strict_weak_order",
                "bounded",
                "incomparability non-transitive",
            )

    return ProofResult(True, "eviction_strict_weak_order", "bounded")


def verify_aging_starvation_freedom(
    rank_key_fn: Callable[
        [WaitingReqView, int], Union[int, float, Tuple[Union[int, float], ...]]
    ],
    *,
    max_token_horizon: int = 10_000_000,
) -> ProofResult:
    """Prove that any zero-hit long request eventually outranks newly arriving hot requests."""
    cold_cases = (
        WaitingReqView(
            rid="cold_long",
            input_len=32768,
            output_len=0,
            matched_prefix_tokens=0,
            staged_storage_tokens=0,
            max_new_tokens=512,
            priority=0,
            arrival_processed_tokens=0,
            queue_position=0,
            routing_key="",
            is_deprioritized=False,
        ),
        WaitingReqView(
            rid="cold_med",
            input_len=4096,
            output_len=0,
            matched_prefix_tokens=0,
            staged_storage_tokens=0,
            max_new_tokens=256,
            priority=0,
            arrival_processed_tokens=0,
            queue_position=0,
            routing_key="",
            is_deprioritized=False,
        ),
    )

    horizons: Sequence[int] = (
        0,
        1024,
        16_384,
        262_144,
        2_097_152,
        max_token_horizon,
    )

    arity: Optional[int] = None
    for cold in cold_cases:
        overtook = False
        prev_cold_key: Optional[Any] = None
        for now_tokens in horizons:
            hot_arrival = WaitingReqView(
                rid="hot_short",
                input_len=4096,
                output_len=0,
                matched_prefix_tokens=4032,
                staged_storage_tokens=0,
                max_new_tokens=64,
                priority=0,
                arrival_processed_tokens=now_tokens,
                queue_position=1,
                routing_key="",
                is_deprioritized=False,
            )
            k_cold = rank_key_fn(cold, now_tokens)
            k_hot = rank_key_fn(hot_arrival, now_tokens)
            ok_c, arity, err_c = _is_finite_key(k_cold, arity)
            ok_h, arity, err_h = _is_finite_key(k_hot, arity)
            if not ok_c or not ok_h:
                return ProofResult(
                    False,
                    "aging_starvation_freedom",
                    "bounded",
                    err_c or err_h,
                )
            if prev_cold_key is not None and prev_cold_key < k_cold:
                return ProofResult(
                    False,
                    "aging_starvation_freedom",
                    "bounded",
                    f"aging penalty worsened rank for {cold.rid} at tokens={now_tokens}",
                )
            prev_cold_key = k_cold
            if k_cold < k_hot:
                overtook = True
        if not overtook:
            return ProofResult(
                False,
                "aging_starvation_freedom",
                "bounded",
                f"{cold.rid} (input={cold.input_len}, hit=0) never overtook fresh hot arrivals "
                f"within {max_token_horizon} processed tokens",
            )

    return ProofResult(True, "aging_starvation_freedom", "bounded")
