# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An SGLang rank's log lines (a mixin of ``rank.SglRank``): the periodic stats line (its counters, the plan
latencies, the keeper's, the hooks', the scheduler loop's and the mover's counters) and the NIC line."""

from .rankstate import LOG, READY

#: load failure and scheduler-wait counters present even before a prefill linker attaches
LOAD_KEYS = ("grant_expired", "pick_short_late", "pick_too_late", "load_errors",
             "pick_arm_waits", "pick_arm_wait_us")

#: the keeper's counters the stats line carries (when non-zero)
KEEPER_KEYS = ("held_pages", "holds", "adopted", "declined", "orders", "dropped_pages", "deficits",
               "unknown_drop_pages", "deferred_orders", "apply_calls", "apply_us_sum", "apply_us_max", "free_calls",
               "free_us_sum", "free_us_max", "snaps", "snap_lag_sum_ms", "snap_lag_max_ms", "slow_frees", "slow_snaps",
               "retained_write_pages", "hold_clash_pages", "adopt_returned_pages", "received_retracted",
               "hold_invalidated_drop",  # (a hold's slot moved before its pages went back: Keeper._invalidate)
               # d_yield (ATRIUM_D_YIELD): reclaims, tokens asked / freed, time; pages taken by class (another copy,
               # lone; a request read them; lone ones no hint named), dropped pages taken from own demotions' reads; the
               # hints; demotions the keeper let start or refused; engaged (the service took it: READY "d_yield")
               "yield_engaged", "yield_offers_ignored", "yield_offer_gaps", "yield_reclaims", "yield_asked_tok",
               "yield_freed_tok", "yield_us_max", "yield_us_sum", "yield_copy_pages", "yield_lone_pages",
               "yield_reader_pages", "yield_unhinted_pages", "yield_write_kept_pages", "yield_reclaimable_pages", "yield_units",
               "yield_offers", "yield_moves_gated", "yield_moves_refused", "yield_admit_short", "yield_admit_reclaims",
               "yield_inflight_pages", "yield_lost", "yield_own_reads", "yield_own_read_pages",
               # local room (localroom.py): offers installed, takes and their pages, takes that found none, units
               # offered now, tombstoned pages whose report the service has read
               "local_offers", "local_takes", "local_pages", "local_short", "local_units", "local_tomb_cleared",
               # deficit episodes (KeeperStats.deficit_start)
               "deficit_starts", "deficit_held_pages_sum", "deficit_held_pages_max", "deficit_moving_pages_sum",
               "deficit_moving_pages_max",
               # land adopt (ATRIUM_D_LAND_ADOPT): pages a landing took over (Keeper.lend), lost before their claim;
               # land lend (ATRIUM_D_LAND_LEND, landlend.py): pages lent and rows mapping them now, the most rows one
               # page had, frees deferred until a page's last return
               "lent_pages", "lent_lost_pages", "lend_pages_live", "lent_ranges_live", "lend_refcount_max",
               "lend_deferred_pages",
               # pages of drop orders that crossed the claim that took them over (Keeper._crossed): not freed
               "drop_crossed_claim_pages")
#: the order of the rank's own counters on the stats line (each when non-zero), a decode rank's landings by how they
#: ended; every other non-zero counter of the rank follows them, sorted by name
RANK_KEYS = ("admits", "plan_hit", "plan_miss", "plan_hit_pages", "admit_timeouts", "plan_late", "plan_unread",
             "landed_ok", "landed_failed", "claims", "gen_dones", "gen_lost", "drop_orders", "drop_pages", "shortfalls",
             "moves_started", "moves_ok", "moves_failed", "move_bytes", "move_pages", "move_runs", "move_runs_mirror",
             "untracked_dropped", "degraded", "pins", "pins_refused", "pin_kept", "actives", "probes", "advice_hit",
             "advice_hit_pages", "advice_late", "pick_admits", "pick_admits_none", "pick_plans", "pick_plan_pages",
             "pick_plans_late", "pick_unread", "pick_unprobed", "hold_invalidated_retract",
             "hold_invalidated_drop", "hold_slots_exhausted", "yield_moves_aborted", "land_started", "land_ok",
             "land_cancelled", "land_fail_plan", "land_fail_ctx_source", "land_fail_read", "land_fail_epoch",
             "land_fail_deadline", "land_fail_service_lost", "land_fail_args", "land_fail_orphaned",
             # read_at_pick: advised reads landed, failed, failed by a moved word (rankpick._advised_landed)
             "landed_advised", "landed_advised_failed", "landed_advised_moved",
             # a decode rank's landed bytes by source (genland._copy; adopted: ATRIUM_D_LAND_ADOPT, no copy), the
             # landings whose take-over ended them, failed it, or fell back to a copy (genland._adoptable), pieces
             # copied because another landing's plan takes their pages over (and their pages, bytes)
             "land_bytes_own_hbm", "land_bytes_own_arena", "land_bytes_remote", "land_bytes_adopted", "land_adopted",
             "land_fail_adopt_moved", "land_adopt_fallback_running", "land_adopt_fallback_partial",
             "land_copy_adopting", "land_copy_adopting_pages", "land_copy_adopting_bytes",
             # land lend (ATRIUM_D_LAND_LEND): landings that mapped pages other rows map, and those bytes; pieces whose
             # pages past the leading held or lent ones were copied, and those bytes
             "land_lent", "land_bytes_lent", "land_tail_copies", "land_tail_copied_bytes",
             # a landing's checks of its own pool's words (genland._own_holds) and their pages, landings that failed one
             "land_own_token_checks", "land_own_token_pages", "land_own_hold_moved",
             # demotions: source pages whose word was not the listed token after the copy (not published), and
             # demotions the service ordered without tokens (no such check)
             "move_stale_source_pages", "moves_unchecked")
#: of both lists, on a decode rank's line when zero too: what says that no page was freed or copied under a wrong name
ZERO_KEYS = ("move_stale_source_pages", "moves_unchecked", "drop_crossed_claim_pages")


def _pct(xs, q: float) -> float:
    xs = sorted(xs[-2048:])
    return xs[min(len(xs) - 1, int(len(xs) * q))] * 1e3 if xs else float("nan")


class RankStats:
    """The rank's log lines."""

    word_zeros = None  # decode, ATRIUM_D_WORD_ZERO_STATS: its exportepoch.WordZeros (decode.attach)

    def stats_line(self) -> str:
        c = self.counters
        zero = ZERO_KEYS if self.role == "gen" else ()
        body = " ".join([f"{k}={c[k]}" for k in RANK_KEYS if c[k] or k in zero]
                        + [f"{k}={n}" for k, n in sorted(c.items()) if n and k not in RANK_KEYS])
        line = (f"{LOG} {self.cfg.name} stats {body} admit_plan_ms p50={_pct(self._lat, 0.5):.2f} "
                f"p99={_pct(self._lat, 0.99):.2f} "
                f"plan_ms_p50={_pct(self._plan_lat, 0.5):.2f} plan_ms_p99={_pct(self._plan_lat, 0.99):.2f}")
        if self.role == "ctx":
            loads = self.load_stats() if self.load_stats is not None else {}
            line += " " + " ".join(f"{k}={loads.get(k, 0)}" for k in LOAD_KEYS)
        if self.epoch is not None and self.epoch.increments:
            line += f" export_epoch_increments={self.epoch.increments}"
        if self.role == "ctx" and self.stage == 0 and (self.staged or self.grant_at_pick):
            line += self._untaken()
        if self._pick_lat:  # (ATRIUM_SGL_P_GRANT_AT_PICK: ADMIT at the pick -> its PLAN)
            line += f" pick_ms_p50={_pct(self._pick_lat, 0.5):.2f} pick_ms_p99={_pct(self._pick_lat, 0.99):.2f}"
        if self.keeper_stats is not None:
            k = self.keeper_stats()
            line += " keeper " + " ".join(f"{name}={k.get(name, 0):.0f}" for name in KEEPER_KEYS
                                          if k.get(name) or name in zero)
        if self.hook_stats is not None:  # scheduler-thread time spent in this process's hook bodies
            h = self.hook_stats()
            line += (f" hook_us={sum(ns for _, ns in h.values()) // 1000} hook_calls={sum(n for n, _ in h.values())} "
                     + " ".join(f"hook_{k}={n}/{ns // 1000}" for k, (n, ns) in h.items() if n))
        if self.word_zeros is not None:
            line += " " + " ".join(f"{k}={n}" for k, n in sorted(self.word_zeros.counters.items()))
        if self.lander is not None and self.lander.check is not None:  # (ATRIUM_SGL_CHECKSUM_D)
            line += " " + " ".join(f"{k}={n}" for k, n in sorted(self.lander.check.counters().items()))
        line += self._mover_stats()
        if self.loop_stats is not None:
            loop = self.loop_stats()
            if loop:
                line += " loop " + loop
        g = self.gather_stats() if self.gather_stats is not None else None
        if g:  # demotions through the mover's page gather (ATRIUM_SGL_HOST_COPY_GATHER=1)
            line += (f" gather bytes={g['bytes']} jobs={g['jobs']} fallbacks={g['fallbacks']} "
                     f"scatter_gbs={g['scatter_gbs']} wait_ms={g['wait_ms']}"
                     + (" off=" + "_".join(g["off"].split()) if g["off"] else ""))
        return line

    def _untaken(self) -> str:
        """Stage 0 of a prefill server, now: the plans READY that no load took yet (their requests not picked: what
        their leases hold for requests in the queue) and their pages; with ATRIUM_SGL_P_STAGED_ADMIT, the requests
        admitted "staged" that no batch took yet."""
        n = pages = 0
        for rid, plan in list(self._plans.items()):  # (pool thread: the plans' only writer)
            if self._open.get(rid) and self._state.get(rid) == READY:
                n += 1
                pages += plan.resume_pages
        return f" plans_untaken={n} plans_untaken_pages={pages}" + (f" waiting={len(self._waiting)}" if self.staged
                                                                     else "")

    def _mover_stats(self) -> str:
        """The mover's own counters and where this rank's copies went, for the stats line (a mover without counters,
        as the tests' are, adds nothing)."""
        st = getattr(self.mover, "stats", None)
        if not st:
            return ""
        own = getattr(self.mover, "own_arena", None)
        names = getattr(self.mover, "arenas", {})
        dst = " ".join(f"to_{'own' if a == own else names.get(a, a)}={n}" for a, n in sorted(self.dst_bytes.items()))
        body = " ".join(f"{k}={v}" for k, v in st.items() if v and (self.role != "ctx" or k not in LOAD_KEYS))
        return " mover " + body + (" " + dst if dst else "")

    def _nic_line(self) -> None:
        """Once the mover's probes have answers (and again when they change): this rank's rail, devices, registered
        memory and the time of each probe, in one line that carries the rank's name."""
        m = self.mover
        nics = [n for n in (getattr(m, "nic", None), getattr(m, "nic2", None)) if hasattr(n, "registered_bytes")]
        if not nics:
            return
        probes = getattr(m, "probes", {})  # (a mover without the start-up probes: the line once, without them)
        said = tuple(sorted((k, v[0]) for k, v in probes.items()))
        if said == self._nic_said:
            return
        self._nic_said = said
        reg = {k: sum(n.registered_bytes().get(k, 0) for n in nics) for k in ("VRAM", "DRAM")}
        self.say(f"nic rail={m.rail} devices={'|'.join(n.env['UCX_NET_DEVICES'] for n in nics)} "
                 f"pieces={sum(len(n.registered) for n in nics)} vram={reg['VRAM']} dram={reg['DRAM']} "
                 f"unreachable={len(getattr(m, 'unreachable', ()))} probes="
                 + ",".join(f"{k}:{v[2] if v[0] else 'FAIL'}" for k, v in sorted(probes.items())))
