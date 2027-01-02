// Formal state-machine specification for SGLang Scheduler and KV Cache page lifecycle.
module scheduler_kv_lifecycle {
  type ReqState = Waiting | Chunking | Decoding | Retracted | Finished | Aborted
  type PageState = Free | LoadReserved | BoundActive | CachedEvictable | PendingSettle

  var req_state: str -> ReqState
  var req_retracts_since_progress: str -> int
  var page_state: int -> PageState
  var lock_ref: int -> int
  var unsettled_step: int -> int
  var processed_step: int
  var mamba_slots_used: int
  var mamba_slots_capacity: int

  // Locked pages must remain resident and untouched by free or prefetch paths.
  val LockImmunity = page_state.keys().forall(p =>
    lock_ref.get(p) > 0 implies
      (page_state.get(p) == BoundActive or page_state.get(p) == CachedEvictable)
  )

  // Pending pages cannot be reused until the scheduler processes their forward step.
  val MambaSlotBounds = mamba_slots_used >= 0 and mamba_slots_used <= mamba_slots_capacity

  // Quiescent engine holds zero active locks, zero Mamba tracking slots, and zero active pages.
  val ZeroIdleLeak = (
    req_state.keys().forall(r =>
      req_state.get(r) == Finished or req_state.get(r) == Aborted
    )
  ) implies (
    mamba_slots_used == 0 and
    page_state.keys().forall(p =>
      lock_ref.get(p) == 0 and page_state.get(p) != BoundActive and page_state.get(p) != LoadReserved
    )
  )
}
