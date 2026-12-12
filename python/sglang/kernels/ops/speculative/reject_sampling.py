import torch
import triton
import triton.language as tl

# The final-token pass of ``speculative_sampling_classic_kernel`` scans the whole
# vocabulary twice inside one program per request, so a launch costs about as much at
# one request as at many. ``_split_*`` below run that same arithmetic on a
# (requests x vocabulary tiles) grid instead. The launcher picks it only when the
# one-program-per-request grid cannot fill the device; see
# ``_should_split_final_sampling``. Block verification also scans a row per drafted
# prefix for its residual mass; ``_block_split_*`` tile those scans and the final-token
# pass the same way, with no scratch kept between calls.
_SPLIT_SCRATCH: dict = {}


@triton.jit
def speculative_sampling_classic_kernel(
    # Pointers
    Predicts,
    AcceptIndex,
    AcceptTokenNum,
    Candidates,
    RetriveIndex,
    UniformSamples,
    UniformSamplesFinal,
    TargetProbs,
    DraftProbs,
    # Strides
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    # Constants
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_VERIFICATION: tl.constexpr = False,
    BLOCK_REDUCE: tl.constexpr = 4096,
    HAS_VOCAB_MAP: tl.constexpr = False,
    VocabMap=None,
):
    pid = tl.program_id(0)
    cur_prob_row = 0

    cand_ptr_base = Candidates + pid * stride_cand_b
    idx_ptr_base = RetriveIndex + pid * stride_idx_b
    uni_ptr_base = UniformSamples + pid * stride_uni_b

    root_global_idx = tl.load(idx_ptr_base + 0 * stride_idx_s)
    tl.store(AcceptIndex + pid * stride_idx_b + 0 * stride_idx_s, root_global_idx)
    last_accepted_global_idx = root_global_idx

    num_accept = 0
    residual_scale = 1.0
    norm_sum = -1.0

    if BLOCK_VERIFICATION:
        # Algorithm 2: https://arxiv.org/abs/2403.10444
        # Keep the short recurrence in registers; only the longest accepted prefix matters.
        prefix_prob = 1.0
        prefix_probs = ()
        for step in tl.static_range(1, NUM_SLOTS):
            draft_token = tl.load(cand_ptr_base + step * stride_cand_s)
            p = tl.load(
                TargetProbs
                + pid * stride_tp_b
                + (step - 1) * stride_tp_s
                + draft_token * stride_tp_v
            )
            if HAS_VOCAB_MAP:
                draft_col = tl.load(
                    VocabMap + draft_token,
                    mask=(draft_token >= 0) & (draft_token < VOCAB_SIZE),
                    other=-1,
                ).to(tl.int64)
                q = tl.load(
                    DraftProbs
                    + pid.to(tl.int64) * stride_dp_b
                    + (step - 1) * stride_dp_s
                    + draft_col * stride_dp_v,
                    mask=draft_col >= 0,
                    other=0.0,
                )
            else:
                q = tl.load(
                    DraftProbs
                    + pid * stride_dp_b
                    + (step - 1) * stride_dp_s
                    + draft_token * stride_dp_v
                )
            q_is_prob = (q > 0.0) & (q <= 1.0)
            prefix_prob = tl.where(q_is_prob, tl.minimum(prefix_prob * p / q, 1.0), 0.0)
            prefix_probs += (prefix_prob,)

        for step in tl.static_range(NUM_SLOTS - 1, 0, -1):
            if num_accept == 0:
                prefix_prob = prefix_probs[step - 1]
                coin = tl.load(uni_ptr_base + (step - 1) * stride_uni_s)
                # For normalized distributions h_i <= r_i; reject before scanning.
                if coin < prefix_prob:
                    accept_prob = prefix_prob
                    residual_mass = -1.0
                    if (
                        (step < NUM_SLOTS - 1)
                        & (prefix_prob > 0.0)
                        & (prefix_prob < 1.0)
                    ):
                        residual_mass = 0.0
                        for v_start in range(0, VOCAB_SIZE, BLOCK_REDUCE):
                            v_offsets = v_start + tl.arange(0, BLOCK_REDUCE)
                            mask = v_offsets < VOCAB_SIZE
                            p_next = tl.load(
                                TargetProbs
                                + pid * stride_tp_b
                                + step * stride_tp_s
                                + v_offsets * stride_tp_v,
                                mask=mask,
                                other=0.0,
                            )
                            if HAS_VOCAB_MAP:
                                draft_cols = tl.load(
                                    VocabMap + v_offsets, mask=mask, other=-1
                                ).to(tl.int64)
                                q_next = tl.load(
                                    DraftProbs
                                    + pid.to(tl.int64) * stride_dp_b
                                    + step * stride_dp_s
                                    + draft_cols * stride_dp_v,
                                    mask=mask & (draft_cols >= 0),
                                    other=0.0,
                                )
                            else:
                                q_next = tl.load(
                                    DraftProbs
                                    + pid * stride_dp_b
                                    + step * stride_dp_s
                                    + v_offsets * stride_dp_v,
                                    mask=mask,
                                    other=0.0,
                                )
                            residual_mass += tl.sum(
                                tl.maximum(prefix_prob * p_next - q_next, 0.0)
                            )
                        accept_prob = residual_mass / (
                            residual_mass + 1.0 - prefix_prob
                        )
                    if coin < accept_prob:
                        num_accept = step
                        residual_scale = prefix_prob
                        norm_sum = residual_mass

        cur_prob_row = num_accept
        for step in range(1, num_accept + 1):
            draft_token = tl.load(cand_ptr_base + step * stride_cand_s)
            tl.store(Predicts + last_accepted_global_idx, draft_token)
            last_accepted_global_idx = tl.load(idx_ptr_base + step * stride_idx_s)
            tl.store(
                AcceptIndex + pid * stride_idx_b + step * stride_idx_s,
                last_accepted_global_idx,
            )
    else:
        step = 1
        continue_verifying = 1
        # At each token-verification loop entry, cur_prob_row == num_accept == step - 1.
        while (step < NUM_SLOTS) and (continue_verifying == 1):
            draft_token = tl.load(cand_ptr_base + step * stride_cand_s)
            p = tl.load(
                TargetProbs
                + pid * stride_tp_b
                + cur_prob_row * stride_tp_s
                + draft_token * stride_tp_v
            )
            if HAS_VOCAB_MAP:
                draft_col = tl.load(
                    VocabMap + draft_token,
                    mask=(draft_token >= 0) & (draft_token < VOCAB_SIZE),
                    other=-1,
                ).to(tl.int64)
                q = tl.load(
                    DraftProbs
                    + pid.to(tl.int64) * stride_dp_b
                    + cur_prob_row * stride_dp_s
                    + draft_col * stride_dp_v,
                    mask=draft_col >= 0,
                    other=0.0,
                )
            else:
                q = tl.load(
                    DraftProbs
                    + pid * stride_dp_b
                    + cur_prob_row * stride_dp_s
                    + draft_token * stride_dp_v
                )
            coin = tl.load(uni_ptr_base + (step - 1) * stride_uni_s)
            # A proposal token must have positive probability under its draft distribution.
            q_is_prob = (q > 0.0) & (q <= 1.0)
            if q_is_prob & (coin * q < p):
                num_accept += 1
                cur_prob_row = step
                tl.store(Predicts + last_accepted_global_idx, draft_token)
                last_accepted_global_idx = tl.load(idx_ptr_base + step * stride_idx_s)
                tl.store(
                    AcceptIndex + pid * stride_idx_b + num_accept * stride_idx_s,
                    last_accepted_global_idx,
                )
                step += 1
            else:
                continue_verifying = 0

    tl.store(AcceptTokenNum + pid, num_accept)

    # Final Sampling
    all_drafts_accepted = num_accept == NUM_SLOTS - 1
    coin_final = tl.load(UniformSamplesFinal + pid)

    tp_base_ptr = TargetProbs + (pid * stride_tp_b) + (cur_prob_row * stride_tp_s)
    # DraftProbs has only num_steps rows (TargetProbs has num_steps + 1). When
    # all drafts are accepted cur_prob_row == num_steps is out of bounds for
    # DraftProbs, but the all-accepted branch samples pure target p and never
    # dereferences this pointer; on rejection cur_prob_row <= num_steps - 1.
    dp_base_ptr_safe = (
        DraftProbs + (pid.to(tl.int64) * stride_dp_b) + (cur_prob_row * stride_dp_s)
    )

    # Reuse the selected prefix mass as the correction normalizer.
    if norm_sum < 0.0:
        norm_sum = 0.0
        # Pass 1: Sum
        for v_start in range(0, VOCAB_SIZE, BLOCK_V):
            v_offsets = v_start + tl.arange(0, BLOCK_V)
            mask = v_offsets < VOCAB_SIZE

            p_ptr = tp_base_ptr + v_offsets * stride_tp_v
            p_val = tl.load(p_ptr, mask=mask, other=0.0)

            if all_drafts_accepted:
                val = p_val
            else:
                if HAS_VOCAB_MAP:
                    draft_cols = tl.load(VocabMap + v_offsets, mask=mask, other=-1).to(
                        tl.int64
                    )
                    q_val = tl.load(
                        dp_base_ptr_safe + draft_cols * stride_dp_v,
                        mask=mask & (draft_cols >= 0),
                        other=0.0,
                    )
                else:
                    q_ptr = dp_base_ptr_safe + v_offsets * stride_dp_v
                    q_val = tl.load(q_ptr, mask=mask, other=0.0)
                # Treat any non-probability q (NaN, +-inf, negative) as 0: the
                # residual falls back to p. A comparison against NaN is false, so
                # the range test rejects it along with the infinities.
                q_val = tl.where((q_val >= 0.0) & (q_val <= 1.0), q_val, 0.0)
                diff = residual_scale * p_val - q_val
                val = tl.where(diff > 0.0, diff, 0.0)

            norm_sum += tl.sum(val)

    # Pass 2: CDF. Degenerate residual (norm_sum == 0, i.e. p == q everywhere on
    # rejection) leaves the cumsum at 0 <= target_u, so final_token falls back to
    # VOCAB_SIZE - 1; acceptable since this case is numerically near-impossible.
    target_u = coin_final * norm_sum
    cum_sum = 0.0
    final_token = VOCAB_SIZE - 1
    found = 0

    for v_start in range(0, VOCAB_SIZE, BLOCK_V):
        if found == 0:
            v_offsets = v_start + tl.arange(0, BLOCK_V)
            mask = v_offsets < VOCAB_SIZE

            p_ptr = tp_base_ptr + v_offsets * stride_tp_v
            p_val = tl.load(p_ptr, mask=mask, other=0.0)

            if all_drafts_accepted:
                val = p_val
            else:
                if HAS_VOCAB_MAP:
                    draft_cols = tl.load(VocabMap + v_offsets, mask=mask, other=-1).to(
                        tl.int64
                    )
                    q_val = tl.load(
                        dp_base_ptr_safe + draft_cols * stride_dp_v,
                        mask=mask & (draft_cols >= 0),
                        other=0.0,
                    )
                else:
                    q_ptr = dp_base_ptr_safe + v_offsets * stride_dp_v
                    q_val = tl.load(q_ptr, mask=mask, other=0.0)
                # Same guard as pass 1.
                q_val = tl.where((q_val >= 0.0) & (q_val <= 1.0), q_val, 0.0)
                diff = residual_scale * p_val - q_val
                val = tl.where(diff > 0.0, diff, 0.0)

            block_cumsum = tl.cumsum(val, axis=0)
            total_cumsum = cum_sum + block_cumsum

            candidates_mask = total_cumsum > target_u
            has_match = tl.max(candidates_mask, axis=0)

            if has_match:
                match_idx = tl.argmax(candidates_mask.to(tl.int32), axis=0)
                final_token = v_start + match_idx
                found = 1

            cum_sum += tl.sum(val)

    tl.store(Predicts + last_accepted_global_idx, final_token)


@triton.jit
def _split_chain_walk(
    Predicts,
    AcceptIndex,
    Candidates,
    RetriveIndex,
    UniformSamples,
    TargetProbs,
    DraftProbs,
    VocabMap,
    pid,
    do_store,
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    HAS_VOCAB_MAP: tl.constexpr = False,
):
    """The chain walk of ``speculative_sampling_classic_kernel`` (non-block-verification
    branch), with the stores made only by the program that owns them."""
    cur_prob_row = 0
    cand_ptr_base = Candidates + pid * stride_cand_b
    idx_ptr_base = RetriveIndex + pid * stride_idx_b
    uni_ptr_base = UniformSamples + pid * stride_uni_b

    root_global_idx = tl.load(idx_ptr_base + 0 * stride_idx_s)
    if do_store:
        tl.store(AcceptIndex + pid * stride_idx_b + 0 * stride_idx_s, root_global_idx)
    last_accepted_global_idx = root_global_idx

    num_accept = 0
    step = 1
    continue_verifying = 1
    while (step < NUM_SLOTS) and (continue_verifying == 1):
        draft_token = tl.load(cand_ptr_base + step * stride_cand_s)
        p = tl.load(
            TargetProbs
            + pid * stride_tp_b
            + cur_prob_row * stride_tp_s
            + draft_token * stride_tp_v
        )
        if HAS_VOCAB_MAP:
            draft_col = tl.load(
                VocabMap + draft_token,
                mask=(draft_token >= 0) & (draft_token < VOCAB_SIZE),
                other=-1,
            ).to(tl.int64)
            q = tl.load(
                DraftProbs
                + pid.to(tl.int64) * stride_dp_b
                + cur_prob_row * stride_dp_s
                + draft_col * stride_dp_v,
                mask=draft_col >= 0,
                other=0.0,
            )
        else:
            q = tl.load(
                DraftProbs
                + pid * stride_dp_b
                + cur_prob_row * stride_dp_s
                + draft_token * stride_dp_v
            )
        coin = tl.load(uni_ptr_base + (step - 1) * stride_uni_s)
        q_is_prob = (q > 0.0) & (q <= 1.0)
        if q_is_prob & (coin * q < p):
            num_accept += 1
            cur_prob_row = step
            if do_store:
                tl.store(Predicts + last_accepted_global_idx, draft_token)
            last_accepted_global_idx = tl.load(idx_ptr_base + step * stride_idx_s)
            if do_store:
                tl.store(
                    AcceptIndex + pid * stride_idx_b + num_accept * stride_idx_s,
                    last_accepted_global_idx,
                )
            step += 1
        else:
            continue_verifying = 0
    return num_accept, cur_prob_row, last_accepted_global_idx


@triton.jit
def _split_residual_tile(
    TargetProbs,
    DraftProbs,
    VocabMap,
    pid,
    cur_prob_row,
    all_drafts_accepted,
    residual_scale,
    v_start,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    HAS_VOCAB_MAP: tl.constexpr = False,
):
    """One tile of the residual distribution, identical to the tile body of both
    full-vocabulary passes above, including the non-probability guard on q."""
    tp_base_ptr = TargetProbs + (pid * stride_tp_b) + (cur_prob_row * stride_tp_s)
    dp_base_ptr_safe = (
        DraftProbs + (pid.to(tl.int64) * stride_dp_b) + (cur_prob_row * stride_dp_s)
    )
    v_offsets = v_start + tl.arange(0, BLOCK_V)
    mask = v_offsets < VOCAB_SIZE
    p_val = tl.load(tp_base_ptr + v_offsets * stride_tp_v, mask=mask, other=0.0)
    if all_drafts_accepted:
        val = p_val
    else:
        if HAS_VOCAB_MAP:
            draft_cols = tl.load(VocabMap + v_offsets, mask=mask, other=-1).to(tl.int64)
            q_val = tl.load(
                dp_base_ptr_safe + draft_cols * stride_dp_v,
                mask=mask & (draft_cols >= 0),
                other=0.0,
            )
        else:
            q_val = tl.load(
                dp_base_ptr_safe + v_offsets * stride_dp_v, mask=mask, other=0.0
            )
        q_val = tl.where((q_val >= 0.0) & (q_val <= 1.0), q_val, 0.0)
        diff = residual_scale * p_val - q_val
        val = tl.where(diff > 0.0, diff, 0.0)
    return val


@triton.jit
def _split_sum_kernel(
    Predicts,
    AcceptIndex,
    AcceptTokenNum,
    Candidates,
    RetriveIndex,
    UniformSamples,
    TargetProbs,
    DraftProbs,
    VocabMap,
    TileSums,
    Result,
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NUM_TILES: tl.constexpr,
    HAS_VOCAB_MAP: tl.constexpr = False,
):
    """Pass 1, split: every program repeats the chain walk and reduces one tile.
    Tile 0 additionally performs the stores the stock kernel makes along the walk."""
    pid = tl.program_id(0)
    tile = tl.program_id(1)
    num_accept, cur_prob_row, _ = _split_chain_walk(
        Predicts,
        AcceptIndex,
        Candidates,
        RetriveIndex,
        UniformSamples,
        TargetProbs,
        DraftProbs,
        VocabMap,
        pid,
        tile == 0,
        stride_cand_b,
        stride_cand_s,
        stride_idx_b,
        stride_idx_s,
        stride_uni_b,
        stride_uni_s,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_s,
        stride_dp_v,
        NUM_SLOTS,
        VOCAB_SIZE,
        HAS_VOCAB_MAP,
    )
    if tile == 0:
        tl.store(AcceptTokenNum + pid, num_accept)
        # The stock fallback when no tile matches (degenerate residual).
        tl.store(Result + pid, VOCAB_SIZE - 1)
    all_drafts_accepted = num_accept == NUM_SLOTS - 1
    val = _split_residual_tile(
        TargetProbs,
        DraftProbs,
        VocabMap,
        pid,
        cur_prob_row,
        all_drafts_accepted,
        1.0,
        tile * BLOCK_V,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_s,
        stride_dp_v,
        VOCAB_SIZE,
        BLOCK_V,
        HAS_VOCAB_MAP,
    )
    tl.store(TileSums + pid * NUM_TILES + tile, tl.sum(val))


@triton.jit
def _split_cdf_kernel(
    Predicts,
    Candidates,
    RetriveIndex,
    UniformSamples,
    UniformSamplesFinal,
    TargetProbs,
    DraftProbs,
    VocabMap,
    TileSums,
    Result,
    Arrived,
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NUM_TILES: tl.constexpr,
    HAS_VOCAB_MAP: tl.constexpr = False,
):
    """Pass 2, split. Each program adds the tile sums in tile order, which gives both
    the normalizer and the running sum in front of its own tile, then applies the stock
    tile step. The stock loop takes the first tile with a match and its first matching
    index, which is the smallest matching index of the row, so keeping the minimum over
    all tiles with an atomic reproduces the stock token."""
    pid = tl.program_id(0)
    tile = tl.program_id(1)
    num_accept, cur_prob_row, last_idx = _split_chain_walk(
        Predicts,
        Predicts,  # AcceptIndex is unused here: do_store is False
        Candidates,
        RetriveIndex,
        UniformSamples,
        TargetProbs,
        DraftProbs,
        VocabMap,
        pid,
        False,
        stride_cand_b,
        stride_cand_s,
        stride_idx_b,
        stride_idx_s,
        stride_uni_b,
        stride_uni_s,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_s,
        stride_dp_v,
        NUM_SLOTS,
        VOCAB_SIZE,
        HAS_VOCAB_MAP,
    )
    all_drafts_accepted = num_accept == NUM_SLOTS - 1

    # Accumulated in tile order from 0.0, as the stock pass-1 loop accumulates them.
    norm_sum = 0.0
    cum_sum = 0.0
    for t in tl.static_range(NUM_TILES):
        if t == tile:
            cum_sum = norm_sum
        norm_sum += tl.load(TileSums + pid * NUM_TILES + t)

    target_u = tl.load(UniformSamplesFinal + pid) * norm_sum
    v_start = tile * BLOCK_V
    val = _split_residual_tile(
        TargetProbs,
        DraftProbs,
        VocabMap,
        pid,
        cur_prob_row,
        all_drafts_accepted,
        1.0,
        v_start,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_s,
        stride_dp_v,
        VOCAB_SIZE,
        BLOCK_V,
        HAS_VOCAB_MAP,
    )
    total_cumsum = cum_sum + tl.cumsum(val, axis=0)
    candidates_mask = total_cumsum > target_u
    if tl.max(candidates_mask, axis=0):
        match_idx = tl.argmax(candidates_mask.to(tl.int32), axis=0)
        tl.atomic_min(Result + pid, v_start + match_idx, sem="relaxed", scope="gpu")

    # Arrival counter (acq_rel RMW, gpu scope): each program's atomic minimum above is
    # ordered before its arrival, and the last arrival acquires every earlier one
    # through the RMW chain on the counter, so its read below sees all of them. The
    # counter is reset here, so the buffer is reusable in stream order and the launch
    # is safe to capture in a CUDA graph.
    tl.debug_barrier()
    arrived = tl.atomic_add(Arrived + pid, 1, sem="acq_rel", scope="gpu")
    if arrived == NUM_TILES - 1:
        final_token = tl.atomic_add(Result + pid, 0, sem="relaxed", scope="gpu")
        tl.store(Predicts + last_idx, final_token)
        tl.atomic_xchg(Arrived + pid, 0, sem="relaxed", scope="gpu")


def _split_scratch(device, num_tiles):
    """Tile sums, sampled token and arrival counters, one set per (device, stream, tile
    count), made once and never replaced, so pointers captured in a CUDA graph stay
    valid. Returns ``None`` while capturing until an eager launch has made the set,
    because a zero fill recorded under capture runs only when the graph replays."""
    stream = torch._C._cuda_getCurrentRawStream(device.index)
    key = (device.index, stream, num_tiles)
    scratch = _SPLIT_SCRATCH.get(key)
    if scratch is None and not torch.cuda.is_current_stream_capturing():
        # One row per multiprocessor; the gate splits only smaller batches.
        rows = torch.cuda.get_device_properties(device).multi_processor_count
        scratch = _SPLIT_SCRATCH.setdefault(
            key,
            (
                torch.empty((rows, num_tiles), dtype=torch.float32, device=device),
                torch.empty((rows,), dtype=torch.int32, device=device),
                # Left at zero; _split_cdf_kernel resets each counter it completes.
                torch.zeros((rows,), dtype=torch.int32, device=device),
            ),
        )
    return scratch


def _should_split_final_sampling(batch_size, num_tiles, device):
    """Split only when the stock grid leaves the device idle. One program per request
    means ``batch_size`` programs; below one per multiprocessor the final-token pass is
    latency-bound on a few programs each scanning the whole vocabulary, and splitting it
    into ``batch_size * num_tiles`` programs is strictly more parallelism for the same
    arithmetic. At or above that point the stock grid already fills the device and the
    split only adds a second launch and the tile-sum round trip."""
    # ROCm devices have type "cuda" too; torch.cuda raises on XPU and CPU devices.
    if num_tiles < 2 or device.type != "cuda":
        return False
    # _split_scratch is sized to this bound; a larger bound must grow it too.
    return batch_size < torch.cuda.get_device_properties(device).multi_processor_count


def _chain_speculative_sampling_split(
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    retrive_index,
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    draft_probs,
    draft_probs_vocab_map,
    *,
    batch_size,
    num_slots,
    vocab_size,
    num_tiles,
    block_v,
    num_warps,
):
    """Same outputs as ``speculative_sampling_classic_kernel`` on the
    non-block-verification path. Returns False if the split path cannot run now."""
    has_vocab_map = draft_probs_vocab_map is not None
    vocab_map = draft_probs_vocab_map if has_vocab_map else candidates
    scratch = _split_scratch(device=target_probs.device, num_tiles=num_tiles)
    if scratch is None:
        return False
    tile_sums, result, arrived = scratch
    strides = (
        candidates.stride(0),
        candidates.stride(1),
        retrive_index.stride(0),
        retrive_index.stride(1),
        uniform_samples.stride(0),
        uniform_samples.stride(1),
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_probs.stride(2),
    )
    consts = dict(
        NUM_SLOTS=num_slots,
        VOCAB_SIZE=vocab_size,
        BLOCK_V=block_v,
        NUM_TILES=num_tiles,
        HAS_VOCAB_MAP=has_vocab_map,
    )
    grid = (batch_size, num_tiles)
    _split_sum_kernel[grid](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrive_index,
        uniform_samples,
        target_probs,
        draft_probs,
        vocab_map,
        tile_sums,
        result,
        *strides,
        **consts,
        num_warps=num_warps,
    )
    _split_cdf_kernel[grid](
        predicts,
        candidates,
        retrive_index,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        draft_probs,
        vocab_map,
        tile_sums,
        result,
        arrived,
        *strides,
        **consts,
        num_warps=num_warps,
    )
    return True


@triton.jit
def _block_prefix_prob(
    Candidates,
    TargetProbs,
    DraftProbs,
    VocabMap,
    pid,
    prefix_prob,
    stride_cand_b,
    stride_cand_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    STEP: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    HAS_VOCAB_MAP: tl.constexpr = False,
):
    """r_STEP from r_(STEP - 1): one step of the classic block-verification recurrence."""
    draft_token = tl.load(Candidates + pid * stride_cand_b + STEP * stride_cand_s)
    p = tl.load(
        TargetProbs
        + pid * stride_tp_b
        + (STEP - 1) * stride_tp_s
        + draft_token * stride_tp_v
    )
    if HAS_VOCAB_MAP:
        draft_col = tl.load(
            VocabMap + draft_token,
            mask=(draft_token >= 0) & (draft_token < VOCAB_SIZE),
            other=-1,
        ).to(tl.int64)
        q = tl.load(
            DraftProbs
            + pid.to(tl.int64) * stride_dp_b
            + (STEP - 1) * stride_dp_s
            + draft_col * stride_dp_v,
            mask=draft_col >= 0,
            other=0.0,
        )
    else:
        q = tl.load(
            DraftProbs
            + pid * stride_dp_b
            + (STEP - 1) * stride_dp_s
            + draft_token * stride_dp_v
        )
    q_is_prob = (q > 0.0) & (q <= 1.0)
    return tl.where(q_is_prob, tl.minimum(prefix_prob * p / q, 1.0), 0.0)


@triton.jit
def _block_accept(
    Candidates,
    UniformSamples,
    TargetProbs,
    DraftProbs,
    VocabMap,
    Mass,
    pid,
    stride_cand_b,
    stride_cand_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    MASS_TILES: tl.constexpr,
    HAS_VOCAB_MAP: tl.constexpr = False,
):
    """The classic kernel's block-verification accept, reading each residual mass as
    the in-order sum of its ``_block_split_mass_kernel`` tiles. Returns the accepted
    length, the residual scale and the reusable normalizer (-1 when there is none)."""
    prefix_prob = 1.0
    prefix_probs = ()
    for step in tl.static_range(1, NUM_SLOTS):
        prefix_prob = _block_prefix_prob(
            Candidates,
            TargetProbs,
            DraftProbs,
            VocabMap,
            pid,
            prefix_prob,
            stride_cand_b,
            stride_cand_s,
            stride_tp_b,
            stride_tp_s,
            stride_tp_v,
            stride_dp_b,
            stride_dp_s,
            stride_dp_v,
            step,
            VOCAB_SIZE=VOCAB_SIZE,
            HAS_VOCAB_MAP=HAS_VOCAB_MAP,
        )
        prefix_probs += (prefix_prob,)

    num_accept = 0
    residual_scale = 1.0
    norm_sum = -1.0
    for step in tl.static_range(NUM_SLOTS - 1, 0, -1):
        if num_accept == 0:
            prefix_prob = prefix_probs[step - 1]
            coin = tl.load(
                UniformSamples + pid * stride_uni_b + (step - 1) * stride_uni_s
            )
            if coin < prefix_prob:
                accept_prob = prefix_prob
                residual_mass = -1.0
                if (step < NUM_SLOTS - 1) & (prefix_prob > 0.0) & (prefix_prob < 1.0):
                    residual_mass = 0.0
                    # From 0.0 in vocabulary order, as the classic BLOCK_REDUCE loop adds.
                    for tile in range(MASS_TILES):
                        residual_mass += tl.load(
                            Mass
                            + (pid * (NUM_SLOTS - 2) + step - 1) * MASS_TILES
                            + tile
                        )
                    accept_prob = residual_mass / (residual_mass + 1.0 - prefix_prob)
                if coin < accept_prob:
                    num_accept = step
                    residual_scale = prefix_prob
                    norm_sum = residual_mass
    return num_accept, residual_scale, norm_sum


@triton.jit
def _block_split_mass_kernel(
    Candidates,
    TargetProbs,
    DraftProbs,
    VocabMap,
    Mass,
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_REDUCE: tl.constexpr,
    MASS_TILES: tl.constexpr,
    HAS_VOCAB_MAP: tl.constexpr = False,
):
    """One BLOCK_REDUCE tile of the residual mass sum(max(r_i * p_i - q_i, 0)) of one
    prefix i, as one iteration of the classic kernel's reduction loop computes it."""
    pid = tl.program_id(0)
    prefix = tl.program_id(1) + 1
    tile = tl.program_id(2)
    v_offsets = tile * BLOCK_REDUCE + tl.arange(0, BLOCK_REDUCE)
    mask = v_offsets < VOCAB_SIZE
    prefix_prob = 1.0
    for step in tl.static_range(1, NUM_SLOTS - 1):
        prefix_prob = _block_prefix_prob(
            Candidates,
            TargetProbs,
            DraftProbs,
            VocabMap,
            pid,
            prefix_prob,
            stride_cand_b,
            stride_cand_s,
            stride_tp_b,
            stride_tp_s,
            stride_tp_v,
            stride_dp_b,
            stride_dp_s,
            stride_dp_v,
            step,
            VOCAB_SIZE=VOCAB_SIZE,
            HAS_VOCAB_MAP=HAS_VOCAB_MAP,
        )
        # A constexpr row keeps the classic address form, whose alignment picks the
        # register layout and with it the summation order of tl.sum.
        if prefix == step:
            p_next = tl.load(
                TargetProbs
                + pid * stride_tp_b
                + step * stride_tp_s
                + v_offsets * stride_tp_v,
                mask=mask,
                other=0.0,
            )
            if HAS_VOCAB_MAP:
                draft_cols = tl.load(VocabMap + v_offsets, mask=mask, other=-1).to(
                    tl.int64
                )
                q_next = tl.load(
                    DraftProbs
                    + pid.to(tl.int64) * stride_dp_b
                    + step * stride_dp_s
                    + draft_cols * stride_dp_v,
                    mask=mask & (draft_cols >= 0),
                    other=0.0,
                )
            else:
                q_next = tl.load(
                    DraftProbs
                    + pid * stride_dp_b
                    + step * stride_dp_s
                    + v_offsets * stride_dp_v,
                    mask=mask,
                    other=0.0,
                )
            tl.store(
                Mass + (pid * (NUM_SLOTS - 2) + step - 1) * MASS_TILES + tile,
                tl.sum(tl.maximum(prefix_prob * p_next - q_next, 0.0)),
            )


@triton.jit
def _block_split_tile_kernel(
    Candidates,
    UniformSamples,
    TargetProbs,
    DraftProbs,
    VocabMap,
    Mass,
    TileStats,
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    MASS_TILES: tl.constexpr,
    NUM_TILES: tl.constexpr,
    HAS_VOCAB_MAP: tl.constexpr = False,
):
    """Per BLOCK_V tile of the selected row: its sum, and the largest element of its
    prefix sum."""
    pid = tl.program_id(0)
    tile = tl.program_id(1)
    num_accept, residual_scale, _ = _block_accept(
        Candidates,
        UniformSamples,
        TargetProbs,
        DraftProbs,
        VocabMap,
        Mass,
        pid,
        stride_cand_b,
        stride_cand_s,
        stride_uni_b,
        stride_uni_s,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_s,
        stride_dp_v,
        NUM_SLOTS,
        VOCAB_SIZE,
        MASS_TILES,
        HAS_VOCAB_MAP=HAS_VOCAB_MAP,
    )
    val = _split_residual_tile(
        TargetProbs,
        DraftProbs,
        VocabMap,
        pid,
        num_accept,
        num_accept == NUM_SLOTS - 1,
        residual_scale,
        tile * BLOCK_V,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_s,
        stride_dp_v,
        VOCAB_SIZE,
        BLOCK_V,
        HAS_VOCAB_MAP,
    )
    stats = TileStats + (pid * NUM_TILES + tile) * 2
    tl.store(stats, tl.sum(val))
    # The scan's last element need not round like tl.sum; and since fp32 addition is
    # monotonic, base + max(scan) > u exactly when some base + scan element is.
    tl.store(stats + 1, tl.max(tl.cumsum(val, axis=0), axis=0))


@triton.jit
def _block_split_final_kernel(
    Predicts,
    AcceptIndex,
    AcceptTokenNum,
    Candidates,
    RetriveIndex,
    UniformSamples,
    UniformSamplesFinal,
    TargetProbs,
    DraftProbs,
    VocabMap,
    Mass,
    TileStats,
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    MASS_TILES: tl.constexpr,
    NUM_TILES: tl.constexpr,
    HAS_VOCAB_MAP: tl.constexpr = False,
):
    """The classic kernel's stores and CDF walk, stepping over whole tiles by their
    sums and rescanning only the tile where the CDF crosses the coin."""
    pid = tl.program_id(0)
    num_accept, residual_scale, norm_sum = _block_accept(
        Candidates,
        UniformSamples,
        TargetProbs,
        DraftProbs,
        VocabMap,
        Mass,
        pid,
        stride_cand_b,
        stride_cand_s,
        stride_uni_b,
        stride_uni_s,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_s,
        stride_dp_v,
        NUM_SLOTS,
        VOCAB_SIZE,
        MASS_TILES,
        HAS_VOCAB_MAP=HAS_VOCAB_MAP,
    )
    idx_ptr_base = RetriveIndex + pid * stride_idx_b
    last_accepted_global_idx = tl.load(idx_ptr_base)
    tl.store(AcceptIndex + pid * stride_idx_b, last_accepted_global_idx)
    for step in range(1, num_accept + 1):
        draft_token = tl.load(Candidates + pid * stride_cand_b + step * stride_cand_s)
        tl.store(Predicts + last_accepted_global_idx, draft_token)
        last_accepted_global_idx = tl.load(idx_ptr_base + step * stride_idx_s)
        tl.store(
            AcceptIndex + pid * stride_idx_b + step * stride_idx_s,
            last_accepted_global_idx,
        )
    tl.store(AcceptTokenNum + pid, num_accept)

    stats = TileStats + pid * NUM_TILES * 2
    # Tile sums from 0.0 in tile order, as the classic passes 1 and 2 add them.
    if norm_sum < 0.0:
        norm_sum = 0.0
        for t in range(NUM_TILES):
            norm_sum += tl.load(stats + t * 2)
    target_u = tl.load(UniformSamplesFinal + pid) * norm_sum
    cum_sum = 0.0
    match_tile = -1
    match_base = 0.0
    for t in range(NUM_TILES):
        if match_tile < 0:
            if cum_sum + tl.load(stats + t * 2 + 1) > target_u:
                match_tile = t
                match_base = cum_sum
            cum_sum += tl.load(stats + t * 2)

    # The classic fallback when no tile matches (degenerate residual).
    final_token = VOCAB_SIZE - 1
    if match_tile >= 0:
        val = _split_residual_tile(
            TargetProbs,
            DraftProbs,
            VocabMap,
            pid,
            num_accept,
            num_accept == NUM_SLOTS - 1,
            residual_scale,
            match_tile * BLOCK_V,
            stride_tp_b,
            stride_tp_s,
            stride_tp_v,
            stride_dp_b,
            stride_dp_s,
            stride_dp_v,
            VOCAB_SIZE,
            BLOCK_V,
            HAS_VOCAB_MAP,
        )
        candidates_mask = match_base + tl.cumsum(val, axis=0) > target_u
        final_token = match_tile * BLOCK_V + tl.argmax(
            candidates_mask.to(tl.int32), axis=0
        )
    tl.store(Predicts + last_accepted_global_idx, final_token)


def _chain_speculative_sampling_block_split(
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    retrive_index,
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    draft_probs,
    draft_probs_vocab_map,
    *,
    block_reduce,
    block_v,
    num_warps,
):
    """Same outputs as ``speculative_sampling_classic_kernel`` with
    ``BLOCK_VERIFICATION``, launched with the same ``block_reduce``, ``block_v`` and
    ``num_warps``; those fix the summation order the bitwise equality rests on."""
    batch_size, num_slots = candidates.shape
    vocab_size = target_probs.shape[-1]
    has_vocab_map = draft_probs_vocab_map is not None
    vocab_map = draft_probs_vocab_map if has_vocab_map else candidates
    mass_tiles = triton.cdiv(vocab_size, block_reduce)
    num_tiles = triton.cdiv(vocab_size, block_v)
    # Written in full before they are read in each call, so allocating them inside a
    # CUDA graph capture is safe; nothing carries over between calls.
    mass = torch.empty(
        (batch_size, max(num_slots - 2, 0), mass_tiles),
        dtype=torch.float32,
        device=target_probs.device,
    )
    tile_stats = torch.empty(
        (batch_size, num_tiles, 2), dtype=torch.float32, device=target_probs.device
    )
    strides = (
        candidates.stride(0),
        candidates.stride(1),
        retrive_index.stride(0),
        retrive_index.stride(1),
        uniform_samples.stride(0),
        uniform_samples.stride(1),
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_probs.stride(2),
    )
    consts = dict(
        NUM_SLOTS=num_slots,
        VOCAB_SIZE=vocab_size,
        MASS_TILES=mass_tiles,
        HAS_VOCAB_MAP=has_vocab_map,
    )
    # Only prefixes 1 .. num_slots - 2 have a residual mass; the last accepts on r alone.
    if num_slots > 2:
        _block_split_mass_kernel[(batch_size, num_slots - 2, mass_tiles)](
            candidates,
            target_probs,
            draft_probs,
            vocab_map,
            mass,
            *strides,
            **consts,
            BLOCK_REDUCE=block_reduce,
            num_warps=num_warps,
        )
    _block_split_tile_kernel[(batch_size, num_tiles)](
        candidates,
        uniform_samples,
        target_probs,
        draft_probs,
        vocab_map,
        mass,
        tile_stats,
        *strides,
        **consts,
        BLOCK_V=block_v,
        NUM_TILES=num_tiles,
        num_warps=num_warps,
    )
    _block_split_final_kernel[(batch_size,)](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrive_index,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        draft_probs,
        vocab_map,
        mass,
        tile_stats,
        *strides,
        **consts,
        BLOCK_V=block_v,
        NUM_TILES=num_tiles,
        num_warps=num_warps,
    )


def chain_speculative_sampling_triton(
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    retrive_index,
    retrive_next_token,
    retrive_next_sibling,  # not used in chain verification
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    draft_probs,
    threshold_single,
    threshold_acc,
    deterministic,  # not used
    *,
    block_verification: bool = False,
    draft_probs_vocab_map: torch.Tensor | None = None,
):
    batch_size, num_slots = candidates.shape
    vocab_size = target_probs.shape[-1]
    if draft_probs_vocab_map is not None:
        assert (
            draft_probs_vocab_map.ndim == 1
            and draft_probs_vocab_map.shape[0] == vocab_size
            and draft_probs_vocab_map.is_contiguous()
        ), "draft_probs_vocab_map must be contiguous int32 [V_target]"
        assert draft_probs_vocab_map.dtype == torch.int32
        assert draft_probs_vocab_map.device == target_probs.device, (
            "draft_probs_vocab_map must be on the same device as target_probs"
        )
    has_vocab_map = draft_probs_vocab_map is not None
    vocab_map = draft_probs_vocab_map if has_vocab_map else candidates
    # Keep CDF tiles small, and cap multi-tile reductions to avoid register spills.
    block_reduce = min(triton.next_power_of_2(vocab_size), 32768)
    num_warps = 8 if block_verification and block_reduce > 4096 else 4
    block_v = 4096

    # The split path keeps partial sums in fp32 scratch, which is the classic kernel's
    # accumulation type, and so its result bit for bit, only for fp32 p and q.
    # From 128 requests the split path stops paying off; measured
    # split/classic kernel time at batch 128 on GB300, cold L2, vocab 129280-163840,
    # was 0.82-1.65 at 5 slots and 1.39-3.47 at 9 slots (random to all-accept coins).
    if (
        block_verification
        and target_probs.dtype == draft_probs.dtype == torch.float32
        and batch_size < 128
    ):
        _chain_speculative_sampling_block_split(
            predicts,
            accept_index,
            accept_token_num,
            candidates,
            retrive_index,
            uniform_samples,
            uniform_samples_for_final_sampling,
            target_probs,
            draft_probs,
            draft_probs_vocab_map,
            block_reduce=block_reduce,
            block_v=block_v,
            num_warps=num_warps,
        )
        return

    if not block_verification:
        num_tiles = triton.cdiv(vocab_size, block_v)
        if _should_split_final_sampling(
            batch_size, num_tiles, target_probs.device
        ) and _chain_speculative_sampling_split(
            predicts,
            accept_index,
            accept_token_num,
            candidates,
            retrive_index,
            uniform_samples,
            uniform_samples_for_final_sampling,
            target_probs,
            draft_probs,
            draft_probs_vocab_map,
            batch_size=batch_size,
            num_slots=num_slots,
            vocab_size=vocab_size,
            num_tiles=num_tiles,
            block_v=block_v,
            num_warps=num_warps,
        ):
            return

    grid = (batch_size,)
    speculative_sampling_classic_kernel[grid](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrive_index,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        draft_probs,
        candidates.stride(0),
        candidates.stride(1),
        retrive_index.stride(0),
        retrive_index.stride(1),
        uniform_samples.stride(0),
        uniform_samples.stride(1),
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_probs.stride(2),
        NUM_SLOTS=num_slots,
        VOCAB_SIZE=vocab_size,
        BLOCK_V=block_v,
        BLOCK_VERIFICATION=block_verification,
        BLOCK_REDUCE=block_reduce,
        HAS_VOCAB_MAP=has_vocab_map,
        VocabMap=vocab_map,
        num_warps=num_warps,
    )
