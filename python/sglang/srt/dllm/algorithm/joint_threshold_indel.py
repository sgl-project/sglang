from typing import Any, List

import torch
import torch.nn.functional as F

from sglang.srt.dllm.algorithm.base import DllmAlgorithm
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class JointThresholdInDel(DllmAlgorithm):
    """Joint-threshold denoising with InDel (insertion & deletion) support.

    Extends JointThreshold to handle edit tokens that modify block structure.
    DELETE removes a position and pads the shortened block with MASK. SPLIT
    inserts MASK before the previous token at that position.

    The post-edit budget is cumulative and is not reset if an original mask
    reappears. This intentionally differs from the released reference decoder.
    """

    def __init__(self, config: DllmConfig):
        super().__init__(config)
        self.threshold = config.algorithm_config.get("threshold", 0.5)
        self.edit_threshold = config.algorithm_config.get("edit_threshold", 0)
        self.max_post_edit_steps = config.algorithm_config.get(
            "max_post_edit_steps", 16
        )
        if (
            isinstance(self.max_post_edit_steps, bool)
            or not isinstance(self.max_post_edit_steps, int)
            or self.max_post_edit_steps < 0
        ):
            raise ValueError(
                "max_post_edit_steps must be a non-negative integer, "
                f"got {self.max_post_edit_steps!r}"
            )
        self.max_regular_update_steps = self.block_size + self.max_post_edit_steps
        self.delete_token_id = config.delete_token_id
        self.split_token_id = config.split_token_id
        if self.delete_token_id is None or self.split_token_id is None:
            raise RuntimeError(
                f"JointThresholdInDel requires delete_token_id and split_token_id, "
                f"got delete_token_id={self.delete_token_id}, "
                f"split_token_id={self.split_token_id}"
            )

    def max_steps(self, block_size: int) -> int:
        # Regular updates, one final cleanup update, and one forward that
        # persists the cleaned block in KV cache.
        return block_size + self.max_post_edit_steps + 2

    def init_step_state(self, forward_batch: ForwardBatch) -> List[Any]:
        batch_size = forward_batch.batch_size
        input_ids = forward_batch.input_ids.view(batch_size, self.block_size)
        # Explicit metadata distinguishes literal mask IDs in committed tokens
        # from masks to denoise. Batches without literal mask IDs carry no
        # mask, and their committed tokens are the contiguous non-mask prefix.
        prompt_mask = forward_batch.dllm_prompt_mask
        if prompt_mask is None:
            prompt_lens = (input_ids != self.mask_id).cumprod(dim=1).sum(dim=1)
            positions = torch.arange(self.block_size, device=input_ids.device)
            prompt_mask = positions[None, :] < prompt_lens[:, None]
        prompt_lens = prompt_mask.sum(dim=1).tolist()
        # DELETE/SPLIT move these markers with the corresponding suffix token.
        orig_mask = torch.where(prompt_mask, False, input_ids == self.mask_id)
        return [
            {
                "prompt_len": prompt_lens[i],
                "prompt_index": prompt_mask[i],
                "is_orig_mask": orig_mask[i],
                "post_edit_steps": 0,
                "num_update_steps": 0,
                "finished": False,
                "seen_input_keys": set(),
                "sampled_history": {},
            }
            for i in range(batch_size)
        ]

    def _apply_edit_operations(
        self,
        block_tokens,
        old_block_tokens,
        is_orig_mask,
        prompt_len,
    ):
        """Apply DELETE/SPLIT to the generated suffix.

        ``block_tokens`` contains this step's selected predictions, while
        ``old_block_tokens`` contains the input block. The prompt is copied
        unchanged from the input block. In the suffix, DELETE removes a
        position and SPLIT expands it to ``[mask_id, old_block_tokens[i]]``.
        The inserted mask is new; the old token retains its ``is_orig_mask``
        flag. The result is padded or truncated to ``block_size``.
        """
        result_tokens = old_block_tokens[:prompt_len]
        result_is_orig_mask = is_orig_mask[:prompt_len]
        for i in range(prompt_len, self.block_size):
            token = block_tokens[i]
            if token == self.delete_token_id:
                continue
            elif token == self.split_token_id:
                result_tokens.extend([self.mask_id, old_block_tokens[i]])
                result_is_orig_mask.extend([False, is_orig_mask[i]])
            else:
                result_tokens.append(token)
                result_is_orig_mask.append(is_orig_mask[i])

        if len(result_tokens) > self.block_size:
            result_tokens = result_tokens[: self.block_size]
            result_is_orig_mask = result_is_orig_mask[: self.block_size]
        elif len(result_tokens) < self.block_size:
            pad_count = self.block_size - len(result_tokens)
            result_tokens.extend([self.mask_id] * pad_count)
            result_is_orig_mask.extend([False] * pad_count)

        return result_tokens, result_is_orig_mask

    def step(
        self,
        forward_batch: ForwardBatch,
        full_logits: torch.Tensor,
        states: List[Any],
    ) -> List[bool]:
        # The model forward already persisted a committed block. Its update
        # would find neither a mutable mask nor an editable token.
        if self.fdfo and all(
            s["finished"] or s["prompt_len"] == self.block_size for s in states
        ):
            for state in states:
                if not state["finished"]:
                    state["num_update_steps"] += 1
                    state["post_edit_steps"] += 1
                    state["finished"] = True
            return [True] * len(states)
        if (
            forward_batch.batch_size > 1
            and self.fdfo
            and full_logits.is_cuda
            and self.max_post_edit_steps > 0
            and forward_batch.input_ids.dtype == torch.long
            and sum(not s["finished"] for s in states) > 1
        ):
            return self._step_batched(forward_batch, full_logits, states)
        return self._step_per_row(forward_batch, full_logits, states)

    def _propose(self, ids, logits, prompt, orig, *, return_writes=False):
        mask = ~prompt & (ids == self.mask_id)
        original = mask & orig

        # Consume each tile's logits before scanning the next one. Four
        # LLaDA blocks occupy 76.75 MiB in FP32. At eight requests extra
        # launches cost more than shrinking the tiles saves.
        if ids.size(0) >= 16:
            limit = 4 * self.block_size
            cut = self.mask_id // 128 * 128  # Align the suffix to 128 columns.
        else:
            limit = 8 * self.block_size
            cut = self.mask_id
        tokens, scores = [], []
        for chunk, exclude in zip(logits.split(limit), original.flatten().split(limit)):
            tail = chunk[:, cut:].clone()
            tail[:, self.mask_id - cut].masked_fill_(exclude, -torch.inf)
            right, idx = tail.max(-1, keepdim=True)
            if cut:
                left, pos = chunk[:, :cut].max(-1, keepdim=True)
                idx = torch.where(left >= right, pos, idx + cut)
            del tail
            tokens.append(idx)
            # Masking only affects the winner. Keep the original denominator.
            scores.append(F.softmax(chunk, dim=-1).gather(-1, idx))
        x = (tokens[0] if len(tokens) == 1 else torch.cat(tokens)).view_as(ids)
        p = (scores[0] if len(scores) == 1 else torch.cat(scores)).view_as(ids)

        has_original = original.any(dim=1, keepdim=True)
        k = (mask & ~orig).sum(dim=1, keepdim=True) + 1
        high = mask & (p > self.threshold)
        force = has_original & (high.sum(dim=1, keepdim=True) < k)

        # Sorting supplies the cutoff, not the tie order of per-row topk(k).
        confidence = p.masked_fill(~mask, -torch.inf)
        ranked = confidence.sort(dim=1, descending=True).values
        cutoff = ranked.gather(1, (k - 1).clamp_max(self.block_size - 1))
        best = mask & (p >= cutoff)
        tie = force & (best.sum(dim=1, keepdim=True) != k)
        unmask = torch.where(has_original, torch.where(force, best, high), mask)
        edit = ~mask & ~prompt & (ids != x) & (p > self.edit_threshold)
        selected = torch.where(unmask | edit, x, -1)

        retry = p.isnan().any(dim=1, keepdim=True)
        exact_k = torch.where(tie & ~retry, k, 0)
        rows = torch.cat(
            (has_original, retry, exact_k, ids, selected, orig), dim=1
        ).tolist()
        ties = [(i, row[2]) for i, row in enumerate(rows) if row[2]]
        if ties:
            # Use the reference one-dimensional topk for ambiguous cutoffs. Only
            # its small index lists need a second transfer, shared by all ties.
            picks = torch.cat([confidence[i].topk(n).indices for i, n in ties]).tolist()
            offset = 0
            for i, n in ties:
                keep = set(picks[offset : offset + n])
                offset += n
                row = rows[i]
                for j in range(self.block_size):
                    if row[3 + j] == self.mask_id and j not in keep:
                        row[3 + self.block_size + j] = -1
        if return_writes:
            return rows, None if ties else selected
        return rows

    def _step_batched(self, forward_batch, full_logits, states):
        size = self.block_size
        ids = forward_batch.input_ids.view(len(states), size)
        proposals, writes = self._propose(
            ids=ids,
            return_writes=True,
            logits=full_logits[: ids.numel()],
            prompt=torch.stack([s["prompt_index"] for s in states]),
            orig=torch.stack([s["is_orig_mask"] for s in states]),
        )
        done = [False] * len(states)
        retry_rows = []
        updates = [row[3 : 3 + size] for row in proposals]
        changed = False
        moved_rows, markers = [], []
        for i, (state, proposal) in enumerate(zip(states, proposals)):
            if state["finished"]:
                writes = None
                done[i] = True
                continue
            has_original, retry = proposal[:2]
            old = updates[i]
            key = tuple(old)
            post = state["post_edit_steps"] + (not has_original)
            cleanup = (
                post >= self.max_post_edit_steps
                or state["num_update_steps"] >= self.max_regular_update_steps
            )
            selected = proposal[3 + size : 3 + 2 * size]
            if cleanup:
                # The final round fills every mask and scrubs special tokens.
                # A literal prompt MASK conservatively takes the reference path.
                retry = retry or any(
                    token in (self.mask_id, self.delete_token_id, self.split_token_id)
                    or (token < 0 and old[j] == self.mask_id)
                    for j, token in enumerate(selected)
                )
            elif not retry and key in state["seen_input_keys"]:
                # Removing other tokens cannot change an allowed argmax.
                # If any changing winner is banned, retain the reference's
                # lowest-confidence tie break and history update.
                history = state["sampled_history"]
                retry = any(
                    token >= 0 and token != old[j] and token in history.get(j, ())
                    for j, token in enumerate(selected)
                )
            if retry:
                retry_rows.append(i)
                continue

            state["num_update_steps"] += 1
            state["post_edit_steps"] = post
            if max(selected) < 0:
                state["finished"] = done[i] = True
                continue

            state["seen_input_keys"].add(key)
            block = old.copy()
            history = state["sampled_history"]
            for pos, token in enumerate(selected):
                if token >= 0:
                    history.setdefault(pos, set()).add(token)
                    block[pos] = token
            if self.delete_token_id in selected or self.split_token_id in selected:
                block, orig = self._apply_edit_operations(
                    block, old, proposal[-size:], state["prompt_len"]
                )
                moved_rows.append(i)
                markers.append(orig)
            if cleanup:
                state["finished"] = True
                done[i] = block == old
            updates[i] = block
            changed = True

        # All retries still hold their original input. Commit before replay so a
        # partial update cannot overwrite a row that took the reference path.
        if changed:
            if writes is not None and not moved_rows and not retry_rows:
                torch.where(writes >= 0, writes, ids, out=ids)
            else:
                values = torch.tensor(updates, dtype=ids.dtype, device="cpu")
                ids.copy_(values, non_blocking=True)
        if moved_rows:
            flags = torch.tensor(markers, dtype=torch.bool, device="cpu").to(
                device=ids.device, non_blocking=True
            )
            for i, flag in zip(moved_rows, flags):
                states[i]["is_orig_mask"] = flag

        if retry_rows:
            results = self._step_per_row(
                forward_batch, full_logits, states, rows=retry_rows
            )
            for i, result in zip(retry_rows, results):
                done[i] = result
        return done

    def _step_per_row(
        self,
        forward_batch: ForwardBatch,
        full_logits: torch.Tensor,
        states: List[Any],
        rows=None,
    ) -> List[bool]:
        device = forward_batch.input_ids.device
        done: List[bool] = []

        if rows is None:
            rows = range(forward_batch.batch_size)
        for i in rows:
            state = states[i]
            if state["finished"]:
                done.append(True)
                continue
            done.append(False)

            block_start = i * self.block_size
            block_end = block_start + self.block_size
            curr_input_ids = forward_batch.input_ids[block_start:block_end]
            curr_logits = full_logits[block_start:block_end]
            curr_prompt_index = state["prompt_index"]

            # Greedy decode: argmax tokens and their confidence
            x = torch.argmax(curr_logits, dim=-1)
            probabilities = F.softmax(curr_logits, dim=-1)
            p = torch.squeeze(
                torch.gather(
                    probabilities,
                    dim=-1,
                    index=torch.unsqueeze(x, -1),
                ),
                -1,
            )

            mask_index = torch.where(
                curr_prompt_index, False, curr_input_ids == self.mask_id
            )
            is_orig_mask = state["is_orig_mask"]
            original_mask_index = is_orig_mask & mask_index
            original_mask_count, total_mask_count = torch.stack(
                (original_mask_index.sum(), mask_index.sum())
            ).tolist()
            introduced_mask_count = total_mask_count - original_mask_count

            state["num_update_steps"] += 1
            # Consume a cumulative post-edit budget on rounds with no unresolved
            # original masks; a later MASK reappearance does not reset this budget.
            if original_mask_count == 0:
                state["post_edit_steps"] += 1

            post_edit_limit_reached = (
                self.max_post_edit_steps > 0
                and state["post_edit_steps"] >= self.max_post_edit_steps
            )
            is_final_cleanup = (
                post_edit_limit_reached
                or (self.max_post_edit_steps == 0 and original_mask_count == 0)
                or state["num_update_steps"] > self.max_regular_update_steps
            )

            # Replace MASK predictions at unresolved original masks before
            # selection. Otherwise, a selected position could write MASK back
            # without resolving the original mask.
            if not is_final_cleanup:
                fallback_positions = (
                    (original_mask_index & (x == self.mask_id))
                    .nonzero(as_tuple=False)
                    .view(-1)
                )
                if fallback_positions.numel() > 0:
                    fallback_logits = curr_logits[fallback_positions].clone()
                    fallback_logits[:, self.mask_id] = float("-inf")
                    fallback_tokens = torch.argmax(fallback_logits, dim=-1)
                    x[fallback_positions] = fallback_tokens
                    p[fallback_positions] = probabilities[
                        fallback_positions, fallback_tokens
                    ]

            # M2T: request introduced_mask_count + 1 transfers while original
            # masks remain. Since only introduced_mask_count masks are new, at
            # least one selected position must be an original mask. Once no
            # original masks remain, transfer all masks.
            mask_transfer_index = torch.zeros_like(mask_index)
            if total_mask_count > 0:
                confidence = torch.where(mask_index, p, float("-inf"))
                if is_final_cleanup:
                    mask_transfer_index = mask_index & ~curr_prompt_index
                elif original_mask_count > 0:
                    required_mask_transfers = 1 + introduced_mask_count
                    high_confidence_index = (confidence > self.threshold) & mask_index
                    if high_confidence_index.sum().item() >= required_mask_transfers:
                        mask_transfer_index = high_confidence_index
                    else:
                        num_transfers = min(required_mask_transfers, total_mask_count)
                        if num_transfers > 0:
                            _, selected_positions = torch.topk(
                                confidence, k=num_transfers
                            )
                            mask_transfer_index[selected_positions] = True
                else:
                    mask_transfer_index = mask_index

            # With no post-edit rounds, the update that selects the last
            # unresolved original masks also performs final cleanup.
            if (
                self.max_post_edit_steps == 0
                and original_mask_count > 0
                and not (original_mask_index & ~mask_transfer_index).any().item()
            ):
                is_final_cleanup = True
                mask_transfer_index = mask_index & ~curr_prompt_index

            # T2T: edit non-mask, non-prompt positions where model disagrees
            edit_mask = ~mask_index & ~curr_prompt_index
            edit_transfer_index = (
                (p > self.edit_threshold) & (curr_input_ids != x) & edit_mask
            )

            transfer_index = mask_transfer_index | edit_transfer_index
            write_positions = transfer_index.nonzero(as_tuple=False).view(-1)
            if write_positions.numel() == 0:
                state["finished"] = True
                done[-1] = True
                continue

            if is_final_cleanup:
                # Final cleanup must not emit MASK, DELETE, or SPLIT.
                write_tokens = x[write_positions]
                forbidden_write_mask = (
                    (write_tokens == self.mask_id)
                    | (write_tokens == self.delete_token_id)
                    | (write_tokens == self.split_token_id)
                )
                scrub_positions = write_positions[forbidden_write_mask]
                if scrub_positions.numel() > 0:
                    scrub_logits = curr_logits[scrub_positions].clone()
                    scrub_logits[:, self.mask_id] = float("-inf")
                    scrub_logits[:, self.delete_token_id] = float("-inf")
                    scrub_logits[:, self.split_token_id] = float("-inf")
                    x[scrub_positions] = torch.argmax(scrub_logits, dim=-1)

            # Anti-loop: if this block state was seen before, inject diversity
            # at the position with lowest confidence (deterministic).
            old_block = curr_input_ids.tolist()
            input_key = tuple(old_block)

            if input_key in state["seen_input_keys"] and not is_final_cleanup:
                changing_index = transfer_index & (x != curr_input_ids)
                changing_positions = changing_index.nonzero(as_tuple=False).view(-1)

                if changing_positions.numel() > 0:
                    # Pick lowest-confidence position (minimizes quality impact)
                    chosen_position = changing_positions[
                        p[changing_positions].argmin()
                    ].item()
                    chosen_position_logits = curr_logits[chosen_position, :].clone()
                    # Exclude previously sampled tokens at this position
                    for sampled_token in state["sampled_history"].get(
                        chosen_position, ()
                    ):
                        chosen_position_logits[sampled_token] = float("-inf")
                    if original_mask_index[chosen_position]:
                        chosen_position_logits[self.mask_id] = float("-inf")
                    x[chosen_position] = torch.argmax(chosen_position_logits)
            state["seen_input_keys"].add(input_key)

            write_pairs = torch.stack(
                (write_positions, x[write_positions]), dim=1
            ).tolist()
            block_tokens = old_block.copy()
            has_indel = False
            input_ids_changed = False
            # Record both M2T and T2T selections for anti-loop resampling.
            for pos, token in write_pairs:
                state["sampled_history"].setdefault(pos, set()).add(token)
                block_tokens[pos] = token
                has_indel |= token in (
                    self.delete_token_id,
                    self.split_token_id,
                )
                input_ids_changed |= token != old_block[pos]

            if has_indel:
                edited_block, new_is_orig_mask = self._apply_edit_operations(
                    block_tokens,
                    old_block,
                    is_orig_mask.tolist(),
                    state["prompt_len"],
                )
                forward_batch.input_ids[block_start:block_end] = torch.tensor(
                    edited_block, device=device, dtype=torch.long
                )
                state["is_orig_mask"] = torch.tensor(
                    new_is_orig_mask, dtype=torch.bool, device=device
                )
            else:
                curr_input_ids[write_positions] = x[write_positions]

            if is_final_cleanup:
                state["finished"] = True
                # If IDs changed, the next forward must persist their KV cache
                # before the request can be emitted.
                done[-1] = not input_ids_changed

        return done


Algorithm = JointThresholdInDel
