# SPDX-License-Identifier: Apache-2.0
"""Ling CSA verify prepare/commit Triton kernels against FP32 references."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.ling import csa_verify_commit, csa_verify_prepare
from sglang.srt.layers.attention.ling import csa_ops
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")

DEVICE = "cuda"
D_MODEL = 128
TABLE_STRIDE = 256
TABLE_COLS = 200


def _build_prepare_inputs(
    ratio: int, window: int, axes: int, weighted: bool, has_bias: bool, seed: int
) -> dict:
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    bs = 4
    num_slots = 5
    slots = torch.tensor([1, 2, 3, 0], dtype=torch.int32, device=DEVICE)
    active_mask = torch.tensor(
        [True, True, True, False], dtype=torch.bool, device=DEVICE
    )
    prefixes = torch.tensor([68, 128, 13, 7], dtype=torch.int32, device=DEVICE)
    generations = torch.tensor([3, 5, 7, 9], dtype=torch.int32, device=DEVICE)

    pending_key = torch.randn(
        num_slots, ratio, D_MODEL, dtype=torch.bfloat16, device=DEVICE, generator=g
    )
    pending_gate = (
        torch.randn(
            num_slots, ratio, D_MODEL, dtype=torch.bfloat16, device=DEVICE, generator=g
        )
        if weighted
        else None
    )
    pending_pos = torch.randint(
        100, 900, (num_slots, axes), dtype=torch.int64, device=DEVICE, generator=g
    )
    pending_count = torch.zeros(num_slots, dtype=torch.int32, device=DEVICE)
    pending_prefix = torch.full((num_slots,), -1, dtype=torch.int32, device=DEVICE)
    pending_gen = torch.full((num_slots,), -1, dtype=torch.int32, device=DEVICE)

    # Slot 1 (row 0) continues an unfinished block at a non-page boundary.
    pending_prefix[1] = 68
    pending_count[1] = 68 % ratio
    pending_gen[1] = 3
    # Slot 2 (row 1) starts from an empty prefix aligned to the 64-token page.
    # Slot 3 (row 2) continues an unfinished block with a carried tail.
    pending_prefix[3] = 13
    pending_count[3] = 13 % ratio
    pending_gen[3] = 7

    ws_key = torch.randn(
        num_slots, window, D_MODEL, dtype=torch.bfloat16, device=DEVICE, generator=g
    )
    ws_gate = (
        torch.randn(
            num_slots, window, D_MODEL, dtype=torch.bfloat16, device=DEVICE, generator=g
        )
        if weighted
        else None
    )
    ws_pos = torch.randint(
        1000,
        2000,
        (num_slots, window, axes),
        dtype=torch.int64,
        device=DEVICE,
        generator=g,
    )
    ws_gen = torch.full((num_slots,), -1, dtype=torch.int32, device=DEVICE)
    ws_gen[4] = 42  # unused slot must remain untouched

    raw_key = torch.randn(
        bs * window, D_MODEL, dtype=torch.bfloat16, device=DEVICE, generator=g
    )
    raw_gate = (
        torch.randn(
            bs * window, D_MODEL, dtype=torch.bfloat16, device=DEVICE, generator=g
        )
        if weighted
        else None
    )
    bias = (
        torch.randn(ratio, D_MODEL, dtype=torch.bfloat16, device=DEVICE, generator=g)
        if has_bias
        else None
    )
    token_positions = torch.randint(
        0, 10000, (bs * window, axes), dtype=torch.int64, device=DEVICE, generator=g
    )
    table = torch.arange(
        num_slots * TABLE_STRIDE, dtype=torch.int32, device=DEVICE
    ).reshape(num_slots, TABLE_STRIDE)[:, :TABLE_COLS]

    return {
        "ratio": ratio,
        "window": window,
        "axes": axes,
        "weighted": weighted,
        "has_bias": has_bias,
        "bs": bs,
        "num_slots": num_slots,
        "slots": slots,
        "active_mask": active_mask,
        "prefixes": prefixes,
        "generations": generations,
        "pending_key": pending_key,
        "pending_gate": pending_gate,
        "pending_pos": pending_pos,
        "pending_count": pending_count,
        "pending_prefix": pending_prefix,
        "pending_gen": pending_gen,
        "ws_key": ws_key,
        "ws_gate": ws_gate,
        "ws_pos": ws_pos,
        "ws_gen": ws_gen,
        "raw_key": raw_key,
        "raw_gate": raw_gate,
        "bias": bias,
        "token_positions": token_positions,
        "table": table,
    }


def _expected_prepare(inputs: dict) -> dict:
    ratio = inputs["ratio"]
    window = inputs["window"]
    axes = inputs["axes"]
    bs = inputs["bs"]
    groups = (window + ratio - 1) // ratio
    weighted = inputs["weighted"]
    has_bias = inputs["has_bias"]

    pending_key = inputs["pending_key"]
    pending_gate = inputs["pending_gate"]
    pending_pos = inputs["pending_pos"]
    pending_count = inputs["pending_count"]
    pending_prefix = inputs["pending_prefix"]
    pending_gen = inputs["pending_gen"]
    ws_key = inputs["ws_key"].clone()
    ws_gate = inputs["ws_gate"].clone() if inputs["ws_gate"] is not None else None
    ws_pos = inputs["ws_pos"].clone()
    ws_gen = inputs["ws_gen"].clone()
    raw_key = inputs["raw_key"]
    raw_gate = inputs["raw_gate"]
    bias = inputs["bias"]
    token_positions = inputs["token_positions"]
    table = inputs["table"]

    num_slots = min(ws_key.shape[0], pending_key.shape[0], table.shape[0])
    keys = torch.zeros(bs * groups, ratio, D_MODEL, dtype=torch.bfloat16, device=DEVICE)
    logits = torch.zeros(
        bs * groups, ratio, D_MODEL, dtype=torch.float32, device=DEVICE
    )
    positions = torch.zeros(axes, bs * groups, dtype=torch.int64, device=DEVICE)
    token_slots = torch.zeros(bs * groups, dtype=torch.int64, device=DEVICE)
    complete = torch.zeros(bs * groups, dtype=torch.bool, device=DEVICE)

    for r in range(bs):
        active = bool(inputs["active_mask"][r])
        slot = int(inputs["slots"][r])
        if not active:
            slot = 0
        valid_slot = 0 <= slot < num_slots and ((not active) or slot > 0)
        if not valid_slot:
            slot = 0
        prefix = int(inputs["prefixes"][r])
        gen = int(inputs["generations"][r])
        carried = prefix % ratio
        continuous = (
            int(pending_prefix[slot]) == prefix
            and int(pending_count[slot]) == carried
            and int(pending_gen[slot]) == gen
        )
        valid = (
            valid_slot
            and int(ws_gen[slot]) < 0
            and ((not active) or (prefix >= 0 and (prefix % 64 == 0 or continuous)))
        )
        assert valid, f"row {r} must be a valid prepare input"

        if valid and active:
            ws_key[slot] = raw_key[r * window : (r + 1) * window]
            if ws_gate is not None:
                ws_gate[slot] = raw_gate[r * window : (r + 1) * window]
            ws_pos[slot] = token_positions[r * window : (r + 1) * window]
            ws_gen[slot] = gen

        for g_idx in range(groups):
            group_row = r * groups + g_idx
            start = g_idx * ratio - carried
            if start < 0:
                anchor = pending_pos[slot].clone()
            else:
                idx = r * window + min(max(start, 0), window - 1)
                anchor = token_positions[idx].clone()
            positions[:, group_row] = anchor

            complete_flag = valid and active and (start + ratio <= window)
            complete[group_row] = complete_flag
            col = prefix + start if complete_flag else 0
            assert 0 <= col < table.shape[1]
            token_slots[group_row] = int(table[slot, col].item())

            for m in range(ratio):
                i = g_idx * ratio + m
                old = i < carried
                if old:
                    key = pending_key[slot, min(i, ratio - 1)]
                    gate_val = (
                        pending_gate[slot, min(i, ratio - 1)].to(torch.bfloat16)
                        if weighted
                        else None
                    )
                else:
                    new_row = r * window + min(max(i - carried, 0), window - 1)
                    key = raw_key[new_row]
                    gate_val = (
                        raw_gate[new_row].to(torch.bfloat16) if weighted else None
                    )
                keys[group_row, m] = key
                if weighted:
                    value = gate_val.float()
                else:
                    value = torch.zeros(D_MODEL, dtype=torch.float32, device=DEVICE)
                if has_bias:
                    value = value + bias[i % ratio].float()
                logits[group_row, m] = value

    return {
        "keys": keys,
        "logits": logits,
        "positions": positions,
        "token_slots": token_slots,
        "complete": complete,
        "ws_key": ws_key,
        "ws_gate": ws_gate,
        "ws_pos": ws_pos,
        "ws_gen": ws_gen,
    }


def _commit_inputs_from_prepared(prep_inputs: dict, prepared: dict) -> dict:
    window = prep_inputs["window"]
    commits = torch.tensor([window + 2, 4, 1, 0], dtype=torch.int32, device=DEVICE)
    slots = prep_inputs["slots"]
    return {
        "ratio": prep_inputs["ratio"],
        "window": window,
        "axes": prep_inputs["axes"],
        "weighted": prep_inputs["weighted"],
        "has_bias": prep_inputs["has_bias"],
        "bs": prep_inputs["bs"],
        "slots": slots,
        "enabled": slots > 0,
        "prefixes": prep_inputs["prefixes"],
        "generations": prep_inputs["generations"],
        "commits": commits,
        "pending_key": prep_inputs["pending_key"].clone(),
        "pending_gate": (
            prep_inputs["pending_gate"].clone()
            if prep_inputs["pending_gate"] is not None
            else None
        ),
        "pending_pos": prep_inputs["pending_pos"].clone(),
        "pending_count": prep_inputs["pending_count"].clone(),
        "pending_prefix": prep_inputs["pending_prefix"].clone(),
        "pending_gen": prep_inputs["pending_gen"].clone(),
        "ws_key": prepared["ws_key"].clone(),
        "ws_gate": (
            prepared["ws_gate"].clone() if prepared["ws_gate"] is not None else None
        ),
        "ws_pos": prepared["ws_pos"].clone(),
        "ws_gen": prepared["ws_gen"].clone(),
        "bias": (
            prep_inputs["bias"].clone() if prep_inputs["bias"] is not None else None
        ),
        "table": prep_inputs["table"],
    }


def _expected_commit(inputs: dict) -> dict:
    ratio = inputs["ratio"]
    window = inputs["window"]
    axes = inputs["axes"]
    bs = inputs["bs"]
    groups = (window + ratio - 1) // ratio
    rows = bs * groups
    weighted = inputs["weighted"]
    has_bias = inputs["has_bias"]

    pending_key = inputs["pending_key"]
    pending_gate = inputs["pending_gate"]
    pending_pos = inputs["pending_pos"]
    pending_count = inputs["pending_count"]
    pending_prefix = inputs["pending_prefix"]
    pending_gen = inputs["pending_gen"]
    ws_key = inputs["ws_key"]
    ws_gate = inputs["ws_gate"]
    ws_pos = inputs["ws_pos"]
    ws_gen = inputs["ws_gen"]
    table = inputs["table"]
    bias = inputs["bias"]
    slots = inputs["slots"]
    enabled = inputs["enabled"]
    prefixes = inputs["prefixes"]
    commits = inputs["commits"]
    generations = inputs["generations"]

    out_key = torch.zeros(rows, D_MODEL, dtype=torch.bfloat16, device=DEVICE)
    out_pos = torch.zeros(axes, rows, dtype=torch.int64, device=DEVICE)
    out_slot = torch.zeros(rows, dtype=torch.int64, device=DEVICE)
    out_active = torch.zeros(rows, dtype=torch.bool, device=DEVICE)
    p_key = pending_key.clone()
    p_gate = pending_gate.clone() if pending_gate is not None else None
    p_pos = pending_pos.clone()
    p_count = pending_count.clone()
    p_prefix = pending_prefix.clone()
    p_gen = pending_gen.clone()
    ws_gen_out = ws_gen.clone()

    for r in range(bs):
        slot = int(slots[r])
        prefix = int(prefixes[r])
        is_enabled = bool(enabled[r])
        length = min(max(int(commits[r]), 0), window) if is_enabled else 0
        staged = int(ws_gen[slot])
        identity_ok = staged >= 0
        if generations is not None:
            identity_ok = identity_ok and staged == int(generations[r])
        carried = prefix % ratio
        expected = int(pending_prefix[slot])
        continuous = expected == prefix and int(pending_count[slot]) == carried
        page_aligned = expected == -1 and prefix % 64 == 0
        valid = ((not is_enabled) or identity_ok) and (
            (length == 0) or continuous or page_aligned
        )
        assert valid, f"row {r} must be a valid commit input"
        total = carried + length

        for g_idx in range(groups):
            first = g_idx * ratio
            out_row = r * groups + g_idx
            complete_flag = valid and length > 0 and (first + ratio <= total)
            out_active[out_row] = complete_flag
            if complete_flag:
                keys = []
                logits = []
                for m in range(ratio):
                    offset = first + m
                    from_pending = offset < carried
                    if from_pending:
                        key = pending_key[slot, offset].float()
                        gate_val = (
                            pending_gate[slot, offset].float() if weighted else None
                        )
                    else:
                        key = ws_key[slot, offset - carried].float()
                        gate_val = (
                            ws_gate[slot, offset - carried].float()
                            if weighted
                            else None
                        )
                    keys.append(key)
                    if weighted:
                        value = gate_val
                    else:
                        value = torch.zeros(D_MODEL, dtype=torch.float32, device=DEVICE)
                    if has_bias:
                        value = value + bias[m].float()
                    logits.append(value)
                keys_tensor = torch.stack(keys)
                logits_tensor = torch.stack(logits)
                weights = torch.softmax(logits_tensor, dim=0)
                pooled = (weights * keys_tensor).sum(0).to(torch.bfloat16)
                out_key[out_row] = pooled
                if first < carried:
                    anchor = pending_pos[slot]
                else:
                    anchor = ws_pos[slot, first - carried]
                out_pos[:, out_row] = anchor
                out_slot[out_row] = int(table[slot, prefix - carried + first].item())
            else:
                out_key[out_row] = 0
                out_pos[:, out_row] = 0
                out_slot[out_row] = 0

        if valid and length > 0:
            tail = total % ratio
            first = (total // ratio) * ratio
            for m in range(ratio):
                offset = first + m
                tail_mask = m < tail
                from_pending = offset < carried
                if tail_mask and from_pending:
                    key = pending_key[slot, offset]
                    gate_val = pending_gate[slot, offset] if weighted else None
                elif tail_mask and not from_pending:
                    key = ws_key[slot, offset - carried]
                    gate_val = ws_gate[slot, offset - carried] if weighted else None
                else:
                    key = torch.zeros(D_MODEL, dtype=torch.bfloat16, device=DEVICE)
                    gate_val = (
                        torch.zeros(D_MODEL, dtype=torch.bfloat16, device=DEVICE)
                        if weighted
                        else None
                    )
                p_key[slot, m] = key
                if weighted:
                    p_gate[slot, m] = gate_val
            if tail > 0 and first >= carried:
                p_pos[slot] = ws_pos[slot, first - carried]
            p_count[slot] = tail
            p_prefix[slot] = prefix + length
            p_gen[slot] = staged

        if valid:
            ws_gen_out[slot] = -1

    # update_verify_pending clears slot zero after the kernel returns.
    ws_gen_out[0] = -1
    return {
        "pooled": out_key,
        "positions": out_pos,
        "token_slots": out_slot,
        "active": out_active,
        "pending_key": p_key,
        "pending_gate": p_gate,
        "pending_pos": p_pos,
        "pending_count": p_count,
        "pending_prefix": p_prefix,
        "pending_gen": p_gen,
        "ws_gen": ws_gen_out,
    }


def _wrap_state(
    inputs: dict,
) -> tuple[SimpleNamespace, SimpleNamespace, SimpleNamespace]:
    pending = SimpleNamespace(
        raw_key=inputs["pending_key"],
        raw_gate=inputs["pending_gate"],
        block_start_position=inputs["pending_pos"],
        valid_count=inputs["pending_count"],
        expected_prefix=inputs["pending_prefix"],
        generation=inputs["pending_gen"],
    )
    workspace = SimpleNamespace(
        window=inputs["window"],
        raw_key=inputs["ws_key"],
        raw_gate=inputs["ws_gate"],
        positions=inputs["ws_pos"],
        generation=inputs["ws_gen"],
    )
    meta = SimpleNamespace(
        request_slots=inputs["slots"],
        prefix_lens=inputs["prefixes"],
        request_generations=inputs["generations"],
        active_request_mask=inputs.get("active_mask"),
    )
    return pending, workspace, meta


@pytest.mark.parametrize(
    "ratio,window,axes,weighted,has_bias",
    [
        pytest.param(4, 6, 1, False, False, id="r4-w6-a1-plain"),
        pytest.param(4, 6, 3, True, True, id="r4-w6-a3-gated-bias"),
        pytest.param(2, 16, 1, True, False, id="r2-w16-a1-gated"),
        pytest.param(8, 2, 3, False, True, id="r8-w2-a3-bias"),
    ],
)
def test_prepare_kernel_matches_reference(
    ratio: int, window: int, axes: int, weighted: bool, has_bias: bool
) -> None:
    inputs = _build_prepare_inputs(ratio, window, axes, weighted, has_bias, seed=0)
    expected = _expected_prepare(inputs)
    pending, workspace, meta = _wrap_state(inputs)

    keys, logits, anchors, token_slots, complete = (
        csa_verify_prepare.prepare_verify_members(
            inputs["raw_key"],
            inputs["raw_gate"],
            inputs["bias"],
            inputs["token_positions"],
            meta,
            pending,
            workspace,
            inputs["table"],
            ratio,
        )
    )

    assert torch.equal(keys, expected["keys"])
    assert torch.equal(logits, expected["logits"])
    expected_positions = (
        expected["positions"][0] if axes == 1 else expected["positions"]
    )
    assert torch.equal(anchors, expected_positions)
    assert torch.equal(token_slots, expected["token_slots"])
    assert torch.equal(complete, expected["complete"])
    assert torch.equal(workspace.raw_key, expected["ws_key"])
    if weighted:
        assert torch.equal(workspace.raw_gate, expected["ws_gate"])
    assert torch.equal(workspace.positions, expected["ws_pos"])
    assert torch.equal(workspace.generation, expected["ws_gen"])


@pytest.mark.parametrize(
    "ratio,window,axes,weighted,has_bias",
    [
        pytest.param(4, 6, 1, False, False, id="r4-w6-a1-plain"),
        pytest.param(4, 6, 3, True, True, id="r4-w6-a3-gated-bias"),
        pytest.param(2, 16, 1, True, False, id="r2-w16-a1-gated"),
        pytest.param(8, 2, 3, False, True, id="r8-w2-a3-bias"),
    ],
)
def test_commit_kernel_matches_reference(
    ratio: int, window: int, axes: int, weighted: bool, has_bias: bool
) -> None:
    prep_inputs = _build_prepare_inputs(ratio, window, axes, weighted, has_bias, seed=0)
    commit_inputs = _commit_inputs_from_prepared(
        prep_inputs, _expected_prepare(prep_inputs)
    )
    expected = _expected_commit(commit_inputs)

    pending, workspace, _ = _wrap_state(commit_inputs)
    pooled, positions, token_slots, active = (
        csa_verify_commit.commit_verify_pending_cuda(
            workspace,
            pending,
            commit_inputs["bias"],
            commit_inputs["table"],
            ratio,
            commit_inputs["slots"],
            commit_inputs["prefixes"],
            commit_inputs["commits"],
            commit_inputs["enabled"],
            commit_inputs["generations"],
        )
    )

    torch.testing.assert_close(
        pooled.float(), expected["pooled"].float(), atol=2e-2, rtol=2e-2
    )
    expected_positions = (
        expected["positions"][0] if axes == 1 else expected["positions"]
    )
    assert torch.equal(positions, expected_positions)
    assert torch.equal(token_slots, expected["token_slots"])
    assert torch.equal(active, expected["active"])
    assert torch.equal(pending.raw_key, expected["pending_key"])
    if weighted:
        assert torch.equal(pending.raw_gate, expected["pending_gate"])
    assert torch.equal(pending.block_start_position, expected["pending_pos"])
    assert torch.equal(pending.valid_count, expected["pending_count"])
    assert torch.equal(pending.expected_prefix, expected["pending_prefix"])
    assert torch.equal(pending.generation, expected["pending_gen"])
    assert torch.equal(workspace.generation, expected["ws_gen"])


@pytest.mark.parametrize(
    "ratio,window,axes,weighted,has_bias",
    [
        pytest.param(4, 6, 1, False, False, id="r4-w6-a1-plain"),
        pytest.param(4, 6, 3, True, True, id="r4-w6-a3-gated-bias"),
    ],
)
def test_verify_wrappers_roundtrip(
    ratio: int, window: int, axes: int, weighted: bool, has_bias: bool
) -> None:
    prep_inputs = _build_prepare_inputs(ratio, window, axes, weighted, has_bias, seed=0)
    expected_prepare = _expected_prepare(prep_inputs)
    expected_pooled_prepare = (
        (
            torch.softmax(expected_prepare["logits"], dim=1)
            * expected_prepare["keys"].float()
        )
        .sum(dim=1)
        .to(torch.bfloat16)
    )
    commit_inputs = _commit_inputs_from_prepared(prep_inputs, expected_prepare)
    expected_commit = _expected_commit(commit_inputs)

    pending, workspace, meta = _wrap_state(prep_inputs)
    token_positions = prep_inputs["token_positions"]
    if axes == 1:
        positions = token_positions[:, 0].contiguous()
    else:
        positions = token_positions.T.contiguous()

    prepared = csa_ops.prepare_verify_blocks(
        prep_inputs["raw_key"],
        prep_inputs["raw_gate"],
        prep_inputs["bias"],
        positions,
        meta,
        pending,
        prep_inputs["table"],
        ratio,
        workspace,
    )
    torch.testing.assert_close(
        prepared.raw_key.float(), expected_pooled_prepare.float(), atol=2e-2, rtol=2e-2
    )
    expected_positions = (
        expected_prepare["positions"][0] if axes == 1 else expected_prepare["positions"]
    )
    assert torch.equal(prepared.rope_positions, expected_positions)
    assert torch.equal(prepared.token_slots, expected_prepare["token_slots"])
    assert torch.equal(prepared.active_mask, expected_prepare["complete"])

    updated = csa_ops.update_verify_pending(
        workspace,
        pending,
        commit_inputs["bias"],
        prep_inputs["table"],
        commit_inputs["slots"],
        commit_inputs["prefixes"],
        commit_inputs["commits"],
        commit_inputs["enabled"],
        commit_inputs["generations"],
    )
    torch.testing.assert_close(
        updated.raw_key.float(), expected_commit["pooled"].float(), atol=2e-2, rtol=2e-2
    )
    expected_commit_positions = (
        expected_commit["positions"][0] if axes == 1 else expected_commit["positions"]
    )
    assert torch.equal(updated.rope_positions, expected_commit_positions)
    assert torch.equal(updated.token_slots, expected_commit["token_slots"])
    assert torch.equal(updated.active_mask, expected_commit["active"])
    assert torch.equal(pending.raw_key, expected_commit["pending_key"])
    if weighted:
        assert torch.equal(pending.raw_gate, expected_commit["pending_gate"])
    assert torch.equal(pending.block_start_position, expected_commit["pending_pos"])
    assert torch.equal(pending.valid_count, expected_commit["pending_count"])
    assert torch.equal(pending.expected_prefix, expected_commit["pending_prefix"])
    assert torch.equal(pending.generation, expected_commit["pending_gen"])
    assert torch.equal(workspace.generation, expected_commit["ws_gen"])


def test_wrapper_rejects_mismatched_inputs() -> None:
    keys = torch.zeros(4, D_MODEL, dtype=torch.bfloat16, device=DEVICE)
    tail = SimpleNamespace(
        block_start_position=torch.zeros(2, 1, dtype=torch.int64, device=DEVICE)
    )
    with pytest.raises(ValueError, match="positions"):
        csa_ops.prepare_verify_blocks(
            keys,
            None,
            None,
            torch.zeros(3, dtype=torch.int64, device=DEVICE),
            SimpleNamespace(),
            tail,
            torch.zeros(1, 1, dtype=torch.int32, device=DEVICE),
            4,
            SimpleNamespace(),
        )

    slots = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
    tail_commit = SimpleNamespace(
        raw_key=torch.zeros(2, 4, D_MODEL, dtype=torch.bfloat16, device=DEVICE)
    )
    with pytest.raises(ValueError, match="batch-aligned"):
        csa_ops.update_verify_pending(
            SimpleNamespace(),
            tail_commit,
            None,
            torch.zeros(2, 8, dtype=torch.int32, device=DEVICE),
            slots,
            slots,
            torch.tensor([1], dtype=torch.int32, device=DEVICE),
            slots > 0,
            slots,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
