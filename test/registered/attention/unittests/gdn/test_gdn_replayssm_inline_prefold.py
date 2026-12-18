"""Unit and CUDA bit-exact parity tests for opt-in inline GDN ReplaySSM pre-fold."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn.functional import softplus

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


def _l2_norm(x: torch.Tensor) -> torch.Tensor:
    return x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.bfloat16().float()


def _reference_recurrence(
    h: torch.Tensor, inputs: list[torch.Tensor], accepted: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 sequential recurrence."""
    q, k, v, a, b = (x.double() for x in inputs)
    q = _l2_norm(q) * q.size(-1) ** -0.5
    k = _l2_norm(k)
    decay = (-softplus(a) * a.new_tensor(-3.0).exp()).exp()
    outputs, committed = [], h
    for i in range(q.size(-2)):
        ki = k[..., i, :]
        h = h * decay[..., i, None, None]
        d = b[..., i, None].sigmoid() * (
            v[..., i, :] - (h @ ki.unsqueeze(-1)).squeeze(-1)
        )
        h = h + d.unsqueeze(-1) * ki.unsqueeze(-2)
        outputs.append((h @ q[..., i, :, None]).squeeze(-1))
        committed = torch.where((accepted == i + 1)[..., None, None], h, committed)
    return torch.stack(outputs, -2), committed


class _RingModel:
    def __init__(self, length: int, width: int, h: torch.Tensor, inline: bool):
        self.length = length
        self.width = width
        self.inline = inline
        self.threshold = length - 2 * width + 1
        self.h = h.clone()
        self.base = 0
        self.wp = 0
        self.data = torch.full((length, 4 * h.size(0) + 1), torch.nan)

    def _history(self):
        rows = (self.base + torch.arange(self.wp)) % self.length
        records = self.data[rows]
        assert records.isfinite().all()
        g = records[:, -1]
        decay = (g.sum() - g.cumsum(0)).exp()[:, None]
        return g.sum().exp(), decay, *records[:, :-1].chunk(4, -1)

    def materialize(self) -> torch.Tensor:
        scale, decay, d, dr, k, kr = self._history()
        u = (d + dr) * decay
        hi, lo = _bf16(u), _bf16(u - _bf16(u))
        delta = hi.T @ k + lo.T @ k + hi.T @ kr + lo.T @ kr
        return _bf16((self.h.double() * scale.double() + delta.double()).float())

    def drain(self) -> None:
        self.h = self.materialize()
        self.base = (self.base + self.wp) % self.length
        self.wp = 0

    def step(
        self,
        inputs: list[torch.Tensor],
        accepted: int,
        *,
        track: bool = False,
        flush: bool = False,
    ) -> torch.Tensor:
        if (
            flush
            or self.wp + self.width > self.length
            or (track and self.wp >= self.threshold)
        ):
            self.drain()
        pos, length = self.wp, self.length
        past = {(self.base + i) % length for i in range(pos)}
        draft = [(self.base + pos + i) % length for i in range(self.width)]
        assert not past.intersection(draft) and pos + self.width <= length
        fold = (
            self.inline and not track and self.threshold <= pos <= length - self.width
        )
        if fold:
            self.h = self.materialize()
        q, k, v, a, b = (x.float() for x in inputs)
        q = _bf16(_l2_norm(q) * q.size(-1) ** -0.5)
        k = _l2_norm(k)
        kh, kl = _bf16(k), _bf16(k - _bf16(k))
        g = -softplus(a) * a.new_tensor(-3.0).exp()
        hq, hk = self.h @ q.T, self.h @ kh.T + self.h @ kl.T
        if pos and not fold:
            scale, decay, d, _, keys, _ = self._history()
            scaled = _bf16(d * decay).T
            hq = scale * hq + scaled @ _bf16(keys @ q.T)
            hk = scale * hk + scaled @ _bf16(keys @ kh.T)
        kk = kh @ kh.T + kh @ kl.T + kl @ kh.T + kl @ kl.T
        kq = kh @ q.T + kl @ q.T
        prefix = g.cumsum(0)
        d, out = torch.empty_like(v), torch.empty_like(v)
        for i in range(len(v)):
            weights = (prefix[i] - prefix).exp()
            hist = (weights[:i] * kk[i, :i]) @ d[:i]
            d[i] = b[i].sigmoid() * (v[i] - prefix[i].exp() * hk[:, i] - hist)
            out[i] = (
                prefix[i].exp() * hq[:, i]
                + (weights[: i + 1] * kq[: i + 1, i]) @ d[: i + 1]
            )
        self.data[draft[: len(v)]] = torch.cat(
            (_bf16(d), _bf16(d - _bf16(d)), kh, kl, g[:, None]), -1
        )
        self.data[draft[accepted:]] = torch.nan
        if fold:
            self.base = (self.base + pos) % length
            self.wp = accepted
        else:
            self.wp += accepted
        if track or (not self.inline and self.wp + 2 * self.width > length):
            self.drain()
        assert self.wp + self.width <= length
        return _bf16(out)


def test_inline_prefold_split_worklist_dispatch_cpu():
    """Verify Launch 1 skip + prepare_prefold_rows compaction + persistent Launch 2."""
    length, width = 16, 3
    threshold = length - 2 * width + 1
    limit = length - width

    def dispatch(slots, wp, flags, tracking=False):
        batch = len(slots)
        fold_rows = []
        drained = set()
        eff_limit = threshold - 1 if tracking else limit
        wp = list(wp)
        flags = list(flags)
        for i in range(batch):
            if slots[i] <= -1:
                continue
            if wp[i] <= eff_limit and flags[i] == 0:
                if not tracking and wp[i] >= threshold:
                    fold_rows.append(i)
            else:
                drained.add(i)
                wp[i] = 0
                flags[i] = 0
        launch1 = []
        for i in range(batch):
            if slots[i] <= -1:
                launch1.append(i)
                continue
            if not tracking and wp[i] >= threshold and wp[i] + width <= length:
                continue
            launch1.append(i)
        grid_y = min(batch, max(64, (batch + 3) // 4)) if batch else 0
        launch2 = []
        if not tracking and batch:
            n_fold = len(fold_rows)
            for pid in range(grid_y):
                for pos in range(pid, n_fold, grid_y):
                    launch2.append(fold_rows[pos])
        return drained, set(launch1), set(launch2), len(launch2) == len(set(launch2))

    # Case 1: n_fold == 0
    drained, l1, l2, uniq = dispatch(range(128), [4] * 128, [0] * 128)
    assert not drained and l1 == set(range(128)) and not l2 and uniq

    # Case 2: lockstep n_fold == B (forces multi-iteration persistent loop at B=896)
    drained, l1, l2, uniq = dispatch(range(896), [12] * 896, [0] * 896)
    assert not drained and not l1 and l2 == set(range(896)) and uniq

    # Case 3: mixed padding (-1), normal, prefold, oversized, explicit flush
    slots = [-1, 0, 1, 2, 3, 4, 5, 6]
    wp = [12, 5, 11, 13, 14, 15, 7, 12]
    flags = [0, 0, 0, 0, 0, 0, 1, 1]
    drained, l1, l2, uniq = dispatch(slots, wp, flags, tracking=False)
    assert drained == {4, 5, 6, 7}
    assert l2 == {2, 3}
    assert l1 == {0, 1, 4, 5, 6, 7}
    assert l1.isdisjoint(l2) and (l1 | l2) == set(range(8)) and uniq

    # Case 4: tracking drains all >= threshold and skips Launch 2
    drained, l1, l2, uniq = dispatch(slots, wp, flags, tracking=True)
    assert drained == {2, 3, 4, 5, 6, 7}
    assert not l2 and l1 == set(range(8)) and uniq


@pytest.mark.parametrize("length,width", [(16, 3), (16, 4), (32, 4)])
def test_inline_prefold_ring_equivalence_cpu(length: int, width: int):
    """Bit-exact circular ring state machine across wraps, drains, resets, and tracking."""
    torch.manual_seed(length + width)
    errors = torch.zeros(2, 2, dtype=torch.float64)
    wraps = 0
    for row in range(6):
        h = _bf16(torch.randn(16, 16) * 0.1)
        stock, inline = (_RingModel(length, width, h, mode) for mode in (False, True))
        exact, origin = h.double(), 0
        for t in range(300):
            if row == 0 and t in (91, 210):
                h = _bf16(torch.randn_like(h))
                exact, origin = h.double(), 0
                for ring in (stock, inline):
                    ring.h, ring.wp, ring.base = h.clone(), 0, 0
            if row == 1 and t % 39 == 12:
                stock.drain()
                inline.drain()
            if row == 2 and t == 0:
                inline.wp = length - 1
                inline.data.normal_(0, 0.05)
                stock.h, stock.base = inline.materialize(), inline.wp
                origin = inline.wp
                exact = stock.h.double()
            size = 1 if t % 29 == 0 else width
            n = int(torch.randint(1, size + 1, ()))
            if row == 3 and inline.wp >= inline.threshold and t % 3 == 0:
                n = 0
            x = [torch.randn(size, 16).bfloat16() for _ in range(3)]
            x += [torch.randn(size).bfloat16() for _ in range(2)]
            ref, exact = _reference_recurrence(exact, x, torch.tensor(n))
            results = []
            for j, ring in enumerate((stock, inline)):
                out = ring.step(x, n, track=t % 53 == 22, flush=t % 71 == 31)
                assert (ring.base + ring.wp) % length == (origin + n) % length
                state = ring.materialize()
                results.append(torch.cat((out, state)).view(torch.int32))
                for col, err in enumerate((out - ref, state - exact)):
                    errors[j, col] = torch.maximum(errors[j, col], err.abs().max())
            assert torch.equal(*results), (row, t, stock.wp, inline.wp)
            wraps += (origin + n) // length
            origin = (origin + n) % length
    assert errors.isfinite().all() and (errors[1] <= errors[0]).all() and wraps >= 80


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("length,width,batch", [(16, 3, 16), (32, 4, 12)])
def test_inline_prefold_cuda_bit_exact_and_drain(length: int, width: int, batch: int):
    """Bit-exact parity of Triton inline pre-fold vs stock lazy-fold across ring wraps."""
    from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
        commit_gdn_replayssm_after_verify,
        drain_gdn_replayssm_rows,
        gdn_replayssm_spec_decode,
        prepare_prefold_rows,
    )

    device = "cuda"
    torch.manual_seed(1000 + length * 10 + width)
    num_layers, H, HV, K, V = 2, 2, 4, 128, 128
    num_slots = batch + 2

    def make_state():
        return SimpleNamespace(
            temporal=torch.randn(
                num_layers, num_slots, HV, V, K, device=device, dtype=torch.bfloat16
            )
            * 0.05,
            replayssm_d=torch.zeros(
                num_layers,
                num_slots,
                HV,
                length,
                V,
                device=device,
                dtype=torch.bfloat16,
            ),
            replayssm_k=torch.zeros(
                num_layers, num_slots, H, length, K, device=device, dtype=torch.bfloat16
            ),
            replayssm_g=torch.zeros(
                num_layers, num_slots, HV, length, device=device, dtype=torch.float32
            ),
            replayssm_rawv=torch.zeros(
                num_layers,
                num_slots,
                HV,
                length,
                V,
                device=device,
                dtype=torch.bfloat16,
            ),
            replayssm_rawk=torch.zeros(
                num_layers, num_slots, H, length, K, device=device, dtype=torch.bfloat16
            ),
            replayssm_beta=None,
            conv=[],
            intermediate_conv_window=[],
        )

    stock_state = make_state()
    inline_state = SimpleNamespace(
        temporal=stock_state.temporal.clone(),
        replayssm_d=stock_state.replayssm_d.clone(),
        replayssm_k=stock_state.replayssm_k.clone(),
        replayssm_g=stock_state.replayssm_g.clone(),
        replayssm_rawv=stock_state.replayssm_rawv.clone(),
        replayssm_rawk=stock_state.replayssm_rawk.clone(),
        replayssm_beta=None,
        conv=[],
        intermediate_conv_window=[],
    )

    stock_wp = torch.zeros(num_slots, device=device, dtype=torch.int32)
    stock_base = torch.zeros(num_slots, device=device, dtype=torch.int32)
    stock_flush = torch.zeros(num_slots, device=device, dtype=torch.int8)

    inline_wp = torch.zeros(num_slots, device=device, dtype=torch.int32)
    inline_base = torch.zeros(num_slots, device=device, dtype=torch.int32)
    inline_flush = torch.zeros(num_slots, device=device, dtype=torch.int8)
    pending_slot = torch.full((num_slots,), -1, device=device, dtype=torch.int32)

    slots = torch.arange(batch, device=device, dtype=torch.int32)
    slots[0] = -1  # Include a padding row.
    units = torch.arange(batch, device=device, dtype=torch.int32)
    qsl = torch.arange(0, (batch + 1) * width, width, device=device, dtype=torch.int32)
    fold_rows = torch.empty(batch, device=device, dtype=torch.int32)
    fold_count = torch.empty(1, device=device, dtype=torch.int32)

    A_logs = [
        torch.randn(HV, device=device, dtype=torch.float32) * 0.1 - 3.0
        for _ in range(num_layers)
    ]
    dt_biases = [
        torch.randn(HV, device=device, dtype=torch.float32) * 0.1
        for _ in range(num_layers)
    ]

    for step in range(20):
        total_tokens = batch * width
        accept = torch.randint(1, width + 1, (batch,), device=device, dtype=torch.int32)
        if step % 5 == 0:
            accept[1] = 0  # Exercise zero-accepted rows across threshold.

        layer_inputs = [
            (
                torch.randn(total_tokens, H, K, device=device, dtype=torch.bfloat16)
                * 0.2,
                torch.randn(total_tokens, H, K, device=device, dtype=torch.bfloat16)
                * 0.2,
                torch.randn(total_tokens, HV, V, device=device, dtype=torch.bfloat16)
                * 0.2,
                torch.randn(total_tokens, HV, device=device, dtype=torch.bfloat16)
                * 0.2,
                torch.randn(total_tokens, HV, device=device, dtype=torch.bfloat16)
                * 0.2,
            )
            for _ in range(num_layers)
        ]

        prepare_prefold_rows(
            inline_state,
            slots,
            units,
            inline_wp,
            inline_base,
            inline_flush,
            width,
            fold_rows,
            fold_count,
            pending_slot=pending_slot,
            null_block_id=-1,
        )

        for layer_idx in range(num_layers):
            q, k, v, a, b = layer_inputs[layer_idx]
            out_stock = torch.zeros(
                total_tokens, HV, V, device=device, dtype=torch.bfloat16
            )
            out_inline = torch.zeros_like(out_stock)

            gdn_replayssm_spec_decode(
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                A_log=A_logs[layer_idx],
                dt_bias=dt_biases[layer_idx],
                checkpoint_state=stock_state.temporal[layer_idx],
                d_cache=stock_state.replayssm_d[layer_idx],
                k_cache=stock_state.replayssm_k[layer_idx],
                g_cache=stock_state.replayssm_g[layer_idx],
                rawv_cache=stock_state.replayssm_rawv[layer_idx],
                rawk_cache=stock_state.replayssm_rawk[layer_idx],
                beta_cache=None,
                out=out_stock,
                query_start_loc=qsl,
                ssm_state_indices=slots,
                replay_indices=units,
                write_pos=stock_wp,
                cache_base=stock_base,
                is_flush=stock_flush,
                max_cache_len=length,
                max_spec_len=width,
                null_block_id=-1,
                launch_mode="verify",
            )
            gdn_replayssm_spec_decode(
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                A_log=A_logs[layer_idx],
                dt_bias=dt_biases[layer_idx],
                checkpoint_state=inline_state.temporal[layer_idx],
                d_cache=inline_state.replayssm_d[layer_idx],
                k_cache=inline_state.replayssm_k[layer_idx],
                g_cache=inline_state.replayssm_g[layer_idx],
                rawv_cache=inline_state.replayssm_rawv[layer_idx],
                rawk_cache=inline_state.replayssm_rawk[layer_idx],
                beta_cache=None,
                out=out_inline,
                query_start_loc=qsl,
                ssm_state_indices=slots,
                replay_indices=units,
                write_pos=inline_wp,
                cache_base=inline_base,
                is_flush=inline_flush,
                max_cache_len=length,
                max_spec_len=width,
                null_block_id=-1,
                launch_mode="verify",
                prefold_width=width,
                fold_rows=fold_rows,
                fold_count=fold_count,
            )
            assert torch.equal(
                out_inline.view(torch.int16), out_stock.view(torch.int16)
            ), f"output mismatch at step={step}, layer={layer_idx}"

        commit_gdn_replayssm_after_verify(
            spec_state=stock_state,
            write_pos=stock_wp,
            cache_base=stock_base,
            is_flush=stock_flush,
            state_batch_indices=slots,
            replay_indices=units,
            accept_lens=accept,
            last_correct_step_indices=accept - 1,
            fold_every_commit=False,
            max_spec_len=width,
            null_block_id=-1,
        )
        commit_gdn_replayssm_after_verify(
            spec_state=inline_state,
            write_pos=inline_wp,
            cache_base=inline_base,
            is_flush=inline_flush,
            state_batch_indices=slots,
            replay_indices=units,
            accept_lens=accept,
            last_correct_step_indices=accept - 1,
            fold_every_commit=False,
            max_spec_len=width,
            null_block_id=-1,
            inline_prefold=True,
            pending_slot=pending_slot,
        )

    # Drain both states to full materialized checkpoints and verify bit-exact equality.
    drain_gdn_replayssm_rows(
        stock_state,
        slots,
        units,
        stock_wp,
        stock_base,
        stock_flush,
        null_block_id=-1,
    )
    drain_gdn_replayssm_rows(
        inline_state,
        slots,
        units,
        inline_wp,
        inline_base,
        inline_flush,
        pending_slot=pending_slot,
        null_block_id=-1,
    )
    assert torch.equal(
        inline_state.temporal[:, 1:batch].view(torch.int16),
        stock_state.temporal[:, 1:batch].view(torch.int16),
    )
    assert (inline_wp[:batch] == 0).all()
    assert (pending_slot[:batch] == -1).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
