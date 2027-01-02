import unittest
from typing import Optional

import sgl_kernel  # noqa: F401
import torch
import torch.nn.functional as F
from sgl_kernel.mamba import causal_conv1d_fn_cpu, causal_conv1d_update_cpu

from sglang.srt.configs.mamba_utils import KimiLinearCacheParams, KimiLinearStateShape
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import parametrize, precision
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="extra-test-cpu-intel")

causal_conv1d_weight_pack = torch.ops.sgl_kernel.causal_conv1d_weight_pack
causal_conv1d_fwd = torch.ops.sgl_kernel.causal_conv1d_fwd_cpu
causal_conv1d_update = torch.ops.sgl_kernel.causal_conv1d_update_cpu


torch.manual_seed(1234)

PAD_SLOT_ID = -1


def causal_conv1d_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    initial_states: Optional[torch.Tensor] = None,
    return_final_states: bool = False,
    final_states_out: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
):
    """
    x: (batch, dim, seqlen)
    weight: (dim, width)
    bias: (dim,)
    initial_states: (batch, dim, width - 1)
    final_states_out: (batch, dim, width - 1)

    out: (batch, dim, seqlen)
    """
    if activation not in [None, "silu", "swish"]:
        raise NotImplementedError("activation must be None, silu, or swish")
    dtype_in = x.dtype
    x = x.to(weight.dtype)
    seqlen = x.shape[-1]
    dim, width = weight.shape
    if initial_states is None:
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=width - 1, groups=dim)
    else:
        x = torch.cat([initial_states, x], dim=-1)
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=0, groups=dim)
    out = out[..., :seqlen]
    if return_final_states:
        final_states = F.pad(x, (width - 1 - x.shape[-1], 0)).to(
            dtype_in
        )  # (batch, dim, width - 1)
        if final_states_out is not None:
            final_states_out.copy_(final_states)
        else:
            final_states_out = final_states
    out = (out if activation is None else F.silu(out)).to(dtype=dtype_in)
    return (out, None) if not return_final_states else (out, final_states_out)


def causal_conv1d_update_ref(
    x, conv_state, weight, bias=None, activation=None, cache_seqlens=None
):
    """
    x: (batch, dim) or (batch, dim, seqlen)
    conv_state: (batch, dim, state_len), where state_len >= width - 1
    weight: (dim, width)
    bias: (dim,)
    cache_seqlens: (batch,), dtype int32.
        If not None, the conv_state is treated as a circular buffer.
        The conv_state will be updated by copying x to the
        conv_state starting at the index
        @cache_seqlens % state_len before performing the convolution.

    out: (batch, dim) or (batch, dim, seqlen)
    """
    if activation not in [None, "silu", "swish"]:
        raise NotImplementedError("activation must be None, silu, or swish")

    x = x.unsqueeze(-1)
    batch, dim, seqlen = x.shape
    width = weight.shape[1]
    state_len = conv_state.shape[-1]

    x_new = torch.cat([conv_state, x], dim=-1)
    conv_state.copy_(x_new[:, :, -state_len:])
    out = F.conv1d(x_new, weight.unsqueeze(1), bias, padding=0, groups=dim)[
        :, :, -seqlen:
    ]

    out = out.squeeze(-1)
    return out if activation is None else F.silu(out)


class TestCausalConv1d(CustomTestCase):
    activation = "silu"

    @parametrize(
        batch=[1, 1024],
        dim=[96, 512],
        seqlen=[2, 36],
        width=[4],
        has_bias=[True, False],
        has_initial_state=[True, False],
    )
    def test_causal_conv1d(
        self,
        batch,
        dim,
        seqlen,
        width,
        has_bias,
        has_initial_state,
        dtype=torch.bfloat16,
        prepack=True,
    ):
        x = torch.randn(batch, seqlen, dim).to(dtype).transpose_(-1, -2)
        weight = torch.randn(dim, width).to(dtype)
        bias = torch.randn(dim).to(dtype) if has_bias else None

        if has_initial_state:
            initial_states = torch.randn(batch, dim, width - 1, dtype=dtype)
            has_initial_state_tensor = torch.ones(batch, dtype=torch.bool)
        else:
            initial_states = None
            has_initial_state_tensor = None

        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        out_ref, final_states_ref = causal_conv1d_ref(
            x,
            weight,
            bias,
            initial_states,
            return_final_states=has_initial_state,
            activation=self.activation,
        )

        out = causal_conv1d_fwd(
            x,
            packed_weight,
            bias,
            initial_states,
            None,
            None,
            has_initial_state_tensor,
            self.activation in ["silu"],
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(
            final_states_ref, initial_states, atol=atol, rtol=rtol
        )

    @parametrize(
        batch=[11],
        dim=[96],
        max_seqlen=[66],
        width=[4],
    )
    def test_causal_conv1d_varlen(
        self,
        batch,
        dim,
        max_seqlen,
        width,
        has_bias=False,
        dtype=torch.bfloat16,
        prepack=False,
    ):
        total_entries = batch + 3

        seqlens = torch.randint(1, max_seqlen, (batch + 1,))
        seqlens[0] = 0
        # 1 or 2 must test
        seqlens[-2] = 2

        query_start_loc = torch.cumsum(seqlens, dim=0).to(torch.int32)

        seqlen = query_start_loc[-1].item()
        x = torch.randn(seqlen, dim, dtype=dtype).transpose_(-1, -2)
        weight = torch.randn(dim, width, dtype=dtype)
        bias = torch.randn(dim, dtype=dtype) if has_bias else None

        final_states = torch.randn(total_entries, dim, width - 1, dtype=dtype)
        final_states_ref = final_states.clone()

        has_initial_states = torch.randint(0, 2, (batch,), dtype=torch.bool).fill_(
            False
        )
        state_indices = torch.randperm(total_entries, dtype=torch.int32)[:batch]

        out_ref = []
        out_ref_b = []

        return_final_states = final_states is not None
        splits = torch.split(x, seqlens[1:].tolist(), dim=1)
        for i, x_s in enumerate(splits):
            out_ref_b.append(
                causal_conv1d_ref(
                    x_s.unsqueeze(0),
                    weight,
                    bias,
                    activation=self.activation,
                    return_final_states=return_final_states,
                    final_states_out=(
                        final_states_ref[state_indices[i]].unsqueeze(0)
                        if return_final_states
                        else None
                    ),
                    initial_states=(
                        final_states_ref[state_indices[i]].unsqueeze(0)
                        if has_initial_states[i]
                        else None
                    ),
                )
            )
        out_ref.append(torch.cat([t[0] for t in out_ref_b], dim=2))
        out_ref_tensor = torch.cat(out_ref, dim=0).squeeze(0)

        out = causal_conv1d_fwd(
            x,
            weight,
            bias,
            final_states,
            query_start_loc,
            state_indices,
            has_initial_states,
            self.activation in ["silu"],
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref_tensor, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(final_states_ref, final_states, atol=atol, rtol=rtol)

    @parametrize(
        dim=[96],
        width=[4],
        has_bias=[True, False],
        prepack=[False, True],
    )
    def test_causal_conv1d_varlen_mixed_initial_states(
        self, dim, width, has_bias, prepack, dtype=torch.bfloat16
    ):
        # Mixed cache hits (has_initial_state=True) and misses (False), including
        # seqlen=1 on both sides, to exercise the cached-state branch of
        # causal_conv1d_fwd_varlen_kernel_impl. Checks both output and cache.
        seqlens_list = [1, 5, 1, 2, 17, 3, 1, 40]
        has_initial_list = [True, False, False, True, True, False, True, False]
        batch = len(seqlens_list)
        total_entries = batch + 3

        seqlens = torch.tensor([0] + seqlens_list)
        query_start_loc = torch.cumsum(seqlens, dim=0).to(torch.int32)
        seqlen = query_start_loc[-1].item()

        x = torch.randn(seqlen, dim, dtype=dtype).transpose_(-1, -2)
        weight = torch.randn(dim, width, dtype=dtype)
        bias = torch.randn(dim, dtype=dtype) if has_bias else None
        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        conv_states = torch.randn(total_entries, dim, width - 1, dtype=dtype)
        conv_states_ref = conv_states.clone()
        has_initial_states = torch.tensor(has_initial_list, dtype=torch.bool)
        state_indices = torch.randperm(total_entries, dtype=torch.int32)[:batch]

        out_ref_list = []
        for i, x_s in enumerate(torch.split(x, seqlens_list, dim=1)):
            idx = state_indices[i]
            init = (
                conv_states_ref[idx].unsqueeze(0).clone()
                if has_initial_states[i]
                else None
            )
            out_s, _ = causal_conv1d_ref(
                x_s.unsqueeze(0),
                weight,
                bias,
                initial_states=init,
                return_final_states=True,
                final_states_out=conv_states_ref[idx].unsqueeze(0),
                activation=self.activation,
            )
            out_ref_list.append(out_s[0])
        out_ref = torch.cat(out_ref_list, dim=-1)

        out = causal_conv1d_fwd(
            x,
            packed_weight,
            bias,
            conv_states,
            query_start_loc,
            state_indices,
            has_initial_states,
            self.activation in ["silu"],
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_states_ref, conv_states, atol=atol, rtol=rtol)

    @parametrize(
        dim=[96],
        seqlen=[1, 7],
        width=[4],
    )
    def test_causal_conv1d_fwd_pad_slot(
        self, dim, seqlen, width, dtype=torch.bfloat16, prepack=True
    ):
        batch = 5
        total_entries = 6
        x = torch.randn(batch, seqlen, dim, dtype=dtype).transpose_(-1, -2)
        weight = torch.randn(dim, width, dtype=dtype)
        bias = torch.randn(dim, dtype=dtype)
        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        conv_states = torch.randn(total_entries, dim, width - 1, dtype=dtype)
        conv_states_ref = conv_states.clone()
        state_indices = torch.tensor(
            [2, PAD_SLOT_ID, 0, PAD_SLOT_ID, 4], dtype=torch.int32
        )
        has_initial_states = torch.tensor(
            [True, True, False, False, True], dtype=torch.bool
        )

        out_ref = torch.zeros_like(x)
        for i in range(batch):
            idx = int(state_indices[i].item())
            if idx == PAD_SLOT_ID:
                continue
            init = (
                conv_states_ref[idx].unsqueeze(0).clone()
                if has_initial_states[i]
                else None
            )
            out_s, _ = causal_conv1d_ref(
                x[i : i + 1],
                weight,
                bias,
                initial_states=init,
                return_final_states=True,
                final_states_out=conv_states_ref[idx].unsqueeze(0),
                activation=self.activation,
            )
            out_ref[i] = out_s[0]

        out = causal_conv1d_fwd(
            x,
            packed_weight,
            bias,
            conv_states,
            None,
            state_indices,
            has_initial_states,
            self.activation in ["silu"],
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_states_ref, conv_states, atol=atol, rtol=rtol)

        # Out-of-range conv_state_indices must raise RuntimeError.
        for bad_idx in (total_entries, -2):
            bad_indices = state_indices.clone()
            bad_indices[0] = bad_idx
            with self.assertRaises(RuntimeError):
                causal_conv1d_fwd(
                    x,
                    packed_weight,
                    bias,
                    conv_states,
                    None,
                    bad_indices,
                    has_initial_states,
                    self.activation in ["silu"],
                    PAD_SLOT_ID,
                    prepack,
                )

    @parametrize(
        dim=[96],
        width=[4],
    )
    def test_causal_conv1d_varlen_pad_slot(
        self, dim, width, dtype=torch.bfloat16, prepack=True
    ):
        seqlens_list = [1, 4, 1, 35, 2]
        has_initial_list = [True, False, True, False, True]
        state_indices_list = [3, PAD_SLOT_ID, 1, PAD_SLOT_ID, 5]
        total_entries = 6

        seqlens = torch.tensor([0] + seqlens_list)
        query_start_loc = torch.cumsum(seqlens, dim=0).to(torch.int32)
        seqlen = query_start_loc[-1].item()

        x = torch.randn(seqlen, dim, dtype=dtype).transpose_(-1, -2)
        weight = torch.randn(dim, width, dtype=dtype)
        bias = torch.randn(dim, dtype=dtype)
        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        conv_states = torch.randn(total_entries, dim, width - 1, dtype=dtype)
        conv_states_ref = conv_states.clone()
        has_initial_states = torch.tensor(has_initial_list, dtype=torch.bool)
        state_indices = torch.tensor(state_indices_list, dtype=torch.int32)

        out_ref_list = []
        for i, x_s in enumerate(torch.split(x, seqlens_list, dim=1)):
            idx = state_indices_list[i]
            if idx == PAD_SLOT_ID:
                out_ref_list.append(torch.zeros_like(x_s))
                continue
            init = (
                conv_states_ref[idx].unsqueeze(0).clone()
                if has_initial_states[i]
                else None
            )
            out_s, _ = causal_conv1d_ref(
                x_s.unsqueeze(0),
                weight,
                bias,
                initial_states=init,
                return_final_states=True,
                final_states_out=conv_states_ref[idx].unsqueeze(0),
                activation=self.activation,
            )
            out_ref_list.append(out_s[0])
        out_ref = torch.cat(out_ref_list, dim=-1)

        out = causal_conv1d_fwd(
            x,
            packed_weight,
            bias,
            conv_states,
            query_start_loc,
            state_indices,
            has_initial_states,
            self.activation in ["silu"],
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_states_ref, conv_states, atol=atol, rtol=rtol)

        # Out-of-range conv_state_indices must raise RuntimeError.
        for bad_idx in (total_entries, -2):
            bad_indices = state_indices.clone()
            bad_indices[2] = bad_idx
            with self.assertRaises(RuntimeError):
                causal_conv1d_fwd(
                    x,
                    packed_weight,
                    bias,
                    conv_states,
                    query_start_loc,
                    bad_indices,
                    has_initial_states,
                    self.activation in ["silu"],
                    PAD_SLOT_ID,
                    prepack,
                )

    @parametrize(
        dim=[96],
        width=[4],
    )
    def test_causal_conv1d_update_pad_slot(
        self, dim, width, dtype=torch.bfloat16, prepack=True
    ):
        batch = 5
        total_entries = 6
        x = torch.randn(batch, dim, dtype=dtype)
        weight = torch.randn(dim, width, dtype=dtype)
        bias = torch.randn(dim, dtype=dtype)
        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        conv_state = torch.randn(total_entries, dim, width - 1, dtype=dtype)
        conv_state_ref = conv_state.clone()
        conv_state_indices = torch.tensor(
            [4, PAD_SLOT_ID, 1, PAD_SLOT_ID, 2], dtype=torch.int32
        )

        valid_mask = conv_state_indices != PAD_SLOT_ID
        valid_indices = conv_state_indices[valid_mask]
        valid_states_ref = conv_state_ref[valid_indices].clone()
        out_valid_ref = causal_conv1d_update_ref(
            x[valid_mask], valid_states_ref, weight, bias, activation=self.activation
        )
        conv_state_ref[valid_indices] = valid_states_ref
        out_ref = torch.zeros_like(x)
        out_ref[valid_mask] = out_valid_ref

        out = causal_conv1d_update(
            x,
            conv_state,
            packed_weight,
            bias,
            self.activation in ["silu"],
            None,
            conv_state_indices,
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_state_ref, conv_state, atol=atol, rtol=rtol)

        # Out-of-range conv_state_indices must raise RuntimeError.
        for bad_idx in (total_entries, -2):
            bad_indices = conv_state_indices.clone()
            bad_indices[0] = bad_idx
            with self.assertRaises(RuntimeError):
                causal_conv1d_update(
                    x,
                    conv_state,
                    packed_weight,
                    bias,
                    self.activation in ["silu"],
                    None,
                    bad_indices,
                    PAD_SLOT_ID,
                    prepack,
                )

    @parametrize(
        batch=[11],
        dim=[32, 64, 96],
        width=[4],
    )
    def test_causal_conv1d_update(
        self, batch, dim, width, has_bias=False, dtype=torch.bfloat16, prepack=True
    ):
        x = torch.randn(batch, dim).to(dtype)
        conv_state = torch.randn(batch, dim, width - 1, dtype=dtype)
        weight = torch.randn(dim, width).to(dtype)
        bias = torch.randn(dim).to(dtype) if has_bias else None

        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        conv_state_ref = conv_state.clone()
        out_ref = causal_conv1d_update_ref(
            x, conv_state_ref, weight, bias, activation=self.activation
        )

        cache_seqlens = None
        conv_state_indices = None
        out = causal_conv1d_update(
            x,
            conv_state,
            packed_weight,
            bias,
            self.activation in ["silu"],
            cache_seqlens,
            conv_state_indices,
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(conv_state_ref, conv_state, atol=atol, rtol=rtol)

    @parametrize(
        batch=[7],
        dim=[96],
        width=[4],
    )
    def test_causal_conv1d_update_with_batch_gather(
        self, batch, dim, width, has_bias=False, dtype=torch.bfloat16, prepack=True
    ):
        total_entries = batch + 3

        x = torch.randn(batch, dim).to(dtype=dtype)

        conv_state_indices = torch.randperm(total_entries)[:batch].to(dtype=torch.int32)
        conv_state = torch.randn(total_entries, dim, width - 1, dtype=dtype)

        weight = torch.randn(dim, width).to(dtype=dtype)
        bias = torch.randn(dim).to(dtype=dtype) if has_bias else None
        conv_state_ref = conv_state[conv_state_indices, :]

        packed_weight = causal_conv1d_weight_pack(weight) if prepack else weight

        out_ref = causal_conv1d_update_ref(
            x, conv_state_ref, weight, bias, activation=self.activation
        )

        cache_seqlens = None
        out = causal_conv1d_update(
            x,
            conv_state,
            packed_weight,
            bias,
            self.activation in ["silu"],
            cache_seqlens,
            conv_state_indices,
            PAD_SLOT_ID,
            prepack,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(
            conv_state_ref, conv_state[conv_state_indices, :], atol=atol, rtol=rtol
        )

    @parametrize(num_prefill=[1, 6])
    def test_kda_decode_after_prefill(self, num_prefill):
        """With the KDA state pool, decode steps after a prefill match one long prefill."""
        num_tokens, dim = 9, 192
        x = torch.randn(num_tokens, dim + 16).bfloat16()[:, :dim]
        weight = causal_conv1d_weight_pack(torch.randn(dim, 4))
        pool = MambaPool(
            size=4,
            spec_state_size=0,
            cache_params=KimiLinearCacheParams(
                shape=KimiLinearStateShape.create(
                    tp_world_size=1, num_heads=2, head_dim=32
                ),
                layers=[0],
            ),
            mamba_layer_ids=[0],
            device="cpu",
        )

        def conv_states():
            return pool.mamba_cache.conv[0][0].transpose(-1, -2)

        def prefill(length, slot):
            return causal_conv1d_fn_cpu(
                x[:length].transpose(0, 1),
                weight,
                None,
                "silu",
                conv_states(),
                torch.tensor([False]),
                torch.tensor([slot], dtype=torch.int32),
                torch.tensor([0, length], dtype=torch.int32),
                None,
            ).transpose(0, 1)

        expected = prefill(num_tokens, slot=1)
        prefill(num_prefill, slot=2)
        for step in range(num_prefill, num_tokens):
            out = causal_conv1d_update_cpu(
                x[step : step + 1],
                conv_states(),
                weight,
                None,
                "silu",
                torch.tensor([2], dtype=torch.int32),
            )
            torch.testing.assert_close(out[0], expected[step], atol=0.01, rtol=0.01)


if __name__ == "__main__":
    unittest.main()
