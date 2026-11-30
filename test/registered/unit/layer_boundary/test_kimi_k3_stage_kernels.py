"""Kimi K3's own kernels for a layer's sums and gathers serve its
attention-residual bank only: the standard residual path keeps the
boundary's collectives, even where those kernels run.
With SGLANG_K3_SP_ATTN_RES the bank and the stream stay on each rank's shard
across SP-MoE layers."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import test_declared_decoder_boundary as fixture
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.layers.communication import k3_ar_fusion, k3_sp_collective
from sglang.srt.layers.layer_boundary import BatchVariant, layer_stack
from sglang.srt.layers.layer_boundary.residual.attn_bank import (
    AttnBank,
    AttnBankOutputRead,
)
from sglang.srt.models import kimi_k3
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

# A latent MoE on every layer after the first.
CONFIG = SimpleNamespace(
    is_moe=True,
    num_experts=8,
    first_k_dense_replace=1,
    moe_layer_freq=1,
    routed_expert_hidden_size=2,
    num_hidden_layers=4,
    is_kda_layer=lambda layer_idx: False,
)


@contextmanager
def k3_planning(parallel, **options):
    """fixture.planning, also for the parallel layout K3's own declaration
    code reads (prefill CP, pipeline width)."""
    if not hasattr(parallel, "pp_size"):
        parallel.pp_size = 1
    if not hasattr(parallel, "cp_strategy"):
        parallel.cp_strategy = None
    with (
        fixture.planning(parallel, **options),
        patch.object(kimi_k3, "get_parallel", lambda: parallel),
    ):
        yield


def moe_layer(*, bank, sp_moe, all_reduce_fusion):
    """A K3 latent MoE layer's attributes that its stage declarations read."""
    layer = kimi_k3.KimiK3DecoderLayer.__new__(kimi_k3.KimiK3DecoderLayer)
    nn.Module.__init__(layer)
    layer.use_attn_residuals = bank
    layer.is_block_write_layer = False
    layer._sp_moe = sp_moe
    layer.all_reduce_fusion = all_reduce_fusion
    layer.input_layernorm = fixture.Norm()
    layer.post_attention_layernorm = fixture.Norm()
    for name in (
        "self_attention_res_proj",
        "self_attention_res_norm",
        "mlp_res_proj",
        "mlp_res_norm",
    ):
        setattr(layer, name, None)
    return layer


def declare(
    layers, *, sp_moe, carries=False, sp_collective=True, config=CONFIG, sp=False
):
    """Declare ``layers`` (index -> layer) in one layer stack, as if the
    stack enabled bank carry (``carries``), using K3's eligibility check.
    The final bank read gathers an SP-MoE layer's rows through the selected
    collective backend."""
    bank = AttnBank()
    has_bank = any(layer.use_attn_residuals for layer in layers.values())
    # Every layer of a model with a bank block size carries the bank.
    config = SimpleNamespace(
        **{**vars(config), "attn_res_block_size": 4 if has_bank else None}
    )
    parallel = fixture.parallel_of(attn_dp=1, attn_tp=2, pp_size=1)
    with (
        patch.object(k3_sp_collective, "enabled", return_value=sp_collective),
        patch.object(k3_ar_fusion, "enabled", return_value=True),
        patch.object(kimi_k3, "_shards_moe_rows", return_value=sp_moe),
        patch.object(kimi_k3, "get_parallel", return_value=parallel),
        patch.object(
            kimi_k3,
            "get_spec",
            return_value=SimpleNamespace(speculative_algorithm=None),
        ),
        envs.SGLANG_K3_SP_ATTN_RES.override(carries),
        k3_planning(
            parallel,
            a2a=sp_moe,
            boundary_reduction="ar",
            sp=sp,
        ),
    ):
        final_read = (
            AttnBankOutputRead(
                bank,
                None,
                None,
                fixture.Norm(),
                attn_tp_gather=(
                    k3_sp_collective.all_gather if sp_moe and sp_collective else None
                ),
                reads_attn_tp_slices=kimi_k3._carries_bank_slices(config),
            )
            if has_bank
            else None
        )
        with layer_stack(final_read=final_read):
            for idx, layer in layers.items():
                layer._declare_stages(config, idx, bank)


class TestKimiK3BankOnShards(CustomTestCase):
    def stack(self, *, carries):
        layers = {
            idx: moe_layer(bank=True, sp_moe=True, all_reduce_fusion=False)
            for idx in (1, 2, 3)
        }
        declare(layers, sp_moe=True, carries=carries)
        return [
            (
                layer.attn_boundary.plan.paths[BatchVariant.ORDINARY],
                layer.ffn_boundary.plan.paths[BatchVariant.ORDINARY],
            )
            for layer in layers.values()
        ]

    def test_the_shard_mode_is_decided_at_construction(self):
        # A rank holds only its own rows of the bank: no pipeline rank after
        # it, no draft model capturing the target's hidden states, and no
        # dense layer after an MoE layer.
        cases = {
            (None, 1, 1): True,
            ("EAGLE", 1, 1): True,
            (None, 2, 1): False,
            ("EAGLE3", 1, 1): False,
            ("DFLASH", 1, 1): False,
            ("DSPARK", 1, 1): False,
            (None, 1, 2): False,
        }
        for (algorithm, pp_size, moe_layer_freq), carries in cases.items():
            config = SimpleNamespace(
                **{
                    **vars(CONFIG),
                    "attn_res_block_size": 4,
                    "num_hidden_layers": 6,
                    "moe_layer_freq": moe_layer_freq,
                }
            )
            with (
                self.subTest(
                    algorithm=algorithm,
                    pp_size=pp_size,
                    moe_layer_freq=moe_layer_freq,
                ),
                patch.object(kimi_k3, "_shards_moe_rows", return_value=True),
                envs.SGLANG_K3_SP_ATTN_RES.override(True),
                patch.object(
                    kimi_k3, "get_parallel", lambda: SimpleNamespace(pp_size=pp_size)
                ),
                patch.object(
                    kimi_k3,
                    "get_spec",
                    lambda: SimpleNamespace(speculative_algorithm=algorithm),
                ),
            ):
                self.assertEqual(kimi_k3._carries_bank_slices(config), carries)


if __name__ == "__main__":
    unittest.main()
