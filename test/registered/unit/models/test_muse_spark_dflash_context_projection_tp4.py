"""Muse Spark CUDA TP4 sequence-parallel prefill: DFlash row-local context projection
(``token_shards_context_fc``, ``project_context_shard`` + ``sp_exit_gather`` +
``context_projected_by_target``) and sliced decode projection vs TP-split ``fc``.

Usage::

    python test/registered/unit/models/test_muse_spark_dflash_context_projection_tp4.py
"""

from __future__ import annotations

import os
from unittest import mock

import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.models import dflash
from sglang.srt.models.dflash import DFlash2DraftModel
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-b200")
pytestmark = pytest.mark.skipif(
    not is_cuda() or "LOCAL_RANK" not in os.environ,
    reason="run through the four-GPU entry point",
)

_HIDDEN = 8192
_CAPTURE = [0, 1, 2, 4, 5]


@pytest.fixture(scope="module")
def tp_group():
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if world != 4:
        pytest.skip("requires a group of four GPUs")
    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=world, rank=rank, local_rank=rank, backend="nccl"
    )
    publish_build_topology(tp_size=world, world_rank=rank)
    initialize_model_parallel()
    yield get_parallel().tp_group
    destroy_model_parallel()
    destroy_distributed_environment()
    reset_context()


def _make_weights():
    gen = torch.Generator(device="cpu").manual_seed(0)
    in_features = len(_CAPTURE) * _HIDDEN
    fc_weight = torch.randn(
        _HIDDEN, in_features, generator=gen, dtype=torch.bfloat16
    ) * (in_features**-0.5)
    norm_weight = torch.empty(_HIDDEN, dtype=torch.bfloat16).uniform_(
        0.5, 1.5, generator=gen
    )
    return fc_weight, norm_weight


def _build_draft(
    *,
    sp_enabled: bool,
    fc_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    tp_aux_fc: bool = True,
):
    config = PretrainedConfig(
        hidden_size=_HIDDEN,
        num_hidden_layers=1,
        vocab_size=16,
        rms_norm_eps=1e-6,
        dflash_config=dict(
            selector_rank=2, selector_top_k=2, target_layer_ids=list(_CAPTURE)
        ),
    )
    with (
        mock.patch.object(DFlash2DraftModel, "decoder_layer_cls") as layer_cls,
        mock.patch.object(
            layernorm_sp, "layernorm_sp_enabled", return_value=sp_enabled
        ),
        mock.patch.object(dflash, "_is_muse_spark_target", return_value=True),
        envs.SGLANG_OPT_DFLASH_TP_AUX_FC.override(tp_aux_fc),
    ):
        layer_cls.return_value = nn.Module()
        layer_cls.return_value.self_attn = nn.Identity()
        draft = DFlash2DraftModel(config)
    draft.to(device="cuda", dtype=torch.bfloat16)
    draft.load_weights([("fc.weight", fc_weight), ("hidden_norm.weight", norm_weight)])
    return draft


@torch.inference_mode()
def test_token_shards_context_fc_weight_loading(tp_group):
    fc_weight, norm_weight = _make_weights()
    sp_draft = _build_draft(
        sp_enabled=True, fc_weight=fc_weight, norm_weight=norm_weight
    )
    split_draft = _build_draft(
        sp_enabled=False, fc_weight=fc_weight, norm_weight=norm_weight
    )

    rank = tp_group.rank_in_group
    width = _HIDDEN // tp_group.world_size
    expected_cols = (rank * width, (rank + 1) * width)

    assert sp_draft.token_shards_context_fc
    assert sp_draft.fc_tp_columns == expected_cols
    assert sp_draft.fc.weight.shape == (_HIDDEN, len(_CAPTURE) * _HIDDEN)
    torch.testing.assert_close(sp_draft.fc.weight, fc_weight.cuda(), atol=0, rtol=0)

    assert not split_draft.token_shards_context_fc
    assert split_draft.fc_tp_columns == expected_cols
    assert split_draft.fc.weight.shape == (width, len(_CAPTURE) * _HIDDEN)
    start, end = expected_cols
    torch.testing.assert_close(
        split_draft.fc.weight, fc_weight[start:end].cuda(), atol=0, rtol=0
    )

    with envs.SGLANG_OPT_MUSE_DFLASH_FC_TOKEN_SHARD.override(False):
        disabled_draft = _build_draft(
            sp_enabled=True, fc_weight=fc_weight, norm_weight=norm_weight
        )
    assert not disabled_draft.token_shards_context_fc
    assert disabled_draft.fc.weight.shape == (width, len(_CAPTURE) * _HIDDEN)
    torch.testing.assert_close(
        disabled_draft.fc.weight, fc_weight[start:end].cuda(), atol=0, rtol=0
    )


# tp_aux_fc=False: the plain fc, which every rank already holds whole.
@pytest.mark.parametrize("tp_aux_fc", [True, False])
@pytest.mark.parametrize("tokens", [128, 2048, 4097])
@torch.inference_mode()
def test_row_local_sp_projection_matches_unsharded(tp_group, tokens, tp_aux_fc):
    fc_weight, norm_weight = _make_weights()
    sp_draft = _build_draft(
        sp_enabled=True,
        fc_weight=fc_weight,
        norm_weight=norm_weight,
        tp_aux_fc=tp_aux_fc,
    )
    assert sp_draft.token_shards_context_fc

    gen = torch.Generator(device="cpu").manual_seed(tokens)
    full_aux = torch.randn(
        tokens, len(_CAPTURE) * _HIDDEN, generator=gen, dtype=torch.bfloat16
    ).cuda()
    ref_context = sp_draft.project_target_hidden(full_aux)

    # Decline on mismatched dtype or width.
    assert sp_draft.project_context_shard(full_aux[:4].float()) is None
    assert sp_draft.project_context_shard(full_aux[:4, :_HIDDEN]) is None

    shard = layernorm_sp.sp_entry_scatter(full_aux)
    local_proj = sp_draft.project_context_shard(shard)
    assert local_proj is not None
    assert local_proj.shape == (shard.shape[0], _HIDDEN)
    assert local_proj.dtype == torch.bfloat16

    gathered = layernorm_sp.sp_exit_gather(local_proj, num_tokens=tokens)
    assert gathered.shape == (tokens, _HIDDEN)

    sp_draft.context_projected_by_target = True
    sp_context = sp_draft.project_target_hidden(gathered)
    assert sp_context.shape == ref_context.shape
    assert sp_context.dtype == ref_context.dtype
    torch.testing.assert_close(sp_context, ref_context, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("tokens", [1, 8, 64, 513])
@torch.inference_mode()
def test_sliced_decode_projection_matches_split_fc(tp_group, tokens):
    fc_weight, norm_weight = _make_weights()
    sp_draft = _build_draft(
        sp_enabled=True, fc_weight=fc_weight, norm_weight=norm_weight
    )
    split_draft = _build_draft(
        sp_enabled=False, fc_weight=fc_weight, norm_weight=norm_weight
    )
    # Decode inputs arrive unprojected [tokens, K*H] and must bypass the
    # pre-projected shortcut even after SP prefill sets context_projected_by_target.
    sp_draft.context_projected_by_target = True

    gen = torch.Generator(device="cpu").manual_seed(1000 + tokens)
    decode_aux = torch.randn(
        tokens, len(_CAPTURE) * _HIDDEN, generator=gen, dtype=torch.bfloat16
    ).cuda()

    out_sp = sp_draft.project_target_hidden(decode_aux)
    out_split = split_draft.project_target_hidden(decode_aux)
    torch.testing.assert_close(out_sp, out_split, atol=0, rtol=0)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
