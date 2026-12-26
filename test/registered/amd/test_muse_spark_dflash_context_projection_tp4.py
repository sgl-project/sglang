"""Muse Spark TP4 sequence-parallel prefill: the DFlash context the target hands the draft after each rank projected
its own token rows (``project_context_shard`` + ``sp_gather``) against the draft's projection of the unsharded
captures (``project_target_hidden``, the fc split over output features)."""

import os
import types
from unittest import mock

import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.environ import envs
from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.runtime_context import reset_context
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_amd_ci(est_time=90, stage="base-c", runner_config="large-8-gpu-amd-mi35x")
pytestmark = pytest.mark.skipif(
    not is_hip() or "LOCAL_RANK" not in os.environ,
    reason="run through the four-GPU entry point",
)

_HIDDEN = 8192
_LAYERS = 6
_CAPTURE = [0, 1, 2, 4, 5]


@pytest.fixture(scope="module")
def group():
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if not is_gfx95_supported() or world != 4:
        pytest.skip("requires a gfx950 group of four GPUs")
    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=world, rank=rank, local_rank=rank, backend="nccl"
    )
    publish_build_topology(tp_size=world, world_rank=rank)
    initialize_model_parallel()
    yield get_tp_group()
    destroy_model_parallel()
    destroy_distributed_environment()
    reset_context()


def _row_norm(x):
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + 1e-6)).to(
        torch.bfloat16
    )


class _Layer(nn.Module):
    """Row-local stand-in for a decoder layer that hands on a full-precision FP32 stream."""

    def __init__(self, index):
        super().__init__()
        self.index = index

    def self_attn_input_norm(self, stream):
        return _row_norm(stream)

    def forward(self, positions, stream, forward_batch, *, attn_input, **kwargs):
        new = (
            stream * (1.0 + 0.0123 * (self.index + 1))
            + torch.sin(attn_input.float()) * 0.37
        )
        assert forward_batch.residual_stream.residual is stream
        forward_batch.residual_stream.write(new)
        return new, _row_norm(new), None


def _decoder():
    """The Muse Spark decoder with stub layers, whose forward stands in for the FFN boundaries."""
    from sglang.srt.configs.muse_spark import MuseSparkTextConfig
    from sglang.srt.rocm_muse_spark import model as muse_model

    config = MuseSparkTextConfig(
        hidden_size=_HIDDEN, num_hidden_layers=_LAYERS, vocab_size=64
    )
    with (
        mock.patch.object(
            muse_model,
            "MuseSpark1xDecoderLayer",
            lambda config, layer_idx, *args: _Layer(layer_idx),
        ),
        mock.patch.object(muse_model, "_install_pre_attn_norm", lambda *args: None),
        mock.patch.object(
            muse_model.MuseSpark1xModel,
            "_build_ffn_boundaries",
            return_value=[None] * _LAYERS,
        ),
    ):
        model = muse_model.MuseSpark1xModel(config, None, "")
    model.layers_to_capture = list(_CAPTURE)
    return model


def _draft():
    """Muse Spark's DFlash2 context projection: fc [8192, 5 x 8192] BF16 and the hidden norm (one stub layer)."""
    from sglang.srt.models.dflash import DFlash2DraftModel

    torch.manual_seed(0)  # the same fc on every rank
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
        # the whole fc on every rank, which project_context_shard needs
        envs.SGLANG_OPT_DFLASH_TP_AUX_FC.override(False),
    ):
        layer_cls.return_value = nn.Module()
        layer_cls.return_value.self_attn = nn.Identity()
        draft = DFlash2DraftModel(config)
    assert draft.token_shards_context_fc
    draft.fc.weight.data.normal_(std=(len(_CAPTURE) * _HIDDEN) ** -0.5)
    draft.hidden_norm.weight.data.uniform_(0.5, 1.5)
    draft.to(device="cuda", dtype=torch.bfloat16)
    draft.context_projected_by_target = True
    return draft


def _context(decoder, draft, embeds, *, use_sp):
    from sglang.srt.rocm_muse_spark import model as muse_model
    from sglang.srt.rocm_muse_spark.sequence_parallel import SPShape

    tokens = embeds.shape[0]
    shape = SPShape(tokens, -(-tokens // 4) * 4) if use_sp else None
    with mock.patch.object(
        muse_model, "sp_shape", lambda forward_batch, num_tokens, row_bytes: shape
    ):
        _, aux = decoder.forward(
            None,
            torch.arange(tokens, device="cuda"),
            types.SimpleNamespace(),
            input_embeds=embeds,
        )
    return aux, draft.project_target_hidden(pack_aux_hidden_states(aux))


def _within_one_ulp(a, b):
    """Every element within one BF16 ulp: two roundings of FP32 sums of the same products, summed in a different
    order."""
    a, b = a.float(), b.float()
    ulp = torch.finfo(torch.bfloat16).eps * torch.maximum(a.abs(), b.abs())
    return bool(((a - b).abs() <= ulp).all())


@pytest.mark.parametrize("tokens", [2048, 4097, 16384])
@torch.inference_mode()
def test_token_sharded_projection_matches_the_unsharded_projection(group, tokens):
    torch.manual_seed(tokens)  # the same prompt on every rank
    embeds = torch.randn(tokens, _HIDDEN, device="cuda") * 3
    draft = _draft()
    decoder = _decoder()
    captures, reference = _context(decoder, draft, embeds, use_sp=False)
    decoder.dflash_context_projector = draft.project_context_shard
    projected, context = _context(decoder, draft, embeds, use_sp=True)

    assert projected.shape == (tokens, _HIDDEN)
    assert context.shape == reference.shape and context.dtype == reference.dtype
    assert _within_one_ulp(
        projected, draft._project_target_hidden_tp(pack_aux_hidden_states(captures))
    )
    assert _within_one_ulp(context, reference)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
