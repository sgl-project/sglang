"""Muse Spark sequence-parallel prefill: packed DFlash aux captures and the draft's context projector.

The real ``MuseSpark1xModel`` (built through its constructor, with stub decoder layers) runs its ``forward`` on CPU
with a TP group simulated by one thread per rank (the real ``sp_shard`` / ``sp_gather`` run unchanged)."""

import threading
import types
import unittest
from unittest import mock

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.configs.muse_spark import MuseSparkTextConfig
from sglang.srt.models.dflash import DFlash2DraftModel
from sglang.srt.rocm_muse_spark import model as muse_model
from sglang.srt.rocm_muse_spark import sequence_parallel
from sglang.srt.rocm_muse_spark.sequence_parallel import SPShape
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import published_topology

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

_HIDDEN = 32
_LAYERS = 8
_CAPTURE = [0, 2, 3, 5, 7]


def _row_norm(x):
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + 1e-6)).to(
        torch.bfloat16
    )


class _Layer(nn.Module):
    """Row-local stand-in for a decoder layer: a fresh FP32 stream with full-precision low bits, as the real layer
    hands on."""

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


class _ThreadGroup:
    """A TP group whose ranks are threads: ``all_gather_into_tensor`` concatenates every rank's input in rank
    order."""

    def __init__(self, world_size):
        self.world_size = world_size
        self._local = threading.local()
        self._barrier = threading.Barrier(world_size)
        self._parts = [None] * world_size

    @property
    def rank_in_group(self):
        return self._local.rank

    def set_rank(self, rank):
        self._local.rank = rank

    def all_gather_into_tensor(self, out, inp):
        self._parts[self.rank_in_group] = inp.clone()
        self._barrier.wait()
        out.copy_(torch.cat(self._parts))
        self._barrier.wait()  # nobody overwrites a part before every rank has read it


def _decoder():
    """The Muse Spark decoder with stub layers, whose forward stands in for the FFN boundaries."""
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
    """Muse Spark's DFlash2 draft (one stub layer) with a BF16 context fc over the five captures."""
    torch.manual_seed(0)
    config = PretrainedConfig(
        hidden_size=_HIDDEN,
        num_hidden_layers=1,
        vocab_size=16,
        rms_norm_eps=1e-6,
        dflash_config=dict(
            selector_rank=2, selector_top_k=2, target_layer_ids=list(_CAPTURE)
        ),
    )
    with mock.patch.object(DFlash2DraftModel, "decoder_layer_cls") as layer_cls:
        layer_cls.return_value = nn.Module()
        layer_cls.return_value.self_attn = nn.Identity()
        draft = DFlash2DraftModel(config)
    draft.fc.to(torch.bfloat16)
    # Single process here; the TP gate is what the simulated ranks would pass.
    draft.token_shards_context_fc = True
    return draft


def _embeds(tokens):
    torch.manual_seed(tokens)
    x = torch.randn(tokens, _HIDDEN) * 3
    # Rows with BF16 round-to-nearest-even ties and near-ties, so a cast that is not RNE shows.
    ties = torch.tensor([1 + 2**-8, 1 + 3 * 2**-8, -(1 + 2**-8), 2**-8 * (1 + 2**-8)])
    x[0, :4] = ties
    return x


def _run(model, embeds, *, world_size, use_sp=True):
    """Return [(hidden_states, aux_hidden_states)] per rank (one entry without sequence parallelism)."""
    tokens = embeds.shape[0]
    group = _ThreadGroup(world_size)
    shape = SPShape(tokens, -(-tokens // world_size) * world_size) if use_sp else None
    parallel = types.SimpleNamespace(tp_group=group)
    patches = [
        mock.patch.object(
            muse_model, "sp_shape", lambda forward_batch, num_tokens, row_bytes: shape
        ),
        mock.patch.object(sequence_parallel, "get_parallel", lambda: parallel),
    ]
    for p in patches:
        p.start()
    try:
        ranks = world_size if use_sp else 1
        results = [None] * ranks
        errors = []

        def rank_main(rank):
            try:
                group.set_rank(rank)
                results[rank] = model.forward(
                    None,
                    torch.arange(tokens),
                    types.SimpleNamespace(),
                    input_embeds=embeds,
                )
            except BaseException as e:
                # surfaced below; a dead rank would leave the others at the barrier
                errors.append(e)
                group._barrier.abort()

        threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(ranks)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)
        if errors:
            raise errors[0]
        return results
    finally:
        for p in reversed(patches):
            p.stop()


def _bits(t):
    return t.contiguous().view(torch.int16)


class TestMuseSpAuxPack(unittest.TestCase):
    def setUp(self):
        self.enterContext(published_topology())

    def test_packed_gather_is_byte_identical_to_the_unsharded_captures(self):
        for world_size, tokens in [(4, 64), (4, 61), (8, 61), (4, 3), (2, 37)]:
            with self.subTest(world_size=world_size, tokens=tokens):
                embeds = _embeds(tokens)
                ref_hidden, ref_aux = _run(
                    _decoder(), embeds, world_size=world_size, use_sp=False
                )[0]
                self.assertIsInstance(ref_aux, list)
                ref = torch.cat(ref_aux, dim=1)
                for hidden, aux in _run(_decoder(), embeds, world_size=world_size):
                    self.assertEqual(aux.dtype, torch.bfloat16)
                    self.assertEqual(aux.shape, ref.shape)
                    self.assertTrue(torch.equal(_bits(aux), _bits(ref)))
                    self.assertTrue(torch.equal(_bits(hidden), _bits(ref_hidden)))

    def test_draft_projector_rows_are_gathered_without_registering_the_draft(self):
        """The decoder holds the draft's projector, not the draft: its parameters stay out of the target's
        state_dict (weight updates, RL weight sync and memory accounting walk it)."""
        decoder, draft = _decoder(), _draft()
        keys = set(decoder.state_dict())
        params = {name for name, _ in decoder.named_parameters()}
        decoder.dflash_context_projector = draft.project_context_shard
        self.assertEqual(set(decoder.state_dict()), keys)
        self.assertEqual({name for name, _ in decoder.named_parameters()}, params)
        embeds = _embeds(61)
        _, ref_aux = _run(_decoder(), embeds, world_size=4, use_sp=False)[0]
        expected = draft.fc(torch.cat(ref_aux, dim=1))
        for _, aux in _run(decoder, embeds, world_size=4):
            self.assertEqual(aux.shape, (61, _HIDDEN))
            torch.testing.assert_close(aux, expected)

    def test_declining_projector_keeps_the_packed_gather(self):
        embeds = _embeds(61)
        decoder = _decoder()
        decoder.dflash_context_projector = lambda shard: None
        plain = _run(_decoder(), embeds, world_size=4)
        for rank, (_, aux) in enumerate(_run(decoder, embeds, world_size=4)):
            self.assertTrue(torch.equal(_bits(aux), _bits(plain[rank][1])))


if __name__ == "__main__":
    unittest.main()
