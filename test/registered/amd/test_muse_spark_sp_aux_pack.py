"""Muse Spark sequence-parallel prefill: packed DFlash aux captures and the draft's context projector.

The real ``MuseSpark1xModel.forward`` runs on CPU with stub decoder layers and a TP group simulated by one thread per
rank (the real ``sp_shard`` / ``sp_gather`` run unchanged)."""

import threading
import types
import unittest
from unittest import mock

import torch
from torch import nn

from sglang.srt.models.dflash import DFlash2DraftModel
from sglang.srt.rocm_muse_spark import model as muse_model
from sglang.srt.rocm_muse_spark import sequence_parallel
from sglang.srt.rocm_muse_spark.sequence_parallel import SPShape
from sglang.test.ci.ci_register import register_amd_ci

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
    model = muse_model.MuseSpark1xModel.__new__(muse_model.MuseSpark1xModel)
    nn.Module.__init__(model)
    model.residual_dtype = torch.float32
    model.config = types.SimpleNamespace(hidden_size=_HIDDEN)
    model.embed_tokens = None
    model.embed_norm = None
    model.layers = nn.ModuleList([_Layer(i) for i in range(_LAYERS)])
    model._ffn_boundaries = [None] * _LAYERS
    model.layers_to_capture = list(_CAPTURE)
    model.dflash_context_projector = None
    return model


def _target():
    """A Muse Spark target around the stub decoder, with one parameter of its own."""
    target = muse_model.MuseSparkTextForCausalLM.__new__(
        muse_model.MuseSparkTextForCausalLM
    )
    nn.Module.__init__(target)
    target.model = nn.Module()
    target.model.language_model = _decoder()
    target.lm_head = nn.Linear(_HIDDEN, 8, bias=False)
    return target


def _draft():
    torch.manual_seed(0)
    draft = DFlash2DraftModel.__new__(DFlash2DraftModel)
    nn.Module.__init__(draft)
    draft.fc = nn.Linear(len(_CAPTURE) * _HIDDEN, _HIDDEN, bias=False).to(
        torch.bfloat16
    )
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
                    None, torch.arange(tokens), None, input_embeds=embeds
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
        """The target holds the draft's projector, not the draft: its parameters stay out of the target's
        state_dict (weight updates, RL weight sync and memory accounting walk it)."""
        target, draft = _target(), _draft()
        keys = set(target.state_dict())
        target.set_dflash_context_projector(draft.project_context_shard)
        self.assertEqual(set(target.state_dict()), keys)
        self.assertEqual(
            {name for name, _ in target.named_parameters()}, {"lm_head.weight"}
        )
        decoder = target.model.language_model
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
