"""The Ergo layer launches' MoE-stage tags (models/ergo_lowb_run.py): a sliding-window launch's tag is
``step * n_swa + place + 1`` (``SegState``), a global launch's ``step * (last global layer + 1) + layer + 1``
(``GlobalState``), each kind's step advanced once a step. A tagged scratch word passes a wait when it holds the
waiting launch's tag, so a scratch must never see a tag twice: each launch kind has its own MoE scratch, and every
launch order's tags grow from launch to launch of one kind. Walks the first steps of the model's layer pattern and
of layer windows."""

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

LAYERS = 64
STEPS = 50


def _launches(window):
    """The window's launches in order as (layer, sliding-window): layer 0 (dense) is not launched, and a global layer
    (every 4th from layer 3) launches only after a launched layer (``LayerRun.__init__``)."""
    out = []
    for i, layer in enumerate(window):
        swa = layer % 4 != 3
        if layer > 0 and (swa or (i > 0 and out and out[-1][0] == window[i - 1])):
            out.append((layer, swa))
    return out


def _tags(window, steps):
    """Per step and launch: (sliding-window, tag) as the launches compute them."""
    launches = _launches(window)
    swa = [layer for layer, s in launches if s]
    glo = [layer for layer, s in launches if not s]
    place = {layer: i for i, layer in enumerate(swa)}
    out = []
    for step in range(steps):
        for layer, s in launches:
            out.append((s, step * len(swa) + place[layer] + 1 if s else step * (glo[-1] + 1) + layer + 1))
    return out


WINDOWS = [list(range(LAYERS)), list(range(8)), list(range(4, 8)), list(range(1, 64)), list(range(3, 20))]


@pytest.mark.parametrize("window", WINDOWS, ids=lambda w: f"{w[0]}:{w[-1] + 1}")
def test_each_kind_scratch_sees_growing_tags(window):
    tags = _tags(window, STEPS)
    for kind in (True, False):
        seq = [t for s, t in tags if s == kind]
        assert all(b > a for a, b in zip(seq, seq[1:])), (kind, seq[:20])


def test_one_shared_scratch_would_repeat_tags():
    tags = [t for _, t in _tags(WINDOWS[0], 3)]
    assert len(set(tags)) < len(tags)
