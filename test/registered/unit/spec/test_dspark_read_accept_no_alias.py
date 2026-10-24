"""DsparkVerifyEpilogue.read_accept must not hand out views of its reused buffers.

The folded accept kernels write into fixed buffers that the next target-verify
graph replay overwrites. Under the overlap scheduler the result device-to-host
copy runs on a side stream that the forward stream never waits on, so a view
read late returns the NEXT step's accept lengths / tokens -- independently on
each TP rank, which made ranks commit different token counts (#42465).
"""

import unittest

import torch

from sglang.srt.speculative.dspark_components.dspark_verify import (
    DsparkVerifyEpilogue,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# buffer attribute (without the ``_buf`` suffix) -> BlockAccept field
_FIELDS = {
    "num_correct_drafts": "num_correct_drafts",
    "bonus": "bonus_tokens",
    "cap_trim_lens": "cap_trim_lens",
    "accept_lens": "accept_lens",
    "new_seq_lens": "new_seq_lens",
    "out_tokens": "tokens",
}


def _epilogue(max_bs: int = 8, width: int = 6) -> DsparkVerifyEpilogue:
    ep = DsparkVerifyEpilogue.__new__(DsparkVerifyEpilogue)
    for name in _FIELDS:
        shape = (max_bs, width) if name == "out_tokens" else (max_bs,)
        setattr(
            ep, f"{name}_buf", torch.arange(int(torch.Size(shape).numel())).view(shape)
        )
    return ep


class TestDsparkReadAcceptNoAlias(unittest.TestCase):
    def test_outputs_do_not_share_storage_with_the_buffers(self):
        ep = _epilogue()
        outs = ep.read_accept(4)
        for name, field in _FIELDS.items():
            buf = getattr(ep, f"{name}_buf")
            out = getattr(outs, field)
            self.assertEqual(out.shape[0], 4, name)
            self.assertNotEqual(
                out.untyped_storage().data_ptr(),
                buf.untyped_storage().data_ptr(),
                name,
            )

    def test_outputs_keep_this_steps_values_after_the_next_replay(self):
        ep = _epilogue()
        outs = ep.read_accept(4)
        expected = {f: getattr(outs, f).clone() for f in _FIELDS.values()}
        for name in _FIELDS:  # the next verify replay overwrites every buffer
            getattr(ep, f"{name}_buf").fill_(-1)
        for field in _FIELDS.values():
            self.assertTrue(torch.equal(getattr(outs, field), expected[field]), field)

    def test_writes_through_accept_buffers_reach_read_accept(self):
        # The in-graph accept writes its results with out=accept_buffers(bs); a
        # write target that is a copy would leave the buffers (and so every
        # read_accept) at their previous values.
        ep = _epilogue()
        target = ep.accept_buffers(4)
        written = {}
        for i, field in enumerate(_FIELDS.values()):
            out = getattr(target, field)
            written[field] = torch.full_like(out, 100 + i)
            out.copy_(written[field])
        outs = ep.read_accept(4)
        for field in _FIELDS.values():
            self.assertTrue(torch.equal(getattr(outs, field), written[field]), field)
        for name in _FIELDS:  # the next verify replay overwrites every buffer
            getattr(ep, f"{name}_buf").fill_(-1)
        for field in _FIELDS.values():
            self.assertTrue(torch.equal(getattr(outs, field), written[field]), field)


if __name__ == "__main__":
    unittest.main()
