"""Unit tests for the looped-Qwen4 between-pass bridges.

Covers the parts that must hold for the loop to be correct regardless of the
serving path: the sidecar's per-stream tensor layout loads, the widened
HyperConnection state flows through with the model dtype preserved, an untrained
bridge is a no-op, and LoopCD-Hidden is the identity at omega=0.
"""

import unittest

import torch

from sglang.srt.layers.looped_qwen4_bridges import (
    HCCrossPassMixer,
    HCWorkspaceEntry,
    apply_loop_cd_hidden,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

HC = 4
HIDDEN = 2048
RANK = 128
WIDE = HC * HIDDEN


class TestLoopedQwen4Bridges(unittest.TestCase):
    def test_shapes_match_sidecar_layout(self):
        """Norm and gate weights are per stream, not flattened.

        The released sidecar stores them as [hc_count, hidden_size]; a flat
        [hc_count * hidden_size] parameter silently broadcasts to the wrong
        stream, so the loader would raise on shape and this pins the contract.
        """
        entry = HCWorkspaceEntry(HC, HIDDEN, RANK)
        mixer = HCCrossPassMixer(HC, HIDDEN, RANK)
        for name in ("norm_s.weight", "norm_a.weight", "gs_tanh", "gm"):
            self.assertEqual(tuple(entry.get_parameter(name).shape), (HC, HIDDEN), name)
        for name in ("norm.weight", "gamma", "one_plus_dkappa"):
            self.assertEqual(tuple(mixer.get_parameter(name).shape), (HC, HIDDEN), name)
        # The low-rank factors are pre-transposed by the exporter.
        self.assertEqual(tuple(entry.entry_a_t.shape), (2 * WIDE, RANK))
        self.assertEqual(tuple(entry.entry_b_t.shape), (RANK, WIDE))
        self.assertEqual(tuple(mixer.mix_a_t.shape), (WIDE, RANK))
        self.assertEqual(tuple(mixer.mix_b_t.shape), (RANK, WIDE))

    def test_forward_preserves_shape_and_dtype(self):
        entry = HCWorkspaceEntry(HC, HIDDEN, RANK)
        mixer = HCCrossPassMixer(HC, HIDDEN, RANK)
        for rows in (1, 7):
            x = torch.randn(rows, WIDE, dtype=torch.bfloat16)
            m = torch.randn(rows, WIDE, dtype=torch.bfloat16)
            for out in (entry(x, m), mixer(x, m)):
                self.assertEqual(tuple(out.shape), (rows, WIDE))
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertTrue(torch.isfinite(out.float()).all())

    def test_zero_gates_are_identity(self):
        """An untrained bridge must not perturb the state.

        gs_tanh = gm = 0 leaves the workspace entry at the anchor, and
        one_plus_dkappa = 1 with gamma = 0 leaves the mixer at its input. The
        loop relies on this: the 12 untrained core layers carry no mixer weights.
        """
        entry = HCWorkspaceEntry(HC, HIDDEN, RANK)
        mixer = HCCrossPassMixer(HC, HIDDEN, RANK)
        with torch.no_grad():
            mixer.one_plus_dkappa.fill_(1.0)
        x = torch.randn(5, WIDE, dtype=torch.bfloat16)
        m = torch.randn(5, WIDE, dtype=torch.bfloat16)
        torch.testing.assert_close(entry(x, m).float(), x.float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(mixer(x, m).float(), x.float(), atol=1e-2, rtol=1e-2)

    def test_loop_cd_omega_zero_is_identity(self):
        final = torch.randn(4, WIDE, dtype=torch.bfloat16)
        ref = torch.randn(4, WIDE, dtype=torch.bfloat16)
        out = apply_loop_cd_hidden(final, ref, 0.0, HC)
        # Identity returns the same tensor, not just an equal one: the serving
        # path depends on no extra kernel being launched when CD is off.
        self.assertIs(out, final)

    def test_loop_cd_omega_extrapolates(self):
        final = torch.randn(4, WIDE, dtype=torch.bfloat16)
        ref = torch.randn(4, WIDE, dtype=torch.bfloat16)
        out = apply_loop_cd_hidden(final, ref, 0.15, HC)
        self.assertEqual(out.shape, final.shape)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertFalse(torch.equal(out, final))
        self.assertTrue(torch.isfinite(out.float()).all())


if __name__ == "__main__":
    unittest.main()


class TestSHatMode(unittest.TestCase):
    """The two documented s_hat variants are both reachable and distinct.

    The released sidecar JSON declares ``rms_match`` while the reference vLLM
    plugin hardcodes ``mul_ref_rms``. They differ by ~2% of output scale, so the
    choice is material and must stay switchable rather than baked in.
    """

    def test_both_modes_run_and_differ(self):
        x = torch.randn(4, WIDE, dtype=torch.bfloat16)
        m = torch.randn(4, WIDE, dtype=torch.bfloat16)
        outs = {}
        for mode in ("rms_match", "mul_ref_rms"):
            entry = HCWorkspaceEntry(HC, HIDDEN, RANK, 1e-6, True, mode)
            # Non-zero gates, else both modes collapse to the anchor.
            with torch.no_grad():
                entry.gs_tanh.normal_(0, 0.1)
            outs[mode] = entry(x, m).float()
            self.assertTrue(torch.isfinite(outs[mode]).all(), mode)
        self.assertFalse(
            torch.equal(outs["rms_match"], outs["mul_ref_rms"]),
            "the two s_hat variants must not be identical",
        )

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):
            HCWorkspaceEntry(HC, HIDDEN, RANK, 1e-6, True, "bogus")

    def test_default_is_rms_match(self):
        # The sidecar JSON declares rms_match; keep that as the default.
        self.assertEqual(HCWorkspaceEntry(HC, HIDDEN, RANK).s_hat_mode, "rms_match")
