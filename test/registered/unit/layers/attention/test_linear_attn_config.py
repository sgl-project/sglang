"""Each runner carries its own linear-attn kernel choice.

A target and its draft coexist in one process and can want different kernels:
only eligible GDN/KDA runners get the FlashInfer prefill default,
and the operator's explicit flag applies to the launch. So the choice is a
per-runner stamp read from the runner, the way the full-attention pair already
works (`prefill_attention_backend_str` / `decode_attention_backend_str`), rather
than one process-wide table.

It used to be that table: `attn_backend_wrapper` rebuilt a module-level dict
once per runner, from the handed record plus a local default. Two consequences,
both pinned below -- a second runner could not hold a different choice, and its
rebuild replaced the first runner's (the record never carries the recorded
default, so a runner with no default of its own resolved back to the base
backend).
"""

import unittest

from sglang.srt.layers.attention.linear.utils import (
    LinearAttnKernelBackend,
    resolve_linear_attn_backends,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _Runner:
    """The only thing the readers need from a runner: the stamp."""


class TestLinearAttnBackends(CustomTestCase):
    def _publish(self, **fields):
        from sglang.srt.runtime_context import get_context

        override = get_context().override_server_args(**fields)
        override.install()
        self.addCleanup(override.restore)

    def test_two_runners_hold_different_choices(self):
        """The property the process-wide table could not express.

        The GDN target gets the SM100 default; the draft that is not GDN has no
        default of its own. Both stamps stand, and reading one does not disturb
        the other -- under the old table the draft's rebuild replaced the
        target's choice with the base backend.
        """
        self._publish(linear_attn_backend="triton")

        target, draft = _Runner(), _Runner()
        target.linear_attn_backends = resolve_linear_attn_backends(
            prefill_default="flashinfer"
        )
        draft.linear_attn_backends = resolve_linear_attn_backends()

        self.assertEqual(
            target.linear_attn_backends.prefill, LinearAttnKernelBackend.FLASHINFER
        )
        self.assertEqual(
            draft.linear_attn_backends.prefill, LinearAttnKernelBackend.TRITON
        )

    def test_the_per_runner_default_stays_out_of_the_process_config(self):
        """The process-wide config cannot represent one runner's choice.

        Recording the auto-default there is how a second runner used to inherit
        it: the leaf then reads as "the operator named a backend", which is the
        one question the gate asks. So the default lives in the runner's stamp
        and the leaf keeps meaning what was asked for at launch.
        """
        from sglang.srt.runtime_context import get_context, get_exec

        self._publish(linear_attn_backend="triton")
        backends = resolve_linear_attn_backends(prefill_default="flashinfer")

        self.assertEqual(backends.prefill, LinearAttnKernelBackend.FLASHINFER)
        self.assertIsNone(get_exec().mamba.linear_attn_prefill_backend)
        self.assertIsNone(
            get_context().resolved_server_args_dict()["linear_attn_prefill_backend"]
        )


if __name__ == "__main__":
    unittest.main()
