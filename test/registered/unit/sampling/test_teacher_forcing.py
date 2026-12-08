import unittest
from types import SimpleNamespace

import torch

from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.teacher_forcing import (
    PER_STEP_TOKEN_IDS_LOGPROB_KEY,
    TEACHER_FORCE_TOKEN_IDS_KEY,
    apply_teacher_forcing,
    prepare_teacher_forcing_batch,
    validate_teacher_forcing_params,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_req(
    custom_params=None,
    output_ids=None,
    return_logprob=True,
    logprob_start_len=3,
    origin_input_ids=None,
    extend_is_final=True,
    grammar=None,
) -> SimpleNamespace:
    return SimpleNamespace(
        sampling_params=SimpleNamespace(custom_params=custom_params),
        output_ids=list(output_ids or []),
        origin_input_ids=list(origin_input_ids or [1, 2, 3]),
        return_logprob=return_logprob,
        logprob_start_len=logprob_start_len,
        logprob=SimpleNamespace(token_ids_logprob=[0], token_ids_logprob_rows=None),
        extend_is_final=extend_is_final,
        grammar=grammar,
        teacher_force_token_ids=None,
        per_step_token_ids_logprob=None,
        teacher_forcing_step=0,
    )


class _FakeMode:
    def __init__(self, extend: bool, mixed: bool = False) -> None:
        self._extend = extend
        self._mixed = mixed

    def is_extend(self) -> bool:
        return self._extend

    def is_mixed(self) -> bool:
        return self._mixed


class TestTeacherForcing(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(enable_teacher_forced_decode=True)
        override.install()
        self.addCleanup(override.restore)

    def test_requires_server_enable_flag(self):
        req = _make_req({TEACHER_FORCE_TOKEN_IDS_KEY: [5, 6]})
        with get_context().override_server_args(enable_teacher_forced_decode=False):
            err = validate_teacher_forcing_params(req, vocab_size=100)
            # Batch preparation is gated by the same flag.
            self.assertIsNone(
                prepare_teacher_forcing_batch(
                    SimpleNamespace(
                        reqs=[req],
                        forward_mode=_FakeMode(extend=False),
                        token_ids_logprobs=None,
                    )
                )
            )
        self.assertIsNotNone(err)
        self.assertIn("--enable-teacher-forced-decode", err)

    def test_rejects_invalid_and_unsupported_combinations(self):
        for bad in (
            {TEACHER_FORCE_TOKEN_IDS_KEY: []},
            {TEACHER_FORCE_TOKEN_IDS_KEY: ["bad"]},
            {TEACHER_FORCE_TOKEN_IDS_KEY: [True]},
            {TEACHER_FORCE_TOKEN_IDS_KEY: [-1]},
            {TEACHER_FORCE_TOKEN_IDS_KEY: [100]},
            {PER_STEP_TOKEN_IDS_LOGPROB_KEY: [[]]},
            {PER_STEP_TOKEN_IDS_LOGPROB_KEY: [[10, 100]]},
        ):
            with self.subTest(bad=bad):
                self.assertIsNotNone(
                    validate_teacher_forcing_params(_make_req(bad), vocab_size=100)
                )

        # Speculative decoding rejected
        self.assertIsNotNone(
            validate_teacher_forcing_params(
                _make_req({TEACHER_FORCE_TOKEN_IDS_KEY: [1]}),
                vocab_size=100,
                spec_enabled=True,
            )
        )
        # per_step_token_ids_logprob requires return_logprob=True
        self.assertIsNotNone(
            validate_teacher_forcing_params(
                _make_req(
                    {PER_STEP_TOKEN_IDS_LOGPROB_KEY: [[1, 2]]},
                    return_logprob=False,
                ),
                vocab_size=100,
            )
        )
        # per_step_token_ids_logprob rejects prompt input logprobs
        self.assertIsNotNone(
            validate_teacher_forcing_params(
                _make_req(
                    {PER_STEP_TOKEN_IDS_LOGPROB_KEY: [[1, 2]]},
                    logprob_start_len=0,
                ),
                vocab_size=100,
            )
        )

    def test_step_tracking_chunked_mixed_retraction_and_restore(self):
        req_tf = _make_req(
            {
                TEACHER_FORCE_TOKEN_IDS_KEY: [11, 22, 33],
                PER_STEP_TOKEN_IDS_LOGPROB_KEY: [[11, 12], [22, 23], [33, 34]],
            },
            extend_is_final=False,
        )
        req_plain = _make_req()
        self.assertIsNone(validate_teacher_forcing_params(req_tf, vocab_size=100))
        self.assertIsNone(validate_teacher_forcing_params(req_plain, vocab_size=100))

        # Intermediate chunked-prefill batch (extend_is_final=False) does not advance
        chunked_batch = SimpleNamespace(
            reqs=[req_tf, req_plain],
            forward_mode=_FakeMode(extend=True),
            token_ids_logprobs=[[0], None],
        )
        self.assertIsNone(prepare_teacher_forcing_batch(chunked_batch))
        self.assertEqual(req_tf.teacher_forcing_step, 0)

        # Step 0 (final extend): forces 11, sets step-0 logprob IDs
        req_tf.extend_is_final = True
        ext_batch = SimpleNamespace(
            reqs=[req_tf, req_plain],
            forward_mode=_FakeMode(extend=True),
            token_ids_logprobs=[[0], None],
        )
        self.assertEqual(prepare_teacher_forcing_batch(ext_batch), [11, None])
        self.assertEqual(ext_batch.token_ids_logprobs, [[11, 12], None])

        # Step 1 (MIXED batch with decode row while output_ids=[11]): must NOT resync back!
        req_tf.output_ids.append(11)
        mixed_batch = SimpleNamespace(
            reqs=[req_tf, req_plain],
            forward_mode=_FakeMode(extend=True, mixed=True),
            token_ids_logprobs=[[0], None],
        )
        self.assertEqual(prepare_teacher_forcing_batch(mixed_batch), [22, None])
        self.assertEqual(mixed_batch.token_ids_logprobs, [[22, 23], None])

        # Pure-extend retraction re-prefill after 1 committed token: resyncs to step 1 (22)
        retract_batch = SimpleNamespace(
            reqs=[req_tf, req_plain],
            forward_mode=_FakeMode(extend=True, mixed=False),
            token_ids_logprobs=[[0], None],
        )
        self.assertEqual(prepare_teacher_forcing_batch(retract_batch), [22, None])

        # Step 2 (decode): forces 33
        dec_batch = SimpleNamespace(
            reqs=[req_tf, req_plain],
            forward_mode=_FakeMode(extend=False),
            token_ids_logprobs=[[0], None],
        )
        self.assertEqual(prepare_teacher_forcing_batch(dec_batch), [33, None])
        self.assertEqual(dec_batch.token_ids_logprobs, [[33, 34], None])

        # Step 3 (exhausted): free decoding AND restores req.logprob.token_ids_logprob ([0])
        self.assertIsNone(prepare_teacher_forcing_batch(dec_batch))
        self.assertEqual(dec_batch.token_ids_logprobs, [[0], None])

    def test_apply_teacher_forcing_overwrites_forced_rows_only(self):
        sampled = torch.tensor([90, 91, 92], dtype=torch.int64)
        out = apply_teacher_forcing(sampled, [11, None, 33])
        self.assertEqual(out.tolist(), [11, 91, 33])
        self.assertEqual(sampled.tolist(), [90, 91, 92])


if __name__ == "__main__":
    unittest.main()
