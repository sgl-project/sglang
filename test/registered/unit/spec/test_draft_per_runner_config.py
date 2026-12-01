"""What differs for a draft worker is resolved per runner, not on a config copy.

The v2 spec workers used to write the draft's `context_length` onto the
`ServerArgs` they share with the target, and the scheduler the draft's
`load_format`; then both moved to a published copy of the config. Neither is a
process-wide config change: the draft's context length is the target model's,
its load format is `--speculative-draft-load-format`, and both are consumed by
one constructor each — so they travel as arguments to the runner that owns them.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import (
    ModelRunner,
    resolve_draft_attention_backend,
)
from sglang.srt.model_executor.model_runner_components import attention_backend_setup
from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
    resolve_attention_backend_strs,
)
from sglang.srt.runtime_context import (
    get_context,
    get_model,
    remote_instance_transfer_engine_enabled,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class TestDraftPerRunnerConfig(CustomTestCase):
    def _seed(self, **fields):
        override = get_context().override_server_args(**fields)
        server_args = override.install()
        self.addCleanup(override.restore)
        return server_args

    # -- the draft load format is the draft runner's own resolved value --------

    def _load_format_of(self, *, is_draft_worker: bool):
        runner = ModelRunner.__new__(ModelRunner)
        runner.is_draft_worker = is_draft_worker
        return runner._resolve_draft_load_format()

    def test_the_draft_format_is_published_while_the_draft_loads(self):
        """Model code reads the load format off the bag as it builds."""
        self._seed(load_format="auto", speculative_draft_load_format="dummy")
        runner = ModelRunner.__new__(ModelRunner)
        runner.is_draft_worker = True

        with runner._load_format_scope(runner._resolve_draft_load_format()):
            self.assertEqual(get_model().load_format, "dummy")
        self.assertEqual(get_model().load_format, "auto")

    def test_the_target_load_never_shifts_the_published_format(self):
        self._seed(load_format="auto", speculative_draft_load_format="dummy")
        runner = ModelRunner.__new__(ModelRunner)
        runner.is_draft_worker = False

        with runner._load_format_scope(runner._resolve_draft_load_format()):
            self.assertEqual(get_model().load_format, "auto")

    def test_the_transfer_engine_gate_answers_for_the_runner(self):
        """The engine is initialized at the top of initialize(), long before the
        weights load, so the gate has to see the draft's format."""
        self._seed(
            load_format="auto",
            speculative_draft_load_format="remote_instance",
            remote_instance_weight_loader_backend="transfer_engine",
        )
        self.assertFalse(remote_instance_transfer_engine_enabled())
        self.assertTrue(
            remote_instance_transfer_engine_enabled(load_format="remote_instance")
        )

    # -- the attention backend is per-runner, not a config variant -------------

    def _runner(self, *, is_draft_worker, draft_attention_backend=None):
        runner = ModelRunner.__new__(ModelRunner)
        runner.server_args = get_context().server_args
        runner.is_draft_worker = is_draft_worker
        runner.draft_attention_backend = draft_attention_backend
        return runner

    def test_the_draft_backend_applies_to_the_draft_runner_only(self):
        self._seed(attention_backend="fa3")

        draft = resolve_attention_backend_strs(
            model_runner=self._runner(
                is_draft_worker=True, draft_attention_backend="triton"
            )
        )
        self.assertEqual((draft.prefill, draft.decode), ("triton", "triton"))
        self.assertTrue(draft.is_draft_override)

        target = resolve_attention_backend_strs(
            model_runner=self._runner(is_draft_worker=False)
        )
        self.assertEqual((target.prefill, target.decode), ("fa3", "fa3"))

    def test_an_unresolved_draft_falls_back_to_the_config_field(self):
        """The v2 workers pass no backend: --speculative-draft-attention-backend."""
        self._seed(
            attention_backend="fa3", speculative_draft_attention_backend="triton"
        )

        def effective(*, is_draft_worker, passed=None):
            return resolve_draft_attention_backend(
                draft_attention_backend=passed,
                is_draft_worker=is_draft_worker,
            )

        self.assertEqual(effective(is_draft_worker=True), "triton")
        self.assertEqual(effective(is_draft_worker=True, passed="fa3"), "fa3")
        self.assertIsNone(effective(is_draft_worker=False))

        draft = resolve_attention_backend_strs(
            model_runner=self._runner(
                is_draft_worker=True,
                draft_attention_backend=effective(is_draft_worker=True),
            )
        )
        self.assertEqual((draft.prefill, draft.decode), ("triton", "triton"))

    def test_dcp_trtllm_draft_preserves_the_prompt_prefill_backend(self):
        self._seed(
            attention_backend="trtllm_mha",
            prefill_attention_backend="triton",
            decode_attention_backend="trtllm_mha",
            dcp_size=4,
        )

        draft = resolve_attention_backend_strs(
            model_runner=self._runner(
                is_draft_worker=True, draft_attention_backend="trtllm_mha"
            )
        )

        self.assertEqual((draft.prefill, draft.decode), ("triton", "trtllm_mha"))
        self.assertTrue(draft.is_draft_override)

    def test_dcp_split_draft_builds_hybrid_backend(self):
        # Keep the PR's split-draft coverage after main retired the old setup suite.
        for mode, expected in [("decode", "decode"), ("prefill", "prefill")]:
            with self.subTest(speculative_attention_mode=mode):
                self._seed(speculative_attention_mode=mode)
                runner = SimpleNamespace(
                    is_draft_worker=True,
                    kv_cache_dtype=None,
                    token_to_kv_pool=object(),
                    req_to_token_pool=object(),
                    runner_ids=object(),
                    init_new_workspace=None,
                )
                constructors = {
                    name + "-test": lambda _runner, name=name: SimpleNamespace(
                        name=name, needs_cpu_seq_lens=True
                    )
                    for name in ("decode", "prefill")
                }
                resolved = attention_backend_setup.ResolvedAttentionBackendStr(
                    decode="decode-test",
                    prefill="prefill-test",
                    is_draft_override=True,
                )
                with (
                    patch.dict(
                        attention_backend_setup.ATTENTION_BACKENDS, constructors
                    ),
                    patch.object(
                        attention_backend_setup,
                        "attn_backend_wrapper",
                        side_effect=lambda _runner, backend: backend,
                    ),
                ):
                    backend = attention_backend_setup._build_resolved_backend(
                        model_runner=runner,
                        resolved=resolved,
                        init_new_workspace=False,
                    )
                self.assertIsInstance(backend, HybridAttnBackend)
                self.assertEqual(
                    backend._select_backend(ForwardMode.EXTEND).name, "prefill"
                )
                self.assertEqual(
                    backend._select_backend(ForwardMode.DRAFT_EXTEND_V2).name, expected
                )

    def test_the_target_keeps_its_split_pair(self):
        self._seed(
            attention_backend="fa3",
            prefill_attention_backend="flashinfer",
            decode_attention_backend="fa3",
        )
        target = resolve_attention_backend_strs(
            model_runner=self._runner(is_draft_worker=False)
        )
        self.assertEqual((target.prefill, target.decode), ("flashinfer", "fa3"))

    # -- the scheduler hands over the process's own config ---------------------

    def _scheduler(self, server_args, create_worker):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.server_args = server_args
        scheduler.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model_config=SimpleNamespace(context_len=4096))
        )
        scheduler.nccl_port = 0
        scheduler.spec_algorithm = SimpleNamespace(
            is_none=lambda: False,
            is_ngram=lambda: False,
            create_worker=create_worker,
        )
        return scheduler


if __name__ == "__main__":
    unittest.main()
